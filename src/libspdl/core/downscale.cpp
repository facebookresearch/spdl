/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/downscale.h"
#include "libspdl/core/detail/thread_pool.h"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace spdl::core {
namespace {

// The largest factor. The sum of a block (at most 255 * 255 * 255) is exact
// in single precision, as the rounding of the mean needs.
constexpr int kMaxFactor = 255;

void check_factors(int factor_height, int factor_width) {
  if (factor_height < 1 || factor_height > kMaxFactor || factor_width < 1 ||
      factor_width > kMaxFactor) {
    throw std::invalid_argument(
        "The factors must be from 1 to " + std::to_string(kMaxFactor) +
        ". Found: " + std::to_string(factor_height) + " x " +
        std::to_string(factor_width) + ".");
  }
}

void check_image(const ImageView& src, int factor_height, int factor_width) {
  if (src.channels != 1 && src.channels != 3 && src.channels != 4) {
    throw std::invalid_argument(
        "The number of channels must be 1, 3 or 4. Found: " +
        std::to_string(src.channels) + ".");
  }
  if (src.height % factor_height != 0 || src.width % factor_width != 0) {
    throw std::invalid_argument(
        "The image size (" + std::to_string(src.height) + " x " +
        std::to_string(src.width) + ") must be a multiple of the factors (" +
        std::to_string(factor_height) + " x " + std::to_string(factor_width) +
        ").");
  }
  if (src.height > 1 && src.row_stride < src.width * src.channels) {
    throw std::invalid_argument("The rows of the image overlap.");
  }
  if (src.height > 0 && src.width > 0 && !src.data) {
    throw std::invalid_argument("The image has no data.");
  }
}

// The 2 x 2 mean, rounded half up.
template <size_t C>
inline uint8_t mean_2x2(const uint8_t* r0, const uint8_t* r1, size_t i) {
  const unsigned sum = r0[i] + r0[i + C] + r1[i] + r1[i + C];
  return static_cast<uint8_t>((sum + 2) >> 2);
}

// The loops below are written so that compilers vectorize them. The best form
// depends on the instruction set, so there are two.

#if defined(__aarch64__) || defined(_M_ARM64)
// On AArch64: NEON intrinsics, so that the speed does not depend on the
// auto-vectorizer of the compiler.

// 16 means of one channel, from 32 samples of each of two rows (`a0`, `a1`:
// the first row, `b0`, `b1`: the second). The pairwise adds sum each sample
// and the sample of the next pixel, and the rounding narrowing shift computes
// `(sum + 2) >> 2`.
inline uint8x16_t
mean_16(uint8x16_t a0, uint8x16_t a1, uint8x16_t b0, uint8x16_t b1) {
  const uint16x8_t lo = vpadalq_u8(vpaddlq_u8(a0), b0);
  const uint16x8_t hi = vpadalq_u8(vpaddlq_u8(a1), b1);
  return vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2));
}

// 16 output pixels from 32 input pixels of rows `p0` and `p1`. The loads
// split the samples by channel, and the store interleaves them again.
template <size_t C>
inline void downscale_16(const uint8_t* p0, const uint8_t* p1, uint8_t* q) {
  if constexpr (C == 1) {
    vst1q_u8(
        q,
        mean_16(
            vld1q_u8(p0), vld1q_u8(p0 + 16), vld1q_u8(p1), vld1q_u8(p1 + 16)));
  } else if constexpr (C == 3) {
    const uint8x16x3_t a0 = vld3q_u8(p0), a1 = vld3q_u8(p0 + 48);
    const uint8x16x3_t b0 = vld3q_u8(p1), b1 = vld3q_u8(p1 + 48);
    uint8x16x3_t out;
    out.val[0] = mean_16(a0.val[0], a1.val[0], b0.val[0], b1.val[0]);
    out.val[1] = mean_16(a0.val[1], a1.val[1], b0.val[1], b1.val[1]);
    out.val[2] = mean_16(a0.val[2], a1.val[2], b0.val[2], b1.val[2]);
    vst3q_u8(q, out);
  } else {
    const uint8x16x4_t a0 = vld4q_u8(p0), a1 = vld4q_u8(p0 + 64);
    const uint8x16x4_t b0 = vld4q_u8(p1), b1 = vld4q_u8(p1 + 64);
    uint8x16x4_t out;
    out.val[0] = mean_16(a0.val[0], a1.val[0], b0.val[0], b1.val[0]);
    out.val[1] = mean_16(a0.val[1], a1.val[1], b0.val[1], b1.val[1]);
    out.val[2] = mean_16(a0.val[2], a1.val[2], b0.val[2], b1.val[2]);
    out.val[3] = mean_16(a0.val[3], a1.val[3], b0.val[3], b1.val[3]);
    vst4q_u8(q, out);
  }
}

template <size_t C>
void downscale_2x2_lanes(const ImageView& src, uint8_t* dst) {
  constexpr size_t kBlock = 16;
  const size_t out_width = src.width / 2;
  for (size_t y = 0; y < src.height / 2; ++y) {
    const uint8_t* r0 = src.data + 2 * y * src.row_stride;
    const uint8_t* r1 = r0 + src.row_stride;
    uint8_t* d = dst + y * out_width * C;
    size_t x = 0;
    for (; x + kBlock <= out_width; x += kBlock) {
      downscale_16<C>(r0 + 2 * x * C, r1 + 2 * x * C, d + x * C);
    }
    for (; x < out_width; ++x) {
      for (size_t c = 0; c < C; ++c) {
        d[x * C + c] = mean_2x2<C>(r0, r1, 2 * x * C + c);
      }
    }
  }
}

#else
// Elsewhere (x86): one channel in blocks of 16 output samples, and 3 or 4
// channels as below. A loop that gathers the channels of each pixel is 2 to 5
// times slower there with common compilers.
void downscale_2x2_gray(const ImageView& src, uint8_t* dst) {
  constexpr size_t kBlock = 16;
  const size_t out_width = src.width / 2;
  for (size_t y = 0; y < src.height / 2; ++y) {
    const uint8_t* __restrict r0 = src.data + 2 * y * src.row_stride;
    const uint8_t* __restrict r1 = r0 + src.row_stride;
    uint8_t* __restrict d = dst + y * out_width;
    size_t x = 0;
    for (; x + kBlock <= out_width; x += kBlock) {
      for (size_t k = 0; k < kBlock; ++k) {
        d[x + k] = mean_2x2<1>(r0, r1, 2 * (x + k));
      }
    }
    for (; x < out_width; ++x) {
      d[x] = mean_2x2<1>(r0, r1, 2 * x);
    }
  }
}

// 3 or 4 channels: the mean of each sample and the sample of the next pixel,
// for the whole row (contiguous), then the means of the even pixels are
// copied to the output, 4 bytes at a time.
template <size_t C>
void downscale_2x2_color(const ImageView& src, uint8_t* dst) {
  static_assert(C == 3 || C == 4);
  const size_t out_width = src.width / 2;
  const size_t n = src.width * C;
  std::vector<uint8_t> means(n + 4);
  for (size_t y = 0; y < src.height / 2; ++y) {
    const uint8_t* __restrict r0 = src.data + 2 * y * src.row_stride;
    const uint8_t* __restrict r1 = r0 + src.row_stride;
    uint8_t* __restrict m = means.data();
    for (size_t i = 0; i + C < n; ++i) {
      m[i] = mean_2x2<C>(r0, r1, i);
    }
    uint8_t* __restrict d = dst + y * out_width * C;
    size_t x = 0;
    // With 3 channels, each copy writes 1 byte more, which the next copy
    // overwrites. So the last pixel is copied by byte.
    for (; x + (C == 3 ? 1 : 0) < out_width; ++x) {
      std::memcpy(d + x * C, m + 2 * x * C, 4);
    }
    for (; x < out_width; ++x) {
      for (size_t c = 0; c < C; ++c) {
        d[x * C + c] = m[2 * x * C + c];
      }
    }
  }
}
#endif

// The mean of any block: the sum times the reciprocal of the area in single
// precision, rounded to the nearest integer, ties to even.
template <size_t C>
void downscale_any(
    const ImageView& src,
    size_t factor_height,
    size_t factor_width,
    uint8_t* dst) {
  const size_t out_width = src.width / factor_width;
  const float scale = 1.0f / static_cast<float>(factor_height * factor_width);
  std::vector<uint32_t> sums(out_width * C);
  for (size_t y = 0; y < src.height / factor_height; ++y) {
    std::fill(sums.begin(), sums.end(), 0);
    for (size_t i = 0; i < factor_height; ++i) {
      const uint8_t* row = src.data + (y * factor_height + i) * src.row_stride;
      for (size_t x = 0; x < out_width; ++x) {
        const uint8_t* block = row + x * factor_width * C;
        for (size_t j = 0; j < factor_width; ++j) {
          for (size_t c = 0; c < C; ++c) {
            sums[x * C + c] += block[j * C + c];
          }
        }
      }
    }
    uint8_t* d = dst + y * out_width * C;
    for (size_t k = 0; k < sums.size(); ++k) {
      d[k] =
          static_cast<uint8_t>(std::lrint(static_cast<float>(sums[k]) * scale));
    }
  }
}

template <size_t C>
void downscale(
    const ImageView& src,
    int factor_height,
    int factor_width,
    uint8_t* dst) {
  if (factor_height == 2 && factor_width == 2) {
#if defined(__aarch64__) || defined(_M_ARM64)
    downscale_2x2_lanes<C>(src, dst);
#else
    if constexpr (C == 1) {
      downscale_2x2_gray(src, dst);
    } else {
      downscale_2x2_color<C>(src, dst);
    }
#endif
  } else {
    downscale_any<C>(
        src,
        static_cast<size_t>(factor_height),
        static_cast<size_t>(factor_width),
        dst);
  }
}

void downscale_checked(
    const ImageView& src,
    int factor_height,
    int factor_width,
    uint8_t* dst) {
  switch (src.channels) {
    case 1:
      return downscale<1>(src, factor_height, factor_width, dst);
    case 3:
      return downscale<3>(src, factor_height, factor_width, dst);
    default:
      return downscale<4>(src, factor_height, factor_width, dst);
  }
}

} // namespace

void downscale_area(
    const ImageView& src,
    int factor_height,
    int factor_width,
    uint8_t* dst) {
  check_factors(factor_height, factor_width);
  check_image(src, factor_height, factor_width);
  downscale_checked(src, factor_height, factor_width, dst);
}

void downscale_area_batch(
    const std::vector<DownscaleJob>& jobs,
    int factor_height,
    int factor_width,
    int num_threads) {
  check_factors(factor_height, factor_width);
  if (num_threads < 1) {
    throw std::invalid_argument(
        "The number of threads must be positive. Found: " +
        std::to_string(num_threads) + ".");
  }
  for (const auto& job : jobs) {
    check_image(job.src, factor_height, factor_width);
  }
  detail::run_parallel(jobs.size(), num_threads, [&](size_t i) {
    downscale_checked(jobs[i].src, factor_height, factor_width, jobs[i].dst);
  });
}

} // namespace spdl::core
