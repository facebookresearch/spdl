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

#if defined(__x86_64__) || defined(_M_X64)
#define SPDL_DOWNSCALE_X86
#if defined(_WIN32)
#include <intrin.h>
#endif
#include <immintrin.h>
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
    if (x < out_width && out_width >= kBlock) {
      // The last pixels: one more block that ends at the end of the row. It
      // writes some pixels again, with the same values.
      x = out_width - kBlock;
      downscale_16<C>(r0 + 2 * x * C, r1 + 2 * x * C, d + x * C);
      x = out_width;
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

#ifdef SPDL_DOWNSCALE_X86
// AVX2, chosen at run time: the wheels are built for all x86-64 CPUs.
#if defined(__GNUC__) || defined(__clang__)
#define SPDL_DOWNSCALE_AVX2 __attribute__((target("avx2")))
#define SPDL_DOWNSCALE_XSAVE __attribute__((target("xsave")))
#else
// MSVC compiles AVX2 intrinsics without `/arch`.
#define SPDL_DOWNSCALE_AVX2
#define SPDL_DOWNSCALE_XSAVE
#endif

// Whether the CPU has AVX2 and the OS saves its registers.
#if defined(_WIN32)
SPDL_DOWNSCALE_XSAVE bool detect_avx2() {
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) {
    return false;
  }
  __cpuid(r, 1);
  constexpr int kOsxsave = 1 << 27;
  constexpr int kAvx = 1 << 28;
  if (!(r[2] & kOsxsave) || !(r[2] & kAvx) || (_xgetbv(0) & 0x6) != 0x6) {
    return false;
  }
  __cpuidex(r, 7, 0);
  return (r[1] >> 5) & 1;
}
#else
// GCC's and Clang's check includes the OS support (XGETBV).
bool detect_avx2() {
  return __builtin_cpu_supports("avx2") != 0;
}
#endif

bool has_avx2() {
  static const bool avx2 = detect_avx2();
  return avx2;
}

// The sums of the samples of pixel pairs in 8 RGB pixels at `p` (24 bytes):
// pairs 0-1 and 2-3 in the low lane, 4-5 and 6-7 in the high lane, each as
// R, G, B, R, G, B and two zeros (16-bit). The high lane is loaded from byte
// 8, so that no byte after the 24 is read.
SPDL_DOWNSCALE_AVX2 inline __m256i rgb_pair_sums(const uint8_t* p) {
  const __m256i v = _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)),
      1);
  // The two samples of each channel of a pair, next to each other.
  const __m256i order = _mm256_setr_epi8(
      0,
      3,
      1,
      4,
      2,
      5,
      6,
      9,
      7,
      10,
      8,
      11,
      -1,
      -1,
      -1,
      -1, // pixels 0-3
      4,
      7,
      5,
      8,
      6,
      9,
      10,
      13,
      11,
      14,
      12,
      15,
      -1,
      -1,
      -1,
      -1); // 4-7
  return _mm256_maddubs_epi16(
      _mm256_shuffle_epi8(v, order), _mm256_set1_epi8(1));
}

// 4 means from the pair sums of two rows: `(sum + 2) >> 2`.
SPDL_DOWNSCALE_AVX2 inline __m256i rgb_means(
    const uint8_t* p0,
    const uint8_t* p1) {
  const __m256i sum = _mm256_add_epi16(rgb_pair_sums(p0), rgb_pair_sums(p1));
  return _mm256_srli_epi16(_mm256_add_epi16(sum, _mm256_set1_epi16(2)), 2);
}

// 8 output pixels (24 bytes at `q`) from 16 input pixels of rows `p0`, `p1`.
SPDL_DOWNSCALE_AVX2 inline void
rgb_downscale_8(const uint8_t* p0, const uint8_t* p1, uint8_t* q) {
  // Output pixels 0-3 and 4-7 as 16-bit lanes, packed to bytes: each 64-bit
  // part has 2 pixels (6 bytes) and 2 zeros, in the order 0-1, 4-5, 2-3, 6-7.
  const __m256i packed =
      _mm256_packus_epi16(rgb_means(p0, p1), rgb_means(p0 + 24, p1 + 24));
  const __m256i ordered =
      _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
  const __m256i compact = _mm256_shuffle_epi8(
      ordered,
      _mm256_setr_epi8(
          0,
          1,
          2,
          3,
          4,
          5,
          8,
          9,
          10,
          11,
          12,
          13,
          -1,
          -1,
          -1,
          -1, //
          0,
          1,
          2,
          3,
          4,
          5,
          8,
          9,
          10,
          11,
          12,
          13,
          -1,
          -1,
          -1,
          -1));
  // 12 bytes of each lane. The 4 extra bytes of the first store are
  // overwritten by the second, which writes 12 bytes only.
  const __m128i hi = _mm256_extracti128_si256(compact, 1);
  _mm_storeu_si128(
      reinterpret_cast<__m128i*>(q), _mm256_castsi256_si128(compact));
  _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 12), hi);
  const int32_t last = _mm_extract_epi32(hi, 2);
  std::memcpy(q + 20, &last, 4);
}

SPDL_DOWNSCALE_AVX2 void downscale_2x2_rgb_avx2(
    const ImageView& src,
    uint8_t* dst) {
  constexpr size_t kBlock = 8;
  const uint8_t* const data = src.data;
  const size_t row_stride = src.row_stride;
  const size_t out_height = src.height / 2;
  const size_t out_width = src.width / 2;
  for (size_t y = 0; y < out_height; ++y) {
    const uint8_t* r0 = data + 2 * y * row_stride;
    const uint8_t* r1 = r0 + row_stride;
    uint8_t* d = dst + y * out_width * 3;
    size_t x = 0;
    for (; x + kBlock <= out_width; x += kBlock) {
      rgb_downscale_8(r0 + 6 * x, r1 + 6 * x, d + 3 * x);
    }
    if (x < out_width && out_width >= kBlock) {
      // The last pixels: one more block that ends at the end of the row. It
      // writes some pixels again, with the same values.
      x = out_width - kBlock;
      rgb_downscale_8(r0 + 6 * x, r1 + 6 * x, d + 3 * x);
      x = out_width;
    }
    for (; x < out_width; ++x) {
      for (size_t c = 0; c < 3; ++c) {
        d[3 * x + c] = mean_2x2<3>(r0, r1, 6 * x + c);
      }
    }
  }
}
#endif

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
#ifdef SPDL_DOWNSCALE_X86
      if constexpr (C == 3) {
        if (has_avx2()) {
          return downscale_2x2_rgb_avx2(src, dst);
        }
      }
#endif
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
