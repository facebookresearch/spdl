/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/tracing.h"
#include "libspdl/core/detail/yuv_to_rgb.h"
#include "libspdl/cuda/detail/color_conversion.h"
#include "libspdl/cuda/detail/utils.h"

#include <cstdint>

namespace spdl::cuda::detail {
namespace {
__device__ static uint8_t clamp8(float x) {
  return x < 0.0f ? 0 : (x > 255.0f ? 255 : static_cast<uint8_t>(x));
}

template <class COLOR24>
__device__ inline COLOR24
yuv_to_rgb_pixel(uint8_t y, uint8_t u, uint8_t v, const core::YuvToRgb& c) {
  const auto& mat = c.m;
  float fy = static_cast<float>(y) - c.y_offset,
        fu = static_cast<float>(static_cast<int>(u) - 128),
        fv = static_cast<float>(static_cast<int>(v) - 128);
  COLOR24 rgb{};
  rgb.c.r = clamp8(mat[0][0] * fy + mat[0][1] * fu + mat[0][2] * fv);
  rgb.c.g = clamp8(mat[1][0] * fy + mat[1][1] * fu + mat[1][2] * fv);
  rgb.c.b = clamp8(mat[2][0] * fy + mat[2][1] * fu + mat[2][2] * fv);
  return rgb;
}

// New batched kernel for processing multiple frames in a single launch
template <class COLOR24>
__global__ static void nv12_to_planar_rgb24(
    const uint8_t* yuv_ptr,
    int yuv_pitch,
    uint8_t* rgb_ptr,
    int rgb_pitch,
    int width,
    int height,
    core::YuvToRgb coefficients) {
  int x = (threadIdx.x + blockIdx.x * blockDim.x) * 2;
  int y = (threadIdx.y + blockIdx.y * blockDim.y) * 2;
  auto frame_idx = blockIdx.z;

  if (x + 1 >= width || y + 1 >= height) {
    return;
  }

  size_t nv12_frame_size = (height + height / 2) * width;
  size_t rgb_frame_size = 3 * height * width;

  const uint8_t* frame_yuv = yuv_ptr + frame_idx * nv12_frame_size;
  uint8_t* frame_rgb = rgb_ptr + frame_idx * rgb_frame_size;

  const uint8_t* y00 = frame_yuv + y * yuv_pitch + x;
  const uint8_t* y01 = y00 + 1;
  const uint8_t* y10 = y00 + yuv_pitch;
  const uint8_t* y11 = y10 + 1;

  const uint8_t* u = frame_yuv + ((height + y / 2) * yuv_pitch) + x;
  const uint8_t* v = u + 1;

  const auto& c = coefficients;
  auto rgb00 = yuv_to_rgb_pixel<COLOR24>(*y00, *u, *v, c),
       rgb01 = yuv_to_rgb_pixel<COLOR24>(*y01, *u, *v, c),
       rgb10 = yuv_to_rgb_pixel<COLOR24>(*y10, *u, *v, c),
       rgb11 = yuv_to_rgb_pixel<COLOR24>(*y11, *u, *v, c);

  frame_rgb += x + y * rgb_pitch;
  for (int i = 0; i < 3; ++i) {
    *frame_rgb = rgb00.v[i];
    *(frame_rgb + 1) = rgb01.v[i];
    *(frame_rgb + rgb_pitch) = rgb10.v[i];
    *(frame_rgb + rgb_pitch + 1) = rgb11.v[i];
    frame_rgb += height * rgb_pitch;
  }
}

union BGR24 {
  uint8_t v[3];
  struct {
    uint8_t b, g, r;
  } c;
};

union RGB24 {
  uint8_t v[3];
  struct {
    uint8_t r, g, b;
  } c;
};

////////////////////////////////////////////////////////////////////////////////
// P016 (10-bit 4:2:0)
////////////////////////////////////////////////////////////////////////////////
// The weights of `core::detail::kChromaTaps`, passed to the kernel by value.
struct ChromaTaps {
  int w[2][4];
};

constexpr ChromaTaps make_chroma_taps() {
  ChromaTaps ret{};
  for (int p = 0; p < 2; ++p) {
    for (int t = 0; t < 4; ++t) {
      ret.w[p][t] = core::detail::kChromaTaps[p][t];
    }
  }
  return ret;
}

constexpr ChromaTaps kChromaTaps = make_chroma_taps();

constexpr int kMax10 = 1023;

// The 10-bit sample `i` of a P016 row (the value is in the 10 most
// significant bits).
__device__ inline int p016_sample(const uint8_t* row, size_t i) {
  return reinterpret_cast<const uint16_t*>(row)[i] >> 6;
}

// The chroma sample `i` (U or V) of the interleaved chroma rows `r`,
// interpolated with the weights `w`, with the arithmetic of
// `core::detail::kChromaTermBits`.
__device__ inline int
interpolate(const uint8_t* const* r, const int* w, int i) {
  using core::detail::kChromaTapBits;
  using core::detail::kChromaTermBits;
  int sum = 1 << (kChromaTermBits - 1);
  for (int t = 0; t < 4; ++t) {
    sum += (p016_sample(r[t], i) * w[t]) >> (kChromaTapBits - kChromaTermBits);
  }
  sum >>= kChromaTermBits;
  return sum < 0 ? 0 : (sum > kMax10 ? kMax10 : sum);
}

// The fixed-point conversion of `core::detail::YuvToRgbCoefficients`, for
// samples of `Bits` bits (8 or 10): the same integer arithmetic as the CPU
// conversion, so the result is the same.
__device__ inline int fixed_mul(int a, int c) {
  return (a * c + (1 << 14)) >> 15;
}

__device__ inline uint8_t fixed_sat(int v) {
  v >>= 5;
  return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

template <class COLOR24, int Bits>
__device__ inline COLOR24 fixed_yuv_to_rgb_pixel(
    int y,
    int u,
    int v,
    const core::detail::YuvToRgbCoefficients& c) {
  // The samples, shifted to span 15 bits.
  constexpr int kScale = 1 << (Bits == 8 ? 7 : 5);
  constexpr int kRound = 1 << 4;
  const int yy = fixed_mul((y - c.y_offset) * kScale, c.cy);
  const int us = (u - c.c_offset) * kScale;
  const int vs = (v - c.c_offset) * kScale;
  COLOR24 rgb{};
  rgb.c.r = fixed_sat(yy + fixed_mul(vs, c.crv) + kRound);
  rgb.c.g =
      fixed_sat(yy + fixed_mul(us, c.cgu) + fixed_mul(vs, c.cgv) + kRound);
  rgb.c.b = fixed_sat(yy + fixed_mul(us, c.cbu) + kRound);
  return rgb;
}

// One thread per 2x2 block. The chroma rows `k - 2` to `k + 2` (the rows
// beyond the edges repeat the edge rows) give the chroma of the luma rows
// `2k` and `2k + 1`; horizontally, a chroma sample applies to its two pixels.
template <class COLOR24>
__global__ static void p016_to_planar_rgb24(
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height,
    ChromaTaps taps,
    core::detail::YuvToRgbCoefficients coefficients) {
  const int x = (threadIdx.x + blockIdx.x * blockDim.x) * 2;
  const int y = (threadIdx.y + blockIdx.y * blockDim.y) * 2;
  if (x + 1 >= width || y + 1 >= height) {
    return;
  }
  const int k = y / 2, ch = height / 2;
  const uint8_t* chroma = src + static_cast<size_t>(height) * src_pitch;
  const uint8_t* rows[5];
  for (int t = 0; t < 5; ++t) {
    const int r = min(max(k - 2 + t, 0), ch - 1);
    rows[t] = chroma + static_cast<size_t>(r) * src_pitch;
  }
  const size_t plane = static_cast<size_t>(width) * height;
  for (int dy = 0; dy < 2; ++dy) {
    const int u = interpolate(rows + dy, taps.w[dy], x);
    const int v = interpolate(rows + dy, taps.w[dy], x + 1);
    const uint8_t* luma = src + static_cast<size_t>(y + dy) * src_pitch;
    uint8_t* out = dst + static_cast<size_t>(y + dy) * width + x;
    for (int dx = 0; dx < 2; ++dx) {
      const auto rgb = fixed_yuv_to_rgb_pixel<COLOR24, 10>(
          p016_sample(luma, x + dx), u, v, coefficients);
      for (int i = 0; i < 3; ++i) {
        out[i * plane + dx] = rgb.v[i];
      }
    }
  }
}

// One thread per 2x2 block: each 10-bit sample rounded to 8 bits.
__global__ static void p016_to_nv12_kernel(
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height) {
  const int x = (threadIdx.x + blockIdx.x * blockDim.x) * 2;
  const int y = (threadIdx.y + blockIdx.y * blockDim.y) * 2;
  if (x + 1 >= width || y + 1 >= height) {
    return;
  }
  const auto to8 = [](int v) {
    v = (v + 2) >> 2;
    return static_cast<uint8_t>(v > 255 ? 255 : v);
  };
  // The luma rows `y` and `y + 1`, then the chroma row `y / 2`.
  const int rows[3] = {y, y + 1, height + y / 2};
  for (const int r : rows) {
    const uint8_t* in = src + static_cast<size_t>(r) * src_pitch;
    uint8_t* out = dst + static_cast<size_t>(r) * width + x;
    out[0] = to8(p016_sample(in, x));
    out[1] = to8(p016_sample(in, x + 1));
  }
}

////////////////////////////////////////////////////////////////////////////////
// Planar 4:4:4 (8 or 16 bits)
////////////////////////////////////////////////////////////////////////////////
// The sample `i` of a 4:4:4 row: 8 bits, or 10 bits from a 16-bit sample with
// the value in its most significant bits.
__device__ inline int yuv444_sample(const uint8_t* row, size_t i, uint8_t) {
  return row[i];
}

__device__ inline int yuv444_sample(const uint8_t* row, size_t i, uint16_t) {
  return p016_sample(row, i);
}

// The bits of the samples that `yuv444_sample` returns.
template <typename T>
constexpr int kSampleBits = sizeof(T) == 1 ? 8 : 10;

// One thread per pixel. The three planes are `height` rows of `src_pitch`
// bytes, one after another.
template <typename T, class COLOR24>
__global__ static void yuv444_to_planar_rgb24(
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height,
    core::detail::YuvToRgbCoefficients coefficients) {
  const auto x = threadIdx.x + blockIdx.x * blockDim.x;
  const auto y = threadIdx.y + blockIdx.y * blockDim.y;
  if (x >= static_cast<unsigned int>(width) ||
      y >= static_cast<unsigned int>(height)) {
    return;
  }
  const size_t plane = static_cast<size_t>(src_pitch) * height;
  const uint8_t* row = src + static_cast<size_t>(y) * src_pitch;
  const auto sample = [&](int p) {
    return yuv444_sample(row + p * plane, x, T{});
  };
  const auto rgb = fixed_yuv_to_rgb_pixel<COLOR24, kSampleBits<T>>(
      sample(0), sample(1), sample(2), coefficients);
  const size_t out_plane = static_cast<size_t>(width) * height;
  uint8_t* out = dst + static_cast<size_t>(y) * width + x;
  for (int i = 0; i < 3; ++i) {
    out[i * out_plane] = rgb.v[i];
  }
}

// One thread per 2x2 block: the luma samples, and the mean of the four
// chroma samples of each plane, rounded to 8 bits.
template <typename T>
__global__ static void yuv444_to_nv12_kernel(
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height) {
  const int x = (threadIdx.x + blockIdx.x * blockDim.x) * 2;
  const int y = (threadIdx.y + blockIdx.y * blockDim.y) * 2;
  if (x + 1 >= width || y + 1 >= height) {
    return;
  }
  constexpr int kExtra = kSampleBits<T> - 8;
  // The sum of `1 << log2_n` samples, rounded to 8 bits.
  const auto to8 = [](int sum, int log2_n) {
    const int shift = kExtra + log2_n;
    const int v = shift ? (sum + (1 << (shift - 1))) >> shift : sum;
    return static_cast<uint8_t>(v > 255 ? 255 : v);
  };
  const size_t plane = static_cast<size_t>(src_pitch) * height;
  const auto at = [&](int p, int dy, int dx) {
    const uint8_t* row =
        src + p * plane + static_cast<size_t>(y + dy) * src_pitch;
    return yuv444_sample(row, x + dx, T{});
  };
  for (int dy = 0; dy < 2; ++dy) {
    uint8_t* out = dst + static_cast<size_t>(y + dy) * width + x;
    out[0] = to8(at(0, dy, 0), 0);
    out[1] = to8(at(0, dy, 1), 0);
  }
  uint8_t* uv = dst + static_cast<size_t>(height + y / 2) * width + x;
  for (int p = 1; p < 3; ++p) {
    uv[p - 1] = to8(at(p, 0, 0) + at(p, 0, 1) + at(p, 1, 0) + at(p, 1, 1), 2);
  }
}
} // namespace

void nv12_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int dst_pitch,
    int width,
    int height,
    int num_frames,
    const core::YuvToRgb& coefficients) {
  auto dimGrid = dim3((width + 63) / 64, (height + 3) / 4, num_frames);
  auto dimBlock = dim3(32, 2);
  TRACE_EVENT("nvdec", "nv12_to_planar_rgb");
  nv12_to_planar_rgb24<RGB24><<<dimGrid, dimBlock, 0, stream>>>(
      src, src_pitch, dst, dst_pitch, width, height, coefficients);
  CHECK_CUDA(
      cudaPeekAtLastError(),
      "Failed to launch kernel nv12_to_planar_rgb<RGB24>");
}

void nv12_to_planar_bgr(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int dst_pitch,
    int width,
    int height,
    int num_frames,
    const core::YuvToRgb& coefficients) {
  auto dimGrid = dim3((width + 63) / 64, (height + 3) / 4, num_frames);
  auto dimBlock = dim3(32, 2);
  TRACE_EVENT("nvdec", "nv12_to_planar_bgr");
  nv12_to_planar_rgb24<BGR24><<<dimGrid, dimBlock, 0, stream>>>(
      src, src_pitch, dst, dst_pitch, width, height, coefficients);
  CHECK_CUDA(
      cudaPeekAtLastError(),
      "Failed to launch kernel nv12_to_planar_bgr<BGR24>");
}

void p016_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& coefficients) {
  const auto c = core::detail::make_yuv_to_rgb_coefficients(coefficients, 10);
  const auto dimGrid = dim3((width + 63) / 64, (height + 7) / 8);
  const auto dimBlock = dim3(32, 4);
  TRACE_EVENT("nvdec", "p016_to_planar_rgb");
  if (bgr) {
    p016_to_planar_rgb24<BGR24><<<dimGrid, dimBlock, 0, stream>>>(
        src, src_pitch, dst, width, height, kChromaTaps, c);
  } else {
    p016_to_planar_rgb24<RGB24><<<dimGrid, dimBlock, 0, stream>>>(
        src, src_pitch, dst, width, height, kChromaTaps, c);
  }
  CHECK_CUDA(
      cudaPeekAtLastError(), "Failed to launch kernel p016_to_planar_rgb");
}

void p016_to_nv12(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height) {
  const auto dimGrid = dim3((width + 63) / 64, (height + 7) / 8);
  const auto dimBlock = dim3(32, 4);
  TRACE_EVENT("nvdec", "p016_to_nv12");
  p016_to_nv12_kernel<<<dimGrid, dimBlock, 0, stream>>>(
      src, src_pitch, dst, width, height);
  CHECK_CUDA(cudaPeekAtLastError(), "Failed to launch kernel p016_to_nv12");
}

void yuv444_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    bool high_depth,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& coefficients) {
  const auto c = core::detail::make_yuv_to_rgb_coefficients(
      coefficients, high_depth ? 10 : 8);
  const auto dimGrid = dim3((width + 31) / 32, (height + 7) / 8);
  const auto dimBlock = dim3(32, 8);
  TRACE_EVENT("nvdec", "yuv444_to_planar_rgb");
  const auto launch = [&](auto kernel) {
    kernel<<<dimGrid, dimBlock, 0, stream>>>(
        src, src_pitch, dst, width, height, c);
  };
  if (high_depth) {
    bgr ? launch(yuv444_to_planar_rgb24<uint16_t, BGR24>)
        : launch(yuv444_to_planar_rgb24<uint16_t, RGB24>);
  } else {
    bgr ? launch(yuv444_to_planar_rgb24<uint8_t, BGR24>)
        : launch(yuv444_to_planar_rgb24<uint8_t, RGB24>);
  }
  CHECK_CUDA(
      cudaPeekAtLastError(), "Failed to launch kernel yuv444_to_planar_rgb");
}

void yuv444_to_nv12(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    bool high_depth,
    uint8_t* dst,
    int width,
    int height) {
  const auto dimGrid = dim3((width + 63) / 64, (height + 15) / 16);
  const auto dimBlock = dim3(32, 8);
  TRACE_EVENT("nvdec", "yuv444_to_nv12");
  if (high_depth) {
    yuv444_to_nv12_kernel<uint16_t>
        <<<dimGrid, dimBlock, 0, stream>>>(src, src_pitch, dst, width, height);
  } else {
    yuv444_to_nv12_kernel<uint8_t>
        <<<dimGrid, dimBlock, 0, stream>>>(src, src_pitch, dst, width, height);
  }
  CHECK_CUDA(cudaPeekAtLastError(), "Failed to launch kernel yuv444_to_nv12");
}
} // namespace spdl::cuda::detail
