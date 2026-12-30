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
// NV12 and P016 (8-bit and 10-bit 4:2:0)
////////////////////////////////////////////////////////////////////////////////
// The 10-bit sample `i` of a P016 row (the value is in the 10 most
// significant bits).
__device__ inline int p016_sample(const uint8_t* row, size_t i) {
  return reinterpret_cast<const uint16_t*>(row)[i] >> 6;
}

// The sample `i` of a row of an NV12 (8 bits) or P016 (10 bits) surface.
__device__ inline int surface_sample(const uint8_t* row, size_t i, uint8_t) {
  return row[i];
}

__device__ inline int surface_sample(const uint8_t* row, size_t i, uint16_t) {
  return p016_sample(row, i);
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

// The chroma terms of the reference JPEG decoder (see
// `core::detail::YuvToRgbCoefficients::jpeg`), with 5 fractional bits.
__device__ inline int jpeg_red(int v) {
  return ((91881 * v + 32768) >> 16) * 32;
}
__device__ inline int jpeg_green(int u, int v) {
  return ((-22554 * u - 46802 * v + 32768) >> 16) * 32;
}
__device__ inline int jpeg_blue(int u) {
  return ((116130 * u + 32768) >> 16) * 32;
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
  COLOR24 rgb{};
  if (c.jpeg) {
    const int uu = u - c.c_offset, vv = v - c.c_offset;
    rgb.c.r = fixed_sat(yy + jpeg_red(vv) + kRound);
    rgb.c.g = fixed_sat(yy + jpeg_green(uu, vv) + kRound);
    rgb.c.b = fixed_sat(yy + jpeg_blue(uu) + kRound);
    return rgb;
  }
  const int us = (u - c.c_offset) * kScale;
  const int vs = (v - c.c_offset) * kScale;
  rgb.c.r = fixed_sat(yy + fixed_mul(vs, c.crv) + kRound);
  rgb.c.g =
      fixed_sat(yy + fixed_mul(us, c.cgu) + fixed_mul(vs, c.cgv) + kRound);
  rgb.c.b = fixed_sat(yy + fixed_mul(us, c.cbu) + kRound);
  return rgb;
}

// The siting of the chroma of `yuv420_to_planar_rgb24`, passed by value.
struct Siting {
  bool h_cosited;
  bool v_cosited;
};

// The chroma sample (`p` 0: U, 1: V) of the pixel `(x, y)` of a 4:2:0 frame
// of `width` x `height` pixels, with the interleaved chroma rows at `chroma`:
// the bilinear interpolation of `core::detail::ChromaUpsampling` (replicated
// when the chroma is at most 2 samples wide). As in the CPU conversion, the
// chroma of an odd width or height has `(width + 1) / 2` samples per row and
// `(height + 1) / 2` rows.
template <typename T>
__device__ inline int bilinear_chroma(
    const uint8_t* chroma,
    int pitch,
    int width,
    int height,
    Siting siting,
    int x,
    int y,
    int p) {
  const int n = (width + 1) / 2, last_row = (height + 1) / 2 - 1;
  const int k = y >> 1, kx = x >> 1;
  const auto at = [&](int cx, int r) {
    cx = min(max(cx, 0), n - 1);
    return surface_sample(
        chroma + static_cast<size_t>(r) * pitch, 2 * cx + p, T{});
  };
  if (n <= 2) {
    return at(kx, k);
  }
  // The rows and their weights (they sum to 4).
  int r1 = k, w0 = 4, w1 = 0;
  if (!siting.v_cosited) {
    r1 = (y & 1) ? min(k + 1, last_row) : max(k - 1, 0);
    w0 = 3, w1 = 1;
  } else if (y & 1) {
    r1 = min(k + 1, last_row);
    w0 = 2, w1 = 2;
  }
  const auto rows = [&](int cx) { return w0 * at(cx, k) + w1 * at(cx, r1); };
  int sum = 0;
  if (!siting.h_cosited) {
    sum = (x & 1) ? 3 * rows(kx) + rows(kx + 1) : rows(kx - 1) + 3 * rows(kx);
  } else {
    sum = (x & 1) ? 2 * rows(kx) + 2 * rows(kx + 1) : 4 * rows(kx);
  }
  return (sum + ((x & 1) ? 7 : 8)) >> 4;
}

// One thread per pixel of an NV12 (`T` = `uint8_t`) or P016 (`uint16_t`)
// surface: `height` rows of luma, then `(height + 1) / 2` rows of
// interleaved chroma, `src_pitch` bytes apart.
template <typename T, class COLOR24>
__global__ static void yuv420_to_planar_rgb24(
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height,
    Siting siting,
    core::detail::YuvToRgbCoefficients coefficients) {
  const auto ux = threadIdx.x + blockIdx.x * blockDim.x;
  const auto uy = threadIdx.y + blockIdx.y * blockDim.y;
  if (ux >= static_cast<unsigned int>(width) ||
      uy >= static_cast<unsigned int>(height)) {
    return;
  }
  // Within the frame, so they fit `int`.
  const auto x = static_cast<int>(ux), y = static_cast<int>(uy);
  const uint8_t* chroma = src + static_cast<size_t>(height) * src_pitch;
  const int u =
      bilinear_chroma<T>(chroma, src_pitch, width, height, siting, x, y, 0);
  const int v =
      bilinear_chroma<T>(chroma, src_pitch, width, height, siting, x, y, 1);
  const int luma =
      surface_sample(src + static_cast<size_t>(y) * src_pitch, x, T{});
  constexpr int kBits = sizeof(T) == 1 ? 8 : 10;
  const auto rgb =
      fixed_yuv_to_rgb_pixel<COLOR24, kBits>(luma, u, v, coefficients);
  const size_t plane = static_cast<size_t>(width) * height;
  uint8_t* out = dst + static_cast<size_t>(y) * width + x;
  for (int i = 0; i < 3; ++i) {
    out[i * plane] = rgb.v[i];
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

void yuv420_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    bool high_depth,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& coefficients,
    bool jpeg,
    core::ChromaSiting h_siting,
    core::ChromaSiting v_siting) {
  const auto c = jpeg && !high_depth
      ? core::detail::make_jpeg_yuv_to_rgb_coefficients()
      : core::detail::make_yuv_to_rgb_coefficients(
            coefficients, high_depth ? 10 : 8);
  const Siting siting{
      .h_cosited = h_siting == core::ChromaSiting::Cosited,
      .v_cosited = v_siting == core::ChromaSiting::Cosited};
  const auto dimGrid = dim3((width + 31) / 32, (height + 7) / 8);
  const auto dimBlock = dim3(32, 8);
  TRACE_EVENT("nvdec", "yuv420_to_planar_rgb");
  const auto launch = [&](auto kernel) {
    kernel<<<dimGrid, dimBlock, 0, stream>>>(
        src, src_pitch, dst, width, height, siting, c);
  };
  if (high_depth) {
    bgr ? launch(yuv420_to_planar_rgb24<uint16_t, BGR24>)
        : launch(yuv420_to_planar_rgb24<uint16_t, RGB24>);
  } else {
    bgr ? launch(yuv420_to_planar_rgb24<uint8_t, BGR24>)
        : launch(yuv420_to_planar_rgb24<uint8_t, RGB24>);
  }
  CHECK_CUDA(
      cudaPeekAtLastError(), "Failed to launch kernel yuv420_to_planar_rgb");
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
    const core::YuvToRgb& coefficients,
    bool jpeg) {
  const auto c = jpeg && !high_depth
      ? core::detail::make_jpeg_yuv_to_rgb_coefficients()
      : core::detail::make_yuv_to_rgb_coefficients(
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
