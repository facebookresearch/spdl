/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/color_conversion.h"

#include "libspdl/rocm/detail/hip.h"

#include <hip/hip_runtime.h>

namespace spdl::rocm::detail {
namespace {

// The sample `i` of a row of an NV12 (8 bits) or P016 (`uint16_t`: 10 bits,
// the value in the most significant bits) plane.
__device__ inline int sample(const uint8_t* row, int i, uint8_t) {
  return row[i];
}

__device__ inline int sample(const uint8_t* row, int i, uint16_t) {
  return reinterpret_cast<const uint16_t*>(row)[i] >> 6;
}

// The fixed-point arithmetic of `core::detail::YuvToRgbCoefficients`.
__device__ inline int fixed_mul(int a, int c) {
  return (a * c + (1 << 14)) >> 15;
}

__device__ inline uint8_t fixed_sat(int v) {
  v >>= 5;
  return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// The R, G and B of a pixel, with the arithmetic of the CPU conversion for
// samples of `Bits` bits (and with `c.jpeg`, of the reference JPEG decoder).
template <int Bits>
__device__ inline void yuv_to_rgb_pixel(
    int y,
    int u,
    int v,
    const core::detail::YuvToRgbCoefficients& c,
    uint8_t (&rgb)[3]) {
  constexpr int kScale = 1 << (Bits == 8 ? 7 : 5);
  constexpr int kRound = 1 << 4;
  const int yy = fixed_mul((y - c.y_offset) * kScale, c.cy);
  int r = 0, g = 0, b = 0;
  if (c.jpeg) {
    const int uu = u - c.c_offset, vv = v - c.c_offset;
    r = ((91881 * vv + 32768) >> 16) * 32;
    g = ((-22554 * uu - 46802 * vv + 32768) >> 16) * 32;
    b = ((116130 * uu + 32768) >> 16) * 32;
  } else {
    const int us = (u - c.c_offset) * kScale;
    const int vs = (v - c.c_offset) * kScale;
    r = fixed_mul(vs, c.crv);
    g = fixed_mul(us, c.cgu) + fixed_mul(vs, c.cgv);
    b = fixed_mul(us, c.cbu);
  }
  rgb[0] = fixed_sat(yy + r + kRound);
  rgb[1] = fixed_sat(yy + g + kRound);
  rgb[2] = fixed_sat(yy + b + kRound);
}

// The siting of the chroma, passed by value.
struct Siting {
  bool h_cosited;
  bool v_cosited;
};

// The chroma sample (`p` 0: U, 1: V) of the pixel `(x, y)` of a frame of
// `width` x `height` pixels: the bilinear interpolation of
// `core::detail::ChromaUpsampling::Bilinear` (replicated when the chroma is
// at most 2 samples wide). As in the CPU conversion, the chroma of an odd
// width or height has `(width + 1) / 2` samples per row and
// `(height + 1) / 2` rows.
template <typename T>
__device__ inline int bilinear_chroma(
    const uint8_t* uv_plane,
    size_t uv_pitch,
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
    return sample(uv_plane + size_t(r) * uv_pitch, 2 * cx + p, T{});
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

// One thread per pixel.
template <typename T, bool kBgr>
__global__ void nv12_to_planar_rgb_kernel(
    const uint8_t* y_plane,
    size_t y_pitch,
    const uint8_t* uv_plane,
    size_t uv_pitch,
    uint8_t* dst,
    int width,
    int height,
    Siting siting,
    core::detail::YuvToRgbCoefficients c) {
  const auto ux = threadIdx.x + blockIdx.x * blockDim.x;
  const auto uy = threadIdx.y + blockIdx.y * blockDim.y;
  if (ux >= static_cast<unsigned int>(width) ||
      uy >= static_cast<unsigned int>(height)) {
    return;
  }
  // Within the frame, so they fit `int`.
  const auto x = static_cast<int>(ux), y = static_cast<int>(uy);
  const int u =
      bilinear_chroma<T>(uv_plane, uv_pitch, width, height, siting, x, y, 0);
  const int v =
      bilinear_chroma<T>(uv_plane, uv_pitch, width, height, siting, x, y, 1);
  const int luma = sample(y_plane + size_t(y) * y_pitch, x, T{});
  uint8_t rgb[3];
  yuv_to_rgb_pixel<sizeof(T) == 1 ? 8 : 10>(luma, u, v, c, rgb);
  const size_t plane = size_t(width) * size_t(height);
  uint8_t* out = dst + size_t(y) * size_t(width) + size_t(x);
  for (int ch = 0; ch < 3; ++ch) {
    out[size_t(kBgr ? 2 - ch : ch) * plane] = rgb[ch];
  }
}

template <typename T, bool kBgr>
void launch(
    hipStream_t stream,
    const uint8_t* y_plane,
    size_t y_pitch,
    const uint8_t* uv_plane,
    size_t uv_pitch,
    uint8_t* dst,
    int width,
    int height,
    Siting siting,
    const core::detail::YuvToRgbCoefficients& c) {
  const dim3 block{32, 8};
  const dim3 grid{
      static_cast<unsigned>((width + 31) / 32),
      static_cast<unsigned>((height + 7) / 8)};
  nv12_to_planar_rgb_kernel<T, kBgr><<<grid, block, 0, stream>>>(
      y_plane, y_pitch, uv_plane, uv_pitch, dst, width, height, siting, c);
}

} // namespace

void nv12_to_planar_rgb(
    hipStream_t stream,
    const uint8_t* y_plane,
    size_t y_pitch,
    const uint8_t* uv_plane,
    size_t uv_pitch,
    bool high_bit_depth,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const RgbConversion& conversion) {
  const auto c = conversion.jpeg && !high_bit_depth
      ? core::detail::make_jpeg_yuv_to_rgb_coefficients()
      : core::detail::make_yuv_to_rgb_coefficients(
            conversion.yuv_to_rgb, high_bit_depth ? 10 : 8);
  const Siting siting{
      .h_cosited = conversion.h_siting == core::ChromaSiting::Cosited,
      .v_cosited = conversion.v_siting == core::ChromaSiting::Cosited};
  using Fn = void (*)(
      hipStream_t,
      const uint8_t*,
      size_t,
      const uint8_t*,
      size_t,
      uint8_t*,
      int,
      int,
      Siting,
      const core::detail::YuvToRgbCoefficients&);
  const Fn fn = high_bit_depth
      ? (bgr ? launch<uint16_t, true> : launch<uint16_t, false>)
      : (bgr ? launch<uint8_t, true> : launch<uint8_t, false>);
  fn(stream,
     y_plane,
     y_pitch,
     uv_plane,
     uv_pitch,
     dst,
     width,
     height,
     siting,
     c);
  check_hip(hipGetLastError(), "nv12_to_planar_rgb");
}

} // namespace spdl::rocm::detail
