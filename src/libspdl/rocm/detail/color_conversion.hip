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

__device__ inline uint8_t clamp8(float x) {
  return x < 0.0f ? 0 : (x > 255.0f ? 255 : static_cast<uint8_t>(x));
}

// `m[0] * y + m[1] * u + m[2] * v` with the roundings of libspdl_cuda's kernel
// (as nvcc contracts it), written out so that the compiler cannot reorder it.
__device__ inline uint8_t
yuv_to_channel(const float (&m)[3], float fy, float fu, float fv) {
  return clamp8(__fmaf_rn(m[2], fv, __fmaf_rn(m[1], fu, __fmul_rn(m[0], fy))));
}

template <typename T>
__device__ inline uint8_t sample8(const uint8_t* row, int i) {
  if constexpr (sizeof(T) == 1) {
    return row[i];
  } else {
    return static_cast<uint8_t>(reinterpret_cast<const T*>(row)[i] >> 8);
  }
}

// Each thread converts 2x2 pixels, which share one chroma sample.
template <typename T, bool kBgr>
__global__ void nv12_to_planar_rgb_kernel(
    const uint8_t* y_plane,
    size_t y_pitch,
    const uint8_t* uv_plane,
    size_t uv_pitch,
    uint8_t* dst,
    int width,
    int height,
    core::YuvToRgb c) {
  const int x = (threadIdx.x + blockIdx.x * blockDim.x) * 2;
  const int y = (threadIdx.y + blockIdx.y * blockDim.y) * 2;
  if (x + 1 >= width || y + 1 >= height) {
    return;
  }
  const uint8_t* row0 = y_plane + size_t(y) * y_pitch;
  const uint8_t* row1 = row0 + y_pitch;
  const uint8_t* uv = uv_plane + size_t(y / 2) * uv_pitch;
  const float fu = (int)sample8<T>(uv, x) - 128;
  const float fv = (int)sample8<T>(uv, x + 1) - 128;
  const uint8_t luma[4] = {
      sample8<T>(row0, x),
      sample8<T>(row0, x + 1),
      sample8<T>(row1, x),
      sample8<T>(row1, x + 1)};
  const size_t offset[4] = {0, 1, size_t(width), size_t(width) + 1};
  const size_t plane = size_t(width) * size_t(height);
  uint8_t* out = dst + size_t(y) * size_t(width) + size_t(x);
  // R, G and B are computed the same way for both orders; only the planes
  // they are stored to differ.
  // The same coefficients and arithmetic as libspdl_cuda's
  // `nv12_to_planar_rgb`, so that the two produce the same RGB from the same
  // NV12.
  for (int ch = 0; ch < 3; ++ch) {
    uint8_t* p = out + size_t(kBgr ? 2 - ch : ch) * plane;
    for (int i = 0; i < 4; ++i) {
      p[offset[i]] =
          yuv_to_channel(c.m[ch], float(luma[i]) - c.y_offset, fu, fv);
    }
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
    const core::YuvToRgb& c) {
  const dim3 block{32, 2};
  const dim3 grid{
      static_cast<unsigned>((width + 63) / 64),
      static_cast<unsigned>((height + 3) / 4)};
  nv12_to_planar_rgb_kernel<T, kBgr><<<grid, block, 0, stream>>>(
      y_plane, y_pitch, uv_plane, uv_pitch, dst, width, height, c);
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
    const core::YuvToRgb& yuv_to_rgb) {
  using Fn = void (*)(
      hipStream_t,
      const uint8_t*,
      size_t,
      const uint8_t*,
      size_t,
      uint8_t*,
      int,
      int,
      const core::YuvToRgb&);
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
     yuv_to_rgb);
  check_hip(hipGetLastError(), "nv12_to_planar_rgb");
}

} // namespace spdl::rocm::detail
