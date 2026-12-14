/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/tracing.h"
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
} // namespace spdl::cuda::detail
