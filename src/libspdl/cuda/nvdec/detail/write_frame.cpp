/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/write_frame.h"

#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/color_conversion.h"
#include "libspdl/cuda/detail/utils.h"

namespace spdl::cuda::detail {

namespace {
void write_yuv420_rgb(
    CUstream stream,
    bool high_depth,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height,
    const RgbConversion& c) {
  yuv420_to_planar_rgb(
      stream,
      static_cast<const uint8_t*>(src),
      static_cast<int>(pitch),
      high_depth,
      static_cast<uint8_t*>(dst),
      static_cast<int>(width),
      static_cast<int>(height),
      format == NvDecOutputFormat::BGR,
      c.yuv_to_rgb,
      c.jpeg,
      c.h_siting,
      c.v_siting);
}

void write_yuv444_frame(
    CUstream stream,
    bool high_depth,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height,
    const RgbConversion& c) {
  const auto* s = static_cast<const uint8_t*>(src);
  auto* d = static_cast<uint8_t*>(dst);
  const int p = static_cast<int>(pitch), w = static_cast<int>(width),
            h = static_cast<int>(height);
  if (format == NvDecOutputFormat::NV12) {
    yuv444_to_nv12(stream, s, p, high_depth, d, w, h);
    return;
  }
  yuv444_to_planar_rgb(
      stream,
      s,
      p,
      high_depth,
      d,
      w,
      h,
      format == NvDecOutputFormat::BGR,
      c.yuv_to_rgb,
      c.jpeg);
}
} // namespace

void write_frame(
    CUstream stream,
    cudaVideoSurfaceFormat surface,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height,
    const RgbConversion& conversion) {
  const bool p016 = surface == cudaVideoSurfaceFormat_P016;
  if (surface == cudaVideoSurfaceFormat_YUV444 ||
      surface == cudaVideoSurfaceFormat_YUV444_16Bit) {
    write_yuv444_frame(
        stream,
        surface == cudaVideoSurfaceFormat_YUV444_16Bit,
        format,
        src,
        pitch,
        dst,
        width,
        height,
        conversion);
    return;
  }
  if (format != NvDecOutputFormat::NV12) {
    write_yuv420_rgb(
        stream, p016, format, src, pitch, dst, width, height, conversion);
    return;
  }
  if (p016) {
    p016_to_nv12(
        stream,
        static_cast<const uint8_t*>(src),
        static_cast<int>(pitch),
        static_cast<uint8_t*>(dst),
        static_cast<int>(width),
        static_cast<int>(height));
    return;
  }
  CUDA_MEMCPY2D cfg{
      .srcXInBytes = 0,
      .srcY = 0,
      .srcMemoryType = CU_MEMORYTYPE_DEVICE,
      .srcHost = nullptr,
      .srcDevice = reinterpret_cast<CUdeviceptr>(src),
      .srcArray = nullptr,
      .srcPitch = pitch,

      .dstXInBytes = 0,
      .dstY = 0,
      .dstMemoryType = CU_MEMORYTYPE_DEVICE,
      .dstHost = nullptr,
      .dstDevice = reinterpret_cast<CUdeviceptr>(dst),
      .dstArray = nullptr,
      .dstPitch = width,

      .WidthInBytes = width,
      .Height = height + height / 2,
  };
  TRACE_EVENT("nvdec", "cuMemcpy2DAsync");
  CHECK_CU(cuMemcpy2DAsync(&cfg, stream), "Failed to copy a frame.");
}

} // namespace spdl::cuda::detail
