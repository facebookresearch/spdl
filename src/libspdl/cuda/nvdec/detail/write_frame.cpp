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
void write_p016_frame(
    CUstream stream,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height,
    const spdl::core::YuvToRgb& yuv_to_rgb) {
  const auto* s = static_cast<const uint8_t*>(src);
  auto* d = static_cast<uint8_t*>(dst);
  const int p = static_cast<int>(pitch), w = static_cast<int>(width),
            h = static_cast<int>(height);
  if (format == NvDecOutputFormat::NV12) {
    p016_to_nv12(stream, s, p, d, w, h);
    return;
  }
  p016_to_planar_rgb(
      stream, s, p, d, w, h, format == NvDecOutputFormat::BGR, yuv_to_rgb);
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
    const spdl::core::YuvToRgb& yuv_to_rgb) {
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
      yuv_to_rgb);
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
    const spdl::core::YuvToRgb& yuv_to_rgb) {
  if (surface == cudaVideoSurfaceFormat_P016) {
    write_p016_frame(
        stream, format, src, pitch, dst, width, height, yuv_to_rgb);
    return;
  }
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
        yuv_to_rgb);
    return;
  }
  switch (format) {
    case NvDecOutputFormat::NV12: {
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
      break;
    }
    case NvDecOutputFormat::RGB:
    case NvDecOutputFormat::BGR: {
      auto fn = format == NvDecOutputFormat::RGB ? nv12_to_planar_rgb
                                                 : nv12_to_planar_bgr;
      fn(stream,
         static_cast<const uint8_t*>(src),
         static_cast<int>(pitch),
         static_cast<uint8_t*>(dst),
         static_cast<int>(width),
         static_cast<int>(width),
         static_cast<int>(height),
         1,
         yuv_to_rgb);
      break;
    }
  }
}

} // namespace spdl::cuda::detail
