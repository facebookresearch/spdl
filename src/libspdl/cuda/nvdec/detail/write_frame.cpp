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
// Matrix coefficients of the RGB/BGR conversion. (BT.709, the default of
// `nv12_to_planar_rgb`.)
constexpr int kMatrixCoefficients = 1;
} // namespace

void write_frame(
    CUstream stream,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height) {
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
         kMatrixCoefficients);
      break;
    }
  }
}

} // namespace spdl::cuda::detail
