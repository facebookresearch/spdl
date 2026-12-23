/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/npp/detail/resize.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/npp/detail/api.h"
#include "libspdl/cuda/npp/detail/utils.h"
#include "libspdl/cuda/nvjpeg/detail/utils.h"

namespace spdl::cuda::detail {
namespace {

using ResizeFn = decltype(NppApi::nppiResize_8u_C1R_Ctx);

void resize(
    ResizeFn resize_func,
    const nvjpegImage_t& src,
    const NppiSize& src_size,
    const NppiRect& src_roi,
    nvjpegImage_t& dst,
    const NppiSize& dst_size,
    const NppiRect& dst_roi,
    const NppStreamContext& stream,
    int index = 0) {
  TRACE_EVENT("decoding", "nppiResize");
  CHECK_NPP(
      resize_func(
          src.channel[index],
          static_cast<int>(src.pitch[index]),
          src_size,
          src_roi,
          dst.channel[index],
          static_cast<int>(dst.pitch[index]),
          dst_size,
          dst_roi,
          NPPI_INTER_LANCZOS,
          stream),
      "Failed to resize the image.");
}

} // namespace

void resize_npp(
    nvjpegOutputFormat_t fmt,
    nvjpegImage_t src,
    int src_width,
    int src_height,
    nvjpegImage_t dst,
    int dst_width,
    int dst_height,
    uintptr_t stream_handle,
    int device_index,
    bool sync) {
  const NppStreamContext stream =
      get_npp_stream_context(stream_handle, device_index);
  resize_npp(
      fmt,
      src,
      src_width,
      src_height,
      dst,
      dst_width,
      dst_height,
      stream,
      sync);
}

void resize_npp(
    nvjpegOutputFormat_t fmt,
    nvjpegImage_t src,
    int src_width,
    int src_height,
    nvjpegImage_t dst,
    int dst_width,
    int dst_height,
    const NppStreamContext& stream,
    bool sync) {
  NppiSize src_size{.width = src_width, .height = src_height};
  NppiSize dst_size{.width = dst_width, .height = dst_height};

  // TODO: support ROI
  NppiRect src_roi{.x = 0, .y = 0, .width = src_width, .height = src_height};
  NppiRect dst_roi{.x = 0, .y = 0, .width = dst_width, .height = dst_height};

  switch (fmt) {
    case NVJPEG_OUTPUT_RGBI:
      [[fallthrough]];
    case NVJPEG_OUTPUT_BGRI:
      resize(
          npp_api().nppiResize_8u_C3R_Ctx,
          src,
          src_size,
          src_roi,
          dst,
          dst_size,
          dst_roi,
          stream);
      break;
    case NVJPEG_OUTPUT_Y:
      resize(
          npp_api().nppiResize_8u_C1R_Ctx,
          src,
          src_size,
          src_roi,
          dst,
          dst_size,
          dst_roi,
          stream);
      break;
    case NVJPEG_OUTPUT_RGB:
      [[fallthrough]];
    case NVJPEG_OUTPUT_BGR:
      resize(
          npp_api().nppiResize_8u_C1R_Ctx,
          src,
          src_size,
          src_roi,
          dst,
          dst_size,
          dst_roi,
          stream,
          0);
      resize(
          npp_api().nppiResize_8u_C1R_Ctx,
          src,
          src_size,
          src_roi,
          dst,
          dst_size,
          dst_roi,
          stream,
          1);
      resize(
          npp_api().nppiResize_8u_C1R_Ctx,
          src,
          src_size,
          src_roi,
          dst,
          dst_size,
          dst_roi,
          stream,
          2);
      break;
    default:
      // It should be already handled by `get_nvjpeg_output_format`
      SPDL_FAIL_INTERNAL(
          core::detail::format("Unexpected output format: {}", to_string(fmt)));
  }

  if (sync) {
    CHECK_CUDA(
        cudaStreamSynchronize(stream.hStream),
        "Failed to synchronize stream after NPP resize.");
  }
}

} // namespace spdl::cuda::detail
