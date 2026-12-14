/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/create_info.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/codec.h"

namespace spdl::cuda::detail {

void reconfigure_decoder(
    CUvideodecoder decoder,
    const CUVIDDECODECREATEINFO& create_info) {
  CUVIDRECONFIGUREDECODERINFO reconf = {
      .ulWidth = static_cast<unsigned int>(create_info.ulWidth),
      .ulHeight = static_cast<unsigned int>(create_info.ulHeight),
      .ulTargetWidth = static_cast<unsigned int>(create_info.ulTargetWidth),
      .ulTargetHeight = static_cast<unsigned int>(create_info.ulTargetHeight),
      .ulNumDecodeSurfaces =
          static_cast<unsigned int>(create_info.ulNumDecodeSurfaces),
      .display_area =
          {
              .left = create_info.display_area.left,
              .top = create_info.display_area.top,
              .right = create_info.display_area.right,
              .bottom = create_info.display_area.bottom,
          },
      .target_rect = {
          .left = create_info.target_rect.left,
          .top = create_info.target_rect.top,
          .right = create_info.target_rect.right,
          .bottom = create_info.target_rect.bottom,
      }};
  TRACE_EVENT("nvdec", "cuvidReconfigureDecoder");
  CHECK_CU(
      cuvidReconfigureDecoder(decoder, &reconf),
      "Failed to reconfigure decoder.");
}

CUvideodecoder create_decoder(CUVIDDECODECREATEINFO* param) {
  CUvideodecoder decoder;
  TRACE_EVENT("nvdec", "cuvidCreateDecoder");
  CHECK_CU(cuvidCreateDecoder(&decoder, param), "Failed to create decoder.");
  SPDL_VLOG(9) << "Created CUvideodecoder: " << decoder;
  return decoder;
}

CUVIDDECODECREATEINFO get_create_info(
    CUvideoctxlock lock,
    CUVIDEOFORMAT* video_fmt,
    cudaVideoSurfaceFormat output_fmt,
    unsigned long max_width,
    unsigned long max_height,
    const CropArea& crop,
    int target_width,
    int target_height,
    unsigned int num_output_surfaces) {
  // SPDL_LOG(INFO) << core::detail::format(
  //    "Output sufrace format: {}", get_surface_format_name(output_fmt));

  int width = video_fmt->display_area.right - video_fmt->display_area.left -
      crop.left - crop.right;
  int height = video_fmt->display_area.bottom - video_fmt->display_area.top -
      crop.top - crop.bottom;
  if (width <= 0) {
    SPDL_FAIL(
        core::detail::format(
            "Invalid image width: {} (source width: {}, crop.left: {}, crop.right: {})",
            width,
            video_fmt->display_area.right - video_fmt->display_area.left,
            crop.left,
            crop.right));
  }
  if (height <= 0) {
    SPDL_FAIL(
        core::detail::format(
            "Invalid image height: {} (source height: {}, crop.top: {}, crop.bottom: {})",
            height,
            video_fmt->display_area.bottom - video_fmt->display_area.top,
            crop.top,
            crop.bottom));
  }

  // Note: The frame is first cropped then resized to target_width/height

  unsigned long tgt_w = target_width > 0 ? target_width : width;
  unsigned long tgt_h = target_height > 0 ? target_height : height;
  // make evan
  // target_width and target_height are already checked to be even.
  // This is for case when the native size are not even.
  /*
  if (output_fmt == cudaVideoSurfaceFormat_NV12 ||
      output_fmt == cudaVideoSurfaceFormat_P016) {
    if (tgt_w % 2) {
      tgt_w -= 1;
      LOG_FIRST_N(WARN, 1)
          << core::detail::format("Width must be even. Cropping to {}.", tgt_w);
    }
    if (tgt_h % 2) {
      tgt_h -= 1;
      LOG_FIRST_N(WARN, 1)
          << core::detail::format("Height must be even. Cropping to {}.",
  tgt_h);
    }
  }
  */
  return CUVIDDECODECREATEINFO{
      .ulWidth = video_fmt->coded_width,
      .ulHeight = video_fmt->coded_height,
      .ulNumDecodeSurfaces = video_fmt->min_num_decode_surfaces,
      .CodecType = video_fmt->codec,
      .ChromaFormat = video_fmt->chroma_format,
      .ulCreationFlags = cudaVideoCreate_PreferCUVID, // TODO: Check other flags
      .bitDepthMinus8 = video_fmt->bit_depth_luma_minus8,
      .ulIntraDecodeOnly = 0,
      .ulMaxWidth = max_width,
      .ulMaxHeight = max_height,
      .display_area =
          {.left = static_cast<short>(video_fmt->display_area.left + crop.left),
           .top = static_cast<short>(video_fmt->display_area.top + crop.top),
           .right =
               static_cast<short>(video_fmt->display_area.right - crop.right),
           .bottom = static_cast<short>(
               video_fmt->display_area.bottom - crop.bottom)},
      .OutputFormat = output_fmt,
      .DeinterlaceMode = video_fmt->progressive_sequence
          ? cudaVideoDeinterlaceMode_Weave
          : cudaVideoDeinterlaceMode_Adaptive,
      .ulTargetWidth = tgt_w,
      .ulTargetHeight = tgt_h,
      .ulNumOutputSurfaces = num_output_surfaces,
      .vidLock = lock,
      // note:
      // lock is required when using cudaVideoCreate_PreferCUDA creation flag
      .target_rect =
          {.left = 0,
           .top = 0,
           .right = static_cast<short>(tgt_w),
           .bottom = static_cast<short>(tgt_h)}
      //  The aspect ratio is 1:1 to rescaled frame.
  };
}

cudaVideoSurfaceFormat get_output_surface_format(
    CUVIDEOFORMAT* video_fmt,
    CUVIDDECODECAPS* decode_caps) {
  cudaVideoSurfaceFormat surface_format = [&]() {
    switch (video_fmt->chroma_format) {
      case cudaVideoChromaFormat_Monochrome:
      case cudaVideoChromaFormat_420:
        // The output buffers are 8-bit NV12. For high bit depth streams,
        // NVDEC converts the frames to 8 bits when it supports NV12 output.
        return cudaVideoSurfaceFormat_NV12;
      case cudaVideoChromaFormat_444:
        return video_fmt->bit_depth_luma_minus8
            ? cudaVideoSurfaceFormat_YUV444_16Bit
            : cudaVideoSurfaceFormat_YUV444;
      case cudaVideoChromaFormat_422:
        // YUV422 as output is not supported, so we use NV12
        return cudaVideoSurfaceFormat_NV12;
      default:
        SPDL_FAIL(
            core::detail::format(
                "Unsupported chroma format: {}",
                get_chroma_name(video_fmt->chroma_format)));
    }
  }();

  // Check if output format supported.
  if (decode_caps->nOutputFormatMask & (1 << surface_format)) {
    return surface_format;
  }

  // Pick a fallback option.
  if (decode_caps->nOutputFormatMask & (1 << cudaVideoSurfaceFormat_NV12)) {
    return cudaVideoSurfaceFormat_NV12;
  }
  if (decode_caps->nOutputFormatMask & (1 << cudaVideoSurfaceFormat_P016)) {
    return cudaVideoSurfaceFormat_P016;
  }
  if (decode_caps->nOutputFormatMask & (1 << cudaVideoSurfaceFormat_YUV444)) {
    return cudaVideoSurfaceFormat_YUV444;
  }
  if (decode_caps->nOutputFormatMask &
      (1 << cudaVideoSurfaceFormat_YUV444_16Bit)) {
    return cudaVideoSurfaceFormat_YUV444_16Bit;
  }
  SPDL_FAIL("No supported output format found.");
}

const char* get_surface_format_name(cudaVideoSurfaceFormat s) {
  switch (s) {
    case cudaVideoSurfaceFormat_NV12:
      return "NV12";
    case cudaVideoSurfaceFormat_P016:
      return "P016";
    case cudaVideoSurfaceFormat_YUV444:
      return "YUV444";
    case cudaVideoSurfaceFormat_YUV444_16Bit:
      return "YUV444_16Bit";
    default:
      return "Unknown";
  }
}

} // namespace spdl::cuda::detail
