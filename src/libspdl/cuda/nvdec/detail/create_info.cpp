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
    const CropArea& requested_crop,
    int target_width,
    int target_height,
    unsigned int num_output_surfaces,
    OddSize odd_size) {
  CropArea crop = requested_crop;
  int width = video_fmt->display_area.right - video_fmt->display_area.left -
      crop.left - crop.right;
  int height = video_fmt->display_area.bottom - video_fmt->display_area.top -
      crop.top - crop.bottom;
  // NV12 cannot represent an odd size: drop the last column or row.
  if (target_width <= 0 && width > 0 && width % 2) {
    if (odd_size == OddSize::Error) {
      SPDL_FAIL(
          core::detail::format(
              "The output width ({}) is odd. Crop one more column, or "
              "use `odd_size=\"crop\"`.",
              width));
    }
    SPDL_LOG_FIRST_N(WARNING, 1) << core::detail::format(
        "The output width ({}) is odd. Dropping the last column.", width);
    ++crop.right;
    --width;
  }
  if (target_height <= 0 && height > 0 && height % 2) {
    if (odd_size == OddSize::Error) {
      SPDL_FAIL(
          core::detail::format(
              "The output height ({}) is odd. Crop one more row, or use "
              "`odd_size=\"crop\"`.",
              height));
    }
    SPDL_LOG_FIRST_N(WARNING, 1) << core::detail::format(
        "The output height ({}) is odd. Dropping the last row.", height);
    ++crop.bottom;
    --height;
  }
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
      case cudaVideoChromaFormat_420:
        // 10-bit samples stay 10-bit, so that the conversion to RGB is
        // exact. For other high bit depths, NVDEC converts the frames to 8
        // bits when it supports NV12 output.
        if (video_fmt->bit_depth_luma_minus8 == 2) {
          return cudaVideoSurfaceFormat_P016;
        }
        return cudaVideoSurfaceFormat_NV12;
      case cudaVideoChromaFormat_Monochrome:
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

unsigned int get_supported_surface_formats(cudaVideoChromaFormat chroma) {
  constexpr unsigned int nv12 = 1u << cudaVideoSurfaceFormat_NV12;
  switch (chroma) {
    case cudaVideoChromaFormat_420:
      return nv12 | (1u << cudaVideoSurfaceFormat_P016);
    case cudaVideoChromaFormat_444:
      return (1u << cudaVideoSurfaceFormat_YUV444) |
          (1u << cudaVideoSurfaceFormat_YUV444_16Bit);
    default:
      return nv12;
  }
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
