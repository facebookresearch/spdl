/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvdec/caps.h>

#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/create_info.h"
#include "libspdl/cuda/nvdec/detail/decoder_pool.h"

#include <array>
#include <utility>

namespace spdl::cuda {
namespace {
using detail::get_supported_surface_formats;
using detail::get_surface_format_name;

// The codecs that SPDL sends to NVDEC (see `check_codec` of
// `decoders.cpp`), by their FFmpeg names.
constexpr std::array<std::pair<cudaVideoCodec, const char*>, 9> kCodecs{{
    {cudaVideoCodec_MPEG1, "mpeg1video"},
    {cudaVideoCodec_MPEG2, "mpeg2video"},
    {cudaVideoCodec_VC1, "vc1"},
    {cudaVideoCodec_H264, "h264"},
    {cudaVideoCodec_HEVC, "hevc"},
    {cudaVideoCodec_VP8, "vp8"},
    {cudaVideoCodec_VP9, "vp9"},
    {cudaVideoCodec_JPEG, "mjpeg"},
    {cudaVideoCodec_AV1, "av1"},
}};

constexpr std::array<std::pair<cudaVideoChromaFormat, const char*>, 4>
    kChromaFormats{{
        {cudaVideoChromaFormat_Monochrome, "4:0:0"},
        {cudaVideoChromaFormat_420, "4:2:0"},
        {cudaVideoChromaFormat_422, "4:2:2"},
        {cudaVideoChromaFormat_444, "4:4:4"},
    }};

constexpr std::array<cudaVideoSurfaceFormat, 4> kSurfaceFormats{
    cudaVideoSurfaceFormat_NV12,
    cudaVideoSurfaceFormat_P016,
    cudaVideoSurfaceFormat_YUV444,
    cudaVideoSurfaceFormat_YUV444_16Bit,
};

NvDecCaps
to_caps(const CUVIDDECODECAPS& c, const char* codec, const char* chroma) {
  NvDecCaps ret{
      .codec = codec,
      .chroma_format = chroma,
      .bit_depth = static_cast<int>(c.nBitDepthMinus8) + 8,
      .supported = c.bIsSupported != 0,
      .num_engines = c.nNumNVDECs,
      .min_width = c.nMinWidth,
      .min_height = c.nMinHeight,
      .max_width = static_cast<int>(c.nMaxWidth),
      .max_height = static_cast<int>(c.nMaxHeight),
      .max_macroblocks = c.nMaxMBCount};
  for (auto f : kSurfaceFormats) {
    if (c.nOutputFormatMask & (1u << f)) {
      ret.output_formats.emplace_back(get_surface_format_name(f));
    }
  }
  // The same test as `CudaVideoDecoders::supports`, without the size.
  ret.spdl_supported = ret.supported &&
      (c.nOutputFormatMask & get_supported_surface_formats(c.eChromaFormat));
  return ret;
}
} // namespace

std::vector<NvDecCaps> get_nvdec_caps(int device_index) {
  detail::DeviceState device{device_index};
  detail::CUDAContextPushGuard guard{device_index};
  std::vector<NvDecCaps> ret;
  for (const auto& [codec, codec_name] : kCodecs) {
    for (const auto& [chroma, chroma_name] : kChromaFormats) {
      for (unsigned int depth_minus8 : {0u, 2u, 4u}) {
        ret.push_back(to_caps(
            device.get_caps(codec, chroma, depth_minus8),
            codec_name,
            chroma_name));
      }
    }
  }
  return ret;
}

} // namespace spdl::cuda
