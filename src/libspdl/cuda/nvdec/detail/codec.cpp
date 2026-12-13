/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/codec.h"

#include <span>
#include <stdexcept>

namespace spdl::cuda::detail {

cudaVideoCodec convert_codec_id(spdl::core::CodecID id) {
  switch (id) {
    case spdl::core::CodecID::MPEG1VIDEO:
      return cudaVideoCodec_MPEG1;
    case spdl::core::CodecID::MPEG2VIDEO:
      return cudaVideoCodec_MPEG2;
    case spdl::core::CodecID::MPEG4:
      return cudaVideoCodec_MPEG4;
    case spdl::core::CodecID::WMV3:
    case spdl::core::CodecID::VC1:
      return cudaVideoCodec_VC1;
    case spdl::core::CodecID::H264:
      return cudaVideoCodec_H264;
    case spdl::core::CodecID::HEVC:
      return cudaVideoCodec_HEVC;
    case spdl::core::CodecID::VP8:
      return cudaVideoCodec_VP8;
    case spdl::core::CodecID::VP9:
      return cudaVideoCodec_VP9;
    case spdl::core::CodecID::MJPEG:
      return cudaVideoCodec_JPEG;
    case spdl::core::CodecID::AV1:
      return cudaVideoCodec_AV1;
    default:
      throw std::domain_error("[INTERNAL ERROR] Unexpected value is provided.");
  }
}

const char* get_codec_name(cudaVideoCodec codec) {
  switch (codec) {
    case cudaVideoCodec_MPEG1:
      return "MPEG1";
    case cudaVideoCodec_MPEG2:
      return "MPEG2";
    case cudaVideoCodec_MPEG4:
      return "MPEG4";
    case cudaVideoCodec_VC1:
      return "VC1";
    case cudaVideoCodec_H264:
      return "H264";
    case cudaVideoCodec_JPEG:
      return "JPEG";
    case cudaVideoCodec_H264_SVC:
      return "H264_SVC";
    case cudaVideoCodec_H264_MVC:
      return "H264_MVC";
    case cudaVideoCodec_HEVC:
      return "HEVC";
    case cudaVideoCodec_VP8:
      return "VP8";
    case cudaVideoCodec_VP9:
      return "VP9";
    case cudaVideoCodec_AV1:
      return "AV1";
    case cudaVideoCodec_NumCodecs:
      return "NumCodecs";
    case cudaVideoCodec_YUV420:
      return "YUV420";
    case cudaVideoCodec_YV12:
      return "YV12";
    case cudaVideoCodec_NV12:
      return "NV12";
    case cudaVideoCodec_YUYV:
      return "YUYV";
    case cudaVideoCodec_UYVY:
      return "UYVY";
    default:
      return "Unknown";
  }
}

const char* get_chroma_name(cudaVideoChromaFormat chroma) {
  switch (chroma) {
    case cudaVideoChromaFormat_Monochrome:
      return "Monochrome";
    case cudaVideoChromaFormat_420:
      return "420";
    case cudaVideoChromaFormat_422:
      return "422";
    case cudaVideoChromaFormat_444:
      return "444";
    default:
      return "Unknown";
  }
}

namespace {
bool is_length_prefixed(std::string_view data) {
  size_t pos = 0;
  while (data.size() - pos >= 4) {
    const auto* p = reinterpret_cast<const unsigned char*>(data.data() + pos);
    const size_t len = (size_t{p[0]} << 24) | (size_t{p[1]} << 16) |
        (size_t{p[2]} << 8) | size_t{p[3]};
    if (len == 0 || len > data.size() - pos - 4) {
      return false;
    }
    pos += 4 + len;
  }
  return pos == data.size();
}
} // namespace

bool is_annex_b(std::string_view packet) {
  if (packet.starts_with(std::string_view{"\0\0\0\1", 4})) {
    return true;
  }
  return packet.starts_with(std::string_view{"\0\0\1", 3}) &&
      !is_length_prefixed(packet);
}

} // namespace spdl::cuda::detail
