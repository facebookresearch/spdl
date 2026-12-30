/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/containers.h"

#include "libspdl/core/detail/container_ops.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/wrappers.h"
#include "libspdl/ffmpeg/packet_utils.h"

#include <string_view>
#include <utility>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/pixdesc.h>
}

namespace spdl::core::detail {
namespace {

void free_packets(AVPacket* const* packets, size_t num_packets) noexcept {
  for (size_t i = 0; i < num_packets; ++i) {
    AVPacket* p = packets[i];
    av_packet_free(&p);
  }
}

void clone_packets(
    AVPacket* const* packets,
    size_t num_packets,
    std::vector<AVPacket*>& dst) {
  for (size_t i = 0; i < num_packets; ++i) {
    AVPacketPtr clone{CHECK_AVALLOCATE(av_packet_clone(packets[i]))};
    dst.push_back(clone.get());
    (void)clone.release();
  }
}

void get_packet_data(
    AVPacket* const* packets,
    size_t num_packets,
    RawPacketData* dst) noexcept {
  for (size_t i = 0; i < num_packets; ++i) {
    dst[i] = {
        packets[i]->data,
        packets[i]->size,
        packets[i]->pts,
        is_decode_only(*packets[i])};
  }
}

AVCodecParameters* copy_codec_parameters(const AVCodecParameters* src) {
  auto dst = CHECK_AVALLOCATE(avcodec_parameters_alloc());
  const int ret = avcodec_parameters_copy(dst, src);
  if (ret < 0) {
    avcodec_parameters_free(&dst);
    CHECK_AVERROR(ret, "Failed to copy codec parameters.")
  }
  return dst;
}

void free_codec_parameters(AVCodecParameters* codecpar) noexcept {
  avcodec_parameters_free(&codecpar);
}

constexpr ContainerOps container_ops{
    .free_packets = free_packets,
    .clone_packets = clone_packets,
    .get_packet_data = get_packet_data,
    .copy_codec_parameters = copy_codec_parameters,
    .free_codec_parameters = free_codec_parameters,
    .get_decoding_groups = get_keyframe_groups,
};

void register_container_ops() {
  static const bool registered = [] {
    set_container_ops(&container_ops);
    return true;
  }();
  (void)registered;
}

CodecID to_codec_id(AVCodecID id) {
  static constexpr std::pair<AVCodecID, CodecID> ids[] = {
      {AV_CODEC_ID_MPEG1VIDEO, CodecID::MPEG1VIDEO},
      {AV_CODEC_ID_MPEG2VIDEO, CodecID::MPEG2VIDEO},
      {AV_CODEC_ID_MPEG4, CodecID::MPEG4},
      {AV_CODEC_ID_WMV3, CodecID::WMV3},
      {AV_CODEC_ID_VC1, CodecID::VC1},
      {AV_CODEC_ID_H264, CodecID::H264},
      {AV_CODEC_ID_HEVC, CodecID::HEVC},
      {AV_CODEC_ID_VP8, CodecID::VP8},
      {AV_CODEC_ID_VP9, CodecID::VP9},
      {AV_CODEC_ID_MJPEG, CodecID::MJPEG},
      {AV_CODEC_ID_AV1, CodecID::AV1},
  };
  for (const auto& [av_id, codec_id] : ids) {
    if (av_id == id) {
      return codec_id;
    }
  }
  return CodecID::Unknown;
}

} // namespace

void ContainerAccess::push_packet(PacketSeries& series, AVPacket* packet) {
  if (!packet) {
    SPDL_FAIL_INTERNAL("Packet is NULL.");
  }
  register_container_ops();
  series.reset_cache();
  series.container_.push_back(packet);
}

template <MediaType media>
Codec<media> ContainerAccess::make_codec(
    const AVCodecParameters* codecpar,
    Rational time_base,
    Rational frame_rate) {
  register_container_ops();
  Codec<media> codec;
  auto& props = codec.props_;
  props.time_base = time_base;
  props.frame_rate = frame_rate;
  if (!codecpar) {
    return codec;
  }
  codec.codecpar_ = copy_codec_parameters(codecpar);
  props.name = avcodec_get_name(codecpar->codec_id);
  props.codec_id = to_codec_id(codecpar->codec_id);
  props.bit_rate = codecpar->bit_rate;
  props.bits_per_sample = codecpar->bits_per_raw_sample;
  if constexpr (media == MediaType::Audio) {
    props.sample_rate = codecpar->sample_rate;
    props.num_channels = GET_NUM_CHANNELS(codecpar);
    const char* fmt =
        av_get_sample_fmt_name(static_cast<AVSampleFormat>(codecpar->format));
    props.sample_fmt = fmt ? fmt : "none";
    props.channel_layout = GET_CHANNEL_LAYOUT_STRING(codecpar);
  } else {
    props.width = codecpar->width;
    props.height = codecpar->height;
    const char* fmt =
        av_get_pix_fmt_name(static_cast<AVPixelFormat>(codecpar->format));
    props.pix_fmt = fmt ? fmt : "none";
    props.sample_aspect_ratio = Rational{
        codecpar->sample_aspect_ratio.num, codecpar->sample_aspect_ratio.den};
    // The deprecated YUVJ formats are full range.
    const bool yuvj = std::string_view{props.pix_fmt}.starts_with("yuvj");
    props.color_tags = {
        .matrix = codecpar->color_space,
        .range = codecpar->color_range == AVCOL_RANGE_UNSPECIFIED && yuvj
            ? AVCOL_RANGE_JPEG
            : codecpar->color_range,
        .chroma_location = codecpar->chroma_location};
  }
  return codec;
}

template AudioCodec ContainerAccess::make_codec<MediaType::Audio>(
    const AVCodecParameters*,
    Rational,
    Rational);
template VideoCodec ContainerAccess::make_codec<MediaType::Video>(
    const AVCodecParameters*,
    Rational,
    Rational);
template ImageCodec ContainerAccess::make_codec<MediaType::Image>(
    const AVCodecParameters*,
    Rational,
    Rational);

} // namespace spdl::core::detail
