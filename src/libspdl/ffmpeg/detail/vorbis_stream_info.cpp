/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/vorbis_stream_info.h"

#include <array>
#include <string_view>

extern "C" {
#include <libavutil/channel_layout.h>
#include <libavutil/samplefmt.h>
}

namespace spdl::core::detail {
namespace {
// The channel layouts of the decoder, by the number of channels (Vorbis I
// specification, 4.3.9).
constexpr std::array<uint64_t, 8> kVorbisLayouts{
    AV_CH_LAYOUT_MONO,
    AV_CH_LAYOUT_STEREO,
    AV_CH_LAYOUT_SURROUND,
    AV_CH_LAYOUT_QUAD,
    AV_CH_LAYOUT_5POINT0_BACK,
    AV_CH_LAYOUT_5POINT1_BACK,
    AV_CH_LAYOUT_5POINT1 | AV_CH_BACK_CENTER,
    AV_CH_LAYOUT_7POINT1,
};

constexpr int kIdHeaderType = 1;
constexpr int kSetupHeaderType = 5;
constexpr size_t kIdHeaderSize = 30;

uint32_t read_u32le(std::span<const uint8_t> data, size_t pos) {
  return static_cast<uint32_t>(data[pos]) |
      (static_cast<uint32_t>(data[pos + 1]) << 8) |
      (static_cast<uint32_t>(data[pos + 2]) << 16) |
      (static_cast<uint32_t>(data[pos + 3]) << 24);
}

// The three headers of Xiph lacing: the number of headers minus one, the
// sizes of the first two headers (each a run of 255s and a last byte), then
// the headers.
std::optional<std::array<std::span<const uint8_t>, 3>> split_headers(
    std::span<const uint8_t> data) {
  if (data.empty() || data[0] != 2) {
    return std::nullopt;
  }
  size_t pos = 1;
  std::array<size_t, 2> sizes{};
  for (auto& size : sizes) {
    while (pos < data.size() && data[pos] == 255) {
      size += 255;
      ++pos;
    }
    if (pos >= data.size()) {
      return std::nullopt;
    }
    size += data[pos++];
  }
  if (sizes[0] + sizes[1] >= data.size() - pos) {
    return std::nullopt;
  }
  const auto id = data.subspan(pos, sizes[0]);
  const auto comment = data.subspan(pos + sizes[0], sizes[1]);
  const auto setup = data.subspan(pos + sizes[0] + sizes[1]);
  return std::array{id, comment, setup};
}
} // namespace

std::optional<VorbisStreamParameters> parse_vorbis_stream_parameters(
    std::span<const uint8_t> extradata) {
  const auto headers = split_headers(extradata);
  if (!headers) {
    return std::nullopt;
  }
  const auto id = (*headers)[0];
  const auto setup = (*headers)[2];
  if (id.size() < kIdHeaderSize || id[0] != kIdHeaderType ||
      std::string_view(reinterpret_cast<const char*>(id.data() + 1), 6) !=
          "vorbis" ||
      setup.empty() || setup[0] != kSetupHeaderType) {
    return std::nullopt;
  }
  const int num_channels = id[11];
  const uint32_t sample_rate = read_u32le(id, 12);
  // The block sizes (exponents of two) and the framing flag.
  const int bl0 = id[28] & 0x0F;
  const int bl1 = id[28] >> 4;
  if (num_channels < 1 ||
      num_channels > static_cast<int>(kVorbisLayouts.size()) ||
      sample_rate == 0 || sample_rate > INT32_MAX || bl0 < 6 || bl1 > 13 ||
      bl1 < bl0 || !(id[29] & 1)) {
    return std::nullopt;
  }
  return VorbisStreamParameters{
      .num_channels = num_channels,
      .sample_rate = static_cast<int>(sample_rate)};
}

int fill_vorbis_stream_info(AVFormatContext* fmt_ctx) {
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 24, 100)
  if (std::string_view{fmt_ctx->iformat->name} != "ogg" ||
      fmt_ctx->nb_streams != 1) {
    return -1;
  }
  AVStream* st = fmt_ctx->streams[0];
  AVCodecParameters* par = st->codecpar;
  if (par->codec_id != AV_CODEC_ID_VORBIS || !fmt_ctx->pb ||
      !(fmt_ctx->pb->seekable & AVIO_SEEKABLE_NORMAL) ||
      st->duration == AV_NOPTS_VALUE || st->start_time == AV_NOPTS_VALUE ||
      par->extradata_size <= 0) {
    return -1;
  }
  const auto p = parse_vorbis_stream_parameters(
      {par->extradata, static_cast<size_t>(par->extradata_size)});
  if (!p || p->num_channels != par->ch_layout.nb_channels ||
      p->sample_rate != par->sample_rate) {
    return -1;
  }
  AVChannelLayout layout{};
  if (av_channel_layout_from_mask(
          &layout, kVorbisLayouts[static_cast<size_t>(p->num_channels - 1)]) <
      0) {
    return -1;
  }
  av_channel_layout_uninit(&par->ch_layout);
  par->ch_layout = layout;
  par->format = AV_SAMPLE_FMT_FLTP;
  return 0;
#else
  (void)fmt_ctx;
  return -1;
#endif
}

} // namespace spdl::core::detail
