/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/flac_packet.h"

#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/tracing.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

#include <cstring>
#include <limits>
#include <optional>

namespace spdl::core::detail {
namespace {

bool enabled() {
  static const bool ret = !is_turned_off_by_env("SPDL_FLAC_SINGLE_PACKET");
  return ret;
}

// The position of the first frame: after "fLaC" and the metadata blocks.
std::optional<size_t> get_first_frame(std::string_view data) {
  if (data.size() < 4 || data.substr(0, 4) != "fLaC") {
    return std::nullopt;
  }
  size_t pos = 4;
  while (pos + 4 <= data.size()) {
    const auto* p = reinterpret_cast<const uint8_t*>(data.data() + pos);
    const bool last = p[0] & 0x80;
    const size_t length = (size_t{p[1]} << 16) | (size_t{p[2]} << 8) | p[3];
    pos += 4 + length;
    if (pos > data.size()) {
      return std::nullopt;
    }
    if (last) {
      return pos;
    }
  }
  return std::nullopt;
}
} // namespace

AVPacketPtr make_flac_packet(
    std::string_view data,
    const AVFormatContext* fmt_ctx,
    const AVStream* stream) {
  if (!enabled() || std::strcmp(fmt_ctx->iformat->name, "flac") != 0 ||
      stream->codecpar->codec_id != AV_CODEC_ID_FLAC || stream->duration <= 0) {
    return nullptr;
  }
  const auto start = get_first_frame(data);
  if (!start || *start >= data.size() ||
      data.size() - *start >
          static_cast<size_t>((std::numeric_limits<int>::max)())) {
    return nullptr;
  }
  TRACE_EVENT("demuxing", "make_flac_packet");
  const auto size = static_cast<int>(data.size() - *start);
  AVPacketPtr pkt{av_packet_alloc()};
  if (!pkt || av_new_packet(pkt.get(), size) < 0) {
    return nullptr;
  }
  std::memcpy(pkt->data, data.data() + *start, size);
  const int64_t start_time =
      stream->start_time == AV_NOPTS_VALUE ? 0 : stream->start_time;
  pkt->pts = start_time;
  pkt->dts = start_time;
  pkt->duration = stream->duration;
  pkt->stream_index = stream->index;
  pkt->flags |= AV_PKT_FLAG_KEY;
  return pkt;
}

} // namespace spdl::core::detail
