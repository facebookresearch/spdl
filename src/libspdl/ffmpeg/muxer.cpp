/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/muxer.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/muxer.h"
#include "libspdl/ffmpeg/detail/rational.h"

#include <iterator>
#include <string_view>

namespace spdl::core {

Muxer::Muxer(const std::string& uri, const std::optional<std::string>& muxer)
    : pImpl_(std::make_unique<detail::MuxerImpl>(uri, muxer)) {}

Muxer::~Muxer() = default;

template <MediaType media>
  requires TemporalMedia<media>
EncoderPtr<media> Muxer::add_encode_stream(
    const EncodeConfigBase<media>& codec_config,
    const std::optional<std::string>& encoder,
    const std::optional<OptionDict>& encoder_config) {
  auto p = pImpl_->add_encode_stream(codec_config, encoder, encoder_config);
  types_.push_back(media);
  return std::make_unique<Encoder<media>>(std::move(p));
}

template AudioEncoderPtr Muxer::add_encode_stream(
    const AudioEncodeConfig& codec_config,
    const std::optional<std::string>& encoder,
    const std::optional<OptionDict>& encoder_config);
template VideoEncoderPtr Muxer::add_encode_stream(
    const VideoEncodeConfig& codec_config,
    const std::optional<std::string>& encoder,
    const std::optional<OptionDict>& encoder_config);

template <MediaType media>
  requires TemporalMedia<media>
void Muxer::add_remux_stream(const Codec<media>& codec) {
  pImpl_->add_remux_stream(codec);
  types_.push_back(media);
}

template void Muxer::add_remux_stream(const AudioCodec& codec);
template void Muxer::add_remux_stream(const VideoCodec& codec);

void Muxer::open(const std::optional<OptionDict>& muxer_config) {
  pImpl_->open(muxer_config);
}

namespace {
constexpr std::string_view to_str(MediaType media) {
  switch (media) {
    case MediaType::Audio:
      return "audio";
    case MediaType::Video:
      return "video";
    case MediaType::Image:
      return "image";
    default:
      throw std::domain_error("[INTERNAL ERROR] Unexpected media type.");
  }
}
} // namespace

template <MediaType media>
  requires TemporalMedia<media>
void Muxer::write(int i, Packets<media>& packets) {
  if (i < 0 || i >= std::ssize(types_)) {
    SPDL_FAIL(
        detail::format("Index {} is out of range [0, {})", i, types_.size()));
  }
  if (types_.at(i) != media) {
    SPDL_FAIL(
        detail::format(
            "Stream {} expects {} type, but {} type was provided.",
            i,
            to_str(types_.at(i)),
            to_str(media)));
  }
  pImpl_->write(
      i, detail::get_packets(packets.pkts), detail::to_av(packets.time_base));
}

template void Muxer::write<MediaType::Audio>(int, Packets<MediaType::Audio>&);
template void Muxer::write<MediaType::Video>(int, Packets<MediaType::Video>&);

void Muxer::flush() {
  pImpl_->flush();
}

void Muxer::close() {
  pImpl_->close();
}

} // namespace spdl::core
