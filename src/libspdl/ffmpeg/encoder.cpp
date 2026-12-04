/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/encoder.h>

#include <libspdl/ffmpeg/detail/encoder.h>

namespace spdl::core {

template <MediaType media>
  requires TemporalMedia<media>
Encoder<media>::Encoder(std::unique_ptr<detail::EncoderImpl<media>> p)
    : pImpl_(std::move(p)) {}

template <MediaType media>
  requires TemporalMedia<media>
Encoder<media>::~Encoder() = default;

template <MediaType media>
  requires TemporalMedia<media>
std::optional<PacketsPtr<media>> Encoder<media>::encode(
    const FramesPtr<media>&& frames) {
  auto packets = pImpl_->encode(std::move(frames));
  if (packets->pkts.size() == 0) {
    return std::nullopt;
  }
  return packets;
}

template <MediaType media>
  requires TemporalMedia<media>
std::optional<PacketsPtr<media>> Encoder<media>::flush() {
  auto packets = pImpl_->flush();
  if (packets->pkts.size() == 0) {
    return std::nullopt;
  }
  return packets;
}

template <MediaType media>
  requires TemporalMedia<media>
int Encoder<media>::get_frame_size() const
  requires AudioMedia<media>
{
  return pImpl_->get_frame_size();
}

template class Encoder<MediaType::Audio>;
template class Encoder<MediaType::Video>;

} // namespace spdl::core
