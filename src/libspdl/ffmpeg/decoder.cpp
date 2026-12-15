/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/decoder.h>

#include "libspdl/ffmpeg/detail/decoder.h"

namespace spdl::core {
////////////////////////////////////////////////////////////////////////////////
// Decoder
////////////////////////////////////////////////////////////////////////////////
template <MediaType media>
Decoder<media>::Decoder(
    const Codec<media>& codec,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc)
    : pImpl_(
          std::make_unique<detail::DecoderImpl<media>>(
              codec,
              cfg,
              filter_desc)) {}

template <MediaType media>
Decoder<media>::~Decoder() = default;

template <MediaType media>
void Decoder<media>::set_buffer_size(size_t size)
  requires VideoMedia<media>
{
  pImpl_->set_buffer_size(size);
}

template <MediaType media>
FramesPtr<media> Decoder<media>::decode_packets(
    PacketsPtr<media> packets,
    int num_frames) {
  return pImpl_->decode_packets(std::move(packets), num_frames);
}

template <MediaType media>
FramesPtr<media> Decoder<media>::decode_packets(
    PacketsPtr<media> packets,
    const std::vector<int64_t>& frame_indices)
  requires VideoMedia<media>
{
  return pImpl_->decode_packets(std::move(packets), frame_indices);
}

template <MediaType media>
CPUBufferPtr Decoder<media>::decode_packets_to_buffer(
    PacketsPtr<media> packets,
    int num_frames)
  requires VideoMedia<media>
{
  return pImpl_->decode_packets_to_buffer(std::move(packets), num_frames);
}

template <MediaType media>
Generator<FramesPtr<media>> Decoder<media>::streaming_decode_packets(
    PacketsPtr<media> packets)
  requires TemporalMedia<media>
{
  return pImpl_->streaming_decode_packets(std::move(packets));
}

template <MediaType media>
Generator<FramesPtr<media>> Decoder<media>::flush()
  requires TemporalMedia<media>
{
  return pImpl_->flush();
}

template class Decoder<MediaType::Audio>;
template class Decoder<MediaType::Video>;
template class Decoder<MediaType::Image>;

} // namespace spdl::core
