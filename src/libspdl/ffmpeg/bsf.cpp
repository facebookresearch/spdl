/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/codec.h>
#include <libspdl/core/types.h>
#include <libspdl/ffmpeg/bsf.h>

#include "libspdl/ffmpeg/detail/bsf.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/rational.h"

namespace spdl::core {

template <MediaType media>
BSF<media>::BSF(const Codec<media>& codec, const std::string& bsf)
    : pImpl_(
          std::make_unique<detail::BSFImpl>(
              bsf,
              detail::get_codecpar(codec),
              detail::to_av(codec.get_time_base()))),
      time_base_(codec.get_time_base()),
      frame_rate_(codec.get_frame_rate()) {}

template <MediaType media>
BSF<media>::~BSF() = default;

template <MediaType media>
Codec<media> BSF<media>::get_codec() const {
  auto* codecpar = pImpl_->get_output_codec_par();
  return detail::make_codec<media>(codecpar, time_base_, frame_rate_);
}

template <MediaType media>
std::optional<PacketsPtr<media>> BSF<media>::filter(
    PacketsPtr<media> packets,
    bool flush) {
  auto ret = std::make_unique<Packets<media>>(
      packets->src, packets->stream_index, time_base_, packets->timestamp);
  if (packets->codec) {
    ret->codec = get_codec();
  }
  pImpl_->filter(detail::get_packets(packets->pkts), ret->pkts, flush);
  if (detail::get_packets(ret->pkts).size() == 0) {
    return std::nullopt;
  }
  return ret;
}

template <MediaType media>
std::optional<PacketsPtr<media>> BSF<media>::flush() {
  auto ret = std::make_unique<Packets<media>>("0", -1, time_base_);
  pImpl_->flush(ret->pkts);
  if (detail::get_packets(ret->pkts).size() == 0) {
    return std::nullopt;
  }
  return ret;
}

template class BSF<MediaType::Video>;
template class BSF<MediaType::Audio>;
template class BSF<MediaType::Image>;

} // namespace spdl::core
