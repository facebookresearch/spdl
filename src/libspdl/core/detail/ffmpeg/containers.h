/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/codec.h>
#include <libspdl/core/packets.h>
#include <libspdl/core/types.h>

#include <vector>

struct AVCodecParameters;
struct AVPacket;

namespace spdl::core::detail {

// Access to the FFmpeg objects held by `PacketSeries` and `Codec`.
// Creating a container that holds FFmpeg objects registers the container
// operations implemented by the FFmpeg layer.
struct ContainerAccess {
  static const std::vector<AVPacket*>& get_packets(const PacketSeries& series) {
    return series.container_;
  }

  // Takes the ownership of `packet`.
  static void push_packet(PacketSeries& series, AVPacket* packet);

  template <MediaType media>
  static const AVCodecParameters* get_codecpar(const Codec<media>& codec) {
    return codec.codecpar_;
  }

  // Copies `codecpar`.
  template <MediaType media>
  static Codec<media> make_codec(
      const AVCodecParameters* codecpar,
      Rational time_base,
      Rational frame_rate);
};

inline const std::vector<AVPacket*>& get_packets(const PacketSeries& series) {
  return ContainerAccess::get_packets(series);
}

inline void push_packet(PacketSeries& series, AVPacket* packet) {
  ContainerAccess::push_packet(series, packet);
}

template <MediaType media>
const AVCodecParameters* get_codecpar(const Codec<media>& codec) {
  return ContainerAccess::get_codecpar(codec);
}

template <MediaType media>
Codec<media> make_codec(
    const AVCodecParameters* codecpar,
    Rational time_base,
    Rational frame_rate) {
  return ContainerAccess::make_codec<media>(codecpar, time_base, frame_rate);
}

} // namespace spdl::core::detail
