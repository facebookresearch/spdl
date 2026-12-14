/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/packets.h>

#include <cstddef>
#include <tuple>
#include <vector>

struct AVCodecParameters;
struct AVPacket;

namespace spdl::core::detail {

// Operations on the FFmpeg objects held by `PacketSeries` and `Codec`.
//
// libspdl_core does not link FFmpeg. libspdl_ffmpeg registers the
// implementations before it creates the first container holding FFmpeg
// objects, so they are available whenever a container has something to
// operate on. One process uses one libspdl_ffmpeg.
struct ContainerOps {
  // Release `num_packets` packets. Called once per series.
  void (*free_packets)(AVPacket* const* packets, size_t num_packets) noexcept;
  // Append deep copies of `num_packets` packets to `dst`.
  void (*clone_packets)(
      AVPacket* const* packets,
      size_t num_packets,
      std::vector<AVPacket*>& dst);
  // Write the payloads and the presentation timestamps of `num_packets`
  // packets to `dst`.
  void (*get_packet_data)(
      AVPacket* const* packets,
      size_t num_packets,
      RawPacketData* dst) noexcept;
  // Return a deep copy of codec parameters.
  AVCodecParameters* (*copy_codec_parameters)(const AVCodecParameters* src);
  // Release codec parameters.
  void (*free_codec_parameters)(AVCodecParameters* codecpar) noexcept;
  // The decoding groups of video packets; see `get_decoding_groups` in
  // packets.h.
  std::vector<std::tuple<size_t, size_t, size_t>> (*get_decoding_groups)(
      const VideoPackets& packets);
};

// Register the implementations. Registering the same table again is a no-op.
// Throws if a different table has been registered.
void set_container_ops(const ContainerOps* ops);

// Get the registered implementations. Throws if none has been registered.
const ContainerOps& get_container_ops();

} // namespace spdl::core::detail
