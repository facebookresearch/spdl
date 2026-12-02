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
#include <vector>

struct AVCodecParameters;
struct AVPacket;

namespace spdl::core::detail {

// Operations on the FFmpeg objects held by `PacketSeries` and `Codec`.
//
// This library does not link FFmpeg. The FFmpeg layer registers the
// implementations before it creates the first container holding FFmpeg
// objects, so they are available whenever a container has something to
// operate on. One process uses one FFmpeg layer.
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
};

// Register the implementations. Registering the same table again is a no-op.
// Throws if a different table has been registered.
void set_container_ops(const ContainerOps* ops);

// Get the registered implementations. Throws if none has been registered.
const ContainerOps& get_container_ops();

} // namespace spdl::core::detail
