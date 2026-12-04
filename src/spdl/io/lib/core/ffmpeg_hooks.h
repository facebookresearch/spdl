/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/packets.h>
#include <libspdl/core/types.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace spdl::core::ext {

// Packets operations that need FFmpeg. `_spdl_ffmpeg` implements them
// and registers them with the `_spdl_core` extension when it is loaded.
template <MediaType media>
struct PacketsHooks {
  std::vector<uint8_t> (*serialize)(const Packets<media>&);
  PacketsPtr<media> (*deserialize)(std::span<const uint8_t>);
  PacketsPtr<media> (*deserialize_view)(std::span<const uint8_t>);
  std::vector<double> (*get_timestamps)(const Packets<media>&, bool raw);
};

struct FFmpegHooks {
  PacketsHooks<MediaType::Audio> audio;
  PacketsHooks<MediaType::Video> video;
  PacketsHooks<MediaType::Image> image;
};

inline constexpr char kFFmpegHooksCapsule[] = "spdl.io.lib.FFmpegHooks.v2";

} // namespace spdl::core::ext
