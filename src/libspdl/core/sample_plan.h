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
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace spdl::core {

/// The packets a hardware decoder decodes to output some frames of a clip.
struct SamplePlan {
  /// The packet ranges to decode, sorted and disjoint. Each starts at a
  /// keyframe that decoding can start from as a new bitstream, so the ranges
  /// can be decoded independently.
  std::vector<std::pair<size_t, size_t>> ranges;
  /// The number of output frames of each range (repeated frames included).
  std::vector<size_t> range_frames;
  /// The presentation timestamps of the output frames, in output order. They
  /// identify the frames, since the frames of skipped groups are not output.
  std::vector<int64_t> selected_pts;
};

/// Plan the decoding of the frames `frame_indices` selects (indices into the
/// frames of the packets' time window in presentation order, non-decreasing):
/// only the decoding groups (see `get_decoding_groups`) that hold a selected
/// frame. Returns nullopt when every packet must be decoded: every group is
/// needed, the clip does not start at an IDR picture, or the timestamps
/// cannot identify the frames.
///
/// The packets must be in Annex B format for H.264 and HEVC.
std::optional<SamplePlan> plan_sample_decode(
    const VideoPackets& packets,
    const std::vector<int64_t>& frame_indices);

} // namespace spdl::core
