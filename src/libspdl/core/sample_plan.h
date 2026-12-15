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

/// Sort `frame_indices` (stably), for decoding in order, and return the
/// output position of each sorted entry (its position in the given order).
/// Empty if they were already sorted, i.e. the output order is the sorted
/// order.
std::vector<size_t> sort_frame_indices(std::vector<int64_t>& frame_indices);

/// The output position of the `n`-th frame in decoding order.
inline size_t get_output_slot(const std::vector<size_t>& slots, size_t n) {
  return slots.empty() ? n : slots[n];
}

/// Values given in decoding order (e.g. the pts of the frames), in output
/// order.
template <typename T>
std::vector<T> to_output_order(
    std::vector<T> values,
    const std::vector<size_t>& slots) {
  // A partial output (an error path) is left as is.
  if (slots.size() != values.size()) {
    return values;
  }
  std::vector<T> ret(values.size());
  for (size_t n = 0; n < values.size(); ++n) {
    ret[slots[n]] = std::move(values[n]);
  }
  return ret;
}

} // namespace spdl::core
