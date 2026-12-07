/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace spdl::core {

/// Metadata of decoded frames, one entry per frame (for audio, per chunk of
/// samples).
///
/// Defined by SPDL, independently of FFmpeg's structures. It holds a copy of
/// the raw values only; derived values (e.g. timestamps in seconds) are
/// computed by the consumer. Fields are added over time; a producer leaves
/// the fields it does not know empty.
struct FramesMetadata {
  /// Presentation timestamps of the frames, in `time_base` units, in the
  /// order of the frames. `INT64_MIN` (FFmpeg's `AV_NOPTS_VALUE`) where the
  /// source has none.
  std::vector<int64_t> pts{};
  /// The unit of `pts`.
  Rational time_base{0, 1};
  /// Free-form tags of the source, e.g. the metadata FFmpeg attaches to a
  /// decoded frame, as key/value pairs in the source's order. Almost always
  /// empty (and then not allocated); always empty for hardware decoders.
  std::vector<std::pair<std::string, std::string>> tags{};
};

/// The timestamps of the frames in seconds: NaN where the pts is missing or
/// the time base is unknown (0/1).
inline std::vector<double> timestamps_in_seconds(
    const FramesMetadata& metadata) {
  std::vector<double> ret;
  ret.reserve(metadata.pts.size());
  const auto [num, den] = metadata.time_base;
  const bool known = num != 0 && den != 0;
  for (int64_t pts : metadata.pts) {
    ret.push_back(
        known && pts != std::numeric_limits<int64_t>::min()
            ? static_cast<double>(pts) * num / den
            : std::numeric_limits<double>::quiet_NaN());
  }
  return ret;
}

/// Shared, so that copies of a buffer share its metadata.
using FramesMetadataPtr = std::shared_ptr<FramesMetadata>;

} // namespace spdl::core
