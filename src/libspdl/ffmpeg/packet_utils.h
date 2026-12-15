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
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace spdl::core {

/// Extract packets at specific indices from video packets.
///
/// @param src Source video packets.
/// @param indices Indices of packets to extract.
/// @return Vector of tuples containing packets and their original indices.
std::vector<std::tuple<VideoPacketsPtr, std::vector<size_t>>>
extract_packets_at_indices(
    const VideoPacketsPtr& src,
    std::vector<size_t> indices,
    bool h264_idr_split = true);

/// Split video packets into decoding groups, each starting with a keyframe
/// that decoding can start from (for H.264, a verified IDR access unit).
///
/// Each group is `(start, end, num_invalid)`: the packets `[start, end)`,
/// which include the packets after the next group's keyframe whose
/// presentation timestamp is earlier than it (e.g. leading pictures), and the
/// number of packets of the group whose timestamp is earlier than its
/// keyframe (decoded only with the previous group).
std::vector<std::tuple<size_t, size_t, size_t>> get_keyframe_groups(
    const VideoPackets& packets);

/// The indices of the frames displayed at the given times.
///
/// The frames are those of the packets' time window (all frames if the
/// packets have no window), in presentation order, the frames that
/// `frame_indices` index. The frame displayed at `t` is the last frame whose
/// presentation time is at or before `t`. A frame ends at its presentation
/// time plus its duration (the packet's duration, else the interval to the
/// previous frame).
///
/// @param packets Video packets.
/// @param times Times in seconds, non-decreasing.
/// @return One index per time, in the same order.
/// @throws std::invalid_argument If `times` is decreasing somewhere.
/// @throws std::out_of_range If a time is before the first frame or at or
/// after the end of the last frame.
std::vector<size_t> get_frame_indices_at(
    const VideoPackets& packets,
    const std::vector<double>& times);

/// Clips of frames to select; see `spdl.io.ClipSampling`.
struct ClipSampling {
  size_t num_clips = 1;
  size_t frames_per_clip = 1;
  /// Frames between the frames of a clip.
  size_t step = 1;
  /// Evenly spaced starts, instead of random ones.
  bool regular = false;
  /// The seed of the random starts; a random seed if not set.
  std::optional<uint64_t> seed;
};

/// A sampling config; see `spdl.io._sampling`.
struct SamplingSpec {
  enum class Kind { Indices, Timestamps, Clips };
  Kind kind = Kind::Indices;
  /// `Kind::Indices`: indices of the frames of the time window.
  std::vector<int64_t> indices;
  /// `Kind::Timestamps`: times in seconds, non-decreasing.
  std::vector<double> timestamps;
  /// `Kind::Clips`.
  ClipSampling clips;
};

/// The frames that `spec` selects, in output order, as indices of the frames
/// of the packets' time window in display order (the indices that
/// `extract_packets_at_indices` takes). Computed from the timestamps of the
/// packets; nothing is decoded.
/// - `Indices`: the frame at each index.
/// - `Timestamps`: the frame displayed at each time (see
///   `get_frame_indices_at`).
/// - `Clips`: clips of `frames_per_clip` frames `step` apart. A clip starts
///   at a frame from 0 to `size - span`, where `span = (frames_per_clip -
///   1) * step + 1`. Regular starts are evenly spaced from the first to the
///   last valid start (rounded down); random starts are uniform over the
///   valid starts, from a generator seeded with `seed` (SplitMix64), so the
///   same seed gives the same clips on every platform. The clips are output
///   in ascending order of their starts.
///
/// @throws std::invalid_argument If the time window has no frame, a value is
/// invalid, the times are decreasing, or the video is too short for one
/// clip.
/// @throws std::out_of_range If an index is beyond the frames, or a time is
/// outside of them.
std::vector<size_t> resolve_sampling(
    const VideoPackets& packets,
    const SamplingSpec& spec);

/// A sampling spec from its parts, as `spdl.io._sampling` passes them.
///
/// @param kind `"indices"`, `"timestamps"` or `"clips"`.
/// @param clips `(num_clips, frames_per_clip, step, regular, seed)`.
SamplingSpec make_sampling_spec(
    const std::string& kind,
    const std::vector<int64_t>& indices,
    const std::vector<double>& timestamps,
    const std::optional<
        std::tuple<size_t, size_t, size_t, bool, std::optional<uint64_t>>>&
        clips);

/// Get packet timestamps in seconds.
///
/// By default, applies user-specified window filtering and sorts timestamps
/// for video packets. Setting raw=true disables filtering and sorting,
/// returning timestamps as-is.
///
/// @tparam media Media type (Audio, Video, or Image).
/// @param packets Packets to extract timestamps from.
/// @param raw If true, disable filtering and sorting.
/// @return Vector of timestamps in seconds.
template <MediaType media>
std::vector<double> get_timestamps(
    const Packets<media>& packets,
    bool raw = false);

////////////////////////////////////////////////////////////////////////////////
// Serialization
////////////////////////////////////////////////////////////////////////////////

/// Serialize Packets to a byte vector for IPC (e.g., multiprocessing).
///
/// NOTE: This byte format is **internal and process-local**. It is only ever
/// produced and consumed by the same build (e.g. an `iterate_in_subprocess`
/// worker and its parent), and is **not** stable for on-disk persistence or
/// cross-version exchange. The layout may change without a version bump; the
/// embedded magic/version bytes are an internal sanity check, not a
/// compatibility contract. Each packet payload is written followed by
/// `AV_INPUT_BUFFER_PADDING_SIZE` zeroed bytes so it can be restored as a
/// zero-copy view (see `deserialize_packets_view`).
///
/// Throws std::runtime_error if an engaged Codec has null parameters, or if
/// any non-serializable pointer field (AVPacket::opaque,
/// AVPacket::opaque_ref) is non-NULL.
///
/// @tparam media Media type (Audio, Video, or Image).
/// @param packets Packets to serialize.
/// @return Serialized byte vector.
template <MediaType media>
std::vector<uint8_t> serialize_packets(const Packets<media>& packets);

/// Deserialize a byte buffer (produced by `serialize_packets`) back to Packets,
/// copying each payload into a freshly owned AVPacket buffer.
///
/// See `serialize_packets` for the note that the format is
/// internal/process-local.
///
/// @tparam media Media type (Audio, Video, or Image).
/// @param data Serialized bytes.
/// @return Deserialized Packets (owning their payloads).
template <MediaType media>
std::unique_ptr<Packets<media>> deserialize_packets(
    std::span<const uint8_t> data);

/// Deserialize a byte buffer **without copying payloads**: each AVPacket points
/// directly into `data` (`AVPacket::buf == NULL`, non-owning). The returned
/// Packets has `is_view == true`.
///
/// The caller MUST keep `data` alive and unmodified for the entire lifetime of
/// the returned Packets (and of any non-clone references taken from it). The
/// buffer must have been produced by `serialize_packets` (which writes the
/// required trailing payload padding). Cloning/re-referencing a view packet
/// deep-copies (FFmpeg copies when `buf == NULL`), so derived packets are safe.
///
/// @tparam media Media type (Audio, Video, or Image).
/// @param data Serialized bytes.
/// @return Deserialized Packets viewing `data`.
template <MediaType media>
std::unique_ptr<Packets<media>> deserialize_packets_view(
    std::span<const uint8_t> data);

} // namespace spdl::core
