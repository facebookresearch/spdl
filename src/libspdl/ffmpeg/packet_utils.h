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
/// @param indices Sorted indices of the frames of the time window, in
/// presentation order (see `get_frame_indices_at`).
/// @return Vector of tuples containing packets and the indices of the frames
/// among the frames that decoding them outputs.
std::vector<std::tuple<VideoPacketsPtr, std::vector<size_t>>>
extract_packets_at_indices(
    const VideoPacketsPtr& src,
    std::vector<size_t> indices,
    bool h264_idr_split = true);

/// The packets `[start, end)` of a decoding group, and the selected frames
/// in it (indices of the frames that decoding the group outputs).
struct GroupRange {
  size_t start;
  size_t end;
  std::vector<size_t> indices;
};

/// The decoding groups that hold the frames at `indices` (sorted, unique),
/// as `extract_packets_at_indices` splits them, without extracting the
/// packets.
std::vector<GroupRange> get_group_ranges(
    const VideoPacketsPtr& src,
    std::vector<size_t> indices,
    bool h264_idr_split = true);

/// Copy the packets `[start, end)` (reading their payloads, if the packets
/// have a payload source).
VideoPacketsPtr
extract_packet_range(const VideoPacketsPtr& src, size_t start, size_t end);

/// The `(pts, dts, duration, flags, pos)` of each packet (for tests).
std::vector<std::tuple<int64_t, int64_t, int64_t, int, int64_t>>
get_packet_metadata(const VideoPackets& packets);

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
/// `frame_indices` index. Decode-only packets (e.g. before the start of an
/// MP4 edit list) have no frame: decoders do not output it. The frame displayed
/// at `t` is the last frame whose presentation time is at or before `t`. A
/// frame ends at its presentation time plus its duration (the packet's
/// duration, else the interval to the previous frame).
///
/// @param packets Video packets.
/// @param times Times in seconds, in any order.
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
  /// Frames (of the timeline) between the frames of a clip.
  size_t step = 1;
  /// Evenly spaced starts, instead of random ones.
  bool regular = false;
  /// The seed of the random starts; a random seed if not set.
  std::optional<uint64_t> seed;
};

/// The frames that a sampling config selects on; see `spdl.io._sampling`.
struct SamplingTimeline {
  /// The frame of each tick of `frame_rate`.
  enum class FrameSelection {
    /// The frame displayed at the tick's time (the last frame whose
    /// presentation time is at or before it).
    Displayed,
    /// The frame that FFmpeg's `fps` filter outputs at the tick.
    Nearest,
  };
  /// Ticks at this rate (per second) instead of the frames of the packets, if
  /// set.
  std::optional<Rational> frame_rate;
  FrameSelection frame_selection = FrameSelection::Displayed;
  /// Keep the frames (or ticks) whose time is at or after `start` and before
  /// `end` (seconds).
  std::optional<double> start;
  std::optional<double> end;
};

/// A sampling config; see `spdl.io._sampling`.
struct SamplingSpec {
  enum class Kind { All, Indices, Timestamps, Clips };
  Kind kind = Kind::All;
  /// `Kind::Indices`: positions on the timeline.
  std::vector<int64_t> indices;
  /// `Kind::Timestamps`: times in seconds, in any order.
  std::vector<double> timestamps;
  /// `Kind::Clips`.
  ClipSampling clips;
  SamplingTimeline timeline;
};

/// The frames that `spec` selects, in output order, as indices of the frames
/// of the packets' time window in display order (the indices that
/// `extract_packets_at_indices` takes). Computed from the timestamps of the
/// packets; nothing is decoded.
///
/// The timeline is the frames of the time window, or with `frame_rate`, ticks
/// at that rate. With `FrameSelection::Displayed`, the ticks start at the
/// first frame and end at the end of the last frame, and the frame of each
/// tick is the frame displayed at its time. With `FrameSelection::Nearest`,
/// the ticks and their frames are those of FFmpeg's `fps` filter:
/// `fps=<frame_rate>` runs on placeholder frames with the timestamps and
/// durations of the packets, so it is the same as decoding all the frames
/// through that filter. The timeline is then trimmed to `[start, end)`. On
/// the timeline:
/// - `All`: every frame (or tick).
/// - `Indices`: the frame at each position.
/// - `Timestamps`: without `frame_rate`, the frame displayed at each time
///   (see `get_frame_indices_at`), which must be on the timeline; with
///   `frame_rate`, the nearest tick.
/// - `Clips`: clips of `frames_per_clip` positions `step` apart. A clip starts
///   at a position from 0 to `size - span`, where `span = (frames_per_clip -
///   1) * step + 1`. Regular starts are evenly spaced from the first to the
///   last valid start (rounded down); random starts are uniform over the
///   valid starts, from a generator seeded with `seed` (SplitMix64), so the
///   same seed gives the same clips on every platform. The clips are output
///   in ascending order of their starts.
///
/// @throws std::invalid_argument If the timeline is empty, a value is
/// invalid, or the timeline is too short for one clip.
/// @throws std::out_of_range If a position is beyond the timeline, or a time
/// is outside of it.
std::vector<size_t> resolve_sampling(
    const VideoPackets& packets,
    const SamplingSpec& spec);

/// A sampling spec from its parts, as `spdl.io._sampling` passes them.
///
/// @param kind `"all"`, `"indices"`, `"timestamps"` or `"clips"`.
/// @param clips `(num_clips, frames_per_clip, step, regular, seed)`.
/// @param frame_rate `(numerator, denominator)`.
/// @param frame_selection `"displayed"` or `"nearest"`.
SamplingSpec make_sampling_spec(
    const std::string& kind,
    const std::vector<int64_t>& indices,
    const std::vector<double>& timestamps,
    const std::optional<
        std::tuple<size_t, size_t, size_t, bool, std::optional<uint64_t>>>&
        clips,
    const std::optional<std::tuple<int, int>>& frame_rate,
    const std::string& frame_selection,
    std::optional<double> start,
    std::optional<double> end);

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
