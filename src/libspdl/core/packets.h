/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/codec.h>
#include <libspdl/core/generator.h>
#include <libspdl/core/types.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

struct AVPacket;

namespace spdl::core {
namespace detail {
struct ContainerAccess;
struct SeriesCache;
struct PayloadSource;
} // namespace detail

/// Media packets template forward declaration.
template <MediaType media>
struct Packets;

/// Audio packets type alias.
using AudioPackets = Packets<MediaType::Audio>;
/// Video packets type alias.
using VideoPackets = Packets<MediaType::Video>;
/// Image packets type alias.
using ImagePackets = Packets<MediaType::Image>;

/// Unique pointer to Packets.
template <MediaType media>
using PacketsPtr = std::unique_ptr<Packets<media>>;

/// Unique pointer to AudioPackets.
using AudioPacketsPtr = PacketsPtr<MediaType::Audio>;
/// Unique pointer to VideoPackets.
using VideoPacketsPtr = PacketsPtr<MediaType::Video>;
/// Unique pointer to ImagePackets.
using ImagePacketsPtr = PacketsPtr<MediaType::Image>;

/// Variant type holding any packets type.
using AnyPackets =
    std::variant<AudioPacketsPtr, VideoPacketsPtr, ImagePacketsPtr>;

class PacketSeries;
/// Unique pointer to PacketSeries.
using PacketSeriesPtr = std::unique_ptr<PacketSeries>;

/// Raw packet data without AVPacket dependency.
///
/// Exposes packet data without including FFmpeg headers, allowing
/// NVDEC decoder to operate without libavutil dependencies.
struct RawPacketData {
  /// Pointer to packet data.
  uint8_t* data = nullptr;
  /// Size of packet data in bytes.
  int size = 0;
  /// Presentation timestamp.
  int64_t pts = 0;
  /// The packet is decoded only as a reference: its frame is not displayed
  /// (e.g. before the start of an MP4 edit list). Decoders do not output it.
  bool decode_only = false;
};

/// Container managing a series of compressed packets.
///
/// PacketSeries manages the lifetime of FFmpeg AVPacket pointers,
/// providing safe access to compressed media data. The packets are created
/// and released by libspdl_ffmpeg.
class PacketSeries {
  friend struct detail::ContainerAccess;

  // Opaque to libspdl_core. Owned through libspdl_ffmpeg.
  std::vector<AVPacket*> container_ = {};
  // Results of analyses of the packets, shared by the copies of the series.
  std::shared_ptr<detail::SeriesCache> cache_;

  // Discard the cached results, when a packet is added.
  void reset_cache();

 public:
  /// Default constructor.
  PacketSeries();

  /// Destructor releases AVPacket resources.
  ~PacketSeries();

  /// Copy constructor.
  explicit PacketSeries(const PacketSeries&);

  /// Copy assignment operator.
  PacketSeries& operator=(const PacketSeries&);

  /// Move constructor.
  PacketSeries(PacketSeries&& other) noexcept;

  /// Move assignment operator.
  PacketSeries& operator=(PacketSeries&& other) noexcept;

  /// Get the number of packets in the series.
  ///
  /// @return Number of packets.
  size_t size() const;

  /// Deep-copy a range of packets and their transport metadata.
  ///
  /// @param start Start index (inclusive).
  /// @param end End index (exclusive).
  /// @return New packet series containing the selected range.
  PacketSeries clone_range(size_t start, size_t end) const;

  /// Iterate through packet data.
  ///
  /// @return Generator yielding RawPacketData for each packet.
  /// The result of an analysis of the packets (e.g. their decoding groups),
  /// computed with `compute` on the first call with `key` and cached. The
  /// copies of the series share the cache, since the packets do not change;
  /// adding a packet discards it. Thread safe.
  std::shared_ptr<const void> get_cached(
      const std::string& key,
      const std::function<std::shared_ptr<const void>()>& compute) const;

  Generator<RawPacketData> iter_data() const;
};

/// Compressed media packets with metadata.
///
/// Packets structure carries compressed packets from demuxer to decoder,
/// along with codec information and timing metadata. Similar to Frames,
/// AVPacket pointers are managed for bulk resource release.
///
/// @tparam media Media type (Audio, Video, or Image).
template <MediaType media>
struct Packets {
  /// Trace ID for debugging.
  uintptr_t id{};
  /// Source URI or identifier.
  std::string src;
  /// Stream index in the source.
  int stream_index{};

  /// Series of compressed packets.
  PacketSeries pkts;
  /// Time base for packet timestamps.
  Rational time_base{};
  /// Optional time window specified by user.
  std::optional<TimeWindow> timestamp;

  /// Codec information for decoding.
  /// Available when packets are demuxed by demux_window method.
  /// For streaming demuxing, codec must be fetched from demuxer directly.
  std::optional<Codec<media>> codec;

  /// When true, the AVPacket payloads are non-owning *views* into external
  /// memory (e.g. a shared-memory segment), built by
  /// ``deserialize_packets_view``. The caller guarantees that backing memory
  /// outlives this object — analogous to ``std::string_view``. Cloning or
  /// re-serializing a view materializes an owning copy (FFmpeg copies when
  /// ``AVPacket::buf == NULL``), so derived objects are safe to outlive the
  /// backing memory.
  bool is_view{false};

  /// When set, the packets carry no payload: their payloads are read from
  /// the source on demand (only for the packets that are decoded), at the
  /// positions and sizes that the container index gives. Built by
  /// `Demuxer::demux_video_for_sampling`. The packets of a series with a
  /// payload source cannot be decoded directly (decoders throw
  /// `std::invalid_argument`); `extract_packets_at_indices` and sample
  /// decoding read the payloads of the packets they extract.
  std::shared_ptr<detail::PayloadSource> payload_source;

  /// Default constructor.
  Packets() = default;

  /// Construct packets from demuxer for one-time decoding.
  ///
  /// Includes codec information needed to initialize the decoder.
  ///
  /// @param src Source URI.
  /// @param index Stream index.
  /// @param codec Codec information.
  /// @param timestamp Optional time window user specified.
  Packets(
      const std::string& src,
      int index,
      Codec<media>&& codec,
      const std::optional<TimeWindow>& timestamp = {});

  /// Construct packets from demuxer for streaming.
  ///
  /// Decoder is initialized separately, so codec is not needed here.
  ///
  /// @param src Source URI.
  /// @param index Stream index.
  /// @param time_base Time base for timestamps.
  /// @param timestamp Optional time window user specified.
  Packets(
      const std::string& src,
      int index,
      const Rational& time_base,
      const std::optional<TimeWindow>& timestamp = {});

  /// Construct packets from encoder for muxing.
  ///
  /// @param id Trace ID.
  /// @param stream_index Output stream index.
  /// @param time_base Time base for timestamps.
  Packets(uintptr_t id, int stream_index, Rational time_base);

  /// Copy constructor.
  explicit Packets(const Packets<media>&);

  /// Copy assignment operator.
  Packets<media>& operator=(const Packets<media>&);

  /// Move constructor.
  Packets(Packets<media>&&) noexcept;

  /// Move assignment operator.
  Packets<media>& operator=(Packets<media>&&) noexcept;

  /// Destructor.
  ~Packets() = default;
};

/// Split video packets into decoding groups, each starting with a keyframe
/// that decoding can start from (for H.264, a verified IDR access unit with
/// its parameter sets; packets whose framing is uncertain, or that update the
/// parameter sets, are kept in a larger group).
///
/// Each group is `(start, end, num_invalid)`: the packets `[start, end)`,
/// which include the packets after the next group's keyframe whose
/// presentation timestamp is earlier than it (e.g. HEVC leading pictures),
/// and the number of packets of the group whose timestamp is earlier than its
/// keyframe (decodable only with the previous group).
///
/// Requires libspdl_ffmpeg, which created the packets.
std::vector<std::tuple<size_t, size_t, size_t>> get_decoding_groups(
    const VideoPackets& packets);

} // namespace spdl::core
