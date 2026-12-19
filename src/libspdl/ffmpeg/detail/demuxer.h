/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/generator.h>
#include <libspdl/core/packets.h>
#include <libspdl/ffmpeg/adaptor.h>

#include "libspdl/ffmpeg/detail/bsf.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <functional>
#include <set>

namespace spdl::core::detail {

/// Finds the codec parameters of the streams by reading and decoding the
/// first packets (`avformat_find_stream_info`).
/// @throws std::runtime_error If the probe fails.
using StreamInfoProbe = std::function<void(AVFormatContext*)>;

class DemuxerImpl {
  DataInterfacePtr di_;
  AVFormatContext* fmt_ctx_ = nullptr;
  // The stream whose codec parameters were filled without the stream-info
  // probe (see `fill_stream_info_without_decoding`, `fill_jpeg_stream_info`,
  // `fill_png_stream_info` and `fill_vorbis_stream_info`). -1 when the probe
  // ran.
  mutable int filled_stream_ = -1;
  // Whether packets were read (or a seek was made).
  bool packets_read_ = false;
  StreamInfoProbe probe_;

  // Runs the probe, unless the stream (or -1 for any stream) has its codec
  // parameters.
  void ensure_stream_info(int stream_index) const;

  Generator<AVPacketPtr> demux_window(
      AVStream* stream,
      const Rational end,
      std::optional<BSFImpl>& bsf,
      std::optional<Rational> seek_time = std::nullopt);

 public:
  explicit DemuxerImpl(DataInterfacePtr di);
  /// Uses `probe` in place of `avformat_find_stream_info` (for tests).
  DemuxerImpl(DataInterfacePtr di, StreamInfoProbe probe);
  DemuxerImpl(const DemuxerImpl&) = delete;
  DemuxerImpl& operator=(const DemuxerImpl&) = delete;
  DemuxerImpl(DemuxerImpl&&) = delete;
  DemuxerImpl& operator=(DemuxerImpl&&) = delete;
  ~DemuxerImpl();

  template <MediaType media>
  Codec<media> get_default_codec() const;

  template <MediaType media>
  int get_default_stream_index() const;

  bool has_audio() const;

 private:
  Generator<AVPacketPtr> demux(
      int stream_index = -1,
      std::optional<Rational> seek_time = std::nullopt);

 public:
  template <MediaType media>
  PacketsPtr<media> demux_window(
      const std::optional<TimeWindow>& window = std::nullopt,
      const std::optional<std::string>& bsf = std::nullopt);

  int get_default_stream_index(MediaType media) const;

  // See `Demuxer::demux_video_for_sampling`.
  VideoPacketsPtr demux_video_for_sampling();

  Generator<std::map<int, AnyPackets>> streaming_demux(
      // NOLINTNEXTLINE(facebook-hte-ConstantArgumentPassByValue): owned by coro
      const std::set<int> stream_indices,
      int num_packets,
      double duration);
};

} // namespace spdl::core::detail
