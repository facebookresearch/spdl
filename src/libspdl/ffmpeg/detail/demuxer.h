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
#include "libspdl/ffmpeg/detail/stream_info.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <functional>
#include <optional>
#include <set>

namespace spdl::core::detail {

/// Finds the codec parameters of the streams by reading and decoding the
/// first packets (`avformat_find_stream_info`).
/// @throws std::runtime_error If the probe fails.
using StreamInfoProbe = std::function<void(AVFormatContext*)>;

class DemuxerImpl {
  // Opened when first needed, if the demuxer holds a single JPEG image (see
  // the constructor for it).
  mutable DataInterfacePtr di_;
  mutable AVFormatContext* fmt_ctx_ = nullptr;
  std::function<DataInterfacePtr()> open_;
  // A single JPEG image in memory, whose packet is made without libavformat.
  std::string_view jpeg_data_;
  std::optional<JpegStreamParameters> jpeg_;
  std::string jpeg_url_;
  bool jpeg_read_ = false;
  // The stream whose codec parameters were filled without the stream-info
  // probe (see `fill_stream_info_without_decoding`, `fill_jpeg_stream_info`,
  // `fill_png_stream_info` and `fill_vorbis_stream_info`). -1 when the probe
  // ran.
  mutable int filled_stream_ = -1;
  // Whether packets were read (or a seek was made).
  mutable bool packets_read_ = false;
  StreamInfoProbe probe_;

  // The format context, opened at the first use for a single JPEG image.
  AVFormatContext* fmt() const;

  // The packet of the single JPEG image, as `jpeg_pipe` gives it.
  ImagePacketsPtr demux_single_jpeg();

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
  /// A demuxer of `data`, a single JPEG image with the stream parameters
  /// `params` (see `get_single_jpeg_parameters`), named `url`. Demuxing the
  /// image makes its packet without libavformat. `open` opens the data with
  /// libavformat for the other operations.
  DemuxerImpl(
      std::string_view data,
      JpegStreamParameters params,
      std::string url,
      std::function<DataInterfacePtr()> open);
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
