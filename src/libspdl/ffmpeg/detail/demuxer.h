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

#include <set>

namespace spdl::core::detail {

class DemuxerImpl {
  DataInterfacePtr di_;
  AVFormatContext* fmt_ctx_ = nullptr;

  Generator<AVPacketPtr> demux_window(
      AVStream* stream,
      const Rational end,
      std::optional<BSFImpl>& bsf,
      std::optional<Rational> seek_time = std::nullopt);

 public:
  explicit DemuxerImpl(DataInterfacePtr di);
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

  Generator<std::map<int, AnyPackets>> streaming_demux(
      // NOLINTNEXTLINE(facebook-hte-ConstantArgumentPassByValue): owned by coro
      const std::set<int> stream_indices,
      int num_packets,
      double duration);
};

} // namespace spdl::core::detail
