/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/demuxing.h>

#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/demuxer.h"
#include "libspdl/ffmpeg/detail/payload_source.h"

namespace spdl::core {
namespace detail {
namespace {
DataInterfacePtr get_interface(
    const std::string_view src,
    const SourceAdaptorPtr& adaptor,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  if (!adaptor) {
    thread_local auto p = std::make_shared<SourceAdaptor>();
    return p->get_interface(src, dmx_cfg.value_or(DemuxConfig{}), name);
  }
  return adaptor->get_interface(src, dmx_cfg.value_or(DemuxConfig{}), name);
}

DataInterfacePtr get_in_memory_interface(
    const std::string_view data,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  thread_local SourceAdaptorPtr adaptor = std::make_shared<BytesAdaptor>();
  return adaptor->get_interface(data, dmx_cfg.value_or(DemuxConfig{}), name);
}
// A demuxer that makes the packet of a single JPEG image in memory without
// libavformat (see `get_single_jpeg_parameters`), or nullptr for other data,
// for a demux configuration with a format or its options, and when the
// environment variable `SPDL_SKIP_JPEG_DEMUXER` is "0" (read once per
// process). Making the packet directly saves opening and closing the
// libavformat context, its stream and its I/O context.
std::unique_ptr<DemuxerImpl> make_single_jpeg_demuxer(
    const std::string_view data,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  static const bool enabled = !is_turned_off_by_env("SPDL_SKIP_JPEG_DEMUXER");
  if (!enabled || (dmx_cfg && (dmx_cfg->format || dmx_cfg->format_options))) {
    return nullptr;
  }
  const auto params = get_single_jpeg_parameters(
      {reinterpret_cast<const uint8_t*>(data.data()), data.size()});
  if (!params) {
    return nullptr;
  }
  // The name that `BytesInterface` gives.
  auto url = name
      ? *name
      : detail::format("<Bytes: {}>", static_cast<const void*>(data.data()));
  return std::make_unique<DemuxerImpl>(data, *params, std::move(url), [=]() {
    return get_in_memory_interface(data, dmx_cfg, name);
  });
}
} // namespace
} // namespace detail

////////////////////////////////////////////////////////////////////////////////
// Demuxer
////////////////////////////////////////////////////////////////////////////////

Demuxer::Demuxer(DataInterfacePtr di)
    : pImpl_(std::make_unique<detail::DemuxerImpl>(std::move(di))) {}

Demuxer::Demuxer(std::unique_ptr<detail::DemuxerImpl> impl)
    : pImpl_(std::move(impl)) {}

Demuxer::~Demuxer() = default;

bool Demuxer::has_audio() const {
  return pImpl_->has_audio();
}

template <MediaType media>
Codec<media> Demuxer::get_default_codec() const {
  return pImpl_->get_default_codec<media>();
}
template Codec<MediaType::Audio> Demuxer::get_default_codec<MediaType::Audio>()
    const;
template Codec<MediaType::Video> Demuxer::get_default_codec<MediaType::Video>()
    const;
template Codec<MediaType::Image> Demuxer::get_default_codec<MediaType::Image>()
    const;

template <MediaType media>
int Demuxer::get_default_stream_index() const {
  return pImpl_->get_default_stream_index<media>();
}

template int Demuxer::get_default_stream_index<MediaType::Audio>() const;
template int Demuxer::get_default_stream_index<MediaType::Video>() const;
template int Demuxer::get_default_stream_index<MediaType::Image>() const;

template <MediaType media>
PacketsPtr<media> Demuxer::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf) {
  return pImpl_->demux_window<media>(window, bsf);
}

template PacketsPtr<MediaType::Audio> Demuxer::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf);

template PacketsPtr<MediaType::Video> Demuxer::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf);

template PacketsPtr<MediaType::Image> Demuxer::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf);

VideoPacketsPtr Demuxer::demux_video_for_sampling() {
  return pImpl_->demux_video_for_sampling();
}

AnyPacketsGenerator Demuxer::streaming_demux(
    const std::set<int>& indices,
    int num_packets,
    double duration) {
  return pImpl_->streaming_demux(indices, num_packets, duration);
}

DemuxerPtr make_demuxer(
    const std::string& src,
    const SourceAdaptorPtr& adaptor,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  TRACE_EVENT("demuxing", "make_demuxer");
  return std::make_unique<Demuxer>(
      detail::get_interface(src, adaptor, dmx_cfg, name));
}

DemuxerPtr make_demuxer(
    const std::string_view data,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  TRACE_EVENT("demuxing", "make_demuxer");
  if (auto impl = detail::make_single_jpeg_demuxer(data, dmx_cfg, name)) {
    return std::make_unique<Demuxer>(std::move(impl));
  }
  return std::make_unique<Demuxer>(
      detail::get_in_memory_interface(data, dmx_cfg, name));
}

DemuxerPtr make_demuxer_for_sampling(
    const std::string& path,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  TRACE_EVENT("demuxing", "make_demuxer_for_sampling");
  const auto cfg = dmx_cfg.value_or(DemuxConfig{});
  if (detail::can_skip_payloads(cfg)) {
    if (auto source = detail::open_file_source(path)) {
      return std::make_unique<Demuxer>(
          detail::make_sampling_interface(path, std::move(source), cfg, name));
    }
  }
  return make_demuxer(path, nullptr, dmx_cfg, name);
}

DemuxerPtr make_demuxer_for_sampling(
    std::string_view data,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  TRACE_EVENT("demuxing", "make_demuxer_for_sampling");
  const auto cfg = dmx_cfg.value_or(DemuxConfig{});
  if (!detail::can_skip_payloads(cfg)) {
    return make_demuxer(data, dmx_cfg, name);
  }
  return std::make_unique<Demuxer>(
      detail::make_sampling_interface(data, cfg, name));
}

} // namespace spdl::core
