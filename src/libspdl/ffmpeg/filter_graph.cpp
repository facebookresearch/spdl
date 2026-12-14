/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/filter_graph.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/filter_graph.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavfilter/version.h>
}

namespace spdl::core {
FilterGraph::FilterGraph(const std::string& filter_desc)
    : pImpl_(std::make_unique<detail::FilterGraphImpl>(filter_desc)) {}

void FilterGraph::add_frames(
    const AnyFrames& frames,
    const std::optional<std::string>& name) {
  const auto f = std::visit([&](auto& v) { return v->get_frames(); }, frames);
  if (name) {
    pImpl_->add_frames(*name, f);
  } else {
    pImpl_->add_frames(f);
  }
}

void FilterGraph::flush() {
  return pImpl_->flush();
}

std::optional<AnyFrames> FilterGraph::get_frames(
    const std::optional<std::string>& name) {
  AnyFrames frames = name ? pImpl_->get_frames(*name) : pImpl_->get_frames();
  // Check if the frames object is empty by visiting the variant and checking
  // the number of frames
  bool is_empty = std::visit(
      [](const auto& f) { return f->get_num_frames() == 0; }, frames);
  if (is_empty) {
    return std::nullopt;
  }
  return frames;
}

std::string FilterGraph::dump() const {
  return pImpl_->dump();
}

FilterGraph::~FilterGraph() = default;

FilterGraphPtr make_filter_graph(const std::string& filter_desc) {
  return std::make_unique<FilterGraph>(filter_desc);
}

template <MediaType media>
std::string get_buffer_color_options(const Codec<media>& codec) {
  // The `buffer` filter has `colorspace` and `range` since libavfilter
  // 9.16.100 (FFmpeg 7.0).
#if LIBAVFILTER_VERSION_INT >= AV_VERSION_INT(9, 16, 100)
  const auto* codecpar = detail::get_codecpar(codec);
  std::string ret;
  if (codecpar->color_space != AVCOL_SPC_UNSPECIFIED) {
    ret += detail::format(":colorspace={}", int(codecpar->color_space));
  }
  if (codecpar->color_range != AVCOL_RANGE_UNSPECIFIED) {
    ret += detail::format(":range={}", int(codecpar->color_range));
  }
  return ret;
#else
  (void)codec;
  return {};
#endif
}

template std::string get_buffer_color_options(
    const Codec<MediaType::Video>& codec);
template std::string get_buffer_color_options(
    const Codec<MediaType::Image>& codec);

} // namespace spdl::core
