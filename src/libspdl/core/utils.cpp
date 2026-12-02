/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/utils.h>

#include "libspdl/core/detail/ffmpeg/ctx_utils.h"
#include "libspdl/core/detail/ffmpeg/filter_graph.h"

#include <cstdint>

extern "C" {
#include <libavdevice/avdevice.h>
#include <libavutil/log.h>
}

namespace spdl::core {

//////////////////////////////////////////////////////////////////////////////////
// Utilities for FFmpeg
//////////////////////////////////////////////////////////////////////////////////
int get_ffmpeg_log_level() {
  return av_log_get_level();
}

void set_ffmpeg_log_level(int level) {
  av_log_set_level(level);
}

void register_avdevices() {
  avdevice_register_all();
}

std::vector<std::string> get_ffmpeg_filters() {
  return detail::get_filters();
}

std::map<std::string, std::tuple<int64_t, int64_t, int64_t>>
get_ffmpeg_versions() {
  std::map<std::string, std::tuple<int64_t, int64_t, int64_t>> ret;

#define add_version(NAME)               \
  int NAME##_ver = NAME##_version();    \
  ret.emplace(                          \
      "lib" #NAME,                      \
      std::make_tuple<>(                \
          AV_VERSION_MAJOR(NAME##_ver), \
          AV_VERSION_MINOR(NAME##_ver), \
          AV_VERSION_MICRO(NAME##_ver)))
  add_version(avutil);
  add_version(avcodec);
  add_version(avformat);
  add_version(avfilter);
  add_version(avdevice);
  return ret;

#undef add_version
}

} // namespace spdl::core
