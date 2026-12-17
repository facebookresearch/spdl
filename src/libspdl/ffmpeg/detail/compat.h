/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/core/detail/format.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavformat/version.h>
#include <libavutil/version.h>
}

// 6~
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 17, 100)
#define GET_NUM_CHANNELS(x) x->ch_layout.nb_channels
#define GET_LAYOUT(x) x->ch_layout.u.mask

#define SET_CHANNELS(x, c)      \
  x->ch_layout.nb_channels = c; \
  av_channel_layout_default(&x->ch_layout, c)
#else
// ~6
#define GET_NUM_CHANNELS(x) x->channels
#define GET_LAYOUT(x) x->channel_layout

#define SET_CHANNELS(x, c) \
  x->channels = c;         \
  x->channel_layout = av_get_default_channel_layout(c)

#endif

#define GET_CHANNEL_LAYOUT_STRING(x)                                 \
  [&]() -> std::string {                                             \
    if (GET_LAYOUT(x)) {                                             \
      return ::spdl::core::detail::format("{:#x}", GET_LAYOUT(x));   \
    }                                                                \
    return ::spdl::core::detail::format("{}c", GET_NUM_CHANNELS(x)); \
  }()

// https://github.com/FFmpeg/FFmpeg/blob/4e6debe1df7d53f3f59b37449b82265d5c08a172/doc/APIchanges#L252-L260
// Starting from libavformat 59 (ffmpeg 5),
// AVInputFormat is const and related functions expect constant.
#if LIBAVFORMAT_VERSION_MAJOR >= 59
#define AVFORMAT_CONST const
#else
#define AVFORMAT_CONST
#endif

// `avformat_index_get_entries_count` and `avformat_index_get_entry` are in
// libavformat 58.78.100 and later. FFmpeg 4.4 does not have them, and keeps
// the index in the fields of `AVStream`.
namespace spdl::core::detail {
inline int get_num_index_entries(AVStream* st) {
#if LIBAVFORMAT_VERSION_INT >= AV_VERSION_INT(58, 78, 100)
  return avformat_index_get_entries_count(st);
#else
  return st->nb_index_entries;
#endif
}

inline const AVIndexEntry* get_index_entry(AVStream* st, int idx) {
#if LIBAVFORMAT_VERSION_INT >= AV_VERSION_INT(58, 78, 100)
  return avformat_index_get_entry(st, idx);
#else
  return (idx >= 0 && idx < st->nb_index_entries) ? &st->index_entries[idx]
                                                  : nullptr;
#endif
}
} // namespace spdl::core::detail
