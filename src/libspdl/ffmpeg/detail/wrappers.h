/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include <concepts>
#include <memory>
#include <utility>

extern "C" {
#include <libavcodec/avcodec.h>
// Starting from 4.3, BSF is in own header
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(58, 91, 100)
#include <libavcodec/bsf.h>
#endif
#include <libavfilter/avfilter.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/pixdesc.h>
}

namespace spdl::core::detail {
////////////////////////////////////////////////////////////////////////////////
// RAII wrappers
////////////////////////////////////////////////////////////////////////////////

// AVIOContext
struct AVIOContextDeleter {
  void operator()(AVIOContext* p);
};

using AVIOContextPtr = std::unique_ptr<AVIOContext, AVIOContextDeleter>;

// AVFormatContext (read)
struct AVFormatInputContextDeleter {
  void operator()(AVFormatContext* p);
};

using AVFormatInputContextPtr =
    std::unique_ptr<AVFormatContext, AVFormatInputContextDeleter>;

// AVFormatContext (write)
struct AVFormatOutputContextDeleter {
  void operator()(AVFormatContext* p);
};

using AVFormatOutputContextPtr =
    std::unique_ptr<AVFormatContext, AVFormatOutputContextDeleter>;

// Close an AVIOContext opened by FFmpeg, while preserving caller-owned custom
// I/O. This is idempotent because avio_closep clears format_ctx->pb.
int close_output_io(AVFormatContext* format_ctx) noexcept;

// AVCodecContext
struct AVCodecContextDeleter {
  void operator()(AVCodecContext* p);
};

using AVCodecContextPtr =
    std::unique_ptr<AVCodecContext, AVCodecContextDeleter>;

// AVBSFContext
struct AVBSFContextDeleter {
  void operator()(AVBSFContext* p);
};

using AVBSFContextPtr = std::unique_ptr<AVBSFContext, AVBSFContextDeleter>;

// AVCodecParameters
struct AVCodecParametersDeleter {
  void operator()(AVCodecParameters* p);
};

using AVCodecParametersPtr =
    std::unique_ptr<AVCodecParameters, AVCodecParametersDeleter>;

// AVPacket
// Assumption: AVPacket is reference counted and the counter is always 1.
struct AVPacketDeleter {
  void operator()(AVPacket* p);
};

using AVPacketPtr = std::unique_ptr<AVPacket, AVPacketDeleter>;

// AVFrame
// Assumption: AVFrame is reference counted and the counter is always 1.
struct AVFrameDeleter {
  void operator()(AVFrame* p);
};

using AVFramePtr = std::unique_ptr<AVFrame, AVFrameDeleter>;

// AutoBufferRef
struct AVBufferRefDeleter {
  void operator()(AVBufferRef* p);
};

using AVBufferRefPtr = std::unique_ptr<AVBufferRef, AVBufferRefDeleter>;

// AVFilterGraph
struct AVFilterGraphDeleter {
  void operator()(AVFilterGraph* p);
};

using AVFilterGraphPtr = std::unique_ptr<AVFilterGraph, AVFilterGraphDeleter>;

// AVFrameAutoUnref
struct AVFrameAutoUnref {
  AVFrame* p;
  explicit AVFrameAutoUnref(AVFrame* p);
  ~AVFrameAutoUnref();
};

// Create a new reference to an existing frame.
AVFrame* make_reference(AVFrame* src);

// Get the name of the format
template <MediaType media>
const char* get_media_format_name(int media_format) {
  if constexpr (media == MediaType::Audio) {
    AVSampleFormat smp_fmt = static_cast<AVSampleFormat>(media_format);
    return (smp_fmt == AV_SAMPLE_FMT_NONE) ? "unknown"
                                           : av_get_sample_fmt_name(smp_fmt);
  } else if constexpr (media == MediaType::Video || media == MediaType::Image) {
    AVPixelFormat pix_fmt = static_cast<AVPixelFormat>(media_format);
    return (pix_fmt == AV_PIX_FMT_NONE) ? "unknown"
                                        : av_get_pix_fmt_name(pix_fmt);
  }
}

OptionDict parse_dict(const AVDictionary* metadata);

// RAII wrapper for objects that require clean up, but need to expose double
// pointer. As they are re-allocated by FFmpeg functions.
// Examples are AVDictionary and AVFilterInOut.
template <typename T, auto DeleteFunc>
  requires std::same_as<decltype(DeleteFunc), void (*)(T**)>
class DPtr {
  T* p = nullptr;

 public:
  explicit DPtr(T* p_ = nullptr) : p(p_) {}
  DPtr(const DPtr&) = delete;
  DPtr& operator=(const DPtr&) = delete;
  DPtr(DPtr&& other) noexcept : p(std::exchange(other.p, nullptr)) {}
  DPtr& operator=(DPtr&& other) noexcept {
    if (this != &other) {
      DeleteFunc(&p);
      p = std::exchange(other.p, nullptr);
    }
    return *this;
  }
  ~DPtr() {
    DeleteFunc(&p);
  }
  operator T*() const {
    return p;
  }
  operator T**() {
    return &p;
  }
  T* operator->() const {
    return p;
  }
};

using AVDictionaryDPtr = DPtr<AVDictionary, av_dict_free>;
using AVFilterInOutDPtr = DPtr<AVFilterInOut, avfilter_inout_free>;

// The packet is decoded only as a reference, and its frame is not displayed:
// the demuxer marks it with `AV_PKT_FLAG_DISCARD` (e.g. the packets before the
// start of an MP4 edit list), and the decoder does not output its frame.
inline bool is_decode_only(const AVPacket& packet) noexcept {
  return (packet.flags & AV_PKT_FLAG_DISCARD) != 0;
}

} // namespace spdl::core::detail

#ifdef SPDL_DEBUG_REFCOUNT
namespace spdl::core::detail {
void debug_log_avframe_refcount(AVFrame* frame);
void debug_log_avpacket_refcount(AVPacket* packet);
} // namespace spdl::core::detail
#define DEBUG_PRINT_AVFRAME_REFCOUNT(x) \
  ::spdl::core::detail::debug_log_avframe_refcount(x)
#define DEBUG_PRINT_AVPACKET_REFCOUNT(x) \
  ::spdl::core::detail::debug_log_avpacket_refcount(x)
#else
#define DEBUG_PRINT_AVFRAME_REFCOUNT(x)
#define DEBUG_PRINT_AVPACKET_REFCOUNT(x)
#endif
