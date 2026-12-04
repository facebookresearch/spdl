/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/wrappers.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"

#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/logging.h"

namespace spdl::core::detail {

void AVIOContextDeleter::operator()(AVIOContext* p) {
  TRACE_EVENT("decoding", "AVIOContext::~AVIOContext");
  if (p) {
    avio_flush(p);
    av_freep(&p->buffer);
  }
  av_freep(&p);
}

void AVFormatInputContextDeleter::operator()(AVFormatContext* p) {
  TRACE_EVENT("decoding", "avformat_close_input");
  avformat_close_input(&p);
}

int close_output_io(AVFormatContext* format_ctx) noexcept {
  if (!format_ctx || !format_ctx->pb || !format_ctx->oformat ||
      (format_ctx->oformat->flags & AVFMT_NOFILE) ||
      (format_ctx->flags & AVFMT_FLAG_CUSTOM_IO)) {
    return 0;
  }
  return avio_closep(&format_ctx->pb);
}

void AVFormatOutputContextDeleter::operator()(AVFormatContext* p) {
  if (const int error = close_output_io(p); error < 0) [[unlikely]] {
    SPDL_LOG(WARNING) << av_error(
        error, "Failed to close output I/O during cleanup.");
  }
  avformat_free_context(p);
}

void AVCodecContextDeleter::operator()(AVCodecContext* p) {
  // Tracing because it takes as long as 300ms in case of cuvid decoder.
  TRACE_EVENT("decoding", "avcodec_free_context");
  avcodec_free_context(&p);
}

void AVBSFContextDeleter::operator()(AVBSFContext* p) {
  av_bsf_free(&p);
}

void AVCodecParametersDeleter::operator()(AVCodecParameters* p) {
  avcodec_parameters_free(&p);
}

void AVPacketDeleter::operator()(AVPacket* p) {
  if (p) {
    av_packet_unref(p);
    av_packet_free(&p);
  }
}

void AVFrameDeleter::operator()(AVFrame* p) {
  if (p) {
    av_frame_unref(p);
    av_frame_free(&p);
  }
}

void AVBufferRefDeleter::operator()(AVBufferRef* p) {
  TRACE_EVENT("decoding", "av_buffer_unref");
  av_buffer_unref(&p);
}

void AVFilterGraphDeleter::operator()(AVFilterGraph* p) {
  avfilter_graph_free(&p);
}

AVFrameAutoUnref::AVFrameAutoUnref(AVFrame* p_) : p(p_) {}
AVFrameAutoUnref::~AVFrameAutoUnref() {
  av_frame_unref(p);
}

AVFrame* make_reference(AVFrame* src) {
  AVFrame* dst{CHECK_AVALLOCATE(av_frame_alloc())};
  auto err = av_frame_ref(dst, src);
  if (err < 0) {
    av_frame_free(&dst);
  }
  CHECK_AVERROR(err, "Failed to create a new reference to an AVFrame.")
  return dst;
}

OptionDict parse_dict(const AVDictionary* metadata) {
  AVDictionaryEntry* tag = nullptr;
  OptionDict ret;
  while ((tag = av_dict_get(metadata, "", tag, AV_DICT_IGNORE_SUFFIX))) {
    ret.emplace(std::string(tag->key), std::string(tag->value));
  }
  return ret;
}

} // namespace spdl::core::detail

#ifdef SPDL_DEBUG_REFCOUNT

extern "C" {
#include <stdatomic.h>
struct AVBuffer {
  uint8_t* data;
  size_t size;
  atomic_uint refcount;
  void (*free)(void* opaque, uint8_t* data);
  void* opaque;
  int flags;
  int flags_internal;
};
}

namespace spdl::core::detail {
void debug_log_avframe_refcount(AVFrame* p) {
  for (int i = 0; i < AV_NUM_DATA_POINTERS; ++i) {
    if (!p->data[i]) {
      break;
    }
    auto buf = p->buf[i]->buffer;
    SPDL_VLOG(5) << detail::format(
        "Refcount {}: {} ({} -> {})",
        i,
        buf->refcount,
        static_cast<void*>(buf->data),
        static_cast<void*>(p->data[i]));
  }
}

void debug_log_avpacket_refcount(AVPacket* p) {
  auto buf = p->buf->buffer;
  SPDL_LOG(INFO) << detail::format(
      "Refcount: {} ({})", buf->refcount, static_cast<void*>(buf->data));
}
} // namespace spdl::core::detail
#endif
