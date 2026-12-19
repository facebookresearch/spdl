/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/ctx_utils.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"

#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/rational.h"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace spdl::core::detail {
namespace {
//////////////////////////////////////////////////////////////////////////////
// AVDictionary
//////////////////////////////////////////////////////////////////////////////

AVDictionaryDPtr get_option_dict(const std::optional<OptionDict>& options) {
  AVDictionaryDPtr opt;
  if (options) {
    for (const auto& [key, value] : options.value()) {
      CHECK_AVERROR(
          av_dict_set(opt, key.c_str(), value.c_str(), 0),
          "Failed to convert option dictionary. ({}={})",
          key,
          value)
    }
  }
  return opt;
}

void check_empty(const AVDictionary* p) {
  if (av_dict_count(p)) {
    AVDictionaryEntry* t = nullptr;
    std::vector<std::string> keys;
    while ((t = av_dict_get(p, "", t, AV_DICT_IGNORE_SUFFIX))) {
      assert(t);
      keys.emplace_back(t->key);
    }
    SPDL_FAIL(
        detail::format("Unexpected options: {}", detail::join(keys, ", ")));
  }
}

class OutputIOCloseGuard {
 public:
  explicit OutputIOCloseGuard(AVFormatContext* format_ctx) noexcept
      : format_ctx_{format_ctx} {}

  ~OutputIOCloseGuard() noexcept {
    (void)close();
  }

  OutputIOCloseGuard(const OutputIOCloseGuard&) = delete;
  OutputIOCloseGuard& operator=(const OutputIOCloseGuard&) = delete;
  OutputIOCloseGuard(OutputIOCloseGuard&&) = delete;
  OutputIOCloseGuard& operator=(OutputIOCloseGuard&&) = delete;

  [[nodiscard]] int close() noexcept {
    AVFormatContext* const format_ctx = format_ctx_;
    format_ctx_ = nullptr;
    return close_output_io(format_ctx);
  }

  void release() noexcept {
    format_ctx_ = nullptr;
  }

 private:
  AVFormatContext* format_ctx_;
};
} // namespace

////////////////////////////////////////////////////////////////////////////////
// AVIOContext
////////////////////////////////////////////////////////////////////////////////
AVIOContextPtr get_io_ctx(
    void* opaque,
    int buffer_size,
    int (*read_packet)(void* opaque, uint8_t* buf, int buf_size),
    int64_t (*seek)(void* opaque, int64_t offset, int whence)) {
  auto buffer =
      static_cast<unsigned char*>(CHECK_AVALLOCATE(av_malloc(buffer_size)));
  AVIOContextPtr io_ctx;
  {
    TRACE_EVENT("decoding", "avio_alloc_context");
    io_ctx.reset(avio_alloc_context(
        buffer, buffer_size, 0, opaque, read_packet, nullptr, seek));
  }
  if (!io_ctx) [[unlikely]] {
    av_freep(&buffer);
    SPDL_FAIL("Failed to allocate AVIOContext.");
  }
  return io_ctx;
}

////////////////////////////////////////////////////////////////////////////////
// AVFormatContext (decode)
////////////////////////////////////////////////////////////////////////////////
namespace {
// `av_find_input_format` compares the name with the names of all the
// demuxers. A thread usually opens the same format again, so the last
// result of each thread is kept. The demuxers do not change while the
// process runs.
AVFORMAT_CONST AVInputFormat* find_input_format(const std::string& name) {
  thread_local std::string last_name;
  thread_local AVFORMAT_CONST AVInputFormat* last = nullptr;
  if (last && name == last_name) {
    return last;
  }
  auto* fmt = av_find_input_format(name.c_str());
  if (fmt) {
    last_name = name;
    last = fmt;
  }
  return fmt;
}

AVFormatInputContextPtr get_input_format_ctx(
    const char* src,
    const std::optional<std::string>& format,
    const std::optional<OptionDict>& format_options,
    AVIOContext* io_ctx) {
  // We check the input format first because the heap data is owned by FFmpeg
  // library, so we do't need to free it in case of an error.
  auto in_fmt = [&format]() {
    AVFORMAT_CONST AVInputFormat* fmt = nullptr;
    if (format) {
      fmt = find_input_format(*format);
      if (!fmt) [[unlikely]] {
        SPDL_FAIL(
            detail::format("Unsupported device/format: {}", format.value()));
      }
    }
    return fmt;
  }();

  AVDictionaryDPtr option = get_option_dict(format_options);

  // Note:
  // If `avformat_open_input` fails, it frees fmt_ctx.
  // So we use raw pointer until we know `avformat_open_input` succeeded.
  // https://ffmpeg.org/doxygen/5.0/group__lavf__decoding.html#gac05d61a2b492ae3985c658f34622c19d
  AVFormatContext* fmt_ctx = CHECK_AVALLOCATE(avformat_alloc_context());
  if (io_ctx) {
    fmt_ctx->pb = io_ctx;
  }
  int errnum;
  {
    TRACE_EVENT("decoding", "avformat_open_input");
    errnum = avformat_open_input(&fmt_ctx, src, in_fmt, option);
  }
  if (errnum < 0) [[unlikely]] {
    SPDL_FAIL(
        src ? av_error(errnum, "Failed to open the input: {}", src)
            : av_error(errnum, "Failed to open custom input."));
  }
  // Now pass down the responsibility of resource clean up to RAII.
  AVFormatInputContextPtr ret{fmt_ctx};

  check_empty(option);
  return ret;
}

} // namespace

AVFormatInputContextPtr get_input_format_ctx(
    const std::string& url,
    const std::optional<std::string>& format,
    const std::optional<OptionDict>& format_options) {
  return get_input_format_ctx(url.data(), format, format_options, nullptr);
}

AVFormatInputContextPtr get_input_format_ctx(
    AVIOContext* io_ctx,
    const std::optional<std::string>& format,
    const std::optional<OptionDict>& format_options) {
  return get_input_format_ctx(nullptr, format, format_options, io_ctx);
}

//////////////////////////////////////////////////////////////////////////////
// AVCodecContext
//////////////////////////////////////////////////////////////////////////////
namespace {
// `avcodec_find_decoder` looks at all the codecs. The last result of each
// thread is kept, as for `find_input_format`.
const AVCodec* find_decoder(enum AVCodecID codec_id) {
  thread_local enum AVCodecID last_id = AV_CODEC_ID_NONE;
  thread_local const AVCodec* last = nullptr;
  if (last && codec_id == last_id) {
    return last;
  }
  const AVCodec* codec = avcodec_find_decoder(codec_id);
  if (codec) {
    last_id = codec_id;
    last = codec;
  }
  return codec;
}

AVCodecContextPtr alloc_codec_context(
    enum AVCodecID codec_id,
    const std::optional<std::string>& decoder_name) {
  auto codec = [&]() -> const AVCodec* {
    if (decoder_name) {
      TRACE_EVENT("decoding", "avcodec_find_decoder_by_name");
      auto c = avcodec_find_decoder_by_name(decoder_name->c_str());
      if (!c) {
        SPDL_FAIL(
            detail::format("Unsupported codec: {}", decoder_name.value()));
      }
      return c;
    } else {
      TRACE_EVENT("decoding", "avcodec_parameters_to_context");
      auto c = find_decoder(codec_id);
      if (!c) {
        SPDL_FAIL(
            detail::format(
                "Unsupported codec: {}", avcodec_get_name(codec_id)));
      }
      return c;
    }
  }();

  TRACE_EVENT("decoding", "avcodec_alloc_context3");
  auto* codec_ctx = CHECK_AVALLOCATE(avcodec_alloc_context3(codec));
  return AVCodecContextPtr{codec_ctx};
}

void open_codec_for_decode(
    AVCodecContext* codec_ctx,
    const std::optional<OptionDict>& decoder_options) {
  AVDictionaryDPtr option = get_option_dict(decoder_options);

  // Default to single thread execution. The field is set directly, because
  // `avcodec_open2` looks up each option of the dictionary by its name.
  if (!av_dict_get(option, "threads", nullptr, 0)) {
    codec_ctx->thread_count = 1;
  }
  {
    TRACE_EVENT("decoding", "avcodec_open2");
    CHECK_AVERROR(
        avcodec_open2(codec_ctx, codec_ctx->codec, option),
        "Failed to initialize CodecContext.")
  }
  check_empty(option);
}

} // namespace

AVCodecContextPtr get_decode_codec_ctx_ptr(
    const AVCodecParameters* params,
    Rational pkt_timebase,
    const std::optional<std::string>& decoder,
    const std::optional<OptionDict>& decoder_options) {
  AVCodecContextPtr codec_ctx = alloc_codec_context(params->codec_id, decoder);

  SPDL_VLOG(9) << "Configuring codec context.";
  {
    TRACE_EVENT("decoding", "avcodec_parameters_to_context");
    CHECK_AVERROR(
        avcodec_parameters_to_context(codec_ctx.get(), params),
        "Failed to set CodecContext parameter.")
  }
  SPDL_VLOG(9) << "Codec: " << codec_ctx->codec->name;

  codec_ctx->pkt_timebase = to_av(pkt_timebase);
  open_codec_for_decode(codec_ctx.get(), decoder_options);
  return codec_ctx;
}

////////////////////////////////////////////////////////////////////////////////
// AVFormatContext (encode)
////////////////////////////////////////////////////////////////////////////////
AVFormatOutputContextPtr get_output_format_ctx(
    const std::string& url,
    const std::optional<std::string>& format) {
  AVFormatContext* p = nullptr;
  CHECK_AVERROR(
      avformat_alloc_output_context2(
          &p, nullptr, format ? format->c_str() : nullptr, url.c_str()),
      detail::format(
          "Failed to allocate output format context for `{}`. "
          "FFmpeg might not be able to deduce the format from the file name. "
          "Specifying the `format` might resolve this.",
          url))
  return AVFormatOutputContextPtr{p};
}

////////////////////////////////////////////////////////////////////////////////
// Encoding
////////////////////////////////////////////////////////////////////////////////
void open_codec_for_encode(
    AVCodecContext* codec_ctx,
    const std::optional<OptionDict>& encode_options) {
  AVDictionaryDPtr option = get_option_dict(encode_options);

  if (codec_ctx->codec_type == AVMEDIA_TYPE_AUDIO) {
    // Enable experimental feature if required
    // Note:
    // "vorbis" refers to FFmpeg's native encoder,
    // https://ffmpeg.org/doxygen/4.1/vorbisenc_8c.html#a8c2e524b0f125f045fef39c747561450
    // while "libvorbis" refers to the one depends on libvorbis,
    // which is not experimental
    // https://ffmpeg.org/doxygen/4.1/libvorbisenc_8c.html#a5dd5fc671e2df9c5b1f97b2ee53d4025
    // similarly, "opus" refers to FFmpeg's native encoder
    // https://ffmpeg.org/doxygen/4.1/opusenc_8c.html#a05b203d4a9a231cc1fd5a7ddeb68cebc
    // while "libopus" refers to the one depends on libopusenc
    // https://ffmpeg.org/doxygen/4.1/libopusenc_8c.html#aa1d649e48cd2ec00cfe181cf9d0f3251
    if (std::strcmp(codec_ctx->codec->name, "vorbis") == 0) {
      if (!av_dict_get(option, "strict", nullptr, 0)) {
        SPDL_LOG_FIRST_N(WARNING, 1)
            << "\"vorbis\" encoder is selected. Enabling '-strict experimental'. "
               "If this is not desired, please provide \"strict\" encoder option "
               "with desired value.";
        av_dict_set(option, "strict", "experimental", 0);
      }
    }
    if (std::strcmp(codec_ctx->codec->name, "opus") == 0) {
      if (!av_dict_get(option, "strict", nullptr, 0)) {
        SPDL_LOG_FIRST_N(WARNING, 1)
            << "\"opus\" encoder is selected. Enabling '-strict experimental'. "
               "If this is not desired, please provide \"strict\" encoder option "
               "with desired value.";
        av_dict_set(option, "strict", "experimental", 0);
      }
    }
  }

  // Default to single thread execution.
  if (!av_dict_get(option, "threads", nullptr, 0)) {
    av_dict_set(option, "threads", "1", 0);
  }

  CHECK_AVERROR(
      avcodec_open2(codec_ctx, codec_ctx->codec, option),
      "Failed to open codec context.")
  check_empty(option);
}

void open_format(
    AVFormatContext* format_ctx,
    const std::optional<OptionDict>& options) {
  AVFORMAT_CONST AVOutputFormat* fmt = format_ctx->oformat;
  AVDictionaryDPtr option = get_option_dict(options);
  OutputIOCloseGuard close_on_error{format_ctx};

  if (strcmp(fmt->name, "image2") == 0) {
    // By default, image2 muxer warns about the path not containing sequence
    // number everytime the codec is initialized. For the case of single image
    // encoding, this is unnecessary and super annoying. So we set the update
    // flag to 1.
    // https://github.com/FFmpeg/FFmpeg/blob/e757726e89ff636e0dc6743f635888639a196e36/libavformat/img2enc.c#L171-L174
    if (!av_dict_get(option, "update", nullptr, 0)) {
      av_dict_set(option, "update", "1", 0);
    }
  }

  if (!(fmt->flags & AVFMT_NOFILE) &&
      !(format_ctx->flags & AVFMT_FLAG_CUSTOM_IO)) {
    CHECK_AVERROR(
        avio_open2(
            &format_ctx->pb, format_ctx->url, AVIO_FLAG_WRITE, nullptr, option),
        detail::format("Failed to open output: {}", format_ctx->url))
  }

  CHECK_AVERROR(
      avformat_write_header(format_ctx, option),
      detail::format("Failed to write header: {}", format_ctx->url))
  check_empty(option);
  close_on_error.release();
}

void close_format(AVFormatContext* format_ctx, WriteTrailerFn write_trailer) {
  OutputIOCloseGuard close_guard{format_ctx};
  const int trailer_error = write_trailer(format_ctx);
  // close_output_io releases only pb. The URL remains owned by format_ctx
  // until avformat_free_context, so it is available for both diagnostics.
  const int close_error = close_guard.close();
  if (trailer_error < 0 && close_error < 0) {
    SPDL_LOG(ERROR) << av_error(
        close_error,
        "Failed to close output after the trailer also failed: {}",
        format_ctx->url);
  }
  CHECK_AVERROR_NUM(
      trailer_error,
      detail::format("Failed to write trailer: {}", format_ctx->url))
  CHECK_AVERROR_NUM(
      close_error,
      detail::format("Failed to close output: {}", format_ctx->url))
}

} // namespace spdl::core::detail
