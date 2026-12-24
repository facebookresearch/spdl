/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/adaptor.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/ffmpeg/detail/bytes.h"
#include "libspdl/ffmpeg/detail/ctx_utils.h"
#include "libspdl/ffmpeg/detail/png_stream_info.h"
#include "libspdl/ffmpeg/detail/stream_info.h"

#include <cerrno>
#include <cstdint>
#include <limits>
#include <span>

extern "C" {
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/error.h>
#include <libavutil/mem.h>
}

namespace spdl::core {
namespace detail {

int64_t seek_bytes(size_t size, size_t& position, int64_t offset, int whence) {
  if (size > static_cast<size_t>((std::numeric_limits<int64_t>::max)())) {
    return AVERROR(EOVERFLOW);
  }

  const int64_t signed_size = static_cast<int64_t>(size);
  const int mode = whence & ~AVSEEK_FORCE;
  if (mode == AVSEEK_SIZE) {
    return signed_size;
  }

  int64_t base;
  switch (mode) {
    case SEEK_SET:
      base = 0;
      break;
    case SEEK_CUR:
      if (position > size) {
        return AVERROR(EINVAL);
      }
      base = static_cast<int64_t>(position);
      break;
    case SEEK_END:
      base = signed_size;
      break;
    default:
      SPDL_LOG(ERROR) << "Unexpected whence value was found: " << whence;
      return AVERROR(EINVAL);
  }

  if (offset < -base || offset > (std::numeric_limits<int64_t>::max)() - base) {
    return AVERROR(EINVAL);
  }
  const int64_t next = base + offset;
  if (next > signed_size) {
    return AVERROR(EINVAL);
  }

  position = static_cast<size_t>(next);
  return next;
}

namespace {
// Opens bytes of one complete JPEG image with `jpeg_pipe`, and bytes of one
// PNG image with `png_pipe`, without the format probe. A JPEG image is read
// as one packet: the parser, which finds the image boundaries byte by byte,
// is not necessary. Other bytes open with the probe.
AVFormatInputContextPtr open_bytes(
    AVIOContext* io_ctx,
    std::string_view data,
    const DemuxConfig& dmx_cfg) {
  if (dmx_cfg.format) {
    return get_input_format_ctx(io_ctx, dmx_cfg.format, dmx_cfg.format_options);
  }
  if (auto format = get_jpeg_input_format(
          std::span{
              reinterpret_cast<const uint8_t*>(data.data()), data.size()})) {
    auto ret = get_input_format_ctx(io_ctx, format, dmx_cfg.format_options);
    ret->flags |= AVFMT_FLAG_NOPARSE;
    return ret;
  }
  return get_input_format_ctx(
      io_ctx,
      get_png_input_format(data, dmx_cfg.format_options),
      dmx_cfg.format_options);
}

class Bytes {
  std::string_view buffer;
  size_t pos = 0;

 public:
  explicit Bytes(std::string_view data) : buffer(std::move(data)) {}

  Bytes(const Bytes&) = delete;
  Bytes& operator=(const Bytes&) = delete;
  Bytes(Bytes&& other) noexcept = delete;
  Bytes& operator=(Bytes&& other) noexcept = delete;

 private:
  int read_packet(uint8_t* buf, int buf_size) {
    if (int64_t remaining = buffer.size() - pos; remaining < buf_size) {
      buf_size = static_cast<int>(remaining);
    }
    if (buf_size <= 0) {
      return AVERROR_EOF;
    }
    memcpy(buf, buffer.data() + pos, buf_size);
    pos += buf_size;
    return buf_size;
  }

  int64_t seek(int64_t offset, int whence) {
    return seek_bytes(buffer.size(), pos, offset, whence);
  }

 public:
  static int read_packet(void* opaque, uint8_t* buf, int buf_size) {
    return static_cast<Bytes*>(opaque)->read_packet(buf, buf_size);
  }

  static int64_t seek(void* opaque, int64_t offset, int whence) {
    return static_cast<Bytes*>(opaque)->seek(offset, whence);
  }
  const char* get_src() const {
    return buffer.data();
  }
  std::string_view get_buffer() const {
    return buffer;
  }
};

class BytesInterface : public DataInterface {
  Bytes obj;
  AVIOContextPtr io_ctx;
  AVFormatInputContextPtr fmt_ctx;

 public:
  BytesInterface(
      std::string_view data,
      const DemuxConfig& dmx_cfg,
      const std::optional<std::string>& name)
      : obj(data),
        io_ctx(get_io_ctx(
            &obj,
            dmx_cfg.buffer_size,
            Bytes::read_packet,
            Bytes::seek)),
        fmt_ctx(open_bytes(io_ctx.get(), data, dmx_cfg)) {
    // Set URL for error messages
    av_freep(&fmt_ctx->url);
    if (name) {
      const std::string& nm = *name;
      fmt_ctx->url = av_strdup(nm.c_str());
    } else {
      const std::string nm = detail::format(
          "<Bytes: {}>", static_cast<const void*>(obj.get_src()));
      fmt_ctx->url = av_strdup(nm.c_str());
    }
  }

  AVFormatContext* get_fmt_ctx() override {
    return fmt_ctx.get();
  }

  std::optional<std::string_view> get_data() const override {
    return obj.get_buffer();
  }
};
} // namespace
} // namespace detail

DataInterfacePtr BytesAdaptor::get_interface(
    std::string_view data,
    const DemuxConfig& dmx_cfg,
    const std::optional<std::string>& name) const {
  return DataInterfacePtr(new detail::BytesInterface{data, dmx_cfg, name});
}

} // namespace spdl::core
