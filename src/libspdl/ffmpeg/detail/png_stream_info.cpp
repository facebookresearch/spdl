/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/png_stream_info.h"

#include "libspdl/core/detail/env.h"
#include "libspdl/ffmpeg/detail/ctx_utils.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
}

namespace spdl::core::detail {
namespace {
constexpr std::array<uint8_t, 8>
    kPngSignature{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};

// Color types (PNG specification, 11.2.2).
constexpr int kGray = 0;
constexpr int kRgb = 2;
constexpr int kGrayAlpha = 4;
constexpr int kRgba = 6;

// The matrix that the probe sets. The decoder of FFmpeg 7 and later sets it
// when it reads the header, and the one of FFmpeg 5 and earlier does not set
// it. The one of FFmpeg 6.0 sets it only when it outputs a frame, which the
// probe does not do, and later 6.x versions can differ, so the probe runs for
// FFmpeg 6 (`std::nullopt`).
constexpr std::optional<AVColorSpace> kProbedColorSpace =
    LIBAVCODEC_VERSION_MAJOR >= 61   ? std::optional{AVCOL_SPC_RGB}
    : LIBAVCODEC_VERSION_MAJOR == 60 ? std::nullopt
                                     : std::optional{AVCOL_SPC_UNSPECIFIED};

// The input is read in steps of this size, up to `kMaxPngHeaderBytes`.
constexpr size_t kPngReadBytes = 4 * 1024;
constexpr size_t kMaxPngHeaderBytes = 256 * 1024;

uint32_t read_u32(std::span<const uint8_t> data, size_t pos) {
  return (static_cast<uint32_t>(data[pos]) << 24) |
      (static_cast<uint32_t>(data[pos + 1]) << 16) |
      (static_cast<uint32_t>(data[pos + 2]) << 8) |
      static_cast<uint32_t>(data[pos + 3]);
}

// The pixel format that the decoder sets.
AVPixelFormat get_pixel_format(int bit_depth, int color_type) {
  const bool deep = bit_depth == 16;
  switch (color_type) {
    case kGray:
      return deep ? AV_PIX_FMT_GRAY16BE : AV_PIX_FMT_GRAY8;
    case kRgb:
      return deep ? AV_PIX_FMT_RGB48BE : AV_PIX_FMT_RGB24;
    case kGrayAlpha:
      return deep ? AV_PIX_FMT_YA16BE : AV_PIX_FMT_YA8;
    case kRgba:
      return deep ? AV_PIX_FMT_RGBA64BE : AV_PIX_FMT_RGBA;
    default:
      return AV_PIX_FMT_NONE;
  }
}

bool parse_ihdr(std::span<const uint8_t> chunk, PngStreamParameters& params) {
  if (chunk.size() != 13) {
    return false;
  }
  const uint32_t width = read_u32(chunk, 0);
  const uint32_t height = read_u32(chunk, 4);
  const int bit_depth = chunk[8];
  const int color_type = chunk[9];
  // Compression, filter and interlace methods.
  if (chunk[10] != 0 || chunk[11] != 0 || chunk[12] > 1) {
    return false;
  }
  if (width == 0 || height == 0 ||
      av_image_check_size(width, height, 0, nullptr) < 0) {
    return false;
  }
  if (bit_depth != 8 && bit_depth != 16) {
    return false;
  }
  params.format = get_pixel_format(bit_depth, color_type);
  params.width = static_cast<int>(width);
  params.height = static_cast<int>(height);
  return params.format != AV_PIX_FMT_NONE;
}

// The decoder reads the two values as signed numbers, and ignores the unit.
bool parse_phys(std::span<const uint8_t> chunk, PngStreamParameters& params) {
  if (chunk.size() != 9) {
    return false;
  }
  const auto num = static_cast<int32_t>(read_u32(chunk, 0));
  const auto den = static_cast<int32_t>(read_u32(chunk, 4));
  params.sample_aspect_ratio =
      num < 0 || den < 0 ? AVRational{0, 1} : AVRational{num, den};
  return true;
}

// Chunks that set no codec parameter.
bool is_neutral(std::string_view type) {
  return type == "tEXt" || type == "zTXt" || type == "iTXt" || type == "tIME";
}

// Read the start of the input, from the current position, until the first
// image data chunk. The position does not change.
std::optional<PngStreamParameters> read_png_stream_parameters(AVIOContext* pb) {
  if (!pb || !(pb->seekable & AVIO_SEEKABLE_NORMAL)) {
    return std::nullopt;
  }
  const int64_t saved = avio_tell(pb);
  if (saved < 0) {
    return std::nullopt;
  }
  std::vector<uint8_t> data;
  PngStreamParameters params;
  auto status = PngHeaderStatus::Truncated;
  while (status == PngHeaderStatus::Truncated &&
         data.size() < kMaxPngHeaderBytes) {
    const size_t size = data.size();
    data.resize(size + kPngReadBytes);
    const int n =
        avio_read(pb, data.data() + size, static_cast<int>(kPngReadBytes));
    data.resize(size + static_cast<size_t>((std::max)(n, 0)));
    status = parse_png_stream_parameters(data, params);
    if (n < static_cast<int>(kPngReadBytes)) {
      break;
    }
  }
  if (avio_seek(pb, saved, SEEK_SET) != saved ||
      status != PngHeaderStatus::Found) {
    return std::nullopt;
  }
  return params;
}
} // namespace

PngHeaderStatus parse_png_stream_parameters(
    std::span<const uint8_t> data,
    PngStreamParameters& params) {
  const size_t sig_size = (std::min)(data.size(), kPngSignature.size());
  if (!std::equal(
          data.begin(), data.begin() + sig_size, kPngSignature.begin())) {
    return PngHeaderStatus::Ineligible;
  }
  PngStreamParameters ret;
  bool has_ihdr = false;
  bool has_phys = false;
  size_t pos = kPngSignature.size();
  while (true) {
    // A chunk: its length, type, data and CRC.
    if (pos + 8 > data.size()) {
      return PngHeaderStatus::Truncated;
    }
    const uint32_t length = read_u32(data, pos);
    const std::string_view type{
        reinterpret_cast<const char*>(data.data() + pos + 4), 4};
    if (length > 0x7FFFFFFF) {
      return PngHeaderStatus::Ineligible;
    }
    if (type == "IDAT") {
      if (!has_ihdr) {
        return PngHeaderStatus::Ineligible;
      }
      params = ret;
      return PngHeaderStatus::Found;
    }
    if (pos + 12 + length > data.size()) {
      return PngHeaderStatus::Truncated;
    }
    const auto chunk = data.subspan(pos + 8, length);
    bool ok = false;
    if (type == "IHDR") {
      ok = !has_ihdr && pos == kPngSignature.size() && parse_ihdr(chunk, ret);
      has_ihdr = true;
    } else if (type == "pHYs") {
      ok = has_ihdr && !has_phys && parse_phys(chunk, ret);
      has_phys = true;
    } else {
      ok = has_ihdr && is_neutral(type);
    }
    if (!ok) {
      return PngHeaderStatus::Ineligible;
    }
    pos += 12 + length;
  }
}

int fill_png_stream_info(AVFormatContext* fmt_ctx) {
  const std::string_view name{fmt_ctx->iformat->name};
  if (!kProbedColorSpace.has_value() ||
      (name != "png_pipe" && name != "image2") || fmt_ctx->nb_streams != 1 ||
      fmt_ctx->streams[0]->codecpar->codec_id != AV_CODEC_ID_PNG) {
    return -1;
  }
  const auto p = read_png_stream_parameters(fmt_ctx->pb);
  if (!p) {
    return -1;
  }
  AVCodecParameters* par = fmt_ctx->streams[0]->codecpar;
  par->format = p->format;
  par->width = p->width;
  par->height = p->height;
  par->sample_aspect_ratio = p->sample_aspect_ratio;
  par->color_range = AVCOL_RANGE_JPEG;
  par->color_space = *kProbedColorSpace;
  return 0;
}

////////////////////////////////////////////////////////////////////////////////
// Input format
////////////////////////////////////////////////////////////////////////////////
namespace {
constexpr const char* kPngPipe = "png_pipe";

// `SPDL_SKIP_PNG_FORMAT_PROBE=0` turns off `get_png_input_format` and
// `open_png_path`. The value is read once.
bool png_format_probe_skip_enabled() {
  static const bool enabled =
      !is_turned_off_by_env("SPDL_SKIP_PNG_FORMAT_PROBE") &&
      av_find_input_format(kPngPipe) != nullptr;
  return enabled;
}

bool has_no_options(const std::optional<OptionDict>& format_options) {
  return !format_options || format_options->empty();
}

// The rule of `is_plain_png`. `read(pos, dst, n)` reads `n` bytes at `pos`
// into `dst`, and returns whether it read them all. Only the chunk headers
// before the first image data are read.
template <typename Read>
bool check_png_head(int64_t size, const Read& read) {
  std::array<uint8_t, 8> buf{};
  if (size < 8 || !read(0, buf.data(), buf.size()) || buf != kPngSignature) {
    return false;
  }
  for (int64_t pos = 8;;) {
    if (pos + 8 > size || !read(pos, buf.data(), buf.size())) {
      return false;
    }
    const uint32_t length = read_u32(buf, 0);
    const std::string_view type{reinterpret_cast<const char*>(&buf[4]), 4};
    if (length > 0x7FFFFFFF || (pos == 8 && (type != "IHDR" || length != 13)) ||
        type == "acTL") {
      return false;
    }
    if (type == "IDAT") {
      return true;
    }
    pos += 12 + static_cast<int64_t>(length);
  }
}

bool is_plain_png(AVIOContext* pb) {
  const int64_t size = avio_size(pb);
  const int64_t saved = avio_tell(pb);
  if (size < 0 || saved < 0) {
    return false;
  }
  const bool ret =
      check_png_head(size, [&](int64_t pos, uint8_t* dst, size_t n) {
        return avio_seek(pb, pos, SEEK_SET) == pos &&
            avio_read(pb, dst, static_cast<int>(n)) == static_cast<int>(n);
      });
  return avio_seek(pb, saved, SEEK_SET) == saved && ret;
}

bool has_png_extension(std::string_view path) {
  if (path.size() < 4) {
    return false;
  }
  const auto ext = path.substr(path.size() - 4);
  return std::equal(ext.begin(), ext.end(), ".png", [](char a, char b) {
    return std::tolower(static_cast<unsigned char>(a)) == b;
  });
}
} // namespace

bool is_plain_png(std::span<const uint8_t> data) {
  return check_png_head(
      static_cast<int64_t>(data.size()),
      [&](int64_t pos, uint8_t* dst, size_t n) {
        std::memcpy(dst, data.data() + pos, n);
        return true;
      });
}

std::optional<std::string> get_png_input_format(
    std::string_view data,
    const std::optional<OptionDict>& format_options) {
  if (png_format_probe_skip_enabled() && has_no_options(format_options) &&
      is_plain_png(
          std::span{
              reinterpret_cast<const uint8_t*>(data.data()), data.size()})) {
    return kPngPipe;
  }
  return std::nullopt;
}

AVFormatInputContextPtr open_png_path(
    const std::string& url,
    const std::optional<OptionDict>& format_options) {
  // The probe opens these paths as an image sequence (`image2`).
  if (!png_format_probe_skip_enabled() || !has_no_options(format_options) ||
      !has_png_extension(url) || av_filename_number_test(url.c_str()) ||
      url.find_first_of("*?{") != std::string::npos) {
    return nullptr;
  }
  AVFormatInputContextPtr ret;
  try {
    ret = get_input_format_ctx(url, kPngPipe, std::nullopt);
  } catch (const std::runtime_error&) {
    return nullptr;
  }
  if (!ret->pb || !(ret->pb->seekable & AVIO_SEEKABLE_NORMAL) ||
      !is_plain_png(ret->pb)) {
    return nullptr;
  }
  return ret;
}

} // namespace spdl::core::detail
