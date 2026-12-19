/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/png_stream_info.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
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

} // namespace spdl::core::detail
