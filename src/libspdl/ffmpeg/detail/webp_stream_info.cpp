/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/webp_stream_info.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

extern "C" {
#include <libavutil/imgutils.h>
}

namespace spdl::core::detail {
namespace {
// RIFF header: "RIFF", the size of the rest of the file, and "WEBP".
constexpr size_t kRiffHeaderSize = 12;
constexpr size_t kChunkHeaderSize = 8;

// VP8X flags (WebP container specification).
constexpr uint8_t kVp8xAnimation = 0x02;
constexpr size_t kVp8xSize = 10;

// The VP8 frame header of a key frame (frame tag, start code, width and
// height), and the bytes that the decoder of the first two bits of the first
// partition reads.
constexpr size_t kVp8FrameHeaderSize = 10;
constexpr size_t kVp8PartitionBytes = 3;

// The VP8L signature and header.
constexpr uint8_t kVp8lSignature = 0x2F;
constexpr size_t kVp8lHeaderSize = 5;

// The input is read in steps of this size, up to `kMaxWebpHeaderBytes`.
constexpr size_t kWebpReadBytes = 4 * 1024;
constexpr size_t kMaxWebpHeaderBytes = 256 * 1024;

uint32_t read_le16(std::span<const uint8_t> data, size_t pos) {
  return static_cast<uint32_t>(data[pos]) |
      (static_cast<uint32_t>(data[pos + 1]) << 8);
}

uint32_t read_le24(std::span<const uint8_t> data, size_t pos) {
  return read_le16(data, pos) | (static_cast<uint32_t>(data[pos + 2]) << 16);
}

uint32_t read_le32(std::span<const uint8_t> data, size_t pos) {
  return read_le24(data, pos) | (static_cast<uint32_t>(data[pos + 3]) << 24);
}

std::string_view fourcc(std::span<const uint8_t> data, size_t pos) {
  return {reinterpret_cast<const char*>(data.data() + pos), 4};
}

bool is_valid_size(uint32_t width, uint32_t height) {
  return width > 0 && height > 0 &&
      av_image_check_size(width, height, 0, nullptr) >= 0;
}

// The boolean decoder of VP8 (RFC 6386, section 7), for the bits at the
// start of the first partition. `data` holds `kVp8PartitionBytes` bytes,
// enough for two bits.
class BoolDecoder {
  std::span<const uint8_t> data_;
  size_t pos_ = 2;
  uint32_t value_;
  uint32_t range_ = 255;
  int bit_count_ = 0;

 public:
  explicit BoolDecoder(std::span<const uint8_t> data)
      : data_(data), value_((static_cast<uint32_t>(data[0]) << 8) | data[1]) {}

  bool read_bit() {
    const uint32_t split = 1 + (((range_ - 1) * 128) >> 8);
    const uint32_t big_split = split << 8;
    const bool ret = value_ >= big_split;
    if (ret) {
      range_ -= split;
      value_ -= big_split;
    } else {
      range_ = split;
    }
    while (range_ < 128) {
      value_ <<= 1;
      range_ <<= 1;
      if (++bit_count_ == 8) {
        bit_count_ = 0;
        value_ |= pos_ < data_.size() ? uint32_t{data_[pos_++]} : 0u;
      }
    }
    return ret;
  }
};

// The header of a lossy image (the start of a VP8 chunk of `size` bytes).
// The decoder sets the matrix when the color space bit is 0, and the color
// range from the clamping bit.
WebpHeaderStatus parse_vp8(
    std::span<const uint8_t> payload,
    uint32_t size,
    bool has_alpha,
    WebpStreamParameters& params) {
  if (size < kVp8FrameHeaderSize + kVp8PartitionBytes) {
    return WebpHeaderStatus::Ineligible;
  }
  if (payload.size() < kVp8FrameHeaderSize + kVp8PartitionBytes) {
    return WebpHeaderStatus::Truncated;
  }
  const uint32_t tag = read_le24(payload, 0);
  const bool key_frame = !(tag & 1);
  const uint32_t version = (tag >> 1) & 7;
  const bool shown = tag & 0x10;
  const uint32_t first_partition_size = tag >> 5;
  if (!key_frame || version > 3 || !shown ||
      first_partition_size < kVp8PartitionBytes ||
      first_partition_size > size - kVp8FrameHeaderSize) {
    return WebpHeaderStatus::Ineligible;
  }
  if (read_le24(payload, 3) != 0x2A019D) {
    return WebpHeaderStatus::Ineligible;
  }
  const uint32_t w = read_le16(payload, 6);
  const uint32_t h = read_le16(payload, 8);
  // The decoder ignores the scaling factors (the two upper bits).
  if ((w >> 14) || (h >> 14) || !is_valid_size(w, h)) {
    return WebpHeaderStatus::Ineligible;
  }
  BoolDecoder bd{payload.subspan(kVp8FrameHeaderSize, kVp8PartitionBytes)};
  const bool unknown_color_space = bd.read_bit();
  const bool clamping = bd.read_bit();
  if (unknown_color_space) {
    return WebpHeaderStatus::Ineligible;
  }
  params.format = has_alpha ? AV_PIX_FMT_YUVA420P : AV_PIX_FMT_YUV420P;
  params.width = static_cast<int>(w);
  params.height = static_cast<int>(h);
  params.color_space = AVCOL_SPC_BT470BG;
  params.color_range = clamping ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
  return WebpHeaderStatus::Found;
}

// The header of a lossless image (the start of a VP8L chunk of `size`
// bytes): the signature, the size, the alpha hint and the version.
WebpHeaderStatus parse_vp8l(
    std::span<const uint8_t> payload,
    uint32_t size,
    WebpStreamParameters& params) {
  if (size < kVp8lHeaderSize) {
    return WebpHeaderStatus::Ineligible;
  }
  if (payload.size() < kVp8lHeaderSize) {
    return WebpHeaderStatus::Truncated;
  }
  const uint32_t bits = read_le32(payload, 1);
  const uint32_t w = (bits & 0x3FFF) + 1;
  const uint32_t h = ((bits >> 14) & 0x3FFF) + 1;
  const uint32_t version = bits >> 29;
  if (payload[0] != kVp8lSignature || version != 0 || !is_valid_size(w, h)) {
    return WebpHeaderStatus::Ineligible;
  }
  params.format = AV_PIX_FMT_ARGB;
  params.width = static_cast<int>(w);
  params.height = static_cast<int>(h);
  return WebpHeaderStatus::Found;
}

// The state of the chunks before the image data in the extended format.
struct ExtendedHeader {
  uint32_t width = 0;
  uint32_t height = 0;
  bool has_alpha = false;
  int num_alpha_chunks = 0;
};

// Parses a VP8X chunk. The decoder reads 10 bytes and continues after them,
// so other sizes are ineligible.
WebpHeaderStatus parse_vp8x(
    std::span<const uint8_t> payload,
    uint32_t size,
    ExtendedHeader& ext) {
  if (size != kVp8xSize) {
    return WebpHeaderStatus::Ineligible;
  }
  if (payload.size() < kVp8xSize) {
    return WebpHeaderStatus::Truncated;
  }
  ext.width = read_le24(payload, 4) + 1;
  ext.height = read_le24(payload, 7) + 1;
  if ((payload[0] & kVp8xAnimation) || !is_valid_size(ext.width, ext.height)) {
    return WebpHeaderStatus::Ineligible;
  }
  return WebpHeaderStatus::Found;
}

// Parses an alpha chunk. The decoder uses the alpha data when the
// compression method is 0 (none) or 1 (lossless), and skips the chunk
// otherwise.
WebpHeaderStatus parse_alph(
    std::span<const uint8_t> payload,
    uint32_t size,
    ExtendedHeader& ext) {
  if (size == 0 || ++ext.num_alpha_chunks > 1) {
    return WebpHeaderStatus::Ineligible;
  }
  if (payload.empty()) {
    return WebpHeaderStatus::Truncated;
  }
  ext.has_alpha = (payload[0] & 0x03) <= 1;
  return WebpHeaderStatus::Found;
}

// Chunks of the extended format that set no codec parameter.
bool is_metadata(std::string_view type) {
  return type == "ICCP" || type == "EXIF" || type == "XMP ";
}

bool matches_canvas(
    const WebpStreamParameters& params,
    const ExtendedHeader& ext) {
  return static_cast<uint32_t>(params.width) == ext.width &&
      static_cast<uint32_t>(params.height) == ext.height;
}

// Read the start of the input, from the current position, until the header
// of the image data. The position does not change.
std::optional<WebpStreamParameters> read_webp_stream_parameters(
    AVIOContext* pb) {
  if (!pb || !(pb->seekable & AVIO_SEEKABLE_NORMAL)) {
    return std::nullopt;
  }
  const int64_t saved = avio_tell(pb);
  const int64_t file_size = avio_size(pb);
  if (saved < 0 || file_size < 0) {
    return std::nullopt;
  }
  std::vector<uint8_t> data;
  WebpStreamParameters params;
  auto status = WebpHeaderStatus::Truncated;
  while (status == WebpHeaderStatus::Truncated &&
         data.size() < kMaxWebpHeaderBytes) {
    const size_t size = data.size();
    data.resize(size + kWebpReadBytes);
    const int n =
        avio_read(pb, data.data() + size, static_cast<int>(kWebpReadBytes));
    data.resize(size + static_cast<size_t>((std::max)(n, 0)));
    status = parse_webp_stream_parameters(data, params);
    if (n < static_cast<int>(kWebpReadBytes)) {
      break;
    }
  }
  if (avio_seek(pb, saved, SEEK_SET) != saved ||
      status != WebpHeaderStatus::Found) {
    return std::nullopt;
  }
  // The decoder needs the whole RIFF chunk in the packet.
  if (data.size() < kRiffHeaderSize ||
      file_size - saved < int64_t{read_le32(data, 4)} + 8) {
    return std::nullopt;
  }
  return params;
}
} // namespace

WebpHeaderStatus parse_webp_stream_parameters(
    std::span<const uint8_t> data,
    WebpStreamParameters& params) {
  constexpr std::string_view kRiff{"RIFF"};
  constexpr std::string_view kWebp{"WEBP"};
  // Compares the bytes of `data` that are available.
  const auto matches = [&](size_t pos, std::string_view tag) {
    if (data.size() <= pos) {
      return true;
    }
    const size_t n = (std::min)(data.size() - pos, tag.size());
    return std::memcmp(data.data() + pos, tag.data(), n) == 0;
  };
  if (!matches(0, kRiff) || !matches(8, kWebp)) {
    return WebpHeaderStatus::Ineligible;
  }
  if (data.size() < kRiffHeaderSize) {
    return WebpHeaderStatus::Truncated;
  }
  // The end of the RIFF chunk. The image data must end before it.
  const uint64_t riff_end = uint64_t{read_le32(data, 4)} + 8;

  WebpStreamParameters ret;
  ExtendedHeader ext;
  bool extended = false;
  size_t pos = kRiffHeaderSize;
  while (true) {
    if (pos + kChunkHeaderSize > data.size()) {
      return WebpHeaderStatus::Truncated;
    }
    const auto type = fourcc(data, pos);
    const uint32_t size = read_le32(data, pos + 4);
    const uint64_t end = uint64_t{pos} + kChunkHeaderSize + size + (size & 1);
    if (end > riff_end) {
      return WebpHeaderStatus::Ineligible;
    }
    const auto payload = data.subspan(pos + kChunkHeaderSize);
    const bool first = pos == kRiffHeaderSize;
    auto status = WebpHeaderStatus::Ineligible;
    if (type == "VP8 " && (first || extended)) {
      status = parse_vp8(payload, size, ext.has_alpha, ret);
    } else if (type == "VP8L" && (first || extended) && !ext.num_alpha_chunks) {
      status = parse_vp8l(payload, size, ret);
    } else if (type == "VP8X" && first) {
      extended = true;
      status = parse_vp8x(payload, size, ext);
    } else if (type == "ALPH" && extended) {
      status = parse_alph(payload, size, ext);
    } else if (is_metadata(type) && extended) {
      status = end > data.size() ? WebpHeaderStatus::Truncated
                                 : WebpHeaderStatus::Found;
    }
    if (status != WebpHeaderStatus::Found) {
      return status;
    }
    if (ret.format != AV_PIX_FMT_NONE) {
      if (extended && !matches_canvas(ret, ext)) {
        return WebpHeaderStatus::Ineligible;
      }
      params = ret;
      return WebpHeaderStatus::Found;
    }
    pos = static_cast<size_t>(end);
  }
}

int fill_webp_stream_info(AVFormatContext* fmt_ctx) {
  const std::string_view name{fmt_ctx->iformat->name};
  if ((name != "webp_pipe" && name != "image2") || fmt_ctx->nb_streams != 1 ||
      fmt_ctx->streams[0]->codecpar->codec_id != AV_CODEC_ID_WEBP) {
    return -1;
  }
  const auto p = read_webp_stream_parameters(fmt_ctx->pb);
  if (!p) {
    return -1;
  }
  AVCodecParameters* par = fmt_ctx->streams[0]->codecpar;
  par->format = p->format;
  par->width = p->width;
  par->height = p->height;
  if (p->color_space != AVCOL_SPC_UNSPECIFIED) {
    par->color_range = p->color_range;
    par->color_space = p->color_space;
  }
  return 0;
}

} // namespace spdl::core::detail
