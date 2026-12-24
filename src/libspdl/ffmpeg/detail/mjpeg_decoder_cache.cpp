/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/mjpeg_decoder_cache.h"

#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/codec_context_release.h"
#include "libspdl/ffmpeg/detail/ctx_utils.h"
#include "libspdl/ffmpeg/detail/rational.h"

extern "C" {
#include <libavcodec/avcodec.h>
}

#include <algorithm>
#include <array>
#include <cstring>
#include <string_view>
#include <utility>

namespace spdl::core::detail {
namespace {

bool reuse_enabled() {
  static const bool enabled = !is_turned_off_by_env("SPDL_REUSE_JPEG_DECODER");
  return enabled;
}

////////////////////////////////////////////////////////////////////////////////
// The default Huffman tables (ITU-T T.81, Annex K.3), which the decoder builds
// when it opens. A table is the 16 code counts, then the values.
////////////////////////////////////////////////////////////////////////////////
constexpr std::array<uint8_t, 28> kDcLuminance = {0, 1, 5, 1, 1, 1, 1,  1, 1, 0,
                                                  0, 0, 0, 0, 0, 0, 0,  1, 2, 3,
                                                  4, 5, 6, 7, 8, 9, 10, 11};

constexpr std::array<uint8_t, 28> kDcChrominance = {
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0,  0,
    0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

constexpr std::array<uint8_t, 178> kAcLuminance = {
    0,    2,    1,    3,    3,    2,    4,    3,    5,    5,    4,    4,
    0,    0,    1,    0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32,
    0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a,
    0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55,
    0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85,
    0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2,
    0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8,
    0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

constexpr std::array<uint8_t, 178> kAcChrominance = {
    0,    2,    1,    2,    4,    4,    3,    4,    7,    5,    4,    4,
    0,    1,    2,    0x77, 0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81,
    0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17,
    0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54,
    0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83,
    0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9,
    0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6,
    0xd7, 0xd8, 0xd9, 0xda, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

// The default table of a class and an id, or an empty span (no default
// table).
std::span<const uint8_t> get_default_table(int table_class, int id) {
  if (id == 0) {
    return table_class == 0 ? std::span<const uint8_t>{kDcLuminance}
                            : std::span<const uint8_t>{kAcLuminance};
  }
  if (id == 1) {
    return table_class == 0 ? std::span<const uint8_t>{kDcChrominance}
                            : std::span<const uint8_t>{kAcChrominance};
  }
  return {};
}

constexpr uint8_t kSoi = 0xD8;
constexpr uint8_t kEoi = 0xD9;
constexpr uint8_t kSos = 0xDA;
constexpr uint8_t kDht = 0xC4;

bool is_restart(uint8_t marker) {
  return marker >= 0xD0 && marker <= 0xD7;
}

// The position after the entropy-coded data that starts at `pos`: the next
// marker other than RSTn, or the size of `data`.
size_t skip_entropy_coded_data(std::span<const uint8_t> data, size_t pos) {
  const size_t n = data.size();
  while (pos + 1 < n) {
    const auto* found = static_cast<const uint8_t*>(
        std::memchr(data.data() + pos, 0xFF, n - pos - 1));
    if (!found) {
      return n;
    }
    const auto i = static_cast<size_t>(found - data.data());
    const uint8_t next = data[i + 1];
    if (next != 0x00 && next != 0xFF && !is_restart(next)) {
      return i;
    }
    pos = i + 1;
  }
  return n;
}

// Records the tables of a DHT segment. `marker` is the position of its
// marker code. Returns false if the segment is malformed.
bool read_dht(
    std::span<const uint8_t> jpeg,
    size_t marker,
    size_t length,
    HuffmanTables& tables) {
  const auto segment = jpeg.subspan(marker + 3, length - 2);
  HuffmanTables::Segment info{.marker = marker};
  size_t pos = 0;
  while (pos < segment.size()) {
    if (segment.size() - pos < 17) {
      return false;
    }
    const int table_class = segment[pos] >> 4;
    const int id = segment[pos] & 0x0F;
    if (table_class > 1 || id > 3) {
      return false;
    }
    size_t num_values = 0;
    for (size_t i = 1; i <= 16; ++i) {
      num_values += segment[pos + i];
    }
    const size_t size = 16 + num_values;
    if (num_values > 256 || segment.size() - pos - 1 < size) {
      return false;
    }
    const auto table = segment.subspan(pos + 1, size);
    const auto default_table = get_default_table(table_class, id);
    const uint8_t bit = uint8_t{1} << (4 * table_class + id);
    tables.defined |= bit;
    info.tables |= bit;
    if (std::ranges::equal(table, default_table)) {
      tables.non_default &= static_cast<uint8_t>(~bit);
      info.non_default &= static_cast<uint8_t>(~bit);
    } else {
      tables.non_default |= bit;
      info.non_default |= bit;
    }
    pos += 1 + size;
  }
  if (tables.num_segments < HuffmanTables::kMaxSegments) {
    tables.segments[tables.num_segments++] = info;
  } else {
    tables.more_segments = true;
  }
  return true;
}

// APP15, which the decoder skips (the segment does not start with an
// identifier that the decoder reads).
constexpr uint8_t kApp15 = 0xEF;

uint16_t read_u16(std::span<const uint8_t> data, size_t pos) {
  return static_cast<uint16_t>((data[pos] << 8) | data[pos + 1]);
}

bool starts_with(std::span<const uint8_t> data, std::string_view prefix) {
  return data.size() >= prefix.size() &&
      std::memcmp(data.data(), prefix.data(), prefix.size()) == 0;
}

// Whether a segment (marker, and the data without the length) leaves state in
// the decoder for the next images (see `mjpegdec.c` of FFmpeg).
bool leaves_state(uint8_t marker, std::span<const uint8_t> data) {
  switch (marker) {
    case 0xC0: // Baseline, extended and progressive frames
    case 0xC1:
    case 0xC2:
    case kDht:
    case 0xDB: // DQT
    case 0xDD: // DRI
    case kSos:
      return false;
    case 0xFE: // COM: the comments that the decoder interprets.
      for (const char* prefix :
           {"AVID",
            "CS=ITU601",
            "Intel(R) JPEG Library",
            "Metasoft MJPEG Codec",
            "MULTISCOPE II"}) {
        if (starts_with(data, prefix)) {
          return true;
        }
      }
      return false;
    default:
      break;
  }
  if (marker >= 0xE0 && marker <= 0xEF) {
    // The application segments whose data the decoder resets for each image,
    // or ignores: JFIF, Exif, XMP, ICC profiles, Adobe, multi-picture,
    // Photoshop and Ducky segments.
    for (const char* id :
         {"JFIF",
          "JFXX",
          "Exif",
          "http",
          "ICC_",
          "Adob",
          "MPF",
          "Phot",
          "Duck"}) {
      if (starts_with(data, id)) {
        return false;
      }
    }
  }
  return true;
}

////////////////////////////////////////////////////////////////////////////////
// The decoder that the thread keeps
////////////////////////////////////////////////////////////////////////////////
struct KeptDecoder {
  AVCodecContextPtr ctx;
  uint8_t changed_tables = 0;
};

KeptDecoder& get_kept_decoder() {
  thread_local KeptDecoder kept;
  return kept;
}

AVCodecParametersPtr copy_params(const AVCodecParameters* params) {
  AVCodecParametersPtr ret{avcodec_parameters_alloc()};
  if (!ret || avcodec_parameters_copy(ret.get(), params) < 0) {
    return nullptr;
  }
  return ret;
}

// Sets up a kept decoder as `avcodec_open2` sets up a new decoder of
// `params`. Returns false on failure.
bool reset_decoder(
    AVCodecContext* ctx,
    const AVCodecParameters* params,
    Rational pkt_timebase) {
  avcodec_flush_buffers(ctx);
  if (avcodec_parameters_to_context(ctx, params) < 0) {
    return false;
  }
  ctx->pkt_timebase = to_av(pkt_timebase);
  // The MJPEG decoder sets these when it opens.
  ctx->chroma_sample_location = AVCHROMA_LOC_CENTER;
  ctx->colorspace = AVCOL_SPC_BT470BG;
  return true;
}
} // namespace

std::optional<HuffmanTables> get_huffman_tables(std::span<const uint8_t> jpeg) {
  const size_t n = jpeg.size();
  if (n < 2 || jpeg[0] != 0xFF || jpeg[1] != kSoi) {
    return std::nullopt;
  }
  HuffmanTables tables;
  size_t pos = 2;
  while (pos < n) {
    if (jpeg[pos] != 0xFF) {
      return std::nullopt;
    }
    while (pos < n && jpeg[pos] == 0xFF) {
      ++pos;
    }
    if (pos >= n) {
      return std::nullopt;
    }
    const uint8_t marker = jpeg[pos];
    if (marker == kEoi) {
      return tables;
    }
    if (marker == kSoi || marker == 0x00 || marker == 0x01 ||
        is_restart(marker) || pos + 2 >= n) {
      return std::nullopt;
    }
    const size_t length = read_u16(jpeg, pos + 1);
    if (length < 2 || pos + 1 + length > n) {
      return std::nullopt;
    }
    if (marker == kDht && !read_dht(jpeg, pos, length, tables)) {
      return std::nullopt;
    }
    tables.leaves_state |=
        leaves_state(marker, jpeg.subspan(pos + 3, length - 2));
    pos += 1 + length;
    if (marker == kSos) {
      pos = skip_entropy_coded_data(jpeg, pos);
    }
  }
  // The image ends without EOI. The decoder decodes it as far as it can.
  return tables;
}

bool is_reusable_mjpeg_decoder(
    const AVCodecParameters* params,
    const std::optional<std::string>& decoder,
    const std::optional<OptionDict>& decoder_options) {
  return reuse_enabled() && params->codec_id == AV_CODEC_ID_MJPEG && !decoder &&
      (!decoder_options || decoder_options->empty());
}

AVCodecContextPtr get_mjpeg_decoder(
    const AVCodecParameters* params,
    Rational pkt_timebase,
    MjpegDecoderState& state) {
  state.params = copy_params(params);
  state.pkt_timebase = pkt_timebase;
  state.keep = false;
  auto& kept = get_kept_decoder();
  if (state.params && kept.ctx) {
    TRACE_EVENT("decoding", "reuse_mjpeg_decoder");
    auto ctx = std::move(kept.ctx);
    if (reset_decoder(ctx.get(), params, pkt_timebase)) {
      state.changed_tables = kept.changed_tables;
      return ctx;
    }
    release_codec_context(std::move(ctx));
  }
  state.changed_tables = 0;
  return get_decode_codec_ctx_ptr(params, pkt_timebase);
}

SkippedHuffmanTables::SkippedHuffmanTables(
    uint8_t* data,
    const HuffmanTables& tables,
    uint8_t decoder_tables)
    : data_(data) {
  for (size_t i = 0; i < tables.num_segments; ++i) {
    const auto& seg = tables.segments[i];
    // The decoder has default tables where `decoder_tables` is not set.
    if (seg.non_default == 0 && (seg.tables & decoder_tables) == 0) {
      data_[seg.marker] = kApp15;
      markers_[num_markers_++] = seg.marker;
    }
    decoder_tables =
        (decoder_tables & static_cast<uint8_t>(~seg.tables)) | seg.non_default;
  }
}

SkippedHuffmanTables::SkippedHuffmanTables(
    SkippedHuffmanTables&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      markers_(other.markers_),
      num_markers_(std::exchange(other.num_markers_, 0)) {}

SkippedHuffmanTables::~SkippedHuffmanTables() {
  for (size_t i = 0; i < num_markers_; ++i) {
    data_[markers_[i]] = kDht;
  }
}

namespace {
bool is_writable(const AVPacket* packet) {
  return packet->buf && av_buffer_is_writable(packet->buf) &&
      packet->data >= packet->buf->data &&
      packet->data + packet->size <= packet->buf->data + packet->buf->size;
}
} // namespace

SkippedHuffmanTables prepare_mjpeg_decoder(
    AVCodecContextPtr& ctx,
    MjpegDecoderState& state,
    const std::vector<AVPacket*>& packets) {
  state.keep = false;
  std::optional<HuffmanTables> tables;
  if (state.params && packets.size() == 1) {
    tables = get_huffman_tables(
        {packets[0]->data, static_cast<size_t>(packets[0]->size)});
  }
  if (!tables) {
    // The decoder is not kept, so the tables do not matter.
    if (state.changed_tables) {
      release_codec_context(std::move(ctx));
      ctx = get_decode_codec_ctx_ptr(state.params.get(), state.pkt_timebase);
    }
    state.params.reset();
    return {};
  }
  // A table that the image does not define keeps its value in the decoder.
  if (state.changed_tables & ~tables->defined) {
    TRACE_EVENT("decoding", "new_mjpeg_decoder");
    release_codec_context(std::move(ctx));
    ctx = get_decode_codec_ctx_ptr(state.params.get(), state.pkt_timebase);
    state.changed_tables = 0;
  }
  const uint8_t decoder_tables = state.changed_tables;
  state.changed_tables =
      (state.changed_tables & ~tables->defined) | tables->non_default;
  state.leaves_state = tables->leaves_state;
  if (tables->more_segments || !is_writable(packets[0])) {
    return {};
  }
  return {packets[0]->data, *tables, decoder_tables};
}

void mark_mjpeg_decoded(MjpegDecoderState& state) {
  state.keep = state.params != nullptr && !state.leaves_state;
}

void put_mjpeg_decoder(AVCodecContextPtr ctx, MjpegDecoderState& state) {
  if (!state.keep || !ctx) {
    release_codec_context(std::move(ctx));
    return;
  }
  auto& kept = get_kept_decoder();
  if (kept.ctx) {
    release_codec_context(std::move(ctx));
    return;
  }
  kept.ctx = std::move(ctx);
  kept.changed_tables = state.changed_tables;
}

} // namespace spdl::core::detail
