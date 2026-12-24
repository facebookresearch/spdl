/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include "libspdl/ffmpeg/detail/wrappers.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace spdl::core::detail {

// Reuse of the MJPEG decoder for single images.
//
// Opening an MJPEG decoder sets the defaults of all its options and builds its
// default Huffman decoding tables. For a small image, this takes longer than
// decoding the image. So after decoding an image, the thread keeps the
// decoder, and the next image that the thread decodes uses it.
//
// The decoder keeps the Huffman tables of the previous images. A JPEG image
// defines the tables that it uses (DHT), so a kept decoder is used only when
// the image defines again every table that the previous images changed from
// the default tables. Otherwise, a new decoder decodes the image.
//
// Some segments leave state in the decoder for the next images, which the
// decoder does not reset: comments that it interprets (for example
// "CS=ITU601", limited range), and application segments other than JFIF,
// Exif, XMP, ICC profiles, Adobe, multi-picture, Photoshop and Ducky. Other
// frame types (lossless, JPEG-LS, arithmetic coding) are not common. The
// decoder is not kept after an image with such segments.
//
// - Only the default MJPEG decoder without decoder options is kept.
// - Each thread keeps at most one decoder. It is freed when the thread exits.
// - A decoder that failed to decode an image is not kept.
//
// `SPDL_REUSE_JPEG_DECODER=0`, read once, turns the reuse off.

// The Huffman tables of a JPEG image. Bit `4 * class + id` is a table.
struct HuffmanTables {
  // The tables that the image defines.
  uint8_t defined = 0;
  // The tables whose last definition in the image differs from the default
  // table.
  uint8_t non_default = 0;
  // Whether the image has segments that leave state in the decoder.
  bool leaves_state = false;

  // A DHT segment.
  struct Segment {
    // The position of the marker code (0xC4) in the image.
    size_t marker = 0;
    // The tables that the segment defines.
    uint8_t tables = 0;
    // The tables that the segment defines with other values than the default
    // tables.
    uint8_t non_default = 0;
  };
  static constexpr size_t kMaxSegments = 8;
  // The first `kMaxSegments` DHT segments, in order.
  std::array<Segment, kMaxSegments> segments{};
  size_t num_segments = 0;
  // Whether the image has more DHT segments than `segments`.
  bool more_segments = false;
};

// The Huffman tables that `jpeg` defines, or `std::nullopt` if the markers
// cannot be read.
std::optional<HuffmanTables> get_huffman_tables(std::span<const uint8_t> jpeg);

// The state of a decoder that can be kept.
struct MjpegDecoderState {
  // To open a new decoder when the kept decoder cannot decode an image.
  AVCodecParametersPtr params;
  Rational pkt_timebase;
  // The Huffman tables in the decoder that differ from the default tables.
  uint8_t changed_tables = 0;
  // Whether the image leaves other state in the decoder.
  bool leaves_state = false;
  // Whether the thread keeps the decoder after use. Set when an image is
  // decoded.
  bool keep = false;
};

// Whether a decoder of `params` can be kept.
bool is_reusable_mjpeg_decoder(
    const AVCodecParameters* params,
    const std::optional<std::string>& decoder,
    const std::optional<OptionDict>& decoder_options);

// The decoder that the thread keeps, set up for `params` as a new decoder
// is, or a new decoder. `state` is set for the decoder.
AVCodecContextPtr get_mjpeg_decoder(
    const AVCodecParameters* params,
    Rational pkt_timebase,
    MjpegDecoderState& state);

// The DHT segments that define only tables that the decoder already has
// are turned into APP15 segments, which the decoder skips, so that it does
// not build these tables again. The packet is restored when this is
// destroyed. Only a writable packet is changed.
class SkippedHuffmanTables {
  uint8_t* data_ = nullptr;
  std::array<size_t, HuffmanTables::kMaxSegments> markers_{};
  size_t num_markers_ = 0;

 public:
  SkippedHuffmanTables() = default;
  SkippedHuffmanTables(
      uint8_t* data,
      const HuffmanTables& tables,
      uint8_t decoder_tables);
  SkippedHuffmanTables(const SkippedHuffmanTables&) = delete;
  SkippedHuffmanTables& operator=(const SkippedHuffmanTables&) = delete;
  SkippedHuffmanTables(SkippedHuffmanTables&& other) noexcept;
  SkippedHuffmanTables& operator=(SkippedHuffmanTables&&) = delete;
  ~SkippedHuffmanTables();

  size_t size() const {
    return num_markers_;
  }
};

// Call before decoding `packets` (one JPEG image). Replaces `ctx` with a new
// decoder when the image does not define the changed tables of `ctx`, and
// records the tables of the image in `state`. The decoder is not kept after
// use unless `mark_mjpeg_decoded` is called. The returned object must live
// until the image is decoded.
[[nodiscard]] SkippedHuffmanTables prepare_mjpeg_decoder(
    AVCodecContextPtr& ctx,
    MjpegDecoderState& state,
    const std::vector<AVPacket*>& packets);

// Call after the image is decoded.
void mark_mjpeg_decoded(MjpegDecoderState& state);

// Keeps the decoder for the thread if `state.keep`, or frees it.
void put_mjpeg_decoder(AVCodecContextPtr ctx, MjpegDecoderState& state);

} // namespace spdl::core::detail
