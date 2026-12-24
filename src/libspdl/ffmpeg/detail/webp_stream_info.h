/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <span>

extern "C" {
#include <libavformat/avformat.h>
}

namespace spdl::core::detail {

// The codec parameters that the stream-info probe sets for a WebP image. The
// decoder gets them from the header of the image data: the VP8L header
// (lossless), or the VP8 frame header and the first two bits of its first
// partition (lossy). The color range and the matrix are set only for lossy
// images.
struct WebpStreamParameters {
  AVPixelFormat format = AV_PIX_FMT_NONE;
  int width = 0;
  int height = 0;
  AVColorRange color_range = AVCOL_RANGE_UNSPECIFIED;
  AVColorSpace color_space = AVCOL_SPC_UNSPECIFIED;
};

// The result of `parse_webp_stream_parameters`.
enum class WebpHeaderStatus {
  Found, ///< The parameters are known.
  Truncated, ///< `data` ends before the header of the image data.
  Ineligible, ///< The probe is necessary (see `parse_webp_stream_parameters`).
};

// Parses the chunks of a WebP image from its start (`data`) to the header of
// its image data (VP8 or VP8L chunk).
//
// The parameters are found for a still image in the simple format (one VP8
// or VP8L chunk), or in the extended format (VP8X) when the chunks before the
// image data are only an ICC profile, Exif or XMP metadata and, before a VP8
// chunk, one alpha chunk (ALPH). Other images are ineligible: animated
// images, other chunks before the image data, canvas sizes that differ from
// the size of the image data, image data that ends after the RIFF chunk,
// headers that the decoder rejects, VP8 frames that the decoder does not
// output (not a key frame, or not shown), unknown VP8 versions and color
// spaces, and VP8 frames with a scaling factor.
WebpHeaderStatus parse_webp_stream_parameters(
    std::span<const uint8_t> data,
    WebpStreamParameters& params);

// Fills the codec parameters of a WebP image without decoding it, so that
// `avformat_find_stream_info` is not necessary. The input must be read
// through a seekable I/O context of known size (for example, from bytes),
// must hold the whole RIFF chunk, and the image must be eligible (see
// `parse_webp_stream_parameters`).
//
// Returns the index of the stream (0), or -1 when the input is not eligible.
// Then the caller must call `avformat_find_stream_info`. The codec
// parameters and the read position do not change when the function returns
// -1.
int fill_webp_stream_info(AVFormatContext* fmt_ctx);

} // namespace spdl::core::detail
