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

// The codec parameters that the stream-info probe sets for a PNG image. The
// decoder gets them from the image header (IHDR) and the physical pixel
// dimensions (pHYs). The other values that the probe sets are the same for
// every such image: full range, and the RGB matrix (FFmpeg 6 and later).
struct PngStreamParameters {
  AVPixelFormat format = AV_PIX_FMT_NONE;
  int width = 0;
  int height = 0;
  AVRational sample_aspect_ratio = {0, 1};
};

// The result of `parse_png_stream_parameters`.
enum class PngHeaderStatus {
  Found, ///< The parameters are known.
  Truncated, ///< `data` ends before the first image data chunk (IDAT).
  Ineligible, ///< The probe is necessary (see `parse_png_stream_parameters`).
};

// Parses the chunks of a PNG image from its start (`data`) to its first image
// data chunk (IDAT).
//
// The parameters are found only for 8-bit or 16-bit gray, gray with alpha,
// RGB and RGBA images, whose chunks before the image data are only the
// header, the physical pixel dimensions, text and the modification time.
// Other images are ineligible: other bit depths, palette images, chunks that
// change the pixel format or the color properties (for example
// transparency, gamma, chromaticities, ICC profiles and significant bits),
// animated images, and malformed chunks.
PngHeaderStatus parse_png_stream_parameters(
    std::span<const uint8_t> data,
    PngStreamParameters& params);

// Fills the codec parameters of a PNG image without decoding it, so that
// `avformat_find_stream_info` is not necessary. The input must be read
// through a seekable I/O context (for example, from bytes), and the image
// must be eligible (see `parse_png_stream_parameters`).
//
// Returns the index of the stream (0), or -1 when the input is not eligible.
// Then the caller must call `avformat_find_stream_info`. The codec
// parameters and the read position do not change when the function returns
// -1.
int fill_png_stream_info(AVFormatContext* fmt_ctx);

} // namespace spdl::core::detail
