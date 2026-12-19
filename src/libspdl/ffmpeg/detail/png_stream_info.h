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

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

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

// Whether `data` starts as a PNG image that is not animated: the PNG
// signature, the header (IHDR) as the first chunk, and no animation control
// (acTL) before the first image data chunk (IDAT). For such data, the format
// probe chooses the PNG pipe demuxer (`png_pipe`): the PNG probe matches the
// signature, and the animated PNG probe needs an animation control before
// the image data. Data after the image (for example, trailing bytes or a
// second image) does not change the choice of the probe, so it is not read.
bool is_plain_png(std::span<const uint8_t> data);

// The input format for bytes that `is_plain_png` accepts: `png_pipe`, which
// the format probe chooses for them. `std::nullopt` for other bytes, or with
// format options. Opening with the format skips the format probe, which
// tries every demuxer.
std::optional<std::string> get_png_input_format(
    std::string_view data,
    const std::optional<OptionDict>& format_options);

// Opens a path with a `.png` extension (in any case) with `png_pipe`, when
// `is_plain_png` accepts the start of the file. Returns nullptr for other
// paths and files, with format options, and for the paths that the format
// probe opens as an image sequence (with a number pattern or a glob
// character). Then the caller opens the path as before.
AVFormatInputContextPtr open_png_path(
    const std::string& url,
    const std::optional<OptionDict>& format_options);

} // namespace spdl::core::detail
