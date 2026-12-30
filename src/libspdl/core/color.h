/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <string_view>
#include <utility>

namespace spdl::core {

/// The matrix of the YUV to RGB conversion. `Auto` follows the stream.
enum class ColorMatrix { Auto, BT601, BT709, BT2020 };

/// The range of the YUV samples. `Auto` follows the stream.
enum class ColorRange { Auto, Limited, Full };

/// Parse `"auto"`, `"bt601"`, `"bt709"` or `"bt2020"`.
/// @throws std::invalid_argument for other values.
ColorMatrix to_color_matrix(std::string_view name);

/// Parse `"auto"`, `"limited"` or `"full"`.
/// @throws std::invalid_argument for other values.
ColorRange to_color_range(std::string_view name);

/// The conversion of 8-bit YUV to RGB:
/// `[r, g, b] = m * [y - y_offset, u - 128, v - 128]`.
struct YuvToRgb {
  float m[3][3];
  float y_offset;
};

/// The conversion for a matrix and a range, neither `Auto`.
/// @throws std::invalid_argument for `Auto`.
YuvToRgb get_yuv_to_rgb(ColorMatrix matrix, ColorRange range);

/// The color tags of a stream, as H.273 codes (FFmpeg's `AVColorSpace`
/// and `AVColorRange` use the same values). 2 (matrix) and 0 (range) mean
/// unspecified. `chroma_location` is FFmpeg's `AVChromaLocation` (H.273's
/// `chroma_sample_loc_type` + 1); 0 means unspecified.
struct ColorTags {
  int matrix = 2;
  int range = 0;
  int chroma_location = 0;
};

/// Resolve `Auto` from the tags: the container's when it specifies them,
/// else the bitstream's, else BT.601 limited range (FFmpeg's default for
/// untagged video). An unusual matrix (e.g. FCC or YCgCo) is logged once and
/// mapped to BT.601.
std::pair<ColorMatrix, ColorRange> resolve_color(
    ColorMatrix matrix,
    ColorRange range,
    const ColorTags& container,
    const ColorTags& bitstream);

/// Where the chroma samples of a subsampled direction are, for the bilinear
/// chroma upsampling.
enum class ChromaSiting {
  /// Midway between the luma samples `2k` and `2k + 1` (JPEG, and the rows
  /// of MPEG-2 and H.264).
  Center,
  /// At the luma sample `2k` (the columns of MPEG-2 and H.264).
  Cosited,
};

/// The siting of the columns and of the rows of a chroma location
/// (`ColorTags::chroma_location`), as the CPU conversion takes it:
/// unspecified is center. The bottom locations, which the CPU converts with
/// the filter graph, take the rows of their top counterparts.
std::pair<ChromaSiting, ChromaSiting> get_chroma_siting(int chroma_location);

} // namespace spdl::core
