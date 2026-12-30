/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/color.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"

#include <optional>
#include <stdexcept>
#include <string>

namespace spdl::core {

ColorMatrix to_color_matrix(std::string_view name) {
  if (name == "auto") {
    return ColorMatrix::Auto;
  }
  if (name == "bt601") {
    return ColorMatrix::BT601;
  }
  if (name == "bt709") {
    return ColorMatrix::BT709;
  }
  if (name == "bt2020") {
    return ColorMatrix::BT2020;
  }
  throw std::invalid_argument(
      detail::format(
          "`color_matrix` must be \"auto\", \"bt601\", \"bt709\" or "
          "\"bt2020\". Found: \"{}\".",
          std::string(name)));
}

ColorRange to_color_range(std::string_view name) {
  if (name == "auto") {
    return ColorRange::Auto;
  }
  if (name == "limited") {
    return ColorRange::Limited;
  }
  if (name == "full") {
    return ColorRange::Full;
  }
  throw std::invalid_argument(
      detail::format(
          "`color_range` must be \"auto\", \"limited\" or \"full\". Found: "
          "\"{}\".",
          std::string(name)));
}

YuvToRgb get_yuv_to_rgb(ColorMatrix matrix, ColorRange range) {
  // The luma weights of red and blue.
  double kr = 0, kb = 0;
  switch (matrix) {
    case ColorMatrix::BT601:
      kr = 0.299, kb = 0.114;
      break;
    case ColorMatrix::BT709:
      kr = 0.2126, kb = 0.0722;
      break;
    case ColorMatrix::BT2020:
      kr = 0.2627, kb = 0.0593;
      break;
    case ColorMatrix::Auto:
      throw std::invalid_argument("The color matrix is not resolved.");
  }
  if (range == ColorRange::Auto) {
    throw std::invalid_argument("The color range is not resolved.");
  }
  const bool full = range == ColorRange::Full;
  // Limited range: luma in [16, 235], chroma in [16, 240].
  const double ys = full ? 1.0 : 255.0 / 219.0;
  const double cs = full ? 1.0 : 255.0 / 224.0;
  const double kg = 1.0 - kr - kb;
  return YuvToRgb{
      .m =
          {{float(ys), 0.f, float(2 * (1 - kr) * cs)},
           {float(ys),
            float(-2 * kb * (1 - kb) / kg * cs),
            float(-2 * kr * (1 - kr) / kg * cs)},
           {float(ys), float(2 * (1 - kb) * cs), 0.f}},
      .y_offset = full ? 0.f : 16.f,
  };
}

namespace {
// Unspecified (2), reserved (3) and unknown codes give no information.
std::optional<ColorMatrix> to_matrix(int code) {
  switch (code) {
    case 1:
      return ColorMatrix::BT709;
    case 5: // BT.470BG
    case 6: // SMPTE 170M
      return ColorMatrix::BT601;
    case 9: // BT.2020 non-constant luminance
    case 10: // BT.2020 constant luminance
      return ColorMatrix::BT2020;
    case 2:
    case 3:
      return std::nullopt;
    default:
      if (code < 0 || code > 14) {
        return std::nullopt;
      }
      SPDL_LOG_FIRST_N(WARNING, 1) << detail::format(
          "The video's color matrix (H.273 code {}) is not supported. "
          "BT.601 is used.",
          code);
      return ColorMatrix::BT601;
  }
}

std::optional<ColorRange> to_range(int code) {
  switch (code) {
    case 1:
      return ColorRange::Limited;
    case 2:
      return ColorRange::Full;
    default:
      return std::nullopt;
  }
}
} // namespace

std::pair<ColorMatrix, ColorRange> resolve_color(
    ColorMatrix matrix,
    ColorRange range,
    const ColorTags& container,
    const ColorTags& bitstream) {
  if (matrix == ColorMatrix::Auto) {
    auto m = to_matrix(container.matrix);
    if (!m) {
      m = to_matrix(bitstream.matrix);
    }
    matrix = m.value_or(ColorMatrix::BT601);
  }
  if (range == ColorRange::Auto) {
    auto r = to_range(container.range);
    if (!r) {
      r = to_range(bitstream.range);
    }
    range = r.value_or(ColorRange::Limited);
  }
  return {matrix, range};
}

std::pair<ChromaSiting, ChromaSiting> get_chroma_siting(int chroma_location) {
  switch (chroma_location) {
    case 1: // left
    case 5: // bottom left
      return {ChromaSiting::Cosited, ChromaSiting::Center};
    case 3: // top left
      return {ChromaSiting::Cosited, ChromaSiting::Cosited};
    case 4: // top
      return {ChromaSiting::Center, ChromaSiting::Cosited};
    default: // unspecified, center, bottom
      return {ChromaSiting::Center, ChromaSiting::Center};
  }
}

} // namespace spdl::core
