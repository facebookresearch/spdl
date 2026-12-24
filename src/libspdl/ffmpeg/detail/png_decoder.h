/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace spdl::core::detail {

// Decoding of common PNG images to RGB24 without FFmpeg's PNG decoder.
//
// FFmpeg's PNG decoder inflates the image data with zlib, and reverses the
// row filters with C code on CPUs other than x86-64. This decoder inflates
// with libdeflate, which is about twice as fast as zlib, and reverses the
// filters while it writes the RGB24 output.
//
// It decodes 8-bit grayscale, RGB, palette, grayscale with alpha and RGBA
// images that are not interlaced, and have no other chunks than IHDR, PLTE,
// IDAT, IEND, and chunks that do not change the RGB24 output (tRNS, pHYs,
// sRGB, gAMA, cHRM, sBIT). The output is the same as FFmpeg's PNG decoder with
// the conversion to RGB24 (the alpha is dropped, as the conversion does).
// Other images are left to FFmpeg's decoder.
//
// `SPDL_NATIVE_PNG=0`, read once, turns it off.

struct PngImage {
  uint32_t width = 0;
  uint32_t height = 0;
  // 0: grayscale, 2: RGB, 3: palette, 4: grayscale with alpha, 6: RGBA.
  uint8_t color_type = 0;
  // RGB entries of the palette.
  std::span<const uint8_t> palette;
  // The data of the IDAT chunks, in order.
  std::vector<std::span<const uint8_t>> idat;
};

// The image, if this decoder can decode it.
std::optional<PngImage> parse_png(std::span<const uint8_t> data);

// Whether the decoder is turned on.
bool is_native_png_enabled();

// Inflates the data of `image` into a buffer of the thread, and checks it.
// Returns false if the image data is broken.
bool inflate_png(const PngImage& image);

// Writes the image that `inflate_png` inflated last on the thread as RGB24
// rows of `dst`, `stride` bytes apart.
void write_png_rgb24(const PngImage& image, uint8_t* dst, ptrdiff_t stride);

} // namespace spdl::core::detail
