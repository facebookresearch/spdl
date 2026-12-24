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

namespace spdl::core::detail {

// The most rows that `unfilter_rows` takes at once.
inline constexpr size_t kMaxUnfilterRows = 8;

// Reverses the PNG row filters (PNG specification, 9.2) of `n` consecutive
// rows (`n <= kMaxUnfilterRows`) of `width` pixels of `bpp` bytes (1 to 4).
// `in[i]` is the filtered row `i`, starting with its filter type byte (0 to
// 4). `prev` is the unfiltered row before the first one, or nullptr for the
// first row of the image. `out[i]` receives the unfiltered row `i`. With 3
// bytes per pixel, the rows of `in`, `prev` and `out[i]` (`i < n - 1`) are
// read one byte past their end, so that byte must be readable.
//
// Each pixel of the Sub, Average and Paeth filters depends on the pixel to
// its left, so a row is a chain of dependent steps. With 3 and 4 bytes per
// pixel, SIMD code (SSSE3 on x86-64, NEON on AArch64) runs the rows as a
// wavefront: row `i` is one pixel behind row `i - 1`, so the pixels above it
// are ready, and the chains of up to 8 rows run in parallel. Two rows share
// one vector.
void unfilter_rows(
    int bpp,
    size_t width,
    const uint8_t* const* in,
    const uint8_t* prev,
    uint8_t* const* out,
    size_t n);

} // namespace spdl::core::detail
