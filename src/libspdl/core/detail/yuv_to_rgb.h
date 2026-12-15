/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/color.h>

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace spdl::core::detail {

/// The chroma layout of planar YUV.
enum class YuvSubsampling {
  S420, ///< Chroma at half width and half height.
  S422, ///< Chroma at half width.
  S444, ///< Chroma at full size.
};

/// Planar YUV samples. With 8 bits, a sample is a byte; with 10 bits, a
/// little-endian 16-bit word (FFmpeg's `yuv4xxp10le`).
struct YuvPlanes {
  const uint8_t* data[3];
  ptrdiff_t linesize[3];
  int width;
  int height;
  YuvSubsampling subsampling;
  int bits;
};

/// The interleaved 8-bit RGB layouts.
enum class RgbOrder { RGB, BGR };

/// The fixed-point form of `YuvToRgb`, for samples of `bits` bits, in 16-bit
/// arithmetic:
///
///   r = sat((mul(y', cy) + mul(v', crv) + 16) >> 5)
///   g = sat((mul(y', cy) + mul(u', cgu) + mul(v', cgv) + 16) >> 5)
///   b = sat((mul(y', cy) + mul(u', cbu) + 16) >> 5)
///
/// where `y' = (y - y_offset) << s` (likewise `u'`, `v'` with `c_offset`),
/// `s` is 7 for 8-bit and 5 for 10-bit samples (so the values span 15 bits),
/// `mul(a, c) = (a * c + 2^14) >> 15` (x86 `pmulhrsw`, Arm `sqrdmulh`), the
/// coefficients are those of `YuvToRgb` with 13 fractional bits (so `mul` keeps
/// 5 fractional bits), the sums are 16-bit (they cannot overflow), and `sat`
/// clamps to [0, 255]. Every implementation of `yuv_to_rgb` gives exactly this,
/// and it is within 1 of `YuvToRgb` in floating point.
struct YuvToRgbCoefficients {
  int16_t cy, crv, cgu, cgv, cbu;
  int16_t y_offset, c_offset;
};

/// The coefficients for samples of `bits` bits (8 or 10).
/// @throws std::invalid_argument for other `bits`, or a matrix that is not of
/// the form above (a luma weight common to the three channels, no U in red
/// and no V in blue).
YuvToRgbCoefficients make_yuv_to_rgb_coefficients(const YuvToRgb& m, int bits);

/// The implementations of `yuv_to_rgb`. They give the same result.
///
/// The SIMD implementations are compiled into every build of their
/// architecture (with per-function target attributes on GCC and Clang, and
/// without `/arch` on MSVC), and are used only after a run-time check of the
/// CPU and of the OS support for its registers.
enum class YuvToRgbImpl {
  /// The fastest one available: AVX-512 or AVX2 on x86-64, NEON on AArch64,
  /// and otherwise (an x86-64 CPU without AVX2, or another architecture)
  /// `Vector`, or `Scalar` with MSVC, which does not vectorize `Vector`. The
  /// environment variable `SPDL_YUV_TO_RGB_IMPL` (a name
  /// of `to_string`) overrides the choice, if that implementation is
  /// available, for testing.
  Auto,
  Scalar, ///< Plain C++, one pixel at a time.
  Vector, ///< Plain C++ that the compiler vectorizes.
  AVX2, ///< x86-64 AVX2 intrinsics.
  AVX512, ///< x86-64 AVX-512 (BW, VBMI) intrinsics.
  NEON, ///< AArch64 NEON intrinsics.
};

/// Whether `impl` can run on this CPU.
bool is_available(YuvToRgbImpl impl);

/// The implementation that `Auto` uses, chosen once per process.
YuvToRgbImpl get_default_impl();

/// The name of `impl`, e.g. "avx2".
std::string_view to_string(YuvToRgbImpl impl);

/// Convert rows `[row_begin, row_end)` of `src` to interleaved 8-bit RGB (or
/// BGR) at `dst` (the start of row 0; rows `dst_linesize` bytes apart).
/// The chroma of a 2x2 (4:2:0) or 2x1 (4:2:2) block applies to each of its
/// pixels. The result is the same with every implementation (see
/// `YuvToRgbCoefficients`).
/// @throws std::invalid_argument If `impl` is not available, or the
/// samples are not 8 or 10 bits.
void yuv_to_rgb(
    const YuvPlanes& src,
    const YuvToRgbCoefficients& coefficients,
    RgbOrder order,
    uint8_t* dst,
    ptrdiff_t dst_linesize,
    int row_begin,
    int row_end,
    YuvToRgbImpl impl = YuvToRgbImpl::Auto);

} // namespace spdl::core::detail
