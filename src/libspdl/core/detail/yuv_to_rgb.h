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

/// How the subsampled chroma is spread to the luma samples.
enum class ChromaUpsampling {
  /// The chroma of a 2x2 (4:2:0) or 2x1 (4:2:2) block applies to each of
  /// its pixels.
  Replicate,
  /// Each luma row takes an interpolation of 4 chroma rows (see
  /// `kChromaTaps`). Horizontally, the chroma of a 2x1 block applies to both
  /// pixels. Only 10-bit 4:2:0 samples take it: 4:2:2 and 4:4:4 samples
  /// have a chroma row for each luma row.
  Bicubic,
  /// Bilinear interpolation: linear interpolation between the chroma sample
  /// positions (see `ChromaSiting`), in each subsampled direction, with the
  /// rounding of the reference JPEG decoder (IJG's `jdsample.c`). In one
  /// direction, the sample `2k` of a center-sited row is
  /// `(c[k - 1] + 3 * c[k] + 1) >> 2` and the sample `2k + 1` is
  /// `(3 * c[k] + c[k + 1] + 2) >> 2`; a cosited
  /// row gives `c[k]` and `(c[k] + c[k + 1] + 1) >> 1`. With 4:2:0, the
  /// rows are first weighted the same way without rounding (sums of 4), and
  /// the columns then give `(... + 8) >> 4` and `(... + 7) >> 4` (the
  /// biases of the samples `2k` and `2k + 1`). The samples beyond the edges
  /// repeat the edge samples. A chroma plane at most 2 samples wide is
  /// replicated (as `Replicate`), as the reference JPEG decoder does.
  Bilinear,
};

/// Where the chroma samples of a subsampled direction are, for
/// `ChromaUpsampling::Bilinear`.
enum class ChromaSiting {
  /// Midway between the luma samples `2k` and `2k + 1` (JPEG, and the rows
  /// of MPEG-2 and H.264).
  Center,
  /// At the luma sample `2k` (the columns of MPEG-2 and H.264).
  Cosited,
};

/// The fractional bits of `kChromaTaps`.
inline constexpr int kChromaTapBits = 12;

/// The weights of `ChromaUpsampling::Bicubic`, with `kChromaTapBits`
/// fractional bits (they sum to 4096).
///
/// The chroma row `k` is midway between the luma rows `2k` and `2k + 1`
/// (the "center" siting that FFmpeg's `scale` filter uses by default), so
/// the luma row `2k + p` (`p` is 0 or 1) is at the chroma row position
/// `k - 1/4 + p/2`. It takes the chroma rows `k - 2 + p` to `k + 1 + p`,
/// with the weights `kChromaTaps[p][0]` to `kChromaTaps[p][3]`. The rows
/// beyond the edges repeat the edge rows. The weights are the bicubic kernel
/// with B = 0 and C = 0.6 (the default of FFmpeg's `swscale`) at the
/// distances 1.75, 0.75, 0.25 and 1.25 (`p = 0`; mirrored for `p = 1`),
/// each rounded with the rounding error of the weights before it.
inline constexpr int16_t kChromaTaps[2][4] = {
    {-115, 985, 3572, -346},
    {-346, 3572, 985, -115}};

/// The fractional bits of the terms of `ChromaUpsampling::Bicubic`.
///
/// A 10-bit chroma sample `s` and its weight `w` give the term
/// `floor(s * w / 2^(kChromaTapBits - kChromaTermBits))`, and the
/// interpolated sample is
/// `clamp((t0 + t1 + t2 + t3 + 2^(kChromaTermBits - 1)) >> kChromaTermBits,
/// 0, 1023)`. (A term is the high 16 bits of the product of `s << 5` and
/// `w << 3`, as x86 `pmulhw` gives.) The interpolated chroma then takes
/// the conversion of `YuvToRgbCoefficients`.
inline constexpr int kChromaTermBits = 4;

/// Planar YUV samples. With 8 bits, a sample is a byte; with 10 bits, a
/// little-endian 16-bit word (FFmpeg's `yuv4xxp10le`).
struct YuvPlanes {
  const uint8_t* data[3]{};
  ptrdiff_t linesize[3]{};
  int width = 0;
  int height = 0;
  YuvSubsampling subsampling = YuvSubsampling::S420;
  int bits = 8;
  ChromaUpsampling chroma = ChromaUpsampling::Replicate;
  /// The siting of the columns and of the rows, for
  /// `ChromaUpsampling::Bilinear`.
  ChromaSiting h_siting = ChromaSiting::Center;
  ChromaSiting v_siting = ChromaSiting::Center;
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
///
/// With `jpeg` (see `make_jpeg_yuv_to_rgb_coefficients`), the chroma terms
/// take the arithmetic of the reference JPEG decoder (IJG's `jdcolor.c`)
/// instead, with `u = cb - 128` and `v = cr - 128`:
///
///   r = sat(y + ((91881 * v + 32768) >> 16))
///   g = sat(y + ((-22554 * u - 46802 * v + 32768) >> 16))
///   b = sat(y + ((116130 * u + 32768) >> 16))
struct YuvToRgbCoefficients {
  int16_t cy = 0;
  int16_t crv = 0;
  int16_t cgu = 0;
  int16_t cgv = 0;
  int16_t cbu = 0;
  int16_t y_offset = 0;
  int16_t c_offset = 0;
  bool jpeg = false;
};

/// The coefficients for samples of `bits` bits (8 or 10).
/// @throws std::invalid_argument for other `bits`, or a matrix that is not of
/// the form above (a luma weight common to the three channels, no U in red
/// and no V in blue).
YuvToRgbCoefficients make_yuv_to_rgb_coefficients(const YuvToRgb& m, int bits);

/// The coefficients of 8-bit full-range BT.601 samples (JPEG) with `jpeg`.
YuvToRgbCoefficients make_jpeg_yuv_to_rgb_coefficients();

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
/// The chroma follows `src.chroma`. With an odd width or height, the
/// subsampled chroma planes are `ceil(width / 2)` wide and
/// `ceil(height / 2)` high; with `Replicate`, the last column or row takes
/// the last chroma sample (pixel `(x, y)` of 4:2:0 takes the chroma sample
/// `(x / 2, y / 2)`). The result is the same with every implementation (see
/// `YuvToRgbCoefficients` and `kChromaTermBits`).
/// @throws std::invalid_argument If `impl` is not available, the samples are
/// not 8 or 10 bits, 8-bit 4:2:0 samples have `ChromaUpsampling::Bicubic`, or
/// 10-bit samples have `jpeg` coefficients.
void yuv_to_rgb(
    const YuvPlanes& src,
    const YuvToRgbCoefficients& coefficients,
    RgbOrder order,
    uint8_t* dst,
    ptrdiff_t dst_linesize,
    int row_begin,
    int row_end,
    YuvToRgbImpl impl = YuvToRgbImpl::Auto);

/// Whether decoding converts 10-bit frames to RGB with `yuv_to_rgb` (see
/// `DirectConverter`): yes, unless the environment variable
/// `SPDL_YUV_TO_RGB_10BIT` is "0" (read once per process). With "0", they
/// take the filter graph (FFmpeg's `swscale`).
bool is_10bit_conversion_enabled();

/// The largest number of threads that convert the frames of one decoding
/// with `yuv_to_rgb` (see `DirectConverter`): the value of the environment
/// variable `SPDL_YUV_TO_RGB_THREADS` (1 to 16, read once per process), or 4.
int get_max_conversion_threads();

} // namespace spdl::core::detail
