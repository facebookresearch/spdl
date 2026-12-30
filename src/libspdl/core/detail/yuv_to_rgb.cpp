/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/yuv_to_rgb.h"

#include "libspdl/core/detail/format.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define SPDL_YUV_X86
#if defined(_WIN32)
#include <intrin.h>
#endif
#include <immintrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define SPDL_YUV_NEON
#include <arm_neon.h>
#endif

namespace spdl::core::detail {
namespace {

constexpr int kFractionBits = 13;
// The fractional bits of the sums.
constexpr int kSumBits = 5;

int16_t to_fixed(float v) {
  const auto ret = std::lround(v * (1 << kFractionBits));
  if (ret < INT16_MIN || ret > INT16_MAX) {
    throw std::invalid_argument(
        detail::format("A YUV to RGB coefficient is out of range: {}", v));
  }
  return static_cast<int16_t>(ret);
}

////////////////////////////////////////////////////////////////////////////////
// Layouts
////////////////////////////////////////////////////////////////////////////////
// The layout of a conversion, as template parameters: the sample type, the
// horizontal and vertical chroma subsampling shifts, the output order, and
// whether the chroma terms take the arithmetic of the reference JPEG decoder
// (`YuvToRgbCoefficients::jpeg`).
template <typename T, int HS, int VS, bool BGR, bool JPEG = false>
struct Layout {
  using Sample = T;
  static constexpr int kHShift = HS;
  static constexpr int kVShift = VS;
  static constexpr bool kBGR = BGR;
  static constexpr bool kJpeg = JPEG;
  // The left shift of the samples, so that their values span 15 bits.
  static constexpr int kShift = sizeof(T) == 1 ? 7 : 5;
};

template <typename T>
const T* row(const uint8_t* plane, ptrdiff_t linesize, int y) {
  return reinterpret_cast<const T*>(plane + linesize * y);
}

// The planes of a row (or of two rows sharing their chroma).
template <typename L>
struct Rows {
  using T = typename L::Sample;
  const T* y;
  const T* y2;
  const T* u;
  const T* v;

  Rows(const YuvPlanes& s, int r, bool two)
      : y{row<T>(s.data[0], s.linesize[0], r)},
        y2{two ? row<T>(s.data[0], s.linesize[0], r + 1) : nullptr},
        u{row<T>(s.data[1], s.linesize[1], r >> L::kVShift)},
        v{row<T>(s.data[2], s.linesize[2], r >> L::kVShift)} {}
};

////////////////////////////////////////////////////////////////////////////////
// Scalar
////////////////////////////////////////////////////////////////////////////////
inline int32_t mul(int32_t a, int32_t c) {
  return (a * c + (1 << 14)) >> 15;
}

inline uint8_t sat(int32_t v) {
  return static_cast<uint8_t>((std::min)((std::max)(v >> kSumBits, 0), 255));
}

// The chroma terms of the reference JPEG decoder (see `YuvToRgbCoefficients`),
// of `u = cb - 128` and `v = cr - 128`.
inline int32_t jpeg_red(int32_t v) {
  return (91881 * v + 32768) >> 16;
}
inline int32_t jpeg_green(int32_t u, int32_t v) {
  return (-22554 * u - 46802 * v + 32768) >> 16;
}
inline int32_t jpeg_blue(int32_t u) {
  return (116130 * u + 32768) >> 16;
}

// The chroma terms of a pixel, with `kSumBits` fractional bits and without
// the rounding: those of `YuvToRgbCoefficients`, or with `JPEG`, those of the
// reference JPEG decoder (whose luma term is then `y << kSumBits`).
struct Terms {
  int32_t r, g, b;
};

template <typename L>
inline Terms chroma_terms(int32_t u, int32_t v, const YuvToRgbCoefficients& c) {
  if constexpr (L::kJpeg) {
    u -= c.c_offset;
    v -= c.c_offset;
    return {
        jpeg_red(v) * (1 << kSumBits),
        jpeg_green(u, v) * (1 << kSumBits),
        jpeg_blue(u) * (1 << kSumBits)};
  } else {
    const int32_t us = (u - c.c_offset) << L::kShift;
    const int32_t vs = (v - c.c_offset) << L::kShift;
    return {mul(vs, c.crv), mul(us, c.cgu) + mul(vs, c.cgv), mul(us, c.cbu)};
  }
}

// The pixels `[x0, x1)` of one row, one at a time.
template <typename L>
inline void scalar_pixels(
    const typename L::Sample* __restrict y,
    const typename L::Sample* __restrict u,
    const typename L::Sample* __restrict v,
    const YuvToRgbCoefficients& coefficients,
    uint8_t* __restrict d,
    int x0,
    int x1) {
  constexpr int32_t round = 1 << (kSumBits - 1);
  // Copies, which the output does not alias.
  const YuvToRgbCoefficients c = coefficients;
  for (int x = x0; x < x1; ++x) {
    const int32_t yy = mul((y[x] - c.y_offset) << L::kShift, c.cy);
    const Terms t = chroma_terms<L>(u[x >> L::kHShift], v[x >> L::kHShift], c);
    const auto r = sat(yy + t.r + round);
    const auto g = sat(yy + t.g + round);
    const auto b = sat(yy + t.b + round);
    d[3 * x + 0] = L::kBGR ? b : r;
    d[3 * x + 1] = g;
    d[3 * x + 2] = L::kBGR ? r : b;
  }
}

template <typename L>
void scalar_rows(
    const YuvPlanes& s,
    const YuvToRgbCoefficients& c,
    uint8_t* d,
    uint8_t* d2,
    int y) {
  const Rows<L> r{s, y, d2 != nullptr};
  scalar_pixels<L>(r.y, r.u, r.v, c, d, 0, s.width);
  if (d2) {
    scalar_pixels<L>(r.y2, r.u, r.v, c, d2, 0, s.width);
  }
}

////////////////////////////////////////////////////////////////////////////////
// Plain C++ for the compiler to vectorize
////////////////////////////////////////////////////////////////////////////////
// The chroma terms are computed once for a block of a row (or two rows), with
// the chroma spread to the luma width, then each row's channels are computed
// into separate arrays and interleaved.
template <typename L>
void vector_rows(
    const YuvPlanes& s,
    const YuvToRgbCoefficients& c,
    uint8_t* d,
    uint8_t* d2,
    int y) {
  constexpr int kBlock = 256;
  constexpr int16_t round = 1 << (kSumBits - 1);
  const Rows<L> rows{s, y, d2 != nullptr};
  using T = typename L::Sample;
  const T* __restrict ur = rows.u;
  const T* __restrict vr = rows.v;
  alignas(64) int16_t cr[kBlock], cg[kBlock], cb[kBlock];
  alignas(64) uint8_t rs[kBlock], gs[kBlock], bs[kBlock];
  // A copy, which the output does not alias.
  const YuvToRgbCoefficients k = c;
  const int32_t cy = c.cy, yo = c.y_offset;
  for (int x0 = 0; x0 < s.width; x0 += kBlock) {
    const int n = (std::min)(kBlock, s.width - x0);
    for (int i = 0; i < n; ++i) {
      const int ci = (x0 + i) >> L::kHShift;
      const Terms t = chroma_terms<L>(ur[ci], vr[ci], k);
      cr[i] = static_cast<int16_t>(t.r + round);
      cg[i] = static_cast<int16_t>(t.g + round);
      cb[i] = static_cast<int16_t>(t.b + round);
    }
    for (int row = 0; row < (d2 ? 2 : 1); ++row) {
      const T* __restrict yr = (row ? rows.y2 : rows.y) + x0;
      for (int i = 0; i < n; ++i) {
        const int32_t yy = mul((yr[i] - yo) << L::kShift, cy);
        const int32_t r = (yy + cr[i]) >> kSumBits;
        const int32_t g = (yy + cg[i]) >> kSumBits;
        const int32_t b = (yy + cb[i]) >> kSumBits;
        rs[i] = static_cast<uint8_t>(r < 0 ? 0 : (r > 255 ? 255 : r));
        gs[i] = static_cast<uint8_t>(g < 0 ? 0 : (g > 255 ? 255 : g));
        bs[i] = static_cast<uint8_t>(b < 0 ? 0 : (b > 255 ? 255 : b));
      }
      uint8_t* __restrict out = (row ? d2 : d) + 3 * x0;
      const uint8_t* __restrict first = L::kBGR ? bs : rs;
      const uint8_t* __restrict last = L::kBGR ? rs : bs;
      for (int i = 0; i < n; ++i) {
        out[3 * i + 0] = first[i];
        out[3 * i + 1] = gs[i];
        out[3 * i + 2] = last[i];
      }
    }
  }
}

// The blocks of `width` pixels for a vector loop of `n` pixels: `fn(x)` for
// each block, the last one overlapping the previous one (at an even start,
// for the chroma). Returns the first pixel not converted (the last pixel of
// an odd width, or all of a row narrower than `n`).
template <int N, typename Fn>
inline int for_each_block(int width, Fn&& fn) {
  if (width < N) {
    return 0;
  }
  int x = 0;
  for (; x + N <= width; x += N) {
    fn(x);
  }
  if (x < width) {
    x = (width - N) & ~1;
    fn(x);
    x += N;
  }
  return x;
}

////////////////////////////////////////////////////////////////////////////////
// x86
////////////////////////////////////////////////////////////////////////////////
#ifdef SPDL_YUV_X86
#if defined(__GNUC__) || defined(__clang__)
#define SPDL_AVX2 __attribute__((target("avx2")))
#define SPDL_AVX512 __attribute__((target("avx512f,avx512bw,avx512vbmi")))
#define SPDL_XSAVE __attribute__((target("xsave")))
#else
// MSVC compiles AVX2 and AVX-512 intrinsics without `/arch`.
#define SPDL_AVX2
#define SPDL_AVX512
#define SPDL_XSAVE
#endif

// The SIMD extensions that the CPU has and the OS saves the registers of.
struct X86Features {
  bool avx2 = false;
  bool avx512 = false;
};

#if defined(_WIN32)
SPDL_XSAVE X86Features detect_x86_features() {
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) {
    return {};
  }
  __cpuid(r, 1);
  constexpr int kOsxsave = 1 << 27;
  constexpr int kAvx = 1 << 28;
  if (!(r[2] & kOsxsave) || !(r[2] & kAvx)) {
    return {};
  }
  // XCR0: XMM and YMM state (bits 1, 2), and opmask and ZMM state (5 to 7).
  const auto xcr0 = _xgetbv(0);
  const bool ymm = (xcr0 & 0x6) == 0x6;
  const bool zmm = (xcr0 & 0xe6) == 0xe6;
  __cpuidex(r, 7, 0);
  const bool avx2 = (r[1] >> 5) & 1;
  const bool avx512 = ((r[1] >> 16) & 1) && ((r[1] >> 30) & 1) &&
      ((r[2] >> 1) & 1); // F, BW, VBMI
  return {.avx2 = ymm && avx2, .avx512 = zmm && avx512};
}
#else
// GCC's and Clang's checks include the OS support (XGETBV).
X86Features detect_x86_features() {
  return {
      .avx2 = __builtin_cpu_supports("avx2") != 0,
      .avx512 = __builtin_cpu_supports("avx512f") &&
          __builtin_cpu_supports("avx512bw") &&
          __builtin_cpu_supports("avx512vbmi")};
}
#endif

const X86Features& get_x86_features() {
  static const X86Features features = detect_x86_features();
  return features;
}

// 16 samples as 16-bit lanes, in order.
SPDL_AVX2 inline __m256i load16(const uint8_t* p) {
  return _mm256_cvtepu8_epi16(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
SPDL_AVX2 inline __m256i load16(const uint16_t* p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
SPDL_AVX2 inline __m256i load16(const int16_t* p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
// 8 chroma samples, each twice, as 16 16-bit lanes.
SPDL_AVX2 inline __m256i load8x2(const uint8_t* p) {
  const __m128i c = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
  return _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(c, c));
}
SPDL_AVX2 inline __m256i load8x2(const uint16_t* p) {
  const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  return _mm256_set_m128i(_mm_unpackhi_epi16(c, c), _mm_unpacklo_epi16(c, c));
}

// Interleave 8 pixels (the bytes 0-7 of `ab` are the first channel, 8-15 the
// second, and 0-7 of `cc` the third) into 24 bytes.
SPDL_AVX2 inline void store8(__m128i ab, __m128i cc, uint8_t* out) {
  const __m128i m_ab0 =
      _mm_setr_epi8(0, 8, -1, 1, 9, -1, 2, 10, -1, 3, 11, -1, 4, 12, -1, 5);
  const __m128i m_c0 =
      _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
  const __m128i m_ab1 = _mm_setr_epi8(
      13, -1, 6, 14, -1, 7, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i m_c1 = _mm_setr_epi8(
      -1, 5, -1, -1, 6, -1, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i lo =
      _mm_or_si128(_mm_shuffle_epi8(ab, m_ab0), _mm_shuffle_epi8(cc, m_c0));
  const __m128i hi =
      _mm_or_si128(_mm_shuffle_epi8(ab, m_ab1), _mm_shuffle_epi8(cc, m_c1));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), lo);
  _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 16), hi);
}

struct Coef256 {
  __m256i cy, crv, cgu, cgv, cbu, y_offset, c_offset, round;
};

SPDL_AVX2 inline Coef256 make_coef256(const YuvToRgbCoefficients& c) {
  return {
      _mm256_set1_epi16(c.cy),
      _mm256_set1_epi16(c.crv),
      _mm256_set1_epi16(c.cgu),
      _mm256_set1_epi16(c.cgv),
      _mm256_set1_epi16(c.cbu),
      _mm256_set1_epi16(c.y_offset),
      _mm256_set1_epi16(c.c_offset),
      _mm256_set1_epi16(1 << (kSumBits - 1))};
}

// The chroma terms of 16 pixels, with the rounding.
struct Chroma256 {
  __m256i r, g, b;
};

// `(a * c + 32768) >> 16` of the 16-bit lanes `a` (|a| < 2^14), from the high
// half of `2 * a * c`.
SPDL_AVX2 inline __m256i mul_round16(__m256i a, int16_t c) {
  const __m256i hi =
      _mm256_mulhi_epi16(_mm256_add_epi16(a, a), _mm256_set1_epi16(c));
  return _mm256_srai_epi16(_mm256_add_epi16(hi, _mm256_set1_epi16(1)), 1);
}

// The terms of the reference JPEG decoder (see `jpeg_red`) of
// `u = cb - 128` and `v = cr - 128`, with 91881 = 65536 + 26345,
// 116130 = 131072 - 14942 and -46802 = -65536 + 18734. Green takes the sum of
// its two products in 32 bits.
SPDL_AVX2 inline Chroma256 jpeg_chroma256(__m256i u, __m256i v) {
  const __m256i weights = _mm256_set1_epi32(
      static_cast<int32_t>((uint32_t{18734} << 16) | uint16_t{0xa7e6}));
  static_assert(static_cast<int16_t>(0xa7e6) == -22554);
  const __m256i half = _mm256_set1_epi32(32768);
  const __m256i lo = _mm256_srai_epi32(
      _mm256_add_epi32(
          _mm256_madd_epi16(_mm256_unpacklo_epi16(u, v), weights), half),
      16);
  const __m256i hi = _mm256_srai_epi32(
      _mm256_add_epi32(
          _mm256_madd_epi16(_mm256_unpackhi_epi16(u, v), weights), half),
      16);
  return {
      _mm256_add_epi16(v, mul_round16(v, 26345)),
      _mm256_sub_epi16(_mm256_packs_epi32(lo, hi), v),
      _mm256_add_epi16(_mm256_add_epi16(u, u), mul_round16(u, -14942))};
}

template <typename L>
SPDL_AVX2 inline Chroma256
chroma256(const Rows<L>& rows, int x, const Coef256& k) {
  __m256i u, v;
  if constexpr (L::kHShift == 1) {
    u = load8x2(rows.u + x / 2);
    v = load8x2(rows.v + x / 2);
  } else {
    u = load16(rows.u + x);
    v = load16(rows.v + x);
  }
  if constexpr (L::kJpeg) {
    const Chroma256 t = jpeg_chroma256(
        _mm256_sub_epi16(u, k.c_offset), _mm256_sub_epi16(v, k.c_offset));
    return {
        _mm256_add_epi16(_mm256_slli_epi16(t.r, kSumBits), k.round),
        _mm256_add_epi16(_mm256_slli_epi16(t.g, kSumBits), k.round),
        _mm256_add_epi16(_mm256_slli_epi16(t.b, kSumBits), k.round)};
  }
  u = _mm256_slli_epi16(_mm256_sub_epi16(u, k.c_offset), L::kShift);
  v = _mm256_slli_epi16(_mm256_sub_epi16(v, k.c_offset), L::kShift);
  return {
      _mm256_add_epi16(_mm256_mulhrs_epi16(v, k.crv), k.round),
      _mm256_add_epi16(
          _mm256_add_epi16(
              _mm256_mulhrs_epi16(u, k.cgu), _mm256_mulhrs_epi16(v, k.cgv)),
          k.round),
      _mm256_add_epi16(_mm256_mulhrs_epi16(u, k.cbu), k.round)};
}

template <typename L>
SPDL_AVX2 inline void luma256(
    const typename L::Sample* y,
    const Chroma256& ch,
    const Coef256& k,
    uint8_t* out) {
  const __m256i yy = _mm256_mulhrs_epi16(
      _mm256_slli_epi16(_mm256_sub_epi16(load16(y), k.y_offset), L::kShift),
      k.cy);
  const __m256i r = _mm256_srai_epi16(_mm256_add_epi16(yy, ch.r), kSumBits);
  const __m256i g = _mm256_srai_epi16(_mm256_add_epi16(yy, ch.g), kSumBits);
  const __m256i b = _mm256_srai_epi16(_mm256_add_epi16(yy, ch.b), kSumBits);
  // Bytes: the first channel and green, and the last channel, per 128-bit
  // half (8 pixels each).
  const __m256i first_g = _mm256_packus_epi16(L::kBGR ? b : r, g);
  const __m256i last = _mm256_packus_epi16(L::kBGR ? r : b, L::kBGR ? r : b);
  store8(_mm256_castsi256_si128(first_g), _mm256_castsi256_si128(last), out);
  store8(
      _mm256_extracti128_si256(first_g, 1),
      _mm256_extracti128_si256(last, 1),
      out + 24);
}

template <typename L>
SPDL_AVX2 void avx2_rows(
    const YuvPlanes& s,
    const YuvToRgbCoefficients& c,
    uint8_t* d,
    uint8_t* d2,
    int y) {
  const Rows<L> rows{s, y, d2 != nullptr};
  const Coef256 k = make_coef256(c);
  int x = 0;
  // A loop instead of `for_each_block`: lambdas do not take the target.
  for (bool last = false; !last && s.width >= 16 && x < s.width; x += 16) {
    if (x + 16 > s.width) {
      x = (s.width - 16) & ~1;
      last = true;
    }
    const Chroma256 ch = chroma256<L>(rows, x, k);
    luma256<L>(rows.y + x, ch, k, d + 3 * x);
    if (d2) {
      luma256<L>(rows.y2 + x, ch, k, d2 + 3 * x);
    }
  }
  scalar_pixels<L>(rows.y, rows.u, rows.v, c, d, x, s.width);
  if (d2) {
    scalar_pixels<L>(rows.y2, rows.u, rows.v, c, d2, x, s.width);
  }
}

// The interleave of three channels of 32 pixels into 96 bytes, for
// `permutex2var`: after the packs, 128-bit lane `q` of `ab` holds pixels
// 8q..8q+7 of the first channel (bytes 0-7) and green (8-15), and of `cc`
// the last channel (0-7); indexes 64-127 select `cc`.
struct Interleave512 {
  alignas(64) uint8_t idx[2][64];
};
constexpr Interleave512 make_interleave512() {
  Interleave512 ret{};
  for (int o = 0; o < 96; ++o) {
    const int p = o / 3, j = o % 3, q = p / 8, i = p % 8;
    const int src = j == 0 ? 16 * q + i
        : j == 1           ? 16 * q + 8 + i
                           : 64 + 16 * q + i;
    ret.idx[o / 64][o % 64] = static_cast<uint8_t>(src);
  }
  return ret;
}
constexpr Interleave512 kInterleave512 = make_interleave512();

// Each of 16 16-bit lanes twice, for `permutexvar`.
struct Duplicate512 {
  alignas(64) uint16_t idx[32];
};
constexpr Duplicate512 make_duplicate512() {
  Duplicate512 ret{};
  for (int i = 0; i < 32; ++i) {
    ret.idx[i] = static_cast<uint16_t>(i / 2);
  }
  return ret;
}
constexpr Duplicate512 kDuplicate512 = make_duplicate512();

struct Coef512 {
  __m512i cy, crv, cgu, cgv, cbu, y_offset, c_offset, round, dup;
  __m512i perm[2];
};

SPDL_AVX512 inline Coef512 make_coef512(const YuvToRgbCoefficients& c) {
  return {
      _mm512_set1_epi16(c.cy),
      _mm512_set1_epi16(c.crv),
      _mm512_set1_epi16(c.cgu),
      _mm512_set1_epi16(c.cgv),
      _mm512_set1_epi16(c.cbu),
      _mm512_set1_epi16(c.y_offset),
      _mm512_set1_epi16(c.c_offset),
      _mm512_set1_epi16(1 << (kSumBits - 1)),
      _mm512_load_si512(kDuplicate512.idx),
      {_mm512_load_si512(kInterleave512.idx[0]),
       _mm512_load_si512(kInterleave512.idx[1])}};
}

// 32 samples as 16-bit lanes, in order.
SPDL_AVX512 inline __m512i load32(const uint8_t* p) {
  return _mm512_cvtepu8_epi16(
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}
SPDL_AVX512 inline __m512i load32(const uint16_t* p) {
  return _mm512_loadu_si512(p);
}
// 16 chroma samples, each twice, as 32 16-bit lanes.
SPDL_AVX512 inline __m512i load16x2(const uint8_t* p, const Coef512& k) {
  return _mm512_permutexvar_epi16(
      k.dup,
      _mm512_cvtepu8_epi16(_mm256_zextsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))));
}
SPDL_AVX512 inline __m512i load16x2(const uint16_t* p, const Coef512& k) {
  return _mm512_permutexvar_epi16(
      k.dup,
      _mm512_zextsi256_si512(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))));
}

struct Chroma512 {
  __m512i r, g, b;
};

// As `mul_round16`.
SPDL_AVX512 inline __m512i mul_round32(__m512i a, int16_t c) {
  const __m512i hi =
      _mm512_mulhi_epi16(_mm512_add_epi16(a, a), _mm512_set1_epi16(c));
  return _mm512_srai_epi16(_mm512_add_epi16(hi, _mm512_set1_epi16(1)), 1);
}

// As `jpeg_chroma256`.
SPDL_AVX512 inline Chroma512 jpeg_chroma512(__m512i u, __m512i v) {
  const __m512i weights = _mm512_set1_epi32(
      static_cast<int32_t>((uint32_t{18734} << 16) | uint16_t{0xa7e6}));
  const __m512i half = _mm512_set1_epi32(32768);
  const __m512i lo = _mm512_srai_epi32(
      _mm512_add_epi32(
          _mm512_madd_epi16(_mm512_unpacklo_epi16(u, v), weights), half),
      16);
  const __m512i hi = _mm512_srai_epi32(
      _mm512_add_epi32(
          _mm512_madd_epi16(_mm512_unpackhi_epi16(u, v), weights), half),
      16);
  return {
      _mm512_add_epi16(v, mul_round32(v, 26345)),
      _mm512_sub_epi16(_mm512_packs_epi32(lo, hi), v),
      _mm512_add_epi16(_mm512_add_epi16(u, u), mul_round32(u, -14942))};
}

template <typename L>
SPDL_AVX512 inline Chroma512
chroma512(const Rows<L>& rows, int x, const Coef512& k) {
  __m512i u, v;
  if constexpr (L::kHShift == 1) {
    u = load16x2(rows.u + x / 2, k);
    v = load16x2(rows.v + x / 2, k);
  } else {
    u = load32(rows.u + x);
    v = load32(rows.v + x);
  }
  if constexpr (L::kJpeg) {
    const Chroma512 t = jpeg_chroma512(
        _mm512_sub_epi16(u, k.c_offset), _mm512_sub_epi16(v, k.c_offset));
    return {
        _mm512_add_epi16(_mm512_slli_epi16(t.r, kSumBits), k.round),
        _mm512_add_epi16(_mm512_slli_epi16(t.g, kSumBits), k.round),
        _mm512_add_epi16(_mm512_slli_epi16(t.b, kSumBits), k.round)};
  }
  u = _mm512_slli_epi16(_mm512_sub_epi16(u, k.c_offset), L::kShift);
  v = _mm512_slli_epi16(_mm512_sub_epi16(v, k.c_offset), L::kShift);
  return {
      _mm512_add_epi16(_mm512_mulhrs_epi16(v, k.crv), k.round),
      _mm512_add_epi16(
          _mm512_add_epi16(
              _mm512_mulhrs_epi16(u, k.cgu), _mm512_mulhrs_epi16(v, k.cgv)),
          k.round),
      _mm512_add_epi16(_mm512_mulhrs_epi16(u, k.cbu), k.round)};
}

template <typename L>
SPDL_AVX512 inline void luma512(
    const typename L::Sample* y,
    const Chroma512& ch,
    const Coef512& k,
    uint8_t* out) {
  const __m512i yy = _mm512_mulhrs_epi16(
      _mm512_slli_epi16(_mm512_sub_epi16(load32(y), k.y_offset), L::kShift),
      k.cy);
  const __m512i r = _mm512_srai_epi16(_mm512_add_epi16(yy, ch.r), kSumBits);
  const __m512i g = _mm512_srai_epi16(_mm512_add_epi16(yy, ch.g), kSumBits);
  const __m512i b = _mm512_srai_epi16(_mm512_add_epi16(yy, ch.b), kSumBits);
  const __m512i ab = _mm512_packus_epi16(L::kBGR ? b : r, g);
  const __m512i cc = _mm512_packus_epi16(L::kBGR ? r : b, L::kBGR ? r : b);
  _mm512_storeu_si512(out, _mm512_permutex2var_epi8(ab, k.perm[0], cc));
  _mm256_storeu_si256(
      reinterpret_cast<__m256i*>(out + 64),
      _mm512_castsi512_si256(_mm512_permutex2var_epi8(ab, k.perm[1], cc)));
}

template <typename L>
SPDL_AVX512 void avx512_rows(
    const YuvPlanes& s,
    const YuvToRgbCoefficients& c,
    uint8_t* d,
    uint8_t* d2,
    int y) {
  const Rows<L> rows{s, y, d2 != nullptr};
  const Coef512 k = make_coef512(c);
  int x = 0;
  for (bool last = false; !last && s.width >= 32 && x < s.width; x += 32) {
    if (x + 32 > s.width) {
      x = (s.width - 32) & ~1;
      last = true;
    }
    const Chroma512 ch = chroma512<L>(rows, x, k);
    luma512<L>(rows.y + x, ch, k, d + 3 * x);
    if (d2) {
      luma512<L>(rows.y2 + x, ch, k, d2 + 3 * x);
    }
  }
  scalar_pixels<L>(rows.y, rows.u, rows.v, c, d, x, s.width);
  if (d2) {
    scalar_pixels<L>(rows.y2, rows.u, rows.v, c, d2, x, s.width);
  }
}
#endif

////////////////////////////////////////////////////////////////////////////////
// AArch64
////////////////////////////////////////////////////////////////////////////////
#ifdef SPDL_YUV_NEON
// 16 samples, shifted left by `L::kShift`, as two vectors of 8 16-bit lanes.
inline int16x8x2_t load16(const uint8_t* p) {
  const uint8x16_t v = vld1q_u8(p);
  return {
      vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(v), 7)),
      vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(v), 7))};
}
inline int16x8x2_t load16(const uint16_t* p) {
  return {
      vshlq_n_s16(vreinterpretq_s16_u16(vld1q_u16(p)), 5),
      vshlq_n_s16(vreinterpretq_s16_u16(vld1q_u16(p + 8)), 5)};
}
// 8 samples, shifted as `load16`.
inline int16x8_t load8(const uint8_t* p) {
  return vreinterpretq_s16_u16(vshll_n_u8(vld1_u8(p), 7));
}
inline int16x8_t load8(const uint16_t* p) {
  return vshlq_n_s16(vreinterpretq_s16_u16(vld1q_u16(p)), 5);
}

// The chroma terms of 16 pixels (the rounding is in `vqrshrun`).
struct ChromaNeon {
  int16x8_t r[2], g[2], b[2];
};

// Each lane twice, as two vectors.
inline void duplicate(int16x8_t v, int16x8_t (&out)[2]) {
  const int16x8x2_t z = vzipq_s16(v, v);
  out[0] = z.val[0];
  out[1] = z.val[1];
}

// `(a * c + 32768) >> 16` of 8 lanes.
inline int16x8_t mul_round_neon(int16x8_t a, int16_t c) {
  return vcombine_s16(
      vrshrn_n_s32(vmull_n_s16(vget_low_s16(a), c), 16),
      vrshrn_n_s32(vmull_n_s16(vget_high_s16(a), c), 16));
}

// The terms of the reference JPEG decoder (see `jpeg_chroma256`) of the
// samples `us` and `vs` (shifted as `load8`), with `kSumBits` fractional bits.
inline void jpeg_chroma_neon(
    int16x8_t us,
    int16x8_t vs,
    int16x8_t& r,
    int16x8_t& g,
    int16x8_t& b) {
  const int16x8_t u = vshrq_n_s16(us, 7);
  const int16x8_t v = vshrq_n_s16(vs, 7);
  const auto green = [](int16x4_t u4, int16x4_t v4) {
    return vrshrn_n_s32(vmlal_n_s16(vmull_n_s16(u4, -22554), v4, 18734), 16);
  };
  const int16x8_t gs = vcombine_s16(
      green(vget_low_s16(u), vget_low_s16(v)),
      green(vget_high_s16(u), vget_high_s16(v)));
  r = vshlq_n_s16(vaddq_s16(v, mul_round_neon(v, 26345)), kSumBits);
  g = vshlq_n_s16(vsubq_s16(gs, v), kSumBits);
  b = vshlq_n_s16(
      vaddq_s16(vaddq_s16(u, u), mul_round_neon(u, -14942)), kSumBits);
}

template <typename L>
inline ChromaNeon chroma_neon(
    const Rows<L>& rows,
    int x,
    const YuvToRgbCoefficients& c,
    int16x8_t c_offset) {
  ChromaNeon ret;
  if constexpr (L::kJpeg) {
    static_assert(sizeof(typename L::Sample) == 1);
    if constexpr (L::kHShift == 1) {
      int16x8_t r, g, b;
      jpeg_chroma_neon(
          vsubq_s16(load8(rows.u + x / 2), c_offset),
          vsubq_s16(load8(rows.v + x / 2), c_offset),
          r,
          g,
          b);
      duplicate(r, ret.r);
      duplicate(g, ret.g);
      duplicate(b, ret.b);
    } else {
      const int16x8x2_t u = load16(rows.u + x);
      const int16x8x2_t v = load16(rows.v + x);
      for (int h = 0; h < 2; ++h) {
        jpeg_chroma_neon(
            vsubq_s16(u.val[h], c_offset),
            vsubq_s16(v.val[h], c_offset),
            ret.r[h],
            ret.g[h],
            ret.b[h]);
      }
    }
    return ret;
  }
  if constexpr (L::kHShift == 1) {
    // The terms of the 8 chroma samples, then each twice.
    const int16x8_t us = vsubq_s16(load8(rows.u + x / 2), c_offset);
    const int16x8_t vs = vsubq_s16(load8(rows.v + x / 2), c_offset);
    duplicate(vqrdmulhq_n_s16(vs, c.crv), ret.r);
    duplicate(
        vaddq_s16(vqrdmulhq_n_s16(us, c.cgu), vqrdmulhq_n_s16(vs, c.cgv)),
        ret.g);
    duplicate(vqrdmulhq_n_s16(us, c.cbu), ret.b);
  } else {
    const int16x8x2_t u = load16(rows.u + x);
    const int16x8x2_t v = load16(rows.v + x);
    for (int h = 0; h < 2; ++h) {
      const int16x8_t us = vsubq_s16(u.val[h], c_offset);
      const int16x8_t vs = vsubq_s16(v.val[h], c_offset);
      ret.r[h] = vqrdmulhq_n_s16(vs, c.crv);
      ret.g[h] =
          vaddq_s16(vqrdmulhq_n_s16(us, c.cgu), vqrdmulhq_n_s16(vs, c.cgv));
      ret.b[h] = vqrdmulhq_n_s16(us, c.cbu);
    }
  }
  return ret;
}

template <typename L>
inline void luma_neon(
    const typename L::Sample* y,
    const ChromaNeon& ch,
    const YuvToRgbCoefficients& c,
    int16x8_t y_offset,
    uint8_t* out) {
  const int16x8x2_t yy = load16(y);
  uint8x8_t r[2], g[2], b[2];
  for (int h = 0; h < 2; ++h) {
    const int16x8_t t = vqrdmulhq_n_s16(vsubq_s16(yy.val[h], y_offset), c.cy);
    r[h] = vqrshrun_n_s16(vaddq_s16(t, ch.r[h]), kSumBits);
    g[h] = vqrshrun_n_s16(vaddq_s16(t, ch.g[h]), kSumBits);
    b[h] = vqrshrun_n_s16(vaddq_s16(t, ch.b[h]), kSumBits);
  }
  uint8x16x3_t o;
  o.val[0] = vcombine_u8(L::kBGR ? b[0] : r[0], L::kBGR ? b[1] : r[1]);
  o.val[1] = vcombine_u8(g[0], g[1]);
  o.val[2] = vcombine_u8(L::kBGR ? r[0] : b[0], L::kBGR ? r[1] : b[1]);
  vst3q_u8(out, o);
}

template <typename L>
void neon_rows(
    const YuvPlanes& s,
    const YuvToRgbCoefficients& c,
    uint8_t* d,
    uint8_t* d2,
    int y) {
  const Rows<L> rows{s, y, d2 != nullptr};
  // The offsets, shifted as the samples.
  const int16x8_t y_offset =
      vdupq_n_s16(static_cast<int16_t>(c.y_offset << L::kShift));
  const int16x8_t c_offset =
      vdupq_n_s16(static_cast<int16_t>(c.c_offset << L::kShift));
  const auto block = [&](int x0) {
    const ChromaNeon ch = chroma_neon<L>(rows, x0, c, c_offset);
    luma_neon<L>(rows.y + x0, ch, c, y_offset, d + 3 * x0);
    if (d2) {
      luma_neon<L>(rows.y2 + x0, ch, c, y_offset, d2 + 3 * x0);
    }
  };
  // Two blocks per iteration, which the core runs in parallel.
  int x = for_each_block<32>(s.width, [&](int x0) {
    block(x0);
    block(x0 + 16);
  });
  if (x + 16 <= s.width) {
    block(x);
    x += 16;
  }
  scalar_pixels<L>(rows.y, rows.u, rows.v, c, d, x, s.width);
  if (d2) {
    scalar_pixels<L>(rows.y2, rows.u, rows.v, c, d2, x, s.width);
  }
}
#endif

////////////////////////////////////////////////////////////////////////////////
// Dispatch
////////////////////////////////////////////////////////////////////////////////
// Converts one row, or with a second output, also the next row (which has the
// same chroma row with 4:2:0).
using RowsFn = void (*)(
    const YuvPlanes&,
    const YuvToRgbCoefficients&,
    uint8_t*,
    uint8_t*,
    int);

template <typename L>
RowsFn select_rows(YuvToRgbImpl impl) {
  switch (impl) {
    case YuvToRgbImpl::Scalar:
      return &scalar_rows<L>;
    case YuvToRgbImpl::Vector:
      return &vector_rows<L>;
#ifdef SPDL_YUV_X86
    case YuvToRgbImpl::AVX2:
      return &avx2_rows<L>;
    case YuvToRgbImpl::AVX512:
      return &avx512_rows<L>;
#endif
#ifdef SPDL_YUV_NEON
    case YuvToRgbImpl::NEON:
      return &neon_rows<L>;
#endif
    default:
      throw std::invalid_argument(
          detail::format("{} is not available.", to_string(impl)));
  }
}

template <typename T, bool BGR, bool JPEG = false>
RowsFn select_layout(YuvSubsampling subsampling, YuvToRgbImpl impl) {
  switch (subsampling) {
    case YuvSubsampling::S420:
      return select_rows<Layout<T, 1, 1, BGR, JPEG>>(impl);
    case YuvSubsampling::S422:
      return select_rows<Layout<T, 1, 0, BGR, JPEG>>(impl);
    case YuvSubsampling::S444:
      return select_rows<Layout<T, 0, 0, BGR, JPEG>>(impl);
  }
  throw std::invalid_argument("Unexpected chroma subsampling.");
}

constexpr YuvToRgbImpl kImpls[] = {
    YuvToRgbImpl::Scalar,
    YuvToRgbImpl::Vector,
    YuvToRgbImpl::AVX2,
    YuvToRgbImpl::AVX512,
    YuvToRgbImpl::NEON};

// The value of the environment variable `name`, if set.
std::optional<std::string> get_env(const char* name) {
#ifdef _MSC_VER
  char* value = nullptr;
  size_t size = 0;
  if (_dupenv_s(&value, &size, name) || !value) {
    return std::nullopt;
  }
  std::string ret{value};
  std::free(value);
  return ret;
#else
  const char* value = std::getenv(name);
  if (!value) {
    return std::nullopt;
  }
  return std::string{value};
#endif
}

// The implementation that `SPDL_YUV_TO_RGB_IMPL` names, if available.
std::optional<YuvToRgbImpl> get_impl_from_env() {
  const auto name = get_env("SPDL_YUV_TO_RGB_IMPL");
  if (!name) {
    return std::nullopt;
  }
  for (const auto impl : kImpls) {
    if (to_string(impl) == *name && is_available(impl)) {
      return impl;
    }
  }
  return std::nullopt;
}

YuvToRgbImpl choose_default_impl() {
  if (const auto impl = get_impl_from_env()) {
    return *impl;
  }
  for (const auto i :
       {YuvToRgbImpl::NEON, YuvToRgbImpl::AVX512, YuvToRgbImpl::AVX2}) {
    if (is_available(i)) {
      return i;
    }
  }
#if defined(_MSC_VER) && !defined(__clang__)
  // MSVC does not vectorize `Vector`, which is then slower than `Scalar`.
  return YuvToRgbImpl::Scalar;
#else
  return YuvToRgbImpl::Vector;
#endif
}

YuvToRgbImpl resolve(YuvToRgbImpl impl) {
  if (impl == YuvToRgbImpl::Auto) {
    return get_default_impl();
  }
  if (!is_available(impl)) {
    throw std::invalid_argument(
        detail::format("{} is not available.", to_string(impl)));
  }
  return impl;
}

RowsFn select(
    const YuvPlanes& src,
    const YuvToRgbCoefficients& c,
    RgbOrder order,
    YuvToRgbImpl impl) {
  const bool bgr = order == RgbOrder::BGR;
  if (c.jpeg && src.bits != 8) {
    throw std::invalid_argument(
        detail::format(
            "The JPEG arithmetic needs 8-bit samples. Found: {}", src.bits));
  }
  switch (src.bits) {
    case 8:
      if (c.jpeg) {
        return bgr ? select_layout<uint8_t, true, true>(src.subsampling, impl)
                   : select_layout<uint8_t, false, true>(src.subsampling, impl);
      }
      return bgr ? select_layout<uint8_t, true>(src.subsampling, impl)
                 : select_layout<uint8_t, false>(src.subsampling, impl);
    case 10:
      return bgr ? select_layout<uint16_t, true>(src.subsampling, impl)
                 : select_layout<uint16_t, false>(src.subsampling, impl);
    default:
      throw std::invalid_argument(
          detail::format("Samples must be 8 or 10 bits. Found: {}", src.bits));
  }
}

////////////////////////////////////////////////////////////////////////////////
// Bicubic chroma rows (10-bit 4:2:0)
////////////////////////////////////////////////////////////////////////////////
// The bicubic kernel of Mitchell and Netravali, with B = 0 and C = 0.6, at
// the distance `d`.
constexpr double bicubic(double d) {
  constexpr double C = 0.6;
  d = d < 0 ? -d : d;
  if (d < 1) {
    return (2 - C) * d * d * d - (3 - C) * d * d + 1;
  }
  if (d < 2) {
    return C * (-d * d * d + 5 * d * d - 8 * d + 4);
  }
  return 0;
}

// Whether `kChromaTaps` follow their definition: the luma row `2k + p` is at
// the chroma row position `k - 1/4 + p/2`, and the weight of the chroma row
// `k - 2 + p + t` is `bicubic` of their distance, rounded with the rounding
// error of the weights before it.
constexpr bool check_chroma_taps() {
  for (int p = 0; p < 2; ++p) {
    double error = 0;
    int sum = 0;
    for (int t = 0; t < 4; ++t) {
      const double distance = -0.25 + 0.5 * p - (t - 2 + p);
      const double w = bicubic(distance) * (1 << kChromaTapBits) + error;
      const int q = static_cast<int>(w < 0 ? w - 0.5 : w + 0.5);
      if (q != kChromaTaps[p][t]) {
        return false;
      }
      error = w - q;
      sum += q;
    }
    if (sum != 1 << kChromaTapBits) {
      return false;
    }
  }
  return true;
}
static_assert(check_chroma_taps());
// The two rows of a pair take the middle row with the same weight, so the
// implementations compute that term once.
static_assert(kChromaTaps[0][2] == kChromaTaps[1][1]);

// The SIMD implementations compute a term as the high 16 bits of a 16-bit
// product (x86 `pmulhw`): of the sample shifted left by `kChromaSampleShift`
// (so that 10 bits span 15) and of the weight shifted left by
// `kChromaWeightShift`.
constexpr int kChromaSampleShift = 5;
constexpr int kChromaWeightShift =
    16 - kChromaSampleShift - (kChromaTapBits - kChromaTermBits);
static_assert(kChromaWeightShift == 3);

constexpr int16_t shifted_weight(int p, int t) {
  return static_cast<int16_t>(kChromaTaps[p][t] * (1 << kChromaWeightShift));
}

// The chroma rows `k - 2` to `k + 2` of plane `p`, for the luma rows `2k`
// (`kChromaTaps[0]` takes the rows 0 to 3 of them) and `2k + 1`
// (`kChromaTaps[1]` takes the rows 1 to 4), with the rows beyond the edges
// repeating the edge rows.
struct ChromaWindow {
  const uint16_t* r[5];
  int width;

  ChromaWindow(const YuvPlanes& s, int p, int k)
      : r{}, width{(s.width + 1) / 2} {
    const int last = (s.height + 1) / 2 - 1;
    for (int i = 0; i < 5; ++i) {
      r[i] = row<uint16_t>(
          s.data[p], s.linesize[p], std::clamp(k - 2 + i, 0, last));
    }
  }
};

// The term of a sample and its weight (see `kChromaTermBits`).
inline int32_t chroma_term(uint16_t s, int16_t w) {
  return (int32_t{s} * w) >> (kChromaTapBits - kChromaTermBits);
}

// The interpolated sample of the sum of 4 terms.
inline uint16_t chroma_sample(int32_t sum) {
  const int32_t v = (sum + (1 << (kChromaTermBits - 1))) >> kChromaTermBits;
  return static_cast<uint16_t>(std::clamp(v, 0, 1023));
}

// The interpolated samples `[x0, width)` of the luma rows `2k` (`out0`) and
// `2k + 1` (`out1`), one at a time.
void interpolate_scalar(
    const ChromaWindow& c,
    uint16_t* __restrict out0,
    uint16_t* __restrict out1,
    int x0) {
  for (int x = x0; x < c.width; ++x) {
    int32_t sum0 = 0;
    int32_t sum1 = 0;
    for (int t = 0; t < 4; ++t) {
      sum0 += chroma_term(c.r[t][x], kChromaTaps[0][t]);
      sum1 += chroma_term(c.r[t + 1][x], kChromaTaps[1][t]);
    }
    out0[x] = chroma_sample(sum0);
    out1[x] = chroma_sample(sum1);
  }
}

// The interpolation of `Scalar` and `Vector`.
void interpolate_plain(const ChromaWindow& c, uint16_t* out0, uint16_t* out1) {
  interpolate_scalar(c, out0, out1, 0);
}

#ifdef SPDL_YUV_X86
SPDL_AVX2 void
interpolate_avx2(const ChromaWindow& c, uint16_t* out0, uint16_t* out1) {
  __m256i w0[4], w1[4];
  for (int t = 0; t < 4; ++t) {
    w0[t] = _mm256_set1_epi16(shifted_weight(0, t));
    w1[t] = _mm256_set1_epi16(shifted_weight(1, t));
  }
  const __m256i round = _mm256_set1_epi16(1 << (kChromaTermBits - 1));
  const __m256i zero = _mm256_setzero_si256();
  const __m256i max = _mm256_set1_epi16(1023);
  int x = 0;
  for (; x + 16 <= c.width; x += 16) {
    __m256i s[5];
    for (int i = 0; i < 5; ++i) {
      s[i] = _mm256_slli_epi16(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c.r[i] + x)),
          kChromaSampleShift);
    }
    const __m256i mid =
        _mm256_add_epi16(round, _mm256_mulhi_epi16(s[2], w0[2]));
    __m256i sum0 = mid;
    __m256i sum1 = mid;
    for (const int t : {0, 1, 3}) {
      sum0 = _mm256_add_epi16(sum0, _mm256_mulhi_epi16(s[t], w0[t]));
    }
    for (const int t : {0, 2, 3}) {
      sum1 = _mm256_add_epi16(sum1, _mm256_mulhi_epi16(s[t + 1], w1[t]));
    }
    sum0 = _mm256_srai_epi16(sum0, kChromaTermBits);
    sum1 = _mm256_srai_epi16(sum1, kChromaTermBits);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(out0 + x),
        _mm256_min_epi16(_mm256_max_epi16(sum0, zero), max));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(out1 + x),
        _mm256_min_epi16(_mm256_max_epi16(sum1, zero), max));
  }
  interpolate_scalar(c, out0, out1, x);
}

SPDL_AVX512 void
interpolate_avx512(const ChromaWindow& c, uint16_t* out0, uint16_t* out1) {
  __m512i w0[4], w1[4];
  for (int t = 0; t < 4; ++t) {
    w0[t] = _mm512_set1_epi16(shifted_weight(0, t));
    w1[t] = _mm512_set1_epi16(shifted_weight(1, t));
  }
  const __m512i round = _mm512_set1_epi16(1 << (kChromaTermBits - 1));
  const __m512i zero = _mm512_setzero_si512();
  const __m512i max = _mm512_set1_epi16(1023);
  int x = 0;
  for (; x + 32 <= c.width; x += 32) {
    __m512i s[5];
    for (int i = 0; i < 5; ++i) {
      s[i] =
          _mm512_slli_epi16(_mm512_loadu_si512(c.r[i] + x), kChromaSampleShift);
    }
    const __m512i mid =
        _mm512_add_epi16(round, _mm512_mulhi_epi16(s[2], w0[2]));
    __m512i sum0 = mid;
    __m512i sum1 = mid;
    for (const int t : {0, 1, 3}) {
      sum0 = _mm512_add_epi16(sum0, _mm512_mulhi_epi16(s[t], w0[t]));
    }
    for (const int t : {0, 2, 3}) {
      sum1 = _mm512_add_epi16(sum1, _mm512_mulhi_epi16(s[t + 1], w1[t]));
    }
    sum0 = _mm512_srai_epi16(sum0, kChromaTermBits);
    sum1 = _mm512_srai_epi16(sum1, kChromaTermBits);
    _mm512_storeu_si512(
        out0 + x, _mm512_min_epi16(_mm512_max_epi16(sum0, zero), max));
    _mm512_storeu_si512(
        out1 + x, _mm512_min_epi16(_mm512_max_epi16(sum1, zero), max));
  }
  interpolate_scalar(c, out0, out1, x);
}
#endif

#ifdef SPDL_YUV_NEON
// `vqdmulh` is `(2 * a * b) >> 16`, so half of each (even) shifted weight
// gives the term; `vrshr` adds the rounding.
void interpolate_neon(const ChromaWindow& c, uint16_t* out0, uint16_t* out1) {
  constexpr auto w = [](int p, int t) {
    return static_cast<int16_t>(shifted_weight(p, t) / 2);
  };
  const int16x8_t zero = vdupq_n_s16(0);
  const int16x8_t max = vdupq_n_s16(1023);
  int x = 0;
  for (; x + 8 <= c.width; x += 8) {
    int16x8_t s[5];
    for (int i = 0; i < 5; ++i) {
      s[i] = vshlq_n_s16(
          vreinterpretq_s16_u16(vld1q_u16(c.r[i] + x)), kChromaSampleShift);
    }
    const int16x8_t mid = vqdmulhq_n_s16(s[2], w(0, 2));
    int16x8_t sum0 = mid;
    int16x8_t sum1 = mid;
    for (const int t : {0, 1, 3}) {
      sum0 = vaddq_s16(sum0, vqdmulhq_n_s16(s[t], w(0, t)));
    }
    for (const int t : {0, 2, 3}) {
      sum1 = vaddq_s16(sum1, vqdmulhq_n_s16(s[t + 1], w(1, t)));
    }
    sum0 = vrshrq_n_s16(sum0, kChromaTermBits);
    sum1 = vrshrq_n_s16(sum1, kChromaTermBits);
    vst1q_u16(
        out0 + x, vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(sum0, zero), max)));
    vst1q_u16(
        out1 + x, vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(sum1, zero), max)));
  }
  interpolate_scalar(c, out0, out1, x);
}
#endif

// Writes the interpolated chroma of the luma rows `2k` and `2k + 1` of a
// window. Every implementation gives the same result.
using InterpolateFn = void (*)(const ChromaWindow&, uint16_t*, uint16_t*);

InterpolateFn select_interpolate(YuvToRgbImpl impl) {
  switch (impl) {
#ifdef SPDL_YUV_X86
    case YuvToRgbImpl::AVX2:
      return &interpolate_avx2;
    case YuvToRgbImpl::AVX512:
      return &interpolate_avx512;
#endif
#ifdef SPDL_YUV_NEON
    case YuvToRgbImpl::NEON:
      return &interpolate_neon;
#endif
    default:
      return &interpolate_plain;
  }
}

// `yuv_to_rgb` of 10-bit 4:2:0 samples with `ChromaUpsampling::Bicubic`: for
// each pair of luma rows, the chroma is interpolated into scratch rows, from
// which each row is converted as 4:2:2.
void yuv_to_rgb_bicubic(
    const YuvPlanes& src,
    const YuvToRgbCoefficients& coefficients,
    RgbOrder order,
    uint8_t* dst,
    ptrdiff_t dst_linesize,
    int row_begin,
    int row_end,
    YuvToRgbImpl impl) {
  YuvPlanes rows = src;
  rows.subsampling = YuvSubsampling::S422;
  rows.chroma = ChromaUpsampling::Replicate;
  rows.linesize[1] = 0;
  rows.linesize[2] = 0;
  const YuvToRgbImpl resolved = resolve(impl);
  const auto cw = static_cast<size_t>((src.width + 1) / 2);
  // The U and the V samples of the luma rows `2k` and `2k + 1`.
  std::vector<uint16_t> scratch(4 * cw);
  uint16_t* const u[2] = {scratch.data(), scratch.data() + cw};
  uint16_t* const v[2] = {scratch.data() + 2 * cw, scratch.data() + 3 * cw};
  const RowsFn convert = select(rows, coefficients, order, resolved);
  const InterpolateFn interpolate = select_interpolate(resolved);
  for (int k = row_begin / 2; 2 * k < row_end; ++k) {
    interpolate(ChromaWindow{src, 1, k}, u[0], u[1]);
    interpolate(ChromaWindow{src, 2, k}, v[0], v[1]);
    const int end = (std::min)(2 * k + 2, row_end);
    for (int y = (std::max)(2 * k, row_begin); y < end; ++y) {
      rows.data[1] = reinterpret_cast<const uint8_t*>(u[y & 1]);
      rows.data[2] = reinterpret_cast<const uint8_t*>(v[y & 1]);
      convert(rows, coefficients, dst + dst_linesize * y, nullptr, y);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////
// Bilinear chroma (`ChromaUpsampling::Bilinear`)
////////////////////////////////////////////////////////////////////////////////
// The weights of one direction of `ChromaUpsampling::Bilinear`: the sample `2k`
// is `even[0] * c[k - 1] + even[1] * c[k]`, and the sample `2k + 1` is
// `odd[0] * c[k] + odd[1] * c[k + 1]` (each pair sums to 4).
struct Taps {
  int16_t even[2];
  int16_t odd[2];
};

constexpr Taps get_taps(ChromaSiting siting) {
  return siting == ChromaSiting::Center ? Taps{{1, 3}, {3, 1}}
                                        : Taps{{0, 4}, {2, 2}};
}

// The horizontal step of a row: the weights and, after the sums, the biases
// and the shift (`(sum + bias) >> shift`).
struct Columns {
  int16_t even[2];
  int16_t odd[2];
  int16_t bias[2];
};

// The columns of 4:2:2 (the weights of single samples, `>> 2`) and of 4:2:0
// (the weights of the row sums, `>> 4`); see `ChromaUpsampling::Bilinear`.
constexpr Columns get_columns(ChromaSiting siting, bool rows) {
  const Taps t = get_taps(siting);
  return {
      {t.even[0], t.even[1]},
      {t.odd[0], t.odd[1]},
      {static_cast<int16_t>(rows ? 8 : 1), static_cast<int16_t>(rows ? 7 : 2)}};
}

// The vertical step: `sums[1 + k] = w0 * r0[k] + w1 * r1[k]` for the `n`
// samples of a chroma row, with `sums[0] = sums[1]` and
// `sums[n + 1] = sums[n]` (the samples beyond the edges repeat the edges).
template <typename T>
void sum_rows_plain(
    const T* __restrict r0,
    const T* __restrict r1,
    int16_t w0,
    int16_t w1,
    int16_t* __restrict sums,
    int n,
    int k0 = 0) {
  for (int k = k0; k < n; ++k) {
    sums[1 + k] = static_cast<int16_t>(w0 * r0[k] + w1 * r1[k]);
  }
  sums[0] = sums[1];
  sums[n + 1] = sums[n];
}

// The horizontal step: the samples `2k` and `2k + 1` of `out` for the `n`
// sums of `sums` (laid out as `sum_rows_plain` writes them), from `k0`.
template <typename T, int Shift>
void interpolate_columns_plain(
    const int16_t* __restrict sums,
    const Columns& c,
    T* __restrict out,
    int n,
    int k0 = 0) {
  for (int k = k0; k < n; ++k) {
    const int32_t a = sums[k], b = sums[k + 1], d = sums[k + 2];
    out[2 * k] =
        static_cast<T>((c.even[0] * a + c.even[1] * b + c.bias[0]) >> Shift);
    out[2 * k + 1] =
        static_cast<T>((c.odd[0] * b + c.odd[1] * d + c.bias[1]) >> Shift);
  }
}

using SumRowsFn =
    void (*)(const uint8_t*, const uint8_t*, int16_t, int16_t, int16_t*, int);
using ColumnsFn = void (*)(const int16_t*, const Columns&, uint8_t*, int);

template <typename T>
void sum_rows_scalar(
    const uint8_t* r0,
    const uint8_t* r1,
    int16_t w0,
    int16_t w1,
    int16_t* sums,
    int n) {
  sum_rows_plain(
      reinterpret_cast<const T*>(r0),
      reinterpret_cast<const T*>(r1),
      w0,
      w1,
      sums,
      n);
}

template <typename T, int Shift>
void interpolate_columns_scalar(
    const int16_t* sums,
    const Columns& c,
    uint8_t* out,
    int n) {
  interpolate_columns_plain<T, Shift>(sums, c, reinterpret_cast<T*>(out), n);
}

#ifdef SPDL_YUV_X86
template <typename T>
SPDL_AVX2 void sum_rows_avx2(
    const uint8_t* p0,
    const uint8_t* p1,
    int16_t w0,
    int16_t w1,
    int16_t* sums,
    int n) {
  const T* r0 = reinterpret_cast<const T*>(p0);
  const T* r1 = reinterpret_cast<const T*>(p1);
  const __m256i a = _mm256_set1_epi16(w0);
  const __m256i b = _mm256_set1_epi16(w1);
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m256i s = _mm256_add_epi16(
        _mm256_mullo_epi16(load16(r0 + k), a),
        _mm256_mullo_epi16(load16(r1 + k), b));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sums + 1 + k), s);
  }
  sum_rows_plain(r0, r1, w0, w1, sums, n, k);
}

// The samples `2k` and `2k + 1` of 16 sums, as 16-bit lanes.
template <int Shift>
struct Pairs256 {
  __m256i even, odd;
};

template <int Shift>
SPDL_AVX2 inline Pairs256<Shift>
pairs256(const int16_t* sums, int k, const Columns& c) {
  const __m256i a = load16(sums + k);
  const __m256i b = load16(sums + k + 1);
  const __m256i d = load16(sums + k + 2);
  const __m256i even = _mm256_add_epi16(
      _mm256_add_epi16(
          _mm256_mullo_epi16(a, _mm256_set1_epi16(c.even[0])),
          _mm256_mullo_epi16(b, _mm256_set1_epi16(c.even[1]))),
      _mm256_set1_epi16(c.bias[0]));
  const __m256i odd = _mm256_add_epi16(
      _mm256_add_epi16(
          _mm256_mullo_epi16(b, _mm256_set1_epi16(c.odd[0])),
          _mm256_mullo_epi16(d, _mm256_set1_epi16(c.odd[1]))),
      _mm256_set1_epi16(c.bias[1]));
  return {_mm256_srli_epi16(even, Shift), _mm256_srli_epi16(odd, Shift)};
}

template <typename T, int Shift>
SPDL_AVX2 void interpolate_columns_avx2(
    const int16_t* sums,
    const Columns& c,
    uint8_t* p,
    int n) {
  T* out = reinterpret_cast<T*>(p);
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    const Pairs256<Shift> s = pairs256<Shift>(sums, k, c);
    if constexpr (sizeof(T) == 1) {
      // Each 16-bit lane holds the bytes of the samples `2k` and `2k + 1`.
      _mm256_storeu_si256(
          reinterpret_cast<__m256i*>(out + 2 * k),
          _mm256_or_si256(s.even, _mm256_slli_epi16(s.odd, 8)));
    } else {
      const __m256i lo = _mm256_unpacklo_epi16(s.even, s.odd);
      const __m256i hi = _mm256_unpackhi_epi16(s.even, s.odd);
      _mm256_storeu_si256(
          reinterpret_cast<__m256i*>(out + 2 * k),
          _mm256_permute2x128_si256(lo, hi, 0x20));
      _mm256_storeu_si256(
          reinterpret_cast<__m256i*>(out + 2 * k + 16),
          _mm256_permute2x128_si256(lo, hi, 0x31));
    }
  }
  interpolate_columns_plain<T, Shift>(sums, c, out, n, k);
}
#endif

#ifdef SPDL_YUV_NEON
// 8 samples as 16-bit lanes, not shifted.
inline int16x8_t load8_raw(const uint8_t* p) {
  return vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)));
}
inline int16x8_t load8_raw(const uint16_t* p) {
  return vreinterpretq_s16_u16(vld1q_u16(p));
}

template <typename T>
void sum_rows_neon(
    const uint8_t* p0,
    const uint8_t* p1,
    int16_t w0,
    int16_t w1,
    int16_t* sums,
    int n) {
  const T* r0 = reinterpret_cast<const T*>(p0);
  const T* r1 = reinterpret_cast<const T*>(p1);
  int k = 0;
  for (; k + 8 <= n; k += 8) {
    vst1q_s16(
        sums + 1 + k,
        vmlaq_n_s16(vmulq_n_s16(load8_raw(r0 + k), w0), load8_raw(r1 + k), w1));
  }
  sum_rows_plain(r0, r1, w0, w1, sums, n, k);
}

template <typename T, int Shift>
void interpolate_columns_neon(
    const int16_t* sums,
    const Columns& c,
    uint8_t* p,
    int n) {
  T* out = reinterpret_cast<T*>(p);
  int k = 0;
  for (; k + 8 <= n; k += 8) {
    const int16x8_t a = vld1q_s16(sums + k);
    const int16x8_t b = vld1q_s16(sums + k + 1);
    const int16x8_t d = vld1q_s16(sums + k + 2);
    const int16x8_t even = vshrq_n_s16(
        vaddq_s16(
            vmlaq_n_s16(vmulq_n_s16(a, c.even[0]), b, c.even[1]),
            vdupq_n_s16(c.bias[0])),
        Shift);
    const int16x8_t odd = vshrq_n_s16(
        vaddq_s16(
            vmlaq_n_s16(vmulq_n_s16(b, c.odd[0]), d, c.odd[1]),
            vdupq_n_s16(c.bias[1])),
        Shift);
    if constexpr (sizeof(T) == 1) {
      uint8x8x2_t o;
      o.val[0] = vmovn_u16(vreinterpretq_u16_s16(even));
      o.val[1] = vmovn_u16(vreinterpretq_u16_s16(odd));
      vst2_u8(out + 2 * k, o);
    } else {
      uint16x8x2_t o;
      o.val[0] = vreinterpretq_u16_s16(even);
      o.val[1] = vreinterpretq_u16_s16(odd);
      vst2q_u16(out + 2 * k, o);
    }
  }
  interpolate_columns_plain<T, Shift>(sums, c, out, n, k);
}
#endif

// The steps of `ChromaUpsampling::Bilinear` for samples of type `T`. With the
// AVX-512 implementation, they take AVX2.
template <typename T>
std::pair<SumRowsFn, ColumnsFn> select_bilinear(YuvToRgbImpl impl, bool rows) {
  switch (impl) {
#ifdef SPDL_YUV_X86
    case YuvToRgbImpl::AVX2:
    case YuvToRgbImpl::AVX512:
      return {
          &sum_rows_avx2<T>,
          rows ? &interpolate_columns_avx2<T, 4>
               : &interpolate_columns_avx2<T, 2>};
#endif
#ifdef SPDL_YUV_NEON
    case YuvToRgbImpl::NEON:
      return {
          &sum_rows_neon<T>,
          rows ? &interpolate_columns_neon<T, 4>
               : &interpolate_columns_neon<T, 2>};
#endif
    default:
      return {
          &sum_rows_scalar<T>,
          rows ? &interpolate_columns_scalar<T, 4>
               : &interpolate_columns_scalar<T, 2>};
  }
}

// `yuv_to_rgb` of 4:2:0 or 4:2:2 samples with `ChromaUpsampling::Bilinear`
// (and chroma planes more than 2 samples wide): for each luma row, the
// chroma is interpolated into scratch rows, from which the row is converted
// as 4:4:4.
void yuv_to_rgb_bilinear(
    const YuvPlanes& src,
    const YuvToRgbCoefficients& coefficients,
    RgbOrder order,
    uint8_t* dst,
    ptrdiff_t dst_linesize,
    int row_begin,
    int row_end,
    YuvToRgbImpl impl) {
  const bool rows_sub = src.subsampling == YuvSubsampling::S420;
  const int bytes = src.bits > 8 ? 2 : 1;
  const int n = (src.width + 1) / 2;
  const int last_row = rows_sub ? (src.height + 1) / 2 - 1 : src.height - 1;
  YuvPlanes rows = src;
  rows.subsampling = YuvSubsampling::S444;
  rows.chroma = ChromaUpsampling::Replicate;
  rows.linesize[1] = 0;
  rows.linesize[2] = 0;
  const YuvToRgbImpl resolved = resolve(impl);
  const RowsFn convert = select(rows, coefficients, order, resolved);
  const auto [sum_rows, interpolate] = bytes == 1
      ? select_bilinear<uint8_t>(resolved, rows_sub)
      : select_bilinear<uint16_t>(resolved, rows_sub);
  // The sums of a chroma row (with the edges repeated), and the U and the V
  // samples of a luma row (`2n` of them, for an odd width).
  std::vector<int16_t> sums(static_cast<size_t>(n) + 2);
  const size_t chroma_row_bytes = static_cast<size_t>(n) * 2 * bytes;
  std::vector<uint8_t> chroma(2 * chroma_row_bytes);
  uint8_t* const out[2] = {chroma.data(), chroma.data() + chroma_row_bytes};
  const Taps v = get_taps(src.v_siting);
  const Columns columns = get_columns(src.h_siting, rows_sub);
  for (int y = row_begin; y < row_end; ++y) {
    // The chroma rows of the luma row and their weights: with 4:2:2, the row
    // itself (and the sums are the samples).
    int r0 = y, r1 = y;
    int16_t w0 = 1, w1 = 0;
    if (rows_sub) {
      const int k = y >> 1;
      r0 = k;
      if (y & 1) {
        r1 = (std::min)(k + 1, last_row);
        w0 = v.odd[0], w1 = v.odd[1];
      } else {
        r1 = (std::max)(k - 1, 0);
        w0 = v.even[1], w1 = v.even[0];
      }
    }
    for (int p = 1; p < 3; ++p) {
      sum_rows(
          src.data[p] + src.linesize[p] * r0,
          src.data[p] + src.linesize[p] * r1,
          w0,
          w1,
          sums.data(),
          n);
      interpolate(sums.data(), columns, out[p - 1], n);
      rows.data[p] = out[p - 1];
    }
    convert(rows, coefficients, dst + dst_linesize * y, nullptr, y);
  }
}
} // namespace

YuvToRgbCoefficients make_jpeg_yuv_to_rgb_coefficients() {
  auto ret = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Full), 8);
  ret.jpeg = true;
  return ret;
}

YuvToRgbCoefficients make_yuv_to_rgb_coefficients(const YuvToRgb& m, int bits) {
  if (bits != 8 && bits != 10) {
    throw std::invalid_argument(
        detail::format("Samples must be 8 or 10 bits. Found: {}", bits));
  }
  if (m.m[0][0] != m.m[1][0] || m.m[0][0] != m.m[2][0] || m.m[0][1] != 0 ||
      m.m[2][2] != 0) {
    throw std::invalid_argument("Unsupported YUV to RGB matrix.");
  }
  const int scale = 1 << (bits - 8);
  return YuvToRgbCoefficients{
      .cy = to_fixed(m.m[0][0]),
      .crv = to_fixed(m.m[0][2]),
      .cgu = to_fixed(m.m[1][1]),
      .cgv = to_fixed(m.m[1][2]),
      .cbu = to_fixed(m.m[2][1]),
      .y_offset = static_cast<int16_t>(std::lround(m.y_offset) * scale),
      .c_offset = static_cast<int16_t>(128 * scale)};
}

bool is_available(YuvToRgbImpl impl) {
  switch (impl) {
    case YuvToRgbImpl::Auto:
    case YuvToRgbImpl::Scalar:
    case YuvToRgbImpl::Vector:
      return true;
    case YuvToRgbImpl::AVX2:
#ifdef SPDL_YUV_X86
      return get_x86_features().avx2;
#else
      return false;
#endif
    case YuvToRgbImpl::AVX512:
#ifdef SPDL_YUV_X86
      return get_x86_features().avx512;
#else
      return false;
#endif
    case YuvToRgbImpl::NEON:
#ifdef SPDL_YUV_NEON
      return true;
#else
      return false;
#endif
  }
  return false;
}

YuvToRgbImpl get_default_impl() {
  static const YuvToRgbImpl impl = choose_default_impl();
  return impl;
}

bool is_10bit_conversion_enabled() {
  static const bool enabled = get_env("SPDL_YUV_TO_RGB_10BIT") != "0";
  return enabled;
}

int get_max_conversion_threads() {
  static const int ret = [] {
    constexpr int kDefault = 4;
    const auto value = get_env("SPDL_YUV_TO_RGB_THREADS");
    if (!value) {
      return kDefault;
    }
    int n = 0;
    const auto [end, error] =
        std::from_chars(value->data(), value->data() + value->size(), n);
    const bool valid = error == std::errc{} &&
        end == value->data() + value->size() && n >= 1 && n <= 16;
    return valid ? n : kDefault;
  }();
  return ret;
}

std::string_view to_string(YuvToRgbImpl impl) {
  switch (impl) {
    case YuvToRgbImpl::Auto:
      return "auto";
    case YuvToRgbImpl::Scalar:
      return "scalar";
    case YuvToRgbImpl::Vector:
      return "vector";
    case YuvToRgbImpl::AVX2:
      return "avx2";
    case YuvToRgbImpl::AVX512:
      return "avx512";
    case YuvToRgbImpl::NEON:
      return "neon";
  }
  return "unknown";
}

void yuv_to_rgb(
    const YuvPlanes& src,
    const YuvToRgbCoefficients& coefficients,
    RgbOrder order,
    uint8_t* dst,
    ptrdiff_t dst_linesize,
    int row_begin,
    int row_end,
    YuvToRgbImpl impl) {
  if (src.chroma == ChromaUpsampling::Bicubic &&
      src.subsampling == YuvSubsampling::S420) {
    if (src.bits != 10) {
      throw std::invalid_argument(
          detail::format(
              "Bicubic chroma rows need 10-bit samples. Found: {}", src.bits));
    }
    yuv_to_rgb_bicubic(
        src, coefficients, order, dst, dst_linesize, row_begin, row_end, impl);
    return;
  }
  // A chroma plane at most 2 samples wide is replicated.
  if (src.chroma == ChromaUpsampling::Bilinear &&
      src.subsampling != YuvSubsampling::S444 && src.width > 4) {
    yuv_to_rgb_bilinear(
        src, coefficients, order, dst, dst_linesize, row_begin, row_end, impl);
    return;
  }
  const RowsFn fn = select(src, coefficients, order, resolve(impl));
  // With 4:2:0, the two rows of a chroma row are converted together.
  const bool pairs = src.subsampling == YuvSubsampling::S420;
  int y = row_begin;
  while (y < row_end) {
    const bool two = pairs && !(y & 1) && y + 1 < row_end;
    fn(src,
       coefficients,
       dst + dst_linesize * y,
       two ? dst + dst_linesize * (y + 1) : nullptr,
       y);
    y += two ? 2 : 1;
  }
}

} // namespace spdl::core::detail
