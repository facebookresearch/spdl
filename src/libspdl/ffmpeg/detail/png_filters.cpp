/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/png_filters.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__))
#define SPDL_PNG_SSE
#include <immintrin.h>
#define SPDL_PNG_TARGET __attribute__((target("ssse3")))
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SPDL_PNG_NEON
#include <arm_neon.h>
#define SPDL_PNG_TARGET
#endif

namespace spdl::core::detail {
namespace {

////////////////////////////////////////////////////////////////////////////////
// Scalar, one row at a time
////////////////////////////////////////////////////////////////////////////////
inline int paeth(int a, int b, int c) {
  const int p = b - c;
  const int q = a - c;
  const int pa = std::abs(p);
  const int pb = std::abs(q);
  const int pc = std::abs(p + q);
  const int r = pb <= pc ? b : c;
  return pa <= pb && pa <= pc ? a : r;
}

template <int BPP>
void unfilter_row(
    const uint8_t* __restrict in,
    const uint8_t* __restrict prev,
    uint8_t* __restrict out,
    size_t n) {
  const uint8_t filter = in[0];
  ++in;
  if (filter == 0 || (filter == 2 && !prev)) {
    std::memcpy(out, in, n);
    return;
  }
  if (filter == 2) {
    for (size_t i = 0; i < n; ++i) {
      out[i] = static_cast<uint8_t>(in[i] + prev[i]);
    }
    return;
  }
  // Sub, Average and Paeth: the first pixel has no left pixel.
  for (size_t i = 0; i < BPP && i < n; ++i) {
    const int b = prev ? prev[i] : 0;
    out[i] = static_cast<uint8_t>(
        in[i] +
        (filter == 3       ? b >> 1
             : filter == 4 ? b
                           : 0));
  }
  if (filter == 1 || (filter == 4 && !prev)) {
    // Paeth without the row above is Sub.
    for (size_t i = BPP; i < n; ++i) {
      out[i] = static_cast<uint8_t>(in[i] + out[i - BPP]);
    }
  } else if (filter == 3) {
    for (size_t i = BPP; i < n; ++i) {
      const int b = prev ? prev[i] : 0;
      out[i] = static_cast<uint8_t>(in[i] + ((out[i - BPP] + b) >> 1));
    }
  } else {
    for (size_t i = BPP; i < n; ++i) {
      out[i] = static_cast<uint8_t>(
          in[i] + paeth(out[i - BPP], prev[i], prev[i - BPP]));
    }
  }
}

void unfilter_scalar(
    int bpp,
    const uint8_t* in,
    const uint8_t* prev,
    uint8_t* out,
    size_t n) {
  switch (bpp) {
    case 1:
      return unfilter_row<1>(in, prev, out, n);
    case 2:
      return unfilter_row<2>(in, prev, out, n);
    case 3:
      return unfilter_row<3>(in, prev, out, n);
    default:
      return unfilter_row<4>(in, prev, out, n);
  }
}

#if defined(SPDL_PNG_SSE) || defined(SPDL_PNG_NEON)
////////////////////////////////////////////////////////////////////////////////
// SIMD: a vector holds one pixel of two rows, as 16-bit lanes (4 per row).
////////////////////////////////////////////////////////////////////////////////
#ifdef SPDL_PNG_SSE
using V = __m128i;

SPDL_PNG_TARGET inline V zero() {
  return _mm_setzero_si128();
}
// Reads 4 bytes, also with 3 bytes per pixel: a 3-byte read compiles to
// two reads, which makes the wavefront several times slower.
template <int BPP>
SPDL_PNG_TARGET inline V load(const uint8_t* p) {
  int32_t v;
  std::memcpy(&v, p, 4);
  return _mm_unpacklo_epi8(_mm_cvtsi32_si128(v), _mm_setzero_si128());
}
// The low row of `lo` and the low row of `hi`.
SPDL_PNG_TARGET inline V pair(V lo, V hi) {
  return _mm_unpacklo_epi64(lo, hi);
}
// The high row, as the low row.
SPDL_PNG_TARGET inline V high(V v) {
  return _mm_unpackhi_epi64(v, v);
}
SPDL_PNG_TARGET inline V mask(bool lo, bool hi) {
  return _mm_set_epi64x(hi ? -1 : 0, lo ? -1 : 0);
}
SPDL_PNG_TARGET inline V select(V m, V x, V y) {
  return _mm_or_si128(_mm_and_si128(m, x), _mm_andnot_si128(m, y));
}
SPDL_PNG_TARGET inline V band(V x, V y) {
  return _mm_and_si128(x, y);
}
SPDL_PNG_TARGET inline V bor(V x, V y) {
  return _mm_or_si128(x, y);
}
SPDL_PNG_TARGET inline V add(V x, V y) {
  return _mm_add_epi16(x, y);
}
SPDL_PNG_TARGET inline V sub(V x, V y) {
  return _mm_sub_epi16(x, y);
}
SPDL_PNG_TARGET inline V abs16(V x) {
  return _mm_abs_epi16(x);
}
SPDL_PNG_TARGET inline V min16(V x, V y) {
  return _mm_min_epi16(x, y);
}
SPDL_PNG_TARGET inline V eq(V x, V y) {
  return _mm_cmpeq_epi16(x, y);
}
SPDL_PNG_TARGET inline V half(V x) {
  return _mm_srli_epi16(x, 1);
}
SPDL_PNG_TARGET inline V low_byte(V x) {
  return _mm_and_si128(x, _mm_set1_epi16(0xFF));
}
// The bytes of the low row and of the high row.
SPDL_PNG_TARGET inline uint64_t pack(V v) {
  const __m128i p = _mm_packus_epi16(v, v);
  return static_cast<uint64_t>(_mm_cvtsi128_si64(p));
}

bool is_simd_available() {
  static const bool ret = __builtin_cpu_supports("ssse3") != 0;
  return ret;
}
#else // SPDL_PNG_NEON
using V = int16x8_t;

inline V zero() {
  return vdupq_n_s16(0);
}
template <int BPP>
inline V load(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(uint64_t{v})));
}
inline V pair(V lo, V hi) {
  return vcombine_s16(vget_low_s16(lo), vget_low_s16(hi));
}
inline V high(V v) {
  return vcombine_s16(vget_high_s16(v), vget_high_s16(v));
}
inline V mask(bool lo, bool hi) {
  return vcombine_s16(
      vdup_n_s16(static_cast<int16_t>(lo ? -1 : 0)),
      vdup_n_s16(static_cast<int16_t>(hi ? -1 : 0)));
}
inline V select(V m, V x, V y) {
  return vbslq_s16(vreinterpretq_u16_s16(m), x, y);
}
inline V band(V x, V y) {
  return vandq_s16(x, y);
}
inline V bor(V x, V y) {
  return vorrq_s16(x, y);
}
inline V add(V x, V y) {
  return vaddq_s16(x, y);
}
inline V sub(V x, V y) {
  return vsubq_s16(x, y);
}
inline V abs16(V x) {
  return vabsq_s16(x);
}
inline V min16(V x, V y) {
  return vminq_s16(x, y);
}
inline V eq(V x, V y) {
  return vreinterpretq_s16_u16(vceqq_s16(x, y));
}
inline V half(V x) {
  return vshrq_n_s16(x, 1);
}
inline V low_byte(V x) {
  return vandq_s16(x, vdupq_n_s16(0xFF));
}
inline uint64_t pack(V v) {
  return vget_lane_u64(vreinterpret_u64_u8(vqmovun_s16(v)), 0);
}

bool is_simd_available() {
  return true;
}
#endif

// The filter types of the two rows of a vector, as lane masks.
struct Filters {
  V sub, up, avg, paeth;
};

SPDL_PNG_TARGET inline Filters get_filters(uint8_t lo, uint8_t hi) {
  return {
      mask(lo == 1, hi == 1),
      mask(lo == 2, hi == 2),
      mask(lo == 3, hi == 3),
      mask(lo == 4, hi == 4)};
}

// One pixel: `a` left, `b` above, `c` upper left, `d` the filtered bytes.
SPDL_PNG_TARGET inline V step(V a, V b, V c, V d, const Filters& f) {
  const V p = sub(b, c);
  const V q = sub(a, c);
  const V pa = abs16(p);
  const V pb = abs16(q);
  const V pc = abs16(add(p, q));
  const V smallest = min16(pc, min16(pa, pb));
  const V paeth = select(eq(pa, smallest), a, select(eq(pb, smallest), b, c));
  const V pred =
      bor(bor(band(f.sub, a), band(f.up, b)),
          bor(band(f.avg, half(add(a, b))), band(f.paeth, paeth)));
  return low_byte(add(d, pred));
}

template <int BPP>
SPDL_PNG_TARGET inline V
load_pixel(const uint8_t* row, ptrdiff_t x, ptrdiff_t w) {
  return row && x >= 0 && x < w ? load<BPP>(row + BPP * x) : zero();
}

template <int BPP>
inline void
store_pixel(uint32_t bytes, uint8_t* row, ptrdiff_t x, ptrdiff_t w) {
  if (x >= 0 && x < w) {
    std::memcpy(row + BPP * x, &bytes, BPP);
  }
}

// Rows `2k` (the low half of vector `k`) and `2k + 1` (the high half) of
// `2K` rows. At step `it`, row `r` is at pixel `it - r`. The pixel above it
// is the previous step's pixel of row `r - 1`, and the pixel to its upper
// left is the previous step's pixel above.
template <int BPP, int K>
struct Wavefront {
  const uint8_t* const* in;
  const uint8_t* prev;
  uint8_t* const* out;
  ptrdiff_t w;
  Filters filters[K];
  V a[K];
  V c[K];

  // A step where some rows have not started or have ended.
  SPDL_PNG_TARGET void edge_step(ptrdiff_t it) {
    V next[K], b[K];
    for (int k = 0; k < K; ++k) {
      const ptrdiff_t x = it - 2 * k;
      const V above = k == 0 ? load_pixel<BPP>(prev, it, w) : high(a[k - 1]);
      b[k] = pair(above, a[k]);
      const V d = pair(
          load_pixel<BPP>(in[2 * k] + 1, x, w),
          load_pixel<BPP>(in[2 * k + 1] + 1, x - 1, w));
      next[k] = step(a[k], b[k], c[k], d, filters[k]);
    }
    for (int k = 0; k < K; ++k) {
      const ptrdiff_t x = it - 2 * k;
      // A row that has not started keeps zeros: the left and upper left
      // pixels of its first pixel.
      if (x < 0) {
        next[k] = zero();
        b[k] = zero();
      } else if (x < 1) {
        next[k] = pair(next[k], zero());
        b[k] = pair(b[k], zero());
      }
      a[k] = next[k];
      c[k] = b[k];
      const uint64_t bytes = pack(next[k]);
      store_pixel<BPP>(static_cast<uint32_t>(bytes), out[2 * k], x, w);
      store_pixel<BPP>(
          static_cast<uint32_t>(bytes >> 32), out[2 * k + 1], x - 1, w);
    }
  }

  // A step where all rows are inside the image (`prev` is not null).
  SPDL_PNG_TARGET void steps(ptrdiff_t begin, ptrdiff_t end) {
    V a_[K], c_[K];
    Filters f_[K];
    const uint8_t* in_[2 * K];
    uint8_t* out_[2 * K];
    for (int k = 0; k < K; ++k) {
      a_[k] = a[k];
      c_[k] = c[k];
      f_[k] = filters[k];
    }
    for (int r = 0; r < 2 * K; ++r) {
      in_[r] = in[r] + 1 - BPP * r;
      out_[r] = out[r] - BPP * r;
    }
    const uint8_t* const prev_ = prev;
    for (ptrdiff_t it = begin; it < end; ++it) {
      const ptrdiff_t o = BPP * it;
      V next[K];
      V b[K];
      for (int k = 0; k < K; ++k) {
        const V above = k == 0 ? load<BPP>(prev_ + o) : high(a_[k - 1]);
        b[k] = pair(above, a_[k]);
        const V d =
            pair(load<BPP>(in_[2 * k] + o), load<BPP>(in_[2 * k + 1] + o));
        next[k] = step(a_[k], b[k], c_[k], d, f_[k]);
      }
      for (int k = 0; k < K; ++k) {
        a_[k] = next[k];
        c_[k] = b[k];
        const uint64_t bytes = pack(next[k]);
        const auto lo = static_cast<uint32_t>(bytes);
        const auto hi = static_cast<uint32_t>(bytes >> 32);
        std::memcpy(out_[2 * k] + o, &lo, BPP);
        std::memcpy(out_[2 * k + 1] + o, &hi, BPP);
      }
    }
    for (int k = 0; k < K; ++k) {
      a[k] = a_[k];
      c[k] = c_[k];
    }
  }
};

template <int BPP, int K>
SPDL_PNG_TARGET void unfilter_wavefront(
    ptrdiff_t w,
    const uint8_t* const* in,
    const uint8_t* prev,
    uint8_t* const* out) {
  Wavefront<BPP, K> s{in, prev, out, w, {}, {}, {}};
  for (int k = 0; k < K; ++k) {
    s.filters[k] = get_filters(in[2 * k][0], in[2 * k + 1][0]);
    s.a[k] = zero();
    s.c[k] = zero();
  }
  const ptrdiff_t n = w + 2 * K - 1;
  // Steps where all rows are inside the image: row `2K - 1` has started
  // (it >= 2K - 1) and row 0 has not ended (it < w).
  const ptrdiff_t begin = 2 * K - 1;
  const ptrdiff_t end = prev ? w : begin;
  ptrdiff_t it = 0;
  for (; it < (std::min)(begin, n); ++it) {
    s.edge_step(it);
  }
  if (it < end) {
    s.steps(it, end);
    it = end;
  }
  for (; it < n; ++it) {
    s.edge_step(it);
  }
}

template <int BPP>
void unfilter_simd(
    size_t width,
    const uint8_t* const* in,
    const uint8_t* prev,
    uint8_t* const* out,
    size_t n) {
  const auto w = static_cast<ptrdiff_t>(width);
  if (n == 8) {
    unfilter_wavefront<BPP, 4>(w, in, prev, out);
    return;
  }
  size_t i = 0;
  for (; i + 2 <= n; i += 2) {
    unfilter_wavefront<BPP, 1>(w, in + i, i ? out[i - 1] : prev, out + i);
  }
  if (i < n) {
    unfilter_row<BPP>(in[i], i ? out[i - 1] : prev, out[i], width * BPP);
  }
}
#endif
} // namespace

void unfilter_rows(
    int bpp,
    size_t width,
    const uint8_t* const* in,
    const uint8_t* prev,
    uint8_t* const* out,
    size_t n) {
#if defined(SPDL_PNG_SSE) || defined(SPDL_PNG_NEON)
  if ((bpp == 3 || bpp == 4) && is_simd_available()) {
    if (bpp == 3) {
      unfilter_simd<3>(width, in, prev, out, n);
    } else {
      unfilter_simd<4>(width, in, prev, out, n);
    }
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) {
    unfilter_scalar(bpp, in[i], i ? out[i - 1] : prev, out[i], width * bpp);
  }
}

} // namespace spdl::core::detail
