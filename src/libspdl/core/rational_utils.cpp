/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/rational_utils.h>

#include "libspdl/core/detail/logging.h"

#include <climits>
#include <cstdlib>
#include <numeric>
#include <ostream>

namespace spdl::core {
namespace {

// Three-way comparison returning -1, 0 or 1, or INT_MIN when a value is 0/0.
// The results are identical to FFmpeg's `av_cmp_q`.
int compare(const Rational& a, const Rational& b) {
  const int64_t diff = int64_t{a.num} * b.den - int64_t{b.num} * a.den;
  if (diff) {
    return static_cast<int>((diff ^ a.den ^ b.den) >> 63) | 1;
  }
  if (b.den && a.den) {
    return 0;
  }
  if (a.num && b.num) {
    return (a.num >> 31) - (b.num >> 31);
  }
  return INT_MIN;
}

// Reduce `num / den` to the closest fraction whose terms do not exceed `limit`,
// using continued fractions. Returns true if the result is exact.
// The results are identical to FFmpeg's `av_reduce`.
bool reduce(
    int* dst_num,
    int* dst_den,
    int64_t num,
    int64_t den,
    int64_t limit) {
  const bool negative = (num < 0) != (den < 0);
  num = std::llabs(num);
  den = std::llabs(den);
  if (const int64_t gcd = std::gcd(num, den); gcd) {
    num /= gcd;
    den /= gcd;
  }
  // The last two convergents, p0/q0 and p1/q1.
  int64_t p0 = 0, q0 = 1, p1 = 1, q1 = 0;
  if (num <= limit && den <= limit) {
    p1 = num;
    q1 = den;
    den = 0;
  }
  while (den) {
    uint64_t x = num / den;
    const int64_t next_den = num - den * x;
    const int64_t p2 = x * p1 + p0;
    const int64_t q2 = x * q1 + q0;
    if (p2 > limit || q2 > limit) {
      // Use the semiconvergent if it is closer than the last convergent.
      if (p1) {
        x = (limit - p0) / p1;
      }
      if (q1) {
        const auto bound = static_cast<uint64_t>((limit - q0) / q1);
        if (bound < x) {
          x = bound;
        }
      }
      // Compared as unsigned, like `av_reduce`.
      if (static_cast<uint64_t>(den) * (2 * x * q1 + q0) >
          static_cast<uint64_t>(num) * static_cast<uint64_t>(q1)) {
        p1 = x * p1 + p0;
        q1 = x * q1 + q0;
      }
      break;
    }
    p0 = p1;
    q0 = q1;
    p1 = p2;
    q1 = q2;
    num = den;
    den = next_den;
  }
  *dst_num = static_cast<int>(negative ? -p1 : p1);
  *dst_den = static_cast<int>(q1);
  return den == 0;
}

} // namespace

bool is_within_window(
    const Rational& val,
    const Rational& start,
    const Rational& end) {
  return (compare(start, val) <= 0) && (compare(val, end) < 0);
}

Rational to_rational(int64_t val, const Rational tb) {
  Rational ret{};
  if (!reduce(&ret.num, &ret.den, val * tb.num, tb.den, INT32_MAX)) {
    // Warn once that reduced PTS may be inexact due to rational reduction
    // constraints.
    static bool warned_inexact_pts = false;
    if (!warned_inexact_pts) {
      SPDL_LOG(WARNING)
          << "PTS conversion was not exact during rational reduction; "
             "timestamp might be slightly inaccurate.";
      warned_inexact_pts = true;
    }
  }
  return ret;
}

Rational make_rational(const std::tuple<int64_t, int64_t>& val) {
  auto& [num, den] = val;
  Rational ret{};
  if (!reduce(&ret.num, &ret.den, num, den, INT32_MAX)) {
    // Warn once that reduced PTS may be inexact due to rational reduction
    // constraints.
    static bool warned_inexact_pts = false;
    if (!warned_inexact_pts) {
      SPDL_LOG(WARNING)
          << "Timestamp conversion was not exact during rational reduction; "
             "timestamp might be slightly inaccurate.";
      warned_inexact_pts = true;
    }
  }
  return ret;
}

double to_double(const Rational& val) {
  return val.num / static_cast<double>(val.den);
}

std::ostream& operator<<(std::ostream& os, const Rational& val) {
  return os << val.num << "/" << val.den;
}

} // namespace spdl::core
