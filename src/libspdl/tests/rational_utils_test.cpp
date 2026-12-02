/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/rational_utils.h>

#include <gtest/gtest.h>

extern "C" {
#include <libavutil/rational.h>
}

#include <climits>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace spdl::core {
namespace {

TEST(RationalUtilsTest, IsWithinWindowBasic) {
  Rational val = {1, 2}; // 0.5
  Rational start = {1, 4}; // 0.25
  Rational end = {3, 4}; // 0.75

  EXPECT_TRUE(is_within_window(val, start, end));
}

TEST(RationalUtilsTest, IsWithinWindowAtStart) {
  Rational val = {1, 4}; // 0.25
  Rational start = {1, 4}; // 0.25
  Rational end = {3, 4}; // 0.75

  // Should be true because start <= val
  EXPECT_TRUE(is_within_window(val, start, end));
}

TEST(RationalUtilsTest, IsWithinWindowAtEnd) {
  Rational val = {3, 4}; // 0.75
  Rational start = {1, 4}; // 0.25
  Rational end = {3, 4}; // 0.75

  // Should be false because val < end is required (half-open interval)
  EXPECT_FALSE(is_within_window(val, start, end));
}

TEST(RationalUtilsTest, IsWithinWindowHalfOpenRange) {
  // Explicitly test half-open range behavior: [start, end)
  // This means: start <= val < end
  Rational start = {1, 4}; // 0.25
  Rational end = {3, 4}; // 0.75

  // Test lower boundary: val == start should be included
  EXPECT_TRUE(is_within_window(start, start, end));

  // Test upper boundary: val == end should be excluded
  EXPECT_FALSE(is_within_window(end, start, end));
}

TEST(RationalUtilsTest, IsWithinWindowBeforeStart) {
  Rational val = {1, 8}; // 0.125
  Rational start = {1, 4}; // 0.25
  Rational end = {3, 4}; // 0.75

  EXPECT_FALSE(is_within_window(val, start, end));
}

TEST(RationalUtilsTest, IsWithinWindowAfterEnd) {
  Rational val = {7, 8}; // 0.875
  Rational start = {1, 4}; // 0.25
  Rational end = {3, 4}; // 0.75

  EXPECT_FALSE(is_within_window(val, start, end));
}

TEST(RationalUtilsTest, ToRationalBasic) {
  Rational time_base = {1, 1000}; // 1 millisecond
  int64_t val = 5000; // 5000 milliseconds = 5 seconds

  Rational result = to_rational(val, time_base);

  // Result should be 5/1 (5 seconds)
  EXPECT_EQ(result.num, 5);
  EXPECT_EQ(result.den, 1);
}

TEST(RationalUtilsTest, ToRationalWithReduction) {
  Rational time_base = {1, 1000}; // 1 millisecond
  int64_t val = 2000; // 2000 milliseconds = 2 seconds

  Rational result = to_rational(val, time_base);

  // Result should be reduced to 2/1 (2 seconds)
  EXPECT_EQ(result.num, 2);
  EXPECT_EQ(result.den, 1);
}

TEST(RationalUtilsTest, ToRationalWithLargeValue) {
  Rational time_base = {1, 90000}; // Common video time base
  // Use a value outside of int32_t range
  int64_t val = 5000000000LL; // 5 billion, which is > INT32_MAX (2147483647)

  Rational result = to_rational(val, time_base);

  // The result should be reduced, but still represent the same time value
  // 5000000000 / 90000 = 55555.555... seconds
  // After reduction with INT32_MAX constraint, we expect a rational that
  // approximates this value
  EXPECT_GT(result.num, 0);
  EXPECT_GT(result.den, 0);

  // Verify the rational approximates the correct time value
  double expected_time =
      static_cast<double>(val * time_base.num) / time_base.den;
  double actual_time = static_cast<double>(result.num) / result.den;

  // Allow for some error due to reduction
  EXPECT_NEAR(expected_time, actual_time, 1.0); // Within 1 second tolerance
}

TEST(RationalUtilsTest, ToRationalZeroValue) {
  Rational time_base = {1, 1000};
  int64_t val = 0;

  Rational result = to_rational(val, time_base);

  EXPECT_EQ(result.num, 0);
  EXPECT_GT(result.den, 0); // Denominator should be positive
}

TEST(RationalUtilsTest, ToRationalNegativeValue) {
  Rational time_base = {1, 1000};
  int64_t val = -5000;

  Rational result = to_rational(val, time_base);

  // Result should be -5/1
  EXPECT_LT(result.num, 0);
  EXPECT_GT(result.den, 0);
  EXPECT_EQ(result.num, -5);
  EXPECT_EQ(result.den, 1);
}

// The reduction and comparison are implemented without FFmpeg, so check that
// they produce the same values as FFmpeg's `av_reduce` and `av_cmp_q`.
std::pair<int, int> ffmpeg_to_rational(int64_t val, Rational tb) {
  AVRational ret;
  av_reduce(&ret.num, &ret.den, val * tb.num, tb.den, INT32_MAX);
  return {ret.num, ret.den};
}

bool ffmpeg_is_within_window(Rational val, Rational start, Rational end) {
  const AVRational v{val.num, val.den};
  return av_cmp_q({start.num, start.den}, v) <= 0 &&
      av_cmp_q(v, {end.num, end.den}) < 0;
}

TEST(RationalUtilsTest, ToRationalMatchesFFmpeg) {
  std::vector<std::pair<int64_t, Rational>> cases = {
      {0, {1, 1000}},
      {-5000, {1, 1000}},
      {5'000'000'000LL, {1, 90'000}},
      {9'007'199'254'740'993LL, {1, 1}},
      {7, {3, 1'000'000'007}},
      {123'456'789, {1001, 30'000}},
      {-987'654'321'012LL, {1, 48'000}},
  };
  std::mt19937_64 rng{0};
  std::uniform_int_distribution<int64_t> pts{-(1LL << 40), 1LL << 40};
  std::uniform_int_distribution<int> den{1, INT_MAX};
  for (int i = 0; i < 10'000; ++i) {
    cases.push_back({pts(rng), {1 + i % 1001, den(rng)}});
  }
  for (const auto& [val, tb] : cases) {
    const auto result = to_rational(val, tb);
    EXPECT_EQ(std::pair(result.num, result.den), ffmpeg_to_rational(val, tb))
        << val << " * " << tb.num << "/" << tb.den;
  }
}

TEST(RationalUtilsTest, IsWithinWindowMatchesFFmpeg) {
  const std::vector<Rational> values = {
      {0, 1}, {1, 2}, {-1, 2}, {1, 0}, {-1, 0}, {0, 0}, {3, 4}, {INT_MAX, 1}};
  for (const auto& val : values) {
    for (const auto& start : values) {
      for (const auto& end : values) {
        EXPECT_EQ(
            is_within_window(val, start, end),
            ffmpeg_is_within_window(val, start, end));
      }
    }
  }
}

} // namespace
} // namespace spdl::core
