/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/color.h>

#include <gtest/gtest.h>

#include <stdexcept>
#include <utility>

namespace spdl::core {
namespace {

constexpr auto Auto = ColorMatrix::Auto;
constexpr auto AutoRange = ColorRange::Auto;
using Result = std::pair<ColorMatrix, ColorRange>;

// H.273 codes: matrix 1 = BT.709, 2 = unspecified, 4 = FCC, 6 = SMPTE 170M,
// 9 = BT.2020; range 0 = unspecified, 1 = limited, 2 = full.
TEST(ColorTest, ContainerTagsComeFirst) {
  EXPECT_EQ(
      resolve_color(Auto, AutoRange, {1, 2}, {6, 1}),
      Result(ColorMatrix::BT709, ColorRange::Full));
}

TEST(ColorTest, BitstreamTagsWhenContainerUnspecified) {
  EXPECT_EQ(
      resolve_color(Auto, AutoRange, {2, 0}, {9, 2}),
      Result(ColorMatrix::BT2020, ColorRange::Full));
}

TEST(ColorTest, UntaggedIsBt601Limited) {
  EXPECT_EQ(
      resolve_color(Auto, AutoRange, {2, 0}, {2, 0}),
      Result(ColorMatrix::BT601, ColorRange::Limited));
}

TEST(ColorTest, ExplicitValuesOverrideTags) {
  EXPECT_EQ(
      resolve_color(ColorMatrix::BT2020, ColorRange::Limited, {1, 2}, {1, 2}),
      Result(ColorMatrix::BT2020, ColorRange::Limited));
}

TEST(ColorTest, UnusualMatrixIsBt601) {
  EXPECT_EQ(
      resolve_color(Auto, AutoRange, {4, 1}, {1, 1}),
      Result(ColorMatrix::BT601, ColorRange::Limited));
}

TEST(ColorTest, Bt709LimitedCoefficients) {
  // R = 1.164 (Y - 16) + 1.793 V', B = 1.164 (Y - 16) + 2.112 U', and
  // G = 1.164 (Y - 16) - 0.213 U' - 0.533 V'.
  const auto c = get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited);
  EXPECT_NEAR(c.m[0][0], 1.164, 1e-3);
  EXPECT_NEAR(c.m[0][2], 1.793, 1e-3);
  EXPECT_NEAR(c.m[1][1], -0.213, 1e-3);
  EXPECT_NEAR(c.m[1][2], -0.533, 1e-3);
  EXPECT_NEAR(c.m[2][1], 2.112, 1e-3);
  EXPECT_EQ(c.y_offset, 16.f);
}

TEST(ColorTest, Bt601FullCoefficients) {
  // R = Y + 1.402 V', G = Y - 0.344 U' - 0.714 V', B = Y + 1.772 U'.
  const auto c = get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Full);
  EXPECT_NEAR(c.m[0][0], 1.0, 1e-6);
  EXPECT_NEAR(c.m[0][2], 1.402, 1e-3);
  EXPECT_NEAR(c.m[1][1], -0.344, 1e-3);
  EXPECT_NEAR(c.m[1][2], -0.714, 1e-3);
  EXPECT_NEAR(c.m[2][1], 1.772, 1e-3);
  EXPECT_EQ(c.y_offset, 0.f);
}

TEST(ColorTest, ParseNames) {
  EXPECT_EQ(to_color_matrix("bt2020"), ColorMatrix::BT2020);
  EXPECT_EQ(to_color_range("full"), ColorRange::Full);
  EXPECT_THROW(to_color_matrix("bt470"), std::invalid_argument);
  EXPECT_THROW(to_color_range("tv"), std::invalid_argument);
  EXPECT_THROW(
      get_yuv_to_rgb(ColorMatrix::Auto, ColorRange::Limited),
      std::invalid_argument);
}

} // namespace
} // namespace spdl::core
