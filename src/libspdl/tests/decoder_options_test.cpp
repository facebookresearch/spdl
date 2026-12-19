/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/ctx_utils.h"

#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>

extern "C" {
#include <libavcodec/avcodec.h>
}

namespace spdl::core::detail {
namespace {

struct ParametersDeleter {
  void operator()(AVCodecParameters* p) const {
    avcodec_parameters_free(&p);
  }
};

std::unique_ptr<AVCodecParameters, ParametersDeleter> png_parameters() {
  std::unique_ptr<AVCodecParameters, ParametersDeleter> par{
      avcodec_parameters_alloc()};
  par->codec_type = AVMEDIA_TYPE_VIDEO;
  par->codec_id = AV_CODEC_ID_PNG;
  par->width = 16;
  par->height = 8;
  return par;
}

AVCodecContextPtr open(const std::optional<OptionDict>& options) {
  return get_decode_codec_ctx_ptr(
      png_parameters().get(), Rational{1, 25}, std::nullopt, options);
}

TEST(DecoderOptionsTest, DecodesWithOneThreadByDefault) {
  EXPECT_EQ(open(std::nullopt)->thread_count, 1);
  EXPECT_EQ(open(OptionDict{})->thread_count, 1);
  const auto ctx = open(OptionDict{{"skip_frame", "nokey"}});
  EXPECT_EQ(ctx->thread_count, 1);
  EXPECT_EQ(ctx->skip_frame, AVDISCARD_NONKEY);
}

TEST(DecoderOptionsTest, TakesTheThreadsOption) {
  EXPECT_EQ(open(OptionDict{{"threads", "3"}})->thread_count, 3);
  EXPECT_EQ(open(OptionDict{{"threads", "1"}})->thread_count, 1);
}

TEST(DecoderOptionsTest, RejectsUnknownOptions) {
  EXPECT_THROW(open(OptionDict{{"no_such_option", "1"}}), std::runtime_error);
}

} // namespace
} // namespace spdl::core::detail
