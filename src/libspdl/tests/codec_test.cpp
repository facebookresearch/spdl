/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/codec.h>
#include <libspdl/core/rational_utils.h>

#include "libspdl/ffmpeg/detail/containers.h"

#include <gtest/gtest.h>

extern "C" {
#include <libavcodec/avcodec.h>
}

#include <new>
#include <utility>

namespace spdl::core {
namespace {

// Which getters exist for which media type.
template <MediaType media>
concept CodecHasSampleRate =
    requires(const Codec<media>& codec) { codec.get_sample_rate(); };
template <MediaType media>
concept CodecHasWidth =
    requires(const Codec<media>& codec) { codec.get_width(); };

static_assert(CodecHasSampleRate<MediaType::Audio>);
static_assert(!CodecHasSampleRate<MediaType::Video>);
static_assert(!CodecHasSampleRate<MediaType::Image>);
static_assert(!CodecHasWidth<MediaType::Audio>);
static_assert(CodecHasWidth<MediaType::Video>);
static_assert(CodecHasWidth<MediaType::Image>);

VideoCodec make_codec(int width, Rational time_base, Rational frame_rate) {
  AVCodecParameters* parameters = avcodec_parameters_alloc();
  if (!parameters) {
    throw std::bad_alloc();
  }
  parameters->codec_id = AV_CODEC_ID_H264;
  parameters->width = width;
  parameters->height = 360;
  VideoCodec codec =
      detail::make_codec<MediaType::Video>(parameters, time_base, frame_rate);
  avcodec_parameters_free(&parameters);
  return codec;
}

TEST(CodecTest, PropertiesAreReadFromParameters) {
  const VideoCodec codec =
      make_codec(640, Rational{1, 90'000}, Rational{30, 1});

  EXPECT_EQ(codec.get_name(), "h264");
  EXPECT_EQ(codec.get_codec_id(), CodecID::H264);
  EXPECT_EQ(codec.get_width(), 640);
  EXPECT_EQ(codec.get_height(), 360);
}

TEST(CodecTest, UnknownPixelFormatIsNone) {
  // The parameters have no pixel format, for example when the stream
  // information of a truncated image cannot be found.
  const VideoCodec codec =
      make_codec(640, Rational{1, 90'000}, Rational{30, 1});

  EXPECT_EQ(codec.get_pix_fmt(), "none");
}

TEST(CodecTest, DefaultAndMovedFromCodecsCanBeCopiedSafely) {
  VideoCodec empty;
  EXPECT_EQ(detail::get_codecpar(empty), nullptr);
  EXPECT_EQ(empty.get_time_base(), (Rational{}));
  EXPECT_EQ(empty.get_frame_rate(), (Rational{}));

  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
  VideoCodec empty_copy(empty);
  EXPECT_EQ(detail::get_codecpar(empty_copy), nullptr);

  VideoCodec populated = make_codec(640, Rational{1, 90'000}, Rational{30, 1});
  VideoCodec moved(std::move(populated));
  ASSERT_NE(detail::get_codecpar(moved), nullptr);
  // NOLINTNEXTLINE(bugprone-use-after-move)
  const auto* moved_from_parameters = detail::get_codecpar(populated);
  EXPECT_EQ(moved_from_parameters, nullptr);

  VideoCodec moved_from_copy(populated); // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(detail::get_codecpar(moved_from_copy), nullptr);
}

TEST(CodecTest, CopyAssignmentReplacesParametersAndPreservesMetadata) {
  VideoCodec source = make_codec(640, Rational{1, 90'000}, Rational{30, 1});
  VideoCodec destination = make_codec(320, Rational{1, 1'000}, Rational{24, 1});

  destination = source;

  ASSERT_NE(detail::get_codecpar(destination), nullptr);
  EXPECT_NE(detail::get_codecpar(destination), detail::get_codecpar(source));
  EXPECT_EQ(detail::get_codecpar(destination)->width, 640);
  EXPECT_EQ(destination.get_width(), 640);
  EXPECT_EQ(destination.get_time_base(), (Rational{1, 90'000}));
  EXPECT_EQ(destination.get_frame_rate(), (Rational{30, 1}));

  VideoCodec* const destination_alias = &destination;
  destination = *destination_alias;
  EXPECT_EQ(detail::get_codecpar(destination)->width, 640);
}

} // namespace
} // namespace spdl::core
