/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/bytes.h"

#include <libspdl/ffmpeg/adaptor.h>

#include <gtest/gtest.h>

extern "C" {
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/error.h>
}

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>

namespace spdl::core::detail {
namespace {

TEST(BytesSeekTest, SupportsNegativeRelativeOffsets) {
  size_t position = 5;

  EXPECT_EQ(seek_bytes(10, position, -3, SEEK_CUR), 2);
  EXPECT_EQ(position, 2);
  EXPECT_EQ(seek_bytes(10, position, -2, SEEK_END), 8);
  EXPECT_EQ(position, 8);
}

TEST(BytesSeekTest, SupportsForcedSeeksAndSizeQueries) {
  size_t position = 3;

  EXPECT_EQ(seek_bytes(10, position, 4, SEEK_SET | AVSEEK_FORCE), 4);
  EXPECT_EQ(position, 4);
  EXPECT_EQ(seek_bytes(10, position, 2, SEEK_CUR | AVSEEK_FORCE), 6);
  EXPECT_EQ(position, 6);
  EXPECT_EQ(seek_bytes(10, position, 0, AVSEEK_SIZE | AVSEEK_FORCE), 10);
  EXPECT_EQ(position, 6);
}

TEST(BytesSeekTest, RejectsOutOfRangeSeeksWithoutChangingPosition) {
  size_t position = 5;

  EXPECT_EQ(seek_bytes(10, position, -6, SEEK_CUR), AVERROR(EINVAL));
  EXPECT_EQ(position, 5);
  EXPECT_EQ(seek_bytes(10, position, -1, SEEK_SET), AVERROR(EINVAL));
  EXPECT_EQ(position, 5);
  EXPECT_EQ(seek_bytes(10, position, 11, SEEK_SET), AVERROR(EINVAL));
  EXPECT_EQ(position, 5);
  EXPECT_EQ(
      seek_bytes(10, position, (std::numeric_limits<int64_t>::min)(), SEEK_END),
      AVERROR(EINVAL));
  EXPECT_EQ(position, 5);
}

TEST(BytesSeekTest, RejectsSizesThatCannotFitInCallbackResult) {
  if constexpr (
      (std::numeric_limits<size_t>::max)() >
      static_cast<size_t>((std::numeric_limits<int64_t>::max)())) {
    size_t position = 0;
    const size_t size =
        static_cast<size_t>((std::numeric_limits<int64_t>::max)()) + 1;
    EXPECT_EQ(seek_bytes(size, position, 0, AVSEEK_SIZE), AVERROR(EOVERFLOW));
  }
}

// One JPEG image: SOI, a quantization table, a frame header, a scan header,
// entropy-coded data with a stuffed byte, and EOI.
std::string jpeg_image() {
  std::string ret{"\xFF\xD8\xFF\xDB\x00\x43", 6};
  ret.append(65, '\x01');
  ret.append(
      "\xFF\xC0\x00\x11\x08\x00\x10\x00\x10\x03"
      "\x01\x22\x00\x02\x11\x01\x03\x11\x01",
      19);
  ret.append("\xFF\xDA\x00\x08\x01\x01\x00\x00\x3F\x00", 10);
  ret.append("\x12\xFF\x00\x34\xFF\xD9", 6);
  return ret;
}

int open_flags(const std::string& data, const DemuxConfig& cfg = {}) {
  auto di = BytesAdaptor{}.get_interface(data, cfg);
  return di->get_fmt_ctx()->flags;
}

TEST(BytesInterfaceTest, ReadsOneJpegImageWithoutTheParser) {
  EXPECT_TRUE(open_flags(jpeg_image()) & AVFMT_FLAG_NOPARSE);
}

TEST(BytesInterfaceTest, KeepsTheParserForOtherInput) {
  const auto one = jpeg_image();
  // Two images in a row, as in MJPEG: the parser splits them.
  EXPECT_FALSE(open_flags(one + one) & AVFMT_FLAG_NOPARSE);
  // A format that the caller gives.
  EXPECT_FALSE(
      open_flags(one, DemuxConfig{.format = "jpeg_pipe"}) & AVFMT_FLAG_NOPARSE);
}

} // namespace
} // namespace spdl::core::detail
