/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/direct_conversion.h"

#include "libspdl/core/color.h"
#include "libspdl/ffmpeg/detail/conversion.h"
#include "libspdl/ffmpeg/detail/filter_graph.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixdesc.h>
}

namespace spdl::core::detail {
namespace {

constexpr int kWidth = 64;
constexpr int kHeight = 48;

std::string get_filter_desc(const std::string& body) {
  return "buffer=video_size=64x48:pix_fmt=" +
      std::to_string(static_cast<int>(AV_PIX_FMT_YUV420P)) +
      ":time_base=1/25:pixel_aspect=1/1," + body + ",buffersink";
}

// A YUV 4:2:0 frame with a pattern that differs per frame.
AVFramePtr make_frame(int index, AVColorSpace colorspace, AVColorRange range) {
  AVFramePtr frame{av_frame_alloc()};
  frame->format = AV_PIX_FMT_YUV420P;
  frame->width = kWidth;
  frame->height = kHeight;
  frame->pts = index;
  frame->colorspace = colorspace;
  frame->color_range = range;
  frame->sample_aspect_ratio = AVRational{1, 1};
  EXPECT_EQ(av_frame_get_buffer(frame.get(), 0), 0);
  for (int p = 0; p < 3; ++p) {
    const int w = p ? kWidth / 2 : kWidth;
    const int h = p ? kHeight / 2 : kHeight;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        frame->data[p][y * frame->linesize[p] + x] = static_cast<uint8_t>(
            16 + (x * 7 + y * 3 + index * 11 + p * 50) % 220);
      }
    }
  }
  return frame;
}

std::vector<AVFramePtr> make_frames() {
  std::vector<AVFramePtr> ret;
  ret.reserve(6);
  for (int i = 0; i < 3; ++i) {
    ret.push_back(make_frame(i, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG));
  }
  for (int i = 3; i < 6; ++i) {
    ret.push_back(make_frame(i, AVCOL_SPC_BT470BG, AVCOL_RANGE_JPEG));
  }
  return ret;
}

std::vector<uint8_t> get_bytes(const CPUBufferPtr& buf) {
  size_t size = buf->depth;
  for (const auto s : buf->shape) {
    size *= s;
  }
  const auto* data = static_cast<const uint8_t*>(buf->data());
  return {data, data + size};
}

// The frames converted by the filter graph.
std::vector<uint8_t> filter(
    const std::string& desc,
    const std::vector<AVFramePtr>& frames) {
  FilterGraphImpl graph{desc};
  VideoBufferWriter writer{frames.size()};
  for (const auto& frame : frames) {
    for (auto&& out : graph.filter(frame.get())) {
      writer.write(out.get());
    }
  }
  for (auto&& out : graph.filter(nullptr)) {
    writer.write(out.get());
  }
  return get_bytes(writer.finish(Rational{1, 25}));
}

std::vector<uint8_t> convert(
    DirectConverter& converter,
    const std::vector<AVFramePtr>& frames) {
  VideoBufferWriter writer{frames.size()};
  for (const auto& frame : frames) {
    converter.write(frame.get(), writer);
  }
  converter.flush(writer);
  return get_bytes(writer.finish(Rational{1, 25}));
}

// The largest difference between two buffers of the same size.
int max_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  EXPECT_EQ(a.size(), b.size());
  int ret = 0;
  for (size_t i = 0; i < (std::min)(a.size(), b.size()); ++i) {
    ret = (std::max)(ret, std::abs(int(a[i]) - int(b[i])));
  }
  return ret;
}

// The conversion of `frames` to RGB in floating point, rounded half up, with
// the matrix and range of each frame's tags.
std::vector<uint8_t> reference(const std::vector<AVFramePtr>& frames) {
  std::vector<uint8_t> ret;
  for (const auto& f : frames) {
    const auto matrix = f->colorspace == AVCOL_SPC_BT709 ? ColorMatrix::BT709
                                                         : ColorMatrix::BT601;
    const auto range = f->color_range == AVCOL_RANGE_JPEG ? ColorRange::Full
                                                          : ColorRange::Limited;
    const auto m = get_yuv_to_rgb(matrix, range);
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const double yy = f->data[0][y * f->linesize[0] + x] - m.y_offset;
        const double u = f->data[1][(y / 2) * f->linesize[1] + x / 2] - 128.0;
        const double v = f->data[2][(y / 2) * f->linesize[2] + x / 2] - 128.0;
        uint8_t rgb[3];
        for (int k = 0; k < 3; ++k) {
          const double c = m.m[k][0] * yy + m.m[k][1] * u + m.m[k][2] * v;
          rgb[k] = static_cast<uint8_t>(
              std::clamp(static_cast<int>(std::floor(c + 0.5)), 0, 255));
        }
        ret.insert(ret.end(), rgb, rgb + 3);
      }
    }
  }
  return ret;
}

TEST(DirectConverterTest, RgbFollowsTheTags) {
  // Every frame is converted directly, with the matrix and range of its
  // tags: within 1 of the floating-point conversion, and close to the filter
  // graph (whose swscale is less precise, and may interpolate the chroma).
  const auto frames = make_frames();
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async ? "async" : "sync");
    auto converter = DirectConverter::create(desc, async);
    ASSERT_NE(converter, nullptr);
    const auto out = convert(*converter, frames);
    EXPECT_EQ(converter->num_direct(), frames.size());
    EXPECT_LE(max_diff(out, reference(frames)), 1);
    EXPECT_LE(max_diff(out, filter(desc, frames)), 8);
  }
}

TEST(DirectConverterTest, OtherMatricesTakeTheFilterGraph) {
  // Frames with a matrix the kernel does not have (FCC) take the filter
  // graph; the others are converted directly.
  auto frames = make_frames();
  frames[1]->colorspace = AVCOL_SPC_FCC;
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  auto converter = DirectConverter::create(desc);
  ASSERT_NE(converter, nullptr);
  const auto out = convert(*converter, frames);
  EXPECT_EQ(converter->num_direct(), frames.size() - 1);
  const size_t frame_bytes = 3 * kWidth * kHeight;
  const auto expected = filter(desc, frames);
  EXPECT_TRUE(
      std::equal(
          out.begin() + frame_bytes,
          out.begin() + 2 * frame_bytes,
          expected.begin() + frame_bytes));
}

TEST(DirectConverterTest, AsyncGrowingBuffer) {
  // With `async`, the conversions finish before the buffer grows (moves),
  // and the output is the same as without.
  std::vector<AVFramePtr> frames;
  frames.reserve(20);
  for (int i = 0; i < 20; ++i) {
    frames.push_back(make_frame(i, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG));
  }
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  auto converter = DirectConverter::create(desc, /*async=*/true);
  ASSERT_NE(converter, nullptr);
  VideoBufferWriter writer{2};
  for (const auto& frame : frames) {
    converter->write(frame.get(), writer);
  }
  converter->flush(writer);
  EXPECT_EQ(
      get_bytes(writer.finish(Rational{1, 25})),
      convert(*DirectConverter::create(desc), frames));
}

TEST(DirectConverterTest, NeverDirect) {
  // With `never_direct`, the output is the filter graph's.
  const auto frames = make_frames();
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  auto converter =
      DirectConverter::create(desc, /*async=*/false, /*never_direct=*/true);
  ASSERT_NE(converter, nullptr);
  EXPECT_EQ(convert(*converter, frames), filter(desc, frames));
  EXPECT_EQ(converter->num_direct(), 0);
}

TEST(DirectConverterTest, OnlyFormatConversions) {
  for (const std::string body :
       {"scale=32:24,format=pix_fmts=rgb24",
        "format=pix_fmts=rgb24|rgba",
        "format=pix_fmts=rgba",
        "format=pix_fmts=gray",
        "format=pix_fmts=bgr24",
        "format=pix_fmts=yuv420p",
        "fps=10,format=pix_fmts=rgb24",
        "format=pix_fmts=rgb24:color_spaces=bt709",
        "format=pix_fmts=notaformat"}) {
    SCOPED_TRACE(body);
    EXPECT_EQ(DirectConverter::create(get_filter_desc(body)), nullptr);
  }
}

} // namespace
} // namespace spdl::core::detail
