/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/direct_conversion.h"

#include "libspdl/core/color.h"
#include "libspdl/core/detail/yuv_to_rgb.h"
#include "libspdl/ffmpeg/detail/conversion.h"
#include "libspdl/ffmpeg/detail/filter_graph.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

extern "C" {
#include <libavutil/common.h>
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}

namespace spdl::core::detail {
namespace {

constexpr int kWidth = 64;
constexpr int kHeight = 48;
constexpr auto kNearest = ChromaUpsamplingMode::Nearest;
constexpr auto kBilinear = ChromaUpsamplingMode::Bilinear;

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
    auto converter = DirectConverter::create(desc, kNearest, async);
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
  auto converter = DirectConverter::create(desc, kNearest);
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
  auto converter = DirectConverter::create(desc, kNearest, /*async=*/true);
  ASSERT_NE(converter, nullptr);
  VideoBufferWriter writer{2};
  for (const auto& frame : frames) {
    converter->write(frame.get(), writer);
  }
  converter->flush(writer);
  EXPECT_EQ(
      get_bytes(writer.finish(Rational{1, 25})),
      convert(*DirectConverter::create(desc, kNearest), frames));
}

TEST(DirectConverterTest, NeverDirect) {
  // With `never_direct`, the output is the filter graph's.
  const auto frames = make_frames();
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  auto converter = DirectConverter::create(
      desc, kNearest, /*async=*/false, /*never_direct=*/true);
  ASSERT_NE(converter, nullptr);
  EXPECT_EQ(convert(*converter, frames), filter(desc, frames));
  EXPECT_EQ(converter->num_direct(), 0);
}

// The conversion of 8-bit BT.709 limited-range 4:2:0 frames by the kernel,
// with replicated chroma.
std::vector<uint8_t> kernel_8bit(const std::vector<AVFramePtr>& frames) {
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), 8);
  std::vector<uint8_t> ret;
  std::vector<uint8_t> rgb(3 * kWidth * kHeight);
  for (const auto& f : frames) {
    const YuvPlanes planes{
        .data = {f->data[0], f->data[1], f->data[2]},
        .linesize = {f->linesize[0], f->linesize[1], f->linesize[2]},
        .width = kWidth,
        .height = kHeight,
        .subsampling = YuvSubsampling::S420,
        .bits = 8};
    yuv_to_rgb(planes, c, RgbOrder::RGB, rgb.data(), 3 * kWidth, 0, kHeight);
    ret.insert(ret.end(), rgb.begin(), rgb.end());
  }
  return ret;
}

TEST(DirectConverterTest, EightBitIsUnchanged) {
  // 8-bit frames take the kernel with replicated chroma, whether 10-bit
  // frames are converted directly or not.
  std::vector<AVFramePtr> frames;
  frames.reserve(3);
  for (int i = 0; i < 3; ++i) {
    frames.push_back(make_frame(i, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG));
  }
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  const auto expected = kernel_8bit(frames);
  for (const bool ten_bit : {false, true}) {
    auto converter =
        DirectConverter::create(desc, kNearest, false, false, ten_bit);
    ASSERT_NE(converter, nullptr);
    EXPECT_EQ(convert(*converter, frames), expected);
    EXPECT_EQ(converter->num_direct(), frames.size());
  }
}

// The chroma of the 10-bit test frames.
enum class Chroma {
  Rows, ///< Sharp edges between rows, every 3 chroma rows.
  Columns, ///< Sharp edges between columns, every 3 chroma columns.
  Random, ///< Random samples.
};

std::string get_10bit_filter_desc(AVPixelFormat format, int width, int height) {
  return "buffer=video_size=" + std::to_string(width) + "x" +
      std::to_string(height) +
      ":pix_fmt=" + std::to_string(static_cast<int>(format)) +
      ":time_base=1/25:pixel_aspect=1/1:colorspace=" +
      std::to_string(static_cast<int>(AVCOL_SPC_BT2020_NCL)) +
      ":range=1,format=pix_fmts=rgb24,buffersink";
}

// A 10-bit BT.2020 limited-range frame: a luma gradient, and the chroma of
// `chroma`.
AVFramePtr make_10bit_frame(
    AVPixelFormat format,
    int width,
    int height,
    Chroma chroma,
    int index) {
  AVFramePtr frame{av_frame_alloc()};
  frame->format = format;
  frame->width = width;
  frame->height = height;
  frame->pts = index;
  frame->colorspace = AVCOL_SPC_BT2020_NCL;
  frame->color_range = AVCOL_RANGE_MPEG;
  frame->sample_aspect_ratio = AVRational{1, 1};
  EXPECT_EQ(av_frame_get_buffer(frame.get(), 0), 0);
  const auto* desc = av_pix_fmt_desc_get(format);
  std::mt19937 rng{static_cast<uint32_t>(index)};
  for (int p = 0; p < 3; ++p) {
    const int w = p ? AV_CEIL_RSHIFT(width, desc->log2_chroma_w) : width;
    const int h = p ? AV_CEIL_RSHIFT(height, desc->log2_chroma_h) : height;
    for (int y = 0; y < h; ++y) {
      auto* row = reinterpret_cast<uint16_t*>(
          frame->data[p] + static_cast<ptrdiff_t>(frame->linesize[p]) * y);
      for (int x = 0; x < w; ++x) {
        int v = 64 + (x * 11 + y * 7 + index * 5) % 876;
        if (p > 0) {
          v = chroma == Chroma::Rows      ? ((y / 3) % 2 ? 300 : 700)
              : chroma == Chroma::Columns ? ((x / 3) % 2 ? 300 : 700)
                                          : 64 + static_cast<int>(rng() % 897);
        }
        row[x] = static_cast<uint16_t>(v);
      }
    }
  }
  return frame;
}

std::vector<AVFramePtr> make_10bit_frames(
    AVPixelFormat format,
    int width = kWidth,
    int height = kHeight) {
  std::vector<AVFramePtr> ret;
  for (const auto chroma : {Chroma::Rows, Chroma::Columns, Chroma::Random}) {
    ret.push_back(
        make_10bit_frame(format, width, height, chroma, int(ret.size())));
  }
  return ret;
}

// The conversion of 10-bit frames by the kernel.
std::vector<uint8_t> kernel_10bit(
    const std::vector<AVFramePtr>& frames,
    YuvSubsampling subsampling,
    ChromaUpsampling chroma) {
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT2020, ColorRange::Limited), 10);
  std::vector<uint8_t> ret;
  for (const auto& f : frames) {
    std::vector<uint8_t> rgb(static_cast<size_t>(3 * f->width * f->height));
    const YuvPlanes planes{
        .data = {f->data[0], f->data[1], f->data[2]},
        .linesize = {f->linesize[0], f->linesize[1], f->linesize[2]},
        .width = f->width,
        .height = f->height,
        .subsampling = subsampling,
        .bits = 10,
        .chroma = chroma};
    yuv_to_rgb(
        planes, c, RgbOrder::RGB, rgb.data(), 3 * f->width, 0, f->height);
    ret.insert(ret.end(), rgb.begin(), rgb.end());
  }
  return ret;
}

constexpr std::pair<AVPixelFormat, YuvSubsampling> k10BitFormats[] = {
    {AV_PIX_FMT_YUV420P10LE, YuvSubsampling::S420},
    {AV_PIX_FMT_YUV422P10LE, YuvSubsampling::S422},
    {AV_PIX_FMT_YUV444P10LE, YuvSubsampling::S444}};

TEST(DirectConverterTest, TenBitFramesTakeTheKernel) {
  // 10-bit frames are converted directly, with interpolated chroma rows,
  // on the worker or not.
  for (const auto& [format, subsampling] : k10BitFormats) {
    SCOPED_TRACE(av_get_pix_fmt_name(format));
    const auto frames = make_10bit_frames(format);
    const auto expected =
        kernel_10bit(frames, subsampling, ChromaUpsampling::Bicubic);
    for (const bool async : {false, true}) {
      auto converter = DirectConverter::create(
          get_10bit_filter_desc(format, kWidth, kHeight),
          kNearest,
          async,
          false,
          true);
      ASSERT_NE(converter, nullptr);
      EXPECT_EQ(convert(*converter, frames), expected);
      EXPECT_EQ(converter->num_direct(), frames.size());
    }
  }
}

TEST(DirectConverterTest, TenBitIsCloseToTheFilterGraph) {
  // The filter graph rounds the samples to 8 bits before its matrix, and
  // interpolates the 4:2:0 chroma rows as the kernel does: the output is
  // within 13 of it. With replicated chroma rows, the edges between chroma
  // rows differ more.
  for (const auto& [format, subsampling] : k10BitFormats) {
    SCOPED_TRACE(av_get_pix_fmt_name(format));
    const auto frames = make_10bit_frames(format);
    const auto desc = get_10bit_filter_desc(format, kWidth, kHeight);
    auto converter =
        DirectConverter::create(desc, kNearest, false, false, true);
    ASSERT_NE(converter, nullptr);
    const auto expected = filter(desc, frames);
    EXPECT_LE(max_diff(convert(*converter, frames), expected), 13);
    if (subsampling == YuvSubsampling::S420) {
      EXPECT_GT(
          max_diff(
              kernel_10bit(frames, subsampling, ChromaUpsampling::Replicate),
              expected),
          13);
    }
  }
}

TEST(DirectConverterTest, TenBitOddChromaSizesTakeTheFilterGraph) {
  // With an odd width (4:2:0, 4:2:2) or an odd height (4:2:0), the filter
  // graph scales the chroma to the luma size, so these frames take it. 4:4:4
  // frames of any size are converted directly.
  const std::tuple<AVPixelFormat, int, int, bool> cases[] = {
      {AV_PIX_FMT_YUV420P10LE, 65, 48, false},
      {AV_PIX_FMT_YUV420P10LE, 64, 49, false},
      {AV_PIX_FMT_YUV422P10LE, 65, 48, false},
      {AV_PIX_FMT_YUV422P10LE, 64, 49, true},
      {AV_PIX_FMT_YUV444P10LE, 65, 49, true}};
  for (const auto& [format, width, height, direct] : cases) {
    SCOPED_TRACE(
        std::string(av_get_pix_fmt_name(format)) + " " + std::to_string(width) +
        "x" + std::to_string(height));
    const auto frames = make_10bit_frames(format, width, height);
    const auto desc = get_10bit_filter_desc(format, width, height);
    auto converter =
        DirectConverter::create(desc, kNearest, false, false, true);
    ASSERT_NE(converter, nullptr);
    const auto out = convert(*converter, frames);
    EXPECT_EQ(converter->num_direct(), direct ? frames.size() : 0);
    if (!direct) {
      EXPECT_EQ(out, filter(desc, frames));
    }
  }
}

TEST(DirectConverterTest, TenBitOff) {
  // Without `ten_bit`, 10-bit frames take the filter graph.
  for (const auto& [format, subsampling] : k10BitFormats) {
    SCOPED_TRACE(av_get_pix_fmt_name(format));
    const auto frames = make_10bit_frames(format);
    const auto desc = get_10bit_filter_desc(format, kWidth, kHeight);
    auto converter =
        DirectConverter::create(desc, kNearest, true, false, false);
    ASSERT_NE(converter, nullptr);
    EXPECT_EQ(convert(*converter, frames), filter(desc, frames));
    EXPECT_EQ(converter->num_direct(), 0);
  }
}

TEST(DirectConverterTest, AsyncAddsThreads) {
  // Frames written faster than one thread converts them: the worker adds
  // threads, up to `max_threads`, and the output is the same as without
  // `async`.
  constexpr int kW = 640;
  constexpr int kH = 480;
  std::vector<AVFramePtr> frames;
  frames.reserve(40);
  for (int i = 0; i < 40; ++i) {
    frames.push_back(
        make_10bit_frame(AV_PIX_FMT_YUV420P10LE, kW, kH, Chroma::Rows, i));
  }
  const auto desc = get_10bit_filter_desc(AV_PIX_FMT_YUV420P10LE, kW, kH);
  const auto expected = convert(
      *DirectConverter::create(desc, kNearest, false, false, true), frames);
  for (const int max_threads : {1, 4}) {
    SCOPED_TRACE(max_threads);
    auto converter =
        DirectConverter::create(desc, kNearest, true, false, true, max_threads);
    ASSERT_NE(converter, nullptr);
    EXPECT_EQ(convert(*converter, frames), expected);
    EXPECT_LE(converter->num_threads(), max_threads);
    if (max_threads > 1) {
      EXPECT_GT(converter->num_threads(), 1);
    }
  }
}

// A filter graph that converts frames of `format` and size to RGB24, with
// the frames' tags.
std::string get_rgb24_filter_desc(
    AVPixelFormat format,
    int width,
    int height,
    AVColorRange range) {
  return "buffer=video_size=" + std::to_string(width) + "x" +
      std::to_string(height) +
      ":pix_fmt=" + std::to_string(static_cast<int>(format)) +
      ":time_base=1/25:pixel_aspect=1/1:colorspace=" +
      std::to_string(static_cast<int>(AVCOL_SPC_BT470BG)) +
      ":range=" + std::to_string(static_cast<int>(range)) +
      ",format=pix_fmts=rgb24,buffersink";
}

// An 8-bit BT.601 frame of a JPEG decoder's format: smooth luma and chroma
// gradients, as in photos, with random noise.
AVFramePtr make_jpeg_frame(
    AVPixelFormat format,
    AVColorRange range,
    int width,
    int height) {
  AVFramePtr frame{av_frame_alloc()};
  frame->format = format;
  frame->width = width;
  frame->height = height;
  frame->pts = 7;
  frame->colorspace = AVCOL_SPC_BT470BG;
  frame->color_range = range;
  frame->sample_aspect_ratio = AVRational{1, 1};
  EXPECT_EQ(av_frame_get_buffer(frame.get(), 0), 0);
  const auto* desc = av_pix_fmt_desc_get(format);
  std::mt19937 rng{static_cast<uint32_t>(width * height)};
  for (int p = 0; p < 3; ++p) {
    const int w = p ? AV_CEIL_RSHIFT(width, desc->log2_chroma_w) : width;
    const int h = p ? AV_CEIL_RSHIFT(height, desc->log2_chroma_h) : height;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const int v = p == 0 ? 255 * (x + y) / (w + h)
            : p == 1         ? 40 + 176 * x / w
                             : 216 - 176 * y / h;
        frame->data[p][y * frame->linesize[p] + x] = static_cast<uint8_t>(
            std::clamp(v + static_cast<int>(rng() % 9) - 4, 0, 255));
      }
    }
  }
  return frame;
}

std::vector<uint8_t> get_rgb24_bytes(const AVFrame* frame) {
  std::vector<uint8_t> ret;
  for (int y = 0; y < frame->height; ++y) {
    const auto* row = frame->data[0] + y * frame->linesize[0];
    ret.insert(ret.end(), row, row + 3 * frame->width);
  }
  return ret;
}

double mean_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  double sum = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += std::abs(int(a[i]) - int(b[i]));
  }
  return a.empty() ? 0 : sum / static_cast<double>(a.size());
}

TEST(ConvertToRgb24Test, JpegFormatsAreCloseToTheFilterGraph) {
  // The full-range formats of the JPEG decoder, and the same layouts tagged
  // as full range, are converted with BT.601 full-range coefficients and
  // replicated chroma. The result is within 3 of the filter graph
  // (swscale), with a mean difference below 1. With an odd subsampled width
  // or height, the filter graph interpolates the chroma, so only the
  // conversion is checked (see `OddSizesTakeTheKernel`).
  const std::pair<AVPixelFormat, AVColorRange> formats[] = {
      {AV_PIX_FMT_YUVJ420P, AVCOL_RANGE_JPEG},
      {AV_PIX_FMT_YUVJ422P, AVCOL_RANGE_JPEG},
      {AV_PIX_FMT_YUVJ444P, AVCOL_RANGE_JPEG},
      {AV_PIX_FMT_YUV420P, AVCOL_RANGE_JPEG},
      {AV_PIX_FMT_YUV422P, AVCOL_RANGE_JPEG},
      {AV_PIX_FMT_YUV444P, AVCOL_RANGE_JPEG}};
  const std::pair<int, int> sizes[] = {{64, 48}, {65, 49}, {33, 17}};
  for (const auto& [format, range] : formats) {
    for (const auto& [width, height] : sizes) {
      SCOPED_TRACE(
          std::string(av_get_pix_fmt_name(format)) + " " +
          std::to_string(width) + "x" + std::to_string(height));
      const auto frame = make_jpeg_frame(format, range, width, height);
      const auto out = convert_to_rgb24(frame.get(), kNearest);
      const bool odd = (format != AV_PIX_FMT_YUVJ444P &&
                        format != AV_PIX_FMT_YUV444P && (width & 1)) ||
          ((format == AV_PIX_FMT_YUVJ420P || format == AV_PIX_FMT_YUV420P) &&
           (height & 1));
      EXPECT_TRUE(can_convert_to_rgb24(frame.get(), kNearest));
      ASSERT_NE(out, nullptr);
      EXPECT_EQ(out->format, AV_PIX_FMT_RGB24);
      EXPECT_EQ(out->pts, frame->pts);
      const auto hyp = get_rgb24_bytes(out.get());
      std::vector<uint8_t> packed(hyp.size());
      convert_to_rgb24(
          frame.get(), packed.data(), ptrdiff_t{3} * width, kNearest);
      EXPECT_EQ(packed, hyp);
      if (odd) {
        continue;
      }
      std::vector<AVFramePtr> frames;
      frames.push_back(make_jpeg_frame(format, range, width, height));
      const auto ref =
          filter(get_rgb24_filter_desc(format, width, height, range), frames);
      EXPECT_LE(max_diff(hyp, ref), 3);
      EXPECT_LT(mean_diff(hyp, ref), 1.0);
    }
  }
}

// The conversion of an 8-bit frame with the fixed-point formula of
// `YuvToRgbCoefficients`, one pixel at a time, as packed RGB24. Pixel (x, y)
// takes the chroma sample (x >> log2_chroma_w, y >> log2_chroma_h), so with
// an odd width or height, the last column or row takes the last chroma
// sample.
std::vector<uint8_t> nearest_chroma_reference(
    const AVFrame* f,
    const YuvToRgbCoefficients& c) {
  const auto* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(f->format));
  const auto mul = [](int32_t a, int32_t k) {
    return (a * k + (1 << 14)) >> 15;
  };
  const auto sat = [](int32_t v) {
    return static_cast<uint8_t>(std::clamp((v + 16) >> 5, 0, 255));
  };
  const auto sample = [&](int p, int x, int y) {
    return int32_t{f->data[p][y * f->linesize[p] + x]};
  };
  std::vector<uint8_t> ret;
  ret.reserve(static_cast<size_t>(3 * f->width * f->height));
  for (int y = 0; y < f->height; ++y) {
    for (int x = 0; x < f->width; ++x) {
      const int cx = x >> desc->log2_chroma_w;
      const int cy = y >> desc->log2_chroma_h;
      const int32_t yy = mul((sample(0, x, y) - c.y_offset) * 128, c.cy);
      const int32_t u = (sample(1, cx, cy) - c.c_offset) * 128;
      const int32_t v = (sample(2, cx, cy) - c.c_offset) * 128;
      ret.push_back(sat(yy + mul(v, c.crv)));
      ret.push_back(sat(yy + mul(u, c.cgu) + mul(v, c.cgv)));
      ret.push_back(sat(yy + mul(u, c.cbu)));
    }
  }
  return ret;
}

// The rows and columns `[0, height)` x `[0, width)` of packed RGB24 rows of
// `src_width` pixels.
std::vector<uint8_t> crop_rgb24(
    const std::vector<uint8_t>& rgb,
    int src_width,
    int width,
    int height) {
  std::vector<uint8_t> ret;
  for (int y = 0; y < height; ++y) {
    const auto row = rgb.begin() + ptrdiff_t{3} * src_width * y;
    ret.insert(ret.end(), row, row + ptrdiff_t{3} * width);
  }
  return ret;
}

constexpr std::pair<int, int> kOddSizes[] =
    {{1, 1}, {3, 3}, {499, 375}, {499, 376}, {500, 375}};

TEST(ConvertToRgb24Test, OddSizesTakeTheKernel) {
  // 8-bit 4:2:0 frames with an odd width, an odd height or both are
  // converted with the kernel, not the filter graph. The even part is the
  // same as the conversion of the even-size frame, and every pixel, the last
  // column and row included, takes the nearest chroma sample.
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Full), 8);
  for (const auto& [width, height] : kOddSizes) {
    SCOPED_TRACE(std::to_string(width) + "x" + std::to_string(height));
    const auto frame =
        make_jpeg_frame(AV_PIX_FMT_YUVJ420P, AVCOL_RANGE_JPEG, width, height);
    EXPECT_TRUE(can_convert_to_rgb24(frame.get(), kNearest));
    const auto out = convert_to_rgb24(frame.get(), kNearest);
    ASSERT_NE(out, nullptr);
    const auto hyp = get_rgb24_bytes(out.get());
    EXPECT_EQ(hyp, nearest_chroma_reference(frame.get(), c));
    std::vector<uint8_t> packed(hyp.size());
    convert_to_rgb24(
        frame.get(), packed.data(), ptrdiff_t{3} * width, kNearest);
    EXPECT_EQ(packed, hyp);

    const int even_width = width & ~1;
    const int even_height = height & ~1;
    if (even_width == 0 || even_height == 0) {
      continue;
    }
    AVFramePtr even{av_frame_clone(frame.get())};
    even->width = even_width;
    even->height = even_height;
    const auto even_out = convert_to_rgb24(even.get(), kNearest);
    ASSERT_NE(even_out, nullptr);
    EXPECT_EQ(
        crop_rgb24(hyp, width, even_width, even_height),
        get_rgb24_bytes(even_out.get()));
  }
}

TEST(DirectConverterTest, OddSizeVideoTakesTheKernel) {
  // The frames of an 8-bit 4:2:0 video with an odd size are converted
  // directly, on the worker or not, with the nearest chroma sample.
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Limited), 8);
  for (const auto& [width, height] : kOddSizes) {
    SCOPED_TRACE(std::to_string(width) + "x" + std::to_string(height));
    std::vector<AVFramePtr> frames;
    std::vector<uint8_t> expected;
    for (int i = 0; i < 2; ++i) {
      frames.push_back(
          make_jpeg_frame(AV_PIX_FMT_YUV420P, AVCOL_RANGE_MPEG, width, height));
      frames.back()->pts = i;
      const auto ref = nearest_chroma_reference(frames.back().get(), c);
      expected.insert(expected.end(), ref.begin(), ref.end());
    }
    const auto desc = get_rgb24_filter_desc(
        AV_PIX_FMT_YUV420P, width, height, AVCOL_RANGE_MPEG);
    for (const bool async : {false, true}) {
      auto converter = DirectConverter::create(desc, kNearest, async);
      ASSERT_NE(converter, nullptr);
      EXPECT_EQ(convert(*converter, frames), expected);
      EXPECT_EQ(converter->num_direct(), frames.size());
    }
  }
}

// The conversion of an 8-bit or 10-bit frame by the kernel with bilinear
// chroma at the given siting, and the given coefficients.
std::vector<uint8_t> bilinear_kernel(
    const AVFrame* f,
    YuvSubsampling subsampling,
    int bits,
    ChromaSiting h,
    ChromaSiting v,
    const YuvToRgbCoefficients& c) {
  std::vector<uint8_t> rgb(static_cast<size_t>(3 * f->width * f->height));
  const YuvPlanes planes{
      .data = {f->data[0], f->data[1], f->data[2]},
      .linesize = {f->linesize[0], f->linesize[1], f->linesize[2]},
      .width = f->width,
      .height = f->height,
      .subsampling = subsampling,
      .bits = bits,
      .chroma = ChromaUpsampling::Bilinear,
      .h_siting = h,
      .v_siting = v};
  yuv_to_rgb(planes, c, RgbOrder::RGB, rgb.data(), 3 * f->width, 0, f->height);
  return rgb;
}

TEST(ConvertToRgb24Test, BilinearJpegTakesTheJpegArithmetic) {
  // JPEG frames (8-bit full-range BT.601, center-sited) of even and odd sizes
  // are converted with bilinear chroma and the arithmetic of the reference JPEG
  // decoder.
  const auto c = make_jpeg_yuv_to_rgb_coefficients();
  for (const auto& [format, subsampling] :
       {std::pair{AV_PIX_FMT_YUVJ420P, YuvSubsampling::S420},
        std::pair{AV_PIX_FMT_YUVJ422P, YuvSubsampling::S422}}) {
    for (const auto& [width, height] : kOddSizes) {
      SCOPED_TRACE(
          std::string(av_get_pix_fmt_name(format)) + " " +
          std::to_string(width) + "x" + std::to_string(height));
      auto frame = make_jpeg_frame(format, AVCOL_RANGE_JPEG, width, height);
      frame->chroma_location = AVCHROMA_LOC_CENTER;
      EXPECT_TRUE(can_convert_to_rgb24(frame.get(), kBilinear));
      const auto out = convert_to_rgb24(frame.get(), kBilinear);
      ASSERT_NE(out, nullptr);
      const auto expected = bilinear_kernel(
          frame.get(),
          subsampling,
          8,
          ChromaSiting::Center,
          ChromaSiting::Center,
          c);
      EXPECT_EQ(get_rgb24_bytes(out.get()), expected);
      std::vector<uint8_t> packed(expected.size());
      convert_to_rgb24(
          frame.get(), packed.data(), ptrdiff_t{3} * width, kBilinear);
      EXPECT_EQ(packed, expected);
    }
  }
}

TEST(DirectConverterTest, BilinearFollowsTheChromaLocation) {
  // Limited-range 4:2:0 frames: the chroma is interpolated at the frame's
  // chroma location (unspecified: center), with the coefficients of the tags.
  // Frames whose chroma is at the bottom take the filter graph.
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), 8);
  constexpr auto center = ChromaSiting::Center;
  constexpr auto cosited = ChromaSiting::Cosited;
  const std::tuple<AVChromaLocation, ChromaSiting, ChromaSiting> cases[] = {
      {AVCHROMA_LOC_UNSPECIFIED, center, center},
      {AVCHROMA_LOC_CENTER, center, center},
      {AVCHROMA_LOC_LEFT, cosited, center},
      {AVCHROMA_LOC_TOPLEFT, cosited, cosited},
      {AVCHROMA_LOC_TOP, center, cosited}};
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  for (const auto& [location, h, v] : cases) {
    SCOPED_TRACE(av_chroma_location_name(location));
    std::vector<AVFramePtr> frames;
    std::vector<uint8_t> expected;
    for (int i = 0; i < 2; ++i) {
      frames.push_back(make_frame(i, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG));
      frames.back()->chroma_location = location;
      const auto ref = bilinear_kernel(
          frames.back().get(), YuvSubsampling::S420, 8, h, v, c);
      expected.insert(expected.end(), ref.begin(), ref.end());
    }
    for (const bool async : {false, true}) {
      auto converter = DirectConverter::create(desc, kBilinear, async);
      ASSERT_NE(converter, nullptr);
      EXPECT_EQ(convert(*converter, frames), expected);
      EXPECT_EQ(converter->num_direct(), frames.size());
    }
  }
  for (const auto location : {AVCHROMA_LOC_BOTTOMLEFT, AVCHROMA_LOC_BOTTOM}) {
    std::vector<AVFramePtr> frames;
    frames.push_back(make_frame(0, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG));
    frames.back()->chroma_location = location;
    auto converter = DirectConverter::create(desc, kBilinear);
    ASSERT_NE(converter, nullptr);
    EXPECT_EQ(convert(*converter, frames), filter(desc, frames));
    EXPECT_EQ(converter->num_direct(), 0);
  }
}

TEST(DirectConverterTest, BilinearTenBitTakesTheKernel) {
  // 10-bit frames, of odd chroma sizes too, are converted with bilinear chroma.
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT2020, ColorRange::Limited), 10);
  for (const auto& [format, subsampling] : k10BitFormats) {
    for (const auto& [width, height] : {std::pair{64, 48}, std::pair{65, 49}}) {
      SCOPED_TRACE(
          std::string(av_get_pix_fmt_name(format)) + " " +
          std::to_string(width) + "x" + std::to_string(height));
      const auto frames = make_10bit_frames(format, width, height);
      std::vector<uint8_t> expected;
      for (const auto& f : frames) {
        const auto ref = bilinear_kernel(
            f.get(),
            subsampling,
            10,
            ChromaSiting::Center,
            ChromaSiting::Center,
            c);
        expected.insert(expected.end(), ref.begin(), ref.end());
      }
      auto converter = DirectConverter::create(
          get_10bit_filter_desc(format, width, height),
          kBilinear,
          false,
          false,
          true);
      ASSERT_NE(converter, nullptr);
      EXPECT_EQ(convert(*converter, frames), expected);
      EXPECT_EQ(converter->num_direct(), frames.size());
    }
  }
}

TEST(ConvertToRgb24Test, OtherFramesAreNotConverted) {
  // The frames that `DirectConverter` passes to the filter graph: other
  // formats and matrices.
  auto frame = make_jpeg_frame(AV_PIX_FMT_YUVJ420P, AVCOL_RANGE_JPEG, 64, 48);
  frame->colorspace = AVCOL_SPC_FCC;
  EXPECT_EQ(convert_to_rgb24(frame.get(), kNearest), nullptr);
  AVFramePtr rgb{av_frame_alloc()};
  rgb->format = AV_PIX_FMT_RGB24;
  rgb->width = 64;
  rgb->height = 48;
  ASSERT_EQ(av_frame_get_buffer(rgb.get(), 0), 0);
  EXPECT_EQ(convert_to_rgb24(rgb.get(), kNearest), nullptr);
}

// A frame of a pixel format of the PNG decoder with random pixels, and with
// `PAL8`, a random palette (alpha included).
AVFramePtr make_png_frame(
    AVPixelFormat format,
    AVColorRange range,
    int width,
    int height) {
  AVFramePtr frame{av_frame_alloc()};
  frame->format = format;
  frame->width = width;
  frame->height = height;
  frame->pts = 7;
  frame->color_range = range;
  frame->sample_aspect_ratio = AVRational{1, 1};
  EXPECT_EQ(av_frame_get_buffer(frame.get(), 0), 0);
  std::mt19937 rng{static_cast<uint32_t>(format * 7919 + width * height)};
  const int row_size = av_image_get_linesize(format, width, 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < row_size; ++x) {
      frame->data[0][y * frame->linesize[0] + x] = static_cast<uint8_t>(rng());
    }
  }
  if (format == AV_PIX_FMT_PAL8) {
    for (int i = 0; i < 1024; ++i) {
      frame->data[1][i] = static_cast<uint8_t>(rng());
    }
  }
  return frame;
}

// The frame converted to RGB24 by the filter graph.
std::vector<uint8_t> filter_png_frame(AVFramePtr frame) {
  const auto desc = get_rgb24_filter_desc(
      static_cast<AVPixelFormat>(frame->format),
      frame->width,
      frame->height,
      frame->color_range);
  std::vector<AVFramePtr> frames;
  frames.push_back(std::move(frame));
  return filter(desc, frames);
}

// The PNG decoder's formats that are converted directly, and the color
// ranges that they are converted with.
const std::pair<AVPixelFormat, std::vector<AVColorRange>> kPngFormats[] = {
    {AV_PIX_FMT_RGBA,
     {AVCOL_RANGE_UNSPECIFIED, AVCOL_RANGE_JPEG, AVCOL_RANGE_MPEG}},
    {AV_PIX_FMT_PAL8,
     {AVCOL_RANGE_UNSPECIFIED, AVCOL_RANGE_JPEG, AVCOL_RANGE_MPEG}},
    {AV_PIX_FMT_GRAY8, {AVCOL_RANGE_UNSPECIFIED, AVCOL_RANGE_JPEG}},
    {AV_PIX_FMT_YA8, {AVCOL_RANGE_UNSPECIFIED, AVCOL_RANGE_JPEG}},
    {AV_PIX_FMT_GRAY16BE, {AVCOL_RANGE_UNSPECIFIED, AVCOL_RANGE_JPEG}}};

TEST(ConvertToRgb24Test, PngFormatsAreConverted) {
  for (const auto& [format, ranges] : kPngFormats) {
    for (const auto range : ranges) {
      SCOPED_TRACE(
          std::string(av_get_pix_fmt_name(format)) + " " +
          av_color_range_name(range));
      const auto frame = make_png_frame(format, range, 64, 48);
      EXPECT_TRUE(can_convert_to_rgb24(frame.get(), kNearest));
    }
  }
}

TEST(ConvertToRgb24Test, PngFormatsAreSameAsTheFilterGraph) {
  // The palette's alpha and the alpha channel are dropped, and gray is
  // replicated, as the filter graph (swscale) does. 16-bit gray is rounded
  // to 8 bits.
  const std::pair<int, int> sizes[] = {{1, 1}, {3, 3}, {64, 48}, {499, 375}};
  for (const auto& [format, ranges] : kPngFormats) {
    for (const auto range : ranges) {
      for (const auto& [width, height] : sizes) {
        SCOPED_TRACE(
            std::string(av_get_pix_fmt_name(format)) + " " +
            av_color_range_name(range) + " " + std::to_string(width) + "x" +
            std::to_string(height));
        auto frame = make_png_frame(format, range, width, height);
        const auto out = convert_to_rgb24(frame.get(), kNearest);
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(out->format, AV_PIX_FMT_RGB24);
        EXPECT_EQ(out->pts, frame->pts);
        const auto hyp = get_rgb24_bytes(out.get());
        std::vector<uint8_t> packed(hyp.size());
        convert_to_rgb24(
            frame.get(), packed.data(), ptrdiff_t{3} * width, kNearest);
        EXPECT_EQ(packed, hyp);
        EXPECT_EQ(hyp, filter_png_frame(std::move(frame)));
      }
    }
  }
}

TEST(ConvertToRgb24Test, Gray16EveryValueIsSameAsTheFilterGraph) {
  auto frame =
      make_png_frame(AV_PIX_FMT_GRAY16BE, AVCOL_RANGE_UNSPECIFIED, 256, 256);
  for (int y = 0; y < 256; ++y) {
    for (int x = 0; x < 256; ++x) {
      frame->data[0][y * frame->linesize[0] + 2 * x] = static_cast<uint8_t>(y);
      frame->data[0][y * frame->linesize[0] + 2 * x + 1] =
          static_cast<uint8_t>(x);
    }
  }
  const auto out = convert_to_rgb24(frame.get(), kNearest);
  ASSERT_NE(out, nullptr);
  EXPECT_EQ(get_rgb24_bytes(out.get()), filter_png_frame(std::move(frame)));
}

TEST(ConvertToRgb24Test, OtherPngFramesAreNotConverted) {
  // Limited-range gray, which the filter graph expands, and the formats that
  // the filter graph dithers or that are not converted directly.
  const std::pair<AVPixelFormat, AVColorRange> others[] = {
      {AV_PIX_FMT_GRAY8, AVCOL_RANGE_MPEG},
      {AV_PIX_FMT_YA8, AVCOL_RANGE_MPEG},
      {AV_PIX_FMT_GRAY16BE, AVCOL_RANGE_MPEG},
      {AV_PIX_FMT_RGB48BE, AVCOL_RANGE_UNSPECIFIED},
      {AV_PIX_FMT_RGBA64BE, AVCOL_RANGE_UNSPECIFIED},
      {AV_PIX_FMT_YA16BE, AVCOL_RANGE_UNSPECIFIED},
      {AV_PIX_FMT_MONOBLACK, AVCOL_RANGE_UNSPECIFIED}};
  for (const auto& [format, range] : others) {
    SCOPED_TRACE(
        std::string(av_get_pix_fmt_name(format)) + " " +
        av_color_range_name(range));
    const auto frame = make_png_frame(format, range, 64, 48);
    EXPECT_FALSE(can_convert_to_rgb24(frame.get(), kNearest));
    EXPECT_EQ(convert_to_rgb24(frame.get(), kNearest), nullptr);
  }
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
    EXPECT_EQ(
        DirectConverter::create(get_filter_desc(body), kNearest), nullptr);
  }
}

// The message of the `StorageTooSmallError` that `f` raises, or an empty
// string.
template <typename F>
std::string get_error(F&& f) {
  try {
    f();
  } catch (const StorageTooSmallError& e) {
    return e.what();
  }
  return {};
}

std::string too_small(size_t needed, size_t available) {
  return "storage is too small: the output needs " + std::to_string(needed) +
      " bytes, but storage has " + std::to_string(available) + " bytes";
}

TEST(DirectConverterTest, WritesIntoTheStorage) {
  // With a storage that holds the frames, the frames are converted straight
  // into it (synchronously or not), and the buffer is the same as without a
  // storage. A storage larger than the frames keeps its size.
  const auto frames = make_frames();
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  const size_t frame_bytes = 3 * kWidth * kHeight;
  const auto expected =
      convert(*DirectConverter::create(desc, kNearest), frames);
  for (const size_t extra : {size_t{0}, frame_bytes + 1}) {
    for (const bool async : {false, true}) {
      SCOPED_TRACE(std::to_string(extra) + (async ? " async" : " sync"));
      auto storage =
          std::make_shared<CPUStorage>(frames.size() * frame_bytes + extra);
      auto converter = DirectConverter::create(desc, kNearest, async);
      // A capacity smaller than the frames: the storage sets the capacity.
      VideoBufferWriter writer{2, storage};
      for (const auto& frame : frames) {
        converter->write(frame.get(), writer);
      }
      converter->flush(writer);
      const auto buf = writer.finish(Rational{1, 25});
      EXPECT_EQ(buf->storage, storage);
      EXPECT_EQ(buf->data(), storage->data());
      EXPECT_EQ(converter->num_direct(), frames.size());
      EXPECT_EQ(get_bytes(buf), expected);
    }
  }
}

TEST(DirectConverterTest, StorageTooSmall) {
  // The frames that do not fit in the storage are not written, and `finish`
  // raises an error with the bytes of the whole output and the bytes of the
  // storage. The frames that fit are in the storage, and nothing is written
  // past it.
  const auto frames = make_frames();
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  const size_t frame_bytes = 3 * kWidth * kHeight;
  const size_t needed = frames.size() * frame_bytes;
  const auto expected =
      convert(*DirectConverter::create(desc, kNearest), frames);
  for (const size_t fit : {frames.size() - 1, size_t{0}}) {
    SCOPED_TRACE(fit);
    const size_t size = fit ? fit * frame_bytes + frame_bytes / 2 : 100;
    // The storage, followed by guard bytes.
    auto storage = std::make_shared<CPUStorage>(size + 64);
    auto* data = static_cast<uint8_t*>(storage->data());
    std::fill(data, data + size + 64, uint8_t{0xA5});
    storage->size = size;
    for (const bool async : {false, true}) {
      auto converter = DirectConverter::create(desc, kNearest, async);
      VideoBufferWriter writer{frames.size(), storage};
      for (const auto& frame : frames) {
        converter->write(frame.get(), writer);
      }
      converter->flush(writer);
      EXPECT_EQ(
          get_error([&] { (void)writer.finish(Rational{1, 25}); }),
          too_small(needed, size));
      EXPECT_TRUE(std::equal(data, data + fit * frame_bytes, expected.begin()));
      EXPECT_TRUE(
          std::all_of(
              data + fit * frame_bytes, data + size + 64, [](uint8_t v) {
                return v == 0xA5;
              }));
    }
    storage->size = size + 64;
  }
}

TEST(DirectConverterTest, GrowingStorage) {
  // With `grow`, the frames past the storage go to a buffer of their own, and
  // `finish` copies the frames into the storage if they fit then (here, after
  // `move_tail` moves the extra frame out), and raises an error otherwise.
  const auto frames = make_frames();
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  const size_t frame_bytes = 3 * kWidth * kHeight;
  const auto expected =
      convert(*DirectConverter::create(desc, kNearest), frames);
  auto storage = std::make_shared<CPUStorage>(4 * frame_bytes);
  auto converter = DirectConverter::create(desc, kNearest);
  VideoBufferWriter writer{1, storage, /*grow=*/true};
  for (size_t k = 0; k < 5; ++k) {
    converter->write(frames[k].get(), writer);
  }
  VideoBufferWriter rest{1};
  writer.move_tail(4, rest);
  const auto buf = writer.finish(Rational{1, 25});
  EXPECT_EQ(buf->data(), storage->data());
  const auto bytes = get_bytes(buf);
  EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), expected.begin()));
  EXPECT_EQ(bytes.size(), 4 * frame_bytes);

  VideoBufferWriter over{1, storage, /*grow=*/true};
  for (const auto& frame : frames) {
    converter->write(frame.get(), over);
  }
  EXPECT_EQ(
      get_error([&] { (void)over.finish(Rational{1, 25}); }),
      too_small(frames.size() * frame_bytes, 4 * frame_bytes));
}

TEST(DirectConverterTest, SlotWriterStorage) {
  // The slot writer writes into the storage, and a storage that is too small
  // raises an error before a frame is written.
  const auto frames = make_frames();
  const auto desc = get_filter_desc("format=pix_fmts=rgb24");
  const size_t needed = frames.size() * 3 * kWidth * kHeight;
  auto storage = std::make_shared<CPUStorage>(needed);
  auto converter = DirectConverter::create(desc, kNearest);
  VideoSlotWriter writer{frames.size(), storage};
  for (size_t k = 0; k < frames.size(); ++k) {
    converter->write(frames[k].get(), writer, k);
  }
  const auto buf = writer.finish(Rational{1, 25});
  EXPECT_EQ(buf->data(), storage->data());
  EXPECT_EQ(
      get_bytes(buf),
      convert(*DirectConverter::create(desc, kNearest), frames));

  VideoSlotWriter small{
      frames.size(), std::make_shared<CPUStorage>(needed - 1)};
  EXPECT_EQ(
      get_error([&] { converter->write(frames[0].get(), small, 0); }),
      too_small(needed, needed - 1));
}

} // namespace
} // namespace spdl::core::detail
