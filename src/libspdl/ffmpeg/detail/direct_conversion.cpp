/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/direct_conversion.h"

#include "libspdl/core/color.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/yuv_to_rgb.h"
#include "libspdl/ffmpeg/detail/conversion.h"
#include "libspdl/ffmpeg/detail/filter_graph.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}

namespace spdl::core::detail {

namespace {
// The output format of `buffer=...,format=pix_fmts=X,buffersink`.
std::optional<AVPixelFormat> get_output_format(const std::string& desc) {
  constexpr std::string_view source = "buffer=";
  constexpr std::string_view format = "format=pix_fmts=";
  constexpr std::string_view sink = "buffersink";
  const auto first = desc.find(',');
  const auto last = desc.rfind(',');
  if (first == std::string::npos || first == last ||
      !std::string_view{desc}.starts_with(source) ||
      std::string_view{desc}.substr(last + 1) != sink) {
    return std::nullopt;
  }
  const auto body = std::string_view{desc}.substr(first + 1, last - first - 1);
  if (!body.starts_with(format) || body.size() == format.size()) {
    return std::nullopt;
  }
  const std::string name{body.substr(format.size())};
  if (!std::all_of(name.begin(), name.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
      })) {
    return std::nullopt;
  }
  const auto fmt = av_get_pix_fmt(name.c_str());
  if (fmt == AV_PIX_FMT_NONE) {
    return std::nullopt;
  }
  return fmt;
}

} // namespace

bool is_pixel_format_conversion(const std::string& filter_desc) {
  return get_output_format(filter_desc).has_value();
}

bool is_rgb24_conversion(const std::string& filter_desc) {
  return get_output_format(filter_desc) == AV_PIX_FMT_RGB24;
}

namespace {
// The properties of a frame that its conversion depends on.
using Kind = std::tuple<int, int, int>;

Kind get_kind(const AVFrame* f) {
  return {f->format, f->colorspace, f->color_range};
}

// The direct conversion of one kind of frames.
struct Kernel {
  YuvSubsampling subsampling;
  int bits;
  bool full_range;
  YuvToRgbCoefficients coefficients;
};

// The planar 8-bit YUV layouts, and the full-range "J" formats. 10-bit frames
// take the filter graph: its swscale interpolates their chroma, and the
// kernel replicates it, so the output would change at chroma edges.
std::optional<std::tuple<YuvSubsampling, int, bool>> get_layout(int format) {
  switch (static_cast<AVPixelFormat>(format)) {
    case AV_PIX_FMT_YUV420P:
      return std::tuple{YuvSubsampling::S420, 8, false};
    case AV_PIX_FMT_YUVJ420P:
      return std::tuple{YuvSubsampling::S420, 8, true};
    case AV_PIX_FMT_YUV422P:
      return std::tuple{YuvSubsampling::S422, 8, false};
    case AV_PIX_FMT_YUVJ422P:
      return std::tuple{YuvSubsampling::S422, 8, true};
    case AV_PIX_FMT_YUV444P:
      return std::tuple{YuvSubsampling::S444, 8, false};
    case AV_PIX_FMT_YUVJ444P:
      return std::tuple{YuvSubsampling::S444, 8, true};
    default:
      return std::nullopt;
  }
}

// The color matrix of the frame's tag, as the filter graph's `scale` filter
// takes it: unspecified is BT.601. Others (e.g. FCC, SMPTE 240M, YCgCo) take
// the filter graph.
std::optional<ColorMatrix> get_matrix(AVColorSpace colorspace) {
  switch (colorspace) {
    case AVCOL_SPC_BT709:
      return ColorMatrix::BT709;
    case AVCOL_SPC_UNSPECIFIED:
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
      return ColorMatrix::BT601;
    case AVCOL_SPC_BT2020_NCL:
      return ColorMatrix::BT2020;
    default:
      return std::nullopt;
  }
}

std::optional<Kernel> make_kernel(const AVFrame* frame) {
  const auto layout = get_layout(frame->format);
  const auto matrix = get_matrix(static_cast<AVColorSpace>(frame->colorspace));
  if (!layout || !matrix) {
    return std::nullopt;
  }
  const auto [subsampling, bits, j_format] = *layout;
  const bool full = j_format || frame->color_range == AVCOL_RANGE_JPEG;
  return Kernel{
      .subsampling = subsampling,
      .bits = bits,
      .full_range = full,
      .coefficients = make_yuv_to_rgb_coefficients(
          get_yuv_to_rgb(
              *matrix, full ? ColorRange::Full : ColorRange::Limited),
          bits)};
}

void convert(
    const Kernel* k,
    const AVFrame* in,
    uint8_t* dst,
    AVPixelFormat format,
    int width,
    int height,
    int align) {
  uint8_t* data[4] = {};
  int linesize[4] = {};
  CHECK_AVERROR(
      av_image_fill_arrays(data, linesize, dst, format, width, height, align),
      "Failed to set up the output frame.")
  const YuvPlanes planes{
      .data = {in->data[0], in->data[1], in->data[2]},
      .linesize = {in->linesize[0], in->linesize[1], in->linesize[2]},
      .width = width,
      .height = height,
      .subsampling = k->subsampling,
      .bits = k->bits};
  yuv_to_rgb(
      planes, k->coefficients, RgbOrder::RGB, data[0], linesize[0], 0, height);
}
} // namespace

struct DirectConverter::Impl {
  AVPixelFormat format;
  FilterGraphImpl graph;
  bool never_direct;
  // The kinds of frames converted directly, and those that take the filter
  // graph.
  std::map<Kind, Kernel> direct;
  std::set<Kind> filtered;
  size_t num_direct = 0;

  // Pass a frame through the filter graph.
  void filter(const AVFrame* frame, VideoBufferWriter& writer) {
    for (auto&& out : graph.filter(const_cast<AVFrame*>(frame))) {
      writer.write(out.get());
    }
  }

  // The kernel of the frame's kind, or nullptr if it takes the filter graph.
  const Kernel* get_kernel(const AVFrame* frame) {
    const auto kind = get_kind(frame);
    if (auto it = direct.find(kind); it != direct.end()) {
      return &it->second;
    }
    if (filtered.contains(kind)) {
      return nullptr;
    }
    auto kernel = never_direct ? std::nullopt : make_kernel(frame);
    if (!kernel) {
      filtered.insert(kind);
      return nullptr;
    }
    return &direct.emplace(kind, *kernel).first->second;
  }
};

DirectConverter::DirectConverter(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DirectConverter::~DirectConverter() = default;

std::unique_ptr<DirectConverter> DirectConverter::create(
    const std::string& filter_desc,
    bool never_direct) {
  if (!is_rgb24_conversion(filter_desc)) {
    return nullptr;
  }
  return std::unique_ptr<DirectConverter>{
      new DirectConverter{std::unique_ptr<Impl>{new Impl{
          .format = AV_PIX_FMT_RGB24,
          .graph = FilterGraphImpl{filter_desc},
          .never_direct = never_direct,
          .direct = {},
          .filtered = {},
          .num_direct = 0}}}};
}

void DirectConverter::write(const AVFrame* frame, VideoBufferWriter& writer) {
  if (const auto* kernel = impl_->get_kernel(frame)) {
    int align = 1;
    auto* dst = writer.next(
        impl_->format,
        frame->width,
        frame->height,
        frame->pts,
        frame->metadata,
        align);
    convert(
        kernel, frame, dst, impl_->format, frame->width, frame->height, align);
    ++impl_->num_direct;
  } else {
    impl_->filter(frame, writer);
  }
}

void DirectConverter::flush(VideoBufferWriter& writer) {
  impl_->filter(nullptr, writer);
}

size_t DirectConverter::num_direct() const {
  return impl_->num_direct;
}

} // namespace spdl::core::detail
