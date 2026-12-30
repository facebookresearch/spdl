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
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stop_token>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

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
// The properties of a frame that its conversion depends on: the pixel
// format, the color tags, the chroma location, and whether the width and the
// height are odd.
using Kind = std::tuple<int, int, int, int, int>;

Kind get_kind(const AVFrame* f) {
  return {
      f->format,
      f->colorspace,
      f->color_range,
      f->chroma_location,
      (f->width & 1) | ((f->height & 1) << 1)};
}

// The direct conversion of one kind of frames.
struct Kernel {
  YuvSubsampling subsampling;
  int bits;
  bool full_range;
  ChromaUpsampling chroma;
  ChromaSiting h_siting;
  ChromaSiting v_siting;
  YuvToRgbCoefficients coefficients;
};

using Layout = std::tuple<YuvSubsampling, int, bool>;

// The planar 10-bit little-endian YUV layouts, which the HEVC, H.264, VP9 and
// AV1 decoders output.
std::optional<Layout> get_10bit_layout(AVPixelFormat format) {
  switch (format) {
    case AV_PIX_FMT_YUV420P10LE:
      return Layout{YuvSubsampling::S420, 10, false};
    case AV_PIX_FMT_YUV422P10LE:
      return Layout{YuvSubsampling::S422, 10, false};
    case AV_PIX_FMT_YUV444P10LE:
      return Layout{YuvSubsampling::S444, 10, false};
    default:
      return std::nullopt;
  }
}

// The planar 8-bit YUV layouts, the full-range "J" formats, and with
// `ten_bit`, the 10-bit layouts.
std::optional<Layout> get_layout(int format, bool ten_bit) {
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
      return ten_bit ? get_10bit_layout(static_cast<AVPixelFormat>(format))
                     : std::nullopt;
  }
}

// Whether a dimension that the chroma subsampling halves is odd. With such
// 10-bit frames, the filter graph's `swscale` scales the chroma to the luma
// size, which the bicubic chroma rows of the kernel do not do. (8-bit frames
// of any size take the nearest chroma sample, and bilinear chroma takes any
// size.)
bool has_odd_chroma_size(YuvSubsampling subsampling, const AVFrame* frame) {
  switch (subsampling) {
    case YuvSubsampling::S420:
      return (frame->width & 1) || (frame->height & 1);
    case YuvSubsampling::S422:
      return frame->width & 1;
    case YuvSubsampling::S444:
      return false;
  }
  return true;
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

// The siting of the columns and of the rows of a chroma location, as the
// filter graph's `scale` filter takes it (unspecified: center). The bottom
// locations are not supported.
std::optional<std::pair<ChromaSiting, ChromaSiting>> get_siting(
    AVChromaLocation location) {
  constexpr auto center = ChromaSiting::Center;
  constexpr auto cosited = ChromaSiting::Cosited;
  switch (location) {
    case AVCHROMA_LOC_UNSPECIFIED:
    case AVCHROMA_LOC_CENTER:
      return std::pair{center, center};
    case AVCHROMA_LOC_LEFT:
      return std::pair{cosited, center};
    case AVCHROMA_LOC_TOPLEFT:
      return std::pair{cosited, cosited};
    case AVCHROMA_LOC_TOP:
      return std::pair{center, cosited};
    default:
      return std::nullopt;
  }
}

// The kernel of a frame, if it can be converted directly. With
// `ChromaUpsamplingMode::Nearest`, the filter graph's `swscale` interpolates
// the chroma rows of 10-bit 4:2:0 frames, so the kernel does too (with 8-bit
// frames, it replicates them).
std::optional<Kernel>
make_kernel(const AVFrame* frame, bool ten_bit, ChromaUpsamplingMode mode) {
  const auto layout = get_layout(frame->format, ten_bit);
  const auto matrix = get_matrix(static_cast<AVColorSpace>(frame->colorspace));
  if (!layout || !matrix) {
    return std::nullopt;
  }
  const auto [subsampling, bits, j_format] = *layout;
  const bool bilinear = mode == ChromaUpsamplingMode::Bilinear;
  const auto siting =
      get_siting(static_cast<AVChromaLocation>(frame->chroma_location));
  if (bilinear && !siting) {
    return std::nullopt;
  }
  if (!bilinear && bits > 8 && has_odd_chroma_size(subsampling, frame)) {
    return std::nullopt;
  }
  const bool full = j_format || frame->color_range == AVCOL_RANGE_JPEG;
  const bool jpeg =
      bilinear && bits == 8 && full && *matrix == ColorMatrix::BT601;
  return Kernel{
      .subsampling = subsampling,
      .bits = bits,
      .full_range = full,
      .chroma = bilinear ? ChromaUpsampling::Bilinear
          : bits > 8     ? ChromaUpsampling::Bicubic
                         : ChromaUpsampling::Replicate,
      .h_siting = siting ? siting->first : ChromaSiting::Center,
      .v_siting = siting ? siting->second : ChromaSiting::Center,
      .coefficients = jpeg
          ? make_jpeg_yuv_to_rgb_coefficients()
          : make_yuv_to_rgb_coefficients(
                get_yuv_to_rgb(
                    *matrix, full ? ColorRange::Full : ColorRange::Limited),
                bits)};
}

YuvPlanes get_planes(const Kernel* k, const AVFrame* in) {
  return {
      .data = {in->data[0], in->data[1], in->data[2]},
      .linesize = {in->linesize[0], in->linesize[1], in->linesize[2]},
      .width = in->width,
      .height = in->height,
      .subsampling = k->subsampling,
      .bits = k->bits,
      .chroma = k->chroma,
      .h_siting = k->h_siting,
      .v_siting = k->v_siting};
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
  yuv_to_rgb(
      get_planes(k, in),
      k->coefficients,
      RgbOrder::RGB,
      data[0],
      linesize[0],
      0,
      height);
}
} // namespace

namespace {
// Converts one row of `width` pixels to RGB24. `palette` is the palette of
// `PAL8` frames.
using RowConverter = void (*)(
    const uint8_t* src,
    const uint8_t* palette,
    int width,
    uint8_t* dst);

void rgba_to_rgb24(
    const uint8_t* src,
    const uint8_t*,
    int width,
    uint8_t* dst) {
  for (int x = 0; x < width; ++x, src += 4, dst += 3) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
  }
}

// The palette entries are native-endian ARGB.
void pal8_to_rgb24(
    const uint8_t* src,
    const uint8_t* palette,
    int width,
    uint8_t* dst) {
  const auto* entries = reinterpret_cast<const uint32_t*>(palette);
  for (int x = 0; x < width; ++x, dst += 3) {
    const uint32_t p = entries[src[x]];
    dst[0] = static_cast<uint8_t>(p >> 16);
    dst[1] = static_cast<uint8_t>(p >> 8);
    dst[2] = static_cast<uint8_t>(p);
  }
}

template <int Step>
void gray8_to_rgb24(
    const uint8_t* src,
    const uint8_t*,
    int width,
    uint8_t* dst) {
  for (int x = 0; x < width; ++x, src += Step, dst += 3) {
    dst[0] = dst[1] = dst[2] = src[0];
  }
}

void gray16be_to_rgb24(
    const uint8_t* src,
    const uint8_t*,
    int width,
    uint8_t* dst) {
  for (int x = 0; x < width; ++x, src += 2, dst += 3) {
    const int v = (src[0] << 8) | src[1];
    dst[0] = dst[1] = dst[2] =
        static_cast<uint8_t>((std::min)((v + 128) >> 8, 255));
  }
}

// The row converter of the packed RGB and gray formats of the PNG decoder,
// which give the same output as the filter graph's `swscale`: it drops the
// alpha (of the pixels and of the palette), and replicates full-range gray.
// It rounds 16-bit gray to 8 bits. Limited-range gray, which `swscale`
// expands, takes the filter graph.
// NOLINTNEXTLINE(facebook-hte-NullableReturn): libspdl is built without folly
RowConverter get_row_converter(const AVFrame* frame) {
  const bool full_range = frame->color_range != AVCOL_RANGE_MPEG;
  switch (static_cast<AVPixelFormat>(frame->format)) {
    case AV_PIX_FMT_RGBA:
      return rgba_to_rgb24;
    case AV_PIX_FMT_PAL8:
      return pal8_to_rgb24;
    case AV_PIX_FMT_GRAY8:
      return full_range ? gray8_to_rgb24<1> : nullptr;
    case AV_PIX_FMT_YA8:
      return full_range ? gray8_to_rgb24<2> : nullptr;
    case AV_PIX_FMT_GRAY16BE:
      return full_range ? gray16be_to_rgb24 : nullptr;
    default:
      return nullptr;
  }
}
} // namespace

bool can_convert_to_rgb24(const AVFrame* frame, ChromaUpsamplingMode chroma) {
  return get_row_converter(frame) ||
      make_kernel(frame, is_10bit_conversion_enabled(), chroma).has_value();
}

void convert_to_rgb24(
    const AVFrame* frame,
    uint8_t* dst,
    ptrdiff_t linesize,
    ChromaUpsamplingMode chroma) {
  if (const auto convert_row = get_row_converter(frame)) {
    for (int y = 0; y < frame->height; ++y) {
      convert_row(
          frame->data[0] + ptrdiff_t{y} * frame->linesize[0],
          frame->data[1],
          frame->width,
          dst + y * linesize);
    }
    return;
  }
  const auto kernel = make_kernel(frame, is_10bit_conversion_enabled(), chroma);
  if (!kernel) {
    SPDL_FAIL_INTERNAL("The frame cannot be converted to RGB24 directly.");
  }
  yuv_to_rgb(
      get_planes(&*kernel, frame),
      kernel->coefficients,
      RgbOrder::RGB,
      dst,
      linesize,
      0,
      frame->height);
}

AVFramePtr convert_to_rgb24(const AVFrame* frame, ChromaUpsamplingMode chroma) {
  if (!can_convert_to_rgb24(frame, chroma)) {
    return nullptr;
  }
  AVFramePtr out{CHECK_AVALLOCATE(av_frame_alloc())};
  out->format = AV_PIX_FMT_RGB24;
  out->width = frame->width;
  out->height = frame->height;
  CHECK_AVERROR(
      av_frame_get_buffer(out.get(), 0), "Failed to allocate the RGB frame.")
  CHECK_AVERROR(
      av_frame_copy_props(out.get(), frame),
      "Failed to copy the frame properties.")
  out->colorspace = AVCOL_SPC_RGB;
  out->color_range = AVCOL_RANGE_JPEG;
  convert_to_rgb24(frame, out->data[0], out->linesize[0], chroma);
  return out;
}

namespace {
// Runs conversions on worker threads. It starts with one thread, and adds one
// (up to `max_threads`) each time a submission finds `kMaxPending`
// conversions not done, that is, when the conversions do not keep up with the
// caller. The threads convert different frames at the same time, so the
// conversions can finish out of order; `wait(n)` waits for the first `n`.
class Worker {
  struct Task {
    uint64_t index;
    AVFramePtr frame;
    const Kernel* kernel;
    uint8_t* dst;
    AVPixelFormat format;
    int align;
  };
  // Frames held for conversion at most; the caller waits beyond.
  static constexpr size_t kMaxPending = 8;

  std::mutex mutex_;
  std::condition_variable_any cv_;
  std::deque<Task> tasks_;
  size_t pending_ = 0;
  uint64_t submitted_ = 0;
  // The conversions before it are done.
  uint64_t completed_ = 0;
  // Whether each conversion from `completed_` on is done.
  std::deque<bool> done_;
  std::exception_ptr error_;
  size_t max_threads_;
  // Last, so that the threads are stopped and joined first. A stopped thread
  // returns when no task is left.
  std::vector<std::jthread> threads_;

  void add_thread() {
    threads_.emplace_back([this](std::stop_token stop) { run(stop); });
  }

  void run(const std::stop_token& stop) {
    std::unique_lock lock{mutex_};
    while (true) {
      cv_.wait(lock, stop, [&] { return !tasks_.empty(); });
      if (tasks_.empty()) {
        return;
      }
      auto task = std::move(tasks_.front());
      tasks_.pop_front();
      // After an error, the remaining conversions are skipped.
      const bool skip = error_ != nullptr;
      lock.unlock();
      try {
        if (!skip) {
          const auto* f = task.frame.get();
          convert(
              task.kernel,
              f,
              task.dst,
              task.format,
              f->width,
              f->height,
              task.align);
        }
      } catch (...) {
        lock.lock();
        error_ = std::current_exception();
        lock.unlock();
      }
      task.frame.reset();
      lock.lock();
      --pending_;
      done_[task.index - completed_] = true;
      while (!done_.empty() && done_.front()) {
        done_.pop_front();
        ++completed_;
      }
      cv_.notify_all();
    }
  }

 public:
  explicit Worker(size_t max_threads) : max_threads_{max_threads} {
    add_thread();
  }
  Worker(const Worker&) = delete;
  Worker& operator=(const Worker&) = delete;
  Worker(Worker&&) = delete;
  Worker& operator=(Worker&&) = delete;

  void submit(
      const AVFrame* frame,
      const Kernel* kernel,
      uint8_t* dst,
      AVPixelFormat format,
      int align) {
    AVFramePtr ref{CHECK_AVALLOCATE(av_frame_clone(frame))};
    std::unique_lock lock{mutex_};
    if (pending_ >= kMaxPending && threads_.size() < max_threads_) {
      add_thread();
    }
    cv_.wait(lock, [&] { return pending_ < kMaxPending; });
    tasks_.push_back(
        Task{submitted_, std::move(ref), kernel, dst, format, align});
    done_.push_back(false);
    ++pending_;
    ++submitted_;
    cv_.notify_all();
  }

  uint64_t submitted() {
    std::lock_guard lock{mutex_};
    return submitted_;
  }

  // The number of threads (for tests).
  size_t num_threads() {
    std::lock_guard lock{mutex_};
    return threads_.size();
  }

  // Wait until the first `n` conversions submitted are done.
  void wait(uint64_t n) {
    std::unique_lock lock{mutex_};
    cv_.wait(lock, [&] { return completed_ >= n; });
    // An error stays: the conversions after it were skipped.
    if (error_) {
      std::rethrow_exception(error_);
    }
  }

  void wait() {
    std::unique_lock lock{mutex_};
    cv_.wait(lock, [&] { return pending_ == 0; });
    if (error_) {
      std::rethrow_exception(error_);
    }
  }
};
} // namespace

struct DirectConverter::Impl {
  AVPixelFormat format;
  FilterGraphImpl graph;
  bool never_direct;
  bool ten_bit;
  ChromaUpsamplingMode chroma;
  // The kinds of frames converted directly, and those that take the filter
  // graph.
  std::map<Kind, Kernel> direct;
  std::set<Kind> filtered;
  size_t num_direct = 0;
  // Last, so that it is destroyed first: its queued conversions use the
  // kernels of `direct`.
  std::unique_ptr<Worker> worker;

  // Pass a frame through the filter graph.
  void filter(const AVFrame* frame, VideoBufferWriter& writer) {
    for (auto&& out : graph.filter(const_cast<AVFrame*>(frame))) {
      writer.write(out.get());
    }
  }

  // Convert a frame into `dst`, on the worker if any.
  void
  convert(const Kernel* kernel, const AVFrame* frame, uint8_t* dst, int align) {
    if (worker) {
      worker->submit(frame, kernel, dst, format, align);
    } else {
      detail::convert(
          kernel, frame, dst, format, frame->width, frame->height, align);
    }
    ++num_direct;
  }

  // The kernel of the frame's kind, or nullptr if it takes the filter graph.
  // NOLINTNEXTLINE(facebook-hte-NullableReturn): libspdl is built without folly
  const Kernel* get_kernel(const AVFrame* frame) {
    const auto kind = get_kind(frame);
    if (auto it = direct.find(kind); it != direct.end()) {
      return &it->second;
    }
    if (filtered.contains(kind)) {
      return nullptr;
    }
    auto kernel =
        never_direct ? std::nullopt : make_kernel(frame, ten_bit, chroma);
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
    ChromaUpsamplingMode chroma,
    bool async,
    bool never_direct,
    std::optional<bool> ten_bit,
    std::optional<int> max_threads) {
  if (!is_rgb24_conversion(filter_desc)) {
    return nullptr;
  }
  return std::unique_ptr<DirectConverter>{
      new DirectConverter{std::unique_ptr<Impl>{new Impl{
          .format = AV_PIX_FMT_RGB24,
          .graph = FilterGraphImpl{filter_desc},
          .never_direct = never_direct,
          .ten_bit = ten_bit.value_or(is_10bit_conversion_enabled()),
          .chroma = chroma,
          .direct = {},
          .filtered = {},
          .num_direct = 0,
          .worker = async
              ? std::make_unique<Worker>(static_cast<size_t>(
                    max_threads.value_or(get_max_conversion_threads())))
              : nullptr}}}};
}

void DirectConverter::write(const AVFrame* frame, VideoBufferWriter& writer) {
  if (writer.full()) {
    // The buffer moves: the conversions must finish first.
    wait();
  }
  if (const auto* kernel = impl_->get_kernel(frame)) {
    int align = 1;
    auto* dst = writer.next(
        impl_->format,
        frame->width,
        frame->height,
        frame->pts,
        frame->metadata,
        align);
    if (dst) {
      impl_->convert(kernel, frame, dst, align);
    }
  } else {
    impl_->filter(frame, writer);
  }
}

void DirectConverter::write(
    const AVFrame* frame,
    VideoSlotWriter& writer,
    size_t k) {
  if (const auto* kernel = impl_->get_kernel(frame)) {
    int align = 1;
    auto* dst = writer.slot(
        k,
        impl_->format,
        frame->width,
        frame->height,
        frame->pts,
        frame->metadata,
        align);
    impl_->convert(kernel, frame, dst, align);
    return;
  }
  std::vector<AVFramePtr> outs;
  for (auto&& out : impl_->graph.filter(const_cast<AVFrame*>(frame))) {
    outs.push_back(std::move(out));
  }
  if (outs.size() != 1) {
    SPDL_FAIL_INTERNAL(
        detail::format(
            "The pixel format conversion output {} frames.", outs.size()));
  }
  writer.write(k, outs[0].get());
}

void DirectConverter::flush(VideoBufferWriter& writer) {
  wait();
  impl_->filter(nullptr, writer);
}

void DirectConverter::wait() {
  if (impl_->worker) {
    impl_->worker->wait();
  }
}

uint64_t DirectConverter::mark() {
  return impl_->worker ? impl_->worker->submitted() : 0;
}

void DirectConverter::wait(uint64_t mark) {
  if (impl_->worker) {
    impl_->worker->wait(mark);
  }
}

size_t DirectConverter::num_direct() const {
  return impl_->num_direct;
}

size_t DirectConverter::num_threads() const {
  return impl_->worker ? impl_->worker->num_threads() : 0;
}

} // namespace spdl::core::detail
