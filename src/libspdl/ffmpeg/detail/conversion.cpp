/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/conversion.h>

#include "libspdl/ffmpeg/detail/conversion.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <algorithm>
#include <cassert>
#include <cstring>

extern "C" {
#include <libavutil/dict.h>
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
#include <libavutil/samplefmt.h>
}

namespace spdl::core {

namespace {
// The metadata of each item of the batch.
template <MediaType media>
void set_metadata(
    CPUBuffer& buf,
    const std::vector<const Frames<media>*>& batch) {
  buf.metadata.reserve(batch.size());
  for (const auto* frames : batch) {
    buf.metadata.push_back(frames->get_frames_metadata());
  }
  buf.batch_metadata = true;
}
} // namespace
////////////////////////////////////////////////////////////////////////////////
// Frame to buffer - Audio
////////////////////////////////////////////////////////////////////////////////
namespace {
template <size_t depth, ElemClass type, bool is_planar>
CPUBufferPtr convert_frames(
    const std::vector<const AudioFrames*>& batch,
    std::shared_ptr<CPUStorage> storage) {
  size_t num_frames = batch.at(0)->get_num_frames();
  size_t num_channels = GET_NUM_CHANNELS(batch.at(0)->get_frames().at(0));

  if constexpr (is_planar) {
    auto buf = cpu_buffer(
        {batch.size(), num_channels, num_frames},
        type,
        depth,
        std::move(storage));
    uint8_t* dst = static_cast<uint8_t*>(buf->data());
    for (auto frames_ptr : batch) {
      for (int i = 0; i < static_cast<int>(num_channels); ++i) {
        for (const auto frame : frames_ptr->get_frames()) {
          int plane_size = depth * frame->nb_samples;
          memcpy(dst, frame->extended_data[i], plane_size);
          dst += plane_size;
        }
      }
    }
    set_metadata(*buf, batch);
    return buf;
  } else {
    auto buf = cpu_buffer(
        {batch.size(), num_frames, num_channels},
        type,
        depth,
        std::move(storage));
    uint8_t* dst = static_cast<uint8_t*>(buf->data());
    for (auto frames_ptr : batch) {
      for (const auto frame : frames_ptr->get_frames()) {
        int plane_size =
            static_cast<int>(depth * frame->nb_samples * num_channels);
        memcpy(dst, frame->extended_data[0], plane_size);
        dst += plane_size;
      }
    }
    set_metadata(*buf, batch);
    return buf;
  }
}
} // namespace

template <>
CPUBufferPtr convert_frames(
    const std::vector<const AudioFrames*>& batch,
    std::shared_ptr<CPUStorage> storage) {
  if (batch.empty()) {
    SPDL_FAIL("No frame to convert to buffer.");
  }
  auto frames_ptr0 = batch.at(0);
  auto num_frames0 = frames_ptr0->get_num_frames();
  if (num_frames0 == 0) {
    SPDL_FAIL("No frame to convert to buffer.");
  }
  auto frames0 = frames_ptr0->get_frames();
  auto num_channels0 = GET_NUM_CHANNELS(frames0.at(0));
  auto sample_fmt0 = static_cast<AVSampleFormat>(frames0.at(0)->format);
  for (auto& frames_ptr : batch) {
    auto num_frames = frames_ptr->get_num_frames();
    if (num_frames == 0) {
      SPDL_FAIL("No frame to convert to buffer.");
    }
    const auto& frames = frames_ptr->get_frames();
    auto sample_fmt = static_cast<AVSampleFormat>(frames.at(0)->format);
    auto num_channels = GET_NUM_CHANNELS(frames.at(0));
    if (num_frames == 0) {
      SPDL_FAIL("No frame to convert to buffer.");
    }
    if (num_frames != num_frames0) {
      SPDL_FAIL(
          detail::format(
              "Inconsistent number of frames: {} vs {}",
              num_frames0,
              num_frames));
    }
    if (sample_fmt0 != sample_fmt) {
      SPDL_FAIL(
          detail::format(
              "Inconsistent sample format: {} vs {}",
              av_get_sample_fmt_name(sample_fmt0),
              av_get_sample_fmt_name(sample_fmt)));
    }
    if (num_channels0 != num_channels) {
      SPDL_FAIL(
          detail::format(
              "Inconsistent number of channels: {} vs {}",
              num_channels0,
              num_channels));
    }
  }
  switch (sample_fmt0) {
    case AV_SAMPLE_FMT_U8:
      return convert_frames<1, ElemClass::UInt, false>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_U8P:
      return convert_frames<1, ElemClass::UInt, true>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_S16:
      return convert_frames<2, ElemClass::Int, false>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_S16P:
      return convert_frames<2, ElemClass::Int, true>(batch, std::move(storage));
    case AV_SAMPLE_FMT_S32:
      return convert_frames<4, ElemClass::Int, false>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_S32P:
      return convert_frames<4, ElemClass::Int, true>(batch, std::move(storage));
    case AV_SAMPLE_FMT_FLT:
      return convert_frames<4, ElemClass::Float, false>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_FLTP:
      return convert_frames<4, ElemClass::Float, true>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_S64:
      return convert_frames<8, ElemClass::Int, false>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_S64P:
      return convert_frames<8, ElemClass::Int, true>(batch, std::move(storage));
    case AV_SAMPLE_FMT_DBL:
      return convert_frames<8, ElemClass::Float, false>(
          batch, std::move(storage));
    case AV_SAMPLE_FMT_DBLP:
      return convert_frames<8, ElemClass::Float, true>(
          batch, std::move(storage));
    default:
      SPDL_FAIL_INTERNAL(
          detail::format(
              "Unexpected sample format: {}",
              av_get_sample_fmt_name(sample_fmt0)));
  }
}

////////////////////////////////////////////////////////////////////////////////
// Frame to buffer - Image / Video
////////////////////////////////////////////////////////////////////////////////
namespace {
// The shape of one video frame in the buffer, and the size of its elements.
struct FrameLayout {
  std::vector<size_t> shape;
  int depth = 1;

  size_t bytes() const {
    size_t ret = static_cast<size_t>(depth);
    for (const auto s : shape) {
      ret *= s;
    }
    return ret;
  }
};

FrameLayout get_frame_layout(AVPixelFormat pix_fmt, size_t w, size_t h) {
  switch (pix_fmt) {
    case AV_PIX_FMT_GRAY8:
    case AV_PIX_FMT_RGBA:
    case AV_PIX_FMT_RGB24: {
      const int num_channels = av_pix_fmt_desc_get(pix_fmt)->nb_components;
      assert(num_channels > 0);
      return {.shape = {h, w, static_cast<size_t>(num_channels)}};
    }
    case AV_PIX_FMT_GRAY16BE:
    case AV_PIX_FMT_GRAY16LE:
    case AV_PIX_FMT_YUVJ444P:
    case AV_PIX_FMT_YUV444P: {
      const int num_planes = av_pix_fmt_count_planes(pix_fmt);
      if (num_planes <= 0) {
        SPDL_FAIL("Failed to fetch the number of planes.");
      }
      const bool gray16 =
          pix_fmt == AV_PIX_FMT_GRAY16BE || pix_fmt == AV_PIX_FMT_GRAY16LE;
      return {
          .shape = {static_cast<size_t>(num_planes), h, w},
          .depth = gray16 ? 2 : 1};
    }
    case AV_PIX_FMT_YUVJ420P:
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_NV12:
    case AV_PIX_FMT_YUVJ422P:
    case AV_PIX_FMT_YUV422P: {
      // The planes one after another, in rows of the image width. With an odd
      // chroma width, zeros fill the last row.
      const int size = av_image_get_buffer_size(
          pix_fmt, static_cast<int>(w), static_cast<int>(h), 1);
      CHECK_AVERROR_NUM(size, "Failed to compute the image size.")
      return {.shape = {1, (static_cast<size_t>(size) + w - 1) / w, w}};
    }
    default:
      SPDL_FAIL(
          detail::format(
              "Unsupported pixel format: {}", av_get_pix_fmt_name(pix_fmt)));
  }
}

FrameLayout get_frame_layout(const AVFrame* frame) {
  return get_frame_layout(
      static_cast<AVPixelFormat>(frame->format),
      static_cast<size_t>(frame->width),
      static_cast<size_t>(frame->height));
}

void copy_frame(const AVFrame* f, uint8_t* dst, const FrameLayout& layout) {
  const auto size = layout.bytes();
  const int copied = av_image_copy_to_buffer(
      dst,
      static_cast<int>(size),
      f->data,
      f->linesize,
      static_cast<AVPixelFormat>(f->format),
      f->width,
      f->height,
      layout.depth);
  CHECK_AVERROR_NUM(copied, "Failed to copy image data.")
  std::memset(dst + copied, 0, size - static_cast<size_t>(copied));
}

template <MediaType media>
CPUBufferPtr convert_video(
    const std::vector<const Frames<media>*>& batch,
    std::shared_ptr<CPUStorage> storage) {
  const auto& ref_frames = batch.at(0)->get_frames();
  const auto layout = get_frame_layout(ref_frames.at(0));
  std::vector<size_t> shape{batch.size(), ref_frames.size()};
  shape.insert(shape.end(), layout.shape.begin(), layout.shape.end());
  auto buf =
      cpu_buffer(shape, ElemClass::UInt, layout.depth, std::move(storage));
  auto* dst = static_cast<uint8_t*>(buf->data());
  for (const auto* frames : batch) {
    for (const auto* f : frames->get_frames()) {
      copy_frame(f, dst, layout);
      dst += layout.bytes();
    }
  }
  return buf;
}
} // namespace

namespace {
template <MediaType media>
void check_frame_consistency(const Frames<media>* frames_ptr)
  requires VisualMedia<media>
{
  auto numel = frames_ptr->get_num_frames();
  if (numel == 0) {
    SPDL_FAIL("No frame to convert to buffer.");
  }
  if constexpr (media == MediaType::Image) {
    if (numel != 1) {
      SPDL_FAIL_INTERNAL(
          detail::format(
              "There must be exactly one frame to convert to buffer. Found: {}",
              numel));
    }
  }
  auto frames = frames_ptr->get_frames();
  auto pix_fmt = static_cast<AVPixelFormat>(frames[0]->format);
  if (pix_fmt == AV_PIX_FMT_CUDA) {
    SPDL_FAIL_INTERNAL("FFmpeg-native CUDA frames are not supported.");
  }

  int height = frames[0]->height, width = frames[0]->width;
  for (auto* f : frames) {
    if (f->height != height || f->width != width) {
      SPDL_FAIL(
          detail::format(
              "Cannot convert the frames as the frames do not have the same size. "
              "Reference WxH = {}x{}, found {}x{}.",
              height,
              width,
              f->height,
              f->width));
    }
    if (static_cast<AVPixelFormat>(f->format) != pix_fmt) {
      SPDL_FAIL(
          detail::format(
              "Cannot convert the frames as the frames do not have the same pixel format."));
    }
  }
}

template <MediaType media>
void check_batch_frame_consistency(
    const std::vector<const Frames<media>*>& batch) {
  if (batch.empty()) {
    SPDL_FAIL("No frame to convert to buffer.");
  }
  auto& frames0 = batch.at(0)->get_frames();
  auto w = frames0.at(0)->width, h = frames0.at(0)->height;
  auto num_frames = frames0.size();

  auto pix_fmt0 = static_cast<AVPixelFormat>(frames0.at(0)->format);
  for (auto& frames_ptr : batch) {
    check_frame_consistency(frames_ptr);
    auto frames = frames_ptr->get_frames();
    auto pix_fmt = static_cast<AVPixelFormat>(frames.at(0)->format);
    if (pix_fmt != pix_fmt0) {
      SPDL_FAIL(
          detail::format(
              "The input video frames must have the same pixel format. Expected {}, but found {}",
              av_get_pix_fmt_name(pix_fmt0),
              av_get_pix_fmt_name(pix_fmt)));
    }
    if (frames.size() != num_frames) {
      SPDL_FAIL(
          detail::format(
              "The number of frames must be the same. Expected {}, but found {}",
              num_frames,
              frames.size()));
    }
    for (auto& frame : frames) {
      if (frame->width != w || frame->height != h) {
        SPDL_FAIL(
            detail::format(
                "The input video frames must be the same size. Expected {}x{}, but found {}x{}",
                w,
                h,
                frame->width,
                frame->height));
      }
    }
  }
}
} // namespace

// Note:
//
// YUV is a limited range (16 - 235), while YUVJ is a full range. (0-255).
//
// YUVJ == YUV + AVCOL_RANGE_JPEG
//
// AVCOL_RANGE_JPEG has slight different value range for Chroma.
// (1 - 255 instead of 0 - 255)
// https://ffmpeg.org/doxygen/5.1/pixfmt_8h.html#a3da0bf691418bc22c4bcbe6583ad589a
//
// FFmpeg emits a warning like
// `deprecated pixel format used, make sure you did set range correctly`
//
// See also: https://superuser.com/a/1273941
//
// It might be more appropriate to convert the limited range to the full range
// for YUV, but for now, it copies data as-is for both YUV and YUVJ.
template <MediaType media>
CPUBufferPtr convert_frames(
    const std::vector<const Frames<media>*>& batch,
    std::shared_ptr<CPUStorage> storage) {
  TRACE_EVENT("decoding", "core::convert_frames");
  check_batch_frame_consistency(batch);

  auto ret = convert_video(batch, std::move(storage));

  if constexpr (media == MediaType::Image) {
    // Remove the 2nd num_frame dimension (which is 1).
    // BNCHW -> BCHW.
    ret->shape.erase(std::next(ret->shape.begin()));
  }
  set_metadata(*ret, batch);
  return ret;
}

template CPUBufferPtr convert_frames(
    const std::vector<const ImageFrames*>& batch,
    std::shared_ptr<CPUStorage> storage);

template CPUBufferPtr convert_frames(
    const std::vector<const VideoFrames*>& batch,
    std::shared_ptr<CPUStorage> storage);

namespace detail {
////////////////////////////////////////////////////////////////////////////////
// Frames to buffer, as they are decoded
////////////////////////////////////////////////////////////////////////////////
namespace {
// The tags of a frame, as `Frames::get_frames_metadata` copies them.
std::vector<std::pair<std::string, std::string>> get_tags(
    const AVDictionary* metadata) {
  std::vector<std::pair<std::string, std::string>> ret;
  if (av_dict_count(metadata) > 0) {
    for (const AVDictionaryEntry* tag =
             av_dict_get(metadata, "", nullptr, AV_DICT_IGNORE_SUFFIX);
         tag != nullptr;
         tag = av_dict_get(metadata, "", tag, AV_DICT_IGNORE_SUFFIX)) {
      ret.emplace_back(tag->key, tag->value);
    }
  }
  return ret;
}
} // namespace

VideoBufferWriter::VideoBufferWriter(
    size_t capacity,
    std::shared_ptr<CPUStorage> storage,
    bool grow)
    : capacity_((std::max)(capacity, size_t{1})),
      storage_(std::move(storage)),
      grow_(grow) {}

void VideoBufferWriter::init(
    int format,
    int width,
    int height,
    const AVDictionary* metadata) {
  if (static_cast<AVPixelFormat>(format) == AV_PIX_FMT_CUDA) {
    SPDL_FAIL_INTERNAL("FFmpeg-native CUDA frames are not supported.");
  }
  const auto layout = get_frame_layout(
      static_cast<AVPixelFormat>(format),
      static_cast<size_t>(width),
      static_cast<size_t>(height));
  frame_bytes_ = layout.bytes();
  pts_.reserve(capacity_);
  // The frames that the storage holds. Without `grow_`, the frames after them
  // are only counted (see `next`), even with a storage smaller than one frame.
  const size_t in_storage = storage_ ? storage_->size / frame_bytes_ : 0;
  if (in_storage || (storage_ && !grow_)) {
    capacity_ = in_storage;
  }
  std::vector<size_t> shape{1, capacity_};
  shape.insert(shape.end(), layout.shape.begin(), layout.shape.end());
  buf_ = cpu_buffer(
      shape, ElemClass::UInt, layout.depth, in_storage ? storage_ : nullptr);
  align_ = layout.depth;
  format_ = format;
  width_ = width;
  height_ = height;
  tags_ = get_tags(metadata);
}

// The same errors as `convert_frames`.
void VideoBufferWriter::check(int format, int width, int height) const {
  if (height != height_ || width != width_) {
    SPDL_FAIL(
        detail::format(
            "Cannot convert the frames as the frames do not have the same size. "
            "Reference WxH = {}x{}, found {}x{}.",
            height_,
            width_,
            height,
            width));
  }
  if (format != format_) {
    SPDL_FAIL(
        "Cannot convert the frames as the frames do not have the same pixel format.");
  }
}

void VideoBufferWriter::resize(
    size_t capacity,
    std::shared_ptr<CPUStorage> storage) {
  capacity_ = capacity;
  auto shape = buf_->shape;
  shape[1] = capacity_;
  auto buf =
      cpu_buffer(shape, buf_->elem_class, buf_->depth, std::move(storage));
  std::memcpy(buf->data(), buf_->data(), num_frames_ * frame_bytes_);
  buf_ = std::move(buf);
}

uint8_t* VideoBufferWriter::next(
    int format,
    int width,
    int height,
    int64_t pts,
    const AVDictionary* metadata,
    int& align) {
  if (!buf_) {
    init(format, width, height, metadata);
  } else {
    check(format, width, height);
  }
  if (num_frames_ == capacity_) {
    if (storage_ && !grow_) {
      // The frame does not fit in the storage: count it, so that `finish`
      // reports the size of the whole output, and write nothing.
      ++num_overflow_;
      return nullptr;
    }
    resize(2 * capacity_);
  }
  pts_.push_back(pts);
  align = align_;
  return static_cast<uint8_t*>(buf_->data()) + num_frames_++ * frame_bytes_;
}

void VideoBufferWriter::write(const AVFrame* frame) {
  int align = 1;
  auto* dst = next(
      frame->format,
      frame->width,
      frame->height,
      frame->pts,
      frame->metadata,
      align);
  if (dst) {
    copy_frame(frame, dst, get_frame_layout(frame));
  }
}

size_t VideoBufferWriter::num_frames() const {
  return num_frames_;
}

bool VideoBufferWriter::full() const {
  return buf_ && num_frames_ == capacity_;
}

void VideoBufferWriter::move_tail(size_t n, VideoBufferWriter& other) {
  for (size_t k = n; k < num_frames_; ++k) {
    int align = 1;
    auto* dst = other.next(format_, width_, height_, pts_[k], nullptr, align);
    if (!dst) {
      continue;
    }
    std::memcpy(
        dst,
        static_cast<const uint8_t*>(buf_->data()) + k * frame_bytes_,
        frame_bytes_);
  }
  other.tags_ = tags_;
  num_frames_ = (std::min)(n, num_frames_);
  pts_.resize(num_frames_);
}

CPUBufferPtr VideoBufferWriter::finish(Rational time_base) {
  if (num_overflow_) {
    throw StorageTooSmallError(
        (num_frames_ + num_overflow_) * frame_bytes_, storage_->size);
  }
  if (!num_frames_) {
    SPDL_FAIL("No frame to convert to buffer.");
  }
  if (storage_) {
    // With `grow_`, the frames did not fit in the storage while they were
    // written (e.g. a chunk with extra frames, which `move_tail` moved out).
    if (buf_->storage != storage_) {
      resize(num_frames_, storage_);
    }
  } else if (2 * num_frames_ <= capacity_) {
    // Fewer frames than expected (e.g. a filter that drops frames): do not
    // keep the unused memory.
    resize(num_frames_);
  }
  auto ret = std::move(buf_);
  // Trim the batch dimension, as `convert_frames` of one `Frames` does.
  ret->shape.erase(ret->shape.begin());
  ret->shape[0] = num_frames_;
  ret->metadata.push_back(
      std::make_shared<FramesMetadata>(FramesMetadata{
          .pts = std::move(pts_),
          .time_base = time_base,
          .tags = std::move(tags_)}));
  ret->batch_metadata = false;
  return ret;
}

namespace {
// The element class of a sample format, as `convert_frames` sets it.
ElemClass get_elem_class(AVSampleFormat format) {
  switch (av_get_packed_sample_fmt(format)) {
    case AV_SAMPLE_FMT_U8:
      return ElemClass::UInt;
    case AV_SAMPLE_FMT_S16:
    case AV_SAMPLE_FMT_S32:
    case AV_SAMPLE_FMT_S64:
      return ElemClass::Int;
    case AV_SAMPLE_FMT_FLT:
    case AV_SAMPLE_FMT_DBL:
      return ElemClass::Float;
    default:
      SPDL_FAIL_INTERNAL(
          detail::format(
              "Unexpected sample format: {}", av_get_sample_fmt_name(format)));
  }
}
} // namespace

AudioBufferWriter::AudioBufferWriter(
    int64_t duration,
    Rational time_base,
    std::shared_ptr<CPUStorage> storage)
    : duration_(duration),
      time_base_(time_base),
      storage_(std::move(storage)) {}

void AudioBufferWriter::init(const AVFrame* frame) {
  const auto format = static_cast<AVSampleFormat>(frame->format);
  const auto elem_class = get_elem_class(format);
  format_ = frame->format;
  num_channels_ = GET_NUM_CHANNELS(frame);
  depth_ = static_cast<size_t>(av_get_bytes_per_sample(format));
  planar_ = av_sample_fmt_is_planar(format);
  // The expected number of samples, at the sample rate of the frames.
  const auto expected = duration_ > 0 && frame->sample_rate > 0
      ? av_rescale_q_rnd(
            duration_,
            AVRational{time_base_.num, time_base_.den},
            AVRational{1, frame->sample_rate},
            AV_ROUND_UP)
      : int64_t{0};
  capacity_ = (std::max)(static_cast<size_t>((std::max)(expected, int64_t{0})),
                         static_cast<size_t>((std::max)(frame->nb_samples, 1)));
  const auto channels = static_cast<size_t>(num_channels_);
  buf_ = cpu_buffer(
      planar_ ? std::vector<size_t>{1, channels, capacity_}
              : std::vector<size_t>{1, capacity_, channels},
      elem_class,
      depth_);
  tags_ = get_tags(frame->metadata);
}

// The same errors as `convert_frames` of frames that do not match.
void AudioBufferWriter::check(const AVFrame* frame) const {
  if (frame->format != format_) {
    SPDL_FAIL(
        detail::format(
            "Inconsistent sample format: {} vs {}",
            av_get_sample_fmt_name(static_cast<AVSampleFormat>(format_)),
            av_get_sample_fmt_name(
                static_cast<AVSampleFormat>(frame->format))));
  }
  if (GET_NUM_CHANNELS(frame) != num_channels_) {
    SPDL_FAIL(
        detail::format(
            "Inconsistent number of channels: {} vs {}",
            num_channels_,
            GET_NUM_CHANNELS(frame)));
  }
}

void AudioBufferWriter::resize(
    size_t capacity,
    std::shared_ptr<CPUStorage> storage) {
  auto shape = buf_->shape;
  shape[planar_ ? 2 : 1] = capacity;
  auto buf =
      cpu_buffer(shape, buf_->elem_class, buf_->depth, std::move(storage));
  const auto* src = static_cast<const uint8_t*>(buf_->data());
  auto* dst = static_cast<uint8_t*>(buf->data());
  if (planar_) {
    for (int c = 0; c < num_channels_; ++c) {
      std::memcpy(
          dst + c * capacity * depth_,
          src + c * capacity_ * depth_,
          num_samples_ * depth_);
    }
  } else {
    std::memcpy(dst, src, num_samples_ * num_channels_ * depth_);
  }
  buf_ = std::move(buf);
  capacity_ = capacity;
}

void AudioBufferWriter::write(const AVFrame* frame) {
  if (!buf_) {
    init(frame);
  } else {
    check(frame);
  }
  const auto n = static_cast<size_t>((std::max)(frame->nb_samples, 0));
  if (num_samples_ + n > capacity_) {
    resize((std::max)(2 * capacity_, num_samples_ + n));
  }
  auto* dst = static_cast<uint8_t*>(buf_->data());
  if (planar_) {
    for (int c = 0; c < num_channels_; ++c) {
      std::memcpy(
          dst + (c * capacity_ + num_samples_) * depth_,
          frame->extended_data[c],
          n * depth_);
    }
  } else {
    const auto sample_bytes = num_channels_ * depth_;
    std::memcpy(
        dst + num_samples_ * sample_bytes,
        frame->extended_data[0],
        n * sample_bytes);
  }
  num_samples_ += n;
  pts_.push_back(frame->pts);
}

CPUBufferPtr AudioBufferWriter::finish(Rational time_base) {
  if (!num_samples_) {
    SPDL_FAIL("No frame to convert to buffer.");
  }
  // With a storage, copy the samples into it, packed. Fewer samples than
  // expected (e.g. a filter that trims them): do not keep much unused memory.
  // Otherwise, move the channels of a planar buffer next to each other.
  if (storage_) {
    resize(num_samples_, storage_);
  } else if (2 * num_samples_ <= capacity_) {
    resize(num_samples_);
  } else if (planar_ && num_samples_ < capacity_) {
    auto* data = static_cast<uint8_t*>(buf_->data());
    for (int c = 1; c < num_channels_; ++c) {
      std::memmove(
          data + c * num_samples_ * depth_,
          data + c * capacity_ * depth_,
          num_samples_ * depth_);
    }
  }
  auto ret = std::move(buf_);
  // Trim the batch dimension, as `convert_frames` of one `Frames` does.
  ret->shape.erase(ret->shape.begin());
  ret->shape[planar_ ? 1 : 0] = num_samples_;
  ret->metadata.push_back(
      std::make_shared<FramesMetadata>(FramesMetadata{
          .pts = std::move(pts_),
          .time_base = time_base,
          .tags = std::move(tags_)}));
  ret->batch_metadata = false;
  return ret;
}

////////////////////////////////////////////////////////////////////////////////
// Buffer to frame
////////////////////////////////////////////////////////////////////////////////
namespace {
// The frames reference the array without copying it. FFmpeg's frame and
// buffer types hold non-const pointers.
uint8_t* as_frame_data(const void* data) {
  return const_cast<uint8_t*>(static_cast<const uint8_t*>(data));
}

AVFramePtr
get_video_frame(AVPixelFormat fmt, size_t width, size_t height, int64_t pts) {
  AVFramePtr ret{CHECK_AVALLOCATE(av_frame_alloc())};
  ret->format = fmt;
  ret->width = static_cast<int>(width);
  ret->height = static_cast<int>(height);
  ret->pts = pts;
  return ret;
}

void no_free(void*, uint8_t* data) {
  SPDL_VLOG(15) << detail::format(
      "Not free-ing data @ {}", static_cast<void*>(data));
}

// Create an AVBufferRef object that points to an existing buffer,
// but not owning it.
AVBufferRef* create_reference_buffer(uint8_t* data, int size) {
  return av_buffer_create(
      data, size, no_free, nullptr, AV_BUFFER_FLAG_READONLY);
}
} // namespace

////////////////////////////////////////////////////////////////////////////////
// VideoSlotWriter
////////////////////////////////////////////////////////////////////////////////
VideoSlotWriter::VideoSlotWriter(
    size_t num_frames,
    std::shared_ptr<CPUStorage> storage)
    : num_frames_(num_frames),
      storage_(std::move(storage)),
      pts_(num_frames),
      written_(num_frames) {
  if (!num_frames) {
    SPDL_FAIL("No frame to convert to buffer.");
  }
}

uint8_t* VideoSlotWriter::slot(
    size_t k,
    int format,
    int width,
    int height,
    int64_t pts,
    const AVDictionary* metadata,
    int& align) {
  std::lock_guard lock{mutex_};
  if (k >= num_frames_) {
    SPDL_FAIL_INTERNAL(detail::format("Invalid frame place: {}.", k));
  }
  if (!buf_) {
    if (static_cast<AVPixelFormat>(format) == AV_PIX_FMT_CUDA) {
      SPDL_FAIL_INTERNAL("FFmpeg-native CUDA frames are not supported.");
    }
    const auto layout = get_frame_layout(
        static_cast<AVPixelFormat>(format),
        static_cast<size_t>(width),
        static_cast<size_t>(height));
    std::vector<size_t> shape{num_frames_};
    shape.insert(shape.end(), layout.shape.begin(), layout.shape.end());
    buf_ = cpu_buffer(shape, ElemClass::UInt, layout.depth, storage_);
    frame_bytes_ = layout.bytes();
    align_ = layout.depth;
    format_ = format;
    width_ = width;
    height_ = height;
  } else if (height != height_ || width != width_) {
    SPDL_FAIL(
        detail::format(
            "Cannot convert the frames as the frames do not have the same size. "
            "Reference WxH = {}x{}, found {}x{}.",
            width_,
            height_,
            width,
            height));
  } else if (format != format_) {
    SPDL_FAIL(
        "Cannot convert the frames as the frames do not have the same pixel format.");
  }
  // The tags of the first frame, as `convert_frames` gives, whichever worker
  // writes first.
  if (k == 0 && av_dict_count(metadata) > 0) {
    for (const AVDictionaryEntry* tag =
             av_dict_get(metadata, "", nullptr, AV_DICT_IGNORE_SUFFIX);
         tag != nullptr;
         tag = av_dict_get(metadata, "", tag, AV_DICT_IGNORE_SUFFIX)) {
      tags_.emplace_back(tag->key, tag->value);
    }
  }
  pts_[k] = pts;
  written_[k] = true;
  align = align_;
  return static_cast<uint8_t*>(buf_->data()) + k * frame_bytes_;
}

void VideoSlotWriter::write(size_t k, const AVFrame* frame) {
  int align = 1;
  auto* dst = slot(
      k,
      frame->format,
      frame->width,
      frame->height,
      frame->pts,
      frame->metadata,
      align);
  copy_frame(frame, dst, get_frame_layout(frame));
}

void VideoSlotWriter::copy(size_t from, size_t to) {
  std::lock_guard lock{mutex_};
  if (from >= num_frames_ || to >= num_frames_ || !written_[from]) {
    SPDL_FAIL_INTERNAL("Invalid frame places to copy.");
  }
  auto* data = static_cast<uint8_t*>(buf_->data());
  std::memcpy(
      data + to * frame_bytes_, data + from * frame_bytes_, frame_bytes_);
  pts_[to] = pts_[from];
  written_[to] = true;
}

CPUBufferPtr VideoSlotWriter::finish(Rational time_base) {
  std::lock_guard lock{mutex_};
  for (size_t k = 0; k < num_frames_; ++k) {
    if (!written_[k]) {
      SPDL_FAIL(
          detail::format(
              "Decoded only some of the {} selected frames.", num_frames_));
    }
  }
  auto ret = std::move(buf_);
  ret->metadata.push_back(
      std::make_shared<FramesMetadata>(FramesMetadata{
          .pts = std::move(pts_),
          .time_base = time_base,
          .tags = std::move(tags_)}));
  ret->batch_metadata = false;
  return ret;
}

} // namespace detail

////////////////////////////////////////////////////////////////////////////////
// Buffer to frame - Audio
////////////////////////////////////////////////////////////////////////////////
AudioFramesPtr create_reference_audio_frame(
    const std::string& sample_fmt,
    const void* data,
    int bits,
    const std::array<size_t, 2>& shape,
    const std::array<int64_t, 2>& stride,
    int sample_rate,
    int64_t pts) {
  auto fmt = av_get_sample_fmt(sample_fmt.c_str());

  if (fmt == AV_SAMPLE_FMT_NONE) {
    SPDL_FAIL(detail::format("Unexpected sample_fmt: {}", sample_fmt));
  }

  if (auto bps = av_get_bytes_per_sample(fmt); bps != 0 && bps != bits / 8) {
    SPDL_FAIL(
        detail::format(
            "The input dtype must be {} bytes par element. Found {}",
            bps,
            bits / 8));
  }

  detail::AVFramePtr f{CHECK_AVALLOCATE(av_frame_alloc())};
  f->format = fmt;
  f->sample_rate = sample_rate;
  f->pts = pts;

  if (av_sample_fmt_is_planar(fmt)) {
    // Planar == channel_first
    // NOTE: nanobind's stride is element count. Not bytes
    if (stride[1] != 1) {
      SPDL_FAIL(
          detail::format(
              "The planar audio frame is requested, but the input data is "
              "not contiguous along channel planes. (stride[1] must be 1) "
              "Found: Stride: ({})",
              detail::join(stride, ", ")));
    }
    auto c = static_cast<int>(shape[0]);
    f->nb_samples = static_cast<int>(shape[1]);
    SET_CHANNELS(f, c);

    if (c <= AV_NUM_DATA_POINTERS) {
      // This is handled in AVFrame initialization, but just in case.
      f->extended_data = f->data;
    } else {
      f->extended_data =
          static_cast<uint8_t**>(av_malloc(c * sizeof(uint8_t*)));
      f->extended_buf = static_cast<AVBufferRef**>(
          av_malloc((c - AV_NUM_DATA_POINTERS) * sizeof(AVBufferRef*)));
      f->nb_extended_buf = (c - AV_NUM_DATA_POINTERS);
    }

    int bps = av_get_bytes_per_sample(fmt);
    auto pitch = stride[0] * bps;
    auto buffer_size = f->nb_samples * bps;
    auto* src = detail::as_frame_data(data);
    for (int i = 0; i < c; ++i) {
      if (i < AV_NUM_DATA_POINTERS) {
        f->data[i] = src;
        f->buf[i] = detail::create_reference_buffer(src, buffer_size);
        f->linesize[i] = buffer_size;
      } else {
        int j = i - AV_NUM_DATA_POINTERS;
        f->extended_buf[j] = detail::create_reference_buffer(src, buffer_size);
      }
      f->extended_data[i] = src;
      src += pitch;
    }
  } else {
    // interleaved == channel_last
    // NOTE: nanobind's stride is element count. Not bytes
    if (stride[0] != static_cast<int>(shape[1])) {
      SPDL_FAIL(
          detail::format(
              "The interleaved audio frame is requested, but the input data is "
              "not contiguous. (stride[0] must match shape[1]) "
              "Found: Shape: ({}), Stride: ({})",
              detail::join(shape, ", "),
              detail::join(stride, ", ")));
    }
    auto c = static_cast<int>(shape[1]);

    f->nb_samples = static_cast<int>(shape[0]);
    SET_CHANNELS(f, c);

    auto* src = detail::as_frame_data(data);
    auto size =
        av_samples_get_buffer_size(f->linesize, c, f->nb_samples, fmt, 0);
    f->data[0] = src;
    f->buf[0] = detail::create_reference_buffer(src, size);
  }

  auto ret = std::make_unique<AudioFrames>(
      reinterpret_cast<uintptr_t>(data), Rational{1, sample_rate});
  ret->push_back(f.release());
  return ret;
}

////////////////////////////////////////////////////////////////////////////////
// Buffer to frame - Video (v2)
////////////////////////////////////////////////////////////////////////////////
namespace {

void validate_nhwc(
    int c,
    const std::vector<size_t>& shape,
    const std::vector<int64_t>& stride) {
  if (!(shape.size() == 4 && stride.size() == 4)) {
    SPDL_FAIL("The input array must be 4D.");
  }
  // Note: nanobind's stride is element count, not byte.
  if (static_cast<int>(shape[3]) != c) {
    SPDL_FAIL(
        detail::format(
            "The shape must be (N, H, W, C=={}). Found: ({})",
            c,
            detail::join(shape, ", ")));
  }
  if (!(stride[3] == 1 && stride[2] == c)) {
    SPDL_FAIL(
        detail::format(
            "Each row must be contiguous. (stride == [..., {}, 1]) "
            "Found: Stride ({})",
            c,
            detail::join(stride, ", ")));
  }
}

void validate_nchw(
    int c,
    const std::vector<size_t>& shape,
    const std::vector<int64_t>& stride) {
  if (!(shape.size() == 4 && stride.size() == 4)) {
    SPDL_FAIL("The input array must be 4D.");
  }
  // Note: nanobind's stride is element count, not byte.
  if (static_cast<int>(shape[1]) != c) {
    SPDL_FAIL(
        detail::format(
            "The shape must be (N, C=={}, H, W). Found: ({})",
            c,
            detail::join(shape, ", ")));
  }
  if (!(stride[3] == 1)) {
    SPDL_FAIL(
        detail::format(
            "Each row must be contiguous. (stride == [..., 1]) "
            "Found: Stride ({})",
            detail::join(stride, ", ")));
  }
}

void validate_nhw(
    const std::vector<size_t>& shape,
    const std::vector<int64_t>& stride) {
  if (!(shape.size() == 3 && stride.size() == 3)) {
    SPDL_FAIL("The input array must be 3D.");
  }
  // Note: nanobind's stride is element count, not byte.
  if (!(stride[2] == 1)) {
    SPDL_FAIL(
        detail::format(
            "Each row must be contiguous. (stride == [..., 1]) "
            "Found: Stride ({})",
            detail::join(stride, ", ")));
  }
}

VideoFramesPtr create_reference_video_frame(
    enum AVPixelFormat fmt,
    const void* data,
    const std::vector<size_t>& shape,
    const std::vector<int64_t>& stride,
    Rational time_base,
    int64_t pts,
    int bps = 1) {
  auto ret = std::make_unique<VideoFrames>(
      reinterpret_cast<uintptr_t>(data), time_base);
  auto n = shape[0], h = shape[1], w = shape[2];
  auto* src = detail::as_frame_data(data);
  // Note: nanobind's stride is element count, not byte.
  auto plane_size = stride[0] * bps;
  auto linesize = stride[1] * bps;
  for (size_t i = 0; i < n; ++i) {
    auto f = detail::get_video_frame(fmt, w, h, pts + i);
    f->data[0] = src;
    f->linesize[0] = static_cast<int>(linesize);
    f->buf[0] =
        detail::create_reference_buffer(src, static_cast<int>(plane_size));
    src += plane_size;

    ret->push_back(f.release());
  }
  return ret;
}

VideoFramesPtr convert_planar_video_array(
    enum AVPixelFormat fmt,
    const void* data,
    const std::vector<size_t>& shape,
    const std::vector<int64_t>& stride,
    Rational time_base,
    int64_t pts,
    int num_color = 3,
    int bps = 1) {
  auto ret = std::make_unique<VideoFrames>(
      reinterpret_cast<uintptr_t>(data), time_base);

  auto n = shape[0], h = shape[2], w = shape[3];
  auto frame_size = stride[0] * bps;
  auto plane_size = stride[1] * bps;
  auto linesize = stride[2] * bps;
  for (size_t i = 0; i < n; ++i) {
    auto f = detail::get_video_frame(fmt, w, h, pts + i);
    auto* src = detail::as_frame_data(data) + i * frame_size;
    for (int c = 0; c < num_color; ++c) {
      f->data[c] = src;
      f->linesize[c] = static_cast<int>(linesize);
      f->buf[c] =
          detail::create_reference_buffer(src, static_cast<int>(plane_size));
      src += plane_size;
    }
    ret->push_back(f.release());
  }
  return ret;
}

} // namespace

VideoFramesPtr create_reference_video_frame(
    const std::string& pix_fmt,
    const void* data,
    int bits,
    const std::vector<size_t>& shape,
    const std::vector<int64_t>& stride,
    Rational time_base,
    int64_t pts) {
  auto fmt = av_get_pix_fmt(pix_fmt.c_str());
  if (fmt == AV_PIX_FMT_NONE) {
    SPDL_FAIL(detail::format("Unexpected pix_fmt: {}", pix_fmt));
  }

#define CHECK_BITS(x, y)                                                    \
  if (x != y) {                                                             \
    SPDL_FAIL(                                                              \
        detail::format(                                                     \
            "The input dtype must be {} bit par element. Found {}", y, x)); \
  }

  switch (fmt) {
    case AV_PIX_FMT_RGB24:
    case AV_PIX_FMT_BGR24:
      CHECK_BITS(bits, 8)
      validate_nhwc(3, shape, stride);
      return create_reference_video_frame(
          fmt, data, shape, stride, time_base, pts);
    case AV_PIX_FMT_GRAY8:
      CHECK_BITS(bits, 8)
      validate_nhw(shape, stride);
      return create_reference_video_frame(
          fmt, data, shape, stride, time_base, pts, 1);
    case AV_PIX_FMT_GRAY16BE:
    case AV_PIX_FMT_GRAY16LE:
      validate_nhw(shape, stride);
      CHECK_BITS(bits, 16)
      return create_reference_video_frame(
          fmt, data, shape, stride, time_base, pts, 2);
    case AV_PIX_FMT_YUV444P:
      CHECK_BITS(bits, 8)
      validate_nchw(3, shape, stride);
      return convert_planar_video_array(
          fmt, data, shape, stride, time_base, pts);
    default:;
  }
#undef CHECK_BITS
  SPDL_FAIL(detail::format("Unsupported pix_fmt: {}", pix_fmt));
}

} // namespace spdl::core
