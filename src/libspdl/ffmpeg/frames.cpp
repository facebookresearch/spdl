/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/frames.h>

#include <libspdl/core/rational_utils.h>
#include <libspdl/core/types.h>
#include <libspdl/ffmpeg/utils.h>

#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <algorithm>
#include <cassert>
#include <iterator>

extern "C" {
#include <libavutil/dict.h>
#include <libavutil/frame.h>
#include <libavutil/pixdesc.h>
}

namespace spdl::core {

////////////////////////////////////////////////////////////////////////////////
// FFmpeg Common
////////////////////////////////////////////////////////////////////////////////
template <MediaType media>
Frames<media>::Frames(uintptr_t id, Rational time_base)
    : id_(id), time_base_(time_base) {
  TRACE_EVENT("decoding", "Frames::Frames", perfetto::Flow::ProcessScoped(id_));
  if (time_base_.den == 0) {
    SPDL_FAIL(
        detail::format(
            "Invalid time base was provided. {}/{}",
            time_base_.num,
            time_base_.den));
  }
}

template <MediaType media>
Frames<media>::Frames(Frames&& other) noexcept {
  *this = std::move(other);
}

template <MediaType media>
Frames<media>& Frames<media>::operator=(Frames<media>&& other) noexcept {
  using std::swap;
  swap(id_, other.id_);
  swap(time_base_, other.time_base_);
  swap(frames_, other.frames_);
  swap(metadata_, other.metadata_);
  return *this;
}

template <MediaType media>
Frames<media>::~Frames() {
  TRACE_EVENT(
      "decoding", "Frames::~Frames", perfetto::Flow::ProcessScoped(id_));
  std::for_each(frames_.begin(), frames_.end(), [](AVFrame* p) {
    DEBUG_PRINT_AVFRAME_REFCOUNT(p);
    av_frame_unref(p);
    av_frame_free(&p);
  });
}

template <MediaType media>
uint64_t Frames<media>::get_id() const {
  return id_;
}

template <MediaType media>
void Frames<media>::push_back(AVFrame* frame) {
  if constexpr (media == MediaType::Image) {
    if (frames_.size() > 0) {
      SPDL_FAIL_INTERNAL("Attempted to store multiple frames to ImageFrames");
    }
  }
  frames_.push_back(frame);
  reset_metadata();
}

template <MediaType media>
void Frames<media>::reset_metadata() {
  std::lock_guard<std::mutex> lock{metadata_mutex_};
  metadata_.reset();
}

template <MediaType media>
void Frames<media>::extend(Frames&& other)
  requires TemporalMedia<media>
{
  frames_.insert(frames_.end(), other.frames_.begin(), other.frames_.end());
  other.frames_.clear();
  reset_metadata();
  other.reset_metadata();
}

template <MediaType media>
FramesPtr<media> Frames<media>::take_front(size_t n)
  requires TemporalMedia<media>
{
  n = std::min<size_t>(n, frames_.size());
  auto ret = std::make_unique<Frames<media>>(id_, time_base_);
  ret->frames_.assign(frames_.begin(), frames_.begin() + n);
  frames_.erase(frames_.begin(), frames_.begin() + n);
  reset_metadata();
  return ret;
}

template <MediaType media>
int64_t Frames<media>::get_pts(size_t index) const {
  if (auto num_frames = frames_.size(); index >= num_frames) {
    throw std::out_of_range(
        detail::format("{} is out of range [0, {})", index, num_frames));
  }
  return frames_.at(index)->pts;
}

template <MediaType media>
double Frames<media>::get_timestamp(size_t index) const {
  return to_double(to_rational(get_pts(index), time_base_));
}

////////////////////////////////////////////////////////////////////////////////
// Common
////////////////////////////////////////////////////////////////////////////////

template <MediaType media>
const char* Frames<media>::get_media_format_name() const {
  if (frames_.size() == 0) {
    return "n/a";
  }
  return detail::get_media_format_name<media>(frames_[0]->format);
}

template <MediaType media>
OptionDict Frames<media>::get_metadata() const {
  if (frames_.size() == 0) {
    return {};
  }
  return detail::parse_dict(frames_[0]->metadata);
}

template <MediaType media>
FramesMetadataPtr Frames<media>::get_frames_metadata() const {
  std::lock_guard<std::mutex> lock{metadata_mutex_};
  if (metadata_) {
    return metadata_;
  }
  auto ret = std::make_shared<FramesMetadata>();
  ret->time_base = time_base_;
  ret->pts.reserve(frames_.size());
  for (const auto* f : frames_) {
    ret->pts.push_back(f->pts);
  }
  // Tags are rare: copy them only when there are any.
  if (!frames_.empty()) {
    if (const auto* dict = frames_[0]->metadata; av_dict_count(dict) > 0) {
      for (const AVDictionaryEntry* tag =
               av_dict_get(dict, "", nullptr, AV_DICT_IGNORE_SUFFIX);
           tag != nullptr;
           tag = av_dict_get(dict, "", tag, AV_DICT_IGNORE_SUFFIX)) {
        ret->tags.emplace_back(tag->key, tag->value);
      }
    }
  }
  metadata_ = ret;
  return ret;
}

template <MediaType media>
int Frames<media>::get_num_frames() const {
  if constexpr (media == MediaType::Audio) {
    int ret = 0;
    for (auto& f : frames_) {
      ret += f->nb_samples;
    }
    return ret;
  } else {
    return static_cast<int>(frames_.size());
  }
}

template <MediaType media>
const std::vector<AVFrame*>& Frames<media>::get_frames() const {
  return frames_;
}

template <MediaType media>
FramesPtr<media> Frames<media>::clone() const {
  auto other = std::make_unique<Frames<media>>(id_, time_base_);
  for (const AVFrame* f : frames_) {
    other->push_back(CHECK_AVALLOCATE(av_frame_clone(f)));
  }
  return other;
}

template <MediaType media>
Rational Frames<media>::get_time_base() const {
  return time_base_;
}

////////////////////////////////////////////////////////////////////////////////
// FFmpeg - Audio
////////////////////////////////////////////////////////////////////////////////
template <MediaType media>
int Frames<media>::get_sample_rate() const
  requires AudioMedia<media>
{
  return frames_.size() ? frames_[0]->sample_rate : -1;
}

template <MediaType media>
int Frames<media>::get_num_channels() const
  requires AudioMedia<media>
{
  return frames_.size() ? GET_NUM_CHANNELS(frames_[0]) : -1;
}

////////////////////////////////////////////////////////////////////////////////
// FFmpeg - Video
////////////////////////////////////////////////////////////////////////////////
template <MediaType media>
int Frames<media>::get_num_planes() const
  requires VisualMedia<media>
{
  return frames_.size()
      ? av_pix_fmt_count_planes(static_cast<AVPixelFormat>(frames_[0]->format))
      : -1;
}

template <MediaType media>
int Frames<media>::get_width() const
  requires VisualMedia<media>
{
  return frames_.size() ? frames_[0]->width : -1;
}

template <MediaType media>
int Frames<media>::get_height() const
  requires VisualMedia<media>
{
  return frames_.size() ? frames_[0]->height : -1;
}

//////////////////////////////////////////////////////////////////////////////
// Video specific
//////////////////////////////////////////////////////////////////////////////

namespace {
int adjust_indices(const int length, int* start, int* stop, int step) {
  if (step <= 0) {
    SPDL_FAIL(detail::format("Step must be larget than 0. Found: {}", step));
  }
  if (*start < 0) {
    *start += length;
    if (*start < 0) {
      *start = (step < 0) ? -1 : 0;
    }
  } else if (*start >= length) {
    *start = (step < 0) ? length - 1 : length;
  }

  if (*stop < 0) {
    *stop += length;
    if (*stop < 0) {
      *stop = (step < 0) ? -1 : 0;
    }
  } else if (*stop >= length) {
    *stop = (step < 0) ? length - 1 : length;
  }

  if (step < 0) {
    if (*stop < *start) {
      return (*start - *stop - 1) / (-step) + 1;
    }
  } else {
    if (*start < *stop) {
      return (*stop - *start - 1) / step + 1;
    }
  }
  return 0;
}
} // namespace

template <MediaType media>
VideoFramesPtr Frames<media>::slice(int start, int stop, int step) const
  requires VideoMedia<media>
{
  const auto numel = static_cast<int>(frames_.size());
  int len = adjust_indices(numel, &start, &stop, step);

  auto out = std::make_unique<VideoFrames>(id_, time_base_);
  if (!len) {
    return out;
  }

  for (int i = start; i < stop; i += step) {
    assert(0 <= i && i < numel);
    out->frames_.push_back(detail::make_reference(frames_.at(i)));
  }
  return out;
}

template <MediaType media>
VideoFramesPtr Frames<media>::slice(const std::vector<int64_t>& index) const
  requires VideoMedia<media>
{
  const auto numel = std::ssize(frames_);
  for (const auto& i : index) {
    if (i >= numel || i < -numel) {
      throw std::out_of_range(
          detail::format("Index {} is outside of [0, {})", i, frames_.size()));
    }
  }
  auto out = std::make_unique<VideoFrames>(id_, time_base_);
  if (!index.size()) {
    return out;
  }
  for (auto i : index) {
    if (i < 0) {
      i += numel;
    }
    out->frames_.push_back(detail::make_reference(frames_.at(i)));
  }
  return out;
}

template <MediaType media>
ImageFramesPtr Frames<media>::slice(int64_t i) const
  requires VideoMedia<media>
{
  const auto numel = std::ssize(frames_);
  if (i >= numel || i < -numel) {
    throw std::out_of_range(
        detail::format("Index {} is outside of [0, {})", i, numel));
  }
  if (i < 0) {
    i += numel;
  }
  assert(0 <= i && i < numel);
  auto out = std::make_unique<Frames<MediaType::Image>>(id_, time_base_);
  out->push_back(detail::make_reference(frames_.at(i)));
  return out;
}

template class Frames<MediaType::Audio>;
template class Frames<MediaType::Video>;
template class Frames<MediaType::Image>;

} // namespace spdl::core
