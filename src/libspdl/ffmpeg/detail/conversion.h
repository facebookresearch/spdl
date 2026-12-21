/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/buffer.h>
#include <libspdl/core/types.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

struct AVDictionary;
struct AVFrame;

namespace spdl::core::detail {

// Writes decoded video frames into one buffer as they come. The result is
// the same as `convert_frames` of a `VideoFrames` holding the frames, but the
// frames are not kept, and each is copied while it is still in the cache.
class VideoBufferWriter {
  size_t capacity_;
  std::shared_ptr<CPUStorage> storage_;
  bool grow_;
  CPUBufferPtr buf_;
  size_t frame_bytes_ = 0;
  size_t num_frames_ = 0;
  // The frames that did not fit in the storage (without `grow_`).
  size_t num_overflow_ = 0;
  int format_ = -1;
  int width_ = 0;
  int height_ = 0;
  int align_ = 1;
  std::vector<int64_t> pts_;
  std::vector<std::pair<std::string, std::string>> tags_;

  void init(int format, int width, int height, const AVDictionary* metadata);
  void check(int format, int width, int height) const;
  void resize(size_t capacity, std::shared_ptr<CPUStorage> storage = nullptr);

 public:
  // `capacity`: the expected number of frames, allocated up front.
  // With `storage`, the frames are written into it. The frames that do not
  // fit are counted and not written, and `finish` raises
  // `StorageTooSmallError` with the size of the whole output. With `grow` too,
  // the frames that do not fit go to a buffer of their own instead, and
  // `finish` copies the frames into the storage (for the chunks of a stream,
  // whose extra frames `move_tail` moves to the next chunk).
  explicit VideoBufferWriter(
      size_t capacity,
      std::shared_ptr<CPUStorage> storage = nullptr,
      bool grow = false);

  void write(const AVFrame* frame);

  // The place of the next frame, of the given format, size, timestamp and
  // tags, for the caller to fill, with the row alignment of the buffer.
  // nullptr if the frame does not fit in the storage (see the constructor):
  // the caller writes nothing.
  uint8_t* next(
      int format,
      int width,
      int height,
      int64_t pts,
      const AVDictionary* metadata,
      int& align);

  size_t num_frames() const;

  // Whether the next frame grows the buffer, which moves it.
  bool full() const;

  // Move the frames after the first `n` into `other`, which is empty.
  void move_tail(size_t n, VideoBufferWriter& other);

  // The frames written, as `convert_frames` returns them for one
  // `VideoFrames` of `time_base`. With a storage, the buffer is in it, and
  // the storage must hold all the frames.
  CPUBufferPtr finish(Rational time_base);
};

// Writes decoded audio frames into one buffer as they come. The result is
// the same as `convert_frames` of an `AudioFrames` holding the frames, but the
// frames are not kept, and each is copied while it is still in the cache.
class AudioBufferWriter {
  // The expected duration, which sets the initial capacity.
  int64_t duration_;
  Rational time_base_;
  // The storage of the result (see `finish`).
  std::shared_ptr<CPUStorage> storage_;
  CPUBufferPtr buf_;
  // The capacity and the number of samples written, per channel.
  size_t capacity_ = 0;
  size_t num_samples_ = 0;
  int format_ = -1;
  int num_channels_ = 0;
  size_t depth_ = 0;
  bool planar_ = false;
  std::vector<int64_t> pts_;
  std::vector<std::pair<std::string, std::string>> tags_;

  void init(const AVFrame* frame);
  void check(const AVFrame* frame) const;
  // Move the samples into a buffer of `capacity` samples per channel, in
  // `storage` if given.
  void resize(size_t capacity, std::shared_ptr<CPUStorage> storage = nullptr);

 public:
  // `duration`: the expected duration of the frames in `time_base` (for
  // example, the total duration of the packets), allocated up front. The
  // buffer grows when the frames are longer.
  // With `storage`, `finish` copies the samples into it (the number of
  // samples, and so the layout of planar samples, is known only then), or
  // raises `StorageTooSmallError` if they do not fit.
  AudioBufferWriter(
      int64_t duration,
      Rational time_base,
      std::shared_ptr<CPUStorage> storage = nullptr);

  void write(const AVFrame* frame);

  // The frames written, as `convert_frames` returns them for one
  // `AudioFrames` of `time_base`.
  CPUBufferPtr finish(Rational time_base);
};

// Writes decoded video frames into given places of one buffer of a known
// number of frames, from any thread. The result is the same as
// `convert_frames` of a `VideoFrames` holding the frames in the order of the
// places.
class VideoSlotWriter {
  size_t num_frames_;
  std::shared_ptr<CPUStorage> storage_;
  std::mutex mutex_;
  CPUBufferPtr buf_;
  size_t frame_bytes_ = 0;
  int format_ = -1;
  int width_ = 0;
  int height_ = 0;
  int align_ = 1;
  std::vector<int64_t> pts_;
  std::vector<bool> written_;
  std::vector<std::pair<std::string, std::string>> tags_;

 public:
  // With `storage`, the buffer is in it, and the storage must hold all the
  // frames.
  explicit VideoSlotWriter(
      size_t num_frames,
      std::shared_ptr<CPUStorage> storage = nullptr);

  // The place of the `k`-th frame, of the given format, size, timestamp and
  // tags, for the caller to fill, with the row alignment of the buffer.
  uint8_t* slot(
      size_t k,
      int format,
      int width,
      int height,
      int64_t pts,
      const AVDictionary* metadata,
      int& align);

  // Copy `frame` into the `k`-th place.
  void write(size_t k, const AVFrame* frame);

  // Copy the `from`-th frame into the `to`-th place.
  void copy(size_t from, size_t to);

  // All the places must be written.
  CPUBufferPtr finish(Rational time_base);
};

} // namespace spdl::core::detail
