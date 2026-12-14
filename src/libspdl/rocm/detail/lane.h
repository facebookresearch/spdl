/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/rocm/detail/event.h"
#include "libspdl/rocm/detail/pool.h"
#include "libspdl/rocm/detail/surfaces.h"
#include "libspdl/rocm/detail/va.h"

#include <cstdint>
#include <exception>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace spdl::rocm::detail {

struct ClipState;

// A worker thread that decodes one clip at a time on one decode engine.
//
// The lane owns a VA display (Mesa creates one hardware context per display,
// which the kernel binds to one decode engine), a HIP stream for the copies,
// and its surface sets. For each clip it
// creates a VA context at the stream's coded size over the surfaces of the
// clip's size bucket, and destroys it after the clip.
class Lane {
  Pool& pool_;
  int drm_fd_ = -1;
  VADisplay display_ = nullptr;
  bool linear_modifier_ = false;
  std::map<VAProfile, VAConfigID> configs_;
  std::unique_ptr<Stream> stream_;
  // The bitstream of the current picture with leading zero bytes (H.264,
  // HEVC).
  std::vector<uint8_t> slice_data_;
  ClipState* clip_ = nullptr;
  // Set by the thread once it has initialized (or failed to).
  std::promise<void> started_;
  std::future<void> started_future_{started_.get_future()};

 public:
  const int index;
  // Guarded by the pool's mutex.
  std::vector<SurfaceSetPtr> sets;

  Lane(Pool& pool, int index);
  Lane(const Lane&) = delete;
  Lane& operator=(const Lane&) = delete;
  Lane(Lane&&) = delete;
  Lane& operator=(Lane&&) = delete;
  ~Lane();

  VADisplay display() const {
    return display_;
  }
  bool linear_modifier() const {
    return linear_modifier_;
  }

  // Thread body.
  void run();
  // Waits for the thread to initialize; rethrows its error.
  void wait_started();

  // Parser callbacks.
  int on_sequence(void* format);
  int on_decode(void* picture);
  int on_display(void* info);

 private:
  void init_display();
  void release_display();
  void decode(Job& job);
  void* create_parser(Codec codec);
  VAConfigID config(VAProfile profile);
  void ensure_context(VAProfile profile, int width, int height);
  void destroy_context();
  void ensure_output(int width, int height, bool high_bit_depth);
  void copy_out(size_t surface_index, size_t repeats);
  void finish(Job& job);
  void abort(Job& job, std::exception_ptr error);
};

} // namespace spdl::rocm::detail
