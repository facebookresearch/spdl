/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/rocm/detail/hip.h"

namespace spdl::rocm::detail {

// A HIP event without timing.
class Event {
  hipEvent_t event_ = nullptr;

 public:
  Event();
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  Event(Event&&) = delete;
  Event& operator=(Event&&) = delete;
  ~Event();

  hipEvent_t get() const {
    return event_;
  }
  void record(hipStream_t stream);
  void synchronize() const;
  bool query() const;
};

// A non-blocking HIP stream (it does not synchronize with the null stream).
class Stream {
  hipStream_t stream_ = nullptr;

 public:
  Stream();
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&&) = delete;
  Stream& operator=(Stream&&) = delete;
  ~Stream();

  hipStream_t get() const {
    return stream_;
  }
};

} // namespace spdl::rocm::detail
