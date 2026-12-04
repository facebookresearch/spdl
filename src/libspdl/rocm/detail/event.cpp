/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/event.h"

#include "libspdl/core/detail/logging.h"

namespace spdl::rocm::detail {

Event::Event() {
  check_hip(
      hipEventCreateWithFlags(&event_, hipEventDisableTiming),
      "hipEventCreateWithFlags");
}

Event::~Event() {
  if (event_) {
    if (auto s = hipEventDestroy(event_); s != hipSuccess) {
      SPDL_LOG(ERROR) << "hipEventDestroy failed: " << hipGetErrorString(s);
    }
  }
}

void Event::record(hipStream_t stream) {
  check_hip(hipEventRecord(event_, stream), "hipEventRecord");
}

void Event::synchronize() const {
  check_hip(hipEventSynchronize(event_), "hipEventSynchronize");
}

bool Event::query() const {
  const auto s = hipEventQuery(event_);
  if (s == hipErrorNotReady) {
    return false;
  }
  check_hip(s, "hipEventQuery");
  return true;
}

Stream::Stream() {
  check_hip(
      hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
      "hipStreamCreateWithFlags");
}

Stream::~Stream() {
  if (stream_) {
    if (auto s = hipStreamDestroy(stream_); s != hipSuccess) {
      SPDL_LOG(ERROR) << "hipStreamDestroy failed: " << hipGetErrorString(s);
    }
  }
}

} // namespace spdl::rocm::detail
