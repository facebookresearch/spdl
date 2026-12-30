/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

#include <memory>

namespace spdl::cuda {

// A CUDA event recorded after the device work that writes a buffer.
//
// Consumers on other streams wait for the event on the device instead of
// waiting for the whole stream the buffer was written on. A thread that waits
// for the event sleeps instead of spinning.
class ReadyEvent {
  CUevent event_ = nullptr;
  int device_index_;

 public:
  // Create an event on the primary context of `device_index`. The calling
  // thread must have that context current.
  explicit ReadyEvent(int device_index);
  ~ReadyEvent();

  ReadyEvent(const ReadyEvent&) = delete;
  ReadyEvent& operator=(const ReadyEvent&) = delete;
  ReadyEvent(ReadyEvent&&) = delete;
  ReadyEvent& operator=(ReadyEvent&&) = delete;

  // Record the event on `stream`. The calling thread must have the context of
  // the event current.
  void record(CUstream stream);

  // Make `stream` wait until the work recorded by `record` completes.
  void wait_on(CUstream stream) const;

  // Block the calling thread until the work recorded by `record` completes.
  void synchronize() const;

  CUevent get() const {
    return event_;
  }
};

using ReadyEventPtr = std::shared_ptr<ReadyEvent>;

// Block the calling thread until the work enqueued so far on `stream`
// completes. The thread sleeps while it waits. `stream` must belong to the
// primary context of `device_index`.
void wait_for_stream(int device_index, CUstream stream);

} // namespace spdl::cuda
