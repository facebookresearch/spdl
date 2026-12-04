/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/job.h"

#include <chrono>
#include <utility>

namespace spdl::cuda::detail {

////////////////////////////////////////////////////////////////////////////////
// DecodeJob
////////////////////////////////////////////////////////////////////////////////

DecodeJob::DecodeJob(
    spdl::core::VideoPacketsPtr packets_,
    NvDecOutputFormat format_,
    uintptr_t consumer_stream_,
    size_t width_,
    size_t height_,
    size_t max_frames_,
    std::optional<spdl::core::CompletionQueue> queue)
    : packets(std::move(packets_)),
      format(format_),
      consumer_stream(consumer_stream_),
      width(width_),
      height(height_),
      max_frames(max_frames_),
      future(std::move(queue)) {}

////////////////////////////////////////////////////////////////////////////////
// JobQueue
////////////////////////////////////////////////////////////////////////////////

bool JobQueue::push(DecodeJobPtr job) {
  {
    std::lock_guard<std::mutex> lock{mutex_};
    if (closed_) {
      return false;
    }
    job->queued_at = std::chrono::steady_clock::now();
    jobs_.push_back(std::move(job));
  }
  cv_.notify_one();
  return true;
}

DecodeJobPtr JobQueue::pop() {
  std::unique_lock<std::mutex> lock{mutex_};
  cv_.wait(lock, [this] { return closed_ || !jobs_.empty(); });
  if (jobs_.empty()) {
    return nullptr;
  }
  auto job = std::move(jobs_.front());
  jobs_.pop_front();
  return job;
}

void JobQueue::close() {
  {
    std::lock_guard<std::mutex> lock{mutex_};
    closed_ = true;
  }
  cv_.notify_all();
}

size_t JobQueue::size() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return jobs_.size();
}

} // namespace spdl::cuda::detail
