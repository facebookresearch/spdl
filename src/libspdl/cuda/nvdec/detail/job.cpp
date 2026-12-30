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

size_t get_frame_bytes(NvDecOutputFormat format, size_t width, size_t height) {
  return format == NvDecOutputFormat::NV12 ? width * (height + height / 2)
                                           : 3 * width * height;
}

std::vector<size_t> get_output_shape(
    NvDecOutputFormat format,
    size_t num_frames,
    size_t width,
    size_t height) {
  if (format == NvDecOutputFormat::NV12) {
    return {num_frames, height + height / 2, width};
  }
  return {num_frames, 3, height, width};
}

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

const spdl::core::VideoPackets& get_packets(const DecodeJob& job) {
  return job.split ? *job.split->clip->packets : *job.packets;
}

uint8_t* get_output_data(const DecodeJob& job) {
  const auto& output = job.split ? job.split->clip->output : job.output;
  return static_cast<uint8_t*>(output->data());
}

const std::vector<size_t>& get_output_slots(const DecodeJob& job) {
  return job.split ? job.split->clip->output_slots : job.output_slots;
}

void JobQueue::set_admission(Admission admission) {
  std::lock_guard<std::mutex> lock{mutex_};
  admission_ = admission;
}

bool JobQueue::push(DecodeJobPtr job, const Split& split) {
  size_t num_jobs = 1;
  bool limited = false;
  {
    std::lock_guard<std::mutex> lock{mutex_};
    if (closed_) {
      return false;
    }
    limited = admission_.has_value();
    const auto now = std::chrono::steady_clock::now();
    size_t idle = jobs_.empty() ? waiting_ : 0;
    if (admission_) {
      idle = admission_->free_slots(running_, running_load_, job->load, idle);
    }
    if (split && idle > 1) {
      auto parts = split(std::move(job), idle);
      num_jobs = parts.size();
      for (auto& part : parts) {
        part->queued_at = now;
        jobs_.push_back(std::move(part));
      }
    } else {
      job->queued_at = now;
      jobs_.push_back(std::move(job));
    }
  }
  if (num_jobs > 1 || limited) {
    // With admission, the lane woken by `notify_one` may wait for a slot
    // while another one could start the job.
    cv_.notify_all();
  } else {
    cv_.notify_one();
  }
  return true;
}

DecodeJobPtr JobQueue::pop() {
  std::unique_lock<std::mutex> lock{mutex_};
  ++waiting_;
  cv_.wait(lock, [this] {
    return (closed_ && jobs_.empty()) ||
        (!jobs_.empty() &&
         (!admission_ ||
          admission_->admits(running_, running_load_, jobs_.front()->load)));
  });
  --waiting_;
  if (jobs_.empty()) {
    return nullptr;
  }
  auto job = std::move(jobs_.front());
  jobs_.pop_front();
  ++running_;
  running_load_ += job->load;
  return job;
}

void JobQueue::done(const DecodeJob& job) {
  bool limited = false;
  {
    std::lock_guard<std::mutex> lock{mutex_};
    --running_;
    running_load_ -= job.load;
    limited = admission_.has_value();
  }
  if (limited) {
    cv_.notify_all();
  }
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
