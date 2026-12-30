/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/detail/event.h"
#include "libspdl/core/detail/logging.h"

#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/utils.h"

#include <map>
#include <mutex>
#include <vector>

namespace spdl::cuda {
namespace {
// Without `CU_EVENT_BLOCKING_SYNC`, `cuEventSynchronize` spins and keeps a CPU
// core busy while it waits.
constexpr unsigned int kEventFlags =
    CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING;

// Idle events of `wait_for_stream`, per device. The events are not destroyed
// at process exit, because the CUDA driver can be unloaded before.
class EventPool {
  std::mutex mutex_;
  std::map<int, std::vector<CUevent>> idle_;

 public:
  // The calling thread must have the primary context of `device_index`
  // current.
  CUevent acquire(int device_index) {
    {
      const std::lock_guard<std::mutex> lock{mutex_};
      auto& idle = idle_[device_index];
      if (!idle.empty()) {
        auto event = idle.back();
        idle.pop_back();
        return event;
      }
    }
    CUevent event = nullptr;
    CHECK_CU(
        cuEventCreate(&event, kEventFlags), "Failed to create a CUDA event.");
    return event;
  }

  void release(int device_index, CUevent event) {
    const std::lock_guard<std::mutex> lock{mutex_};
    idle_[device_index].push_back(event);
  }
};

EventPool& get_event_pool() {
  static auto* pool = new EventPool();
  return *pool;
}
} // namespace

ReadyEvent::ReadyEvent(int device_index) : device_index_(device_index) {
  CHECK_CU(
      cuEventCreate(&event_, kEventFlags), "Failed to create a CUDA event.");
}

ReadyEvent::~ReadyEvent() {
  // The event may be released on a thread without a current context.
  try {
    detail::CUDAContextPushGuard guard{device_index_};
    if (auto status = cuEventDestroy(event_); status != CUDA_SUCCESS) {
      SPDL_LOG(WARNING) << "Failed to destroy a CUDA event ("
                        << detail::get_error_name(status) << ")";
    }
  } catch (const std::exception& e) {
    SPDL_LOG(WARNING) << "Failed to destroy a CUDA event: " << e.what();
  }
}

void ReadyEvent::record(CUstream stream) {
  CHECK_CU(cuEventRecord(event_, stream), "Failed to record a CUDA event.");
}

void ReadyEvent::wait_on(CUstream stream) const {
  TRACE_EVENT("decoding", "cuStreamWaitEvent");
  CHECK_CU(
      cuStreamWaitEvent(stream, event_, 0),
      "Failed to make the stream wait for the buffer.");
}

void ReadyEvent::synchronize() const {
  TRACE_EVENT("decoding", "cuEventSynchronize");
  CHECK_CU(cuEventSynchronize(event_), "Failed to wait for the buffer.");
}

void wait_for_stream(int device_index, CUstream stream) {
  TRACE_EVENT("decoding", "wait_for_stream");
  detail::CUDAContextPushGuard guard{device_index};
  auto& pool = get_event_pool();
  auto event = pool.acquire(device_index);
  auto status = cuEventRecord(event, stream);
  if (status == CUDA_SUCCESS) {
    status = cuEventSynchronize(event);
  }
  pool.release(device_index, event);
  CHECK_CU(status, "Failed to wait for the CUDA stream.");
}

} // namespace spdl::cuda
