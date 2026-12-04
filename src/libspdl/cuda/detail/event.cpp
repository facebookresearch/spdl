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

namespace spdl::cuda {

ReadyEvent::ReadyEvent(int device_index) : device_index_(device_index) {
  CHECK_CU(
      cuEventCreate(&event_, CU_EVENT_DISABLE_TIMING),
      "Failed to create a CUDA event.");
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

} // namespace spdl::cuda
