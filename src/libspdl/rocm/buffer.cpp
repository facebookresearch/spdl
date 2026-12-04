/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/rocm/buffer.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/rocm/detail/event.h"
#include "libspdl/rocm/detail/hip.h"

#include <stdexcept>

namespace spdl::rocm {

ROCmStorage::ROCmStorage(size_t size, const ROCmConfig& cfg, uintptr_t stream) {
  // Memory and streams cross the Python API as integers.
  if (cfg.allocator) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    data_ = reinterpret_cast<void*>(
        cfg.allocator->first(size, cfg.device_index, stream));
    if (!data_ && size > 0) {
      throw std::runtime_error(
          core::detail::format(
              "The allocator returned null for {} bytes.", size));
    }
    deleter_ = cfg.allocator->second;
    return;
  }
  const detail::DeviceGuard guard{cfg.device_index};
  detail::check_hip(hipMalloc(&data_, size), "hipMalloc");
  deleter_ = [](uintptr_t p) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    if (auto s = hipFree(reinterpret_cast<void*>(p)); s != hipSuccess) {
      SPDL_LOG(ERROR) << "hipFree failed: " << hipGetErrorString(s);
    }
  };
}

ROCmStorage::~ROCmStorage() {
  if (data_ && deleter_) {
    deleter_(reinterpret_cast<uintptr_t>(data_));
  }
}

void* ROCmStorage::data() const {
  return data_;
}

void* ROCmBuffer::data() const {
  return storage ? storage->data() : nullptr;
}

void ROCmBuffer::wait_on(uintptr_t stream) const {
  if (ready) {
    detail::check_hip(
        hipStreamWaitEvent(
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            reinterpret_cast<hipStream_t>(stream),
            ready->get(),
            0),
        "hipStreamWaitEvent");
  }
}

void ROCmBuffer::synchronize() const {
  if (ready) {
    ready->synchronize();
  }
}

} // namespace spdl::rocm
