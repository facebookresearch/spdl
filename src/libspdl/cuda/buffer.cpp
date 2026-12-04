/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/buffer.h>

#include "libspdl/cuda/detail/event.h"
#include "libspdl/cuda/detail/utils.h"

namespace spdl::cuda {

////////////////////////////////////////////////////////////////////////////////
// CUDABuffer
////////////////////////////////////////////////////////////////////////////////
void* CUDABuffer::data() {
  return storage->data();
}

void* CUDABuffer::data() const {
  return storage->data();
}

uintptr_t CUDABuffer::get_cuda_stream() const {
  return static_cast<uintptr_t>(
      (static_cast<CUDAStorage*>(storage.get()))->stream_);
}

// Without a ready event, the buffer's stream is resolved on the calling
// thread, as for `__cuda_array_interface__`. The per-thread default stream is
// thread-relative, so such a buffer must be consumed on the thread that wrote
// it; buffers written by other threads carry a ready event.
void CUDABuffer::wait_ready(uintptr_t stream) const {
  if (!ready_event && stream == get_cuda_stream()) {
    return;
  }
  detail::CUDAContextPushGuard guard{device_index};
  if (ready_event) {
    ready_event->wait_on(reinterpret_cast<CUstream>(stream));
    return;
  }
  ReadyEvent event{device_index};
  event.record(reinterpret_cast<CUstream>(get_cuda_stream()));
  event.wait_on(reinterpret_cast<CUstream>(stream));
}

void CUDABuffer::synchronize() const {
  detail::CUDAContextPushGuard guard{device_index};
  if (ready_event) {
    ready_event->synchronize();
    return;
  }
  CHECK_CU(
      cuStreamSynchronize(reinterpret_cast<CUstream>(get_cuda_stream())),
      "Failed to synchronize the stream of the buffer.");
}

////////////////////////////////////////////////////////////////////////////////
// Factory functions
////////////////////////////////////////////////////////////////////////////////
namespace {
inline size_t prod(const std::vector<size_t>& shape) {
  size_t val = 1;
  for (auto& v : shape) {
    val *= v;
  }
  return val;
}
} // namespace

CUDABufferPtr cuda_buffer(
    const std::vector<size_t>& shape,
    const CUDAConfig& cfg,
    spdl::core::ElemClass elem_class,
    size_t depth) {
  return std::make_unique<CUDABuffer>(
      cfg.device_index,
      std::make_shared<CUDAStorage>(depth * prod(shape), cfg),
      shape,
      elem_class,
      depth);
}

} // namespace spdl::cuda
