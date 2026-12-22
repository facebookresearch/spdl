/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file buffer.h
/// @brief GPU memory and buffers on AMD GPUs.

#include <libspdl/core/frames_metadata.h>
#include <libspdl/core/storage.h>
#include <libspdl/core/types.h>
#include <libspdl/rocm/types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace spdl::rocm {

namespace detail {
class Event;
} // namespace detail

/// Device memory, from the user allocator of `ROCmConfig` or `hipMalloc`.
class ROCmStorage : public core::Storage {
  void* data_ = nullptr;
  rocm_deleter_fn deleter_;

 public:
  /// Allocates `size` bytes on the device of `cfg` (ordered on `stream`).
  ROCmStorage(size_t size, const ROCmConfig& cfg, uintptr_t stream);
  ROCmStorage(const ROCmStorage&) = delete;
  ROCmStorage& operator=(const ROCmStorage&) = delete;
  ROCmStorage(ROCmStorage&&) = delete;
  ROCmStorage& operator=(ROCmStorage&&) = delete;
  ~ROCmStorage() override;

  void* data() const override;
};

/// A contiguous N-D array on an AMD GPU, ready after the event it carries.
struct ROCmBuffer {
  /// HIP device index.
  int device_index{};
  /// The memory.
  std::shared_ptr<ROCmStorage> storage;
  /// Shape.
  std::vector<size_t> shape;
  /// Element class.
  core::ElemClass elem_class = core::ElemClass::UInt;
  /// Element size in bytes.
  size_t depth = sizeof(uint8_t);
  /// Recorded after the work that writes the buffer. Null if the data is
  /// ready.
  std::shared_ptr<detail::Event> ready;
  /// Metadata of the frames, if the producer provides it (e.g.
  /// `RocmVideoDecoders`).
  core::FramesMetadataPtr metadata{};

  /// Pointer to the data.
  void* data() const;

  /// Makes `stream` wait (on the device) until the data is ready.
  void wait_on(uintptr_t stream) const;

  /// Blocks the calling thread until the data is ready.
  void synchronize() const;
};

using ROCmBufferPtr = std::unique_ptr<ROCmBuffer>;

} // namespace spdl::rocm
