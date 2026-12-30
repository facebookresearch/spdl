/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/frames_metadata.h>
#include <libspdl/core/types.h>
#include <libspdl/cuda/storage.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace spdl::cuda {
// Defined in a private header of libspdl_cuda.
class ReadyEvent;

////////////////////////////////////////////////////////////////////////////////
// Buffer
////////////////////////////////////////////////////////////////////////////////

/// Contiguous array data on a CUDA device.
///
/// CUDABuffer represents a multi-dimensional array in CUDA device memory
/// with shape and data type information. Used for GPU-accelerated
/// media processing.
struct CUDABuffer {
  /// CUDA device index.
  int device_index;
  /// Storage backing the buffer data on GPU.
  CUDAStoragePtr storage;

  /// Shape of the buffer (dimensions).
  std::vector<size_t> shape;

  /// Element class (Int, UInt, or Float).
  core::ElemClass elem_class = core::ElemClass::UInt;

  /// Size of each element in bytes.
  size_t depth = sizeof(uint8_t);

  /// Get pointer to the buffer data.
  ///
  /// @return Pointer to device data.
  void* data();

  /// Get pointer to the buffer data (const version).
  ///
  /// @return Pointer to device data.
  void* data() const;

  /// Get the CUDA stream associated with this buffer.
  ///
  /// @return CUDA stream handle.
  uintptr_t get_cuda_stream() const;

  /// Optional event recorded after the device work that writes the buffer.
  /// When set, consumers wait for this event instead of the buffer's stream.
  std::shared_ptr<ReadyEvent> ready_event{};

  /// Metadata of the frames, if the producer provides it (e.g. the decoders
  /// of `CudaVideoDecoders`).
  core::FramesMetadataPtr metadata{};

  /// Make `stream` wait on the device until the buffer is ready.
  ///
  /// If the buffer has a ready event, `stream` waits for it. Otherwise, if
  /// `stream` differs from the buffer's stream, it waits for the work enqueued
  /// so far on the buffer's stream.
  ///
  /// @param stream CUDA stream handle of the consumer.
  void wait_ready(uintptr_t stream) const;

  /// Block the calling thread until the buffer is ready. The thread sleeps
  /// while it waits.
  void synchronize() const;
};

/// Unique pointer to a CUDABuffer.
using CUDABufferPtr = std::unique_ptr<CUDABuffer>;

////////////////////////////////////////////////////////////////////////////////
// Factory functions
////////////////////////////////////////////////////////////////////////////////

/// Create a CUDA buffer with specified shape and data type.
///
/// @param shape Dimensions of the buffer.
/// @param cfg CUDA configuration including device index and stream.
/// @param elem_class Element class (Int, UInt, or Float).
/// @param depth Size of each element in bytes.
/// @return CUDABuffer instance.
[[nodiscard]] CUDABufferPtr cuda_buffer(
    const std::vector<size_t>& shape,
    const CUDAConfig& cfg,
    spdl::core::ElemClass elem_class = spdl::core::ElemClass::UInt,
    size_t depth = sizeof(uint8_t));

} // namespace spdl::cuda
