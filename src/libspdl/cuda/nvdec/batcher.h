/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/types.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace spdl::cuda {

/// Copy `frames` into a buffer allocated with the allocator of `config`, on
/// its stream, with the same metadata. The copy is complete on return.
CUDABuffer copy_frames(const CUDABuffer& frames, const CUDAConfig& config);

/// Collects buffers of frames (e.g. the outputs of a `CudaStream`, whose
/// number of frames varies) into batches of exactly `num_frames` frames.
///
/// The batches are allocated with the allocator of `config`, and the frames
/// are copied into them on its stream. Like the batches of
/// `NvDecDecoder::streaming_decode_packets`, a returned batch is complete: the
/// copies have finished.
class FrameBatcher {
  CUDAConfig config_;
  size_t num_frames_;
  CUDABufferPtr current_{};
  size_t filled_ = 0;
  std::vector<int64_t> pts_{};
  spdl::core::Rational time_base_{0, 1};

  CUDABuffer finish();

 public:
  FrameBatcher(const CUDAConfig& config, size_t num_frames);

  /// Append the frames of `frames` (`[N, ...]`, the same frame shape for
  /// every call). Returns the batches they complete.
  std::vector<CUDABuffer> push(const CUDABuffer& frames);

  /// Return the frames appended since the last full batch, if any.
  std::optional<CUDABuffer> flush();
};

} // namespace spdl::cuda
