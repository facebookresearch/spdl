/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/future.h>
#include <libspdl/core/packets.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/nvdec/types.h>
#include <libspdl/cuda/types.h>

#include "libspdl/cuda/detail/event.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace spdl::cuda::detail {

struct StreamChunk;

// The size of one output frame in `format`, and the shape of `num_frames`
// frames: `[N, H*3/2, W]` for NV12, `[N, 3, H, W]` for RGB and BGR.
size_t get_frame_bytes(NvDecOutputFormat format, size_t width, size_t height);
std::vector<size_t> get_output_shape(
    NvDecOutputFormat format,
    size_t num_frames,
    size_t width,
    size_t height);

// One submitted clip, or one chunk of a stream (`chunk`).
//
// Its future is completed by a lane thread in C++ only, so lanes never need
// the Python GIL. Waiters, and the event loop reading a completion queue,
// convert the result to Python objects.
struct DecodeJob {
  spdl::core::VideoPacketsPtr packets;
  const NvDecOutputFormat format;
  // Allocated by the submitting thread on the consumer stream.
  CUDABufferPtr output;
  // Recorded on the consumer stream after the allocation.
  std::shared_ptr<ReadyEvent> alloc_event;
  // The consumer stream (the stream of the CUDA config).
  const uintptr_t consumer_stream;
  // Frame size and the maximum number of frames the output holds.
  const size_t width;
  const size_t height;
  const size_t max_frames;
  // Completed by the lane; pushes its ID to the caller's completion queue,
  // if any. The job keeps the result alive until the job is released on a
  // caller thread.
  spdl::core::Future<CUDABuffer> future;
  // The frames of the time window to output (strictly increasing); all if
  // empty.
  std::vector<int64_t> frame_indices;
  // Set when `frame_indices` needs only some decoding groups: the packet
  // ranges to decode (sorted, disjoint, each starting at a keyframe decoding
  // can start from), and the presentation timestamps of the selected frames,
  // which identify them since the frames of the other groups are not output.
  std::vector<std::pair<size_t, size_t>> ranges;
  std::vector<int64_t> selected_pts;
  // Crop and scale of the output; see `CudaDecodeOptions`.
  CropArea crop{};
  int scale_width = -1;
  int scale_height = -1;
  OddSize odd_size = OddSize::Crop;
  // The RGB/BGR conversion; see `CudaDecodeOptions`. `container_color` holds
  // the tags of the clip's (or the stream's) codec.
  spdl::core::ColorMatrix color_matrix = spdl::core::ColorMatrix::Auto;
  spdl::core::ColorRange color_range = spdl::core::ColorRange::Auto;
  spdl::core::ColorTags container_color{};
  // When the job entered the queue of the lanes.
  std::chrono::steady_clock::time_point queued_at{};
  // Set for a chunk of a stream, whose result is the chunk's future instead
  // of `future`.
  std::shared_ptr<StreamChunk> chunk;

  DecodeJob(
      spdl::core::VideoPacketsPtr packets,
      NvDecOutputFormat format,
      uintptr_t consumer_stream,
      size_t width,
      size_t height,
      size_t max_frames,
      std::optional<spdl::core::CompletionQueue> queue);
};

using DecodeJobPtr = std::shared_ptr<DecodeJob>;

// FIFO of submitted jobs, shared by the lanes.
class JobQueue {
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<DecodeJobPtr> jobs_;
  bool closed_ = false;

 public:
  // Return false if the queue is closed.
  bool push(DecodeJobPtr job);
  // Block until a job is available. Return nullptr when the queue is closed
  // and empty.
  DecodeJobPtr pop();
  void close();
  size_t size() const;
};

} // namespace spdl::cuda::detail
