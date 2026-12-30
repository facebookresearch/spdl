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
#include "libspdl/cuda/nvdec/detail/admission.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace spdl::cuda::detail {

struct StreamChunk;
struct SplitClip;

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
  // The frames of the time window to output (non-decreasing); all if
  // empty.
  std::vector<int64_t> frame_indices;
  // Set when `frame_indices` needs only some decoding groups: the packet
  // ranges to decode (sorted, disjoint, each starting at a keyframe decoding
  // can start from), and the presentation timestamps of the selected frames,
  // which identify them since the frames of the other groups are not output.
  std::vector<std::pair<size_t, size_t>> ranges;
  std::vector<int64_t> selected_pts;
  // The number of selected frames each range outputs.
  std::vector<size_t> range_frames;
  // The output position of each frame in decoding order, when the frames
  // were selected out of order (`frame_indices` is sorted for decoding);
  // empty if the output order is the decoding order. See
  // `core::sort_frame_indices`.
  std::vector<size_t> output_slots;
  // Set for a part of a clip whose ranges are decoded on several lanes: the
  // state shared by the parts, and the output slot of the part's first frame.
  // The packets, the output and the future are those of the clip.
  std::shared_ptr<SplitClip> split;
  size_t first_slot = 0;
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
  // The engine load of the job while it runs (see `get_picture_load`).
  int64_t load = 0;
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

// A clip decoded as several parts, on several lanes. The lane that completes
// the last part completes the clip.
struct SplitClip {
  // The clip: its packets, output and future. It is not queued.
  DecodeJobPtr clip;
  std::mutex mutex;
  size_t remaining = 0;
  std::exception_ptr error;
  // The pts of the output frames, by slot.
  std::vector<int64_t> pts;
  // Recorded on each lane's stream after its part is written.
  std::vector<std::shared_ptr<ReadyEvent>> done;
};

// The packets and the output of a clip, or of the clip of a part.
const spdl::core::VideoPackets& get_packets(const DecodeJob& job);
uint8_t* get_output_data(const DecodeJob& job);
// The output slots of the job's clip (the clip of a split part).
const std::vector<size_t>& get_output_slots(const DecodeJob& job);

// FIFO of submitted jobs, shared by the lanes.
class JobQueue {
  mutable std::mutex mutex_;
  std::optional<Admission> admission_;
  std::condition_variable cv_;
  std::deque<DecodeJobPtr> jobs_;
  bool closed_ = false;
  // The lanes blocked in `pop`, for a job or for its admission.
  size_t waiting_ = 0;
  // The jobs popped and not done, and their load.
  size_t running_ = 0;
  int64_t running_load_ = 0;

 public:
  // Limit the jobs that run at once. Set before the lanes start. Without it,
  // every lane takes the next job as soon as it is free.
  void set_admission(Admission admission);

  // A function that splits a job into at most the given number of parts.
  using Split = std::function<std::vector<DecodeJobPtr>(DecodeJobPtr, size_t)>;

  // Push `job`, or the parts `split` returns, when the queue is empty and two
  // or more lanes could start a part now. The check and the push are atomic,
  // so concurrent callers do not split for the same idle lanes. Return false
  // if the queue is closed.
  bool push(DecodeJobPtr job, const Split& split = nullptr);
  // Block until the first job is available and admitted. Return nullptr when
  // the queue is closed and empty.
  DecodeJobPtr pop();
  // Called by the lane when a job from `pop` is finished.
  void done(const DecodeJob& job);
  void close();
  size_t size() const;
};

} // namespace spdl::cuda::detail
