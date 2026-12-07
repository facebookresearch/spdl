/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/nvdec/decoder.h>
#include <libspdl/cuda/types.h>

#include <cuda.h>

#include <deque>

namespace spdl::cuda::detail {

/// Enqueues the copy (NV12) or the color conversion (RGB/BGR) of one decoded
/// NV12 frame of `width` x `height` pixels at `src` (with `pitch` bytes per
/// row) into `dst`, on `stream`. The destination layout is `[height*1.5,
/// width]` for NV12 and `[3, height, width]` for RGB/BGR.
void write_frame(
    CUstream stream,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height);

/// Batches decoded video frames into contiguous CUDA buffers.
///
/// FrameBuffer accumulates individual decoded frames from NVDEC into
/// fixed-size batched buffers. Each buffer holds a configurable number
/// of frames arranged contiguously in device memory. When a buffer fills,
/// it moves to an internal queue for retrieval.
///
/// The frame data is stored with layout
/// - NV12: [num_frames, height + height/2, width]
/// - RGB/BGR (planar): [num_frames, 3, height, width]
///
/// RGB/BGR frames are converted directly from the decoder's output surface,
/// so no intermediate NV12 copy is made.
///
/// This class is non-copyable and non-movable to ensure safe buffer
/// management.
class FrameBuffer {
  std::deque<CUDABufferPtr> queue_{};
  CUDABufferPtr current_{};
  size_t idx_ = 0;

  std::vector<size_t> shape_;
  size_t width_;
  size_t height_;
  CUDAConfig cfg_;
  NvDecOutputFormat format_;
  // When true, a full buffer grows instead of moving to the queue, so that
  // all the frames end up in one buffer.
  bool growable_;
  // The unit of the pts, and the pts of the frames of the current buffer.
  core::Rational time_base_;
  std::vector<int64_t> pts_;

  size_t frame_bytes() const;
  void grow();
  // Move the current buffer to the queue, with the metadata of its frames.
  void finish_current();

 public:
  FrameBuffer(
      size_t num_frames,
      size_t width,
      size_t height,
      const CUDAConfig& cfg,
      NvDecOutputFormat format = NvDecOutputFormat::NV12,
      bool growable = false,
      core::Rational time_base = {0, 1});

  // Disable copy semantics
  FrameBuffer(const FrameBuffer&) = delete;
  FrameBuffer& operator=(const FrameBuffer&) = delete;

  // Disable move semantics
  FrameBuffer(FrameBuffer&&) = delete;
  FrameBuffer& operator=(FrameBuffer&&) = delete;

  ~FrameBuffer() = default;

  /// Returns whether the buffer queue is empty.
  ///
  /// @return true if no completed buffers are available, false otherwise
  bool empty() const;

  /// Enqueues the copy (or color conversion) of a decoded frame into the
  /// current batch buffer on the stream of the CUDA config. The operation is
  /// asynchronous.
  ///
  /// Frames are accumulated until the batch is full (num_frames reached).
  /// When full, the buffer is moved to the queue for retrieval via pop().
  ///
  /// @param ptr Device pointer to the source frame data in NV12 format
  /// @param pitch Source memory pitch (stride) in bytes
  /// @param pts Presentation timestamp of the frame
  void push(void* ptr, size_t pitch, int64_t pts);

  /// Retrieves and removes a completed buffer from the queue.
  ///
  /// @return A CUDABufferPtr containing a batch of frames
  /// @throws std::runtime_error if the queue is empty
  CUDABufferPtr pop();

  /// Flushes the current buffer to the queue, adjusting its shape to reflect
  /// the actual number of frames pushed.
  ///
  /// If the current buffer is empty (no frames pushed), does nothing.
  /// After flushing, the current buffer is reset.
  void flush();
};

} // namespace spdl::cuda::detail
