/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/stream.h"

#include <libspdl/cuda/nvdec/decoders.h>

#include "libspdl/core/detail/logging.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/codec.h"

#include <exception>
#include <stdexcept>
#include <utility>

namespace spdl::cuda::detail {
namespace {
// The per-thread default stream.
constexpr uintptr_t kPerThreadDefaultStream = 0x2;

CUstream to_stream(uintptr_t stream) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  return reinterpret_cast<CUstream>(stream);
}

// Leak a decoder that cannot be destroyed safely, because the CUDA context
// cannot be made current.
void leak(std::optional<PooledDecoder>& decoder) noexcept {
  if (decoder) {
    (void)decoder->decoder.release();
    (void)decoder->lock.release();
    decoder.reset();
  }
}
} // namespace

////////////////////////////////////////////////////////////////////////////////
// StagedOutput
////////////////////////////////////////////////////////////////////////////////

size_t StagedOutput::frame_bytes() const {
  return get_frame_bytes(format, width, height);
}

void free_staged(StagedOutput& out, CUstream stream) noexcept {
  if (!out.data) {
    return;
  }
  if (auto status = cuMemFreeAsync(out.data, stream); status != CUDA_SUCCESS) {
    SPDL_LOG(WARNING)
        << "Failed to free the staging memory of a stream output ("
        << get_error_name(status) << ")";
  }
  out.data = 0;
}

////////////////////////////////////////////////////////////////////////////////
// StreamOutputs
////////////////////////////////////////////////////////////////////////////////

StreamOutputs::StreamOutputs(
    std::shared_ptr<const CUDAConfig> config,
    std::shared_ptr<ReadyEvent> ready,
    std::vector<StagedOutput> staged)
    : config_(std::move(config)),
      ready_(std::move(ready)),
      staged_(std::move(staged)) {}

StreamOutputs::~StreamOutputs() {
  bool any = false;
  for (const auto& out : staged_) {
    any |= out.data != 0;
  }
  if (!any) {
    return;
  }
  // Not read: free after the lane's writes.
  try {
    CUDAContextPushGuard guard{config_->device_index};
    auto stream = to_stream(kPerThreadDefaultStream);
    ready_->wait_on(stream);
    for (auto& out : staged_) {
      free_staged(out, stream);
    }
  } catch (const std::exception& e) {
    SPDL_LOG(WARNING)
        << "Failed to free the staging memory of a stream output: " << e.what();
  }
}

std::vector<CUDABuffer> StreamOutputs::take() {
  std::lock_guard<std::mutex> lock{mutex_};
  if (buffers_) {
    return *buffers_;
  }
  std::vector<CUDABuffer> ret;
  CUDAContextPushGuard guard{config_->device_index};
  // With the per-thread default stream, the copies go to the calling thread's
  // one, which is the stream its later work is ordered on.
  auto stream = to_stream(config_->stream);
  ready_->wait_on(stream);
  try {
    for (auto& out : staged_) {
      if (out.frames == 0) {
        continue;
      }
      auto buffer = cuda_buffer(
          get_output_shape(out.format, out.frames, out.width, out.height),
          *config_);
      buffer->metadata = std::make_shared<spdl::core::FramesMetadata>(
          spdl::core::FramesMetadata{
              .pts = out.pts, .time_base = out.time_base});
      CHECK_CU(
          cuMemcpyAsync(
              (CUdeviceptr)buffer->data(),
              out.data,
              out.frames * out.frame_bytes(),
              stream),
          "Failed to copy the frames of a stream output.");
      ret.push_back(std::move(*buffer));
    }
  } catch (...) {
    // The staging memory is kept for a retry, and freed by the destructor on
    // another stream: wait for the copies already enqueued from it.
    (void)cuStreamSynchronize(stream);
    throw;
  }
  for (auto& out : staged_) {
    free_staged(out, stream);
  }
  buffers_ = ret;
  return ret;
}

////////////////////////////////////////////////////////////////////////////////
// StreamChunk
////////////////////////////////////////////////////////////////////////////////

StreamChunk::StreamChunk(
    std::shared_ptr<StreamState> stream_,
    std::optional<spdl::core::CompletionQueue> queue,
    bool flush_)
    : stream(std::move(stream_)), future(std::move(queue)), flush(flush_) {}

////////////////////////////////////////////////////////////////////////////////
// StreamState
////////////////////////////////////////////////////////////////////////////////

StreamState::StreamState(
    spdl::core::CodecID codec_id_,
    std::string codec_name_,
    spdl::core::ColorTags container_color_,
    const CudaStreamOptions& options,
    std::shared_ptr<const CUDAConfig> config_,
    std::function<void(PooledDecoder)> give_back_)
    : codec_id(codec_id_),
      codec_name(std::move(codec_name_)),
      codec(convert_codec_id(codec_id_)),
      format(options.format),
      crop(options.crop),
      scale_width(options.scale_width),
      scale_height(options.scale_height),
      odd_size(options.odd_size),
      color_matrix(options.color_matrix),
      color_range(options.color_range),
      container_color(container_color_),
      max_frames(options.max_frames),
      config(std::move(config_)),
      give_back(std::move(give_back_)) {}

StreamState::~StreamState() {
  if (!release_mapped()) {
    leak(decoder);
  }
  if (decoder && give_back) {
    // A destructor must not throw (e.g. failing to push the CUDA context
    // while shutting down).
    try {
      give_back(std::move(*decoder));
    } catch (const std::exception& e) {
      SPDL_LOG(WARNING) << "Failed to return the decoder of a stream: "
                        << e.what();
    }
  }
}

bool StreamState::release_mapped() noexcept {
  if (!mapped) {
    return true;
  }
  try {
    CUDAContextPushGuard guard{config->device_index};
    mapped->release();
    return true;
  } catch (const std::exception& e) {
    SPDL_LOG(WARNING) << "Failed to make the CUDA context current to unmap the "
                      << "frames of a stream. Its decoder is leaked: "
                      << e.what();
    mapped->abandon();
    return false;
  }
}

void StreamState::submit(DecodeJobPtr job, JobQueue& queue) {
  std::lock_guard<std::mutex> lock{mutex_};
  if (ended_) {
    throw std::runtime_error("The stream has been flushed.");
  }
  if (job->chunk && job->chunk->flush) {
    ended_ = true;
  }
  if (running_) {
    pending_.push_back(std::move(job));
    return;
  }
  if (!queue.push(std::move(job))) {
    throw std::runtime_error("The decoders have been shut down.");
  }
  running_ = true;
}

void StreamState::chunk_done(JobQueue& queue) {
  std::deque<DecodeJobPtr> failed;
  {
    std::lock_guard<std::mutex> lock{mutex_};
    if (pending_.empty()) {
      running_ = false;
      return;
    }
    auto next = std::move(pending_.front());
    pending_.pop_front();
    if (queue.push(next)) {
      return;
    }
    // Shut down: the queued chunks will not run.
    failed.push_back(std::move(next));
    failed.insert(
        failed.end(),
        std::make_move_iterator(pending_.begin()),
        std::make_move_iterator(pending_.end()));
    pending_.clear();
    running_ = false;
  }
  auto error = std::make_exception_ptr(
      std::runtime_error("The decoders have been shut down."));
  for (auto& job : failed) {
    job->chunk->future.set_error(error);
  }
}

void StreamState::fail(std::exception_ptr e) {
  std::lock_guard<std::mutex> lock{mutex_};
  if (!error_) {
    error_ = std::move(e);
  }
}

std::exception_ptr StreamState::error() {
  std::lock_guard<std::mutex> lock{mutex_};
  return error_;
}

std::optional<PooledDecoder> StreamState::reclaim() noexcept {
  std::lock_guard<std::mutex> lock{mutex_};
  if (!error_) {
    error_ = std::make_exception_ptr(
        std::runtime_error("The decoders have been shut down."));
  }
  if (!release_mapped()) {
    leak(decoder);
  }
  return std::exchange(decoder, std::nullopt);
}

} // namespace spdl::cuda::detail
