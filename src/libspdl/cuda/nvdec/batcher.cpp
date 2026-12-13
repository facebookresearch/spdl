/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvdec/batcher.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/cuda/detail/utils.h"

#include <cuda.h>

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace spdl::cuda {
namespace {
CUstream get_stream(const CUDAConfig& config) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  return reinterpret_cast<CUstream>(config.stream);
}

size_t frame_bytes(const CUDABuffer& buffer) {
  return std::accumulate(
             buffer.shape.begin() + 1,
             buffer.shape.end(),
             size_t{1},
             std::multiplies<>()) *
      buffer.depth;
}
} // namespace

FrameBatcher::FrameBatcher(const CUDAConfig& config, size_t num_frames)
    : config_(config), num_frames_(num_frames) {
  if (num_frames == 0) {
    throw std::invalid_argument("`num_frames` must be positive.");
  }
}

CUDABuffer FrameBatcher::finish() {
  current_->shape[0] = std::exchange(filled_, 0);
  current_->metadata =
      std::make_shared<spdl::core::FramesMetadata>(spdl::core::FramesMetadata{
          .pts = std::exchange(pts_, {}), .time_base = time_base_});
  auto ret = std::move(*current_);
  current_.reset();
  return ret;
}

std::vector<CUDABuffer> FrameBatcher::push(const CUDABuffer& frames) {
  std::vector<CUDABuffer> ret;
  if (frames.shape.empty() || frames.shape[0] == 0) {
    return ret;
  }
  if (frames.device_index != config_.device_index) {
    throw std::invalid_argument(
        spdl::core::detail::format(
            "The frames are on device {}, not on device {}.",
            frames.device_index,
            config_.device_index));
  }
  if (current_ &&
      !std::equal(
          frames.shape.begin() + 1,
          frames.shape.end(),
          current_->shape.begin() + 1,
          current_->shape.end())) {
    throw std::runtime_error("The frame shape changed within a batch.");
  }
  if (frames.metadata) {
    time_base_ = frames.metadata->time_base;
  }
  detail::CUDAContextPushGuard guard{config_.device_index};
  auto stream = get_stream(config_);
  frames.wait_ready(config_.stream);
  // On an error, the copies already enqueued must finish before `frames` and
  // the batches are released.
  try {
    const size_t bytes = frame_bytes(frames);
    const auto* src = static_cast<const uint8_t*>(frames.data());
    for (size_t i = 0, n = frames.shape[0]; i < n;) {
      if (!current_) {
        auto shape = frames.shape;
        shape[0] = num_frames_;
        current_ = cuda_buffer(shape, config_, frames.elem_class, frames.depth);
      }
      const size_t count = std::min(n - i, num_frames_ - filled_);
      auto* dst = static_cast<uint8_t*>(current_->data()) + filled_ * bytes;
      CHECK_CU(
          cuMemcpyAsync(
              (CUdeviceptr)dst,
              (CUdeviceptr)(src + i * bytes),
              count * bytes,
              stream),
          "Failed to copy frames into a batch.");
      if (frames.metadata) {
        const auto& pts = frames.metadata->pts;
        pts_.insert(pts_.end(), pts.begin() + i, pts.begin() + i + count);
      }
      i += count;
      filled_ += count;
      if (filled_ == num_frames_) {
        ret.push_back(finish());
      }
    }
  } catch (...) {
    (void)cuStreamSynchronize(stream);
    throw;
  }
  // The returned batches are complete, and `frames` can be released.
  CHECK_CU(cuStreamSynchronize(stream), "Failed to synchronize the stream.");
  return ret;
}

std::optional<CUDABuffer> FrameBatcher::flush() {
  if (!current_) {
    return std::nullopt;
  }
  return finish();
}

CUDABuffer copy_frames(const CUDABuffer& frames, const CUDAConfig& config) {
  if (frames.device_index != config.device_index) {
    throw std::invalid_argument(
        spdl::core::detail::format(
            "The frames are on device {}, not on device {}.",
            frames.device_index,
            config.device_index));
  }
  detail::CUDAContextPushGuard guard{config.device_index};
  auto stream = get_stream(config);
  frames.wait_ready(config.stream);
  auto ret = cuda_buffer(frames.shape, config, frames.elem_class, frames.depth);
  ret->metadata = frames.metadata;
  const size_t bytes =
      frames.shape.empty() ? 0 : frames.shape[0] * frame_bytes(frames);
  CHECK_CU(
      cuMemcpyAsync(
          (CUdeviceptr)ret->data(), (CUdeviceptr)frames.data(), bytes, stream),
      "Failed to copy frames.");
  CHECK_CU(cuStreamSynchronize(stream), "Failed to synchronize the stream.");
  return std::move(*ret);
}

} // namespace spdl::cuda
