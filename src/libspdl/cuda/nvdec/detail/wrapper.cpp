/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/wrapper.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"

#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/utils.h"

#include <chrono>

#include <cuda.h>

#define WARN_IF_NOT_SUCCESS(expr, msg)                   \
  do {                                                   \
    auto __status = expr;                                \
    if (__status != CUDA_SUCCESS) {                      \
      SPDL_LOG(WARNING) << core::detail::format(         \
          "{} ({}: {})",                                 \
          msg,                                           \
          spdl::cuda::detail::get_error_name(__status),  \
          spdl::cuda::detail::get_error_desc(__status)); \
    }                                                    \
  } while (0)

namespace spdl::cuda::detail {

void CUvideoparserDeleter::operator()(CUvideoparser p) const {
  WARN_IF_NOT_SUCCESS(destroy(p), "Failed to destroy CUvideoparser.");
}

void CUvideodecoderDeleter::operator()(void* p) const {
  WARN_IF_NOT_SUCCESS(
      destroy(static_cast<CUvideodecoder>(p)),
      "Failed to destroy CUvideodecoder.");
}

void CUvideoctxlockDeleter::operator()(void* p) const {
  WARN_IF_NOT_SUCCESS(
      destroy(static_cast<CUvideoctxlock>(p)),
      "Failed to destroy CUvideoctxlock.");
}

////////////////////////////////////////////////////////////////////////////////
// MappedFrames
////////////////////////////////////////////////////////////////////////////////

MappedFrames::~MappedFrames() {
  release();
}

void MappedFrames::release() noexcept {
  // Best effort: a failure on one frame must not leak the others.
  for (auto [frame, event] : mapped_) {
    WARN_IF_NOT_SUCCESS(
        cuEventSynchronize(event), "Failed to wait for the frame copy.");
    WARN_IF_NOT_SUCCESS(
        cuvidUnmapVideoFrame(decoder_, frame), "Failed to unmap video frame.");
    WARN_IF_NOT_SUCCESS(cuEventDestroy(event), "Failed to destroy CUevent.");
  }
  mapped_.clear();
  for (auto event : idle_events_) {
    WARN_IF_NOT_SUCCESS(cuEventDestroy(event), "Failed to destroy CUevent.");
  }
  idle_events_.clear();
  decoder_ = nullptr;
}

CUresult MappedFrames::track(CUresult status) {
  if (status != CUDA_SUCCESS) {
    failed_ = true;
  }
  return status;
}

void MappedFrames::unmap_oldest() {
  auto [frame, event] = mapped_.front();
  {
    TRACE_EVENT("nvdec", "cuEventSynchronize");
    const auto t0 = std::chrono::steady_clock::now();
    // On failure the frame stays in the list, so `release` retries it.
    CHECK_CU(cuEventSynchronize(event), "Failed to wait for the frame copy.");
    copy_wait_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  }
  mapped_.pop_front();
  idle_events_.push_back(event);
  TRACE_EVENT("nvdec", "cuvidUnmapVideoFrame");
  CHECK_CU(
      track(cuvidUnmapVideoFrame(decoder_, frame)),
      "Failed to unmap video frame.");
}

CUdeviceptr MappedFrames::map(
    CUvideodecoder decoder,
    int picture_index,
    CUVIDPROCPARAMS* proc_params,
    unsigned int* pitch,
    size_t capacity) {
  if (decoder != decoder_) {
    unmap_all();
    decoder_ = decoder;
  }
  while (!mapped_.empty() && mapped_.size() >= capacity) {
    unmap_oldest();
  }
  CUdeviceptr frame = 0;
  TRACE_EVENT("nvdec", "cuvidMapVideoFrame");
  CHECK_CU(
      track(cuvidMapVideoFrame(
          decoder, picture_index, &frame, pitch, proc_params)),
      "Failed to map video frame.");
  return frame;
}

void MappedFrames::release_after(CUdeviceptr frame, CUstream stream) {
  CUevent event = nullptr;
  if (idle_events_.empty()) {
    if (auto status = cuEventCreate(&event, CU_EVENT_DISABLE_TIMING);
        status != CUDA_SUCCESS) {
      unmap_now(frame, stream);
      CHECK_CU(status, "Failed to create CUevent.");
    }
  } else {
    event = idle_events_.back();
    idle_events_.pop_back();
  }
  if (auto status = cuEventRecord(event, stream); status != CUDA_SUCCESS) {
    idle_events_.push_back(event);
    unmap_now(frame, stream);
    CHECK_CU(status, "Failed to record CUevent.");
  }
  mapped_.push_back({frame, event});
}

void MappedFrames::unmap_now(CUdeviceptr frame, CUstream stream) noexcept {
  WARN_IF_NOT_SUCCESS(
      cuStreamSynchronize(stream), "Failed to synchronize the stream.");
  WARN_IF_NOT_SUCCESS(
      track(cuvidUnmapVideoFrame(decoder_, frame)),
      "Failed to unmap video frame.");
}

void MappedFrames::unmap_all() {
  while (!mapped_.empty()) {
    unmap_oldest();
  }
}

void MappedFrames::abandon() noexcept {
  mapped_.clear();
  idle_events_.clear();
  decoder_ = nullptr;
}

} // namespace spdl::cuda::detail
