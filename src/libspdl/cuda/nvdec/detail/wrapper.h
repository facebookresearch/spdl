/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include <cuda.h>
#include <nvcuvid.h>

namespace spdl::cuda::detail {

struct CUvideoparserDeleter {
  using DestroyFn = decltype(&cuvidDestroyVideoParser);

  DestroyFn destroy = cuvidDestroyVideoParser;

  void operator()(CUvideoparser p) const;
};

using CUvideoparserPtr =
    std::unique_ptr</* *CUvideoparser */ void, CUvideoparserDeleter>;

struct CUvideodecoderDeleter {
  using DestroyFn = decltype(&cuvidDestroyDecoder);

  DestroyFn destroy = cuvidDestroyDecoder;

  void operator()(void* p) const;
};

using CUvideodecoderPtr =
    std::unique_ptr</* *CUvideodecoder */ void, CUvideodecoderDeleter>;

struct CUvideoctxlockDeleter {
  using DestroyFn = decltype(&cuvidCtxLockDestroy);

  DestroyFn destroy = cuvidCtxLockDestroy;

  void operator()(void* p) const;
};

using CUvideoctxlockPtr =
    std::unique_ptr</* *CUvideoctxlock */ void, CUvideoctxlockDeleter>;

// Frames mapped with `cuvidMapVideoFrame` whose reads are still in flight on a
// CUDA stream.
//
// The reads of a mapped frame (copy or color conversion) are enqueued
// asynchronously. `cuvidUnmapVideoFrame` returns the output surface to the
// decoder, which may then write the next frame into it, so a frame is unmapped
// only after the event recorded behind its reads has completed. Keeping up to
// `CUVIDDECODECREATEINFO::ulNumOutputSurfaces` frames mapped lets the host move
// on to the next frame without waiting for the reads.
//
// Events and mappings belong to the CUDA context of the decoder, so the
// methods must be called with that context current.
class MappedFrames {
  struct Entry {
    CUdeviceptr frame;
    CUevent event;
  };
  CUvideodecoder decoder_ = nullptr;
  std::deque<Entry> mapped_;
  std::vector<CUevent> idle_events_;
  int64_t copy_wait_ns_ = 0;
  bool failed_ = false;

  void unmap_oldest();
  CUresult track(CUresult status);

 public:
  MappedFrames() = default;
  MappedFrames(const MappedFrames&) = delete;
  MappedFrames& operator=(const MappedFrames&) = delete;
  MappedFrames(MappedFrames&&) = delete;
  MappedFrames& operator=(MappedFrames&&) = delete;
  ~MappedFrames();

  // Map a decoded picture. Before mapping, waits for the reads of the oldest
  // mapped frames until fewer than `capacity` frames remain mapped.
  //
  // The returned frame must be passed to either `release_after` or `unmap_now`.
  CUdeviceptr map(
      CUvideodecoder decoder,
      int picture_index,
      CUVIDPROCPARAMS* proc_params,
      unsigned int* pitch,
      size_t capacity);

  // Keep `frame` mapped until the work enqueued so far on `stream` completes.
  void release_after(CUdeviceptr frame, CUstream stream);

  // Unmap `frame` immediately, after waiting for `stream`. Used on error paths.
  void unmap_now(CUdeviceptr frame, CUstream stream) noexcept;

  // Wait for all the pending reads and unmap every frame.
  void unmap_all();

  // Unmap every frame and destroy the events. Errors are logged.
  void release() noexcept;

  // Total time `map` waited for the reads of older frames because `capacity`
  // frames were mapped.
  int64_t copy_wait_ns() const {
    return copy_wait_ns_;
  }

  // Forget the mappings and events without calling the driver. Used when the
  // owning context cannot be made current.
  void abandon() noexcept;

  bool empty() const {
    return mapped_.empty();
  }

  // Whether a map or unmap failed since the last `clear_failed`. The driver
  // may leave the decoder unusable then: after an out-of-memory error, its
  // surfaces may be partly freed, and mapping another frame crashes.
  bool failed() const {
    return failed_;
  }
  void clear_failed() {
    failed_ = false;
  }
};

} // namespace spdl::cuda::detail
