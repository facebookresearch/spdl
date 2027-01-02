/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/cuda/nvdec/detail/wrapper.h"

#include <cuda.h>
#include <cuviddec.h>
#include <nvcuvid.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

namespace spdl::cuda::detail {

// The primary CUDA context of a device and its cached decoder capabilities.
class DeviceState {
  const int device_index_;
  CUdevice device_{};
  CUcontext ctx_ = nullptr;
  std::mutex mutex_;
  std::vector<CUVIDDECODECAPS> caps_;

 public:
  explicit DeviceState(int device_index);
  ~DeviceState();
  DeviceState(const DeviceState&) = delete;
  DeviceState& operator=(const DeviceState&) = delete;
  DeviceState(DeviceState&&) = delete;
  DeviceState& operator=(DeviceState&&) = delete;

  int device_index() const {
    return device_index_;
  }
  CUcontext context() const {
    return ctx_;
  }
  // `cuvidGetDecoderCaps`, cached. The calling thread must have the context
  // current.
  CUVIDDECODECAPS get_caps(
      cudaVideoCodec codec,
      cudaVideoChromaFormat chroma,
      unsigned int bit_depth_minus8);
};

// An NVDEC decoder with its context lock and creation parameters.
struct PooledDecoder {
  CUvideoctxlockPtr lock;
  CUvideodecoderPtr decoder;
  CUVIDDECODECREATEINFO info{};
  // Estimated device memory of the decode and output surfaces.
  size_t bytes = 0;
  // Frames mapped since the last reconfiguration, up to the number of output
  // surfaces. After `cuvidReconfigureDecoder`, the driver resizes an output
  // surface when it maps a frame into it, but only until no frame is mapped:
  // the surfaces not used by then keep their old size, and a frame mapped
  // into one later is laid out for the old size. A decoder released with
  // fewer maps than output surfaces is reconfigured again at its next use.
  size_t maps_since_reconfigure = SIZE_MAX;
  // A decode or reconfiguration failed. The driver may leave the decoder
  // unusable (e.g. partly freed surfaces after an out-of-memory error), so it
  // is destroyed instead of reused.
  bool broken = false;
};

// Destroys decoders on a background thread. Destroying an NVDEC decoder takes
// hundreds of milliseconds, which must not stall decoding.
class Destroyer {
  CUcontext ctx_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<PooledDecoder> queue_;
  std::atomic<size_t> pending_{0};
  std::atomic<int64_t> destroy_ns_{0};
  // Declared last, so it is stopped and joined before the members it uses
  // are destroyed.
  std::jthread thread_;

  void run(const std::stop_token& stop);

 public:
  explicit Destroyer(CUcontext ctx);
  // Destroys everything still queued.
  ~Destroyer() = default;
  Destroyer(const Destroyer&) = delete;
  Destroyer& operator=(const Destroyer&) = delete;
  Destroyer(Destroyer&&) = delete;
  Destroyer& operator=(Destroyer&&) = delete;

  void push(PooledDecoder decoder);
  size_t pending() const {
    return pending_;
  }
  // Total time spent in `cuvidDestroyDecoder`.
  int64_t destroy_ns() const {
    return destroy_ns_;
  }
};

// The default sizes new decoders are created at.
std::vector<std::pair<int, int>> default_size_buckets();

// Decoders kept for reuse, shared by all lanes of a device.
//
// A decoder can decode any stream of its codec, chroma format, bit depth and
// deinterlacing mode up to its maximum size, after `cuvidReconfigureDecoder`,
// which takes microseconds. So a lease picks the smallest idle decoder that is
// large enough, and a new decoder is created only when there is none.
class DecoderPool {
  Destroyer& destroyer_;
  const std::vector<std::pair<int, int>> buckets_;
  const std::optional<size_t> max_memory_bytes_;

  mutable std::mutex mutex_;
  // Most recently used first.
  std::list<PooledDecoder> idle_;
  size_t idle_bytes_ = 0;
  size_t leased_ = 0;
  size_t leased_bytes_ = 0;

  std::atomic<int64_t> hits_{0};
  std::atomic<int64_t> misses_{0};
  std::atomic<int64_t> evictions_{0};
  std::atomic<int64_t> create_ns_{0};

  void evict_locked();

 public:
  DecoderPool(
      Destroyer& destroyer,
      std::vector<std::pair<int, int>> buckets,
      std::optional<size_t> max_memory_bytes);

  // Lease a decoder for `fmt`. Reuses the smallest compatible idle decoder,
  // or creates one at the size bucket of `fmt`. The calling thread must have
  // the context current.
  PooledDecoder lease(
      const CUVIDEOFORMAT& fmt,
      const CUVIDDECODECAPS& caps,
      cudaVideoSurfaceFormat output_format,
      unsigned int num_output_surfaces);

  void release(PooledDecoder decoder);

  // Destroy a leased decoder in the background instead of reusing it.
  void discard(PooledDecoder decoder);

  // Hand every idle decoder to the destroyer.
  void clear();

  struct Stats {
    int64_t decoders = 0;
    int64_t idle_decoders = 0;
    int64_t memory_bytes = 0;
    int64_t hits = 0;
    int64_t misses = 0;
    int64_t evictions = 0;
    // Total time spent in `cuvidCreateDecoder`.
    int64_t create_ns = 0;
  };
  Stats stats() const;
};

// Whether `info` was created for streams like `fmt`, at least as large and
// with enough decode surfaces. A leased decoder is never reconfigured to more
// surfaces than it was created with, so its memory estimate stays valid.
bool can_decode(const CUVIDDECODECREATEINFO& info, const CUVIDEOFORMAT& fmt);

} // namespace spdl::cuda::detail
