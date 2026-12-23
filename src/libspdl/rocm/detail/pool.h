/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/rocm/decoders.h>

#include "libspdl/rocm/detail/amdgpu.h"
#include "libspdl/rocm/detail/event.h"
#include "libspdl/rocm/detail/surfaces.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

namespace spdl::rocm::detail {

enum class Codec { H264, HEVC, VP9, AV1 };

// One submitted clip.
struct Job {
  core::VideoPacketsPtr packets;
  std::optional<RocmFuture> future;
  Codec codec{};
  RocmOutputFormat format = RocmOutputFormat::NV12;
  bool high_bit_depth = false;
  // The surface size the clip is expected to use, for scheduling.
  SurfaceKey key;
  // Output allocated by the submitting thread, for `capacity` frames of
  // `width` x `height` (display size rounded up to even). Null if the size
  // was not known at submission.
  ROCmBufferPtr output;
  std::shared_ptr<Event> allocated;
  // The frames of the time window to output (non-decreasing); all if empty.
  std::vector<int64_t> frame_indices;
  // Set when `frame_indices` needs only some decoding groups: the packet
  // ranges to decode, each decoded as a new bitstream, and the pts of the
  // selected frames, which identify them (see `core::plan_sample_decode`).
  std::vector<std::pair<size_t, size_t>> ranges;
  std::vector<int64_t> selected_pts;
  // The output position of each frame in decoding order, when the frames
  // were selected out of order; empty if the output order is the decoding
  // order (see `core::sort_frame_indices`).
  std::vector<size_t> output_slots;
  // The RGB/BGR conversion, and the color tags of the clip's codec.
  core::ColorMatrix color_matrix = core::ColorMatrix::Auto;
  core::ColorRange color_range = core::ColorRange::Auto;
  core::ColorTags container_color{};
  size_t capacity = 0;
  int width = 0;
  int height = 0;
  // When the clip was queued.
  std::chrono::steady_clock::time_point queued_at{};
  // How many times the scheduler took a later clip while this one was first.
  size_t skipped = 0;
};

class Pool;
class Lane;

// The output of `capacity` frames of `width` x `height` in `format`.
std::unique_ptr<ROCmBuffer> allocate_output(
    RocmOutputFormat format,
    bool high_bit_depth,
    size_t capacity,
    int width,
    int height,
    const ROCmConfig& config,
    uintptr_t stream);

// Counters for performance analysis (see `RocmVideoDecoders.stats()`), updated
// by the submitting threads and the lanes. Times are summed over the lanes.
struct Counters {
  std::atomic<int64_t> clips{0};
  std::atomic<int64_t> frames{0};
  std::atomic<int64_t> failed{0};
  std::atomic<int64_t> unsupported{0};
  std::atomic<int64_t> running{0};
  std::atomic<int64_t> hits{0};
  std::atomic<int64_t> misses{0};
  std::atomic<int64_t> evictions{0};
  std::atomic<int64_t> idle_ns{0};
  std::atomic<int64_t> queue_wait_ns{0};
  std::atomic<int64_t> busy_ns{0};
  std::atomic<int64_t> setup_ns{0};
  std::atomic<int64_t> alloc_ns{0};
  std::atomic<int64_t> sync_ns{0};
  std::atomic<int64_t> copy_wait_ns{0};

  // Counts a failed clip.
  void fail(const std::exception_ptr& error);
};

// Nanoseconds since `t0`.
int64_t elapsed_ns(std::chrono::steady_clock::time_point t0);

// The device side of `RocmVideoDecoders`: lanes, the job queue, the cache of
// surface sets and the thread that releases evicted sets.
class Pool {
 public:
  const ROCmConfig config;
  const RocmVideoDecodersOptions options;
  // Surfaces per set: the largest decoded picture buffer (16 references), the
  // frames waiting to be copied, and the picture being decoded.
  const int surfaces_per_set;
  DeviceInfo device;
  Counters counters;

  Pool(ROCmConfig config, RocmVideoDecodersOptions options);
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  Pool(Pool&&) = delete;
  Pool& operator=(Pool&&) = delete;
  ~Pool();

  void start();
  // The codec of a stream the hardware can decode; throws
  // `UnsupportedStreamError` otherwise. Requires `start`.
  Codec check_supported(const core::VideoCodec& codec) const;
  bool supports(const core::VideoCodec& codec) const;
  RocmFuture submit(
      core::VideoPacketsPtr packets,
      RocmOutputFormat format,
      std::optional<core::CompletionQueue> queue,
      std::vector<int64_t> frame_indices = {},
      core::ColorMatrix color_matrix = core::ColorMatrix::Auto,
      core::ColorRange color_range = core::ColorRange::Auto);
  core::DecodersStats stats();
  void shutdown(bool wait);

  // For lanes.
  // Blocks until a job is available. Returns nullopt when shutting down.
  std::optional<Job> next_job(const Lane& lane);
  // A surface set of `lane` for `key`, marked in use. Creates one on a miss
  // and evicts least recently used sets beyond the memory cap.
  SurfaceSet* acquire(Lane& lane, const SurfaceKey& key);
  void release(SurfaceSet* set);
  // Drops a finished job.
  void dispose(Job job);
  /// Releases `buffer` on a submitting thread (see `dropped_`).
  void defer_release(ROCmBufferPtr buffer);
  // The surface size for a coded size.
  SurfaceKey surface_key(bool high_bit_depth, int coded_width, int coded_height)
      const;
  // Whether `key` has the size of a bucket (not a clip's own coded size).
  bool is_bucket(const SurfaceKey& key) const;

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<Job> queue_;
  // `start` and `shutdown` are called by one thread at a time (see
  // `RocmVideoDecoders`); `submit` and `stats` from any thread.
  std::atomic<bool> started_{false};
  // Guarded by `mutex_`.
  bool stopping_ = false;
  std::atomic<bool> stopped_{false};
  // Guarded by `mutex_`; set by `start`, cleared by `shutdown`.
  std::vector<std::unique_ptr<Lane>> lanes_;
  // The lanes' threads. They exit once `stopping_` is set and the queue is
  // empty; `shutdown` joins them.
  std::vector<std::jthread> threads_;
  size_t memory_bytes_ = 0;
  uint64_t clock_ = 0;
  // References to futures (and allocations) that lane threads are done
  // with. They are released on a submitting thread, since the last
  // reference may release user-allocated memory.
  std::vector<RocmFuture> dropped_;
  std::vector<ROCmBufferPtr> dropped_buffers_;

  std::mutex release_mutex_;
  std::condition_variable release_cv_;
  std::deque<SurfaceSetPtr> release_queue_;
  std::jthread release_thread_;

  void evict_locked();
  void release_dropped();
  void retire(SurfaceSetPtr set);
  void release_loop(std::stop_token stop);
  // Undoes a `start` that failed: stops and joins the threads, drops the
  // lanes.
  void stop_threads();
};

} // namespace spdl::rocm::detail
