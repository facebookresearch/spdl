/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include "libspdl/cuda/nvdec/detail/decoder_pool.h"
#include "libspdl/cuda/nvdec/detail/job.h"
#include "libspdl/cuda/nvdec/detail/stream.h"
#include "libspdl/cuda/nvdec/detail/wrapper.h"
#include "libspdl/cuda/nvdec/detail/write_frame.h"

#include <cuda.h>
#include <nvcuvid.h>

#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <optional>
#include <thread>
#include <tuple>

namespace spdl::cuda::detail {

// Counters shared by the lanes of a `CudaVideoDecoders`.
// Shared by the lanes. See `CudaVideoDecoders::stats` for the meaning.
struct LaneCounters {
  std::atomic<int64_t> running{0};
  std::atomic<int64_t> clips{0};
  std::atomic<int64_t> failed{0};
  std::atomic<int64_t> unsupported{0};
  std::atomic<int64_t> frames{0};
  std::atomic<int64_t> idle_ns{0};
  std::atomic<int64_t> queue_wait_ns{0};
  std::atomic<int64_t> busy_ns{0};
  std::atomic<int64_t> sync_ns{0};
  std::atomic<int64_t> copy_wait_ns{0};
  std::atomic<int64_t> setup_ns{0};
  std::atomic<int64_t> skipped{0};
  std::atomic<int64_t> split{0};
};

int64_t steady_now_ns();

// A worker thread decoding one clip, or one chunk of a stream, at a time.
//
// It owns a CUDA stream, one parser per codec and the ring of mapped frames,
// and leases decoders from the shared pool for the duration of a clip. A
// stream keeps its own parser and decoder across chunks, which the lane uses
// while it decodes a chunk. It never touches Python objects, so it never needs
// the GIL.
class Lane {
  DeviceState& device_;
  DecoderPool& pool_;
  JobQueue& queue_;
  const unsigned int frames_in_flight_;
  // Receives every finished job, so that the last reference to its output is
  // dropped by a caller thread.
  std::function<void(DecodeJobPtr)> retire_;
  LaneCounters& counters_;

  CUstream stream_ = nullptr;
  // When the lane started waiting for a job (steady clock), or 0 while busy.
  std::atomic<int64_t> idle_since_ns_{0};

  ParserContext ctx_{this};
  std::map<cudaVideoCodec, ParserState> parsers_;
  ParserState* parser_ = nullptr;

  std::optional<PooledDecoder> decoder_;
  // The frames mapped by clips; a stream chunk uses the stream's instead.
  MappedFrames own_mapped_;
  MappedFrames* mapped_ = &own_mapped_;

  // State of the clip being decoded.
  DecodeJob* job_ = nullptr;
  size_t num_frames_ = 0;
  // Presentation timestamps of the clip's output frames.
  std::vector<int64_t> frame_pts_;
  // Position in the time window, and the next selected frame of the job.
  int64_t window_index_ = 0;
  size_t next_index_ = 0;
  // The pts of the decode-only packets of the clip parsed so far: their
  // pictures are not output.
  std::vector<int64_t> decode_only_pts_;
  spdl::core::Rational time_base_{};
  std::optional<std::tuple<spdl::core::Rational, spdl::core::Rational>> window_;
  bool callbacks_disabled_ = false;
  // The RGB/BGR conversion of the job, resolved at its first frame.
  std::optional<RgbConversion> conversion_;

  // Pictures that no output frame needs are not decoded (see `plan_skip`).
  bool skip_ = false;
  // The pts of the clip's output frames, sorted.
  std::vector<int64_t> output_pts_;
  // The pts of the packet being parsed: its picture is decoded within the same
  // parse call.
  int64_t current_pts_ = 0;
  // Per decode surface: the pts of the packet its picture came from, and
  // whether its decoding was skipped.
  std::vector<int64_t> surface_pts_;
  std::vector<uint8_t> surface_skipped_;
  std::exception_ptr callback_error_;

  // State of the stream chunk being decoded.
  StreamState* chunk_stream_ = nullptr;
  std::vector<StagedOutput> staged_;
  // The most frames the chunk can output: the pictures the decoder holds,
  // plus one per packet.
  size_t chunk_bound_ = 0;

  // Set once the lane's CUDA setup succeeded or failed.
  std::promise<void> started_;
  std::future<void> started_future_{started_.get_future()};

  // Declared last, so it is joined before the members it uses are destroyed.
  std::jthread thread_;

  void run();
  void process(const DecodeJobPtr& job);
  void decode(DecodeJob& job);
  void plan_skip(const DecodeJob& job);
  void process_chunk(const DecodeJobPtr& job);
  void decode_chunk(DecodeJob& job, StreamChunk& chunk);
  void abort_chunk(StreamState& stream) noexcept;
  // Return the decoder of a failed stream to the pool, after unmapping its
  // frames.
  void release_stream(StreamState& stream) noexcept;
  // Where the next frame of the chunk goes; opens a new output when the
  // current one is full or the frame size changed.
  uint8_t* next_stream_slot(size_t width, size_t height, int64_t pts);
  void abort_clip() noexcept;
  void release_decoder() noexcept;
  void parse(const CUVIDSOURCEDATAPACKET& packet);
  ParserState& get_parser(cudaVideoCodec codec);

 public:
  Lane(
      DeviceState& device,
      DecoderPool& pool,
      JobQueue& queue,
      unsigned int frames_in_flight,
      std::function<void(DecodeJobPtr)> retire,
      LaneCounters& counters);
  // Joins the thread. The job queue must be closed first.
  ~Lane() = default;
  Lane(const Lane&) = delete;
  Lane& operator=(const Lane&) = delete;
  Lane(Lane&&) = delete;
  Lane& operator=(Lane&&) = delete;

  // Wait for the lane's CUDA setup. Rethrows its error; a lane that failed
  // to set up takes no job.
  void wait_started();

  // The current wait for a job, not yet in `LaneCounters::idle_ns`.
  int64_t pending_idle_ns(int64_t now_ns) const;

  // Callbacks of the NVDEC parser.
  // `from_parser` is false when the lane calls it itself, because the parser
  // did not report an unchanged sequence for a new clip.
  int handle_video_sequence(CUVIDEOFORMAT* fmt, bool from_parser = true);
  int handle_decode_picture(CUVIDPICPARAMS* params);
  void count_failure(const std::exception_ptr& error);
  void complete_part(
      DecodeJob& part,
      std::shared_ptr<ReadyEvent> done,
      std::exception_ptr error);
  int handle_display_picture(CUVIDPARSERDISPINFO* info);
  const RgbConversion& get_conversion();

  template <typename F>
  int invoke(F&& callback, int failure) noexcept {
    if (callbacks_disabled_) {
      return 1;
    }
    if (callback_error_) {
      return failure;
    }
    try {
      return callback();
    } catch (...) {
      callback_error_ = std::current_exception();
      return failure;
    }
  }
};

} // namespace spdl::cuda::detail
