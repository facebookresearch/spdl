/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/future.h>
#include <libspdl/core/types.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/nvdec/types.h>
#include <libspdl/cuda/types.h>

#include "libspdl/cuda/detail/event.h"
#include "libspdl/cuda/nvdec/detail/decoder_pool.h"
#include "libspdl/cuda/nvdec/detail/job.h"
#include "libspdl/cuda/nvdec/detail/wrapper.h"

#include <cuda.h>
#include <nvcuvid.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace spdl::cuda {
struct CudaStreamOptions;
} // namespace spdl::cuda

namespace spdl::cuda::detail {

class Lane;

// What the parser callbacks reach: the lane that is parsing.
struct ParserContext {
  Lane* lane = nullptr;
};

// A parser and what it last reported.
struct ParserState {
  CUvideoparserPtr parser;
  // The number of decode surfaces the parser was last told to use.
  unsigned long num_decode_surfaces = 1;
  // The last sequence the parser reported. A parser may not report an
  // unchanged sequence again.
  std::optional<CUVIDEOFORMAT> format;
};

// Create a parser whose callbacks go to `ctx->lane`.
CUvideoparserPtr make_parser(
    cudaVideoCodec codec,
    unsigned int display_delay,
    ParserContext* ctx);

// Frames of one output, written by a lane into stream-ordered device memory
// (`cuMemAllocAsync` on the lane's stream). They are copied into a buffer of
// the CUDA config's allocator by the thread that reads the result, since
// lanes never call that allocator.
struct StagedOutput {
  CUdeviceptr data = 0;
  size_t capacity = 0;
  size_t frames = 0;
  size_t width = 0;
  size_t height = 0;
  NvDecOutputFormat format = NvDecOutputFormat::NV12;
  // Presentation timestamps of the frames.
  std::vector<int64_t> pts{};
  spdl::core::Rational time_base{0, 1};

  size_t frame_bytes() const;
};

// Free a staged output on `stream`, after the work enqueued on it. The calling
// thread must have the context current.
void free_staged(StagedOutput& out, CUstream stream) noexcept;

// The result of one chunk of a stream.
class StreamOutputs {
  // Shared, so that lanes never copy the config, whose allocator may hold
  // Python objects.
  const std::shared_ptr<const CUDAConfig> config_;
  // Recorded by the lane after the writes of all the outputs.
  std::shared_ptr<ReadyEvent> ready_;
  std::mutex mutex_;
  std::vector<StagedOutput> staged_;
  // Set by the first `take`, which frees the staging memory.
  std::optional<std::vector<CUDABuffer>> buffers_;

 public:
  StreamOutputs(
      std::shared_ptr<const CUDAConfig> config,
      std::shared_ptr<ReadyEvent> ready,
      std::vector<StagedOutput> staged);
  ~StreamOutputs();
  StreamOutputs(const StreamOutputs&) = delete;
  StreamOutputs& operator=(const StreamOutputs&) = delete;
  StreamOutputs(StreamOutputs&&) = delete;
  StreamOutputs& operator=(StreamOutputs&&) = delete;

  // Copy the frames into buffers of the config's allocator, on the config's
  // stream (the calling thread's default stream if it is the per-thread
  // one). Repeated calls return the same buffers.
  std::vector<CUDABuffer> take();
};

using StreamOutputsPtr = std::shared_ptr<StreamOutputs>;

class StreamState;

// One chunk of a stream, carried by a `DecodeJob`.
struct StreamChunk {
  std::shared_ptr<StreamState> stream;
  spdl::core::Future<StreamOutputsPtr> future;
  // Output the frames the decoder holds, and end the stream.
  bool flush = false;
  // Why the chunk was rejected when it was pushed (e.g. packets not in Annex
  // B format). The stream fails when the chunk is reached, after the chunks
  // pushed before it.
  std::exception_ptr rejected;

  StreamChunk(
      std::shared_ptr<StreamState> stream,
      std::optional<spdl::core::CompletionQueue> queue,
      bool flush);
};

// The state of a stream, kept across its chunks.
//
// Chunks are decoded one at a time, in order, by any lane: the parser, the
// leased decoder (whose surfaces hold the pictures the parser has not output
// yet) and the counts live here, not in a lane.
class StreamState {
 public:
  const spdl::core::CodecID codec_id;
  const std::string codec_name;
  const cudaVideoCodec codec;
  const NvDecOutputFormat format;
  const CropArea crop;
  const int scale_width;
  const int scale_height;
  const OddSize odd_size;
  const spdl::core::ColorMatrix color_matrix;
  const spdl::core::ColorRange color_range;
  // The color tags of the stream's codec.
  const spdl::core::ColorTags container_color;
  // The most frames of one output; 0 for one output per chunk.
  const size_t max_frames;
  // Owned by the decoders, which outlive their lanes, so a lane never releases
  // the last reference (the allocator may hold Python objects).
  const std::shared_ptr<const CUDAConfig> config;
  // Returns the decoder to the pool when the stream is destroyed open.
  const std::function<void(PooledDecoder)> give_back;
  // The engine load of a chunk (see `DecodeJob::load`).
  int64_t load = 0;

  // Used by the lane processing a chunk only.
  ParserContext ctx;
  ParserState parser;
  std::optional<PooledDecoder> decoder;
  // Frames still mapped on the decoder, kept across chunks: unmapping all of
  // them between chunks would stop the driver from resizing the output
  // surfaces after a reconfiguration (see `PooledDecoder`).
  std::unique_ptr<MappedFrames> mapped;
  // Frames submitted to the engine (a field pair counts once) and frames
  // output so far.
  int64_t decoded = 0;
  int64_t displayed = 0;
  // The time base of the packets, from the first chunk (0/1 until then).
  spdl::core::Rational time_base{0, 1};
  // The pts of the decode-only packets parsed so far: their pictures are not
  // output.
  std::vector<int64_t> decode_only_pts;

 private:
  std::mutex mutex_;
  // Chunks waiting for the one being decoded.
  std::deque<DecodeJobPtr> pending_;
  bool running_ = false;
  bool ended_ = false;
  // Set by a failed chunk; the later chunks fail with it.
  std::exception_ptr error_;

 public:
  StreamState(
      spdl::core::CodecID codec_id,
      std::string codec_name,
      spdl::core::ColorTags container_color,
      const CudaStreamOptions& options,
      std::shared_ptr<const CUDAConfig> config,
      std::function<void(PooledDecoder)> give_back);
  ~StreamState();
  StreamState(const StreamState&) = delete;
  StreamState& operator=(const StreamState&) = delete;
  StreamState(StreamState&&) = delete;
  StreamState& operator=(StreamState&&) = delete;

  // Queue a chunk: to the lanes if no chunk of the stream is being decoded,
  // otherwise after the current one. Throws if the stream has ended or the
  // queue is closed.
  void submit(DecodeJobPtr job, JobQueue& queue);

  // Called by the lane after a chunk: queue the next chunk, if any.
  void chunk_done(JobQueue& queue);

  // Mark the stream failed; later chunks fail with `error`.
  void fail(std::exception_ptr error);
  std::exception_ptr error();

  // Take the decoder back at shutdown, after the lanes have stopped.
  std::optional<PooledDecoder> reclaim() noexcept;

 private:
  // Unmap the frames kept across chunks. Returns false if the CUDA context
  // could not be made current, in which case the decoder must not be reused.
  bool release_mapped() noexcept;
};

} // namespace spdl::cuda::detail
