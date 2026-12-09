/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/async_decoders.h>
#include <libspdl/core/decoders_stats.h>
#include <libspdl/core/future.h>
#include <libspdl/core/packets.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/nvdec/decoder.h>
#include <libspdl/cuda/types.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spdl::cuda {

namespace detail {
class CudaDecodersImpl;
} // namespace detail

/// Raised when the GPU cannot decode a stream (codec, profile, chroma format,
/// bit depth or size), so that the clip can be decoded on the CPU instead.
class NvDecUnsupportedStreamError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// Tuning parameters of `CudaDecoders`.
struct CudaDecodersOptions {
  /// How many decoded frames may wait to be copied out while the engine keeps
  /// decoding. Sets the parser's display delay and the number of output
  /// surfaces of each decoder.
  unsigned int frames_in_flight = 2;
  /// Sizes (width, height) new decoders are created at. A new decoder gets
  /// the smallest-area bucket that covers the coded size of the stream. Empty
  /// means the default buckets (720p, 1088p and 2160p, in both orientations).
  std::vector<std::pair<int, int>> size_buckets{};
  /// Cap on the estimated GPU memory held by idle decoders. The least recently
  /// used idle decoders beyond it are destroyed in the background.
  std::optional<size_t> max_memory_bytes{};
  /// Number of worker threads (lanes), each decoding one clip at a time.
  /// Default: twice the number of NVDEC engines of the device.
  std::optional<int> num_lanes{};
};

/// How `CudaDecoders` decodes one clip.
struct CudaDecodeOptions {
  /// Pixel format of the output.
  NvDecOutputFormat format = NvDecOutputFormat::NV12;
  /// If not empty, only these frames of the time window (indices from its
  /// first frame, non-negative and strictly increasing) are output; the other
  /// frames are decoded but not mapped, converted or copied. An index beyond
  /// the frames of the window fails the clip.
  std::vector<int64_t> frame_indices{};
  /// Pixels removed from each side of the frame, before scaling.
  CropArea crop{};
  /// Size of the output frames, after cropping. Must be even. -1 keeps the
  /// cropped size.
  int scale_width = -1;
  int scale_height = -1;
};

/// The result of one clip submitted to `CudaDecoders`.
///
/// Completed by a lane thread without involving the caller, so it can be
/// waited for from any thread. Read the frames with `get_frames`.
using CudaFuture = spdl::core::Future<CUDABuffer>;

/// Wait for a clip and return its frames, or rethrow its error. If the frames
/// are ordered on the per-thread default stream, this orders the calling
/// thread's default stream after the decoding.
CUDABuffer get_frames(const CudaFuture& future);

/// Decodes many clips with the NVDEC engines of one CUDA device.
///
/// Clips are submitted to a queue and decoded by worker threads (lanes) owned
/// by this object. Decoders are kept in one pool per device and reused across
/// clips and lanes. Creating and destroying NVDEC decoders is expensive (tens
/// and hundreds of milliseconds), while reconfiguring one for another size
/// takes microseconds.
class CudaDecoders {
  std::shared_ptr<detail::CudaDecodersImpl> impl_;

 public:
  using Options = CudaDecodeOptions;

  CudaDecoders(const CUDAConfig& config, const CudaDecodersOptions& options);
  CudaDecoders(const CudaDecoders&) = delete;
  CudaDecoders& operator=(const CudaDecoders&) = delete;
  CudaDecoders(CudaDecoders&&) = delete;
  CudaDecoders& operator=(CudaDecoders&&) = delete;
  /// Shuts down without waiting (see `shutdown`).
  ~CudaDecoders();

  /// Initialize the device side: the primary context, the lanes and the
  /// thread that destroys evicted decoders. Called by the first decoding call
  /// otherwise.
  void start();

  /// Queue one clip for decoding.
  ///
  /// The output buffer is allocated here, on the stream of the CUDA config,
  /// so the calling thread runs the allocator. Never waits for decoding.
  ///
  /// @param packets Video packets of the clip. H.264 and HEVC must be in
  /// Annex B format.
  /// @param options Output format, frame selection, crop and scale. Invalid
  /// options fail the clip with `std::invalid_argument`.
  /// @param queue If given, the future's ID is pushed to it on completion.
  CudaFuture decode_future(
      spdl::core::VideoPacketsPtr packets,
      CudaDecodeOptions options = {},
      const spdl::core::CompletionQueue* queue = nullptr);

  /// Decode one clip and wait for it. Same as
  /// `get_frames(decode_future(...))`,
  /// including the stream ordering of the result. Rethrows the clip's error.
  CUDABuffer decode(
      spdl::core::VideoPacketsPtr packets,
      CudaDecodeOptions options = {});

  /// Whether the GPU can decode the stream.
  bool supports(const spdl::core::VideoCodec& codec);

  /// Counters for performance analysis. See `spdl.io.DecodersStats` for
  /// their meaning.
  spdl::core::DecodersStats stats() const;

  /// Stop accepting clips, finish the queued ones, then release the decoders
  /// and the lanes. With `wait=false`, the teardown runs in the background.
  /// With `wait=true`, returns after the teardown, also when another call
  /// started the shutdown.
  void shutdown(bool wait = true);

  /// Wait for the background teardowns of every `CudaDecoders` of the
  /// process (`shutdown(false)`, also from the destructor). Returns `false`
  /// if some are still running after `timeout_seconds`.
  ///
  /// Call it before the process exits: a teardown still running at exit
  /// races the CUDA driver's own teardown, and the release of output buffers
  /// through a Python allocator, which needs a live interpreter.
  static bool wait_background_shutdowns(double timeout_seconds);
};

static_assert(spdl::core::AsyncDecoders<CudaDecoders, CUDABuffer>);

} // namespace spdl::cuda
