/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file decoders.h
/// @brief Bulk video decoding on the hardware decode engines of an AMD GPU.

#include <libspdl/core/async_decoders.h>
#include <libspdl/core/codec.h>
#include <libspdl/core/color.h>
#include <libspdl/core/decoders_stats.h>
#include <libspdl/core/future.h>
#include <libspdl/core/packets.h>
#include <libspdl/rocm/buffer.h>
#include <libspdl/rocm/types.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace spdl::rocm {

namespace detail {
class Pool;
} // namespace detail

/// Raised for a stream the hardware decoder cannot decode (for example
/// 4:2:2, 12-bit or MPEG-4 Part 2), so that it can be decoded on the CPU.
class UnsupportedStreamError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// The result of one clip: its frames, or its error. Completed by a lane
/// thread.
using RocmFuture = core::Future<ROCmBuffer>;

/// Per-clip options of `RocmVideoDecoders`.
struct RocmDecodeOptions {
  /// Pixel format of the output.
  RocmOutputFormat format = RocmOutputFormat::NV12;
  /// If not empty, only these frames of the time window (indices from its
  /// first frame, non-decreasing) are output, and only the decoding groups
  /// they need are decoded; a repeated index outputs a copy of its frame.
  std::vector<int64_t> frame_indices{};
  /// The matrix and the range of the RGB/BGR conversion. `Auto` follows the
  /// stream's tags (see `core::resolve_color`).
  core::ColorMatrix color_matrix = core::ColorMatrix::Auto;
  core::ColorRange color_range = core::ColorRange::Auto;
};

/// Decodes many clips on the hardware video decode engines of one AMD GPU.
///
/// Lanes (worker threads owned by this object) take submitted clips from a
/// shared queue. Each lane drives one decode engine through its own VA-API
/// display, decodes into surfaces that are allocated per size bucket and kept
/// across clips, and copies the frames out asynchronously into one buffer per
/// clip. Lane threads never call into Python.
///
/// Construction is cheap. The device side is initialized by `start()`, or by
/// the first `decode_future()`.
class RocmVideoDecoders {
  std::unique_ptr<detail::Pool> pool_;
  std::mutex mutex_;

  detail::Pool& pool();

 public:
  using Options = RocmDecodeOptions;

  RocmVideoDecoders(ROCmConfig config, RocmVideoDecodersOptions options);
  RocmVideoDecoders(const RocmVideoDecoders&) = delete;
  RocmVideoDecoders& operator=(const RocmVideoDecoders&) = delete;
  RocmVideoDecoders(RocmVideoDecoders&&) = delete;
  RocmVideoDecoders& operator=(RocmVideoDecoders&&) = delete;
  /// Waits for the submitted clips, then releases everything.
  ~RocmVideoDecoders();

  /// Initializes the device side: lane threads, VA-API displays.
  void start();

  /// Submits one clip. The output memory is allocated on the calling thread.
  /// A clip that cannot be decoded fails its own future. If `queue` is given,
  /// the future's ID is pushed to it on completion.
  RocmFuture decode_future(
      core::VideoPacketsPtr packets,
      RocmDecodeOptions options = {},
      const core::CompletionQueue* queue = nullptr);

  /// Decodes one clip: submits it and waits for its frames, or rethrows the
  /// clip's error.
  ROCmBuffer decode(
      core::VideoPacketsPtr packets,
      RocmDecodeOptions options = {});

  /// Whether the hardware can decode the stream of `codec` (its codec, bit
  /// depth and size). Initializes the device side, as `start()`.
  bool supports(const core::VideoCodec& codec);

  /// Counters and gauges for performance analysis; see
  /// `spdl.io.RocmVideoDecoders.stats` for their meaning.
  core::DecodersStats stats() const;

  /// Stops the lanes. With `wait`, the queued clips are decoded first;
  /// otherwise they fail. Idempotent.
  void shutdown(bool wait = true);
};

static_assert(core::AsyncDecoders<RocmVideoDecoders, ROCmBuffer>);

/// The earlier name of `RocmVideoDecoders`.
using RocmDecoders = RocmVideoDecoders;

} // namespace spdl::rocm
