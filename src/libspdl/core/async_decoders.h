/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/codec.h>
#include <libspdl/core/decoders_stats.h>
#include <libspdl/core/future.h>
#include <libspdl/core/packets.h>

#include <concepts>
#include <utility>

namespace spdl::core {

/// The interface of an asynchronous hardware video decoder.
///
/// An asynchronous decoder is one object per device that decodes many clips
/// concurrently on worker threads it owns, and hands each clip's frames back
/// as a `Buffer` (e.g. a CUDA or ROCm buffer). The backends
/// (`CudaVideoDecoders`, `RocmVideoDecoders`) differ in how they use the
/// hardware, but share this interface, its result type `Future<Buffer>` and its
/// statistics `DecodersStats`:
///
/// - `Options` is the backend's type of per-clip options (for example the
///   output format), default-constructible to the backend's defaults.
/// - `start()` initializes the device side (otherwise the first clip does).
/// - `decode_future(packets, options, queue)` queues one clip and returns its
///   future without waiting. A worker completes the future without the Python
///   GIL and, if `queue` is not null, pushes the future's ID to it, so that an
///   event loop learns of the completion.
/// - `decode(packets, options)` queues one clip and waits for its frames, or
///   rethrows its error.
/// - `supports(codec)` tells whether the hardware can decode the stream.
/// - `stats()` returns the counters for performance analysis.
/// - `shutdown(wait)` stops accepting clips, finishes the queued ones and
///   releases the workers and decoders; with `wait = false`, in the
///   background.
///
/// Each backend checks conformance with
/// `static_assert(AsyncDecoders<Backend, Buffer>)`, and code written against
/// the concept (such as the Python binding) works with every backend.
template <typename D, typename Buffer>
concept AsyncDecoders = std::default_initializable<typename D::Options> &&
    requires(D& decoders,
             const D& const_decoders,
             VideoPacketsPtr packets,
             typename D::Options options,
             const CompletionQueue* queue,
             const VideoCodec& codec,
             bool wait) {
      { decoders.start() } -> std::same_as<void>;
      {
        decoders.decode_future(std::move(packets), std::move(options), queue)
      } -> std::same_as<Future<Buffer>>;
      {
        decoders.decode(std::move(packets), std::move(options))
      } -> std::same_as<Buffer>;
      { decoders.supports(codec) } -> std::same_as<bool>;
      { const_decoders.stats() } -> std::same_as<DecodersStats>;
      { decoders.shutdown(wait) } -> std::same_as<void>;
    };

} // namespace spdl::core
