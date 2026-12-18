/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/ffmpeg/detail/wrappers.h"

#include <cstdint>

namespace spdl::core::detail {

// Frees a decoder context.
//
// Freeing a context that decodes with frame threads waits for the frames
// that are still in the threads, then joins the threads. This takes a few
// milliseconds. So the context is freed on a background thread of the
// library, and the call returns at once.
//
// - A context without frame or slice threads is freed by the calling
//   thread, at once and without a lock.
// - The background threads start at the first call. There are at most
//   `kNumReleaseThreads` of them.
// - At most `kMaxPendingReleases` contexts wait for them. When the queue is
//   full, the calling thread frees the context.
// - At exit, the background threads free the contexts that wait, and stop.
//   Then the calling thread frees the contexts.
// - In a child process made by `fork`, the contexts that waited in the
//   parent are not freed: their threads do not exist in the child. New
//   background threads start in the child when necessary.
//
// The environment variable `SPDL_FREE_DECODERS_IN_BACKGROUND=0`, read once,
// makes the calling thread free all the contexts.
void release_codec_context(AVCodecContextPtr ctx);

inline constexpr int kNumReleaseThreads = 2;
inline constexpr int kMaxPendingReleases = 8;

// The number of contexts that `release_codec_context` freed.
struct ReleaseStats {
  // Freed by a background thread.
  uint64_t num_background = 0;
  // Freed by the calling thread.
  uint64_t num_inline = 0;
};

// Waits until the background threads freed the contexts given to
// `release_codec_context` before the call, then returns the counts.
ReleaseStats wait_codec_context_releases();

// Whether the background threads free the contexts. False after
// `set_background_release(false)`, at exit, or with
// `SPDL_FREE_DECODERS_IN_BACKGROUND=0`.
bool is_background_release_enabled();

// Turns the background threads on or off. When turned off, it waits until
// the contexts that wait are freed. For tests.
void set_background_release(bool enabled);

} // namespace spdl::core::detail
