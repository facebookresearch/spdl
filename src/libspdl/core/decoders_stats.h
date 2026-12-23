/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>

namespace spdl::core {

/// Counters of a bulk hardware video decoder (`CudaVideoDecoders`,
/// `RocmVideoDecoders`) for performance analysis.
///
/// Counters and times (`*_ns`, summed over the lanes) only increase. The
/// gauges (`queued`, `running`, `decoders`, `idle_decoders`, `memory_bytes`,
/// `pending_destroys`) describe the current state. A backend leaves the
/// fields that do not apply to it at zero.
struct DecodersStats {
  //---------------------------------------------------------------------------
  // Configuration
  //---------------------------------------------------------------------------
  int64_t num_lanes = 0;
  int64_t engines = 0;

  //---------------------------------------------------------------------------
  // Clips
  //---------------------------------------------------------------------------
  int64_t queued = 0;
  int64_t running = 0;
  int64_t clips = 0;
  int64_t frames = 0;
  int64_t failed = 0;
  int64_t unsupported = 0;
  int64_t skipped_pictures = 0;
  int64_t split_clips = 0;

  //---------------------------------------------------------------------------
  // Lane time
  //---------------------------------------------------------------------------
  int64_t idle_ns = 0;
  int64_t queue_wait_ns = 0;
  int64_t busy_ns = 0;
  int64_t sync_ns = 0;
  int64_t copy_wait_ns = 0;
  int64_t setup_ns = 0;
  int64_t alloc_ns = 0;

  //---------------------------------------------------------------------------
  // Decoder cache
  //---------------------------------------------------------------------------
  int64_t hits = 0;
  int64_t misses = 0;
  int64_t evictions = 0;
  int64_t decoders = 0;
  int64_t idle_decoders = 0;
  int64_t memory_bytes = 0;
  int64_t pending_destroys = 0;
  int64_t destroy_ns = 0;
};

} // namespace spdl::core
