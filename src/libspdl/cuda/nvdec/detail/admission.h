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

namespace spdl::cuda::detail {

// The engine load of decoding pictures of this size: their macroblock count,
// at least half that of 1080p. An engine turns small pictures around fast, so
// it needs more concurrent sessions to stay busy than for large ones.
int64_t get_picture_load(size_t width, size_t height);

// How many jobs may run at once. A job is admitted while fewer than
// `min_running` jobs run, or while the load of the running jobs plus its own
// stays within `max_load`.
struct Admission {
  size_t min_running = 0;
  int64_t max_load = 0;

  // Whether a job of `load` may start while `running` jobs with a total of
  // `running_load` run.
  bool admits(size_t running, int64_t running_load, int64_t load) const;
  // How many jobs of `load` may start now, up to `max`.
  size_t free_slots(
      size_t running,
      int64_t running_load,
      int64_t load,
      size_t max) const;
};

} // namespace spdl::cuda::detail
