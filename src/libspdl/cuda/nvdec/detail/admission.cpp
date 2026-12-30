/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/admission.h"

#include <algorithm>

namespace spdl::cuda::detail {

int64_t get_picture_load(size_t width, size_t height) {
  constexpr auto macroblocks = [](size_t w, size_t h) {
    return static_cast<int64_t>(((w + 15) / 16) * ((h + 15) / 16));
  };
  return (std::max)(macroblocks(width, height), macroblocks(1920, 1088) / 2);
}

bool Admission::admits(size_t running, int64_t running_load, int64_t load)
    const {
  return running < min_running || running_load + load <= max_load;
}

size_t Admission::free_slots(
    size_t running,
    int64_t running_load,
    int64_t load,
    size_t max) const {
  size_t n = 0;
  while (
      n < max &&
      admits(
          running + n, running_load + static_cast<int64_t>(n) * load, load)) {
    ++n;
  }
  return n;
}

} // namespace spdl::cuda::detail
