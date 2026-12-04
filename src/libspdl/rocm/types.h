/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file types.h
/// @brief Configuration types of libspdl_rocm.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

namespace spdl::rocm {

/// Allocates GPU memory: `(size, device_index, stream) -> pointer`.
using rocm_allocator_fn = std::function<uintptr_t(size_t, int, uintptr_t)>;
/// Frees memory allocated by `rocm_allocator_fn`.
using rocm_deleter_fn = std::function<void(uintptr_t)>;
/// Pair of allocator and deleter.
using rocm_allocator = std::pair<rocm_allocator_fn, rocm_deleter_fn>;

/// Specifies the AMD GPU, the stream the output is ordered against, and how
/// output memory is allocated.
struct ROCmConfig {
  /// HIP device index.
  int device_index{};
  /// HIP stream handle the output is made ready on by default.
  /// The default (0x2) is `hipStreamPerThread`.
  uintptr_t stream = 0x2;
  /// Optional allocator for the output memory, such as PyTorch's caching
  /// allocator. It is called on the thread that submits a clip.
  std::optional<rocm_allocator> allocator;
};

} // namespace spdl::rocm
