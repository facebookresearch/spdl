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
#include <vector>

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

/// A surface size `(width, height)`.
using SizeBucket = std::pair<int, int>;

/// The default surface sizes: both orientations of the common sizes.
inline const std::vector<SizeBucket>& default_size_buckets() {
  static const std::vector<SizeBucket> buckets = {
      {640, 480},
      {480, 640},
      {1280, 720},
      {720, 1280},
      {1920, 1088},
      {1088, 1920},
      {3840, 2160},
      {2160, 3840}};
  return buckets;
}

/// The pixel format of decoded frames, chosen per clip.
enum class RocmOutputFormat {
  /// `[num_frames, height * 3 / 2, width]`: NV12 (8-bit) or P016 (10-bit, as
  /// 16-bit samples).
  NV12,
  /// Planar 8-bit `[num_frames, 3, height, width]` (BT.709).
  RGB,
  BGR,
};

/// Tuning of `RocmVideoDecoders`. Fixed at construction.
struct RocmVideoDecodersOptions {
  /// Surface sizes to allocate decode surfaces at. A clip uses the
  /// smallest-area size that covers its coded width and height. A clip larger
  /// than every size gets its own surfaces at its coded size; a lane keeps
  /// only the last of these.
  std::vector<SizeBucket> size_buckets = default_size_buckets();
  /// The number of decoded frames that may wait to be copied out while the
  /// engine keeps decoding.
  int frames_in_flight = 2;
  /// Cap on the GPU memory of cached decode surfaces. No cap if unset.
  std::optional<size_t> max_memory_bytes;
  /// The number of lanes (worker threads, each decoding one clip at a
  /// time). Default: twice the number of decode engines of the device, so
  /// that an engine has work while a lane parses or waits on the host.
  std::optional<int> num_lanes;
};

/// The earlier name of `RocmVideoDecodersOptions`.
using RocmDecodersOptions = RocmVideoDecodersOptions;

} // namespace spdl::rocm
