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
#include <vector>

namespace spdl::core {

/// An 8-bit image with interleaved channels: `height` rows of `width` pixels
/// of `channels` bytes. The pixels of a row are contiguous, and the rows are
/// `row_stride` bytes apart.
struct ImageView {
  const uint8_t* data = nullptr;
  size_t height = 0;
  size_t width = 0;
  size_t channels = 0;
  size_t row_stride = 0;
};

/// Downscale an image by integer factors with an area (box) filter.
///
/// Each output sample is the mean of a `factor_height` x `factor_width` block
/// of input samples. The mean is rounded to the nearest integer:
/// - 2 x 2: ties are rounded up (`(sum + 2) >> 2`).
/// - Other factors: the sum is multiplied by `1.0f / (factor_height *
///   factor_width)` in single precision, and the product is rounded to the
///   nearest integer, ties to even.
///
/// @param src The image. `channels` must be 1, 3 or 4, and the height and the
///     width must be multiples of the factors.
/// @param factor_height, factor_width The factors, from 1 to 255.
/// @param dst The output: `height / factor_height` rows of
///     `width / factor_width` pixels, contiguous.
/// @throws std::invalid_argument if an argument is not valid.
void downscale_area(
    const ImageView& src,
    int factor_height,
    int factor_width,
    uint8_t* dst);

/// One image of `downscale_area_batch`: the input and its output buffer.
struct DownscaleJob {
  ImageView src;
  uint8_t* dst = nullptr;
};

/// Downscale many images with `downscale_area`, on `num_threads` threads
/// (the calling thread and up to `num_threads - 1` threads of the pool that
/// the process shares).
///
/// All the arguments are checked before any image is processed.
void downscale_area_batch(
    const std::vector<DownscaleJob>& jobs,
    int factor_height,
    int factor_width,
    int num_threads);

} // namespace spdl::core
