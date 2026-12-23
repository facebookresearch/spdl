/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <vector>

struct CUstream_st;
using CUstream = CUstream_st*;

namespace spdl::cuda::detail {

// An 8-bit image with 3 channels (RGB or BGR) on the device.
//
// If the image is interleaved, it has `height` rows of `width * 3` bytes,
// `pitch` bytes apart. If the image is planar, it has 3 planes of `height`
// rows of `width` bytes, `pitch` bytes apart, and each plane starts
// `pitch * height` bytes after the previous one.
struct ResizeSource {
  const uint8_t* data;
  int pitch;
  int width;
  int height;
  // The index of the output image in the destination batch.
  int index;
};

// Resizes the images into a batch of images of `dst_width` x `dst_height`.
//
// The destination is contiguous. Each image has `dst_height` rows of
// `dst_width * 3` bytes if `interleaved`, otherwise 3 planes of `dst_height`
// rows of `dst_width` bytes. All the images must have the same layout.
//
// Along an axis that becomes smaller, each output pixel is the mean of the
// input area that it covers (area interpolation), so that downscaling does not
// alias. Along an axis that becomes larger, the pixels are interpolated
// linearly.
//
// The work is queued on `stream` without synchronization. One kernel is
// launched for each group of up to 64 images.
void resize_rgb(
    CUstream stream,
    const std::vector<ResizeSource>& sources,
    bool interleaved,
    uint8_t* dst,
    int dst_width,
    int dst_height);

} // namespace spdl::cuda::detail
