/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/color.h>
#include <libspdl/cuda/nvdec/types.h>

#include <cuda.h>

#include <cstddef>

namespace spdl::cuda::detail {

/// Enqueues the copy (NV12) or the color conversion (RGB/BGR) of one decoded
/// NV12 frame of `width` x `height` pixels at `src` (with `pitch` bytes per
/// row) into `dst`, on `stream`. The destination layout is `[height*1.5,
/// width]` for NV12 and `[3, height, width]` for RGB/BGR, which uses
/// `yuv_to_rgb`.
void write_frame(
    CUstream stream,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height,
    const spdl::core::YuvToRgb& yuv_to_rgb);

} // namespace spdl::cuda::detail
