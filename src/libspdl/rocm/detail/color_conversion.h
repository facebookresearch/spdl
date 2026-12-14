/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/color.h>

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace spdl::rocm::detail {

// Converts one NV12 (or, with `high_bit_depth`, P016) frame to planar 8-bit
// RGB (or BGR) `[3, height, width]` with `yuv_to_rgb`, the conversion of
// libspdl_cuda's `nv12_to_planar_rgb`. 16-bit samples use their high 8 bits.
void nv12_to_planar_rgb(
    hipStream_t stream,
    const uint8_t* y_plane,
    size_t y_pitch,
    const uint8_t* uv_plane,
    size_t uv_pitch,
    bool high_bit_depth,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& yuv_to_rgb);

} // namespace spdl::rocm::detail
