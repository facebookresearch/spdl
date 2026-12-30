/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/color.h>
#include <libspdl/core/detail/yuv_to_rgb.h>

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace spdl::rocm::detail {

// The RGB/BGR conversion of a clip.
struct RgbConversion {
  core::YuvToRgb yuv_to_rgb{};
  // The arithmetic of the reference JPEG decoder (8-bit full-range BT.601).
  bool jpeg = false;
  // The siting of the chroma (the stream's chroma location).
  core::ChromaSiting h_siting = core::ChromaSiting::Center;
  core::ChromaSiting v_siting = core::ChromaSiting::Center;
};

// Converts one NV12 (or, with `high_bit_depth`, P016: 10-bit samples in the
// most significant bits) frame of `width` x `height` pixels to planar 8-bit
// RGB (or BGR) `[3, height, width]`. The chroma plane has `(height + 1) / 2`
// rows of `(width + 1) / 2` interleaved pairs. The conversion is that of the
// CPU
// (`core::detail::yuv_to_rgb`) with `core::detail::ChromaUpsampling::Bilinear`
// at the siting of `conversion`, the fixed-point arithmetic of
// `core::detail::YuvToRgbCoefficients`, and with `conversion.jpeg` (8-bit
// samples only), the arithmetic of the reference JPEG decoder. Thus, the
// result is the same as the CPU's.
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
    const RgbConversion& conversion);

} // namespace spdl::rocm::detail
