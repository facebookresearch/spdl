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
#include <cuviddec.h>

#include <cstddef>

namespace spdl::cuda::detail {

/// Enqueues the copy or conversion (NV12) or the color conversion (RGB/BGR)
/// of one decoded frame of `width` x `height` pixels at `src` (with `pitch`
/// bytes per row) into `dst`, on `stream`. The frame is an NVDEC output
/// surface of `surface` format: NV12 or P016 (8-bit or 10-bit 4:2:0, see
/// `yuv420_to_planar_rgb`), or YUV444 (8 or 16 bits, see
/// `yuv444_to_planar_rgb`). The destination layout is `[height*1.5, width]` for
/// NV12 and `[3, height, width]` for RGB/BGR, which uses `conversion`.
struct RgbConversion {
  spdl::core::YuvToRgb yuv_to_rgb{};
  /// The arithmetic of the reference JPEG decoder (8-bit full-range BT.601).
  bool jpeg = false;
  /// The siting of the chroma (the stream's chroma location).
  spdl::core::ChromaSiting h_siting = spdl::core::ChromaSiting::Center;
  spdl::core::ChromaSiting v_siting = spdl::core::ChromaSiting::Center;
};

void write_frame(
    CUstream stream,
    cudaVideoSurfaceFormat surface,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height,
    const RgbConversion& conversion);

} // namespace spdl::cuda::detail
