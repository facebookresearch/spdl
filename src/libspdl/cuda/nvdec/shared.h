/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/packets.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/nvdec/decoders.h>
#include <libspdl/cuda/types.h>

#include <memory>

namespace spdl::cuda {

/// The `CudaVideoDecoders` of a device that SPDL's functions taking a CUDA
/// config per call share, created on first use with the default options, on the
/// per-thread default stream. Their outputs are intermediate: they come from
/// the device's stream-ordered memory pool, and callers copy them into
/// buffers of their own config before releasing them.
std::shared_ptr<CudaVideoDecoders> shared_cuda_video_decoders(int device_index);

/// Decode a clip with the shared decoders of the device of `config`, into a
/// buffer allocated with its allocator, on its stream. The buffer is complete
/// on return.
///
/// Keeps the behavior that `decode_packets_nvdec` documents: invalid options
/// raise `std::runtime_error`, and a non-positive size keeps the cropped size.
CUDABuffer decode_clip(
    const CUDAConfig& config,
    spdl::core::VideoPacketsPtr packets,
    NvDecOutputFormat format,
    const CropArea& crop,
    int scale_width,
    int scale_height,
    OddSize odd_size = OddSize::Crop,
    spdl::core::ColorMatrix color_matrix = spdl::core::ColorMatrix::Auto,
    spdl::core::ColorRange color_range = spdl::core::ColorRange::Auto);

} // namespace spdl::cuda
