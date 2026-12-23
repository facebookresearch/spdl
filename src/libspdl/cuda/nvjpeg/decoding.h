/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/types.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spdl::cuda {

// Decode one image, with the decoders that SPDL shares for the device.
CUDABufferPtr decode_image_nvjpeg(
    const std::string_view& data,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync = true);

// Decode a batch of images into one buffer, with the decoders that SPDL shares
// for the device and the backend (`shared_cuda_jpeg_decoders`). See
// `CudaJpegDecoders::decode`.
//
// `backend` selects the backend of the batched decoder: "hardware",
// "gpu_hybrid" or "single". If it is `std::nullopt`, the hardware backend is
// used if the device has hardware JPEG decoders. If not, all the images are
// decoded one by one.
CUDABufferPtr decode_image_nvjpeg(
    const std::vector<std::string_view>& data,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync = true,
    const std::optional<std::string>& backend = std::nullopt);
} // namespace spdl::cuda
