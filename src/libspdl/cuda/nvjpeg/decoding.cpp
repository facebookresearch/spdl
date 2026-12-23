/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvjpeg/decoding.h>

#include <libspdl/cuda/nvjpeg/decoders.h>

namespace spdl::cuda {

CUDABufferPtr decode_image_nvjpeg(
    const std::string_view& data,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync) {
  return shared_cuda_jpeg_decoders(cuda_config.device_index)
      .decode_image(
          data, cuda_config, scale_width, scale_height, pix_fmt, sync);
}

CUDABufferPtr decode_image_nvjpeg(
    const std::vector<std::string_view>& dataset,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync,
    const std::optional<std::string>& backend) {
  return shared_cuda_jpeg_decoders(cuda_config.device_index, backend)
      .decode(dataset, cuda_config, scale_width, scale_height, pix_fmt, sync);
}

} // namespace spdl::cuda
