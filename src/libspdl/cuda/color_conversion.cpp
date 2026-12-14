/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/types.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/color_conversion.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/cuda/detail/color_conversion.h"
#include "libspdl/cuda/detail/utils.h"

#include <stdexcept>
#include <vector>

namespace spdl::cuda {

using Nv2Converter = void (*)(
    CUstream,
    const uint8_t*,
    int,
    uint8_t*,
    int,
    int,
    int,
    int,
    const core::YuvToRgb&);

namespace {
template <Nv2Converter Fn>
CUDABufferPtr nv12_to_rgb(
    const CUDABuffer& nv12_batch,
    const CUDAConfig& cfg,
    core::ColorMatrix matrix,
    core::ColorRange range,
    bool sync) {
  if (matrix == core::ColorMatrix::Auto || range == core::ColorRange::Auto) {
    throw std::invalid_argument(
        "The color matrix and range of NV12 buffers must be given: they "
        "have no stream to follow.");
  }
  const auto coefficients = core::get_yuv_to_rgb(matrix, range);
  if (nv12_batch.shape.size() != 3) {
    SPDL_FAIL(
        core::detail::format(
            "Expected 3D buffer [num_frames, h*1.5, width]. Found: {}D",
            nv12_batch.shape.size()));
  }

  size_t num_frames = nv12_batch.shape[0];

  auto h2 = nv12_batch.shape[1];
  auto width = nv12_batch.shape[2];

  if (h2 % 3 != 0) {
    SPDL_FAIL(
        core::detail::format(
            "The height of NV12 image (h*1.5) must be divisible by 3. Found: {}",
            h2));
  }
  auto height = h2 / 3 * 2;

  auto ret = cuda_buffer({num_frames, 3, height, width}, cfg);

  auto* src = static_cast<const uint8_t*>(nv12_batch.data());
  auto* dst = static_cast<uint8_t*>(ret->data());

  Fn(reinterpret_cast<CUstream>(cfg.stream),
     src,
     static_cast<int>(width),
     dst,
     static_cast<int>(width),
     static_cast<int>(width),
     static_cast<int>(height),
     static_cast<int>(num_frames),
     coefficients);

  if (sync) {
    CHECK_CUDA(
        cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(cfg.stream)),
        "Failed to synchronize stream after batched color conversion.");
  }

  return ret;
}
} // namespace

CUDABufferPtr nv12_to_planar_rgb(
    const CUDABuffer& nv12_batch,
    const CUDAConfig& cfg,
    core::ColorMatrix matrix,
    core::ColorRange range,
    bool sync) {
  return nv12_to_rgb<detail::nv12_to_planar_rgb>(
      nv12_batch, cfg, matrix, range, sync);
}

CUDABufferPtr nv12_to_planar_bgr(
    const CUDABuffer& nv12_batch,
    const CUDAConfig& cfg,
    core::ColorMatrix matrix,
    core::ColorRange range,
    bool sync) {
  return nv12_to_rgb<detail::nv12_to_planar_bgr>(
      nv12_batch, cfg, matrix, range, sync);
}
} // namespace spdl::cuda
