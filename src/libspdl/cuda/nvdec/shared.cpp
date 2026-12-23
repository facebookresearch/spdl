/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvdec/shared.h>

#include <libspdl/cuda/nvdec/batcher.h>

#include "libspdl/core/detail/logging.h"
#include "libspdl/cuda/detail/utils.h"

#include <cuda.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace spdl::cuda {
namespace {
// Allocation from the device's memory pool, so that intermediate outputs do
// not synchronize the device as `cudaFree` does.
cuda_allocator stream_ordered_allocator(int device_index) {
  return {
      [](size_t size, int device, uintptr_t stream) -> uintptr_t {
        detail::CUDAContextPushGuard guard{device};
        CUdeviceptr ptr = 0;
        CHECK_CU(
            cuMemAllocAsync(
                &ptr,
                size,
                reinterpret_cast<CUstream>(stream)), // NOLINT
            "Failed to allocate an intermediate output.");
        return ptr;
      },
      [device_index](uintptr_t ptr) {
        // The users of an output wait for their reads before releasing it.
        detail::CUDAContextPushGuard guard{device_index};
        if (auto status = cuMemFreeAsync(ptr, CU_STREAM_PER_THREAD);
            status != CUDA_SUCCESS) {
          SPDL_LOG(WARNING) << "Failed to free an intermediate output ("
                            << detail::get_error_name(status) << ")";
        }
      }};
}
} // namespace

std::shared_ptr<CudaVideoDecoders> shared_cuda_video_decoders(
    int device_index) {
  static std::mutex mutex;
  static std::map<int, std::shared_ptr<CudaVideoDecoders>> decoders;
  std::lock_guard<std::mutex> lock{mutex};
  auto& ret = decoders[device_index];
  // A shut-down instance (e.g. by the exit hook of a test) is replaced, so
  // that SPDL's functions keep working.
  if (!ret || ret->is_shut_down()) {
    ret = std::make_shared<CudaVideoDecoders>(
        CUDAConfig{
            .device_index = device_index,
            .allocator = stream_ordered_allocator(device_index)},
        CudaVideoDecodersOptions{});
  }
  return ret;
}

CUDABuffer decode_clip(
    const CUDAConfig& config,
    spdl::core::VideoPacketsPtr packets,
    NvDecOutputFormat format,
    const CropArea& crop,
    int scale_width,
    int scale_height,
    OddSize odd_size,
    spdl::core::ColorMatrix color_matrix,
    spdl::core::ColorRange color_range) {
  CudaDecodeOptions options{
      .format = format,
      .crop = crop,
      .scale_width = scale_width > 0 ? scale_width : -1,
      .scale_height = scale_height > 0 ? scale_height : -1,
      .odd_size = odd_size,
      .color_matrix = color_matrix,
      .color_range = color_range};
  auto decoders = shared_cuda_video_decoders(config.device_index);
  try {
    return copy_frames(
        decoders->decode(std::move(packets), std::move(options)), config);
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(e.what());
  }
}

} // namespace spdl::cuda
