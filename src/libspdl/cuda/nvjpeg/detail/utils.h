/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/cuda/storage.h"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nvjpeg.h>

namespace spdl::cuda::detail {

//////////////////////////////////////////////////////////////////////////////
// nvjpeg handle
//////////////////////////////////////////////////////////////////////////////

// TODO: Add support for cuda_allocator?
nvjpegHandle_t get_nvjpeg();

//////////////////////////////////////////////////////////////////////////////
// nvjpeg Jpeg state
//////////////////////////////////////////////////////////////////////////////
struct nvjpeg_state_deleter {
  using DestroyFn = decltype(&nvjpegJpegStateDestroy);

  DestroyFn destroy = nvjpegJpegStateDestroy;

  void operator()(nvjpegJpegState*) const noexcept;
};

using nvjpegStatePtr = std::unique_ptr<nvjpegJpegState, nvjpeg_state_deleter>;

nvjpegStatePtr get_nvjpeg_jpeg_state(nvjpegHandle_t);

//////////////////////////////////////////////////////////////////////////////
// Batched decoding
//////////////////////////////////////////////////////////////////////////////
struct nvjpeg_stream_deleter {
  void operator()(nvjpegJpegStream*) const noexcept;
};

using nvjpegStreamPtr =
    std::unique_ptr<nvjpegJpegStream, nvjpeg_stream_deleter>;

// Get the library handle of the given backend for the device.
// The handle is created once per device and backend.
// Return nullptr if the device does not support the backend.
// The CUDA context of the device must be current.
nvjpegHandle_t get_nvjpeg(int device_index, nvjpegBackend_t backend);

// Select the backend for batched decoding.
// If `backend` is `std::nullopt`, select the hardware backend if the device
// has hardware JPEG decoders. If the device does not have them, return
// `std::nullopt`, so that the images are decoded one by one.
std::optional<nvjpegBackend_t> select_nvjpeg_batched_backend(
    bool has_hardware,
    const std::optional<std::string>& backend);

struct NVJPEGHardwareInfo {
  // True if the device has hardware JPEG decoders.
  bool available;
  // True if the device has more than one hardware JPEG engine.
  bool multi_engine;
};

// Probe the hardware JPEG decoder of the device once, with a temporary handle.
// The CUDA context of the device must be current.
NVJPEGHardwareInfo get_nvjpeg_hardware_info(int device_index);

// Select the backend for batched decoding on the device.
// See `select_nvjpeg_batched_backend`.
std::optional<nvjpegBackend_t> get_nvjpeg_batched_backend(
    int device_index,
    const std::optional<std::string>& backend);

struct NVJPEGImageInfo {
  // The size of the first component.
  size_t width;
  size_t height;
  // True if the batched decoder supports the image.
  bool batch_supported;
};

// On devices with more than one hardware JPEG engine, nvJPEG runs the batched
// calls one at a time and waits for each with a sleep-poll loop. When several
// threads decode batches on such a device, images smaller than this pixel
// count are decoded faster one by one with `nvjpegDecode`.
constexpr size_t kMinBatchedPixelsWhenConcurrent = 1280 * 720;

// Return true if the image is decoded with the batched decoder.
// `concurrent` tells if the per-image path is preferred for small images
// because other threads decode batches on the device.
bool use_batched_decoder(size_t width, size_t height, bool concurrent);

struct NVJPEGDeviceSync {
  std::mutex mutex;
  std::atomic<int> num_callers{0};
};

NVJPEGDeviceSync& get_nvjpeg_device_sync(int device_index);

// Count the calling thread as a batch decoding caller on the device while the
// object is alive.
class NVJPEGCallerScope {
 public:
  explicit NVJPEGCallerScope(NVJPEGDeviceSync& sync);
  ~NVJPEGCallerScope();
  NVJPEGCallerScope(const NVJPEGCallerScope&) = delete;
  NVJPEGCallerScope& operator=(const NVJPEGCallerScope&) = delete;
  NVJPEGCallerScope(NVJPEGCallerScope&&) = delete;
  NVJPEGCallerScope& operator=(NVJPEGCallerScope&&) = delete;

  // Return true if other threads decode batches on the device.
  bool has_other_callers() const;

 private:
  NVJPEGDeviceSync& sync_;
};

// A handle, a state and a parser for batched decoding.
// Use one instance per thread, device and backend.
class NVJPEGBatchedDecoder {
 public:
  NVJPEGBatchedDecoder(int device_index, nvjpegBackend_t backend);

  nvjpegBackend_t backend() const;

  // Parse the header of the image at `index` of the batch.
  // Raise an error if the header is not valid.
  NVJPEGImageInfo inspect(std::string_view data, size_t index);

  void decode(
      const std::vector<const unsigned char*>& data,
      const std::vector<size_t>& lengths,
      std::vector<nvjpegImage_t>& destinations,
      nvjpegOutputFormat_t output_format,
      cudaStream_t stream);

 private:
  nvjpegBackend_t backend_;
  nvjpegHandle_t handle_;
  nvjpegStatePtr state_;
  nvjpegStreamPtr parser_;
  NVJPEGDeviceSync* device_sync_;
  int batch_size_ = 0;
  nvjpegOutputFormat_t output_format_ = NVJPEG_OUTPUT_UNCHANGED;
};

// Get the batched decoder of the calling thread for the device and backend.
NVJPEGBatchedDecoder& get_nvjpeg_batched_decoder(
    int device_index,
    nvjpegBackend_t backend);

//////////////////////////////////////////////////////////////////////////////
// Misc
//////////////////////////////////////////////////////////////////////////////
std::string to_string(nvjpegStatus_t);
std::string to_string(nvjpegBackend_t);
std::string to_string(nvjpegOutputFormat_t);

nvjpegBackend_t get_nvjpeg_backend(const std::optional<std::string>&);
nvjpegOutputFormat_t get_nvjpeg_output_format(const std::string&);

struct NVJPEGImageLayout {
  size_t width;
  size_t height;
  size_t num_channels;
  bool interleaved;
};

void wrap_nvjpeg_image(
    void* data,
    const NVJPEGImageLayout& layout,
    nvjpegImage_t& image,
    size_t batch = 0);

void retain_cuda_storage_dependencies(
    CUDAStoragePtr& storage,
    std::vector<CUDAStoragePtr> dependencies);

class CUDAStreamSyncOnExceptionGuard {
 public:
  using SynchronizeFn = cudaError_t (*)(cudaStream_t);

  explicit CUDAStreamSyncOnExceptionGuard(
      uintptr_t stream,
      SynchronizeFn synchronize = cudaStreamSynchronize) noexcept;
  ~CUDAStreamSyncOnExceptionGuard() noexcept;

  CUDAStreamSyncOnExceptionGuard(const CUDAStreamSyncOnExceptionGuard&) =
      delete;
  CUDAStreamSyncOnExceptionGuard& operator=(
      const CUDAStreamSyncOnExceptionGuard&) = delete;
  CUDAStreamSyncOnExceptionGuard(CUDAStreamSyncOnExceptionGuard&&) = delete;
  CUDAStreamSyncOnExceptionGuard& operator=(CUDAStreamSyncOnExceptionGuard&&) =
      delete;

 private:
  uintptr_t stream_;
  SynchronizeFn synchronize_;
  int uncaught_exceptions_;
};

} // namespace spdl::cuda::detail

#define CHECK_NVJPEG(expr, msg)                                         \
  do {                                                                  \
    auto _status = expr;                                                \
    if (_status != NVJPEG_STATUS_SUCCESS) {                             \
      SPDL_FAIL(                                                        \
          ::spdl::core::detail::format(                                 \
              "{} ({})", msg, spdl::cuda::detail::to_string(_status))); \
    }                                                                   \
  } while (0)
