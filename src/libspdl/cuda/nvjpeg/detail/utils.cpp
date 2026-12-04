/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvjpeg/detail/utils.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"

#include <glog/logging.h>

#include <exception>
#include <mutex>
#include <set>

namespace spdl::cuda::detail {
////////////////////////////////////////////////////////////////////////////////
// NVJPEG library handle Singletons
////////////////////////////////////////////////////////////////////////////////

nvjpegHandle_t get_nvjpeg() {
  static nvjpegHandle_t h;
  static std::once_flag flag;
  std::call_once(flag, []() {
    TRACE_EVENT("decoding", "nvjpegCreateEx");
    CHECK_NVJPEG(
        nvjpegCreateEx(
            NVJPEG_BACKEND_DEFAULT, nullptr, nullptr, NVJPEG_FLAGS_DEFAULT, &h),
        "Failed to create the NVJPEG library handle.");
  });
  return h;
}

////////////////////////////////////////////////////////////////////////////////
// nvjpegJpegState_t
////////////////////////////////////////////////////////////////////////////////
void nvjpeg_state_deleter::operator()(nvjpegJpegState* p) const noexcept {
  TRACE_EVENT("decoding", "nvjpegJpegStateDestroy");
  if (p) {
    const auto status = destroy(p);
    if (status != NVJPEG_STATUS_SUCCESS) {
      LOG(WARNING) << "Failed to destroy nvjpeg state: "
                   << detail::to_string(status);
    }
  }
}

nvjpegStatePtr get_nvjpeg_jpeg_state(nvjpegHandle_t nvjpeg_handle) {
  nvjpegJpegState_t jpeg_state = nullptr;
  TRACE_EVENT("decoding", "nvjpegJpegStateCreate");
  CHECK_NVJPEG(
      nvjpegJpegStateCreate(nvjpeg_handle, &jpeg_state),
      "Failed to create nvjpeg JPEG state.");
  return nvjpegStatePtr(jpeg_state);
}

////////////////////////////////////////////////////////////////////////////////
// Misc utils
////////////////////////////////////////////////////////////////////////////////
template <typename T>
std::set<std::string> get_keys(const std::map<std::string, T>& mapping) {
  std::set<std::string> keys;
  for (const auto& [k, _] : mapping) {
    keys.insert(k);
  }
  return keys;
}

nvjpegBackend_t get_nvjpeg_backend(const std::optional<std::string>& v) {
  if (!v) {
    return NVJPEG_BACKEND_DEFAULT;
  }
  const static std::map<std::string, nvjpegBackend_t> mapping = {
      {"default", NVJPEG_BACKEND_DEFAULT},
      {"hybrid", NVJPEG_BACKEND_HYBRID},
      {"gpu_hybrid", NVJPEG_BACKEND_GPU_HYBRID},
      {"hardware", NVJPEG_BACKEND_HARDWARE}};

  auto& be = *v;
  if (mapping.contains(be)) {
    return mapping.at(be);
  }
  SPDL_FAIL(
      core::detail::format(
          "Unexpected backend: {}. Supported values are \"{}\"",
          be,
          core::detail::join(get_keys(mapping), "\", \"")));
}

nvjpegOutputFormat_t get_nvjpeg_output_format(const std::string& f) {
  const static std::map<std::string, nvjpegOutputFormat_t> mapping = {
      {"rgb", NVJPEG_OUTPUT_RGB},
      {"bgr", NVJPEG_OUTPUT_BGR},
      {"rgb24", NVJPEG_OUTPUT_RGBI},
      {"bgr24", NVJPEG_OUTPUT_BGRI}};

  if (mapping.contains(f)) {
    return mapping.at(f);
  }
  SPDL_FAIL(
      core::detail::format(
          "Unexpected pix_fmt: {}. Supported values are \"{}\"",
          f,
          core::detail::join(get_keys(mapping), "\", \"")));
}

std::string to_string(nvjpegStatus_t s) {
  switch (s) {
    case NVJPEG_STATUS_SUCCESS:
      return "NVJPEG_STATUS_SUCCESS";
    case NVJPEG_STATUS_NOT_INITIALIZED:
      return "NVJPEG_STATUS_NOT_INITIALIZED";
    case NVJPEG_STATUS_INVALID_PARAMETER:
      return "NVJPEG_STATUS_INVALID_PARAMETER";
    case NVJPEG_STATUS_BAD_JPEG:
      return "NVJPEG_STATUS_BAD_JPEG";
    case NVJPEG_STATUS_JPEG_NOT_SUPPORTED:
      return "NVJPEG_STATUS_JPEG_NOT_SUPPORTED";
    case NVJPEG_STATUS_ALLOCATOR_FAILURE:
      return "NVJPEG_STATUS_ALLOCATOR_FAILURE";
    case NVJPEG_STATUS_EXECUTION_FAILED:
      return "NVJPEG_STATUS_EXECUTION_FAILED";
    case NVJPEG_STATUS_ARCH_MISMATCH:
      return "NVJPEG_STATUS_ARCH_MISMATCH";
    case NVJPEG_STATUS_INTERNAL_ERROR:
      return "NVJPEG_STATUS_INTERNAL_ERROR";
    case NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED:
      return "NVJPEG_STATUS_IMPLEMENTATION_NOT_SUPPORTED";
    case NVJPEG_STATUS_INCOMPLETE_BITSTREAM:
      return "NVJPEG_STATUS_INCOMPLETE_BITSTREAM";
    default:
      return core::detail::format("Unknown nvjpegStatus_t code: {}", int(s));
  }
}

std::string to_string(nvjpegBackend_t b) {
  switch (b) {
    case NVJPEG_BACKEND_DEFAULT:
      return "NVJPEG_BACKEND_DEFAULT";
    case NVJPEG_BACKEND_HYBRID:
      return "NVJPEG_BACKEND_HYBRID";
    case NVJPEG_BACKEND_GPU_HYBRID:
      return "NVJPEG_BACKEND_GPU_HYBRID";
    case NVJPEG_BACKEND_HARDWARE:
      return "NVJPEG_BACKEND_HARDWARE";
    case NVJPEG_BACKEND_GPU_HYBRID_DEVICE:
      return "NVJPEG_BACKEND_GPU_HYBRID_DEVICE";
    case NVJPEG_BACKEND_HARDWARE_DEVICE:
      return "NVJPEG_BACKEND_HARDWARE_DEVICE";
#if NVJPEG_VER_MAJOR >= 13 || (NVJPEG_VER_MAJOR >= 12 && NVJPEG_VER_MINOR >= 2)
    case NVJPEG_BACKEND_LOSSLESS_JPEG:
      return "NVJPEG_BACKEND_LOSSLESS_JPEG";
#endif
    default:
      return core::detail::format("Unknown nvjpegBackend_t value: {}", int(b));
  }
}

std::string to_string(nvjpegOutputFormat_t f) {
  switch (f) {
    case NVJPEG_OUTPUT_UNCHANGED:
      return "NVJPEG_OUTPUT_UNCHANGED";
    case NVJPEG_OUTPUT_YUV:
      return "NVJPEG_OUTPUT_YUV";
    case NVJPEG_OUTPUT_Y:
      return "NVJPEG_OUTPUT_Y";
    case NVJPEG_OUTPUT_RGB:
      return "NVJPEG_OUTPUT_RGB";
    case NVJPEG_OUTPUT_BGR:
      return "NVJPEG_OUTPUT_BGR";
    case NVJPEG_OUTPUT_RGBI:
      return "NVJPEG_OUTPUT_RGBI";
    case NVJPEG_OUTPUT_BGRI:
      return "NVJPEG_OUTPUT_BGRI";
#if NVJPEG_VER_MAJOR >= 13 || (NVJPEG_VER_MAJOR >= 12 && NVJPEG_VER_MINOR >= 2)
    case NVJPEG_OUTPUT_UNCHANGEDI_U16:
      return "NVJPEG_OUTPUT_UNCHANGEDI_U16";
#endif
    default:
      return core::detail::format(
          "Unknown nvjpegOutputFormat_t value: {}", int(f));
  }
}

void wrap_nvjpeg_image(
    void* data,
    const NVJPEGImageLayout& layout,
    nvjpegImage_t& image,
    size_t batch) {
  image = {};
  auto* ptr = static_cast<uint8_t*>(data);
  ptr += batch * layout.height * layout.width * layout.num_channels;
  const size_t pitch =
      layout.interleaved ? layout.width * layout.num_channels : layout.width;
  const size_t num_planes = layout.interleaved ? 1 : layout.num_channels;
  for (size_t c = 0; c < num_planes; ++c) {
    image.channel[c] = ptr;
    image.pitch[c] = pitch;
    ptr += pitch * layout.height;
  }
}

namespace {
struct StorageWithDependencies {
  std::vector<CUDAStoragePtr> dependencies;
  CUDAStoragePtr storage;
};
} // namespace

void retain_cuda_storage_dependencies(
    CUDAStoragePtr& storage,
    std::vector<CUDAStoragePtr> dependencies) {
  auto* const ptr = storage.get();
  auto owner = std::make_shared<StorageWithDependencies>(
      std::move(dependencies), CUDAStoragePtr{});
  owner->storage = std::move(storage);
  storage = CUDAStoragePtr{std::move(owner), ptr};
}

CUDAStreamSyncOnExceptionGuard::CUDAStreamSyncOnExceptionGuard(
    uintptr_t stream,
    SynchronizeFn synchronize) noexcept
    : stream_{stream},
      synchronize_{synchronize},
      uncaught_exceptions_{std::uncaught_exceptions()} {}

CUDAStreamSyncOnExceptionGuard::~CUDAStreamSyncOnExceptionGuard() noexcept {
  if (std::uncaught_exceptions() <= uncaught_exceptions_) {
    return;
  }

  try {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    const auto stream = reinterpret_cast<cudaStream_t>(stream_);
    // cudaStreamSynchronize blocks until all preceding work finishes. Its
    // return value may report a delayed asynchronous failure, but that does not
    // mean the work remains in flight. Preserve the original exception and
    // report this secondary cleanup failure without terminating the process.
    if (const cudaError_t status = synchronize_(stream);
        status != cudaSuccess) {
      LOG(ERROR)
          << "Failed to synchronize CUDA stream during exception cleanup ("
          << cudaGetErrorName(status) << ": " << cudaGetErrorString(status)
          << ").";
    }
  } catch (...) {
    // Destructors cannot safely surface a secondary cleanup failure while
    // another exception is already unwinding.
  }
}

} // namespace spdl::cuda::detail
