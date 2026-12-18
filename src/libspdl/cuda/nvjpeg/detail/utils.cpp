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

#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <utility>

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
      SPDL_LOG(WARNING) << "Failed to destroy nvjpeg state: "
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
// Batched decoding
////////////////////////////////////////////////////////////////////////////////
void nvjpeg_stream_deleter::operator()(nvjpegJpegStream* p) const noexcept {
  if (p) {
    const auto status = nvjpegJpegStreamDestroy(p);
    if (status != NVJPEG_STATUS_SUCCESS) {
      SPDL_LOG(WARNING) << "Failed to destroy nvjpeg JPEG stream: "
                        << detail::to_string(status);
    }
  }
}

nvjpegHandle_t get_nvjpeg(int device_index, nvjpegBackend_t backend) {
  static std::mutex mutex;
  static std::map<std::pair<int, nvjpegBackend_t>, nvjpegHandle_t> handles;

  const std::lock_guard<std::mutex> lock{mutex};
  const auto key = std::make_pair(device_index, backend);
  if (auto it = handles.find(key); it != handles.end()) {
    return it->second;
  }
  nvjpegHandle_t h = nullptr;
  {
    TRACE_EVENT("decoding", "nvjpegCreateEx");
    const auto status =
        nvjpegCreateEx(backend, nullptr, nullptr, NVJPEG_FLAGS_DEFAULT, &h);
    if (status != NVJPEG_STATUS_SUCCESS) {
      SPDL_VLOG(1) << "The NVJPEG backend " << to_string(backend)
                   << " is not available on device " << device_index << ". ("
                   << to_string(status) << ")";
      h = nullptr;
    }
  }
  handles.emplace(key, h);
  return h;
}

std::optional<nvjpegBackend_t> select_nvjpeg_batched_backend(
    bool has_hardware,
    const std::optional<std::string>& backend) {
  if (!backend) {
    // Without hardware decoders, the batched decoder is not faster than
    // `nvjpegDecode` for small batches, so it is not used by default.
    return has_hardware ? std::optional{NVJPEG_BACKEND_HARDWARE} : std::nullopt;
  }
  if (*backend == "hardware") {
    if (!has_hardware) {
      SPDL_FAIL("The hardware JPEG decoder is not available on the device.");
    }
    return NVJPEG_BACKEND_HARDWARE;
  }
  if (*backend == "gpu_hybrid") {
    return NVJPEG_BACKEND_GPU_HYBRID;
  }
  SPDL_FAIL(
      core::detail::format(
          "Unexpected backend: {}. Supported values are \"hardware\" and \"gpu_hybrid\".",
          *backend));
}

namespace {
NVJPEGHardwareInfo probe_nvjpeg_hardware(int device_index) {
  static std::mutex mutex;
  static std::map<int, NVJPEGHardwareInfo> infos;
  const std::lock_guard<std::mutex> lock{mutex};
  if (auto it = infos.find(device_index); it != infos.end()) {
    return it->second;
  }
  NVJPEGHardwareInfo info{.available = false, .multi_engine = false};
  nvjpegHandle_t h = nullptr;
  if (nvjpegCreateEx(
          NVJPEG_BACKEND_HARDWARE,
          nullptr,
          nullptr,
          NVJPEG_FLAGS_DEFAULT,
          &h) == NVJPEG_STATUS_SUCCESS) {
    unsigned int num_engines = 0, num_cores_per_engine = 0;
    info.available = true;
    info.multi_engine =
        nvjpegGetHardwareDecoderInfo(h, &num_engines, &num_cores_per_engine) ==
            NVJPEG_STATUS_SUCCESS &&
        num_engines > 1;
    nvjpegDestroy(h);
  }
  infos.emplace(device_index, info);
  return info;
}
} // namespace

NVJPEGHardwareInfo get_nvjpeg_hardware_info(int device_index) {
  thread_local std::map<int, NVJPEGHardwareInfo> cache;
  if (auto it = cache.find(device_index); it != cache.end()) {
    return it->second;
  }
  return cache.emplace(device_index, probe_nvjpeg_hardware(device_index))
      .first->second;
}

std::optional<nvjpegBackend_t> get_nvjpeg_batched_backend(
    int device_index,
    const std::optional<std::string>& backend) {
  return select_nvjpeg_batched_backend(
      get_nvjpeg_hardware_info(device_index).available, backend);
}

namespace {
nvjpegHandle_t get_nvjpeg_or_fail(int device_index, nvjpegBackend_t backend) {
  auto h = get_nvjpeg(device_index, backend);
  if (!h) {
    SPDL_FAIL(
        core::detail::format(
            "Failed to create the NVJPEG library handle with {} on device {}.",
            to_string(backend),
            device_index));
  }
  return h;
}

nvjpegStreamPtr create_jpeg_stream(nvjpegHandle_t handle) {
  nvjpegJpegStream_t stream = nullptr;
  CHECK_NVJPEG(
      nvjpegJpegStreamCreate(handle, &stream),
      "Failed to create nvjpeg JPEG stream.");
  return nvjpegStreamPtr{stream};
}
} // namespace

// Concurrent batched decoding on one device competes inside nvJPEG, which
// costs CPU time and throughput, so the calls are serialized per device.
namespace {
NVJPEGDeviceSync& find_nvjpeg_device_sync(int device_index) {
  static std::mutex mutex;
  static std::map<int, std::unique_ptr<NVJPEGDeviceSync>> syncs;
  const std::lock_guard<std::mutex> lock{mutex};
  auto& sync = syncs[device_index];
  if (!sync) {
    sync = std::make_unique<NVJPEGDeviceSync>();
  }
  return *sync;
}
} // namespace

NVJPEGDeviceSync& get_nvjpeg_device_sync(int device_index) {
  thread_local std::map<int, NVJPEGDeviceSync*> cache;
  auto& sync = cache[device_index];
  if (!sync) {
    sync = &find_nvjpeg_device_sync(device_index);
  }
  return *sync;
}

NVJPEGBatchedDecoder::NVJPEGBatchedDecoder(
    int device_index,
    nvjpegBackend_t backend)
    : backend_{backend},
      handle_{get_nvjpeg_or_fail(device_index, backend)},
      state_{get_nvjpeg_jpeg_state(handle_)},
      parser_{create_jpeg_stream(handle_)},
      device_sync_{&get_nvjpeg_device_sync(device_index)} {}

nvjpegBackend_t NVJPEGBatchedDecoder::backend() const {
  return backend_;
}

NVJPEGCallerScope::NVJPEGCallerScope(NVJPEGDeviceSync& sync) : sync_{sync} {
  ++sync_.num_callers;
}

NVJPEGCallerScope::~NVJPEGCallerScope() {
  --sync_.num_callers;
}

bool NVJPEGCallerScope::has_other_callers() const {
  return sync_.num_callers.load() > 1;
}

bool use_batched_decoder(size_t width, size_t height, bool concurrent) {
  return !concurrent || width * height >= kMinBatchedPixelsWhenConcurrent;
}

NVJPEGImageInfo NVJPEGBatchedDecoder::inspect(
    std::string_view data,
    size_t index) {
  TRACE_EVENT("decoding", "nvjpegJpegStreamParseHeader");
  const auto status = nvjpegJpegStreamParseHeader(
      handle_,
      reinterpret_cast<const unsigned char*>(data.data()),
      data.size(),
      parser_.get());
  if (status != NVJPEG_STATUS_SUCCESS) {
    SPDL_FAIL(
        core::detail::format(
            "Failed to parse the JPEG header of the image at index {}. ({})",
            index,
            to_string(status)));
  }
  unsigned int width = 0, height = 0;
  CHECK_NVJPEG(
      nvjpegJpegStreamGetComponentDimensions(parser_.get(), 0, &width, &height),
      "Failed to fetch the image size.");
  int unsupported = 1;
  CHECK_NVJPEG(
      nvjpegDecodeBatchedSupported(handle_, parser_.get(), &unsupported),
      "Failed to check if the batched decoder supports the image.");
  return {
      .width = width, .height = height, .batch_supported = unsupported == 0};
}

void NVJPEGBatchedDecoder::decode(
    const std::vector<const unsigned char*>& data,
    const std::vector<size_t>& lengths,
    std::vector<nvjpegImage_t>& destinations,
    nvjpegOutputFormat_t output_format,
    cudaStream_t stream) {
  const auto batch_size = static_cast<int>(data.size());
  const std::lock_guard<std::mutex> lock{device_sync_->mutex};
  if (batch_size != batch_size_ || output_format != output_format_) {
    TRACE_EVENT("decoding", "nvjpegDecodeBatchedInitialize");
    batch_size_ = 0;
    CHECK_NVJPEG(
        nvjpegDecodeBatchedInitialize(
            handle_, state_.get(), batch_size, 1, output_format),
        "Failed to initialize the batched decoder.");
    batch_size_ = batch_size;
    output_format_ = output_format;
  }
  TRACE_EVENT("decoding", "nvjpegDecodeBatched");
  const auto status = nvjpegDecodeBatched(
      handle_,
      state_.get(),
      data.data(),
      lengths.data(),
      destinations.data(),
      stream);
  if (status != NVJPEG_STATUS_SUCCESS) {
    // Initialize the state again at the next call.
    batch_size_ = 0;
    SPDL_FAIL(
        core::detail::format(
            "Failed to decode a batch of {} images with {}. ({})",
            batch_size,
            to_string(backend_),
            to_string(status)));
  }
}

NVJPEGBatchedDecoder& get_nvjpeg_batched_decoder(
    int device_index,
    nvjpegBackend_t backend) {
  // Creation of nvjpeg states is slow when threads compete, so each thread
  // keeps its own decoders.
  thread_local std::map<
      std::pair<int, nvjpegBackend_t>,
      std::unique_ptr<NVJPEGBatchedDecoder>>
      decoders;
  auto& decoder = decoders[std::make_pair(device_index, backend)];
  if (!decoder) {
    decoder = std::make_unique<NVJPEGBatchedDecoder>(device_index, backend);
  }
  return *decoder;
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
      SPDL_LOG(ERROR)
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
