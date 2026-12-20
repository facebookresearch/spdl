/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvjpeg/decoding.h>

#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/types.h>
#include "libspdl/core/detail/format.h"
#include "libspdl/cuda/detail/utils.h"

#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/nvjpeg/detail/utils.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#ifdef SPDL_USE_NPPI
#include "libspdl/cuda/npp/detail/resize.h"
#include "libspdl/cuda/npp/detail/utils.h"
#endif

namespace spdl::cuda {
namespace {

cudaStream_t as_cuda_stream(uintptr_t stream) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  return reinterpret_cast<cudaStream_t>(stream);
}

// The JPEG states of a thread on a device, used in turn.
//
// `nvjpegDecode` can return before the device work completes, and the next
// call with the same state overwrites the state while the device still uses
// it. So each state has an event, recorded after its decoding. Before a state
// is used again, the thread waits for the event. The event is created with
// `cudaEventBlockingSync`, so the thread sleeps instead of spinning. With two
// states, the host can prepare the next image while the device decodes the
// previous one.
class JpegStatePool {
 public:
  explicit JpegStatePool(nvjpegHandle_t handle) {
    for (auto& slot : slots_) {
      slot.state = detail::get_nvjpeg_jpeg_state(handle);
      CHECK_CUDA(
          cudaEventCreateWithFlags(
              &slot.event, cudaEventBlockingSync | cudaEventDisableTiming),
          "Failed to create a CUDA event.");
    }
  }

  ~JpegStatePool() {
    for (auto& slot : slots_) {
      if (slot.event) {
        cudaEventDestroy(slot.event);
      }
    }
  }

  JpegStatePool(const JpegStatePool&) = delete;
  JpegStatePool& operator=(const JpegStatePool&) = delete;
  JpegStatePool(JpegStatePool&&) = delete;
  JpegStatePool& operator=(JpegStatePool&&) = delete;

  // Return the next state, after its previous decoding completes.
  nvjpegJpegState_t acquire() {
    auto& slot = slots_[next_];
    if (slot.pending) {
      TRACE_EVENT("decoding", "cudaEventSynchronize");
      CHECK_CUDA(
          cudaEventSynchronize(slot.event),
          "Failed to wait for the previous NVJPEG decoding.");
      slot.pending = false;
    }
    return slot.state.get();
  }

  // Mark the end of the decoding with the state returned by `acquire`.
  void release(cudaStream_t stream) {
    auto& slot = slots_[next_];
    CHECK_CUDA(
        cudaEventRecord(slot.event, stream), "Failed to record a CUDA event.");
    slot.pending = true;
    next_ = (next_ + 1) % slots_.size();
  }

 private:
  struct Slot {
    detail::nvjpegStatePtr state;
    cudaEvent_t event = nullptr;
    bool pending = false;
  };
  std::array<Slot, 2> slots_;
  size_t next_ = 0;
};

// The intermediate buffer for the images that are resized, kept by each thread
// for each device and used again by the next batch.
//
// The buffer is used only on the device by the decoding and the resize of one
// batch. An event is recorded after the resize. Before the next batch writes
// the buffer, the thread waits for that event, so the previous resize has read
// the buffer. (With `sync=true`, the event is already complete.) The wait is on
// the host, because the hardware decoder does not always wait for the work
// queued on its stream.
class IntermediateBuffer {
 public:
  IntermediateBuffer() {
    CHECK_CUDA(
        cudaEventCreateWithFlags(
            &event_, cudaEventBlockingSync | cudaEventDisableTiming),
        "Failed to create a CUDA event.");
  }

  ~IntermediateBuffer() {
    // At process exit, the CUDA runtime can be unloaded already. The errors
    // are ignored.
    if (data_) {
      cudaFree(data_);
    }
    cudaEventDestroy(event_);
  }

  IntermediateBuffer(const IntermediateBuffer&) = delete;
  IntermediateBuffer& operator=(const IntermediateBuffer&) = delete;
  IntermediateBuffer(IntermediateBuffer&&) = delete;
  IntermediateBuffer& operator=(IntermediateBuffer&&) = delete;

  // Return a buffer of at least `size` bytes, after the previous batch has
  // finished using it.
  void* acquire(size_t size) {
    if (pending_) {
      TRACE_EVENT("decoding", "cudaEventSynchronize");
      CHECK_CUDA(
          cudaEventSynchronize(event_),
          "Failed to wait for the previous NVJPEG resize.");
      pending_ = false;
    }
    if (size > size_) {
      if (data_) {
        CHECK_CUDA(cudaFree(data_), "Failed to free CUDA memory.");
        data_ = nullptr;
        size_ = 0;
      }
      TRACE_EVENT("decoding", "cudaMalloc");
      CHECK_CUDA(cudaMalloc(&data_, size), "Failed to allocate CUDA memory.");
      size_ = size;
    }
    return data_;
  }

  // Mark the end of the work that uses the buffer on `stream`.
  void release(cudaStream_t stream) {
    CHECK_CUDA(
        cudaEventRecord(event_, stream), "Failed to record a CUDA event.");
    pending_ = true;
  }

 private:
  void* data_ = nullptr;
  size_t size_ = 0;
  cudaEvent_t event_ = nullptr;
  bool pending_ = false;
};

IntermediateBuffer& get_intermediate_buffer(int device_index) {
  thread_local std::map<int, std::unique_ptr<IntermediateBuffer>> buffers;
  auto& buffer = buffers[device_index];
  if (!buffer) {
    buffer = std::make_unique<IntermediateBuffer>();
  }
  return *buffer;
}

JpegStatePool& get_jpeg_state_pool(nvjpegHandle_t handle, int device_index) {
  // Note: Creation/destruction of nvjpegJpegState_t is thread-safe, however,
  // looking at the trace, it appears that they have internal locking mechanism
  // which make these operations as slow as several hudreds milliseconds in
  // multithread situation. So we use thread local.
  thread_local std::map<int, std::unique_ptr<JpegStatePool>> pools;
  auto& pool = pools[device_index];
  if (!pool) {
    pool = std::make_unique<JpegStatePool>(handle);
  }
  return *pool;
}

// Wait on the host until the work queued on `stream` completes.
//
// The hardware JPEG decoder does not always wait for the work that is already
// queued on its stream before it writes the output (seen on H100 and GB300).
// The output memory can still be in use by that work, for example when an
// allocator reuses memory in the order of the stream. The event is created
// with `cudaEventBlockingSync`, so the thread sleeps while it waits.
void wait_for_stream(cudaStream_t stream, int device_index) {
  struct Event {
    cudaEvent_t event = nullptr;
    Event() = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    Event(Event&&) = delete;
    Event& operator=(Event&&) = delete;
    ~Event() {
      if (event) {
        cudaEventDestroy(event);
      }
    }
  };
  thread_local std::map<int, Event> events;
  auto& event = events[device_index].event;
  if (!event) {
    CHECK_CUDA(
        cudaEventCreateWithFlags(
            &event, cudaEventBlockingSync | cudaEventDisableTiming),
        "Failed to create a CUDA event.");
  }
  CHECK_CUDA(cudaEventRecord(event, stream), "Failed to record a CUDA event.");
  TRACE_EVENT("decoding", "cudaEventSynchronize");
  CHECK_CUDA(
      cudaEventSynchronize(event),
      "Failed to wait for the work queued on the stream.");
}

std::tuple<size_t, bool> get_shape(nvjpegOutputFormat_t out_fmt) {
  switch (out_fmt) {
    // TODO: Support NVJPEG_OUTPUT_YUV?
    case NVJPEG_OUTPUT_RGB:
      [[fallthrough]];
    case NVJPEG_OUTPUT_BGR:
      return {3, false};
    case NVJPEG_OUTPUT_RGBI:
      [[fallthrough]];
    case NVJPEG_OUTPUT_BGRI:
      return {3, true};
    case NVJPEG_OUTPUT_Y:
      return {1, false};
    default:
      // It should be already handled by `get_nvjpeg_output_format`
      SPDL_FAIL_INTERNAL(
          core::detail::format(
              "Unexpected output format: {}", detail::to_string(out_fmt)));
  }
}

bool validate_resize_dimensions(int scale_width, int scale_height) {
  const bool has_width = scale_width > 0;
  const bool has_height = scale_height > 0;
  if (has_width != has_height) {
    SPDL_FAIL("`scale_width` and `scale_height` must both be positive.");
  }
  return has_width;
}

std::tuple<CUDABufferPtr, detail::NVJPEGImageLayout> get_output(
    nvjpegOutputFormat_t out_fmt,
    size_t height,
    size_t width,
    const CUDAConfig& cuda_config,
    std::optional<size_t> batch_size = std::nullopt) {
  auto [num_channels, interleaved] = get_shape(out_fmt);

  auto buffer = [&](const size_t ch, bool interleaved_2) {
    return batch_size
        ? (interleaved_2
               ? cuda_buffer({*batch_size, height, width, ch}, cuda_config)
               : cuda_buffer({*batch_size, ch, height, width}, cuda_config))
        : (interleaved_2 ? cuda_buffer({height, width, ch}, cuda_config)
                         : cuda_buffer({ch, height, width}, cuda_config));
  }(num_channels, interleaved);

  return {
      std::move(buffer),
      detail::NVJPEGImageLayout{
          .width = width,
          .height = height,
          .num_channels = num_channels,
          .interleaved = interleaved}};
}

const unsigned char* as_bytes(std::string_view data) {
  return reinterpret_cast<const unsigned char*>(data.data());
}

void decode_single(
    std::string_view data,
    nvjpegOutputFormat_t fmt,
    nvjpegImage_t& image,
    cudaStream_t stream,
    int device_index,
    const std::string& error_message) {
  auto nvjpeg = detail::get_nvjpeg();
  auto& states = get_jpeg_state_pool(nvjpeg, device_index);

  // Note: backend is not used by NVJPEG API when using nvjpegDecode().
  //
  // https://docs.nvidia.com/cuda/nvjpeg/index.html#decode-apisingle-phase
  // >> From CUDA 11 onwards, nvjpegDecode() picks the best available back-end
  // >> for a given image, user no longer has control on this. If there is a
  // >> need to select the back-end, then consider using nvjpegDecodeJpeg.
  // >> This is a new API added in CUDA 11 which allows user to control the
  // >> back-end.
  auto* state = states.acquire();
  TRACE_EVENT("decoding", "nvjpegDecode");
  CHECK_NVJPEG(
      nvjpegDecode(
          nvjpeg, state, as_bytes(data), data.size(), fmt, &image, stream),
      error_message);
  states.release(stream);
}

std::tuple<CUDABufferPtr, detail::NVJPEGImageLayout, nvjpegImage_t> decode(
    std::string_view data,
    nvjpegOutputFormat_t fmt,
    const CUDAConfig& cuda_config) {
  int num_components;
  nvjpegChromaSubsampling_t subsampling;
  thread_local int widths[NVJPEG_MAX_COMPONENT];
  thread_local int heights[NVJPEG_MAX_COMPONENT];
  {
    TRACE_EVENT("decoding", "nvjpegGetImageInfo");
    CHECK_NVJPEG(
        nvjpegGetImageInfo(
            detail::get_nvjpeg(),
            as_bytes(data),
            data.size(),
            &num_components,
            &subsampling,
            widths,
            heights),
        "Failed to fetch image information.");
  }

  auto [buffer, meta] = get_output(fmt, heights[0], widths[0], cuda_config);
  nvjpegImage_t image{};
  detail::wrap_nvjpeg_image(buffer->data(), meta, image);
  decode_single(
      data,
      fmt,
      image,
      as_cuda_stream(cuda_config.stream),
      cuda_config.device_index,
      "Failed to decode an image.");
  return {std::move(buffer), meta, image};
}

detail::NVJPEGImageLayout
get_layout(nvjpegOutputFormat_t fmt, size_t height, size_t width) {
  auto [num_channels, interleaved] = get_shape(fmt);
  return {
      .width = width,
      .height = height,
      .num_channels = num_channels,
      .interleaved = interleaved};
}

size_t get_num_bytes(const detail::NVJPEGImageLayout& layout) {
  return layout.width * layout.height * layout.num_channels;
}

detail::NVJPEGImageInfo inspect_single(std::string_view data, size_t index) {
  int num_components;
  nvjpegChromaSubsampling_t subsampling;
  int widths[NVJPEG_MAX_COMPONENT];
  int heights[NVJPEG_MAX_COMPONENT];
  TRACE_EVENT("decoding", "nvjpegGetImageInfo");
  const auto status = nvjpegGetImageInfo(
      detail::get_nvjpeg(),
      as_bytes(data),
      data.size(),
      &num_components,
      &subsampling,
      widths,
      heights);
  if (status != NVJPEG_STATUS_SUCCESS) {
    SPDL_FAIL(
        core::detail::format(
            "Failed to parse the JPEG header of the image at index {}. ({})",
            index,
            detail::to_string(status)));
  }
  return {
      .width = static_cast<size_t>(widths[0]),
      .height = static_cast<size_t>(heights[0]),
      .batch_supported = false};
}

detail::NVJPEGBatchedDecoder* get_batched_decoder(
    int device_index,
    const std::optional<std::string>& backend) {
  const auto selected =
      detail::get_nvjpeg_batched_backend(device_index, backend);
  return selected ? &detail::get_nvjpeg_batched_decoder(device_index, *selected)
                  : nullptr;
}

// Without the batched decoder, all the images are decoded one by one.
std::vector<detail::NVJPEGImageInfo> inspect_batch(
    const std::vector<std::string_view>& dataset,
    detail::NVJPEGBatchedDecoder* decoder) {
  std::vector<detail::NVJPEGImageInfo> infos;
  infos.reserve(dataset.size());
  for (size_t i = 0; i < dataset.size(); ++i) {
    infos.push_back(
        decoder ? decoder->inspect(dataset[i], i)
                : inspect_single(dataset[i], i));
  }
  return infos;
}

// Decode the supported images with one batched call, then decode the other
// images one by one.
void decode_batch(
    const std::vector<std::string_view>& dataset,
    const std::vector<detail::NVJPEGImageInfo>& infos,
    std::vector<nvjpegImage_t>& images,
    nvjpegOutputFormat_t fmt,
    detail::NVJPEGBatchedDecoder* decoder,
    cudaStream_t stream,
    int device_index) {
  std::vector<const unsigned char*> data;
  std::vector<size_t> lengths;
  std::vector<nvjpegImage_t> destinations;
  for (size_t i = 0; i < dataset.size(); ++i) {
    if (infos[i].batch_supported) {
      data.push_back(as_bytes(dataset[i]));
      lengths.push_back(dataset[i].size());
      destinations.push_back(images[i]);
    }
  }
  if (!data.empty()) {
    wait_for_stream(stream, device_index);
    decoder->decode(data, lengths, destinations, fmt, stream);
  }
  for (size_t i = 0; i < dataset.size(); ++i) {
    if (!infos[i].batch_supported) {
      SPDL_VLOG(5) << "Decoding the image at index " << i
                   << " without the batched decoder.";
      decode_single(
          dataset[i],
          fmt,
          images[i],
          stream,
          device_index,
          core::detail::format("Failed to decode the image at index {}.", i));
    }
  }
}

void check_same_size(const std::vector<detail::NVJPEGImageInfo>& infos) {
  const auto& first = infos[0];
  for (size_t i = 1; i < infos.size(); ++i) {
    if (infos[i].width != first.width || infos[i].height != first.height) {
      SPDL_FAIL(
          core::detail::format(
              "When `scale_width` and `scale_height` are not given, all the images "
              "must have the same size. The image at index {} is {}x{} (width x height), "
              "but the image at index 0 is {}x{}.",
              i,
              infos[i].width,
              infos[i].height,
              first.width,
              first.height));
    }
  }
}

// Wrap consecutive regions of `data` as the images of `layouts`.
bool is_same_size(
    const detail::NVJPEGImageLayout& layout,
    int width,
    int height) {
  return layout.width == static_cast<size_t>(width) &&
      layout.height == static_cast<size_t>(height);
}

// Wrap the destinations of the decoding. An image that already has the output
// size is decoded directly into its slot of the output buffer. The other
// images are decoded into consecutive regions of `temp_data`, and resized
// later.
std::vector<nvjpegImage_t> wrap_images(
    const std::vector<detail::NVJPEGImageLayout>& layouts,
    void* out_data,
    const detail::NVJPEGImageLayout& out_meta,
    void* temp_data) {
  std::vector<nvjpegImage_t> images(layouts.size());
  auto* ptr = static_cast<uint8_t*>(temp_data);
  for (size_t i = 0; i < layouts.size(); ++i) {
    if (is_same_size(
            layouts[i],
            static_cast<int>(out_meta.width),
            static_cast<int>(out_meta.height))) {
      detail::wrap_nvjpeg_image(out_data, out_meta, images[i], i);
    } else {
      detail::wrap_nvjpeg_image(ptr, layouts[i], images[i]);
      ptr += get_num_bytes(layouts[i]);
    }
  }
  return images;
}

#ifdef SPDL_USE_NPPI
// Resize the images that do not have the output size, without synchronization.
void resize_batch(
    nvjpegOutputFormat_t fmt,
    const std::vector<nvjpegImage_t>& decoded,
    const std::vector<detail::NVJPEGImageLayout>& layouts,
    void* out_data,
    const detail::NVJPEGImageLayout& out_meta,
    const CUDAConfig& cuda_config) {
  const NppStreamContext npp_context = detail::get_npp_stream_context(
      cuda_config.stream, cuda_config.device_index);
  nvjpegImage_t out_wrapper{};
  for (size_t i = 0; i < decoded.size(); ++i) {
    if (is_same_size(
            layouts[i],
            static_cast<int>(out_meta.width),
            static_cast<int>(out_meta.height))) {
      continue;
    }
    detail::wrap_nvjpeg_image(out_data, out_meta, out_wrapper, i);
    detail::resize_npp(
        fmt,
        decoded[i],
        static_cast<int>(layouts[i].width),
        static_cast<int>(layouts[i].height),
        out_wrapper,
        static_cast<int>(out_meta.width),
        static_cast<int>(out_meta.height),
        npp_context,
        false);
  }
}
#endif

} // namespace

CUDABufferPtr decode_image_nvjpeg(
    const std::string_view& data,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync) {
  const bool resize = validate_resize_dimensions(scale_width, scale_height);
  auto fmt = detail::get_nvjpeg_output_format(pix_fmt);

  detail::CUDAContextPushGuard context_guard{cuda_config.device_index};

  auto [buffer, src_meta, decoded] = decode(data, fmt, cuda_config);

  if (resize && !is_same_size(src_meta, scale_width, scale_height)) {
#ifndef SPDL_USE_NPPI
    SPDL_FAIL(
        "Image resizing while decoding with NVJPEG requires SPDL to be compiled with NPPI support.");
#else
    CUDABufferPtr buffer2;
    detail::NVJPEGImageLayout meta2{};
    detail::CUDAStreamSyncOnExceptionGuard cleanup_guard{cuda_config.stream};
    std::tie(buffer2, meta2) =
        get_output(fmt, scale_height, scale_width, cuda_config);
    if (!buffer2) {
      SPDL_FAIL_INTERNAL("NVJPEG output allocation returned a null buffer.");
    }
    nvjpegImage_t resized{};
    detail::wrap_nvjpeg_image(buffer2->data(), meta2, resized);

    detail::resize_npp(
        fmt,
        decoded,
        static_cast<int>(src_meta.width),
        static_cast<int>(src_meta.height),
        resized,
        scale_width,
        scale_height,
        cuda_config.stream,
        cuda_config.device_index,
        sync);

    if (!sync) {
      detail::retain_cuda_storage_dependencies(
          buffer2->storage, {buffer->storage});
    }

    return buffer2;
#endif
  }

  if (sync) {
    CHECK_CUDA(
        cudaStreamSynchronize(as_cuda_stream(cuda_config.stream)),
        "Failed to synchronize stream after NVJPEG decoding.");
  }

  return std::move(buffer);
}

CUDABufferPtr decode_image_nvjpeg(
    const std::vector<std::string_view>& dataset,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync,
    const std::optional<std::string>& backend) {
  const auto batch_size = dataset.size();
  if (batch_size == 0) {
    SPDL_FAIL("No input is provided.");
  }
  const bool resize = validate_resize_dimensions(scale_width, scale_height);
#ifndef SPDL_USE_NPPI
  if (resize) {
    SPDL_FAIL(
        "Image resizing while decoding with NVJPEG requires SPDL to be compiled with NPPI support.");
  }
#endif
  auto fmt = detail::get_nvjpeg_output_format(pix_fmt);
  const auto stream = as_cuda_stream(cuda_config.stream);

  detail::CUDAContextPushGuard context_guard{cuda_config.device_index};
  auto* decoder = get_batched_decoder(cuda_config.device_index, backend);
  const auto infos = inspect_batch(dataset, decoder);
  if (!resize) {
    check_same_size(infos);
  }

  const int out_width = resize ? scale_width : static_cast<int>(infos[0].width);
  const int out_height =
      resize ? scale_height : static_cast<int>(infos[0].height);
  std::vector<detail::NVJPEGImageLayout> layouts;
  layouts.reserve(batch_size);
  // The images with a different size are decoded into one intermediate
  // allocation, and then resized.
  size_t temp_bytes = 0;
  for (const auto& info : infos) {
    layouts.push_back(get_layout(fmt, info.height, info.width));
    if (!is_same_size(layouts.back(), out_width, out_height)) {
      temp_bytes += get_num_bytes(layouts.back());
    }
  }

  auto [out_buffer, out_meta] =
      get_output(fmt, out_height, out_width, cuda_config, batch_size);
  if (!out_buffer) {
    SPDL_FAIL_INTERNAL("NVJPEG output allocation returned a null buffer.");
  }
  // With the default allocator, the intermediate buffer of the thread is used
  // again, because `cudaFree` waits for the device. A custom allocator (for
  // example, a caching allocator) gives the intermediate buffer of each call.
  auto* temp = temp_bytes > 0 && !cuda_config.allocator
      ? &get_intermediate_buffer(cuda_config.device_index)
      : nullptr;
  auto decoded_buffer = temp_bytes > 0 && !temp
      ? cuda_buffer({temp_bytes}, cuda_config)
      : CUDABufferPtr{};
  if (temp_bytes > 0 && !temp && !decoded_buffer) {
    SPDL_FAIL_INTERNAL("NVJPEG output allocation returned a null buffer.");
  }
  detail::CUDAStreamSyncOnExceptionGuard cleanup_guard{cuda_config.stream};

  void* temp_data = nullptr;
  if (temp) {
    temp_data = temp->acquire(temp_bytes);
  } else if (decoded_buffer) {
    temp_data = decoded_buffer->data();
  }
  auto decoded = wrap_images(layouts, out_buffer->data(), out_meta, temp_data);
  {
    // Record the end of the work on the intermediate buffer also when the
    // decoding fails, so that the next batch waits for the queued work.
    struct ReleaseGuard {
      IntermediateBuffer* temp;
      cudaStream_t stream;
      ~ReleaseGuard() {
        if (temp) {
          try {
            temp->release(stream);
          } catch (...) {
            SPDL_LOG(ERROR) << "Failed to record the NVJPEG resize event.";
          }
        }
      }
    } release_guard{temp, stream};
    decode_batch(
        dataset,
        infos,
        decoded,
        fmt,
        decoder,
        stream,
        cuda_config.device_index);
#ifdef SPDL_USE_NPPI
    if (temp_data) {
      resize_batch(
          fmt, decoded, layouts, out_buffer->data(), out_meta, cuda_config);
    }
#endif
  }

  if (sync) {
    CHECK_CUDA(
        cudaStreamSynchronize(stream),
        "Failed to synchronize stream after batch NVJPEG decoding.");
  } else if (decoded_buffer) {
    // If dependency-owner allocation throws, the caller must retain the sole
    // source-storage reference until cleanup_guard synchronizes the stream
    // during unwinding.
    detail::retain_cuda_storage_dependencies(
        out_buffer->storage, {decoded_buffer->storage});
  }

  return std::move(out_buffer);
}

} // namespace spdl::cuda
