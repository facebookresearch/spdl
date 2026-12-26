/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvjpeg/decoders.h>

#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/types.h>
#include "libspdl/core/detail/format.h"
#include "libspdl/cuda/detail/utils.h"

#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/resize.h"
#include "libspdl/cuda/nvjpeg/detail/utils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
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

// The decode buffer for the images that are resized, kept by a decoder state
// and used again by the next batch.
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

  size_t size() const {
    return size_;
  }

 private:
  void* data_ = nullptr;
  size_t size_ = 0;
  cudaEvent_t event_ = nullptr;
  bool pending_ = false;
};

// Marks the end of the device work that uses a resource, so that the next
// user, maybe on another stream, waits for it on the host. The event is
// created with `cudaEventBlockingSync`, so the thread sleeps while it waits.
class UseEvent {
 public:
  UseEvent() {
    CHECK_CUDA(
        cudaEventCreateWithFlags(
            &event_, cudaEventBlockingSync | cudaEventDisableTiming),
        "Failed to create a CUDA event.");
  }
  ~UseEvent() {
    cudaEventDestroy(event_);
  }
  UseEvent(const UseEvent&) = delete;
  UseEvent& operator=(const UseEvent&) = delete;
  UseEvent(UseEvent&&) = delete;
  UseEvent& operator=(UseEvent&&) = delete;

  void record(cudaStream_t stream) {
    CHECK_CUDA(
        cudaEventRecord(event_, stream), "Failed to record a CUDA event.");
    pending_ = true;
  }

  void wait() {
    if (pending_) {
      TRACE_EVENT("decoding", "cudaEventSynchronize");
      CHECK_CUDA(
          cudaEventSynchronize(event_),
          "Failed to wait for the previous NVJPEG decoding.");
      pending_ = false;
    }
  }

 private:
  cudaEvent_t event_ = nullptr;
  bool pending_ = false;
};

// A stream with the highest priority of the device, for the batched decoding
// with the hardware engines.
//
// During a batched decode, nvJPEG launches a small kernel for a few images at a
// time, and the host waits for each of them. When other work fills the GPU
// (for example, a training step), each small kernel waits until a running
// kernel completes, so the batched decode stops for most of its time. On a
// stream with a higher priority, the small kernels start when blocks of the
// running kernels complete. (This helps where nvJPEG runs the small kernels
// on this stream, as on A100. On H100, nvJPEG uses its own streams.)
//
// The work is ordered with the caller's stream by events, so the host does not
// wait more.
class PriorityStream {
 public:
  PriorityStream() {
    int lowest = 0, highest = 0;
    CHECK_CUDA(
        cudaDeviceGetStreamPriorityRange(&lowest, &highest),
        "Failed to get the range of stream priorities.");
    CHECK_CUDA(
        cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, highest),
        "Failed to create a CUDA stream.");
    CHECK_CUDA(
        cudaEventCreateWithFlags(&before_, cudaEventDisableTiming),
        "Failed to create a CUDA event.");
    CHECK_CUDA(
        cudaEventCreateWithFlags(&after_, cudaEventDisableTiming),
        "Failed to create a CUDA event.");
  }
  ~PriorityStream() {
    // At process exit, the CUDA runtime can be unloaded already. The errors
    // are ignored.
    cudaEventDestroy(after_);
    cudaEventDestroy(before_);
    cudaStreamDestroy(stream_);
  }
  PriorityStream(const PriorityStream&) = delete;
  PriorityStream& operator=(const PriorityStream&) = delete;
  PriorityStream(PriorityStream&&) = delete;
  PriorityStream& operator=(PriorityStream&&) = delete;

  // Order this stream after the work queued on `stream`, and return it.
  cudaStream_t begin(cudaStream_t stream) {
    CHECK_CUDA(
        cudaEventRecord(before_, stream), "Failed to record a CUDA event.");
    CHECK_CUDA(
        cudaStreamWaitEvent(stream_, before_, 0),
        "Failed to wait for a CUDA event.");
    return stream_;
  }

  // Order the work that is queued on `stream` later after this stream.
  void end(cudaStream_t stream) {
    CHECK_CUDA(
        cudaEventRecord(after_, stream_), "Failed to record a CUDA event.");
    CHECK_CUDA(
        cudaStreamWaitEvent(stream, after_, 0),
        "Failed to wait for a CUDA event.");
  }

 private:
  cudaStream_t stream_ = nullptr;
  cudaEvent_t before_ = nullptr;
  cudaEvent_t after_ = nullptr;
};

// The batched decoding with the hardware engines runs on a stream with the
// highest priority, unless `SPDL_NVJPEG_HIGH_PRIORITY_STREAM=0`.
bool use_priority_stream(nvjpegBackend_t backend) {
  static const bool enabled =
      !core::detail::is_turned_off_by_env("SPDL_NVJPEG_HIGH_PRIORITY_STREAM");
  return enabled && backend == NVJPEG_BACKEND_HARDWARE;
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

// Resize the images that do not have the output size, without synchronization.
void resize_batch(
    const std::vector<nvjpegImage_t>& decoded,
    const std::vector<detail::NVJPEGImageLayout>& layouts,
    void* out_data,
    const detail::NVJPEGImageLayout& out_meta,
    cudaStream_t stream) {
  const auto width = static_cast<int>(out_meta.width);
  const auto height = static_cast<int>(out_meta.height);
  std::vector<detail::ResizeSource> sources;
  for (size_t i = 0; i < decoded.size(); ++i) {
    if (!is_same_size(layouts[i], width, height)) {
      sources.push_back(
          {.data = decoded[i].channel[0],
           .pitch = static_cast<int>(decoded[i].pitch[0]),
           .width = static_cast<int>(layouts[i].width),
           .height = static_cast<int>(layouts[i].height),
           .index = static_cast<int>(i)});
    }
  }
  detail::resize_rgb(
      stream,
      sources,
      out_meta.interleaved,
      static_cast<uint8_t*>(out_data),
      width,
      height);
}

constexpr size_t kDecodeBufferStep = 2 * 1024 * 1024;

size_t round_up(size_t size, size_t step) {
  return (size + step - 1) / step * step;
}

int get_process_id() {
#ifdef _WIN32
  return _getpid();
#else
  return static_cast<int>(getpid());
#endif
}

// The states of one decoding call.
class DecoderState {
 public:
  DecoderState(int device_index, std::optional<nvjpegBackend_t> backend)
      : device_index_{device_index}, backend_{backend} {}

  // The batched decoder, created at the first use. nullptr if the backend
  // decodes the images one by one.
  detail::NVJPEGBatchedDecoder* batched() {
    if (backend_ && !batched_) {
      batched_ = std::make_unique<detail::NVJPEGBatchedDecoder>(
          device_index_, *backend_);
    }
    return batched_.get();
  }

  IntermediateBuffer& decode_buffer() {
    return decode_buffer_;
  }

  // Note: backend is not used by NVJPEG API when using nvjpegDecode().
  //
  // https://docs.nvidia.com/cuda/nvjpeg/index.html#decode-apisingle-phase
  // >> From CUDA 11 onwards, nvjpegDecode() picks the best available back-end
  // >> for a given image, user no longer has control on this.
  void decode_single(
      std::string_view data,
      nvjpegOutputFormat_t fmt,
      nvjpegImage_t& image,
      cudaStream_t stream,
      const std::string& error_message) {
    if (!singles_) {
      singles_ = std::make_unique<JpegStatePool>(detail::get_nvjpeg());
    }
    auto* state = singles_->acquire();
    TRACE_EVENT("decoding", "nvjpegDecode");
    CHECK_NVJPEG(
        nvjpegDecode(
            detail::get_nvjpeg(),
            state,
            as_bytes(data),
            data.size(),
            fmt,
            &image,
            stream),
        error_message);
    singles_->release(stream);
  }

  // Decode the supported images with batched calls of at most `max_batch`
  // images, then decode the other images one by one.
  //
  // `sync` tells that the caller waits for the stream before it returns the
  // state. Then the state needs no event after its last batched call.
  void decode_batch(
      const std::vector<std::string_view>& dataset,
      const std::vector<detail::NVJPEGImageInfo>& infos,
      std::vector<nvjpegImage_t>& images,
      nvjpegOutputFormat_t fmt,
      cudaStream_t stream,
      size_t max_batch,
      bool sync) {
    std::vector<size_t> supported;
    for (size_t i = 0; i < dataset.size(); ++i) {
      if (infos[i].batch_supported) {
        supported.push_back(i);
      }
    }
    if (!supported.empty()) {
      // The hardware JPEG decoder does not always wait for the work that is
      // already queued on its stream before it writes the output (seen on H100
      // and GB300). The output memory can still be in use by that work, for
      // example when an allocator reuses memory in the order of the stream.
      // So the host waits for that work.
      stream_event_.record(stream);
      stream_event_.wait();
    }
    {
      const bool priority =
          !supported.empty() && use_priority_stream(batched()->backend());
      if (priority && !priority_stream_) {
        priority_stream_ = std::make_unique<PriorityStream>();
      }
      const auto decode_stream =
          priority ? priority_stream_->begin(stream) : stream;
      // Also when a batched decode fails, so that the caller's stream (which
      // the caller synchronizes on an error) is ordered after the work.
      struct JoinGuard {
        PriorityStream* priority;
        cudaStream_t stream;
        ~JoinGuard() {
          if (priority) {
            try {
              priority->end(stream);
            } catch (...) {
              SPDL_LOG(ERROR) << "Failed to order the NVJPEG decoding stream.";
            }
          }
        }
      } join_guard{priority ? priority_stream_.get() : nullptr, stream};
      for (size_t start = 0; start < supported.size(); start += max_batch) {
        // A batched call writes the nvJPEG state, so the previous batched call
        // (maybe on another stream) must be complete.
        batched_done_.wait();
        const auto end = (std::min)(start + max_batch, supported.size());
        std::vector<const unsigned char*> data;
        std::vector<size_t> lengths;
        std::vector<nvjpegImage_t> destinations;
        for (size_t k = start; k < end; ++k) {
          data.push_back(as_bytes(dataset[supported[k]]));
          lengths.push_back(dataset[supported[k]].size());
          destinations.push_back(images[supported[k]]);
        }
        batched()->decode(data, lengths, destinations, fmt, decode_stream);
        // The next batched call with this state waits for this event. With
        // `sync`, the caller synchronizes the stream before it returns the
        // state, so the last batched call of the call records none.
        if (!sync || end < supported.size()) {
          batched_done_.record(decode_stream);
        }
      }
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
            core::detail::format("Failed to decode the image at index {}.", i));
      }
    }
  }

  // Wait for the work queued on `stream`. The thread sleeps while it waits,
  // instead of spinning in `cudaStreamSynchronize`.
  void synchronize(cudaStream_t stream) {
    TRACE_EVENT("decoding", "synchronize");
    done_.record(stream);
    done_.wait();
  }

 private:
  int device_index_;
  std::optional<nvjpegBackend_t> backend_;
  std::unique_ptr<detail::NVJPEGBatchedDecoder> batched_;
  // Created at the first image that the batched decoder does not support.
  std::unique_ptr<JpegStatePool> singles_;
  IntermediateBuffer decode_buffer_;
  UseEvent stream_event_;
  UseEvent batched_done_;
  UseEvent done_;
  // Created at the first batched decode with the hardware engines.
  std::unique_ptr<PriorityStream> priority_stream_;
};

// The resize kernel of a call is queued on the stream of the call, after the
// hardware decoding. If it is queued before the decoding completes, it waits
// on the GPU at the head of a hardware work queue, which other streams share
// (8 by default). Then the work of the other streams in that queue waits
// behind it, including the decoding of the caller that holds the decoder
// lock. So with `sync`, the host waits for the decoding before it queues the
// resize. It spins, because a sleeping thread wakes up later and delays the
// resize. (Without `sync`, the kernel is queued at once, and can delay the
// other streams in this way.)
void wait_before_resize(cudaStream_t stream) {
  CHECK_CUDA(
      cudaStreamSynchronize(stream),
      "Failed to synchronize stream before NVJPEG resize.");
}

// Wait for the work of a call before it returns. The thread sleeps after a
// resize. Without a resize, the thread spins, because the next decoding
// waits for this thread to return, and a sleeping thread wakes up later.
void wait_after_decoding(
    DecoderState& state,
    cudaStream_t stream,
    bool resized) {
  if (resized) {
    state.synchronize(stream);
    return;
  }
  CHECK_CUDA(
      cudaStreamSynchronize(stream),
      "Failed to synchronize stream after NVJPEG decoding.");
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
// Pool of decoder states
////////////////////////////////////////////////////////////////////////////////
class CudaJpegDecoders::Pool {
  struct Returner {
    Pool* pool;
    void operator()(DecoderState* state) const noexcept {
      pool->release(std::unique_ptr<DecoderState>{state});
    }
  };

 public:
  using Lease = std::unique_ptr<DecoderState, Returner>;

  Pool(int device_index, std::optional<size_t> max_states)
      : device_index_{device_index}, max_states_{max_states} {}

  ~Pool() {
    destroy(std::move(idle_));
  }

  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  Pool(Pool&&) = delete;
  Pool& operator=(Pool&&) = delete;

  // Resolve the backend. The CUDA context of the device must be current.
  void start(const std::optional<std::string>& backend) {
    const std::lock_guard<std::mutex> lock{start_mutex_};
    if (started_) {
      return;
    }
    has_hardware_ =
        detail::get_nvjpeg(device_index_, NVJPEG_BACKEND_HARDWARE) != nullptr;
    backend_ = backend && *backend == "single"
        ? std::nullopt
        : detail::select_nvjpeg_batched_backend(has_hardware_, backend);
    started_ = true;
  }

  std::optional<nvjpegBackend_t> backend() const {
    return backend_;
  }

  bool has_hardware() const {
    return has_hardware_;
  }

  // Take the most recently returned idle state, or create one. The CUDA
  // context of the device must be current.
  Lease acquire() {
    std::unique_lock<std::mutex> lock{mutex_};
    cv_.wait(lock, [&] {
      return shut_down_ || !idle_.empty() || !max_states_ ||
          num_states_ < *max_states_;
    });
    if (shut_down_) {
      SPDL_FAIL("The JPEG decoders are shut down.");
    }
    ++in_use_;
    if (!idle_.empty()) {
      auto state = std::move(idle_.back());
      idle_.pop_back();
      return Lease{state.release(), Returner{this}};
    }
    ++num_states_;
    lock.unlock();
    try {
      TRACE_EVENT("decoding", "CudaJpegDecoders::create_state");
      return Lease{new DecoderState(device_index_, backend_), Returner{this}};
    } catch (...) {
      lock.lock();
      --num_states_;
      --in_use_;
      cv_.notify_all();
      throw;
    }
  }

  void shutdown(bool wait) {
    std::vector<std::unique_ptr<DecoderState>> idle;
    {
      const std::lock_guard<std::mutex> lock{mutex_};
      if (!shut_down_) {
        shut_down_ = true;
        num_states_ -= idle_.size();
        idle = std::move(idle_);
        idle_.clear();
      }
    }
    cv_.notify_all();
    destroy(std::move(idle));
    if (wait) {
      std::unique_lock<std::mutex> lock{mutex_};
      cv_.wait(lock, [&] { return in_use_ == 0; });
    }
  }

  bool is_shut_down() const {
    const std::lock_guard<std::mutex> lock{mutex_};
    return shut_down_;
  }

  size_t num_states() const {
    const std::lock_guard<std::mutex> lock{mutex_};
    return num_states_;
  }

  void add_decode_buffer_bytes(size_t bytes) {
    decode_buffer_bytes_ += bytes;
  }

  size_t decode_buffer_bytes() const {
    return decode_buffer_bytes_;
  }

  // In a forked child process, CUDA cannot be used. Leak the states.
  void leak() {
    const std::lock_guard<std::mutex> lock{mutex_};
    for (auto& state : idle_) {
      (void)state.release();
    }
    idle_.clear();
  }

 private:
  void release(std::unique_ptr<DecoderState> state) noexcept {
    std::unique_lock<std::mutex> lock{mutex_};
    --in_use_;
    if (shut_down_) {
      --num_states_;
      lock.unlock();
      std::vector<std::unique_ptr<DecoderState>> states;
      states.push_back(std::move(state));
      destroy(std::move(states));
    } else {
      idle_.push_back(std::move(state));
      lock.unlock();
    }
    cv_.notify_all();
  }

  void destroy(std::vector<std::unique_ptr<DecoderState>> states) noexcept {
    if (states.empty()) {
      return;
    }
    size_t bytes = 0;
    for (const auto& state : states) {
      bytes += state->decode_buffer().size();
    }
    try {
      // At process exit, the CUDA runtime can be unloaded already. The errors
      // are ignored.
      detail::CUDAContextPushGuard context_guard{device_index_};
      states.clear();
    } catch (...) {
      SPDL_LOG(ERROR) << "Failed to free the NVJPEG decoder states.";
    }
    decode_buffer_bytes_ -= bytes;
  }

  int device_index_;
  std::optional<size_t> max_states_;

  std::mutex start_mutex_;
  bool started_ = false;
  bool has_hardware_ = false;
  std::optional<nvjpegBackend_t> backend_;

  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::unique_ptr<DecoderState>> idle_;
  size_t num_states_ = 0;
  size_t in_use_ = 0;
  bool shut_down_ = false;
  std::atomic<size_t> decode_buffer_bytes_ = 0;
};

////////////////////////////////////////////////////////////////////////////////
// CudaJpegDecoders
////////////////////////////////////////////////////////////////////////////////
namespace {
void check_options(const CudaJpegDecoders::Options& options) {
  if (options.max_batch_size == 0) {
    SPDL_FAIL("`max_batch_size` must be positive.");
  }
  if (options.max_states && *options.max_states == 0) {
    SPDL_FAIL("`max_states` must be positive.");
  }
}

void check_device(int expected, int given) {
  if (expected != given) {
    throw std::invalid_argument(
        core::detail::format(
            "The decoders are for device {}, but the config is for device {}.",
            expected,
            given));
  }
}
} // namespace

CudaJpegDecoders::CudaJpegDecoders(int device_index, Options options)
    : device_index_{device_index},
      options_{std::move(options)},
      process_id_{get_process_id()},
      pool_{std::make_unique<Pool>(device_index, options_.max_states)} {
  check_options(options_);
}

CudaJpegDecoders::~CudaJpegDecoders() {
  if (is_foreign_process()) {
    // The destructor in a forked child does not call CUDA.
    pool_->leak();
    (void)pool_.release();
    return;
  }
  pool_->shutdown(true);
}

bool CudaJpegDecoders::is_foreign_process() const {
  return process_id_ != get_process_id();
}

void CudaJpegDecoders::check_process() const {
  if (is_foreign_process()) {
    SPDL_FAIL(
        "The JPEG decoders were created in another process. "
        "They cannot be used in a forked child process.");
  }
}

void CudaJpegDecoders::start() {
  check_process();
  if (pool_->is_shut_down()) {
    SPDL_FAIL("The JPEG decoders are shut down.");
  }
  detail::CUDAContextPushGuard context_guard{device_index_};
  pool_->start(options_.backend);
}

void CudaJpegDecoders::shutdown(bool wait) {
  check_process();
  pool_->shutdown(wait);
}

bool CudaJpegDecoders::is_shut_down() const {
  return pool_->is_shut_down();
}

int CudaJpegDecoders::device_index() const {
  return device_index_;
}

std::string CudaJpegDecoders::backend() {
  start();
  const auto backend = pool_->backend();
  if (!backend) {
    return "single";
  }
  return *backend == NVJPEG_BACKEND_HARDWARE ? "hardware" : "gpu_hybrid";
}

bool CudaJpegDecoders::has_hardware() {
  start();
  return pool_->has_hardware();
}

size_t CudaJpegDecoders::max_batch_size() const {
  return options_.max_batch_size;
}

size_t CudaJpegDecoders::num_states() const {
  return pool_->num_states();
}

size_t CudaJpegDecoders::decode_buffer_bytes() const {
  return pool_->decode_buffer_bytes();
}

CUDABufferPtr CudaJpegDecoders::decode_image(
    std::string_view data,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync) {
  check_device(device_index_, cuda_config.device_index);
  const bool resize = validate_resize_dimensions(scale_width, scale_height);
  auto fmt = detail::get_nvjpeg_output_format(pix_fmt);
  start();

  detail::CUDAContextPushGuard context_guard{device_index_};
  auto state = pool_->acquire();

  int num_components;
  nvjpegChromaSubsampling_t subsampling;
  int widths[NVJPEG_MAX_COMPONENT];
  int heights[NVJPEG_MAX_COMPONENT];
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

  auto [buffer, src_meta] = get_output(fmt, heights[0], widths[0], cuda_config);
  nvjpegImage_t decoded{};
  detail::wrap_nvjpeg_image(buffer->data(), src_meta, decoded);
  state->decode_single(
      data,
      fmt,
      decoded,
      as_cuda_stream(cuda_config.stream),
      "Failed to decode an image.");

  if (resize && !is_same_size(src_meta, scale_width, scale_height)) {
    detail::CUDAStreamSyncOnExceptionGuard cleanup_guard{cuda_config.stream};
    auto [buffer2, meta2] =
        get_output(fmt, scale_height, scale_width, cuda_config);
    if (!buffer2) {
      SPDL_FAIL_INTERNAL("NVJPEG output allocation returned a null buffer.");
    }
    const auto stream = as_cuda_stream(cuda_config.stream);
    if (sync) {
      wait_before_resize(stream);
    }
    resize_batch({decoded}, {src_meta}, buffer2->data(), meta2, stream);

    if (sync) {
      wait_after_decoding(*state, stream, true);
    } else {
      detail::retain_cuda_storage_dependencies(
          buffer2->storage, {buffer->storage});
    }
    return std::move(buffer2);
  }

  if (sync) {
    wait_after_decoding(*state, as_cuda_stream(cuda_config.stream), false);
  }
  return std::move(buffer);
}

CUDABufferPtr CudaJpegDecoders::decode(
    const std::vector<std::string_view>& dataset,
    const CUDAConfig& cuda_config,
    int scale_width,
    int scale_height,
    const std::string& pix_fmt,
    bool sync) {
  check_device(device_index_, cuda_config.device_index);
  const auto batch_size = dataset.size();
  if (batch_size == 0) {
    SPDL_FAIL("No input is provided.");
  }
  const bool resize = validate_resize_dimensions(scale_width, scale_height);
  auto fmt = detail::get_nvjpeg_output_format(pix_fmt);
  const auto stream = as_cuda_stream(cuda_config.stream);
  start();

  detail::CUDAContextPushGuard context_guard{device_index_};
  auto state = pool_->acquire();
  const auto infos = inspect_batch(dataset, state->batched());
  if (!resize) {
    check_same_size(infos);
  }

  const int out_width = resize ? scale_width : static_cast<int>(infos[0].width);
  const int out_height =
      resize ? scale_height : static_cast<int>(infos[0].height);
  std::vector<detail::NVJPEGImageLayout> layouts;
  layouts.reserve(batch_size);
  // The images with a different size are decoded into the decode buffer, and
  // then resized.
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
  // The decode buffer of the state is used, unless the batch needs more than
  // the cap. Then the call allocates a temporary buffer.
  const auto temp_alloc = round_up(temp_bytes, kDecodeBufferStep);
  auto* temp = temp_bytes > 0 &&
          (!options_.decode_buffer_bytes ||
           temp_alloc <= *options_.decode_buffer_bytes)
      ? &state->decode_buffer()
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
    const auto before = temp->size();
    temp_data = temp->acquire(temp_alloc);
    pool_->add_decode_buffer_bytes(temp->size() - before);
  } else if (decoded_buffer) {
    temp_data = decoded_buffer->data();
  }
  auto decoded = wrap_images(layouts, out_buffer->data(), out_meta, temp_data);
  {
    // Record the end of the work on the decode buffer also when the decoding
    // fails, so that the next batch waits for the queued work.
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
    state->decode_batch(
        dataset, infos, decoded, fmt, stream, options_.max_batch_size, sync);
    if (temp_data) {
      if (sync) {
        wait_before_resize(stream);
      }
      resize_batch(decoded, layouts, out_buffer->data(), out_meta, stream);
    }
  }

  if (sync) {
    wait_after_decoding(*state, stream, temp_data != nullptr);
  } else if (decoded_buffer) {
    // If dependency-owner allocation throws, the caller must retain the sole
    // source-storage reference until cleanup_guard synchronizes the stream
    // during unwinding.
    detail::retain_cuda_storage_dependencies(
        out_buffer->storage, {decoded_buffer->storage});
  }

  return std::move(out_buffer);
}

CudaJpegDecoders& shared_cuda_jpeg_decoders(
    int device_index,
    const std::optional<std::string>& backend) {
  // The shared decoders are not destroyed at process exit, because the CUDA
  // runtime can be unloaded before. In a forked child, new decoders replace
  // the decoders of the parent process, which are leaked.
  static std::mutex mutex;
  static auto* decoders =
      new std::map<std::pair<int, std::string>, CudaJpegDecoders*>();
  const std::lock_guard<std::mutex> lock{mutex};
  auto& d = (*decoders)[{device_index, backend.value_or("")}];
  if (!d || d->is_foreign_process()) {
    CudaJpegDecoders::Options options;
    options.backend = backend;
    d = new CudaJpegDecoders(device_index, std::move(options));
  }
  return *d;
}

} // namespace spdl::cuda
