/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/buffer.h"
#include "libspdl/core/detail/format.h"

#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/color_conversion.h"
#include "libspdl/cuda/detail/utils.h"

#include <cuda.h>

#include <utility>

namespace spdl::cuda::detail {
namespace {
std::vector<size_t> get_shape(
    size_t num_frames,
    size_t width,
    size_t height,
    NvDecOutputFormat format) {
  if (format == NvDecOutputFormat::NV12) {
    return {num_frames, height + height / 2, width};
  }
  return {num_frames, 3, height, width};
}

// Matrix coefficients of the RGB/BGR conversion. (BT.709, the default of
// `nv12_to_planar_rgb`.)
constexpr int kMatrixCoefficients = 1;
} // namespace

void write_frame(
    CUstream stream,
    NvDecOutputFormat format,
    const void* src,
    size_t pitch,
    void* dst,
    size_t width,
    size_t height) {
  switch (format) {
    case NvDecOutputFormat::NV12: {
      CUDA_MEMCPY2D cfg{
          .srcXInBytes = 0,
          .srcY = 0,
          .srcMemoryType = CU_MEMORYTYPE_DEVICE,
          .srcHost = nullptr,
          .srcDevice = reinterpret_cast<CUdeviceptr>(src),
          .srcArray = nullptr,
          .srcPitch = pitch,

          .dstXInBytes = 0,
          .dstY = 0,
          .dstMemoryType = CU_MEMORYTYPE_DEVICE,
          .dstHost = nullptr,
          .dstDevice = reinterpret_cast<CUdeviceptr>(dst),
          .dstArray = nullptr,
          .dstPitch = width,

          .WidthInBytes = width,
          .Height = height + height / 2,
      };
      TRACE_EVENT("nvdec", "cuMemcpy2DAsync");
      CHECK_CU(cuMemcpy2DAsync(&cfg, stream), "Failed to copy a frame.");
      break;
    }
    case NvDecOutputFormat::RGB:
    case NvDecOutputFormat::BGR: {
      auto fn = format == NvDecOutputFormat::RGB ? nv12_to_planar_rgb
                                                 : nv12_to_planar_bgr;
      fn(stream,
         static_cast<const uint8_t*>(src),
         static_cast<int>(pitch),
         static_cast<uint8_t*>(dst),
         static_cast<int>(width),
         static_cast<int>(width),
         static_cast<int>(height),
         1,
         kMatrixCoefficients);
      break;
    }
  }
}

FrameBuffer::FrameBuffer(
    size_t num_frames,
    size_t width,
    size_t height,
    const CUDAConfig& cfg,
    NvDecOutputFormat format,
    bool growable,
    core::Rational time_base)
    : shape_(get_shape(num_frames, width, height, format)),
      width_(width),
      height_(height),
      cfg_(cfg),
      format_(format),
      growable_(growable),
      time_base_(time_base) {}

bool FrameBuffer::empty() const {
  return queue_.empty();
}

size_t FrameBuffer::frame_bytes() const {
  size_t ret = 1;
  for (size_t i = 1; i < shape_.size(); ++i) {
    ret *= shape_[i];
  }
  return ret;
}

void FrameBuffer::grow() {
  auto shape = shape_;
  shape[0] *= 2;
  auto next = cuda_buffer(shape, cfg_);
  TRACE_EVENT("nvdec", "cuMemcpyDtoDAsync");
  CHECK_CU(
      cuMemcpyDtoDAsync(
          reinterpret_cast<CUdeviceptr>(next->data()),
          reinterpret_cast<CUdeviceptr>(current_->data()),
          idx_ * frame_bytes(),
          reinterpret_cast<CUstream>(cfg_.stream)),
      "Failed to copy frames.");
  current_ = std::move(next);
  shape_ = std::move(shape);
}

void FrameBuffer::finish_current() {
  current_->shape[0] = idx_;
  current_->metadata =
      std::make_shared<core::FramesMetadata>(core::FramesMetadata{
          .pts = std::exchange(pts_, {}), .time_base = time_base_});
  queue_.emplace_back(current_.release());
  idx_ = 0;
}

void FrameBuffer::push(void* src_ptr, size_t pitch, int64_t pts) {
  if (!current_) {
    current_ = cuda_buffer(shape_, cfg_);
    idx_ = 0;
  } else if (growable_ && idx_ == shape_[0]) {
    grow();
  }

  auto* dst_ptr =
      static_cast<uint8_t*>(current_->data()) + idx_ * frame_bytes();
  write_frame(
      reinterpret_cast<CUstream>(cfg_.stream),
      format_,
      src_ptr,
      pitch,
      dst_ptr,
      width_,
      height_);

  // Move the buffer if full
  ++idx_;
  pts_.push_back(pts);
  if (!growable_ && idx_ == shape_[0]) {
    finish_current();
  }
}

CUDABufferPtr FrameBuffer::pop() {
  if (queue_.empty()) {
    SPDL_FAIL_INTERNAL(core::detail::format("There is no buffer available."));
  }
  CUDABufferPtr ret = std::move(queue_.front());
  queue_.pop_front();
  return ret;
}

void FrameBuffer::flush() {
  if (current_ && idx_ > 0) {
    finish_current();
  }
}

}; // namespace spdl::cuda::detail
