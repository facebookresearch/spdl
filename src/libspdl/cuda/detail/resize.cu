/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/resize.h"
#include "libspdl/cuda/detail/utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace spdl::cuda::detail {
namespace {

constexpr int kMaxImagesPerLaunch = 64;

// The images of one launch, passed to the kernel by value.
struct Sources {
  ResizeSource images[kMaxImagesPerLaunch];
};

// The input pixels `[start, end)` that make one output pixel along one axis.
//
// - Area interpolation (the axis becomes smaller): the output pixel covers
//   the input interval `[lo, hi)`. The weight of an input pixel is the length
//   of its part in the interval.
// - Linear interpolation: the two input pixels around the center of the
//   output pixel, with the weights `1 - lo` and `lo`. The indices can be
//   outside of the image by one, and are clamped when the pixels are read.
struct Taps {
  int start;
  int end;
  float lo;
  float hi;
  bool area;
};

__device__ inline Taps get_taps(int out, float scale, int size) {
  if (scale > 1.0f) {
    const float lo = static_cast<float>(out) * scale;
    const float hi = fminf(lo + scale, static_cast<float>(size));
    return {
        static_cast<int>(lo),
        min(static_cast<int>(ceilf(hi)), size),
        lo,
        hi,
        true};
  }
  const float center = (static_cast<float>(out) + 0.5f) * scale - 0.5f;
  const float start = floorf(center);
  const int i = static_cast<int>(start);
  return {i, i + 2, center - start, 0.0f, false};
}

__device__ inline float weight(const Taps& t, int i) {
  if (t.area) {
    return fminf(t.hi, static_cast<float>(i + 1)) -
        fmaxf(t.lo, static_cast<float>(i));
  }
  return i == t.start ? 1.0f - t.lo : t.lo;
}

__device__ inline float total_weight(const Taps& t) {
  return t.area ? t.hi - t.lo : 1.0f;
}

__device__ inline int clamp_index(int i, int size) {
  return min(max(i, 0), size - 1);
}

__device__ inline uint8_t to_uint8(float v) {
  return static_cast<uint8_t>(__float2int_rn(fminf(fmaxf(v, 0.0f), 255.0f)));
}

// One thread makes the 3 channels of one output pixel. `blockIdx.z` is the
// image.
template <bool kInterleaved>
__global__ void resize_rgb_kernel(
    Sources sources,
    uint8_t* __restrict__ dst,
    int dst_width,
    int dst_height) {
  const ResizeSource src = sources.images[blockIdx.z];
  const int ox = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int oy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (ox >= dst_width || oy >= dst_height) {
    return;
  }
  const Taps tx = get_taps(
      ox,
      static_cast<float>(src.width) / static_cast<float>(dst_width),
      src.width);
  const Taps ty = get_taps(
      oy,
      static_cast<float>(src.height) / static_cast<float>(dst_height),
      src.height);
  const size_t src_plane = static_cast<size_t>(src.pitch) * src.height;

  float acc[3] = {0.0f, 0.0f, 0.0f};
  for (int y = ty.start; y < ty.end; ++y) {
    const uint8_t* row =
        src.data + static_cast<size_t>(clamp_index(y, src.height)) * src.pitch;
    float row_acc[3] = {0.0f, 0.0f, 0.0f};
    for (int x = tx.start; x < tx.end; ++x) {
      const int i = clamp_index(x, src.width);
      const float w = weight(tx, x);
      for (int c = 0; c < 3; ++c) {
        const uint8_t v = kInterleaved ? __ldg(row + 3 * i + c)
                                       : __ldg(row + c * src_plane + i);
        row_acc[c] += w * static_cast<float>(v);
      }
    }
    const float w = weight(ty, y);
    for (int c = 0; c < 3; ++c) {
      acc[c] += w * row_acc[c];
    }
  }

  const float norm = 1.0f / (total_weight(tx) * total_weight(ty));
  const size_t dst_plane = static_cast<size_t>(dst_width) * dst_height;
  uint8_t* out = dst + static_cast<size_t>(src.index) * 3 * dst_plane;
  const size_t pixel = static_cast<size_t>(oy) * dst_width + ox;
  for (int c = 0; c < 3; ++c) {
    const uint8_t v = to_uint8(acc[c] * norm);
    if (kInterleaved) {
      out[3 * pixel + c] = v;
    } else {
      out[c * dst_plane + pixel] = v;
    }
  }
}

} // namespace

void resize_rgb(
    CUstream stream,
    const std::vector<ResizeSource>& sources,
    bool interleaved,
    uint8_t* dst,
    int dst_width,
    int dst_height) {
  TRACE_EVENT("decoding", "resize_rgb");
  const dim3 block{32, 8};
  for (size_t begin = 0; begin < sources.size(); begin += kMaxImagesPerLaunch) {
    const auto num = (std::min)(sources.size() - begin,
                                static_cast<size_t>(kMaxImagesPerLaunch));
    Sources batch{};
    std::copy_n(sources.begin() + begin, num, batch.images);
    const dim3 grid{
        static_cast<unsigned>((dst_width + block.x - 1) / block.x),
        static_cast<unsigned>((dst_height + block.y - 1) / block.y),
        static_cast<unsigned>(num)};
    if (interleaved) {
      resize_rgb_kernel<true>
          <<<grid, block, 0, stream>>>(batch, dst, dst_width, dst_height);
    } else {
      resize_rgb_kernel<false>
          <<<grid, block, 0, stream>>>(batch, dst, dst_width, dst_height);
    }
    CHECK_CUDA(cudaPeekAtLastError(), "Failed to launch the resize kernel.");
  }
}

} // namespace spdl::cuda::detail
