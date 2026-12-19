/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "sample_conversion.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace spdl::core {
namespace {

// The input and the output can be at any byte offset, so all the loads and
// stores go through `memcpy`. Compilers make them plain (unaligned) loads and
// stores, and vectorize the loops below.
template <typename T>
T load(const unsigned char* p) {
  T value;
  std::memcpy(&value, p, sizeof(T));
  return value;
}

void store(unsigned char* p, float value) {
  std::memcpy(p, &value, sizeof(float));
}

// The scale factors are powers of two, so the products are exact.
constexpr float kScale7 = 1.0f / 128.0f;
constexpr float kScale15 = 1.0f / 32768.0f;
constexpr float kScale31 = 1.0f / 2147483648.0f;

struct U8 {
  static constexpr size_t size = 1;
  static float convert(const unsigned char* p) {
    return static_cast<float>(static_cast<int>(*p) - 128) * kScale7;
  }
};

struct S16 {
  static constexpr size_t size = 2;
  static float convert(const unsigned char* p) {
    return static_cast<float>(load<int16_t>(p)) * kScale15;
  }
};

struct S24 {
  static constexpr size_t size = 3;
  // FFmpeg decodes 24-bit PCM to the upper 24 bits of a 32-bit sample, and
  // converts that sample. The same steps give the same values.
  static float convert(const unsigned char* p) {
    const uint32_t bits = (static_cast<uint32_t>(p[0]) << 8) |
        (static_cast<uint32_t>(p[1]) << 16) |
        (static_cast<uint32_t>(p[2]) << 24);
    int32_t value;
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<float>(value) * kScale31;
  }
};

struct S32 {
  static constexpr size_t size = 4;
  static float convert(const unsigned char* p) {
    return static_cast<float>(load<int32_t>(p)) * kScale31;
  }
};

struct F32 {
  static constexpr size_t size = 4;
  static float convert(const unsigned char* p) {
    return load<float>(p);
  }
};

struct F64 {
  static constexpr size_t size = 8;
  static float convert(const unsigned char* p) {
    return static_cast<float>(load<double>(p));
  }
};

template <typename Format>
void convert_values(
    const unsigned char* src,
    unsigned char* dst,
    size_t num_values) {
  if constexpr (std::is_same_v<Format, F32>) {
    std::memcpy(dst, src, num_values * sizeof(float));
  } else {
    for (size_t i = 0; i < num_values; ++i) {
      store(dst + i * sizeof(float), Format::convert(src + i * Format::size));
    }
  }
}

template <typename Format>
void convert_stereo_to_planar(
    const unsigned char* src,
    unsigned char* dst,
    size_t num_frames) {
  unsigned char* left = dst;
  unsigned char* right = dst + num_frames * sizeof(float);
  for (size_t i = 0; i < num_frames; ++i) {
    const unsigned char* frame = src + i * 2 * Format::size;
    store(left + i * sizeof(float), Format::convert(frame));
    store(right + i * sizeof(float), Format::convert(frame + Format::size));
  }
}

// The frames are converted in blocks, so that each block of the input stays
// in the cache while each channel of the block is written.
template <typename Format>
void convert_to_planar(
    const unsigned char* src,
    unsigned char* dst,
    size_t num_frames,
    size_t num_channels) {
  constexpr size_t kBlockFrames = 512;
  const size_t stride = num_channels * Format::size;
  for (size_t start = 0; start < num_frames; start += kBlockFrames) {
    const size_t len = (std::min)(kBlockFrames, num_frames - start);
    for (size_t c = 0; c < num_channels; ++c) {
      const unsigned char* in = src + start * stride + c * Format::size;
      unsigned char* out = dst + (c * num_frames + start) * sizeof(float);
      for (size_t i = 0; i < len; ++i) {
        store(out + i * sizeof(float), Format::convert(in + i * stride));
      }
    }
  }
}

template <typename Format>
void convert(
    const unsigned char* src,
    unsigned char* dst,
    size_t num_frames,
    size_t num_channels,
    FloatLayout layout) {
  if (layout == FloatLayout::interleaved || num_channels == 1) {
    convert_values<Format>(src, dst, num_frames * num_channels);
  } else if (num_channels == 2) {
    convert_stereo_to_planar<Format>(src, dst, num_frames);
  } else {
    convert_to_planar<Format>(src, dst, num_frames, num_channels);
  }
}

[[noreturn]] void fail_unsupported(const WAVHeader& header) {
  throw std::domain_error(
      "Unsupported WAV sample format for the float conversion: audio format " +
      std::to_string(header.audio_format) + ", " +
      std::to_string(header.bits_per_sample) + " bits per sample");
}

} // namespace

size_t float_output_size(const WAVHeader& header, size_t num_frames) {
  constexpr size_t kMax = (std::numeric_limits<size_t>::max)();
  if (num_frames > kMax / sizeof(float) / header.num_channels) {
    throw std::domain_error("The float output is too large");
  }
  return num_frames * header.num_channels * sizeof(float);
}

void convert_to_float(
    const WAVHeader& header,
    std::string_view samples,
    void* dst,
    FloatLayout layout) {
  const auto* src = reinterpret_cast<const unsigned char*>(samples.data());
  auto* out = static_cast<unsigned char*>(dst);
  const size_t num_frames = samples.size() / header.block_align;
  const size_t num_channels = header.num_channels;

  switch (header.audio_format) {
    case 1: // PCM
      switch (header.bits_per_sample) {
        case 8:
          return convert<U8>(src, out, num_frames, num_channels, layout);
        case 16:
          return convert<S16>(src, out, num_frames, num_channels, layout);
        case 24:
          return convert<S24>(src, out, num_frames, num_channels, layout);
        case 32:
          return convert<S32>(src, out, num_frames, num_channels, layout);
        default:
          fail_unsupported(header);
      }
    case 3: // IEEE float
      switch (header.bits_per_sample) {
        case 32:
          return convert<F32>(src, out, num_frames, num_channels, layout);
        case 64:
          return convert<F64>(src, out, num_frames, num_channels, layout);
        default:
          fail_unsupported(header);
      }
    default:
      fail_unsupported(header);
  }
}

} // namespace spdl::core
