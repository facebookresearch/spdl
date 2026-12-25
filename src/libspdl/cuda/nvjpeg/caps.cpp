/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvjpeg/caps.h>

#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvjpeg/detail/utils.h"

#include <array>
#include <cstdint>
#include <map>
#include <mutex>

namespace spdl::cuda {
namespace {

struct Subsampling {
  const char* name;
  int num_components;
  // The sampling factors of the luma. The chroma has 1x1.
  uint8_t h;
  uint8_t v;
};

constexpr std::array<Subsampling, 6> kSubsamplings{{
    {"4:4:4", 3, 1, 1},
    {"4:2:2", 3, 2, 1},
    {"4:2:0", 3, 2, 2},
    {"4:4:0", 3, 1, 2},
    {"4:1:1", 3, 4, 1},
    {"gray", 1, 1, 1},
}};

void put_marker(std::string& s, uint8_t marker, uint16_t length) {
  s += {'\xFF', static_cast<char>(marker)};
  s += {static_cast<char>(length >> 8), static_cast<char>(length & 0xFF)};
}

// A 32x32 JPEG image of one color. Its quantization and Huffman tables have
// one entry, and every block is zero. nvJPEG decides from the headers whether
// a backend decodes an image.
std::string make_jpeg(bool progressive, const Subsampling& ss) {
  const int n = ss.num_components;
  std::string s{"\xFF\xD8", 2};
  // DQT: table 0, all ones.
  put_marker(s, 0xDB, 67);
  s += '\0';
  s.append(64, '\x01');
  // SOF0 (baseline) or SOF2 (progressive), 8-bit, 32x32.
  put_marker(s, progressive ? 0xC2 : 0xC0, static_cast<uint16_t>(8 + 3 * n));
  s += {'\x08', '\0', '\x20', '\0', '\x20', static_cast<char>(n)};
  for (int i = 0; i < n; ++i) {
    const uint8_t factors = i == 0 ? (ss.h << 4) | ss.v : 0x11;
    s += {static_cast<char>(i + 1), static_cast<char>(factors), '\0'};
  }
  // DHT: DC table 0 and AC table 0, each with one 1-bit code for symbol 0.
  put_marker(s, 0xC4, 2 + 2 * 18);
  for (char table_class : {'\x00', '\x10'}) {
    s += table_class;
    s += '\x01';
    s.append(15, '\0');
    s += '\0';
  }
  // SOS: all components; the DC scan of a progressive image.
  put_marker(s, 0xDA, static_cast<uint16_t>(6 + 2 * n));
  s += static_cast<char>(n);
  for (int i = 0; i < n; ++i) {
    s += {static_cast<char>(i + 1), '\0'};
  }
  s += {'\0', progressive ? '\0' : '\x3F', '\0'};
  s.append(64, '\0');
  s += {'\xFF', '\xD9'};
  return s;
}

std::vector<std::pair<std::string, std::string>> get_hardware_inputs(
    int device_index) {
  detail::NVJPEGBatchedDecoder decoder{device_index, NVJPEG_BACKEND_HARDWARE};
  std::vector<std::pair<std::string, std::string>> ret;
  for (bool progressive : {false, true}) {
    for (const auto& ss : kSubsamplings) {
      // The same test as the routing of `CudaJpegDecoders`.
      if (decoder.inspect(make_jpeg(progressive, ss), 0).batch_supported) {
        ret.emplace_back(progressive ? "progressive" : "baseline", ss.name);
      }
    }
  }
  return ret;
}

NvJpegCaps compute_caps(int device_index) {
  detail::CUDAContextPushGuard guard{device_index};
  auto* handle = detail::get_nvjpeg(device_index, NVJPEG_BACKEND_HARDWARE);
  NvJpegCaps ret{
      .hardware_available = handle != nullptr,
      .default_backend = handle ? "hardware" : "single"};
  if (!handle) {
    return ret;
  }
  unsigned int engines = 0, cores = 0;
  if (nvjpegGetHardwareDecoderInfo(handle, &engines, &cores) ==
      NVJPEG_STATUS_SUCCESS) {
    ret.num_engines = static_cast<int>(engines);
    ret.num_cores_per_engine = static_cast<int>(cores);
  }
  ret.hardware_inputs = get_hardware_inputs(device_index);
  return ret;
}
} // namespace

NvJpegCaps get_nvjpeg_caps(int device_index) {
  static std::mutex mutex;
  static std::map<int, NvJpegCaps> cache;
  const std::lock_guard<std::mutex> lock{mutex};
  if (auto it = cache.find(device_index); it != cache.end()) {
    return it->second;
  }
  return cache.emplace(device_index, compute_caps(device_index)).first->second;
}

} // namespace spdl::cuda
