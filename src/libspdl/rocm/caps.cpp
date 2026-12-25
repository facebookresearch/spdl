/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/rocm/caps.h>

#include "libspdl/rocm/detail/amdgpu.h"

#include <array>

namespace spdl::rocm {
namespace {
using detail::KernelCodec;

struct Codec {
  const char* name;
  KernelCodec kernel;
  bool high_bit_depth;
};

// The codecs that `RocmVideoDecoders` sends to the GPU (see `to_codec` and
// `Pool::check_supported`), by their FFmpeg names.
constexpr std::array<Codec, 4> kCodecs{{
    {"h264", KernelCodec::H264, false},
    {"hevc", KernelCodec::HEVC, true},
    {"vp9", KernelCodec::VP9, true},
    {"av1", KernelCodec::AV1, true},
}};
} // namespace

std::vector<RocmDecoderCaps> get_rocm_decoder_caps(int device_index) {
  const auto device = detail::query_device(device_index);
  std::vector<RocmDecoderCaps> ret;
  for (const auto& c : kCodecs) {
    const auto& caps = device.caps[static_cast<int>(c.kernel)];
    for (int depth : {8, 10}) {
      ret.push_back({
          .codec = c.name,
          .chroma_format = "4:2:0",
          .bit_depth = depth,
          .supported = caps.valid,
          .spdl_supported = (depth == 8 || c.high_bit_depth) &&
              (caps.valid || !device.caps_reported),
          .num_engines = device.num_decode_engines,
          .max_width = caps.max_width,
          .max_height = caps.max_height,
          .output_format = depth == 8 ? "NV12" : "P010",
      });
    }
  }
  return ret;
}

} // namespace spdl::rocm
