/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file caps.h
/// @brief What the hardware video decoding of `RocmVideoDecoders` supports.

#include <cstdint>
#include <string>
#include <vector>

namespace spdl::rocm {

/// What the video decoder of an AMD GPU supports for one combination of codec,
/// chroma format and bit depth.
struct RocmDecoderCaps {
  /// The FFmpeg name of the codec, as `VideoCodec::get_name` returns it.
  std::string codec;
  /// The chroma format. Only "4:2:0" is decoded on the GPU.
  std::string chroma_format;
  int bit_depth = 8;
  /// The kernel driver reports that the hardware decodes the codec.
  bool supported = false;
  /// `RocmVideoDecoders` sends it to the GPU (the same test as
  /// `RocmVideoDecoders::supports`). A stream must also be within the size
  /// limits.
  bool spdl_supported = false;
  /// The number of video decode engines of the GPU.
  uint32_t num_engines = 0;
  /// The maximum size that the kernel driver reports, or 0 if it reports none.
  uint32_t max_width = 0;
  uint32_t max_height = 0;
  /// The surface format that the frames are decoded to.
  std::string output_format;
};

/// The capabilities of the video decoder of an AMD GPU, for every codec that
/// SPDL sends to it, in 8-bit and 10-bit 4:2:0.
std::vector<RocmDecoderCaps> get_rocm_decoder_caps(int device_index);

} // namespace spdl::rocm
