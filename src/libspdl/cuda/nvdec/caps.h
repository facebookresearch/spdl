/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace spdl::cuda {

/// What the video decoder (NVDEC) of a GPU supports for one combination of
/// codec, chroma format and bit depth.
struct NvDecCaps {
  /// The FFmpeg name of the codec, as `VideoCodec::get_name` returns it.
  std::string codec;
  /// "4:0:0", "4:2:0", "4:2:2" or "4:4:4".
  std::string chroma_format;
  int bit_depth = 8;
  /// The hardware can decode it.
  bool supported = false;
  /// SPDL sends it to the GPU: the hardware can decode it, and SPDL converts
  /// one of its output formats. A stream must also be within the size limits.
  bool spdl_supported = false;
  /// The number of decoder engines of the GPU.
  int num_engines = 0;
  int min_width = 0;
  int min_height = 0;
  int max_width = 0;
  int max_height = 0;
  /// The maximum number of 16x16 macroblocks of a picture.
  int64_t max_macroblocks = 0;
  /// The output surface formats, such as "NV12" and "P016".
  std::vector<std::string> output_formats;
};

/// The capabilities of the video decoder of a GPU, for every codec that SPDL
/// sends to it, in every chroma format and bit depth (8, 10 and 12) of the
/// streams.
std::vector<NvDecCaps> get_nvdec_caps(int device_index);

} // namespace spdl::cuda
