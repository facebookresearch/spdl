/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace spdl::cuda {

/// What the JPEG decoding of `CudaJpegDecoders` uses on a GPU.
struct NvJpegCaps {
  /// The GPU has hardware JPEG decoders, and nvJPEG can use them.
  bool hardware_available = false;
  /// The number of hardware JPEG decoder engines, if known.
  std::optional<int> num_engines;
  /// The number of cores of each engine, if known.
  std::optional<int> num_cores_per_engine;
  /// The backend that `CudaJpegDecoders` uses without a `backend` option:
  /// "hardware" or "single".
  std::string default_backend;
  /// The kinds of images that the hardware backend decodes, as pairs of the
  /// encoding ("baseline" or "progressive") and the chroma subsampling
  /// ("4:4:4", "4:2:2", "4:2:0", "4:4:0", "4:1:1" or "gray"). The hardware
  /// backend decodes other images with the GPU-and-CPU decoder of nvJPEG.
  std::vector<std::pair<std::string, std::string>> hardware_inputs;
};

/// The capabilities of the JPEG decoding of a GPU. The result is computed
/// once for each device.
NvJpegCaps get_nvjpeg_caps(int device_index);

} // namespace spdl::cuda
