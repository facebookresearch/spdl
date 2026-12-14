/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

namespace spdl::cuda {

/// Pixel format of the buffers returned by NVDEC decoding.
enum class NvDecOutputFormat {
  /// NV12, shape `[num_frames, height*1.5, width]`.
  NV12,
  /// Planar RGB (BT.709), shape `[num_frames, 3, height, width]`.
  RGB,
  /// Planar BGR (BT.709), shape `[num_frames, 3, height, width]`.
  BGR,
};

/// What NVDEC decoding does when the output size, after cropping and without
/// scaling, is odd. NV12 cannot represent an odd size.
enum class OddSize {
  /// Drop the last column or row, so the size is even.
  Crop,
  /// Raise an error.
  Error,
};

} // namespace spdl::cuda
