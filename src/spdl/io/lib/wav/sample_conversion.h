/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "wav_utils.h"

#include <cstddef>
#include <string_view>

namespace spdl::core {

enum class FloatLayout {
  /// `[num_frames, num_channels]`
  interleaved,
  /// `[num_channels, num_frames]`
  planar,
};

/// Get the number of bytes of the float32 output for `num_frames` frames.
size_t float_output_size(const WAVHeader& header, size_t num_frames);

/// Convert the samples of a WAV data chunk to float32.
///
/// The values are the same as the sample format conversion of FFmpeg.
///
/// @param header The header that `parse_wav_header` returns.
/// @param samples Whole sample frames in the format of `header`.
/// @param dst The output, with `float_output_size` bytes. It does not have to
///     be aligned, and it must not overlap `samples`.
/// @param layout The layout of the output.
void convert_to_float(
    const WAVHeader& header,
    std::string_view samples,
    void* dst,
    FloatLayout layout);

} // namespace spdl::core
