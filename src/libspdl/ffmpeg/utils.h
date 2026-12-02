/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace spdl::core {

//////////////////////////////////////////////////////////////////////////////////
// FFmpeg utilities
//////////////////////////////////////////////////////////////////////////////////

/// Get the current FFmpeg log level.
///
/// @return Current log level value.
int get_ffmpeg_log_level();

/// Set the FFmpeg log level.
///
/// @param level Log level to set (e.g., AV_LOG_QUIET, AV_LOG_INFO).
void set_ffmpeg_log_level(int level);

/// Register FFmpeg AVDevices.
///
/// Enables support for device input/output (e.g., webcam, microphone).
void register_avdevices();

/// Get list of available FFmpeg filters.
///
/// @return Vector of filter names.
std::vector<std::string> get_ffmpeg_filters();

/// Get FFmpeg library versions.
///
/// @return Map of library names to version tuples (major, minor, micro).
std::map<std::string, std::tuple<int64_t, int64_t, int64_t>>
get_ffmpeg_versions();

} // namespace spdl::core
