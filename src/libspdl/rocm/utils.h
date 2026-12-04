/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file utils.h
/// @brief Runtime library setup of libspdl_rocm.

#include <string>
#include <vector>

namespace spdl::rocm {

/// Directories to search for rocDecode (`librocdecode.so.1`) first, e.g. the
/// copy that ROCm's Python packages ship. Must be called before the first
/// decode to take effect.
void set_rocdecode_search_dirs(std::vector<std::string> dirs);

/// Directories to search for libva and libva-drm before the system's library
/// path, e.g. the copies that ROCm's Python packages ship. Must be called
/// before the first decode to take effect.
void set_va_search_dirs(std::vector<std::string> dirs);

/// The path of the HIP runtime library in use.
std::string hip_runtime_path();

} // namespace spdl::rocm
