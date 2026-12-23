/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file runtime_library.h
/// @brief Load a CUDA library (e.g. nvJPEG) at run time.

#include <string>
#include <vector>

namespace spdl::cuda::detail {

struct RuntimeLibrary {
  // The name in messages, e.g. "nvJPEG".
  std::string name;
  // The file name without the version, e.g. "libnvjpeg".
  std::string file;
  // The libraries that the library links (e.g. "libnppc"). They are loaded
  // first from the same directory, because CUDA Toolkit libraries do not look
  // in their own directory.
  std::vector<std::string> dependencies;
  // The environment variable that tells where the library is, e.g.
  // "SPDL_NVJPEG_PATH": the library file, or the directory with the library.
  std::string env_var;
  // The pip package name without the CUDA version, e.g. "nvidia-nvjpeg".
  std::string pip_package;
  // The directory of the CUDA 12 pip package: `nvidia/<pip_dir_cu12>/lib`.
  std::string pip_dir_cu12;
};

// Load the library of the CUDA major version of the build.
//
// If the environment variable is set, it is the only place that is used.
// Otherwise, a copy that is already loaded, NVIDIA's pip packages (next to the
// loaded CUDA runtime, and in the parent directories of libspdl_cuda), the
// search path of the dynamic linker, then the CUDA Toolkit (`$CUDA_HOME/lib64`,
// `$CUDA_PATH/lib64` and `/usr/local/cuda/lib64`).
//
// Raise an error that tells how to install the library if it is not found.
void* open_runtime_library(const RuntimeLibrary& library);

// Get a function of the library. Raise an error if it does not exist.
void* get_symbol(void* handle, const RuntimeLibrary& library, const char* name);

template <typename F>
void bind_symbol(
    void* handle,
    const RuntimeLibrary& library,
    F& fn,
    const char* name) {
  fn = reinterpret_cast<F>(get_symbol(handle, library, name));
}

// The path of the loaded library that holds the function.
std::string get_library_path(const void* function);

} // namespace spdl::cuda::detail
