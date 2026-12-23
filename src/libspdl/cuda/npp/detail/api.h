/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file api.h
/// @brief The NPP functions that libspdl_cuda calls.
///
/// With `SPDL_NVJPEG_DLOPEN`, the library is loaded when an NPP function is
/// used for the first time, so that libspdl_cuda loads without it.
/// Otherwise, the functions are the ones linked at build time.

#include <nppi.h>

#include <string>

namespace spdl::cuda::detail {

struct NppApi {
  // The path of the loaded library. Empty if it is linked at build time.
  std::string path;
  decltype(&::nppiResize_8u_C1R_Ctx) nppiResize_8u_C1R_Ctx = nullptr;
  decltype(&::nppiResize_8u_C3R_Ctx) nppiResize_8u_C3R_Ctx = nullptr;
};

// The NPP functions. The first call loads the library (thread-safe).
// Raise an error if the library is not found. A later call searches again.
const NppApi& npp_api();

} // namespace spdl::cuda::detail
