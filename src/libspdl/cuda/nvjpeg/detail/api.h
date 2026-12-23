/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file api.h
/// @brief The nvJPEG functions that libspdl_cuda calls.
///
/// With `SPDL_NVJPEG_DLOPEN`, the library is loaded when an nvJPEG function
/// is used for the first time, so that libspdl_cuda loads without it.
/// Otherwise, the functions are the ones linked at build time.

#include <nvjpeg.h>

#include <string>

namespace spdl::cuda::detail {

struct NvjpegApi {
  // The path of the loaded library. Empty if it is linked at build time.
  std::string path;
  decltype(&::nvjpegCreateEx) nvjpegCreateEx = nullptr;
  decltype(&::nvjpegDecode) nvjpegDecode = nullptr;
  decltype(&::nvjpegDecodeBatched) nvjpegDecodeBatched = nullptr;
  decltype(&::nvjpegDecodeBatchedInitialize) nvjpegDecodeBatchedInitialize =
      nullptr;
  decltype(&::nvjpegDecodeBatchedSupported) nvjpegDecodeBatchedSupported =
      nullptr;
  decltype(&::nvjpegGetImageInfo) nvjpegGetImageInfo = nullptr;
  decltype(&::nvjpegJpegStateCreate) nvjpegJpegStateCreate = nullptr;
  decltype(&::nvjpegJpegStateDestroy) nvjpegJpegStateDestroy = nullptr;
  decltype(&::nvjpegJpegStreamCreate) nvjpegJpegStreamCreate = nullptr;
  decltype(&::nvjpegJpegStreamDestroy) nvjpegJpegStreamDestroy = nullptr;
  decltype(&::nvjpegJpegStreamGetComponentDimensions)
      nvjpegJpegStreamGetComponentDimensions = nullptr;
  decltype(&::nvjpegJpegStreamParseHeader) nvjpegJpegStreamParseHeader =
      nullptr;
};

// The nvJPEG functions. The first call loads the library (thread-safe).
// Raise an error if the library is not found. A later call searches again.
const NvjpegApi& nvjpeg_api();

} // namespace spdl::cuda::detail
