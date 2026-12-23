/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvjpeg/detail/api.h"

#ifdef SPDL_NVJPEG_DLOPEN
#include "libspdl/cuda/detail/runtime_library.h"
#endif

namespace spdl::cuda::detail {

#ifdef SPDL_NVJPEG_DLOPEN
namespace {
NvjpegApi load() {
  const RuntimeLibrary library{
      .name = "nvJPEG",
      .file = "libnvjpeg",
      .dependencies = {},
      .env_var = "SPDL_NVJPEG_PATH",
      .pip_package = "nvidia-nvjpeg",
      .pip_dir_cu12 = "nvjpeg",
  };
  void* h = open_runtime_library(library);
  NvjpegApi api;
#define SPDL_BIND_NVJPEG(fn) bind_symbol(h, library, api.fn, #fn)
  SPDL_BIND_NVJPEG(nvjpegCreateEx);
  SPDL_BIND_NVJPEG(nvjpegDecode);
  SPDL_BIND_NVJPEG(nvjpegDecodeBatched);
  SPDL_BIND_NVJPEG(nvjpegDecodeBatchedInitialize);
  SPDL_BIND_NVJPEG(nvjpegDecodeBatchedSupported);
  SPDL_BIND_NVJPEG(nvjpegGetImageInfo);
  SPDL_BIND_NVJPEG(nvjpegJpegStateCreate);
  SPDL_BIND_NVJPEG(nvjpegJpegStateDestroy);
  SPDL_BIND_NVJPEG(nvjpegJpegStreamCreate);
  SPDL_BIND_NVJPEG(nvjpegJpegStreamDestroy);
  SPDL_BIND_NVJPEG(nvjpegJpegStreamGetComponentDimensions);
  SPDL_BIND_NVJPEG(nvjpegJpegStreamParseHeader);
#undef SPDL_BIND_NVJPEG
  api.path =
      get_library_path(reinterpret_cast<const void*>(api.nvjpegCreateEx));
  return api;
}
} // namespace

const NvjpegApi& nvjpeg_api() {
  static const NvjpegApi api = load();
  return api;
}

#else

const NvjpegApi& nvjpeg_api() {
  static const NvjpegApi api{
      .path = {},
      .nvjpegCreateEx = &::nvjpegCreateEx,
      .nvjpegDecode = &::nvjpegDecode,
      .nvjpegDecodeBatched = &::nvjpegDecodeBatched,
      .nvjpegDecodeBatchedInitialize = &::nvjpegDecodeBatchedInitialize,
      .nvjpegDecodeBatchedSupported = &::nvjpegDecodeBatchedSupported,
      .nvjpegGetImageInfo = &::nvjpegGetImageInfo,
      .nvjpegJpegStateCreate = &::nvjpegJpegStateCreate,
      .nvjpegJpegStateDestroy = &::nvjpegJpegStateDestroy,
      .nvjpegJpegStreamCreate = &::nvjpegJpegStreamCreate,
      .nvjpegJpegStreamDestroy = &::nvjpegJpegStreamDestroy,
      .nvjpegJpegStreamGetComponentDimensions =
          &::nvjpegJpegStreamGetComponentDimensions,
      .nvjpegJpegStreamParseHeader = &::nvjpegJpegStreamParseHeader,
  };
  return api;
}

#endif

} // namespace spdl::cuda::detail
