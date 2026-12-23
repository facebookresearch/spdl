/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/npp/detail/api.h"

#ifdef SPDL_NVJPEG_DLOPEN
#include "libspdl/cuda/detail/runtime_library.h"
#endif

namespace spdl::cuda::detail {

#ifdef SPDL_NVJPEG_DLOPEN
namespace {
NppApi load() {
  // The image resize functions (`libnppig`), which link the NPP core
  // (`libnppc`).
  const RuntimeLibrary library{
      .name = "NPP",
      .file = "libnppig",
      .dependencies = {"libnppc"},
      .env_var = "SPDL_NPP_PATH",
      .pip_package = "nvidia-npp",
      .pip_dir_cu12 = "npp",
  };
  void* h = open_runtime_library(library);
  NppApi api;
  bind_symbol(h, library, api.nppiResize_8u_C1R_Ctx, "nppiResize_8u_C1R_Ctx");
  bind_symbol(h, library, api.nppiResize_8u_C3R_Ctx, "nppiResize_8u_C3R_Ctx");
  api.path = get_library_path(
      reinterpret_cast<const void*>(api.nppiResize_8u_C1R_Ctx));
  return api;
}
} // namespace

const NppApi& npp_api() {
  static const NppApi api = load();
  return api;
}

#else

const NppApi& npp_api() {
  static const NppApi api{
      .path = {},
      .nppiResize_8u_C1R_Ctx = &::nppiResize_8u_C1R_Ctx,
      .nppiResize_8u_C3R_Ctx = &::nppiResize_8u_C3R_Ctx,
  };
  return api;
}

#endif

} // namespace spdl::cuda::detail
