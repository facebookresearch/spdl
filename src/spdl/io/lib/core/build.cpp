/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace spdl::core::ext {
namespace {
#ifdef SPDL_USE_CUDA
constexpr bool kBuiltWithCuda = true;
#else
constexpr bool kBuiltWithCuda = false;
#endif
#ifdef SPDL_USE_NVCODEC
constexpr bool kBuiltWithNvcodec = true;
#else
constexpr bool kBuiltWithNvcodec = false;
#endif
#ifdef SPDL_USE_NVJPEG
constexpr bool kBuiltWithNvjpeg = true;
#else
constexpr bool kBuiltWithNvjpeg = false;
#endif
#ifdef SPDL_USE_ROCM
constexpr bool kBuiltWithRocm = true;
#else
constexpr bool kBuiltWithRocm = false;
#endif
} // namespace

void register_build_info(nb::module_& m) {
  m.def(
      "built_with_cuda",
      [] { return kBuiltWithCuda; },
      "Whether SPDL is built with CUDA support.");
  m.def(
      "built_with_nvcodec",
      [] { return kBuiltWithNvcodec; },
      "Whether SPDL is built with NVDEC (NVIDIA Video Codec SDK) support.");
  m.def(
      "built_with_nvjpeg",
      [] { return kBuiltWithNvjpeg; },
      "Whether SPDL is built with nvJPEG support.");
  m.def(
      "built_with_rocm",
      [] { return kBuiltWithRocm; },
      "Whether SPDL is built with ROCm support.");
}
} // namespace spdl::core::ext
