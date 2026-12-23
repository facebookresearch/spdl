/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef SPDL_NVJPEG_EXT_NAME
#error SPDL_NVJPEG_EXT_NAME must be defined.
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <string>

namespace nb = nanobind;

namespace spdl::cuda {
void register_decoding_nvjpeg(nb::module_&);
} // namespace spdl::cuda

namespace {
// The CUDA types, such as `CUDAConfig` and `CUDABuffer`, are registered by the
// sibling `_spdl_cuda` extension.
void import_cuda_types(nb::module_& m) {
  auto name = nb::cast<std::string>(m.attr("__name__"));
  auto pos = name.rfind('.');
  nb::module_::import_((pos == std::string::npos
                            ? std::string{"_spdl_cuda"}
                            : name.substr(0, pos) + "._spdl_cuda")
                           .c_str());
}
} // namespace

// Outside of the unnamed namespace, so that the module init function has
// external linkage.
NB_MODULE(SPDL_NVJPEG_EXT_NAME, m) {
  import_cuda_types(m);
  spdl::cuda::register_decoding_nvjpeg(m);
}
