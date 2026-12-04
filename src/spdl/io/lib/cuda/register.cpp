/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef SPDL_CUDA_EXT_NAME
#error SPDL_CUDA_EXT_NAME must be defined.
#endif

#include "register_spdl_cuda_extensions.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <string>

namespace nb = nanobind;

namespace {
// The types shared with `_spdl_ffmpeg`, such as buffers and packets,
// are registered by the sibling `_spdl_core` extension.
nb::module_ import_core_types(nb::module_& m) {
  auto name = nb::cast<std::string>(m.attr("__name__"));
  auto pos = name.rfind('.');
  return nb::module_::import_((pos == std::string::npos
                                   ? std::string{"_spdl_core"}
                                   : name.substr(0, pos) + "._spdl_core")
                                  .c_str());
}

NB_MODULE(SPDL_CUDA_EXT_NAME, m) {
  auto core = import_core_types(m);
  // `CudaDecoders` reports completions to event loops through the completion
  // queue of `_spdl_core`.
  m.attr("_CompletionQueue") = core.attr("_CompletionQueue");
  spdl::cuda::register_types(m);
  spdl::cuda::register_buffers(m);
  spdl::cuda::register_decoding_nvdec(m);
  spdl::cuda::register_cuda_decoders(m);
  spdl::cuda::register_decoding_nvjpeg(m);
  spdl::cuda::register_storage(m);
  spdl::cuda::register_transfer(m);
  spdl::cuda::register_utils(m);
  spdl::cuda::register_color_conversion(m);
  spdl::cuda::register_fused(m);
}
} // namespace
