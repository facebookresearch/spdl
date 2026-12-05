/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_rocm_extensions.h"

#include <libspdl/rocm/utils.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace spdl::rocm {
void register_utils(nb::module_& m) {
  m.def(
      "init",
      [](std::vector<std::string> va_search_dirs,
         std::vector<std::string> rocdecode_search_dirs) {
        set_va_search_dirs(std::move(va_search_dirs));
        set_rocdecode_search_dirs(std::move(rocdecode_search_dirs));
      },
      nb::arg("va_search_dirs") = std::vector<std::string>{},
      nb::arg("rocdecode_search_dirs") = std::vector<std::string>{});
  m.def(
      "hip_runtime_path",
      &hip_runtime_path,
      nb::call_guard<nb::gil_scoped_release>());
}
} // namespace spdl::rocm
