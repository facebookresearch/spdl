/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_rocm_extensions.h"

#include <libspdl/rocm/types.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>

namespace nb = nanobind;

namespace spdl::rocm {
void register_types(nb::module_& m) {
  nb::class_<ROCmConfig>(
      m,
      "ROCmConfig",
      "Specify the AMD GPU, the stream and memory management.\n\n"
      "See the factory function :py:func:`~spdl.io.rocm_config`.\n\n"
      ".. versionadded:: 0.10.0")
      .def_prop_ro(
          "device_index",
          [](const ROCmConfig& self) { return self.device_index; })
      .def_prop_ro(
          "stream", [](const ROCmConfig& self) { return self.stream; });

  m.def(
      "rocm_config",
      [](int index, uintptr_t stream, std::optional<rocm_allocator> allocator)
          -> ROCmConfig { return {index, stream, std::move(allocator)}; },
      nb::arg("device_index"),
      nb::arg("stream") = 0x2,
      nb::arg("allocator") = nb::none());
}
} // namespace spdl::rocm
