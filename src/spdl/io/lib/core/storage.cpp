/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/storage.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>

namespace nb = nanobind;

namespace spdl::core {
namespace ext {
void register_storage(nb::module_& m) {
  nb::class_<CPUStorage>(
      m,
      "CPUStorage",
      "Allocate a block of CPU memory.\n\n"
      "See the factory function :py:func:`~spdl.io.cpu_storage`.")
      .def_ro(
          "size",
          &CPUStorage::size,
          "The size of the storage in bytes.\n\n"
          ".. versionadded:: 0.10.0");

  m.def(
      "cpu_storage",
      [](size_t size) { return std::make_shared<CPUStorage>(size); },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("size"));

  m.def(
      "_cpu_storage_memoryview",
      [](nb::handle_t<CPUStorage> storage) {
        auto& s = nb::cast<CPUStorage&>(storage);
        return nb::ndarray<nb::memview, uint8_t, nb::ndim<1>>(
            s.data(), {s.size}, storage);
      },
      nb::arg("storage"),
      "Get a writable memoryview of the memory of a storage.\n\n"
      "The memoryview keeps the storage alive.");
}

} // namespace ext
} // namespace spdl::core
