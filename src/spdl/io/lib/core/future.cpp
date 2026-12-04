/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/future.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cstdint>

namespace nb = nanobind;

namespace spdl::core::ext {
void register_futures(nb::module_& m) {
  nb::class_<CompletionQueue>(
      m,
      "_CompletionQueue",
      "Notifies an event loop of futures completed by worker threads.\n\n"
      "Each completion signals a file descriptor (``fileno()``), or sends "
      "one byte on a socket whose ownership is taken. ``drain()`` returns "
      "the IDs of the futures completed since the last call. Copies of "
      "the queue held by futures share it; ``close()`` closes it.")
      .def(nb::init<>())
      .def(nb::init<uintptr_t>(), nb::arg("socket"))
      .def("fileno", &CompletionQueue::fileno)
      .def("drain", &CompletionQueue::drain)
      .def("close", &CompletionQueue::close);
}
} // namespace spdl::core::ext
