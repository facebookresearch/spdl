/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/logging.h>

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace spdl::core::ext {

void register_logging(nb::module_& m) {
  m.def("init_glog", [](char const* name) {
    nb::gil_scoped_release __g;
    init_glog(name);
  });
}

} // namespace spdl::core::ext
