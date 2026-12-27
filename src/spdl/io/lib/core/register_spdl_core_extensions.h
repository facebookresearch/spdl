/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace spdl::core::ext {
void register_types(nb::module_&);
void register_logging(nb::module_&);
void register_tracing(nb::module_&);
void register_buffers(nb::module_&);
void register_storage(nb::module_&);
void register_codecs(nb::module_&);
void register_packets(nb::module_&);
void register_futures(nb::module_&);
void register_build_info(nb::module_&);
void register_writers(nb::module_&);
void register_png(nb::module_&);
void register_downscale(nb::module_&);
} // namespace spdl::core::ext
