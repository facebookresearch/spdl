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

namespace spdl::rocm {
void register_types(nb::module_&);
void register_buffers(nb::module_&);
void register_decoders(nb::module_&);
void register_utils(nb::module_&);
} // namespace spdl::rocm
