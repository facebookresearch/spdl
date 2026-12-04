/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/rocm/utils.h>

#include "libspdl/rocm/detail/hip.h"
#include "libspdl/rocm/detail/va.h"

namespace spdl::rocm {

void set_va_search_dirs(std::vector<std::string> dirs) {
  detail::set_va_search_dirs(std::move(dirs));
}

std::string hip_runtime_path() {
  return detail::hip_runtime_path();
}

} // namespace spdl::rocm
