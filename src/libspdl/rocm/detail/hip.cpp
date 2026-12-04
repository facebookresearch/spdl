/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/hip.h"

#include "libspdl/core/detail/format.h"

#include <dlfcn.h>

#include <stdexcept>

namespace spdl::rocm::detail {

DeviceGuard::DeviceGuard(int device) {
  if (hipGetDevice(&previous_) != hipSuccess) {
    previous_ = -1;
  }
  if (previous_ != device) {
    check_hip(hipSetDevice(device), "hipSetDevice");
  }
}

DeviceGuard::~DeviceGuard() {
  int current = -1;
  if (previous_ >= 0 && hipGetDevice(&current) == hipSuccess &&
      current != previous_) {
    (void)hipSetDevice(previous_);
  }
}

void check_hip(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    throw std::runtime_error(
        core::detail::format(
            "{} failed: {} ({})",
            what,
            hipGetErrorString(status),
            static_cast<int>(status)));
  }
}

const std::string& hip_runtime_path() {
  static const std::string path = [] {
    int n = 0;
    (void)hipGetDeviceCount(&n); // Loads the runtime.
    // The runtime's own copy of the symbol (a lazily linked library resolves
    // calls through a stub).
    Dl_info info{};
    void* sym = ::dlsym(RTLD_DEFAULT, "hipGetDeviceCount");
    if (void* h = ::dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_NOLOAD)) {
      sym = ::dlsym(h, "hipGetDeviceCount");
      ::dlclose(h);
    }
    return sym && ::dladdr(sym, &info) && info.dli_fname
        ? std::string{info.dli_fname}
        : std::string{};
  }();
  return path;
}

} // namespace spdl::rocm::detail
