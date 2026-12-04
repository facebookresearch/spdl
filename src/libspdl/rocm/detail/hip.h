/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <hip/hip_runtime_api.h>

#include <string>

namespace spdl::rocm::detail {

// Makes `device` current on the calling thread, and restores the previous
// device on destruction.
class DeviceGuard {
  int previous_ = -1;

 public:
  explicit DeviceGuard(int device);
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
  DeviceGuard(DeviceGuard&&) = delete;
  DeviceGuard& operator=(DeviceGuard&&) = delete;
  ~DeviceGuard();
};

// Throws `std::runtime_error` with the HIP error string if `status` is not
// `hipSuccess`.
void check_hip(hipError_t status, const char* what);

// The path of the HIP runtime library in use.
const std::string& hip_runtime_path();

} // namespace spdl::rocm::detail
