/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/container_ops.h"

#include "libspdl/core/detail/logging.h"

#include <atomic>

namespace spdl::core::detail {
namespace {
std::atomic<const ContainerOps*> container_ops{nullptr};
} // namespace

void set_container_ops(const ContainerOps* ops) {
  const ContainerOps* expected = nullptr;
  if (!container_ops.compare_exchange_strong(
          expected, ops, std::memory_order_acq_rel) &&
      expected != ops) {
    SPDL_FAIL_INTERNAL(
        "The containers are already bound to a different FFmpeg layer.");
  }
}

const ContainerOps& get_container_ops() {
  const auto* ops = container_ops.load(std::memory_order_acquire);
  if (!ops) {
    SPDL_FAIL_INTERNAL("The FFmpeg layer has not been loaded.");
  }
  return *ops;
}

} // namespace spdl::core::detail
