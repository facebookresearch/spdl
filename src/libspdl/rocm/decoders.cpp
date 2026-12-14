/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/rocm/decoders.h>

#include "libspdl/rocm/detail/pool.h"

#include <optional>

namespace spdl::rocm {

////////////////////////////////////////////////////////////////////////////////
// RocmDecoders
////////////////////////////////////////////////////////////////////////////////

RocmDecoders::RocmDecoders(ROCmConfig config, RocmDecodersOptions options)
    : pool_{std::make_unique<detail::Pool>(
          std::move(config),
          std::move(options))} {}

RocmDecoders::~RocmDecoders() {
  shutdown(true);
}

detail::Pool& RocmDecoders::pool() {
  return *pool_;
}

void RocmDecoders::start() {
  std::lock_guard lock{mutex_};
  pool_->start();
}

RocmFuture RocmDecoders::decode_future(
    core::VideoPacketsPtr packets,
    RocmDecodeOptions options,
    const core::CompletionQueue* queue) {
  {
    std::lock_guard lock{mutex_};
    pool_->start();
  }
  return pool_->submit(
      std::move(packets),
      options.format,
      queue ? std::optional<core::CompletionQueue>{*queue} : std::nullopt,
      std::move(options.frame_indices),
      options.color_matrix,
      options.color_range);
}

ROCmBuffer RocmDecoders::decode(
    core::VideoPacketsPtr packets,
    RocmDecodeOptions options) {
  return decode_future(std::move(packets), std::move(options), nullptr).get();
}

bool RocmDecoders::supports(const core::VideoCodec& codec) {
  {
    std::lock_guard lock{mutex_};
    pool_->start();
  }
  return pool_->supports(codec);
}

core::DecodersStats RocmDecoders::stats() const {
  return pool_->stats();
}

void RocmDecoders::shutdown(bool wait) {
  std::lock_guard lock{mutex_};
  pool_->shutdown(wait);
}

} // namespace spdl::rocm
