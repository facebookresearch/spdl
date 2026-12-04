/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/async_decoders.h>

#include <gtest/gtest.h>

#include <string>

namespace spdl::core {
namespace {

// A minimal asynchronous decoder with an extra, defaulted backend option.
struct FakeDecoders {
  void start() {}
  Future<std::string> decode_future(
      VideoPacketsPtr,
      const CompletionQueue* queue = nullptr,
      int option = 0) {
    Future<std::string> future{queue ? std::optional{*queue} : std::nullopt};
    future.set_result("frames" + std::to_string(option));
    return future;
  }
  std::string decode(VideoPacketsPtr packets) {
    return decode_future(std::move(packets)).get();
  }
  bool supports(const VideoCodec&) {
    return true;
  }
  DecodersStats stats() const {
    return {};
  }
  void shutdown(bool) {}
};

// The same, but `stats` returns a different type.
struct DecodersWithOtherStats : FakeDecoders {
  int stats() const {
    return 0;
  }
};

static_assert(AsyncDecoders<FakeDecoders, std::string>);
static_assert(!AsyncDecoders<FakeDecoders, int>);
static_assert(!AsyncDecoders<DecodersWithOtherStats, std::string>);

template <typename D>
  requires AsyncDecoders<D, std::string>
std::string decode_one(D& decoders) {
  decoders.start();
  auto frames = decoders.decode(nullptr);
  decoders.shutdown(true);
  return frames;
}

TEST(AsyncDecodersTest, ConformingDecodersCanBeUsedGenerically) {
  FakeDecoders decoders;
  EXPECT_EQ(decode_one(decoders), "frames0");
}

} // namespace
} // namespace spdl::core
