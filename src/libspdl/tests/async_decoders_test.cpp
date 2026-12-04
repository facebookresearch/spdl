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

struct FakeOptions {
  int option = 0;
};

// A minimal asynchronous decoder with one backend option.
struct FakeDecoders {
  using Options = FakeOptions;
  void start() {}
  Future<std::string> decode_future(
      VideoPacketsPtr,
      Options options = {},
      const CompletionQueue* queue = nullptr) {
    Future<std::string> future{queue ? std::optional{*queue} : std::nullopt};
    future.set_result("frames" + std::to_string(options.option));
    return future;
  }
  std::string decode(VideoPacketsPtr packets, Options options = {}) {
    return decode_future(std::move(packets), options).get();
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

// The same methods, but no `Options` type.
struct DecodersWithoutOptions {
  void start() {}
  Future<std::string>
  decode_future(VideoPacketsPtr, int, const CompletionQueue*);
  std::string decode(VideoPacketsPtr, int);
  bool supports(const VideoCodec&);
  DecodersStats stats() const;
  void shutdown(bool);
};

static_assert(AsyncDecoders<FakeDecoders, std::string>);
static_assert(!AsyncDecoders<FakeDecoders, int>);
static_assert(!AsyncDecoders<DecodersWithOtherStats, std::string>);
static_assert(!AsyncDecoders<DecodersWithoutOptions, std::string>);

template <typename D>
  requires AsyncDecoders<D, std::string>
std::string decode_one(D& decoders, typename D::Options options) {
  decoders.start();
  auto frames = decoders.decode(nullptr, std::move(options));
  decoders.shutdown(true);
  return frames;
}

TEST(AsyncDecodersTest, ConformingDecodersCanBeUsedGenerically) {
  FakeDecoders decoders;
  EXPECT_EQ(decode_one(decoders, {.option = 1}), "frames1");
}

} // namespace
} // namespace spdl::core
