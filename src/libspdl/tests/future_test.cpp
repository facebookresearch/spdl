/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/future.h>

#include <gtest/gtest.h>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace spdl::core {
namespace {

bool is_readable(int fd) {
  pollfd p{.fd = fd, .events = POLLIN, .revents = 0};
  return poll(&p, 1, 0) == 1 && (p.revents & POLLIN);
}

TEST(FutureTest, ResultCanBeReadRepeatedlyThroughAnyCopy) {
  Future<std::string> future;
  auto copy = future;
  EXPECT_FALSE(future.done());

  future.set_result("frames");

  EXPECT_TRUE(copy.done());
  EXPECT_EQ(copy.get(), "frames");
  EXPECT_EQ(future.get(), "frames");
  EXPECT_EQ(future.exception(), nullptr);
}

TEST(FutureTest, ErrorIsRethrown) {
  Future<int> future;
  future.set_error(std::make_exception_ptr(std::runtime_error("bad clip")));

  EXPECT_THROW(future.get(), std::runtime_error);
  EXPECT_NE(future.exception(), nullptr);
}

TEST(FutureTest, NullErrorIsReplacedWithRuntimeError) {
  Future<int> future;
  future.set_error(nullptr);

  EXPECT_THROW(future.get(), std::runtime_error);
  EXPECT_NE(future.exception(), nullptr);
}

TEST(FutureTest, OnlyTheFirstCompletionCounts) {
  Future<int> future;
  future.set_result(1);
  future.set_result(2);
  future.set_error(std::make_exception_ptr(std::runtime_error("late")));

  EXPECT_EQ(future.get(), 1);
}

TEST(FutureTest, WaitHonorsTimeoutAndWakesOnCompletion) {
  Future<int> future;
  EXPECT_FALSE(future.wait(0.01));
  EXPECT_THROW(future.wait(std::nan("")), std::invalid_argument);

  std::thread worker([future]() mutable {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    future.set_result(3);
  });
  EXPECT_TRUE(future.wait());
  worker.join();
  EXPECT_EQ(future.get(), 3);
}

TEST(FutureTest, IdsAreUnique) {
  Future<int> a, b;
  EXPECT_NE(a.id(), b.id());
}

TEST(CompletionQueueTest, FileDescriptorSignalsCompletedFutures) {
  CompletionQueue queue;
  Future<int> first{queue}, second{queue};
  const int fd = queue.fileno();
  ASSERT_GE(fd, 0);
  EXPECT_FALSE(is_readable(fd));

  second.set_result(2);
  first.set_result(1);

  EXPECT_TRUE(is_readable(fd));
  const std::vector<uint64_t> expected{second.id(), first.id()};
  EXPECT_EQ(queue.drain(), expected);
  EXPECT_FALSE(is_readable(fd));
  EXPECT_TRUE(queue.drain().empty());
}

TEST(CompletionQueueTest, CloseIgnoresLaterCompletions) {
  CompletionQueue queue;
  Future<int> dropped{queue}, late{queue};
  dropped.set_result(1);

  queue.close();
  late.set_result(2);

  EXPECT_EQ(queue.fileno(), -1);
  EXPECT_TRUE(queue.drain().empty());
  EXPECT_EQ(late.get(), 2);
}

TEST(CompletionQueueTest, CopiesShareTheQueueAndTheLastOneClosesIt) {
  int fd = -1;
  {
    CompletionQueue queue;
    fd = queue.fileno();
    Future<int> future{queue};
    {
      // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): tests copy
      const CompletionQueue copy = queue;
      future.set_result(1);
      EXPECT_EQ(copy.drain(), std::vector<uint64_t>{future.id()});
    }
    // The copy is gone, but the queue is still open.
    EXPECT_EQ(fcntl(fd, F_GETFD), FD_CLOEXEC);
  }
  // The future and the queue are gone, so the descriptor is closed.
  EXPECT_EQ(fcntl(fd, F_GETFD), -1);
}

TEST(CompletionQueueTest, SocketSignalsCompletedFutures) {
  int fds[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  const CompletionQueue queue{static_cast<uintptr_t>(fds[1])};
  Future<int> future{queue};
  EXPECT_EQ(queue.fileno(), -1);

  future.set_result(1);

  ASSERT_TRUE(is_readable(fds[0]));
  char byte = 0;
  EXPECT_EQ(read(fds[0], &byte, 1), 1);
  const std::vector<uint64_t> expected{future.id()};
  EXPECT_EQ(queue.drain(), expected);

  // Closing the queue closes its end of the socket pair.
  queue.close();
  EXPECT_EQ(read(fds[0], &byte, 1), 0);
  ::close(fds[0]);
}

} // namespace
} // namespace spdl::core
