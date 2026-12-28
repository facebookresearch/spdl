/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/detail/thread_pool.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace spdl::core::detail {
namespace {

std::vector<int> count_calls(size_t n, int num_threads) {
  std::vector<std::atomic<int>> calls(n);
  run_parallel(n, num_threads, [&](size_t i) { ++calls[i]; });
  return {calls.begin(), calls.end()};
}

TEST(ThreadPoolTest, CallsEachIndexOnce) {
  for (const auto& [n, num_threads] :
       std::vector<std::pair<size_t, int>>{{0, 4}, {1, 4}, {5, 1}, {100, 8}}) {
    EXPECT_EQ(count_calls(n, num_threads), std::vector<int>(n, 1))
        << n << " indices, " << num_threads << " threads";
  }
}

// Waits until `count` reaches `target`, for at most 10 seconds.
bool wait_for(const std::atomic<int>& count, int target) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (count.load() < target) {
    if (std::chrono::steady_clock::now() > deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

// Each of the first `num_threads` calls waits until all of them have started,
// so the call fails unless they run at the same time.
bool runs_concurrently(int num_threads) {
  std::atomic<int> started{0};
  std::atomic<bool> ok{true};
  run_parallel(num_threads, num_threads, [&](size_t) {
    ++started;
    ok = ok && wait_for(started, num_threads);
  });
  return ok;
}

TEST(ThreadPoolTest, RunsOnTheThreadsAskedFor) {
  EXPECT_TRUE(runs_concurrently(4));
}

TEST(ThreadPoolTest, ReusesItsThreads) {
  // The first call in which each thread ran `fn`. A thread that starts for a
  // call has not run it in an earlier call.
  thread_local int first_call = -1;
  const auto caller = std::this_thread::get_id();
  std::atomic<int> helper_runs{0}, reused_runs{0};
  for (int call = 0; call < 20; ++call) {
    run_parallel(16, 4, [&](size_t) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      if (std::this_thread::get_id() == caller) {
        return;
      }
      if (first_call < 0) {
        first_call = call;
      }
      if (call >= 10) {
        ++helper_runs;
        if (first_call < call) {
          ++reused_runs;
        }
      }
    });
  }
  // Other tests can have started more threads than one call uses, so a few
  // threads can run `fn` for the first time in a later call.
  EXPECT_GT(helper_runs.load(), 0);
  EXPECT_GE(2 * reused_runs.load(), helper_runs.load());
}

TEST(ThreadPoolTest, RethrowsTheFirstException) {
  std::atomic<int> calls{0};
  EXPECT_THROW(
      run_parallel(
          1000,
          4,
          [&](size_t i) {
            ++calls;
            if (i == 3) {
              throw std::runtime_error("failed");
            }
          }),
      std::runtime_error);
  // The pool still works.
  EXPECT_EQ(count_calls(10, 4), std::vector<int>(10, 1));
}

TEST(ThreadPoolTest, NestedCallsDoNotWait) {
  std::atomic<int> calls{0};
  run_parallel(
      8, 8, [&](size_t) { run_parallel(8, 8, [&](size_t) { ++calls; }); });
  EXPECT_EQ(calls.load(), 64);
}

TEST(PoolCallsTest, TheCallingThreadGoesOn) {
  std::atomic<int> started{0}, released{0};
  std::atomic<bool> ok{true};
  {
    PoolCalls calls{3, [&] {
                      ++started;
                      ok = ok && wait_for(released, 1);
                    }};
    // The calls wait for this thread, so they run on other threads.
    EXPECT_TRUE(wait_for(started, 3));
    ++released;
    calls.wait();
  }
  EXPECT_TRUE(ok);
}

TEST(PoolCallsTest, TheDestructorWaitsWhenAnExceptionLeavesTheScope) {
  std::atomic<int> finished{0};
  try {
    PoolCalls calls{
        4, [&] {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          ++finished;
        }};
    throw std::runtime_error("leave the scope");
  } catch (const std::runtime_error&) {
  }
  EXPECT_EQ(finished.load(), 4);
}

TEST(PoolCallsTest, WaitRethrowsTheFirstException) {
  PoolCalls calls{2, [] { throw std::runtime_error("failed"); }};
  EXPECT_THROW(calls.wait(), std::runtime_error);
}

TEST(PoolCallsTest, StartsThreadsForCallsThatRunAtTheSameTime) {
  // Two callers, each with 4 calls that wait for each other: 8 threads must
  // run at the same time.
  auto caller = [] {
    std::atomic<int> started{0};
    std::atomic<bool> ok{true};
    PoolCalls calls{4, [&] {
                      ++started;
                      ok = ok && wait_for(started, 4);
                    }};
    calls.wait();
    return ok.load();
  };
  bool ok1 = false, ok2 = false;
  std::thread t1{[&] { ok1 = caller(); }}, t2{[&] { ok2 = caller(); }};
  t1.join();
  t2.join();
  EXPECT_TRUE(ok1);
  EXPECT_TRUE(ok2);
}

// ThreadSanitizer does not support threads that start after a fork. (GCC
// defines `__SANITIZE_THREAD__`; Clang has `__has_feature`, which must be
// tested in its own `#if`.)
#if defined(__SANITIZE_THREAD__)
#define SPDL_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define SPDL_TEST_TSAN 1
#endif
#endif

#if !defined(_WIN32) && !defined(SPDL_TEST_TSAN)
TEST(ThreadPoolTest, WorksInTheChildOfFork) {
  ASSERT_TRUE(runs_concurrently(4)); // The parent has pool threads.
  const pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    _exit(runs_concurrently(4) ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
#endif

} // namespace
} // namespace spdl::core::detail
