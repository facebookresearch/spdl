/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>

/// A pool of threads that the process shares, so that a call that runs work
/// on several threads does not start and join threads each time.
///
/// The pool starts threads when they are first needed, and more when the
/// calls that run at the same time need more threads than are free. It keeps
/// them for later calls. The threads do not use Python. The pool is never
/// destroyed: its threads wait for work until the process exits. After
/// `fork`, the child process starts a new pool when it needs one.
namespace spdl::core::detail {

/// Calls `fn()` once on each of `num_calls` threads of the pool, while the
/// calling thread goes on. Each call starts at once, on a free thread or on a
/// new one.
///
/// The destructor waits until all the calls returned, also when an exception
/// leaves the scope, so `fn` can use the variables of the scope.
class PoolCalls {
 public:
  /// Throws `std::system_error` if the pool cannot start the threads that the
  /// calls need. Then no call is made.
  PoolCalls(size_t num_calls, std::function<void()> fn);
  PoolCalls(const PoolCalls&) = delete;
  PoolCalls& operator=(const PoolCalls&) = delete;
  PoolCalls(PoolCalls&&) = delete;
  PoolCalls& operator=(PoolCalls&&) = delete;
  /// Waits for the calls. An exception of `fn` that `wait` did not rethrow is
  /// dropped.
  ~PoolCalls();

  /// Waits until all the calls returned, and rethrows the first exception of
  /// `fn`.
  void wait();

  struct State;

 private:
  std::shared_ptr<State> state_;
};

/// Calls `fn(i)` for each `i` in `[0, n)` on at most `num_threads` threads:
/// the calling thread and threads of the pool. It returns when every call of
/// `fn` has returned. If `fn` throws, the indices that are not started yet are
/// skipped, and the first exception is rethrown. If the pool cannot start
/// threads, the calling thread does all the work.
void run_parallel(
    size_t n,
    int num_threads,
    const std::function<void(size_t)>& fn);

} // namespace spdl::core::detail
