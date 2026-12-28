/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace spdl::core::detail {

// The calls of one `PoolCalls`. The pool threads keep it alive, so they can
// still use it after the waiting thread has returned.
struct PoolCalls::State {
  State(size_t num_calls, std::function<void()> f)
      : fn{std::move(f)}, pending{num_calls} {}

  void call() {
    try {
      fn();
    } catch (...) {
      std::lock_guard<std::mutex> lock{mutex};
      if (!error) {
        error = std::current_exception();
      }
    }
  }

  void finish() {
    std::lock_guard<std::mutex> lock{mutex};
    if (--pending == 0) {
      done.notify_all();
    }
  }

  void wait() {
    std::unique_lock<std::mutex> lock{mutex};
    done.wait(lock, [this] { return pending == 0; });
  }

  const std::function<void()> fn;
  std::mutex mutex;
  std::condition_variable done;
  size_t pending;
  std::exception_ptr error;
};

namespace {

class Pool {
 public:
  // Queues `num_calls` calls of `state`, after it made sure that a thread is
  // free for each of them. Throws `std::system_error` if a thread cannot
  // start; then nothing is queued.
  void submit(
      const std::shared_ptr<PoolCalls::State>& state,
      size_t num_calls) {
    {
      std::lock_guard<std::mutex> lock{mutex_};
      while (num_free_ < queue_.size() + num_calls) {
        std::thread{[this] { loop(); }}.detach();
        ++num_free_;
      }
      for (size_t k = 0; k < num_calls; ++k) {
        queue_.push_back(state);
      }
    }
    for (size_t k = 0; k < num_calls; ++k) {
      cv_.notify_one();
    }
  }

 private:
  [[noreturn]] void loop() {
    while (true) {
      std::shared_ptr<PoolCalls::State> state;
      {
        std::unique_lock<std::mutex> lock{mutex_};
        cv_.wait(lock, [this] { return !queue_.empty(); });
        state = std::move(queue_.front());
        queue_.pop_front();
        --num_free_;
      }
      state->call();
      {
        // Free before the waiting thread goes on, so that its next call
        // uses this thread instead of a new one.
        std::lock_guard<std::mutex> lock{mutex_};
        ++num_free_;
      }
      state->finish();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<PoolCalls::State>> queue_;
  // The threads that wait for work, or that will once they have started.
  size_t num_free_ = 0;
};

// Never destroyed: its threads wait for work until the process exits, and no
// destructor runs while one of them still uses it.
std::atomic<Pool*> the_pool{nullptr};

#if !defined(_WIN32)
// The child of `fork` has none of the threads, so it starts a new pool. The
// old one is left as it is: a thread that does not exist in the child can
// hold its mutex.
void forget_pool() {
  the_pool.store(nullptr);
}
#endif

Pool& get_pool() {
  Pool* p = the_pool.load();
  if (p) {
    return *p;
  }
#if !defined(_WIN32)
  static const bool registered = [] {
    pthread_atfork(nullptr, nullptr, &forget_pool);
    return true;
  }();
  static_cast<void>(registered);
#endif
  auto fresh = std::make_unique<Pool>();
  if (the_pool.compare_exchange_strong(p, fresh.get())) {
    return *fresh.release();
  }
  return *p;
}

} // namespace

PoolCalls::PoolCalls(size_t num_calls, std::function<void()> fn)
    : state_{std::make_shared<State>(num_calls, std::move(fn))} {
  if (num_calls > 0) {
    get_pool().submit(state_, num_calls);
  }
}

PoolCalls::~PoolCalls() {
  state_->wait();
}

void PoolCalls::wait() {
  state_->wait();
  std::exception_ptr error;
  {
    std::lock_guard<std::mutex> lock{state_->mutex};
    error = std::exchange(state_->error, nullptr);
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

void run_parallel(
    size_t n,
    int num_threads,
    const std::function<void(size_t)>& fn) {
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  std::mutex mutex;
  std::exception_ptr error;
  auto work = [&] {
    for (size_t i = next++; i < n && !failed; i = next++) {
      try {
        fn(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock{mutex};
        if (!error) {
          error = std::current_exception();
        }
        failed = true;
      }
    }
  };
  const size_t num_helpers = num_threads > 1 && n > 1
      ? std::min(static_cast<size_t>(num_threads), n) - 1
      : 0;
  {
    std::unique_ptr<PoolCalls> helpers;
    if (num_helpers > 0) {
      try {
        helpers = std::make_unique<PoolCalls>(num_helpers, work);
      } catch (const std::system_error&) {
        // No pool thread: this thread does all the work.
      }
    }
    work();
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

} // namespace spdl::core::detail
