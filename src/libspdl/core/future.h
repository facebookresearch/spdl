/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace spdl::core {

/// Notifies an event loop of completed futures, without the Python GIL.
///
/// Worker threads `push` the ID of each completed future. Each push signals
/// either a file descriptor that the event loop watches for readability (an
/// eventfd on Linux, a pipe on other POSIX systems) or, for a queue constructed
/// with a socket, sends one byte on that socket (one end of a socket pair whose
/// other end the event loop reads; this also works on Windows). The event loop
/// then takes the IDs with `drain`, and looks up the futures it is waiting for.
///
/// A `CompletionQueue` is a handle: copies share one queue, which is closed
/// when `close` is called or the last copy is destroyed. Futures keep a copy,
/// so worker threads never refer to Python objects. `close` closes the
/// descriptor or the socket under the queue's lock, so a worker never signals
/// a closed or reused descriptor, and later pushes are ignored.
class CompletionQueue {
  struct State;
  std::shared_ptr<State> state_;

 public:
  /// Signals completions through a file descriptor. Not available on
  /// Windows; use a socket there.
  CompletionQueue();
  /// Signals completions by sending one byte on `socket`, whose ownership is
  /// taken. The socket is made non-blocking.
  explicit CompletionQueue(uintptr_t socket);

  /// The file descriptor that becomes readable when futures complete. -1
  /// when signalling through a socket, or after `close`.
  int fileno() const;

  /// Records the ID of a completed future and signals the event loop. Called
  /// by worker threads. Ignored after `close`.
  void push(uint64_t id) const;

  /// Takes the IDs recorded since the last call, in completion order.
  std::vector<uint64_t> drain() const;

  /// Closes the descriptor (or the socket) and drops the IDs not drained.
  void close() const;
};

namespace detail {
// A process-wide unique ID for a new future.
uint64_t next_future_id();
} // namespace detail

/// The result of one asynchronous operation, completed by a worker thread.
///
/// The completion is recorded in C++ only (a mutex and a condition variable),
/// so the worker thread never needs the Python GIL; the threads that wait for
/// the result convert it to Python. Copies of a future share its state.
///
/// The result is destroyed with the last copy of the future. A worker that
/// holds a copy must release it on a thread that may run the result's
/// destructor (for example, one that may call a Python allocator's deleter).
///
/// `T` must be copyable: `get` returns a copy, so the result can be read any
/// number of times, as with `concurrent.futures.Future.result()`.
template <typename T>
class Future {
  struct State {
    const uint64_t id;
    const std::optional<CompletionQueue> queue;
    mutable std::mutex mutex;
    mutable std::condition_variable cv;
    bool done = false;
    std::optional<T> result;
    std::exception_ptr error;

    State(uint64_t id_, std::optional<CompletionQueue> queue_)
        : id(id_), queue(std::move(queue_)) {}
  };

  std::shared_ptr<State> state_;

  template <typename Fn>
  void complete(Fn&& set) {
    {
      std::lock_guard<std::mutex> lock{state_->mutex};
      if (state_->done) {
        return;
      }
      set(*state_);
      state_->done = true;
    }
    state_->cv.notify_all();
    if (state_->queue) {
      state_->queue->push(state_->id);
    }
  }

 public:
  /// Creates a pending future. If `queue` is given, the future's ID is pushed
  /// to it on completion.
  explicit Future(std::optional<CompletionQueue> queue = std::nullopt)
      : state_(
            std::make_shared<State>(
                detail::next_future_id(),
                std::move(queue))) {}

  /// Identifier unique within the process.
  uint64_t id() const {
    return state_->id;
  }

  /// Completes the future with a result. Later completions are ignored.
  void set_result(T result) {
    complete([&](State& s) { s.result.emplace(std::move(result)); });
  }

  /// Completes the future with an error. Later completions are ignored. A
  /// null `error` is replaced with a `std::runtime_error`, so a completed
  /// future always holds either a result or an error.
  void set_error(std::exception_ptr error) {
    if (!error) {
      error = std::make_exception_ptr(
          std::runtime_error("The operation completed without an error."));
    }
    complete([&](State& s) { s.error = std::move(error); });
  }

  /// Whether the future is completed.
  bool done() const {
    std::lock_guard<std::mutex> lock{state_->mutex};
    return state_->done;
  }

  /// Waits until the future is completed, or until `timeout` seconds pass.
  /// `nullopt` (or a timeout too long to represent) waits indefinitely.
  /// @return Whether the future is completed.
  bool wait(std::optional<double> timeout = std::nullopt) const {
    if (timeout && std::isnan(*timeout)) {
      throw std::invalid_argument("The timeout must be a number.");
    }
    auto pred = [this] { return state_->done; };
    std::unique_lock<std::mutex> lock{state_->mutex};
    // Longer timeouts (including infinity) would overflow the clock ticks.
    constexpr double kMaxTimeout = 1e9;
    if (!timeout || *timeout >= kMaxTimeout) {
      state_->cv.wait(lock, pred);
      return true;
    }
    const auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(*timeout > 0 ? *timeout : 0.0));
    return state_->cv.wait_for(lock, duration, pred);
  }

  /// Waits for the future and returns a copy of its result, or rethrows its
  /// error.
  T get() const {
    wait();
    std::lock_guard<std::mutex> lock{state_->mutex};
    if (state_->error) {
      std::rethrow_exception(state_->error);
    }
    return *state_->result;
  }

  /// Waits for the future and returns its error, or nullptr if it succeeded.
  std::exception_ptr exception() const {
    wait();
    std::lock_guard<std::mutex> lock{state_->mutex};
    return state_->error;
  }
};

} // namespace spdl::core
