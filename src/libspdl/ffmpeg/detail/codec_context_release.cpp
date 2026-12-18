/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/codec_context_release.h"

#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#endif

namespace spdl::core::detail {
namespace {

void free_context(AVCodecContextPtr ctx) {
  TRACE_EVENT("decoding", "avcodec_free_context");
  ctx.reset();
}

void set_thread_name() {
#ifdef __linux__
  pthread_setname_np(pthread_self(), "spdl_ctx_free");
#endif
}

class Releaser {
  std::mutex mutex_;
  std::condition_variable queued_;
  std::condition_variable freed_;
  std::deque<AVCodecContextPtr> queue_;
  int num_freeing_ = 0;
  // Owned. A forked child leaks them with the `Releaser` (see `renew`).
  std::vector<std::thread*> threads_;
  bool enabled_;
  bool stopping_ = false;
  ReleaseStats stats_;
  // The contexts without decoder threads, which the calling thread frees
  // without the lock.
  std::atomic<uint64_t> num_unthreaded_{0};

  void run() {
    set_thread_name();
    std::unique_lock<std::mutex> lock{mutex_};
    while (true) {
      queued_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) {
        return;
      }
      auto ctx = std::move(queue_.front());
      queue_.pop_front();
      ++num_freeing_;
      lock.unlock();
      free_context(std::move(ctx));
      lock.lock();
      --num_freeing_;
      ++stats_.num_background;
      freed_.notify_all();
    }
  }

  // Returns false if no thread runs. The caller holds the lock.
  bool start_threads() noexcept {
    try {
      while (threads_.size() < static_cast<size_t>(kNumReleaseThreads)) {
        threads_.push_back(new std::thread([this] { run(); }));
      }
    } catch (const std::system_error& e) {
      SPDL_LOG_FIRST_N(WARNING, 1)
          << "Failed to start a thread to free decoders: " << e.what();
    }
    return !threads_.empty();
  }

  // The threads free the contexts that wait, then stop.
  void stop_threads(std::unique_lock<std::mutex>& lock) {
    // Another caller may be stopping them.
    freed_.wait(lock, [this] { return !stopping_; });
    stopping_ = true;
    queued_.notify_all();
    auto threads = std::move(threads_);
    threads_.clear();
    lock.unlock();
    for (auto* t : threads) {
      t->join();
      delete t;
    }
    lock.lock();
    stopping_ = false;
    freed_.notify_all();
  }

 public:
  explicit Releaser(bool enabled) : enabled_(enabled) {}

  void release(AVCodecContextPtr ctx) {
    // Without frame or slice threads, freeing does not wait for threads, so
    // it is fast. Freeing it at once does not take the lock, which the
    // callers of many threads would wait for.
    if (!ctx->active_thread_type) {
      free_context(std::move(ctx));
      num_unthreaded_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    {
      std::lock_guard<std::mutex> lock{mutex_};
      if (enabled_ && !stopping_ &&
          queue_.size() < static_cast<size_t>(kMaxPendingReleases) &&
          start_threads()) {
        queue_.push_back(std::move(ctx));
        queued_.notify_one();
        return;
      }
      ++stats_.num_inline;
    }
    free_context(std::move(ctx));
  }

  ReleaseStats wait() {
    std::unique_lock<std::mutex> lock{mutex_};
    freed_.wait(lock, [this] { return queue_.empty() && num_freeing_ == 0; });
    auto ret = stats_;
    ret.num_inline += num_unthreaded_.load(std::memory_order_relaxed);
    return ret;
  }

  bool is_enabled() {
    std::lock_guard<std::mutex> lock{mutex_};
    return enabled_;
  }

  void set_enabled(bool enabled) {
    std::unique_lock<std::mutex> lock{mutex_};
    enabled_ = enabled;
    if (!enabled) {
      stop_threads(lock);
    }
  }

  // At exit. Joining a thread while the C++ runtime of a DLL unloads can
  // deadlock on Windows, where the process exit ends the threads anyway.
  void shutdown() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock{mutex_};
    enabled_ = false;
#else
    set_enabled(false);
#endif
  }

  void lock() {
    mutex_.lock();
  }

  void unlock() {
    mutex_.unlock();
  }

  // In a forked child, the threads of the parent do not exist, and the
  // contexts of the queue cannot be freed (their decoder threads do not
  // exist either). So the child leaks this object, with its locked mutex,
  // and makes a new one.
  // A decoder that the parent made and the child destroys still cannot be
  // freed in the child: freeing it waits for decoder threads that do not
  // exist. As before this change, this hangs. Now a background thread hangs,
  // and the exit hangs when it joins that thread.
  Releaser* renew() const {
    return new Releaser(enabled_);
  }
};

// The objects are never destroyed: a decoder can be destroyed after the exit
// handlers ran, and a forked child leaks the object of its parent.
std::atomic<Releaser*> current_releaser{nullptr};

#ifndef _WIN32
void lock_before_fork() {
  current_releaser.load()->lock();
}

void unlock_after_fork_in_parent() {
  current_releaser.load()->unlock();
}

void renew_after_fork_in_child() {
  current_releaser.store(current_releaser.load()->renew());
}
#endif

Releaser& get_releaser() {
  static const bool initialized = [] {
    current_releaser.store(new Releaser(
        !is_turned_off_by_env("SPDL_FREE_DECODERS_IN_BACKGROUND")));
#ifndef _WIN32
    pthread_atfork(
        &lock_before_fork,
        &unlock_after_fork_in_parent,
        &renew_after_fork_in_child);
#endif
    return true;
  }();
  (void)initialized;
  return *current_releaser.load();
}

// Stops the background threads at exit.
struct ShutdownAtExit {
  ShutdownAtExit() = default;
  ShutdownAtExit(const ShutdownAtExit&) = delete;
  ShutdownAtExit& operator=(const ShutdownAtExit&) = delete;
  ShutdownAtExit(ShutdownAtExit&&) = delete;
  ShutdownAtExit& operator=(ShutdownAtExit&&) = delete;
  ~ShutdownAtExit() {
    if (auto* releaser = current_releaser.load()) {
      releaser->shutdown();
    }
  }
};

const ShutdownAtExit shutdown_at_exit;

} // namespace

void release_codec_context(AVCodecContextPtr ctx) {
  if (ctx) {
    get_releaser().release(std::move(ctx));
  }
}

ReleaseStats wait_codec_context_releases() {
  return get_releaser().wait();
}

bool is_background_release_enabled() {
  return get_releaser().is_enabled();
}

void set_background_release(bool enabled) {
  get_releaser().set_enabled(enabled);
}

} // namespace spdl::core::detail
