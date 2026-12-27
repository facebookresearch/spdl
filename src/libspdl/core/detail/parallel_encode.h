/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Helpers of the image encoders: a thread pool for one call, and the output of
// encoded data in pieces.

#include <libspdl/core/writer.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace spdl::core::detail {

/// The size of the pieces that the encoders write, except the pieces that are
/// larger already.
inline constexpr size_t kWriteChunkSize = 64 * 1024;

/// Pieces of encoded data in memory, each up to `kWriteChunkSize` bytes (or
/// one larger piece as it was written). Small pieces are joined, and no buffer
/// is reallocated past the chunk size.
class ChunkList : public Writer {
  std::vector<std::string> chunks_;
  size_t size_ = 0;

 public:
  void write(const uint8_t* data, size_t size) override {
    if (size == 0) {
      return;
    }
    if (chunks_.empty() || chunks_.back().size() + size > kWriteChunkSize) {
      chunks_.emplace_back();
      chunks_.back().reserve(std::max(size, kWriteChunkSize));
    }
    chunks_.back().append(reinterpret_cast<const char*>(data), size);
    size_ += size;
  }

  size_t size() const {
    return size_;
  }

  const std::vector<std::string>& chunks() const {
    return chunks_;
  }

  /// Write the chunks to `out` in order, and free them.
  void write_to(Writer& out) {
    for (auto& c : chunks_) {
      out.write(reinterpret_cast<const uint8_t*>(c.data()), c.size());
      std::string{}.swap(c);
    }
  }
};

/// Joins small pieces into chunks of up to `kWriteChunkSize` bytes before it
/// writes them to `out`. Call `flush` at the end.
class ChunkedWriter : public Writer {
  Writer& out_;
  std::string buffer_;
  size_t size_ = 0;

 public:
  explicit ChunkedWriter(Writer& out) : out_(out) {}

  void write(const uint8_t* data, size_t size) override {
    if (size == 0) {
      return;
    }
    if (buffer_.size() + size > kWriteChunkSize) {
      flush();
    }
    if (size >= kWriteChunkSize) {
      out_.write(data, size);
    } else {
      if (buffer_.capacity() < kWriteChunkSize) {
        buffer_.reserve(kWriteChunkSize);
      }
      buffer_.append(reinterpret_cast<const char*>(data), size);
    }
    size_ += size;
  }

  void flush() override {
    if (!buffer_.empty()) {
      out_.write(
          reinterpret_cast<const uint8_t*>(buffer_.data()), buffer_.size());
      buffer_.clear();
    }
  }

  size_t size() const {
    return size_;
  }
};

/// Remove the file at `path` after a failed save, so that no partial file
/// stays. Only a regular file is removed, and errors are ignored.
inline void remove_partial_file(const std::string& path) noexcept {
  try {
    const std::filesystem::path p{std::u8string{
        reinterpret_cast<const char8_t*>(path.data()), path.size()}};
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
      std::filesystem::remove(p, ec);
    }
  } catch (...) {
  }
}

/// The number of threads for `num_images` images: `num_threads`, or the
/// number of CPUs when it is 0, capped by the number of images.
inline int get_num_threads(int num_threads, size_t num_images) {
  if (num_threads < 0) {
    throw std::invalid_argument(
        "`num_threads` must not be negative. Found: " +
        std::to_string(num_threads) + ".");
  }
  if (num_threads == 0) {
    num_threads =
        static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  }
  return static_cast<int>(
      std::min<size_t>(static_cast<size_t>(num_threads), num_images));
}

/// Threads that are joined when the group is destroyed, also when an exception
/// leaves the scope.
class ThreadGroup {
 public:
  ThreadGroup() = default;
  ThreadGroup(const ThreadGroup&) = delete;
  ThreadGroup& operator=(const ThreadGroup&) = delete;
  ThreadGroup(ThreadGroup&&) = delete;
  ThreadGroup& operator=(ThreadGroup&&) = delete;
  ~ThreadGroup() {
    for (auto& t : threads_) {
      t.join();
    }
  }

  template <typename Fn>
  void add(Fn& fn) {
    threads_.emplace_back(std::ref(fn));
  }

 private:
  std::vector<std::thread> threads_;
};

/// Run `fn(i)` for each `i` in `[0, n)` on `num_threads` threads. The calling
/// thread is one of them. The first exception stops the work and is rethrown.
template <typename Fn>
void parallel_for(size_t n, int num_threads, Fn&& fn) {
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  std::exception_ptr error;
  std::mutex mutex;
  auto work = [&] {
    while (!failed) {
      const size_t i = next++;
      if (i >= n) {
        return;
      }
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
  {
    ThreadGroup threads;
    for (int t = 1; t < num_threads; ++t) {
      threads.add(work);
    }
    work();
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

/// Run `produce(i)` for each `i` in `[0, n)` on `num_threads` threads, and
/// `consume(i, result)` on the calling thread, in the order of `i`, as the
/// results are ready. The threads run at most `2 * num_threads` images ahead
/// of `consume`. The first exception (of `produce` or `consume`) stops the
/// work and is rethrown.
template <typename T, typename Produce, typename Consume>
void parallel_ordered(
    size_t n,
    int num_threads,
    Produce&& produce,
    Consume&& consume) {
  std::vector<std::optional<T>> results(n);
  std::mutex mutex;
  std::condition_variable cv;
  size_t next = 0, consumed = 0;
  bool failed = false;
  std::exception_ptr error;
  const size_t window = 2 * static_cast<size_t>(std::max(1, num_threads));
  auto fail = [&](std::exception_ptr e) {
    std::lock_guard<std::mutex> lock{mutex};
    if (!error) {
      error = std::move(e);
    }
    failed = true;
    cv.notify_all();
  };
  auto work = [&] {
    while (true) {
      size_t i;
      {
        std::unique_lock<std::mutex> lock{mutex};
        cv.wait(lock, [&] { return failed || next < consumed + window; });
        if (failed || next >= n) {
          return;
        }
        i = next++;
      }
      try {
        T r = produce(i);
        std::lock_guard<std::mutex> lock{mutex};
        results[i] = std::move(r);
        cv.notify_all();
      } catch (...) {
        fail(std::current_exception());
        return;
      }
    }
  };
  {
    ThreadGroup threads;
    try {
      // If a thread cannot start, `fail` stops the threads that started.
      for (int t = 0; t < std::max(1, num_threads); ++t) {
        threads.add(work);
      }
      for (size_t i = 0; i < n; ++i) {
        std::optional<T> r;
        {
          std::unique_lock<std::mutex> lock{mutex};
          cv.wait(lock, [&] { return failed || results[i].has_value(); });
          if (!results[i]) {
            break;
          }
          r = std::move(results[i]);
          results[i].reset();
        }
        consume(i, std::move(*r));
        std::lock_guard<std::mutex> lock{mutex};
        ++consumed;
        cv.notify_all();
      }
    } catch (...) {
      fail(std::current_exception());
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

} // namespace spdl::core::detail
