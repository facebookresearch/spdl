/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/storage.h>

#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"

#include <array>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace spdl::core {

StorageTooSmallError::StorageTooSmallError(size_t needed_, size_t available_)
    : std::invalid_argument(
          "storage is too small: the output needs " + std::to_string(needed_) +
          " bytes, but storage has " + std::to_string(available_) + " bytes"),
      needed(needed_),
      available(available_) {}

////////////////////////////////////////////////////////////////////////////////
// Cache of freed large buffers
////////////////////////////////////////////////////////////////////////////////
// Decoding allocates a large buffer per clip or chunk, and the allocator can
// return freed large buffers to the system, so that the next buffer faults its
// pages in again (zeroed by the kernel). Keeping the last few freed large
// buffers, and reusing one that fits, avoids that.
namespace {
// Buffers smaller than this, and buffers of custom allocators, are left to
// the allocator.
constexpr size_t kMinCachedSize = size_t{1} << 20;
// The buffers kept, at most.
constexpr size_t kMaxCachedBuffers = 4;
constexpr size_t kMaxCachedBytes = size_t{1} << 30;

class BufferCache {
  std::mutex mutex_;
  // The size of each large buffer in use.
  std::unordered_map<void*, size_t> in_use_;
  // The freed buffers, most recently freed first.
  std::deque<std::pair<void*, size_t>> free_;
  size_t free_bytes_ = 0;

 public:
  void* allocate(size_t size) {
    {
      std::lock_guard lock{mutex_};
      // A freed buffer that fits, without wasting more than its half.
      for (auto it = free_.begin(); it != free_.end(); ++it) {
        if (const auto [p, s] = *it; size <= s && s <= 2 * size) {
          free_bytes_ -= s;
          free_.erase(it);
          in_use_.emplace(p, s);
          return p;
        }
      }
    }
    void* p = operator new(size);
    std::lock_guard lock{mutex_};
    in_use_.emplace(p, size);
    return p;
  }

  void deallocate(void* p) {
    std::array<void*, kMaxCachedBuffers + 1> evicted{};
    size_t num_evicted = 0;
    {
      std::lock_guard lock{mutex_};
      const auto it = in_use_.find(p);
      const auto size = it->second;
      in_use_.erase(it);
      // A buffer larger than the cache would push out every other one.
      if (size > kMaxCachedBytes) {
        evicted[num_evicted++] = p;
      } else {
        free_.emplace_front(p, size);
        free_bytes_ += size;
      }
      while (free_.size() > kMaxCachedBuffers ||
             free_bytes_ > kMaxCachedBytes) {
        evicted[num_evicted++] = free_.back().first;
        free_bytes_ -= free_.back().second;
        free_.pop_back();
      }
    }
    for (size_t i = 0; i < num_evicted; ++i) {
      operator delete(evicted[i]);
    }
  }
};

BufferCache& get_buffer_cache() {
  // Never destroyed: buffers can be freed during static destruction.
  static auto* cache = new BufferCache();
  return *cache;
}

void* cached_alloc(size_t s) {
  return get_buffer_cache().allocate(s);
}

void cached_dealloc(void* p) {
  get_buffer_cache().deallocate(p);
}
} // namespace

void* CPUStorage::default_alloc(size_t s) {
  return operator new(s);
}

void CPUStorage::default_dealloc(void* p) {
  operator delete(p);
}

////////////////////////////////////////////////////////////////////////////////
// Storage
////////////////////////////////////////////////////////////////////////////////
CPUStorage::CPUStorage(
    size_t s,
    allocator_type alloc,
    deallocator_type dealloc,
    bool pin_memory)
    : deallocator_(dealloc), size(s), memory_pinned_(pin_memory) {
  TRACE_EVENT(
      "decoding",
      "CPUStorage::CPUStorage",
      perfetto::Flow::ProcessScoped(reinterpret_cast<uintptr_t>(this)));

  if (size == 0) {
    SPDL_FAIL("`size` must be greater than 0.");
  }
  if (alloc == &default_alloc && dealloc == &default_dealloc &&
      size >= kMinCachedSize) {
    alloc = &cached_alloc;
    deallocator_ = &cached_dealloc;
  }
  data_ = alloc(size);
}
CPUStorage::CPUStorage(void* data, size_t s) noexcept : size(s), data_(data) {}
CPUStorage::CPUStorage(CPUStorage&& other) noexcept {
  *this = std::move(other);
}
bool CPUStorage::is_pinned() const {
  return memory_pinned_;
}
CPUStorage& CPUStorage::operator=(CPUStorage&& other) noexcept {
  using std::swap;
  swap(data_, other.data_);
  swap(deallocator_, other.deallocator_);
  swap(size, other.size);
  swap(memory_pinned_, other.memory_pinned_);
  return *this;
}
CPUStorage::~CPUStorage() {
  if (data_ && deallocator_) {
    TRACE_EVENT(
        "decoding",
        "CPUStorage::~CPUStorage",
        perfetto::Flow::ProcessScoped(reinterpret_cast<uintptr_t>(this)));
    deallocator_(data_);
  }
}

void* CPUStorage::data() const {
  return data_;
}
} // namespace spdl::core
