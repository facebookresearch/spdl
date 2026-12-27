/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/writer.h"

#include "libspdl/core/detail/logging.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <new>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <malloc.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace spdl::core {

BufferExportedError::~BufferExportedError() = default;
FileError::~FileError() = default;

////////////////////////////////////////////////////////////////////////////////
// ChainedBuffer
////////////////////////////////////////////////////////////////////////////////

void ChainedBuffer::append_block(size_t min_size) {
  // A write that does not fit in the next block gets a block of its own size.
  const size_t capacity = std::max(next_block_size_, min_size);
  blocks_.push_back(
      {.data = std::make_unique<uint8_t[]>(capacity),
       .capacity = capacity,
       .used = 0});
  next_block_size_ = std::min(next_block_size_ * 2, kMaxBlockSize);
}

void ChainedBuffer::write(const uint8_t* data, size_t size) {
  std::lock_guard<std::mutex> lock{mutex_};
  check_not_exported();
  if (size == 0) {
    return;
  }
  if (!data) {
    throw std::invalid_argument("The data is null.");
  }
  const size_t room =
      blocks_.empty() ? 0 : blocks_.back().capacity - blocks_.back().used;
  const size_t n_last = std::min(size, room);
  const size_t n_new = size - n_last;
  // Allocate first, so that a failed allocation leaves the buffer unchanged.
  if (n_new > 0) {
    append_block(n_new);
  }
  if (n_last > 0) {
    auto& last = blocks_[blocks_.size() - (n_new > 0 ? 2 : 1)];
    std::memcpy(last.data.get() + last.used, data, n_last);
    last.used += n_last;
  }
  if (n_new > 0) {
    auto& block = blocks_.back();
    std::memcpy(block.data.get(), data + n_last, n_new);
    block.used = n_new;
  }
  size_ += size;
  written_ += size;
}

size_t ChainedBuffer::size() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return size_;
}

size_t ChainedBuffer::written() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return written_;
}

std::string ChainedBuffer::read(int64_t n) {
  std::lock_guard<std::mutex> lock{mutex_};
  check_not_exported();
  size_t remaining = n < 0 ? size_ : std::min(size_, static_cast<size_t>(n));
  std::string out;
  out.reserve(remaining);
  size_ -= remaining;
  while (remaining > 0) {
    auto& front = blocks_.front();
    const size_t n_front = std::min(remaining, front.used - front_offset_);
    out.append(
        reinterpret_cast<const char*>(front.data.get() + front_offset_),
        n_front);
    front_offset_ += n_front;
    remaining -= n_front;
    // A block is removed when it is read completely, unless it is the last
    // one, which the next write continues to fill.
    if (front_offset_ == front.used && blocks_.size() > 1) {
      blocks_.erase(blocks_.begin());
      front_offset_ = 0;
    }
  }
  return out;
}

size_t ChainedBuffer::read_to(uint8_t* dst, size_t capacity) {
  std::lock_guard<std::mutex> lock{mutex_};
  check_not_exported();
  size_t remaining = std::min(size_, capacity);
  const size_t n = remaining;
  size_ -= remaining;
  while (remaining > 0) {
    auto& front = blocks_.front();
    const size_t n_front = std::min(remaining, front.used - front_offset_);
    std::memcpy(dst, front.data.get() + front_offset_, n_front);
    dst += n_front;
    front_offset_ += n_front;
    remaining -= n_front;
    if (front_offset_ == front.used && blocks_.size() > 1) {
      blocks_.erase(blocks_.begin());
      front_offset_ = 0;
    }
  }
  return n;
}

std::string ChainedBuffer::copy() const {
  std::lock_guard<std::mutex> lock{mutex_};
  std::string out;
  out.reserve(size_);
  size_t offset = front_offset_;
  for (const auto& b : blocks_) {
    out.append(
        reinterpret_cast<const char*>(b.data.get() + offset), b.used - offset);
    offset = 0;
  }
  return out;
}

size_t ChainedBuffer::copy_to(uint8_t* dst, size_t capacity) const {
  std::lock_guard<std::mutex> lock{mutex_};
  size_t copied = 0;
  size_t offset = front_offset_;
  for (const auto& b : blocks_) {
    const size_t n = std::min(b.used - offset, capacity - copied);
    std::memcpy(dst + copied, b.data.get() + offset, n);
    copied += n;
    offset = 0;
    if (copied == capacity) {
      break;
    }
  }
  return copied;
}

std::pair<const uint8_t*, size_t> ChainedBuffer::export_view() {
  static const uint8_t kEmpty = 0;
  std::lock_guard<std::mutex> lock{mutex_};
  if (size_ == 0) {
    ++exports_;
    return {&kEmpty, 0};
  }
  if (blocks_.size() > 1) {
    Block merged{
        .data = std::make_unique<uint8_t[]>(size_),
        .capacity = size_,
        .used = size_};
    uint8_t* dst = merged.data.get();
    size_t offset = front_offset_;
    for (const auto& b : blocks_) {
      std::memcpy(dst, b.data.get() + offset, b.used - offset);
      dst += b.used - offset;
      offset = 0;
    }
    blocks_.clear();
    blocks_.push_back(std::move(merged));
    front_offset_ = 0;
  }
  // Counted after the allocation, so that a failed export leaves no count.
  ++exports_;
  return {blocks_.front().data.get() + front_offset_, size_};
}

void ChainedBuffer::release_view() {
  std::lock_guard<std::mutex> lock{mutex_};
  if (exports_ > 0) {
    --exports_;
  }
}

size_t ChainedBuffer::num_exports() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return exports_;
}

void ChainedBuffer::check_not_exported() const {
  if (exports_ > 0) {
    throw BufferExportedError(
        "The buffer cannot change while a view of it is exported.");
  }
}

std::vector<ChainedBuffer::BlockInfo> ChainedBuffer::blocks() const {
  std::lock_guard<std::mutex> lock{mutex_};
  std::vector<BlockInfo> ret;
  ret.reserve(blocks_.size());
  for (const auto& b : blocks_) {
    ret.push_back(
        {.data = b.data.get(), .capacity = b.capacity, .used = b.used});
  }
  return ret;
}

////////////////////////////////////////////////////////////////////////////////
// FileWriter
////////////////////////////////////////////////////////////////////////////////

namespace {
// The size of the buffer of `FileWriter`, rounded up to the alignment.
constexpr size_t kFileBufferSize = 1024 * 1024;

[[noreturn]] void throw_errno(const std::string& what) {
  throw FileError(errno, std::generic_category(), what);
}

// The path, for error messages.
std::string display(const std::filesystem::path& path) {
  const auto u8 = path.u8string();
  return {reinterpret_cast<const char*>(u8.data()), u8.size()};
}

#ifdef _WIN32
int open_file(const std::filesystem::path& path, bool append) {
  const int flags =
      _O_WRONLY | _O_CREAT | _O_BINARY | (append ? _O_APPEND : _O_TRUNC);
  // The wide-character path, so that all the names can be opened.
  int fd = -1;
  return _wsopen_s(
             &fd, path.c_str(), flags, _SH_DENYNO, _S_IREAD | _S_IWRITE) == 0
      ? fd
      : -1;
}
#else
int open_file(const std::filesystem::path& path, bool append, bool direct) {
  int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (append ? O_APPEND : O_TRUNC);
#ifdef O_DIRECT
  if (direct) {
    flags |= O_DIRECT;
  }
#else
  (void)direct;
#endif
  int fd;
  do {
    fd = ::open(path.c_str(), flags, 0666);
  } while (fd < 0 && errno == EINTR);
  return fd;
}

// The alignment of direct I/O: the block size of the file system, at least
// 4096 bytes.
size_t direct_alignment(int fd) {
  constexpr size_t kMinDirectAlignment = 4096;
  constexpr size_t kMaxDirectAlignment = 1024 * 1024;
  struct statvfs st{};
  size_t alignment = kMinDirectAlignment;
  // `posix_memalign` needs a power of two.
  const auto is_pow2 = [](unsigned long v) { return (v & (v - 1)) == 0; };
  if (::fstatvfs(fd, &st) == 0 && st.f_bsize > alignment &&
      st.f_bsize <= kMaxDirectAlignment && is_pow2(st.f_bsize)) {
    alignment = static_cast<size_t>(st.f_bsize);
  }
  return alignment;
}
#endif

size_t round_up(size_t n, size_t alignment) {
  return (n + alignment - 1) / alignment * alignment;
}
} // namespace

const char* to_string(FileCacheMode mode) {
  switch (mode) {
    case FileCacheMode::Buffered:
      return "buffered";
    case FileCacheMode::Direct:
      return "direct";
    case FileCacheMode::DontNeed:
      return "dontneed";
    case FileCacheMode::NoCache:
      return "nocache";
  }
  return "unknown";
}

void FileWriter::AlignedDeleter::operator()(uint8_t* p) const {
#ifdef _WIN32
  _aligned_free(p);
#else
  std::free(p);
#endif
}

FileWriter::FileWriter(
    const std::filesystem::path& path,
    FileWriterOptions options) {
#ifdef _WIN32
  fd_ = open_file(path, options.append);
  if (fd_ < 0) {
    throw_errno("Failed to open " + display(path));
  }
#else
  if (options.direct) {
#if defined(__APPLE__)
    mode_ = FileCacheMode::NoCache;
#elif defined(O_DIRECT)
    mode_ = options.append || options.force_fallback ? FileCacheMode::DontNeed
                                                     : FileCacheMode::Direct;
#else
    mode_ = FileCacheMode::Buffered;
#endif
  }
  fd_ = open_file(path, options.append, mode_ == FileCacheMode::Direct);
  if (fd_ < 0 && mode_ == FileCacheMode::Direct && errno == EINVAL) {
    // The file system does not support `O_DIRECT`.
    mode_ = FileCacheMode::DontNeed;
    fd_ = open_file(path, options.append, false);
  }
  if (fd_ < 0) {
    throw_errno("Failed to open " + display(path));
  }
#ifdef __APPLE__
  if (mode_ == FileCacheMode::NoCache) {
    (void)::fcntl(fd_, F_NOCACHE, 1);
  }
#endif
  if (mode_ == FileCacheMode::Direct) {
    alignment_ = direct_alignment(fd_);
  }
  if (options.append) {
    const auto end = ::lseek(fd_, 0, SEEK_END);
    buffer_offset_ = dropped_ = end < 0 ? 0 : end;
  }
#endif
  buffer_size_ = round_up(kFileBufferSize, alignment_);
  void* p = nullptr;
#ifdef _WIN32
  p = _aligned_malloc(buffer_size_, alignment_);
#else
  if (::posix_memalign(&p, std::max(alignment_, sizeof(void*)), buffer_size_) !=
      0) {
    p = nullptr;
  }
#endif
  if (!p) {
    close_fd();
    throw std::bad_alloc();
  }
  buffer_.reset(static_cast<uint8_t*>(p));
}

FileWriter::~FileWriter() {
  try {
    close();
  } catch (const std::exception& e) {
    // The destructor cannot raise the error, so it is logged. Call `close` to
    // get it as an exception.
    SPDL_LOG(ERROR) << "Failed to close the file: " << e.what();
    close_fd();
  }
}

void FileWriter::close_fd() {
  if (fd_ >= 0) {
#ifdef _WIN32
    _close(fd_);
#else
    ::close(fd_);
#endif
    fd_ = -1;
  }
}

void FileWriter::check_open() const {
  if (fd_ < 0) {
    throw std::invalid_argument("The file is closed.");
  }
  if (failed_) {
    throw std::runtime_error(
        "A write to the file failed before, so the content of the file is not "
        "known. Close the file.");
  }
}

// Write all of `data` at `offset`. In `Direct` mode, `size` and `offset` are
// multiples of the alignment.
void FileWriter::write_at(const uint8_t* data, size_t size, int64_t offset) {
#ifdef _WIN32
  // Writes are sequential on Windows, where there is no direct mode.
  (void)offset;
#endif
  while (size > 0) {
#ifdef _WIN32
    const int n = _write(
        fd_, data, static_cast<unsigned>(std::min<size_t>(size, 1 << 30)));
#else
    const ssize_t n = ::pwrite(fd_, data, size, offset);
    if (n < 0 && errno == EINTR) {
      continue;
    }
#if defined(O_DIRECT)
    if (mode_ == FileCacheMode::Direct &&
        (n < 0 ? errno == EINVAL : static_cast<size_t>(n) != size)) {
      // The file system refuses this direct write, or wrote part of it, after
      // which the next offset is not aligned. Continue with normal writes.
      const int flags = ::fcntl(fd_, F_GETFL);
      if (flags >= 0 && ::fcntl(fd_, F_SETFL, flags & ~O_DIRECT) == 0) {
        mode_ = FileCacheMode::DontNeed;
        dropped_ = 0;
        if (n < 0) {
          continue;
        }
      }
    }
#endif
#endif
    if (n < 0) {
      throw_errno("Failed to write to the file");
    }
    data += n;
    size -= static_cast<size_t>(n);
    offset += n;
  }
}

// Write the buffer. Without `all`, a `Direct` writer keeps the last partial
// block in the buffer. With `all`, it writes it padded, and truncates the file
// after the real end; the partial block stays in the buffer, to be written
// again with the next bytes.
void FileWriter::write_buffer(bool all) {
  if (used_ == 0) {
    return;
  }
  if (mode_ != FileCacheMode::Direct) {
    write_at(buffer_.get(), used_, buffer_offset_);
    buffer_offset_ += static_cast<int64_t>(used_);
    used_ = 0;
    drop_cache(false);
    return;
  }
  const size_t full = used_ / alignment_ * alignment_;
  const size_t tail = used_ - full;
  if (all && tail > 0) {
    std::memset(buffer_.get() + used_, 0, alignment_ - tail);
    write_at(buffer_.get(), full + alignment_, buffer_offset_);
#ifndef _WIN32
    if (::ftruncate(fd_, buffer_offset_ + static_cast<int64_t>(used_)) != 0) {
      throw_errno("Failed to truncate the file");
    }
#endif
  } else if (full > 0) {
    write_at(buffer_.get(), full, buffer_offset_);
  }
  if (mode_ != FileCacheMode::Direct) {
    // A refused direct write changed the mode. Write the rest normally.
    if (!all && tail > 0) {
      write_at(buffer_.get() + full, tail, buffer_offset_ + full);
    }
    buffer_offset_ += static_cast<int64_t>(used_);
    used_ = 0;
    return;
  }
  if (full > 0) {
    std::memmove(buffer_.get(), buffer_.get() + full, tail);
    buffer_offset_ += static_cast<int64_t>(full);
    used_ = tail;
  }
}

// `DontNeed`: write the dirty pages to the disk and drop them from the page
// cache, each `kDropInterval` bytes, or all of them.
void FileWriter::drop_cache(bool all) {
#if !defined(_WIN32) && !defined(__APPLE__)
  // The pages are dropped each time this many bytes are written.
  constexpr int64_t kDropInterval = 8 * 1024 * 1024;
  if (mode_ != FileCacheMode::DontNeed) {
    return;
  }
  const int64_t end = buffer_offset_;
  if (end <= dropped_ || (!all && end - dropped_ < kDropInterval)) {
    return;
  }
  const off_t start = dropped_;
  const off_t len = end - dropped_;
#ifdef SYNC_FILE_RANGE_WRITE
  (void)::sync_file_range(
      fd_,
      start,
      len,
      SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE |
          SYNC_FILE_RANGE_WAIT_AFTER);
#else
  (void)::fdatasync(fd_);
#endif
  (void)::posix_fadvise(fd_, start, len, POSIX_FADV_DONTNEED);
  dropped_ = end;
#else
  (void)all;
#endif
}

void FileWriter::write(const uint8_t* data, size_t size) {
  std::lock_guard<std::mutex> lock{mutex_};
  check_open();
  if (size > 0 && !data) {
    throw std::invalid_argument("The data is null.");
  }
  while (size > 0) {
    const size_t n = std::min(size, buffer_size_ - used_);
    std::memcpy(buffer_.get() + used_, data, n);
    used_ += n;
    if (used_ == buffer_size_) {
      write_buffered();
    }
    written_ += n;
    data += n;
    size -= n;
  }
}

// After a failed write, the bytes in the buffer may or may not be in the file,
// so the writer refuses more writes.
void FileWriter::write_buffered(bool all) {
  try {
    write_buffer(all);
  } catch (...) {
    failed_ = true;
    throw;
  }
}

void FileWriter::flush() {
  std::lock_guard<std::mutex> lock{mutex_};
  check_open();
  write_buffered(true);
}

void FileWriter::close() {
  std::lock_guard<std::mutex> lock{mutex_};
  if (fd_ < 0) {
    return;
  }
  try {
    if (!failed_) {
      write_buffer(true);
      drop_cache(true);
    }
  } catch (...) {
    close_fd();
    throw;
  }
#ifdef _WIN32
  const int ret = _close(fd_);
#else
  const int ret = ::close(fd_);
#endif
  fd_ = -1;
  if (ret != 0) {
    throw_errno("Failed to close the file");
  }
}

bool FileWriter::closed() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return fd_ < 0;
}

size_t FileWriter::written() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return written_;
}

FileCacheMode FileWriter::mode() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return mode_;
}

size_t FileWriter::alignment() const {
  return alignment_;
}

size_t FileWriter::buffer_size() const {
  return buffer_size_;
}

} // namespace spdl::core
