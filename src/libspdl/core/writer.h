/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace spdl::core {

/// A destination of bytes, for example of an encoder.
///
/// Encoders and other producers write their output with `write`, from any
/// thread and without the GIL. Each implementation tells whether it can be
/// used from several threads at the same time. `ChainedBuffer` and
/// `FileWriter` can: one call is done at a time.
class Writer {
 public:
  Writer() = default;
  virtual ~Writer() = default;
  Writer(const Writer&) = delete;
  Writer& operator=(const Writer&) = delete;
  Writer(Writer&&) = delete;
  Writer& operator=(Writer&&) = delete;

  /// Write `size` bytes from `data`. All the bytes are written, or an
  /// exception is thrown.
  virtual void write(const uint8_t* data, size_t size) = 0;

  /// Send the written bytes to their destination, if the writer holds some.
  virtual void flush() {}
};

// The exception types that the bindings catch by type have default visibility
// and a destructor defined in `writer.cpp`. Then the type information exists
// once, in this library, and the extension modules (built with hidden
// visibility) use it. Otherwise, each module has its own copy, and on macOS a
// `catch` in another module does not match it.
#if defined(_WIN32)
#define SPDL_WRITER_EXCEPTION
#else
#define SPDL_WRITER_EXCEPTION __attribute__((visibility("default")))
#endif

/// Thrown by `ChainedBuffer` when its bytes cannot change, because a view of
/// them is exported (see `ChainedBuffer::export_view`).
class SPDL_WRITER_EXCEPTION BufferExportedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
  ~BufferExportedError() override;
};

/// Thrown by `FileWriter` when the operating system reports an error.
class SPDL_WRITER_EXCEPTION FileError : public std::system_error {
 public:
  using std::system_error::system_error;
  ~FileError() override;
};

/// A chain of memory blocks, which keeps the written bytes in memory.
///
/// A block is never reallocated or moved: a write fills the last block and
/// adds new blocks. The first block holds `kFirstBlockSize` bytes, and each new
/// block is twice the size of the previous one, up to `kMaxBlockSize`. A write
/// that does not fit in the next block gets a block of its own size, so that it
/// is copied once.
///
/// The bytes are read from the front (`read`, which consumes them), or copied
/// (`copy`). `export_view` moves the bytes that are not read yet into one
/// block and gives a pointer to them. While a view is exported, `write` and
/// `read` throw `BufferExportedError`.
///
/// All the member functions lock a mutex, so they can be called from several
/// threads.
class ChainedBuffer : public Writer {
 public:
  static constexpr size_t kFirstBlockSize = 16 * 1024;
  static constexpr size_t kMaxBlockSize = 4 * 1024 * 1024;

  ChainedBuffer() = default;
  ~ChainedBuffer() override = default;

  /// @throws BufferExportedError if a view is exported.
  void write(const uint8_t* data, size_t size) override;

  /// The number of bytes that are not read yet.
  size_t size() const;

  /// The number of bytes written since the buffer was created.
  size_t written() const;

  /// Read up to `n` bytes from the front (all of them if `n` is negative), and
  /// remove them from the buffer.
  /// @throws BufferExportedError if a view is exported.
  std::string read(int64_t n = -1);

  /// Like `read`, but copies the bytes to `dst`, which has room for
  /// `capacity` bytes. Returns the number of bytes read.
  /// @throws BufferExportedError if a view is exported.
  size_t read_to(uint8_t* dst, size_t capacity);

  /// A copy of the bytes that are not read yet. The buffer does not change.
  std::string copy() const;

  /// Copy the bytes that are not read yet to `dst`, without changing the
  /// buffer, and return their number. Copies at most `capacity` bytes. Use it
  /// to copy the bytes once into memory of another owner (for example, a
  /// Python `bytes` of `size()` bytes).
  size_t copy_to(uint8_t* dst, size_t capacity) const;

  /// Move the bytes that are not read yet into one block, and return a
  /// pointer to them and their number. The pointer is not null, also when the
  /// buffer is empty. It stays valid until `release_view` is called as many
  /// times as `export_view`.
  std::pair<const uint8_t*, size_t> export_view();
  void release_view();
  size_t num_exports() const;

  /// \cond INTERNAL
  // The blocks: their address, capacity and the number of bytes in each.
  // For tests.
  struct BlockInfo {
    const uint8_t* data;
    size_t capacity;
    size_t used;
  };
  std::vector<BlockInfo> blocks() const;
  /// \endcond

 private:
  /// \cond INTERNAL
  struct Block {
    std::unique_ptr<uint8_t[]> data;
    size_t capacity = 0;
    size_t used = 0;
  };
  /// \endcond
  void append_block(size_t min_size);
  void check_not_exported() const;

  mutable std::mutex mutex_;
  std::vector<Block> blocks_;
  // The read position: bytes of `blocks_.front()` that are already read.
  size_t front_offset_ = 0;
  size_t size_ = 0;
  size_t written_ = 0;
  size_t next_block_size_ = kFirstBlockSize;
  size_t exports_ = 0;
};

/// How `FileWriter` keeps the written data out of the page cache.
enum class FileCacheMode {
  /// Normal writes: the data stays in the page cache.
  Buffered,
  /// Linux: the file is opened with `O_DIRECT`, and the data is written from
  /// aligned memory in multiples of the alignment, without the page cache.
  Direct,
  /// The fallback of `Direct` where the file system does not support it:
  /// normal writes, then the written pages are written to the disk and
  /// dropped from the page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`).
  DontNeed,
  /// macOS: normal writes with `fcntl(F_NOCACHE)`.
  NoCache,
};

/// The name of a mode: `"buffered"`, `"direct"`, `"dontneed"` or `"nocache"`.
const char* to_string(FileCacheMode mode);

struct FileWriterOptions {
  /// Append to an existing file instead of truncating it. Appending uses
  /// `Buffered` or `DontNeed` writes: `Direct` needs an aligned start.
  bool append = false;
  /// Write without filling the page cache: `Direct` on Linux (or `DontNeed`
  /// where the file system does not support `O_DIRECT`), `NoCache` on macOS.
  /// Other systems use `Buffered`.
  bool direct = true;
  /// For tests: use the fallback of `Direct` (`DontNeed`) even where
  /// `O_DIRECT` works.
  bool force_fallback = false;
};

/// Writes the bytes to a file.
///
/// After a write fails (for example, the disk is full), the writer refuses more
/// writes and `flush`, and `close` only closes the file.
///
/// `close` reports the errors of the last writes. If the writer is destroyed
/// without `close`, the destructor closes the file and logs such an error,
/// because it cannot throw.
///
/// The bytes are collected in a buffer of the writer (1 MiB, or a multiple of
/// the alignment of direct I/O) and written when it is full, at `flush` and at
/// `close`.
///
/// With `Direct`, the buffer is aligned and the writes are multiples of the
/// alignment (the block size of the file system, at least 4096). The last
/// block is padded with zeros, and the file is truncated to the real size at
/// `flush` and `close`, so the file has the written bytes only.
///
/// All the member functions lock a mutex, so they can be called from several
/// threads. They do the I/O in the calling thread: call them without the GIL.
class FileWriter : public Writer {
 public:
  /// Open the file at `path` for writing.
  /// @throws FileError if the file cannot be opened.
  explicit FileWriter(
      const std::filesystem::path& path,
      FileWriterOptions options = {});
  ~FileWriter() override;

  void write(const uint8_t* data, size_t size) override;
  void flush() override;

  /// Flush and close the file. It does nothing if the file is closed.
  void close();
  bool closed() const;

  /// The number of bytes written since the file was opened.
  size_t written() const;

  /// The mode in use. `Direct` changes to `DontNeed` if the file system
  /// refuses a direct write.
  FileCacheMode mode() const;

  /// The alignment of direct writes, and the size of the buffer.
  size_t alignment() const;
  size_t buffer_size() const;

 private:
  void check_open() const;
  void write_buffer(bool all);
  void write_buffered(bool all = false);
  void write_at(const uint8_t* data, size_t size, int64_t offset);
  void drop_cache(bool all);
  void close_fd();

  mutable std::mutex mutex_;
  int fd_ = -1;
  FileCacheMode mode_ = FileCacheMode::Buffered;
  size_t alignment_ = 1;
  // The buffer: `used_` bytes, which go to the file at `buffer_offset_`.
  /// \cond INTERNAL
  struct AlignedDeleter {
    void operator()(uint8_t* p) const;
  };
  /// \endcond
  std::unique_ptr<uint8_t, AlignedDeleter> buffer_;
  size_t buffer_size_ = 0;
  size_t used_ = 0;
  int64_t buffer_offset_ = 0;
  // `DontNeed`: the bytes before this offset are dropped from the page cache.
  [[maybe_unused]] int64_t dropped_ = 0;
  size_t written_ = 0;
  bool failed_ = false;
};

} // namespace spdl::core
