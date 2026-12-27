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

struct libdeflate_compressor;
struct libdeflate_decompressor;

namespace spdl::core::detail {

// Deflate compression and decompression, for the libraries and extensions of
// SPDL that read or write compressed data (PNG images, ZIP files).
// libspdl_core links libdeflate statically and does not export its symbols,
// so the users share one copy through these functions.

class DeflateCompressor {
  libdeflate_compressor* c_;

 public:
  // `level` is from 0 (no compression) to 12 (the smallest output). Check
  // `valid()`: the allocation can fail.
  explicit DeflateCompressor(int level);
  ~DeflateCompressor();
  DeflateCompressor(const DeflateCompressor&) = delete;
  DeflateCompressor& operator=(const DeflateCompressor&) = delete;
  DeflateCompressor(DeflateCompressor&&) = delete;
  DeflateCompressor& operator=(DeflateCompressor&&) = delete;

  bool valid() const;

  // The largest size that `zlib_compress` can give for `src_size` bytes.
  size_t zlib_compress_bound(size_t src_size) const;

  // Compress to zlib-wrapped deflate data. Returns the size of the output, or
  // 0 if it does not fit in `dst_size` bytes.
  size_t
  zlib_compress(const void* src, size_t src_size, void* dst, size_t dst_size);
};

class DeflateDecompressor {
  libdeflate_decompressor* d_;

 public:
  // Check `valid()`: the allocation can fail.
  DeflateDecompressor();
  ~DeflateDecompressor();
  DeflateDecompressor(const DeflateDecompressor&) = delete;
  DeflateDecompressor& operator=(const DeflateDecompressor&) = delete;
  DeflateDecompressor(DeflateDecompressor&&) = delete;
  DeflateDecompressor& operator=(DeflateDecompressor&&) = delete;

  bool valid() const;

  // Decompress zlib-wrapped (`zlib_decompress`) or raw (`deflate_decompress`)
  // deflate data. Returns true if `src` decompresses to exactly `dst_size`
  // bytes.
  bool
  zlib_decompress(const void* src, size_t src_size, void* dst, size_t dst_size);
  bool deflate_decompress(
      const void* src,
      size_t src_size,
      void* dst,
      size_t dst_size);
};

// The CRC-32 of `data`, continued from `crc` (the CRC-32 of the data
// before it, or 0).
uint32_t crc32(const void* data, size_t size, uint32_t crc = 0);

} // namespace spdl::core::detail
