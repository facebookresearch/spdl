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

struct libdeflate_decompressor;

namespace spdl::core::detail {

// Deflate decompression, for the libraries and extensions of SPDL that read
// compressed data (PNG images, ZIP files). libspdl_core links the
// decompressor statically and does not export its symbols, so the users share
// one copy through these functions.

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

// The CRC-32 of `data`.
uint32_t crc32(const void* data, size_t size);

} // namespace spdl::core::detail
