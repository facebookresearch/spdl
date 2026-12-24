/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/deflate.h"

#include <libdeflate.h> // @manual

namespace spdl::core::detail {
DeflateDecompressor::DeflateDecompressor()
    : d_(libdeflate_alloc_decompressor()) {}

DeflateDecompressor::~DeflateDecompressor() {
  libdeflate_free_decompressor(d_);
}

bool DeflateDecompressor::valid() const {
  return d_ != nullptr;
}

bool DeflateDecompressor::zlib_decompress(
    const void* src,
    size_t src_size,
    void* dst,
    size_t dst_size) {
  size_t actual = 0;
  const auto result =
      libdeflate_zlib_decompress(d_, src, src_size, dst, dst_size, &actual);
  return result == LIBDEFLATE_SUCCESS && actual == dst_size;
}

bool DeflateDecompressor::deflate_decompress(
    const void* src,
    size_t src_size,
    void* dst,
    size_t dst_size) {
  size_t actual = 0;
  const auto result =
      libdeflate_deflate_decompress(d_, src, src_size, dst, dst_size, &actual);
  return result == LIBDEFLATE_SUCCESS && actual == dst_size;
}

uint32_t crc32(const void* data, size_t size) {
  return libdeflate_crc32(0, data, size);
}

} // namespace spdl::core::detail
