/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/png_encoding.h"

#include "libspdl/core/detail/deflate.h"
#include "libspdl/core/detail/parallel_encode.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spdl::core {
namespace {

constexpr int kMaxLevel = 12;
constexpr std::array<uint8_t, 8> kSignature =
    {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};

void check(const PngImage& image) {
  if (!image.data || image.height <= 0 || image.width <= 0) {
    throw std::invalid_argument("The image must not be empty.");
  }
  if (image.channels < 1 || image.channels > 4) {
    throw std::invalid_argument(
        "The image must have 1 (gray), 2 (gray and alpha), 3 (RGB) or 4 "
        "(RGBA) channels. Found: " +
        std::to_string(image.channels) + ".");
  }
}

uint8_t color_type(int channels) {
  constexpr std::array<uint8_t, 4> types = {0, 4, 2, 6};
  return types[channels - 1];
}

void put_u32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v >> 24);
  p[1] = static_cast<uint8_t>(v >> 16);
  p[2] = static_cast<uint8_t>(v >> 8);
  p[3] = static_cast<uint8_t>(v);
}

// Give a chunk to `write`: its length, type, data and CRC.
void write_chunk(
    detail::ChunkedWriter& writer,
    const char* type,
    const uint8_t* data,
    size_t size) {
  uint8_t head[8];
  put_u32(head, static_cast<uint32_t>(size));
  std::memcpy(head + 4, type, 4);
  uint8_t crc[4];
  uint32_t c = detail::crc32(type, 4);
  if (size > 0) {
    c = detail::crc32(data, size, c);
  }
  put_u32(crc, c);
  writer.write(head, 8);
  writer.write(data, size);
  writer.write(crc, 4);
}

uint8_t paeth(uint8_t a, uint8_t b, uint8_t c) {
  const int p = a + b - c;
  const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) {
    return a;
  }
  return pb <= pc ? b : c;
}

// Filter one row (`n` bytes, `bpp` bytes per pixel) of `cur` into `out`.
// `prev` is the row above, or zeros for the first row.
void filter_row(
    PngFilter filter,
    const uint8_t* cur,
    const uint8_t* prev,
    uint8_t* out,
    size_t n,
    size_t bpp) {
  switch (filter) {
    case PngFilter::None:
      std::memcpy(out, cur, n);
      return;
    case PngFilter::Sub:
      std::memcpy(out, cur, bpp);
      for (size_t i = bpp; i < n; ++i) {
        out[i] = static_cast<uint8_t>(cur[i] - cur[i - bpp]);
      }
      return;
    case PngFilter::Up:
      for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>(cur[i] - prev[i]);
      }
      return;
    case PngFilter::Average:
      for (size_t i = 0; i < bpp; ++i) {
        out[i] = static_cast<uint8_t>(cur[i] - (prev[i] >> 1));
      }
      for (size_t i = bpp; i < n; ++i) {
        out[i] = static_cast<uint8_t>(cur[i] - ((cur[i - bpp] + prev[i]) >> 1));
      }
      return;
    case PngFilter::Paeth:
      for (size_t i = 0; i < bpp; ++i) {
        out[i] = static_cast<uint8_t>(cur[i] - prev[i]);
      }
      for (size_t i = bpp; i < n; ++i) {
        out[i] = static_cast<uint8_t>(
            cur[i] - paeth(cur[i - bpp], prev[i], prev[i - bpp]));
      }
      return;
    case PngFilter::Adaptive:
      break;
  }
  throw std::logic_error("Adaptive is not a filter of one row.");
}

// The sum of the filtered bytes as signed values: the usual estimate of how
// well a filtered row compresses.
uint64_t cost(const uint8_t* row, size_t n) {
  uint64_t ret = 0;
  for (size_t i = 0; i < n; ++i) {
    ret += static_cast<uint64_t>(std::abs(static_cast<int8_t>(row[i])));
  }
  return ret;
}

// Filter all rows into `ret`, the bytes that PNG compresses: for each row,
// the filter type, then the filtered row.
void filter_image(
    const PngImage& image,
    PngFilter filter,
    std::vector<uint8_t>& ret) {
  const size_t bpp = static_cast<size_t>(image.channels);
  const size_t n = static_cast<size_t>(image.width) * bpp;
  const size_t h = static_cast<size_t>(image.height);
  ret.resize(h * (n + 1));
  const std::vector<uint8_t> zeros(n);
  std::vector<uint8_t> trial(filter == PngFilter::Adaptive ? n : 0);
  for (size_t y = 0; y < h; ++y) {
    const uint8_t* cur = image.data + y * n;
    const uint8_t* prev = y ? cur - n : zeros.data();
    uint8_t* out = ret.data() + y * (n + 1);
    if (filter != PngFilter::Adaptive) {
      out[0] = static_cast<uint8_t>(filter);
      filter_row(filter, cur, prev, out + 1, n, bpp);
      continue;
    }
    uint64_t best = std::numeric_limits<uint64_t>::max();
    for (auto f :
         {PngFilter::None,
          PngFilter::Sub,
          PngFilter::Up,
          PngFilter::Average,
          PngFilter::Paeth}) {
      filter_row(f, cur, prev, trial.data(), n, bpp);
      if (const auto c = cost(trial.data(), n); c < best) {
        best = c;
        out[0] = static_cast<uint8_t>(f);
        std::memcpy(out + 1, trial.data(), n);
      }
    }
  }
}

// A compressor of each level for each thread, so that the compressors (which
// allocate their tables) are made once.
detail::DeflateCompressor& get_compressor(int level) {
  thread_local std::array<std::unique_ptr<detail::DeflateCompressor>, 13> cache;
  auto& c = cache[level];
  if (!c) {
    c = std::make_unique<detail::DeflateCompressor>(level);
    if (!c->valid()) {
      c.reset();
      throw std::bad_alloc();
    }
  }
  return *c;
}

// The size of the data of one IDAT chunk, so that a chunk with its length,
// type and CRC is one piece of `kWriteChunkSize` bytes.
constexpr size_t kIdatSize = detail::kWriteChunkSize - 12;

size_t
encode(const PngImage& image, const PngEncodeConfig& config, Writer& out) {
  // The buffers of the thread, reused by the next image. The call takes them,
  // so that a call from `out.write` on the same thread gets its own buffers.
  thread_local std::vector<uint8_t> thread_raw, thread_compressed;
  auto raw = std::exchange(thread_raw, {});
  auto compressed = std::exchange(thread_compressed, {});
  filter_image(image, config.filter, raw);
  auto& compressor = get_compressor(config.compression_level);
  compressed.resize(compressor.zlib_compress_bound(raw.size()));
  const size_t size = compressor.zlib_compress(
      raw.data(), raw.size(), compressed.data(), compressed.size());
  if (size == 0) {
    throw std::runtime_error("Failed to compress the image.");
  }

  detail::ChunkedWriter writer{out};
  writer.write(kSignature.data(), kSignature.size());
  uint8_t ihdr[13];
  put_u32(ihdr, static_cast<uint32_t>(image.width));
  put_u32(ihdr + 4, static_cast<uint32_t>(image.height));
  ihdr[8] = 8; // bit depth
  ihdr[9] = color_type(image.channels);
  ihdr[10] = 0; // compression method: deflate
  ihdr[11] = 0; // filter method: the five filters
  ihdr[12] = 0; // no interlace
  write_chunk(writer, "IHDR", ihdr, sizeof(ihdr));
  for (size_t pos = 0; pos < size; pos += kIdatSize) {
    write_chunk(
        writer,
        "IDAT",
        compressed.data() + pos,
        std::min(kIdatSize, size - pos));
  }
  write_chunk(writer, "IEND", nullptr, 0);
  writer.flush();
  // Do not keep the memory of a large image.
  if (raw.capacity() <= 64 * detail::kWriteChunkSize) {
    thread_raw = std::move(raw);
    thread_compressed = std::move(compressed);
  }
  return writer.size();
}

} // namespace

void validate(const PngEncodeConfig& config) {
  if (config.compression_level < 0 || config.compression_level > kMaxLevel) {
    throw std::invalid_argument(
        "`compression_level` must be from 0 to 12. Found: " +
        std::to_string(config.compression_level) + ".");
  }
  const auto f = static_cast<int>(config.filter);
  if (f < 0 || f > static_cast<int>(PngFilter::Adaptive)) {
    throw std::invalid_argument("The filter is not valid.");
  }
}

size_t
encode_png(const PngImage& image, const PngEncodeConfig& config, Writer& out) {
  validate(config);
  check(image);
  return encode(image, config, out);
}

std::vector<int64_t> encode_png_batch(
    std::span<const PngImage> images,
    const PngEncodeConfig& config,
    int num_threads,
    Writer& out) {
  validate(config);
  for (const auto& image : images) {
    check(image);
  }
  std::vector<int64_t> offsets(images.size() + 1, 0);
  detail::parallel_ordered<std::unique_ptr<detail::ChunkList>>(
      images.size(),
      detail::get_num_threads(num_threads, images.size()),
      [&](size_t i) {
        auto chunks = std::make_unique<detail::ChunkList>();
        encode(images[i], config, *chunks);
        return chunks;
      },
      [&](size_t i, std::unique_ptr<detail::ChunkList> chunks) {
        offsets[i + 1] = offsets[i] + static_cast<int64_t>(chunks->size());
        chunks->write_to(out);
      });
  return offsets;
}

void encode_png_batch(
    std::span<const PngImage> images,
    const PngEncodeConfig& config,
    int num_threads,
    std::span<Writer* const> outs,
    const std::function<void(size_t)>& done) {
  if (images.size() != outs.size()) {
    throw std::invalid_argument(
        "The numbers of images (" + std::to_string(images.size()) +
        ") and writers (" + std::to_string(outs.size()) + ") differ.");
  }
  validate(config);
  for (const auto& image : images) {
    check(image);
  }
  detail::parallel_ordered<bool>(
      images.size(),
      detail::get_num_threads(num_threads, images.size()),
      [&](size_t i) {
        encode(images[i], config, *outs[i]);
        return true;
      },
      [&](size_t i, bool) { done(i); });
}

void save_png_batch(
    std::span<const PngImage> images,
    std::span<const std::string> paths,
    const PngEncodeConfig& config,
    int num_threads) {
  if (images.size() != paths.size()) {
    throw std::invalid_argument(
        "The numbers of images (" + std::to_string(images.size()) +
        ") and paths (" + std::to_string(paths.size()) + ") differ.");
  }
  validate(config);
  for (size_t i = 0; i < images.size(); ++i) {
    try {
      check(images[i]);
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(
          std::string{e.what()} + " (the image for " + paths[i] + ")");
    }
  }
  detail::run_parallel(
      images.size(),
      detail::get_num_threads(num_threads, images.size()),
      [&](size_t i) {
        std::optional<FileWriter> file;
        try {
          file.emplace(paths[i]);
        } catch (const std::exception& e) {
          throw std::runtime_error(
              std::string{e.what()} + " (the file " + paths[i] + ")");
        }
        try {
          encode(images[i], config, *file);
          file->close();
        } catch (const std::exception& e) {
          // Only a file that this call opened (and truncated) is removed.
          file.reset();
          detail::remove_partial_file(paths[i]);
          throw std::runtime_error(
              std::string{e.what()} + " (the file " + paths[i] + ")");
        }
      });
}

} // namespace spdl::core
