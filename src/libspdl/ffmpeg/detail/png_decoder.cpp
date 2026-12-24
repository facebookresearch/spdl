/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/png_decoder.h"

#include "libspdl/core/detail/deflate.h"
#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/tracing.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

namespace spdl::core::detail {
namespace {

constexpr uint8_t kSignature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};

uint32_t read_u32(const uint8_t* p) {
  return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) |
      (uint32_t{p[2]} << 8) | uint32_t{p[3]};
}

bool is_type(const uint8_t* p, const char* type) {
  return std::memcmp(p, type, 4) == 0;
}

// Chunks that do not change the RGB24 output or its metadata: the
// transparency (the conversion drops the alpha), and the color and size
// properties, which FFmpeg's decoder exports as frame properties.
bool is_ignored(const uint8_t* type) {
  for (const char* t : {"tRNS", "pHYs", "sRGB", "gAMA", "cHRM", "sBIT"}) {
    if (is_type(type, t)) {
      return true;
    }
  }
  return false;
}

// The bytes per pixel of a color type, at 8 bits per sample.
int get_bytes_per_pixel(uint8_t color_type) {
  switch (color_type) {
    case 0:
    case 3:
      return 1;
    case 2:
      return 3;
    case 4:
      return 2;
    case 6:
      return 4;
    default:
      return 0;
  }
}

// Per-thread buffers, so that decoding allocates nothing after the first
// image of a size.
struct Buffers {
  DeflateDecompressor decompressor;
  std::vector<uint8_t> idat;
  std::vector<uint8_t> raw;
  std::vector<uint8_t> rows;
};

Buffers& get_buffers() {
  thread_local Buffers buffers;
  return buffers;
}

////////////////////////////////////////////////////////////////////////////////
// Row filters (PNG specification, 9.2)
////////////////////////////////////////////////////////////////////////////////
inline uint8_t paeth(int a, int b, int c) {
  const int pa = std::abs(b - c);
  const int pb = std::abs(a - c);
  const int pc = std::abs(a + b - 2 * c);
  if (pa <= pb && pa <= pc) {
    return static_cast<uint8_t>(a);
  }
  return static_cast<uint8_t>(pb <= pc ? b : c);
}

// Reverses the filter of one row. `prev` is the previous unfiltered row, or
// nullptr for the first row.
template <int BPP>
void unfilter(
    uint8_t filter,
    const uint8_t* __restrict in,
    const uint8_t* __restrict prev,
    uint8_t* __restrict out,
    size_t n) {
  switch (filter) {
    case 0:
      std::memcpy(out, in, n);
      return;
    case 1: // Sub
      for (size_t i = 0; i < BPP; ++i) {
        out[i] = in[i];
      }
      for (size_t i = BPP; i < n; ++i) {
        out[i] = static_cast<uint8_t>(in[i] + out[i - BPP]);
      }
      return;
    case 2: // Up
      if (!prev) {
        std::memcpy(out, in, n);
        return;
      }
      for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>(in[i] + prev[i]);
      }
      return;
    case 3: // Average
      if (!prev) {
        for (size_t i = 0; i < BPP; ++i) {
          out[i] = in[i];
        }
        for (size_t i = BPP; i < n; ++i) {
          out[i] = static_cast<uint8_t>(in[i] + (out[i - BPP] >> 1));
        }
        return;
      }
      for (size_t i = 0; i < BPP; ++i) {
        out[i] = static_cast<uint8_t>(in[i] + (prev[i] >> 1));
      }
      for (size_t i = BPP; i < n; ++i) {
        out[i] = static_cast<uint8_t>(in[i] + ((out[i - BPP] + prev[i]) >> 1));
      }
      return;
    default: // Paeth
      if (!prev) {
        // The predictor is the left pixel (as Sub).
        for (size_t i = 0; i < BPP; ++i) {
          out[i] = in[i];
        }
        for (size_t i = BPP; i < n; ++i) {
          out[i] = static_cast<uint8_t>(in[i] + out[i - BPP]);
        }
        return;
      }
      for (size_t i = 0; i < BPP; ++i) {
        out[i] = static_cast<uint8_t>(in[i] + prev[i]);
      }
      for (size_t i = BPP; i < n; ++i) {
        out[i] = static_cast<uint8_t>(
            in[i] + paeth(out[i - BPP], prev[i], prev[i - BPP]));
      }
      return;
  }
}

using UnfilterFn = void (*)(
    uint8_t,
    const uint8_t* __restrict,
    const uint8_t* __restrict,
    uint8_t* __restrict,
    size_t);

UnfilterFn get_unfilter(int bpp) {
  switch (bpp) {
    case 1:
      return &unfilter<1>;
    case 2:
      return &unfilter<2>;
    case 3:
      return &unfilter<3>;
    default:
      return &unfilter<4>;
  }
}

// Writes an unfiltered row of the color type as RGB24.
void to_rgb24(
    const PngImage& image,
    const uint8_t* __restrict row,
    uint8_t* __restrict out) {
  const size_t w = image.width;
  switch (image.color_type) {
    case 0:
      for (size_t x = 0; x < w; ++x) {
        out[3 * x] = out[3 * x + 1] = out[3 * x + 2] = row[x];
      }
      return;
    case 3: {
      // Missing palette entries are black, as in FFmpeg's decoder.
      const auto& pal = image.palette;
      const size_t num_entries = pal.size() / 3;
      for (size_t x = 0; x < w; ++x) {
        const size_t i = row[x];
        if (i < num_entries) {
          std::memcpy(out + 3 * x, pal.data() + 3 * i, 3);
        } else {
          out[3 * x] = out[3 * x + 1] = out[3 * x + 2] = 0;
        }
      }
      return;
    }
    case 4:
      for (size_t x = 0; x < w; ++x) {
        out[3 * x] = out[3 * x + 1] = out[3 * x + 2] = row[2 * x];
      }
      return;
    default: // 6
      for (size_t x = 0; x < w; ++x) {
        out[3 * x] = row[4 * x];
        out[3 * x + 1] = row[4 * x + 1];
        out[3 * x + 2] = row[4 * x + 2];
      }
      return;
  }
}

// Inflates the image data into `raw`. Returns false if it is broken or does
// not have the size of the image.
bool inflate(const PngImage& image, Buffers& b, size_t raw_size) {
  std::span<const uint8_t> in = image.idat.front();
  if (image.idat.size() > 1) {
    b.idat.clear();
    for (const auto& c : image.idat) {
      b.idat.insert(b.idat.end(), c.begin(), c.end());
    }
    in = b.idat;
  }
  b.raw.resize(raw_size);
  TRACE_EVENT("decoding", "zlib_decompress");
  return b.decompressor.zlib_decompress(
      in.data(), in.size(), b.raw.data(), raw_size);
}
} // namespace

bool is_native_png_enabled() {
  static const bool enabled = !is_turned_off_by_env("SPDL_NATIVE_PNG");
  return enabled;
}

std::optional<PngImage> parse_png(std::span<const uint8_t> data) {
  if (data.size() < 8 + 25 || std::memcmp(data.data(), kSignature, 8) != 0) {
    return std::nullopt;
  }
  PngImage image;
  bool has_header = false;
  size_t pos = 8;
  while (pos + 12 <= data.size()) {
    const uint32_t length = read_u32(data.data() + pos);
    const uint8_t* type = data.data() + pos + 4;
    if (length > data.size() - pos - 12) {
      return std::nullopt;
    }
    const auto body = data.subspan(pos + 8, length);
    if (!has_header) {
      if (!is_type(type, "IHDR") || length != 13) {
        return std::nullopt;
      }
      image.width = read_u32(body.data());
      image.height = read_u32(body.data() + 4);
      const uint8_t bit_depth = body[8];
      image.color_type = body[9];
      // Compression, filter method and interlace.
      if (bit_depth != 8 || get_bytes_per_pixel(image.color_type) == 0 ||
          body[10] != 0 || body[11] != 0 || body[12] != 0 || image.width == 0 ||
          image.height == 0 || image.width > (1u << 24) ||
          image.height > (1u << 24)) {
        return std::nullopt;
      }
      has_header = true;
    } else if (is_type(type, "IDAT")) {
      if (length > 0) {
        image.idat.push_back(body);
      }
    } else if (is_type(type, "PLTE")) {
      if (length % 3 != 0 || length > 3 * 256) {
        return std::nullopt;
      }
      image.palette = body;
    } else if (is_type(type, "IEND")) {
      if (image.idat.empty() ||
          (image.color_type == 3 && image.palette.empty())) {
        return std::nullopt;
      }
      return image;
    } else if (!is_ignored(type)) {
      // Other chunks can change the output or its metadata.
      return std::nullopt;
    }
    pos += 12 + length;
  }
  return std::nullopt;
}

bool inflate_png(const PngImage& image) {
  const int bpp = get_bytes_per_pixel(image.color_type);
  const size_t row_bytes = size_t{image.width} * bpp;
  const size_t h = image.height;
  if (row_bytes + 1 > (std::numeric_limits<size_t>::max)() / h) {
    return false;
  }
  auto& b = get_buffers();
  if (!b.decompressor.valid() || !inflate(image, b, (row_bytes + 1) * h)) {
    return false;
  }
  for (size_t y = 0; y < h; ++y) {
    if (b.raw[y * (row_bytes + 1)] > 4) {
      return false;
    }
  }
  return true;
}

void write_png_rgb24(const PngImage& image, uint8_t* dst, ptrdiff_t stride) {
  TRACE_EVENT("decoding", "png_unfilter");
  const int bpp = get_bytes_per_pixel(image.color_type);
  const size_t row_bytes = size_t{image.width} * bpp;
  const size_t h = image.height;
  auto& b = get_buffers();
  const auto unfilter_row = get_unfilter(bpp);
  if (image.color_type == 2) {
    // The unfiltered rows are the output rows.
    for (size_t y = 0; y < h; ++y) {
      const uint8_t* in = b.raw.data() + y * (row_bytes + 1);
      uint8_t* out = dst + static_cast<ptrdiff_t>(y) * stride;
      unfilter_row(in[0], in + 1, y ? out - stride : nullptr, out, row_bytes);
    }
    return;
  }
  b.rows.resize(2 * row_bytes);
  for (size_t y = 0; y < h; ++y) {
    const uint8_t* in = b.raw.data() + y * (row_bytes + 1);
    uint8_t* row = b.rows.data() + (y % 2) * row_bytes;
    const uint8_t* prev =
        y ? b.rows.data() + ((y + 1) % 2) * row_bytes : nullptr;
    unfilter_row(in[0], in + 1, prev, row, row_bytes);
    to_rgb24(image, row, dst + static_cast<ptrdiff_t>(y) * stride);
  }
}

} // namespace spdl::core::detail
