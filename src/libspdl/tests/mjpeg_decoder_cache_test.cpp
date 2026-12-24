/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/mjpeg_decoder_cache.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace spdl::core::detail {
namespace {

using Bytes = std::vector<uint8_t>;

constexpr uint8_t kDht = 0xC4;
constexpr uint8_t kApp15 = 0xEF;

// The default luminance DC table (ITU-T T.81, Annex K.3).
const Bytes kDcLuminance = {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,  0,
                            0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

// A table with one code of length 1, for value 0.
const Bytes kCustom = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

Bytes dht(uint8_t table_class, uint8_t id, const Bytes& table) {
  const size_t length = 3 + table.size();
  Bytes ret = {
      0xFF,
      kDht,
      static_cast<uint8_t>(length >> 8),
      static_cast<uint8_t>(length & 0xFF),
      static_cast<uint8_t>((table_class << 4) | id)};
  ret.insert(ret.end(), table.begin(), table.end());
  return ret;
}

// SOI, the segments, a scan with a stuffed byte, and EOI.
Bytes image(const std::vector<Bytes>& segments) {
  Bytes ret = {0xFF, 0xD8};
  for (const auto& s : segments) {
    ret.insert(ret.end(), s.begin(), s.end());
  }
  const Bytes scan = {
      0xFF, 0xDA, 0x00, 0x02, 0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD9};
  ret.insert(ret.end(), scan.begin(), scan.end());
  return ret;
}

constexpr uint8_t bit(int table_class, int id) {
  return uint8_t{1} << (4 * table_class + id);
}

TEST(MjpegDecoderCache, HuffmanTables) {
  const auto data = image({dht(0, 0, kDcLuminance), dht(1, 0, kCustom)});
  const auto tables = get_huffman_tables(data);
  ASSERT_TRUE(tables);
  EXPECT_EQ(tables->defined, bit(0, 0) | bit(1, 0));
  EXPECT_EQ(tables->non_default, bit(1, 0));
  ASSERT_EQ(tables->num_segments, 2);
  EXPECT_EQ(data[tables->segments[0].marker], kDht);
  EXPECT_EQ(data[tables->segments[1].marker], kDht);
}

TEST(MjpegDecoderCache, LastDefinitionCounts) {
  const auto data = image({dht(0, 0, kCustom), dht(0, 0, kDcLuminance)});
  const auto tables = get_huffman_tables(data);
  ASSERT_TRUE(tables);
  EXPECT_EQ(tables->defined, bit(0, 0));
  EXPECT_EQ(tables->non_default, 0);
}

TEST(MjpegDecoderCache, MalformedTables) {
  auto bad = dht(2, 0, kCustom); // Class 2 does not exist.
  EXPECT_FALSE(get_huffman_tables(image({bad})));
  EXPECT_FALSE(get_huffman_tables(Bytes{0xFF, 0xD8, 0xFF, kDht, 0x00}));
}

TEST(MjpegDecoderCache, SkipsDefaultTablesThatTheDecoderHas) {
  auto data = image({dht(0, 0, kDcLuminance), dht(1, 0, kCustom)});
  const auto original = data;
  const auto tables = get_huffman_tables(data);
  ASSERT_TRUE(tables);
  {
    SkippedHuffmanTables skipped{data.data(), *tables, 0};
    EXPECT_EQ(skipped.size(), 1);
    EXPECT_EQ(data[tables->segments[0].marker], kApp15);
    EXPECT_EQ(data[tables->segments[1].marker], kDht);
  }
  EXPECT_EQ(data, original);
}

TEST(MjpegDecoderCache, KeepsDefaultTablesThatTheDecoderChanged) {
  auto data = image({dht(0, 0, kDcLuminance)});
  const auto tables = get_huffman_tables(data);
  ASSERT_TRUE(tables);
  SkippedHuffmanTables skipped{data.data(), *tables, bit(0, 0)};
  EXPECT_EQ(skipped.size(), 0);
}

TEST(MjpegDecoderCache, KeepsDefaultTablesAfterACustomTableOfTheImage) {
  auto data = image({dht(0, 0, kCustom), dht(0, 0, kDcLuminance)});
  const auto tables = get_huffman_tables(data);
  ASSERT_TRUE(tables);
  SkippedHuffmanTables skipped{data.data(), *tables, 0};
  EXPECT_EQ(skipped.size(), 0);
}

} // namespace
} // namespace spdl::core::detail
