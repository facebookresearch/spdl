/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/packets.h>
#include <libspdl/core/rational_utils.h>
#include <libspdl/ffmpeg/packet_utils.h>

#include "libspdl/ffmpeg/detail/containers.h"

#include <gtest/gtest.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/mem.h>
}

#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace spdl::core {
namespace {

AVPacket* make_key_packet(int64_t pts) {
  AVPacket* packet = av_packet_alloc();
  if (!packet) {
    throw std::bad_alloc();
  }
  packet->pts = pts;
  packet->dts = pts;
  packet->flags = AV_PKT_FLAG_KEY;
  return packet;
}

AVPacket* make_owned_packet() {
  AVPacket* packet = av_packet_alloc();
  if (!packet) {
    throw std::bad_alloc();
  }
  if (av_new_packet(packet, 1) < 0) {
    av_packet_free(&packet);
    throw std::bad_alloc();
  }
  return packet;
}

AVPacket* make_unclonable_packet(uint8_t& data) {
  AVPacket* packet = av_packet_alloc();
  if (!packet) {
    throw std::bad_alloc();
  }
  packet->data = &data;
  packet->size = std::numeric_limits<int>::max();
  return packet;
}

TEST(PacketsTest, DefaultConstructionInitializesStreamIndex) {
  VideoPackets packets;
  EXPECT_EQ(packets.stream_index, 0);
}

TEST(PacketsTest, CopyPreservesStreamIndex) {
  VideoPackets source("memory://video", 7, Rational{1, 90'000});
  // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
  VideoPackets copied(source);
  EXPECT_EQ(copied.stream_index, 7);

  VideoPackets assigned;
  assigned = source;
  EXPECT_EQ(assigned.stream_index, 7);
}

TEST(PacketsTest, MovePreservesStreamIndex) {
  VideoPackets source("memory://video", 7, Rational{1, 90'000});

  VideoPackets moved(std::move(source));
  EXPECT_EQ(moved.stream_index, 7);

  VideoPackets assigned("memory://other", 3, Rational{1, 1'000});
  assigned = std::move(moved);
  EXPECT_EQ(assigned.stream_index, 7);
}

TEST(PacketsTest, ExtractionPreservesDecodeMetadata) {
  auto source = std::make_unique<VideoPackets>(
      "memory://video",
      7,
      Rational{1, 90'000},
      TimeWindow{Rational{1, 10}, Rational{2, 10}});
  source->id = 42;
  detail::push_packet(source->pkts, make_key_packet(9'000));

  auto extracted = extract_packets_at_indices(source, {0});

  ASSERT_EQ(extracted.size(), 1);
  const auto& [packets, indices] = extracted[0];
  ASSERT_NE(packets, nullptr);
  ASSERT_EQ(indices.size(), 1);
  EXPECT_EQ(indices[0], 0);
  EXPECT_EQ(packets->id, 42);
  EXPECT_EQ(packets->src, "memory://video");
  EXPECT_EQ(packets->stream_index, 7);
  EXPECT_EQ(packets->time_base, (Rational{1, 90'000}));
  EXPECT_FALSE(packets->timestamp.has_value());
}

TEST(PacketsTest, H264ExtractionStartsOnlyAtIdrPackets) {
  for (int length_size = 0; length_size <= 4; ++length_size) {
    SCOPED_TRACE(length_size);
    auto* parameters = avcodec_parameters_alloc();
    ASSERT_NE(parameters, nullptr);
    parameters->codec_id = AV_CODEC_ID_H264;
    if (length_size) {
      parameters->extradata =
          static_cast<uint8_t*>(av_mallocz(5 + AV_INPUT_BUFFER_PADDING_SIZE));
      ASSERT_NE(parameters->extradata, nullptr);
      parameters->extradata_size = 5;
      parameters->extradata[0] = 1;
      parameters->extradata[4] = length_size - 1;
    }
    auto source = std::make_unique<VideoPackets>(
        "memory://h264",
        0,
        detail::make_codec<MediaType::Video>(
            parameters, Rational{1, 10}, Rational{10, 1}));
    avcodec_parameters_free(&parameters);
    for (int i = 0; i < 4; ++i) {
      std::vector<uint8_t> bytes(length_size ? length_size : 3, 0);
      bytes.back() = length_size ? 2 : 1;
      bytes.push_back(i == 0 || i == 3 ? 0x65 : 0x61);
      bytes.push_back(0x80);
      auto* packet = make_key_packet(i);
      ASSERT_GE(av_new_packet(packet, bytes.size()), 0);
      std::memcpy(packet->data, bytes.data(), bytes.size());
      packet->pts = packet->dts = i;
      packet->flags = AV_PKT_FLAG_KEY;
      detail::push_packet(source->pkts, packet);
    }
    auto splits = extract_packets_at_indices(source, {2, 3});
    ASSERT_EQ(splits.size(), 2);
    EXPECT_EQ(std::get<0>(splits[0])->pkts.size(), 3);
    EXPECT_EQ(std::get<1>(splits[0]), (std::vector<size_t>{2}));
    EXPECT_EQ(std::get<0>(splits[1])->pkts.size(), 1);
    EXPECT_EQ(std::get<1>(splits[1]), (std::vector<size_t>{0}));
  }
}

TEST(PacketsTest, UnrecognizedH264PacketsKeepDependencies) {
  const std::vector<std::vector<uint8_t>> payloads{
      {},
      {0},
      {0, 0, 0, 0},
      {0, 0, 0, 8, 0x65},
      {0, 0, 0, 1, 0x67},
      {0, 0, 0, 1, 0x65},
      {0, 0, 0, 2, 0x85, 0x80},
      {0, 0, 0, 2, 0x05, 0x80},
      {0, 0, 0, 2, 0x6f, 0x80},
      {0, 0, 0, 2, 0x65, 0x80, 0},
      {0, 0, 0, 2, 0x61, 0x80, 0, 0, 0, 2, 0x65, 0x80},
      {0, 0, 1, 0x61, 0x80, 0, 0, 1, 0x65, 0x80}};
  for (bool avcc : {false, true}) {
    for (const auto& bytes : payloads) {
      SCOPED_TRACE(avcc);
      SCOPED_TRACE(bytes.size());
      auto* parameters = avcodec_parameters_alloc();
      ASSERT_NE(parameters, nullptr);
      parameters->codec_id = AV_CODEC_ID_H264;
      if (avcc) {
        parameters->extradata =
            static_cast<uint8_t*>(av_mallocz(5 + AV_INPUT_BUFFER_PADDING_SIZE));
        ASSERT_NE(parameters->extradata, nullptr);
        parameters->extradata_size = 5;
        parameters->extradata[0] = 1;
        parameters->extradata[4] = 3;
      }
      auto source = std::make_unique<VideoPackets>(
          "memory://h264",
          0,
          detail::make_codec<MediaType::Video>(
              parameters, Rational{1, 10}, Rational{10, 1}));
      avcodec_parameters_free(&parameters);
      for (int i = 0; i < 3; ++i) {
        auto* packet = make_key_packet(i);
        if (!bytes.empty()) {
          ASSERT_GE(av_new_packet(packet, bytes.size()), 0);
          std::memcpy(packet->data, bytes.data(), bytes.size());
        }
        packet->pts = packet->dts = i;
        packet->flags = AV_PKT_FLAG_KEY;
        detail::push_packet(source->pkts, packet);
      }
      auto splits = extract_packets_at_indices(source, {2});
      ASSERT_EQ(splits.size(), 1);
      EXPECT_EQ(std::get<0>(splits[0])->pkts.size(), 3);
      EXPECT_EQ(std::get<1>(splits[0]), (std::vector<size_t>{2}));
    }
  }
}

TEST(PacketsTest, H264ConfigurationChangesKeepFollowingIdrsInTheGroup) {
  for (int change = 0; change < 3; ++change) {
    SCOPED_TRACE(change);
    auto* parameters = avcodec_parameters_alloc();
    ASSERT_NE(parameters, nullptr);
    parameters->codec_id = AV_CODEC_ID_H264;
    parameters->extradata =
        static_cast<uint8_t*>(av_mallocz(5 + AV_INPUT_BUFFER_PADDING_SIZE));
    ASSERT_NE(parameters->extradata, nullptr);
    parameters->extradata_size = 5;
    parameters->extradata[0] = 1;
    parameters->extradata[4] = 3;
    auto source = std::make_unique<VideoPackets>(
        "memory://h264",
        0,
        detail::make_codec<MediaType::Video>(
            parameters, Rational{1, 10}, Rational{10, 1}));
    avcodec_parameters_free(&parameters);
    for (int i = 0; i < 3; ++i) {
      auto* packet = make_key_packet(i);
      std::vector<uint8_t> bytes{0, 0, 0, 2, 0x65, 0x80};
      if (i == 1 && change == 1) {
        bytes[4] = 0x67;
      } else if (i == 1 && change == 2) {
        bytes = {2, 0x65, 0x80};
      }
      ASSERT_GE(av_new_packet(packet, bytes.size()), 0);
      std::memcpy(packet->data, bytes.data(), bytes.size());
      packet->pts = packet->dts = i;
      packet->flags = AV_PKT_FLAG_KEY;
      if (i == 1 && change == 0) {
        auto* extra =
            av_packet_new_side_data(packet, AV_PKT_DATA_NEW_EXTRADATA, 5);
        ASSERT_NE(extra, nullptr);
        std::memset(extra, 0, 5);
        extra[0] = 1;
      }
      detail::push_packet(source->pkts, packet);
    }
    auto splits = extract_packets_at_indices(source, {2});
    ASSERT_EQ(splits.size(), 1);
    EXPECT_EQ(std::get<0>(splits[0])->pkts.size(), 3);
    EXPECT_EQ(std::get<1>(splits[0]), (std::vector<size_t>{2}));
  }
}

TEST(PacketsTest, CachedResultsAreSharedByCopiesAndResetByNewPackets) {
  PacketSeries series;
  detail::push_packet(series, make_key_packet(0));
  int computed = 0;
  const auto compute = [&]() -> std::shared_ptr<const void> {
    ++computed;
    return std::make_shared<const int>(computed);
  };
  const auto get = [&](const PacketSeries& s) {
    return *std::static_pointer_cast<const int>(s.get_cached("key", compute));
  };
  EXPECT_EQ(get(series), 1);
  EXPECT_EQ(get(series), 1);
  PacketSeries copy{series};
  EXPECT_EQ(get(copy), 1);
  EXPECT_EQ(computed, 1);
  // Adding a packet discards the cache of that series only.
  detail::push_packet(copy, make_key_packet(1));
  EXPECT_EQ(get(copy), 2);
  EXPECT_EQ(get(series), 1);
  EXPECT_EQ(computed, 2);
}

// The decoding groups of key frames at `keys` (the other packets are not key
// frames) with the given PTS, by the definition: a group runs from its key
// frame to the last packet whose PTS is below the next key frame's (stray
// packets included), and counts the packets with a PTS below its own key
// frame's.
std::vector<std::tuple<size_t, size_t, size_t>> reference_groups(
    const std::vector<int64_t>& pts,
    const std::vector<size_t>& keys) {
  std::vector<std::tuple<size_t, size_t, size_t>> ret;
  for (size_t k = 0; k < keys.size(); ++k) {
    const size_t start = keys[k];
    const size_t next = k + 1 < keys.size() ? keys[k + 1] : pts.size();
    const int64_t next_pts =
        k + 1 < keys.size() ? pts[next] : std::numeric_limits<int64_t>::max();
    size_t end = next;
    for (size_t i = next + 1; i < pts.size(); ++i) {
      if (pts[i] < next_pts) {
        end = i + 1;
      }
    }
    size_t invalid = 0;
    for (size_t i = start; i < end; ++i) {
      invalid += pts[i] < pts[start];
    }
    ret.emplace_back(start, end, invalid);
  }
  return ret;
}

TEST(PacketsTest, DecodingGroupsIncludeStrayPackets) {
  // Shuffled PTS around key frames every 5 packets, with packets that come
  // well after later key frames.
  const std::vector<std::vector<int64_t>> cases{
      {0, 3, 1, 2, 4, 5, 8, 6, 7, 9},
      {0, 2, 3, 4, 5, 1, 7, 8, 9, 6, 10, 11},
      {0, 4, 5, 6, 7, 1, 9, 2, 10, 11, 3, 12, 13, 14, 8},
      {10, 11, 12, 13, 14, 5, 15, 16, 17, 18, 0, 19},
  };
  for (const auto& pts : cases) {
    SCOPED_TRACE(pts.size());
    VideoPackets packets{"memory://video", 0, Rational{1, 10}};
    std::vector<size_t> keys;
    for (size_t i = 0; i < pts.size(); ++i) {
      auto* packet = make_key_packet(pts[i]);
      if (i % 5) {
        packet->flags = 0;
      } else {
        keys.push_back(i);
      }
      detail::push_packet(packets.pkts, packet);
    }
    EXPECT_EQ(get_keyframe_groups(packets), reference_groups(pts, keys));
  }
}

// An H.264 access unit in Annex B: optional SPS and PPS (ids 0), then a slice
// of `nal_type` with `slice_bytes` bytes of slice data.
std::vector<uint8_t>
h264_annex_b(bool parameter_sets, int nal_type, size_t slice_bytes) {
  std::vector<uint8_t> ret;
  if (parameter_sets) {
    // SPS: profile_idc, constraint flags, level_idc, then seq_parameter_set_id
    // 0 (ue "1"). PPS: pic_parameter_set_id 0 and seq_parameter_set_id 0.
    ret.insert(ret.end(), {0, 0, 0, 1, 0x67, 0x64, 0x00, 0x1e, 0x80});
    ret.insert(ret.end(), {0, 0, 0, 1, 0x68, 0xc0});
  }
  ret.insert(ret.end(), {0, 0, 1, static_cast<uint8_t>(0x60 | nal_type), 0x80});
  ret.insert(ret.end(), slice_bytes, 0x55);
  return ret;
}

TEST(PacketsTest, H264AnnexBGroupsStartAtIdrsWithAllParameterSets) {
  auto* parameters = avcodec_parameters_alloc();
  ASSERT_NE(parameters, nullptr);
  parameters->codec_id = AV_CODEC_ID_H264;
  VideoPackets packets{
      "memory://h264",
      0,
      detail::make_codec<MediaType::Video>(
          parameters, Rational{1, 10}, Rational{10, 1})};
  avcodec_parameters_free(&parameters);
  // IDR with parameter sets; P; key IDR without parameter sets (its slices
  // refer to the in-band ones, so it cannot start a group); P; key IDR with
  // parameter sets.
  const std::vector<std::vector<uint8_t>> units{
      h264_annex_b(true, 5, 4096),
      h264_annex_b(false, 1, 4096),
      h264_annex_b(false, 5, 4096),
      h264_annex_b(false, 1, 4096),
      h264_annex_b(true, 5, 4096),
  };
  for (size_t i = 0; i < units.size(); ++i) {
    auto* packet = make_key_packet(static_cast<int64_t>(i));
    ASSERT_GE(av_new_packet(packet, static_cast<int>(units[i].size())), 0);
    std::memcpy(packet->data, units[i].data(), units[i].size());
    packet->pts = packet->dts = static_cast<int64_t>(i);
    packet->flags = units[i][4] == 0x67 || i == 2 ? AV_PKT_FLAG_KEY : 0;
    detail::push_packet(packets.pkts, packet);
  }
  const std::vector<std::tuple<size_t, size_t, size_t>> expected{
      {0, 4, 0}, {4, 5, 0}};
  EXPECT_EQ(get_keyframe_groups(packets), expected);
}

TEST(PacketsTest, CopyFailureReleasesPreviouslyClonedPackets) {
  uint8_t invalid_data = 0;
  PacketSeries source;
  AVPacket* first = make_owned_packet();
  AVBufferRef* first_buffer = first->buf;
  detail::push_packet(source, first);
  detail::push_packet(source, make_unclonable_packet(invalid_data));
  ASSERT_EQ(av_buffer_get_ref_count(first_buffer), 1);

  EXPECT_THROW((void)PacketSeries{source}, std::runtime_error);

  EXPECT_EQ(av_buffer_get_ref_count(first_buffer), 1);
}

TEST(SamplingTest, DisplayedFrameRateMustBePositive) {
  // Three frames, each 1/25 seconds long.
  VideoPackets packets("memory://video", 0, Rational{1, 25});
  for (int64_t pts = 0; pts < 3; ++pts) {
    auto* packet = make_key_packet(pts);
    packet->duration = 1;
    detail::push_packet(packets.pkts, packet);
  }
  const auto all_at = [](int num, int den) {
    return make_sampling_spec(
        "all",
        {},
        {},
        std::nullopt,
        std::tuple{num, den},
        "displayed",
        std::nullopt,
        std::nullopt);
  };

  const std::vector<size_t> expected{0, 0, 1, 1, 2, 2};
  EXPECT_EQ(resolve_sampling(packets, all_at(50, 1)), expected);
  for (const auto& [num, den] :
       {std::pair{0, 1}, std::pair{-15, 1}, std::pair{15, 0}}) {
    EXPECT_THROW(
        resolve_sampling(packets, all_at(num, den)), std::invalid_argument)
        << num << "/" << den;
  }
}

} // namespace
} // namespace spdl::core
