/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/vorbis_stream_info.h"

#include <libspdl/ffmpeg/adaptor.h>

#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/demuxer.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
}

namespace spdl::core::detail {
namespace {

using Bytes = std::vector<uint8_t>;

struct IdFields {
  uint8_t num_channels = 2;
  uint32_t sample_rate = 44100;
  uint8_t blocksizes = 0xB8; // 256 and 2048 samples
  uint8_t framing = 1;
};

void append_u32le(Bytes& out, uint32_t v) {
  for (int shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<uint8_t>(v >> shift));
  }
}

Bytes make_id_header(const IdFields& f) {
  Bytes ret{1, 'v', 'o', 'r', 'b', 'i', 's'};
  append_u32le(ret, 0); // version
  ret.push_back(f.num_channels);
  append_u32le(ret, f.sample_rate);
  append_u32le(ret, 0); // maximum bit rate
  append_u32le(ret, 128000); // nominal bit rate
  append_u32le(ret, 0); // minimum bit rate
  ret.push_back(f.blocksizes);
  ret.push_back(f.framing);
  return ret;
}

void append_lacing(Bytes& out, size_t size) {
  for (; size >= 255; size -= 255) {
    out.push_back(255);
  }
  out.push_back(static_cast<uint8_t>(size));
}

// The three headers, laced as the Ogg demuxer stores them.
Bytes make_extradata(
    const Bytes& id,
    const Bytes& comment,
    const Bytes& setup,
    uint8_t num_headers_minus_one = 2) {
  Bytes ret{num_headers_minus_one};
  append_lacing(ret, id.size());
  append_lacing(ret, comment.size());
  ret.insert(ret.end(), id.begin(), id.end());
  ret.insert(ret.end(), comment.begin(), comment.end());
  ret.insert(ret.end(), setup.begin(), setup.end());
  return ret;
}

const Bytes
    kComment{3, 'v', 'o', 'r', 'b', 'i', 's', 0, 0, 0, 0, 0, 0, 0, 0, 1};
const Bytes kSetup{5, 'v', 'o', 'r', 'b', 'i', 's', 0};

std::optional<std::tuple<int, int>> parse(const Bytes& extradata) {
  const auto p = parse_vorbis_stream_parameters(extradata);
  if (!p) {
    return std::nullopt;
  }
  return std::make_tuple(p->num_channels, p->sample_rate);
}

std::optional<std::tuple<int, int>> parse(const IdFields& f) {
  return parse(make_extradata(make_id_header(f), kComment, kSetup));
}

TEST(VorbisParserTest, ParsesTheIdentificationHeader) {
  EXPECT_EQ(parse(IdFields{}), std::make_tuple(2, 44100));
  for (uint8_t c = 1; c <= 8; ++c) {
    EXPECT_EQ(
        parse(IdFields{.num_channels = c, .sample_rate = 8000}),
        std::make_tuple(int{c}, 8000));
  }
}

TEST(VorbisParserTest, ParsesLongLacing) {
  Bytes comment = kComment;
  comment.resize(1000, 'x');
  EXPECT_EQ(
      parse(make_extradata(make_id_header({}), comment, kSetup)),
      std::make_tuple(2, 44100));
}

TEST(VorbisParserTest, RejectsInvalidHeaders) {
  EXPECT_FALSE(parse(IdFields{.num_channels = 0}));
  EXPECT_FALSE(parse(IdFields{.num_channels = 9}));
  EXPECT_FALSE(parse(IdFields{.sample_rate = 0}));
  EXPECT_FALSE(parse(IdFields{.sample_rate = 0x80000000}));
  // Block sizes out of [64, 8192] samples, or the long one shorter.
  EXPECT_FALSE(parse(IdFields{.blocksizes = 0xB5}));
  EXPECT_FALSE(parse(IdFields{.blocksizes = 0xE8}));
  EXPECT_FALSE(parse(IdFields{.blocksizes = 0x8B}));
  EXPECT_FALSE(parse(IdFields{.framing = 0}));

  Bytes signature = make_id_header({});
  signature[1] = 'V';
  EXPECT_FALSE(parse(make_extradata(signature, kComment, kSetup)));
  Bytes type = make_id_header({});
  type[0] = 3;
  EXPECT_FALSE(parse(make_extradata(type, kComment, kSetup)));
  Bytes short_id = make_id_header({});
  short_id.resize(29);
  EXPECT_FALSE(parse(make_extradata(short_id, kComment, kSetup)));
  Bytes setup = kSetup;
  setup[0] = 3;
  EXPECT_FALSE(parse(make_extradata(make_id_header({}), kComment, setup)));
  EXPECT_FALSE(parse(make_extradata(make_id_header({}), kComment, {})));
}

TEST(VorbisParserTest, RejectsMalformedLacing) {
  const auto data = make_extradata(make_id_header({}), kComment, kSetup);
  EXPECT_FALSE(parse(Bytes{}));
  EXPECT_FALSE(parse(make_extradata(make_id_header({}), kComment, kSetup, 1)));
  for (size_t size : {size_t{1}, size_t{2}, size_t{3}, size_t{40}}) {
    EXPECT_FALSE(parse(Bytes(data.begin(), data.begin() + size))) << size;
  }
  // A 16-bit length prefix (the other format of the decoder).
  EXPECT_FALSE(parse(Bytes{0, 30, 1, 'v'}));
}

////////////////////////////////////////////////////////////////////////////////
// Comparison with the probe
////////////////////////////////////////////////////////////////////////////////
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 24, 100)

// Writes 10 s of stereo sine wave with FFmpeg's Vorbis encoder into an Ogg file
// at `path`. Returns false when the encoder or the muxer is not available.
bool write_ogg_vorbis(const std::string& path) {
  const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_VORBIS);
  AVFormatContext* oc = nullptr;
  if (!codec ||
      avformat_alloc_output_context2(&oc, nullptr, "ogg", path.c_str()) < 0) {
    return false;
  }
  AVCodecContext* c = avcodec_alloc_context3(codec);
  c->sample_fmt = AV_SAMPLE_FMT_FLTP;
  c->sample_rate = 44100;
  av_channel_layout_default(&c->ch_layout, 2);
  c->time_base = {1, 44100};
  c->strict_std_compliance = FF_COMPLIANCE_EXPERIMENTAL;
  if (oc->oformat->flags & AVFMT_GLOBALHEADER) {
    c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
  }
  AVStream* st = avformat_new_stream(oc, nullptr);
  bool ok = avcodec_open2(c, codec, nullptr) >= 0 &&
      avcodec_parameters_from_context(st->codecpar, c) >= 0 &&
      avio_open(&oc->pb, path.c_str(), AVIO_FLAG_WRITE) >= 0;
  st->time_base = c->time_base;
  ok = ok && avformat_write_header(oc, nullptr) >= 0;
  AVFrame* frame = av_frame_alloc();
  AVPacket* pkt = av_packet_alloc();
  const auto write_packets = [&]() {
    while (avcodec_receive_packet(c, pkt) >= 0) {
      av_packet_rescale_ts(pkt, c->time_base, st->time_base);
      pkt->stream_index = st->index;
      ok = ok && av_interleaved_write_frame(oc, pkt) >= 0;
    }
  };
  const int frame_size = c->frame_size > 0 ? c->frame_size : 1024;
  for (int64_t pts = 0; ok && pts < 10 * 44100; pts += frame_size) {
    frame->format = c->sample_fmt;
    frame->sample_rate = c->sample_rate;
    frame->nb_samples = frame_size;
    av_channel_layout_copy(&frame->ch_layout, &c->ch_layout);
    ok = av_frame_get_buffer(frame, 0) >= 0;
    for (int ch = 0; ok && ch < 2; ++ch) {
      auto* data = reinterpret_cast<float*>(frame->data[ch]);
      for (int i = 0; i < frame_size; ++i) {
        data[i] = 0.5f * std::sin(0.05f * static_cast<float>(pts + i + ch));
      }
    }
    frame->pts = pts;
    ok = ok && avcodec_send_frame(c, frame) >= 0;
    av_frame_unref(frame);
    write_packets();
  }
  if (ok && avcodec_send_frame(c, nullptr) >= 0) {
    write_packets();
  }
  ok = ok && av_write_trailer(oc) >= 0;
  av_packet_free(&pkt);
  av_frame_free(&frame);
  avcodec_free_context(&c);
  avio_closep(&oc->pb);
  avformat_free_context(oc);
  return ok;
}

struct FormatContextDeleter {
  void operator()(AVFormatContext* p) const {
    avformat_close_input(&p);
  }
};
using FormatContextPtr = std::unique_ptr<AVFormatContext, FormatContextDeleter>;

FormatContextPtr open_path(const std::string& path) {
  AVFormatContext* p = nullptr;
  if (avformat_open_input(&p, path.c_str(), nullptr, nullptr) < 0) {
    return nullptr;
  }
  return FormatContextPtr{p};
}

// The codec parameters that the probe can change.
auto get_stream_info(AVFormatContext* fmt_ctx) {
  const auto* p = fmt_ctx->streams[0]->codecpar;
  return std::make_tuple(
      p->format,
      p->sample_rate,
      p->ch_layout.order,
      p->ch_layout.nb_channels,
      p->ch_layout.order == AV_CHANNEL_ORDER_NATIVE ? p->ch_layout.u.mask : 0,
      p->frame_size,
      p->profile,
      p->bit_rate,
      p->initial_padding);
}

// pts, dts, duration, flags and size of each packet.
std::vector<std::tuple<int64_t, int64_t, int64_t, int, int>> read_packets(
    AVFormatContext* fmt_ctx) {
  std::vector<std::tuple<int64_t, int64_t, int64_t, int, int>> ret;
  AVPacket* pkt = av_packet_alloc();
  while (av_read_frame(fmt_ctx, pkt) >= 0) {
    ret.emplace_back(pkt->pts, pkt->dts, pkt->duration, pkt->flags, pkt->size);
    av_packet_unref(pkt);
  }
  av_packet_free(&pkt);
  return ret;
}

class OggVorbisTest : public ::testing::Test {
 protected:
  std::string path_;

  void SetUp() override {
    path_ = (std::filesystem::temp_directory_path() /
             ("spdl_" + std::to_string(std::random_device{}()) + ".ogg"))
                .string();
    if (!write_ogg_vorbis(path_)) {
      GTEST_SKIP() << "FFmpeg's Vorbis encoder or Ogg muxer is not available.";
    }
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }
};

TEST_F(OggVorbisTest, MatchesProbe) {
  auto probed = open_path(path_);
  auto filled = open_path(path_);
  ASSERT_TRUE(probed && filled);
  ASSERT_GE(avformat_find_stream_info(probed.get(), nullptr), 0);

  ASSERT_EQ(fill_vorbis_stream_info(filled.get()), 0);
  EXPECT_EQ(get_stream_info(filled.get()), get_stream_info(probed.get()));
  EXPECT_EQ(read_packets(filled.get()), read_packets(probed.get()));
}

TEST_F(OggVorbisTest, DemuxingAudioSkipsProbe) {
  if (const char* env = std::getenv("SPDL_SKIP_VORBIS_PROBE");
      env && std::string{env} == "0") {
    GTEST_SKIP() << "SPDL_SKIP_VORBIS_PROBE=0";
  }
  int num_probes = 0;
  DemuxerImpl demuxer{
      SourceAdaptor{}.get_interface(path_, DemuxConfig{}),
      [&](AVFormatContext*) { ++num_probes; }};
  const auto codec = demuxer.get_default_codec<MediaType::Audio>();
  auto packets = demuxer.demux_window<MediaType::Audio>();
  EXPECT_EQ(num_probes, 0);
  EXPECT_EQ(codec.get_sample_fmt(), "fltp");
  EXPECT_EQ(codec.get_num_channels(), 2);
  EXPECT_FALSE(get_packets(packets->pkts).empty());
}

#endif

} // namespace
} // namespace spdl::core::detail
