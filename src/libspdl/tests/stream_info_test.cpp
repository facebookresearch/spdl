/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/stream_info.h"

#include <libspdl/ffmpeg/adaptor.h>

#include "libspdl/ffmpeg/detail/demuxer.h"

#include <gtest/gtest.h>

#include <bit>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#ifdef BUCK_BUILD
#include <libspdl/tests/fb/test_utils.h>
#else
namespace spdl::core::test {
namespace {
std::string getTestDataPath(const std::string& filename) {
  return std::string(TEST_DATA_DIR) + "/" + filename;
}
} // namespace
} // namespace spdl::core::test
#endif

namespace spdl::core::detail {
namespace {

using Bytes = std::vector<uint8_t>;

////////////////////////////////////////////////////////////////////////////////
// Bitstream synthesis
////////////////////////////////////////////////////////////////////////////////

// Writes the payload of a NAL unit.
class BitWriter {
  Bytes bytes_;
  size_t num_bits_ = 0;

 public:
  void bit(bool b) {
    if (num_bits_ % 8 == 0) {
      bytes_.push_back(0);
    }
    if (b) {
      bytes_.back() |= static_cast<uint8_t>(0x80 >> (num_bits_ % 8));
    }
    ++num_bits_;
  }

  void bits(uint64_t v, int n) {
    for (int i = n - 1; i >= 0; --i) {
      bit((v >> i) & 1);
    }
  }

  void ue(uint32_t v) {
    const uint64_t x = uint64_t{v} + 1;
    const int len = std::bit_width(x);
    bits(0, len - 1);
    bits(x, len);
  }

  void se(int32_t v) {
    ue(v > 0 ? static_cast<uint32_t>(2 * v - 1)
             : static_cast<uint32_t>(-2 * v));
  }

  // The NAL unit: the header, then the payload with the RBSP stop bit and the
  // emulation prevention bytes.
  Bytes finish(uint8_t header) {
    bit(true);
    Bytes ret{header};
    int zeros = 0;
    for (const auto b : bytes_) {
      if (zeros >= 2 && b <= 3) {
        ret.push_back(3);
        zeros = 0;
      }
      zeros = b == 0 ? zeros + 1 : 0;
      ret.push_back(b);
    }
    return ret;
  }
};

constexpr uint32_t kHuge = 0xFFFFFFFE;

// The SPS fields. The default is a 1920x1080 progressive, full range, 8-bit
// 4:2:0 High profile stream at 30 frames per second, coded as 1920x1088.
struct SpsFields {
  uint32_t profile_idc = 100;
  uint32_t level_idc = 40;
  uint32_t sps_id = 0;
  uint32_t chroma_format_idc = 1;
  uint32_t bit_depth_luma_minus8 = 0;
  uint32_t bit_depth_chroma_minus8 = 0;
  uint32_t log2_max_frame_num_minus4 = 0;
  uint32_t poc_type = 2;
  uint32_t poc_cycle_length = 0;
  uint32_t max_num_ref_frames = 3;
  uint32_t mb_width_minus1 = 119;
  uint32_t map_units_height_minus1 = 67;
  bool frame_mbs_only = true;
  bool crop = true;
  uint32_t crop_left = 0;
  uint32_t crop_right = 0;
  uint32_t crop_top = 0;
  uint32_t crop_bottom = 4;
  bool vui = true;
  uint32_t aspect_ratio_idc = 1;
  bool video_signal_type = true;
  bool full_range = true;
  bool timing = true;
  uint32_t num_units_in_tick = 1;
  uint32_t time_scale = 60;
  bool nal_hrd = false;
  uint32_t cpb_count_minus1 = 0;
  bool bitstream_restriction = true;
  uint32_t num_reorder_frames = 2;
};

Bytes make_sps(const SpsFields& f) {
  BitWriter w;
  w.bits(f.profile_idc, 8);
  w.bits(0, 8); // constraint flags and reserved bits
  w.bits(f.level_idc, 8);
  w.ue(f.sps_id);
  if (f.profile_idc == 100 || f.profile_idc == 110 || f.profile_idc == 122 ||
      f.profile_idc == 139) {
    w.ue(f.chroma_format_idc);
    if (f.chroma_format_idc == 3) {
      w.bit(false); // separate_colour_plane_flag
    }
    w.ue(f.bit_depth_luma_minus8);
    w.ue(f.bit_depth_chroma_minus8);
    w.bit(false); // qpprime_y_zero_transform_bypass_flag
    w.bit(false); // seq_scaling_matrix_present_flag
  }
  w.ue(f.log2_max_frame_num_minus4);
  w.ue(f.poc_type);
  if (f.poc_type == 0) {
    w.ue(0); // log2_max_pic_order_cnt_lsb_minus4
  } else if (f.poc_type == 1) {
    w.bit(false);
    w.se(0);
    w.se(0);
    w.ue(f.poc_cycle_length);
    for (uint32_t i = 0; i < f.poc_cycle_length; ++i) {
      w.se(1);
    }
  }
  w.ue(f.max_num_ref_frames);
  w.bit(false); // gaps_in_frame_num_value_allowed_flag
  w.ue(f.mb_width_minus1);
  w.ue(f.map_units_height_minus1);
  w.bit(f.frame_mbs_only);
  if (!f.frame_mbs_only) {
    w.bit(false); // mb_adaptive_frame_field_flag
  }
  w.bit(true); // direct_8x8_inference_flag
  w.bit(f.crop);
  if (f.crop) {
    w.ue(f.crop_left);
    w.ue(f.crop_right);
    w.ue(f.crop_top);
    w.ue(f.crop_bottom);
  }
  w.bit(f.vui);
  if (f.vui) {
    w.bit(true); // aspect_ratio_info_present_flag
    w.bits(f.aspect_ratio_idc, 8);
    w.bit(false); // overscan_info_present_flag
    w.bit(f.video_signal_type);
    if (f.video_signal_type) {
      w.bits(5, 3); // video_format: unspecified
      w.bit(f.full_range);
      w.bit(false); // colour_description_present_flag
    }
    w.bit(false); // chroma_loc_info_present_flag
    w.bit(f.timing);
    if (f.timing) {
      w.bits(f.num_units_in_tick, 32);
      w.bits(f.time_scale, 32);
      w.bit(true); // fixed_frame_rate_flag
    }
    w.bit(f.nal_hrd);
    if (f.nal_hrd) {
      w.ue(f.cpb_count_minus1);
      w.bits(0, 8);
      w.ue(0);
      w.ue(0);
      w.bit(false);
      w.bits(0, 20);
    }
    w.bit(false); // vcl_hrd_parameters_present_flag
    if (f.nal_hrd) {
      w.bit(false); // low_delay_hrd_flag
    }
    w.bit(false); // pic_struct_present_flag
    w.bit(f.bitstream_restriction);
    if (f.bitstream_restriction) {
      w.bit(true);
      w.ue(2);
      w.ue(1);
      w.ue(16);
      w.ue(16);
      w.ue(f.num_reorder_frames);
      w.ue(4); // max_dec_frame_buffering
    }
  }
  return w.finish(0x67);
}

Bytes make_pps(uint32_t sps_id = 0) {
  BitWriter w;
  w.ue(0); // pic_parameter_set_id
  w.ue(sps_id);
  w.bit(true); // entropy_coding_mode_flag
  w.bit(false); // bottom_field_pic_order_in_frame_present_flag
  w.ue(0); // num_slice_groups_minus1
  w.ue(0); // num_ref_idx_l0_default_active_minus1
  w.ue(0); // num_ref_idx_l1_default_active_minus1
  w.bit(false); // weighted_pred_flag
  w.bits(0, 2); // weighted_bipred_idc
  w.se(0); // pic_init_qp_minus26
  w.se(0); // pic_init_qs_minus26
  w.se(0); // chroma_qp_index_offset
  w.bit(true); // deblocking_filter_control_present_flag
  w.bit(false); // constrained_intra_pred_flag
  w.bit(false); // redundant_pic_cnt_present_flag
  return w.finish(0x68);
}

void append_parameter_set(Bytes& out, const Bytes& ps) {
  out.push_back(static_cast<uint8_t>(ps.size() >> 8));
  out.push_back(static_cast<uint8_t>(ps.size() & 0xff));
  out.insert(out.end(), ps.begin(), ps.end());
}

// `avcC` extradata with NAL unit lengths of 4 bytes. The profile and level
// bytes of the record are not used.
Bytes make_avcc(const Bytes& sps, const Bytes& pps, uint8_t num_sps = 1) {
  Bytes ret{1, 100, 0, 40, 0xFF, static_cast<uint8_t>(0xE0 | num_sps)};
  for (uint8_t i = 0; i < num_sps; ++i) {
    append_parameter_set(ret, sps);
  }
  ret.push_back(1);
  append_parameter_set(ret, pps);
  return ret;
}

Bytes make_avcc(const SpsFields& f) {
  return make_avcc(make_sps(f), make_pps());
}

struct CodecParametersDeleter {
  void operator()(AVCodecParameters* p) const {
    avcodec_parameters_free(&p);
  }
};
using CodecParametersPtr =
    std::unique_ptr<AVCodecParameters, CodecParametersDeleter>;

CodecParametersPtr make_codecpar(const Bytes& extradata) {
  CodecParametersPtr ret{avcodec_parameters_alloc()};
  ret->codec_type = AVMEDIA_TYPE_VIDEO;
  ret->codec_id = AV_CODEC_ID_H264;
  if (!extradata.empty()) {
    ret->extradata = static_cast<uint8_t*>(
        av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    std::memcpy(ret->extradata, extradata.data(), extradata.size());
    ret->extradata_size = static_cast<int>(extradata.size());
  }
  return ret;
}

std::optional<H264StreamParameters> parse(const Bytes& extradata) {
  return parse_h264_stream_parameters(make_codecpar(extradata).get());
}

auto as_tuple(const H264StreamParameters& p) {
  return std::make_tuple(
      p.format,
      p.width,
      p.height,
      p.sample_aspect_ratio.num,
      p.sample_aspect_ratio.den,
      p.field_order,
      p.color_range,
      p.color_primaries,
      p.color_trc,
      p.color_space,
      p.chroma_location,
      p.profile,
      p.level,
      p.bits_per_raw_sample,
      p.video_delay,
      p.framerate.num,
      p.framerate.den);
}

////////////////////////////////////////////////////////////////////////////////
// SPS and PPS parser
////////////////////////////////////////////////////////////////////////////////

TEST(H264ParserTest, ParsesTheDefaultStream) {
  H264StreamParameters expected;
  expected.format = AV_PIX_FMT_YUVJ420P;
  expected.width = 1920;
  expected.height = 1080;
  expected.sample_aspect_ratio = {1, 1};
  expected.field_order = AV_FIELD_PROGRESSIVE;
  expected.color_range = AVCOL_RANGE_JPEG;
  expected.chroma_location = AVCHROMA_LOC_LEFT;
  expected.profile = 100;
  expected.level = 40;
  expected.bits_per_raw_sample = 8;
  expected.video_delay = 2;
  expected.framerate = {30, 1};

  const auto got = parse(make_avcc(SpsFields{}));

  ASSERT_TRUE(got.has_value());
  EXPECT_EQ(as_tuple(*got), as_tuple(expected));
}

TEST(H264ParserTest, ParsesTenBit422) {
  const auto got = parse(make_avcc(
      SpsFields{
          .profile_idc = 122,
          .chroma_format_idc = 2,
          .bit_depth_luma_minus8 = 2,
          .bit_depth_chroma_minus8 = 2,
          .video_signal_type = false}));

  ASSERT_TRUE(got.has_value());
  EXPECT_EQ(got->format, AV_PIX_FMT_YUV422P10);
  EXPECT_EQ(got->bits_per_raw_sample, 10);
  EXPECT_EQ(got->color_range, AVCOL_RANGE_UNSPECIFIED);
}

TEST(H264ParserTest, RejectsTruncatedExtradata) {
  const auto avcc = make_avcc(SpsFields{});
  ASSERT_TRUE(parse(avcc).has_value());

  for (size_t size = 0; size < avcc.size(); ++size) {
    EXPECT_FALSE(parse(Bytes(avcc.begin(), avcc.begin() + size)).has_value())
        << size;
  }
}

TEST(H264ParserTest, RejectsTruncatedSps) {
  const auto sps = make_sps(SpsFields{});

  for (size_t size = 2; size < sps.size(); ++size) {
    const Bytes truncated(sps.begin(), sps.begin() + size);
    EXPECT_FALSE(parse(make_avcc(truncated, make_pps())).has_value()) << size;
  }
}

TEST(H264ParserTest, RejectsWrongNalUnitTypes) {
  const auto sps = make_sps(SpsFields{});
  const auto pps = make_pps();
  auto forbidden_bit = sps;
  forbidden_bit[0] |= 0x80;

  EXPECT_FALSE(parse(make_avcc(pps, sps)).has_value());
  EXPECT_FALSE(parse(make_avcc(sps, sps)).has_value());
  EXPECT_FALSE(parse(make_avcc(forbidden_bit, pps)).has_value());
}

TEST(H264ParserTest, RejectsOutOfRangeValues) {
  const std::vector<std::pair<std::string, std::function<void(SpsFields&)>>>
      cases = {
          {"sps_id", [](auto& f) { f.sps_id = 32; }},
          {"chroma_format_idc", [](auto& f) { f.chroma_format_idc = 4; }},
          {"huge chroma_format_idc",
           [](auto& f) { f.chroma_format_idc = kHuge; }},
          {"huge bit depth",
           [](auto& f) {
             f.bit_depth_luma_minus8 = kHuge;
             f.bit_depth_chroma_minus8 = kHuge;
           }},
          {"different bit depths",
           [](auto& f) { f.bit_depth_chroma_minus8 = 2; }},
          {"log2_max_frame_num",
           [](auto& f) { f.log2_max_frame_num_minus4 = 13; }},
          {"poc_type", [](auto& f) { f.poc_type = 3; }},
          {"poc cycle",
           [](auto& f) {
             f.poc_type = 1;
             f.poc_cycle_length = 256;
           }},
          {"max_num_ref_frames", [](auto& f) { f.max_num_ref_frames = 17; }},
          {"huge width", [](auto& f) { f.mb_width_minus1 = kHuge; }},
          {"huge interlaced height",
           [](auto& f) {
             f.map_units_height_minus1 = 0x7FFFFFFF;
             f.frame_mbs_only = false;
           }},
          {"huge crop",
           [](auto& f) {
             f.crop_left = kHuge;
             f.crop_right = kHuge;
           }},
          {"crop larger than the frame", [](auto& f) { f.crop_bottom = 544; }},
          {"aspect_ratio_idc", [](auto& f) { f.aspect_ratio_idc = 100; }},
          {"cpb count",
           [](auto& f) {
             f.nal_hrd = true;
             f.cpb_count_minus1 = 32;
           }},
          {"num_reorder_frames", [](auto& f) { f.num_reorder_frames = 17; }},
          {"huge num_reorder_frames",
           [](auto& f) { f.num_reorder_frames = kHuge; }},
          {"no VUI", [](auto& f) { f.vui = false; }},
          {"no bitstream restriction",
           [](auto& f) { f.bitstream_restriction = false; }},
          {"monochrome", [](auto& f) { f.chroma_format_idc = 0; }},
          {"12-bit",
           [](auto& f) {
             f.profile_idc = 122;
             f.bit_depth_luma_minus8 = 4;
             f.bit_depth_chroma_minus8 = 4;
           }},
          {"ambiguous profile", [](auto& f) { f.profile_idc = 139; }},
      };
  ASSERT_TRUE(parse(make_avcc(SpsFields{})).has_value());

  for (const auto& [name, modify] : cases) {
    SpsFields f;
    modify(f);
    EXPECT_FALSE(parse(make_avcc(f)).has_value()) << name;
  }
}

TEST(H264ParserTest, RejectsAPpsOfAnotherSps) {
  EXPECT_FALSE(
      parse(make_avcc(make_sps(SpsFields{}), make_pps(1))).has_value());
}

TEST(H264ParserTest, RejectsMoreThanOneSps) {
  EXPECT_FALSE(
      parse(make_avcc(make_sps(SpsFields{}), make_pps(), 2)).has_value());
}

TEST(H264ParserTest, RejectsOtherCodecs) {
  auto codecpar = make_codecpar(make_avcc(SpsFields{}));
  codecpar->codec_id = AV_CODEC_ID_HEVC;

  EXPECT_FALSE(parse_h264_stream_parameters(codecpar.get()).has_value());
}

// Corrupted bytes must give a rejection or sane values, never a crash or an
// out-of-bounds read (the address sanitizer builds check the reads).
TEST(H264ParserTest, SurvivesCorruptedExtradata) {
  const auto avcc = make_avcc(SpsFields{});
  uint32_t state = 12345;
  const auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };

  constexpr int kNumRecords = 20000;
  int num_parsed = 0;
  for (int i = 0; i < kNumRecords; ++i) {
    auto corrupted = avcc;
    const auto num_changes = 1 + next() % 4;
    for (uint32_t j = 0; j < num_changes; ++j) {
      corrupted[next() % corrupted.size()] = static_cast<uint8_t>(next());
    }
    if (const auto got = parse(corrupted)) {
      ++num_parsed;
      EXPECT_GT(got->width, 0);
      EXPECT_LE(got->width, 16384);
      EXPECT_GT(got->height, 0);
      EXPECT_LE(got->height, 16384);
      EXPECT_NE(got->format, AV_PIX_FMT_NONE);
    }
  }
  // Some records parse and some do not, so the values of parsed records are
  // checked.
  EXPECT_GT(num_parsed, 0);
  EXPECT_LT(num_parsed, kNumRecords);
}

////////////////////////////////////////////////////////////////////////////////
// First sample check
////////////////////////////////////////////////////////////////////////////////

void append_nal(Bytes& out, const Bytes& nal) {
  const auto size = static_cast<uint32_t>(nal.size());
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.push_back(static_cast<uint8_t>(size >> shift));
  }
  out.insert(out.end(), nal.begin(), nal.end());
}

Bytes make_sample(const std::vector<Bytes>& nals) {
  Bytes ret;
  for (const auto& nal : nals) {
    append_nal(ret, nal);
  }
  return ret;
}

// An SEI NAL unit with one message.
Bytes make_sei(uint8_t payload_type, const Bytes& payload) {
  Bytes ret{0x06, payload_type, static_cast<uint8_t>(payload.size())};
  ret.insert(ret.end(), payload.begin(), payload.end());
  ret.push_back(0x80);
  return ret;
}

const Bytes kIdrSlice{0x65, 0x88, 0x84, 0x00, 0x21};
const Bytes kAccessUnitDelimiter{0x09, 0xF0};
// User data unregistered, as encoders write their settings.
const Bytes kUserDataSei = make_sei(5, Bytes(20, 0x41));
// Alternative transfer characteristics: 18 (ARIB STD-B67).
const Bytes kAlternativeTransferSei = make_sei(147, {18});

class FirstSampleTest : public ::testing::Test {
 protected:
  Bytes sps = make_sps(SpsFields{});
  Bytes pps = make_pps();
  CodecParametersPtr codecpar = make_codecpar(make_avcc(sps, pps));

  bool check(const Bytes& head) {
    return is_first_sample_consistent(head, codecpar.get());
  }
};

TEST_F(FirstSampleTest, AcceptsCopiesOfTheParameterSets) {
  EXPECT_TRUE(check(make_sample({kIdrSlice})));
  EXPECT_TRUE(check(make_sample({sps, pps, kIdrSlice})));
  EXPECT_TRUE(check(
      make_sample({kAccessUnitDelimiter, sps, pps, kUserDataSei, kIdrSlice})));
}

TEST_F(FirstSampleTest, RejectsAnotherSps) {
  SpsFields f;
  f.level_idc = 41;

  EXPECT_FALSE(check(make_sample({make_sps(f), pps, kIdrSlice})));
}

TEST_F(FirstSampleTest, RejectsAnotherPps) {
  auto other = pps;
  other.back() ^= 0x40;

  EXPECT_FALSE(check(make_sample({sps, other, kIdrSlice})));
}

TEST_F(FirstSampleTest, RejectsAnAlternativeTransferSei) {
  EXPECT_FALSE(check(make_sample({kAlternativeTransferSei, kIdrSlice})));
}

TEST_F(FirstSampleTest, RejectsMalformedSei) {
  // The payload size is larger than the NAL unit.
  const Bytes too_long{0x06, 0x05, 0x40, 0x41, 0x80};
  // No RBSP trailing bits.
  const Bytes unterminated{0x06, 0x05, 0x01, 0x41};

  EXPECT_FALSE(check(make_sample({too_long, kIdrSlice})));
  EXPECT_FALSE(check(make_sample({unterminated, kIdrSlice})));
}

TEST_F(FirstSampleTest, RejectsMalformedNalUnits) {
  auto forbidden_bit = kIdrSlice;
  forbidden_bit[0] |= 0x80;
  auto too_long = make_sample({sps, kIdrSlice});
  too_long[3] = 0xFF;

  EXPECT_FALSE(check(make_sample({{}, kIdrSlice})));
  EXPECT_FALSE(check(make_sample({forbidden_bit})));
  EXPECT_FALSE(check(too_long));
  EXPECT_FALSE(check(Bytes{0, 0, 0}));
  EXPECT_FALSE(check(Bytes{}));
}

TEST_F(FirstSampleTest, RejectsHeadsWithoutASlice) {
  const auto sample = make_sample({sps, pps, kIdrSlice});

  for (size_t size = 0; size < 4 + sps.size() + 4 + pps.size() + 4; ++size) {
    EXPECT_FALSE(check(Bytes(sample.begin(), sample.begin() + size))) << size;
  }
}

TEST_F(FirstSampleTest, RejectsOtherNalUnitTypes) {
  // A prefix NAL unit of scalable video coding.
  const Bytes prefix{0x0E, 0x80, 0x00, 0x00};

  EXPECT_FALSE(check(make_sample({prefix, kIdrSlice})));
}

////////////////////////////////////////////////////////////////////////////////
// MP4 inputs
////////////////////////////////////////////////////////////////////////////////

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

FormatContextPtr open_input(const std::string& filename) {
  return open_path(test::getTestDataPath(filename));
}

// The codec parameters that the probe can change, and the guessed frame rate.
auto get_stream_info(AVFormatContext* fmt_ctx, int index) {
  auto* st = fmt_ctx->streams[index];
  const auto* p = st->codecpar;
  const auto fr = av_guess_frame_rate(fmt_ctx, st, nullptr);
  return std::make_tuple(
      p->format,
      p->width,
      p->height,
      p->sample_aspect_ratio.num,
      p->sample_aspect_ratio.den,
      p->field_order,
      p->color_range,
      p->color_primaries,
      p->color_trc,
      p->color_space,
      p->chroma_location,
      p->profile,
      p->level,
      p->bits_per_raw_sample,
      p->video_delay,
      fr.num,
      fr.den);
}

// pts, dts, duration, flags and size of each packet of the stream.
std::vector<std::tuple<int64_t, int64_t, int64_t, int, int>> read_packets(
    AVFormatContext* fmt_ctx,
    int index) {
  std::vector<std::tuple<int64_t, int64_t, int64_t, int, int>> ret;
  AVPacket* pkt = av_packet_alloc();
  while (av_read_frame(fmt_ctx, pkt) >= 0) {
    if (pkt->stream_index == index) {
      ret.emplace_back(
          pkt->pts, pkt->dts, pkt->duration, pkt->flags, pkt->size);
    }
    av_packet_unref(pkt);
  }
  av_packet_free(&pkt);
  return ret;
}

// Opens `path` twice, runs the probe on one and fills the other without it,
// and checks that both give the same stream information and packets.
void expect_same_as_probe(const std::string& path) {
  auto probed = open_path(path);
  auto filled = open_path(path);
  ASSERT_TRUE(probed && filled);
  ASSERT_GE(avformat_find_stream_info(probed.get(), nullptr), 0);
  const int index =
      av_find_best_stream(probed.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);

  ASSERT_EQ(fill_stream_info_without_decoding(filled.get()), index);
  EXPECT_EQ(
      get_stream_info(filled.get(), index),
      get_stream_info(probed.get(), index));
  EXPECT_EQ(
      read_packets(filled.get(), index), read_packets(probed.get(), index));
}

// The SPS and the PPS of the `avcC` extradata of the video stream.
std::pair<Bytes, Bytes> get_parameter_sets(const AVCodecParameters* par) {
  const uint8_t* d = par->extradata;
  size_t offset = 6;
  const auto read = [&]() {
    const size_t size = (size_t{d[offset]} << 8) | d[offset + 1];
    Bytes ret(d + offset + 2, d + offset + 2 + size);
    offset += 2 + size;
    return ret;
  };
  auto sps = read();
  ++offset; // the number of PPS
  auto pps = read();
  return {std::move(sps), std::move(pps)};
}

// Copies the video stream of `src` to an MP4 file, with `prefix` (whole NAL
// units, each with a 4-byte length) at the start of the first packet.
// Returns the path of the file.
std::string remux_with_prefix(
    const std::string& src,
    const std::string& name,
    const std::function<Bytes(const AVCodecParameters*)>& make_prefix) {
  const auto dst = ::testing::TempDir() + name + ".mp4";
  auto in = open_input(src);
  EXPECT_TRUE(in);
  EXPECT_GE(avformat_find_stream_info(in.get(), nullptr), 0);
  const int index =
      av_find_best_stream(in.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  const AVStream* ist = in->streams[index];
  // The prefix uses 4-byte lengths.
  EXPECT_EQ(ist->codecpar->extradata[4] & 0x03, 3);
  const auto prefix = make_prefix(ist->codecpar);

  AVFormatContext* out = nullptr;
  EXPECT_GE(
      avformat_alloc_output_context2(&out, nullptr, "mp4", dst.c_str()), 0);
  AVStream* ost = avformat_new_stream(out, nullptr);
  EXPECT_GE(avcodec_parameters_copy(ost->codecpar, ist->codecpar), 0);
  ost->codecpar->codec_tag = 0;
  ost->time_base = ist->time_base;
  EXPECT_GE(avio_open(&out->pb, dst.c_str(), AVIO_FLAG_WRITE), 0);
  EXPECT_GE(avformat_write_header(out, nullptr), 0);

  AVPacket* pkt = av_packet_alloc();
  AVPacket* first = av_packet_alloc();
  bool is_first = true;
  while (av_read_frame(in.get(), pkt) >= 0) {
    if (pkt->stream_index == index) {
      if (is_first) {
        is_first = false;
        EXPECT_GE(
            av_new_packet(first, static_cast<int>(prefix.size()) + pkt->size),
            0);
        std::memcpy(first->data, prefix.data(), prefix.size());
        std::memcpy(first->data + prefix.size(), pkt->data, pkt->size);
        av_packet_copy_props(first, pkt);
        av_packet_unref(pkt);
        av_packet_move_ref(pkt, first);
      }
      pkt->stream_index = 0;
      av_packet_rescale_ts(pkt, ist->time_base, ost->time_base);
      EXPECT_GE(av_interleaved_write_frame(out, pkt), 0);
    }
    av_packet_unref(pkt);
  }
  av_packet_free(&first);
  av_packet_free(&pkt);
  EXPECT_GE(av_write_trailer(out), 0);
  avio_closep(&out->pb);
  avformat_free_context(out);
  return dst;
}

TEST(StreamInfoTest, H264MP4MatchesProbe) {
  expect_same_as_probe(test::getTestDataPath("test_video.mp4"));
}

TEST(StreamInfoTest, CopiesOfTheParameterSetsInTheFirstSampleMatchProbe) {
  const auto path = remux_with_prefix(
      "test_video.mp4", "in_band_copy", [](const AVCodecParameters* par) {
        const auto [sps, pps] = get_parameter_sets(par);
        return make_sample({sps, pps});
      });

  expect_same_as_probe(path);
}

// The decoder uses the SPS of the first sample, so the probe reports its
// values. Without the probe, the stream must not be filled from the `avcC`.
TEST(StreamInfoTest, AnotherSpsInTheFirstSampleNeedsProbe) {
  int patched_level = 0;
  const auto path = remux_with_prefix(
      "test_video.mp4", "in_band_sps", [&](const AVCodecParameters* par) {
        auto [sps, pps] = get_parameter_sets(par);
        // level_idc
        sps[3] = static_cast<uint8_t>(sps[3] + 1);
        patched_level = sps[3];
        return make_sample({sps, pps});
      });
  auto probed = open_path(path);
  auto filled = open_path(path);
  ASSERT_TRUE(probed && filled);
  ASSERT_GE(avformat_find_stream_info(probed.get(), nullptr), 0);

  EXPECT_EQ(probed->streams[0]->codecpar->level, patched_level);
  EXPECT_EQ(fill_stream_info_without_decoding(filled.get()), -1);
}

TEST(StreamInfoTest, AlternativeTransferSeiNeedsProbe) {
  const auto path = remux_with_prefix(
      "test_video.mp4", "alternative_transfer", [](const AVCodecParameters*) {
        return make_sample({kAlternativeTransferSei});
      });
  auto probed = open_path(path);
  auto filled = open_path(path);
  ASSERT_TRUE(probed && filled);
  ASSERT_GE(avformat_find_stream_info(probed.get(), nullptr), 0);

  EXPECT_EQ(probed->streams[0]->codecpar->color_trc, AVCOL_TRC_ARIB_STD_B67);
  EXPECT_EQ(fill_stream_info_without_decoding(filled.get()), -1);
}

TEST(StreamInfoTest, H264MP4WithoutSpsIsNotParsed) {
  auto fmt_ctx = open_input("test_video.mp4");
  ASSERT_TRUE(fmt_ctx);
  const auto* codecpar = fmt_ctx->streams[0]->codecpar;
  ASSERT_TRUE(parse_h264_stream_parameters(codecpar).has_value());

  auto no_extradata = make_codecpar({});
  EXPECT_FALSE(parse_h264_stream_parameters(no_extradata.get()).has_value());
}

TEST(StreamInfoTest, OtherInputsNeedProbe) {
  for (const auto* filename : {"test_audio.aac", "test_image.jpg"}) {
    auto fmt_ctx = open_input(filename);
    ASSERT_TRUE(fmt_ctx) << filename;
    EXPECT_EQ(fill_stream_info_without_decoding(fmt_ctx.get()), -1) << filename;
  }
}

// Writes the video of `src` and a subtitle stream with one cue into an MP4
// file. The filled video stream is then not the only stream.
std::string remux_with_subtitle(
    const std::string& src,
    const std::string& name) {
  const auto dst = ::testing::TempDir() + name + ".mp4";
  auto in = open_path(src);
  EXPECT_TRUE(in);
  const int index =
      av_find_best_stream(in.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  const AVStream* ist = in->streams[index];

  AVFormatContext* out = nullptr;
  EXPECT_GE(
      avformat_alloc_output_context2(&out, nullptr, "mp4", dst.c_str()), 0);
  AVStream* video = avformat_new_stream(out, nullptr);
  EXPECT_GE(avcodec_parameters_copy(video->codecpar, ist->codecpar), 0);
  video->codecpar->codec_tag = 0;
  video->time_base = ist->time_base;
  AVStream* text = avformat_new_stream(out, nullptr);
  text->codecpar->codec_type = AVMEDIA_TYPE_SUBTITLE;
  text->codecpar->codec_id = AV_CODEC_ID_MOV_TEXT;
  text->time_base = {1, 1000};
  EXPECT_GE(avio_open(&out->pb, dst.c_str(), AVIO_FLAG_WRITE), 0);
  EXPECT_GE(avformat_write_header(out, nullptr), 0);

  AVPacket* pkt = av_packet_alloc();
  // A mov_text sample: a 16-bit length, then the text.
  EXPECT_GE(av_new_packet(pkt, 3), 0);
  const uint8_t cue[] = {0, 1, 'a'};
  std::memcpy(pkt->data, cue, sizeof(cue));
  pkt->pts = pkt->dts = 0;
  pkt->duration = 1000;
  pkt->stream_index = 1;
  EXPECT_GE(av_interleaved_write_frame(out, pkt), 0);
  while (av_read_frame(in.get(), pkt) >= 0) {
    if (pkt->stream_index == index) {
      pkt->stream_index = 0;
      av_packet_rescale_ts(pkt, ist->time_base, video->time_base);
      EXPECT_GE(av_interleaved_write_frame(out, pkt), 0);
    }
    av_packet_unref(pkt);
  }
  av_packet_free(&pkt);
  EXPECT_GE(av_write_trailer(out), 0);
  avio_closep(&out->pb);
  avformat_free_context(out);
  return dst;
}

// The filled stream is the only stream, so it has the information of all the
// streams: a request for audio does not run the probe. It fails with the
// error that the search for an audio stream gives after the probe.
TEST(StreamInfoTest, RequestForAudioOfOneVideoStreamDoesNotProbe) {
  const auto path = test::getTestDataPath("test_video.mp4");
  int num_probes = 0;
  DemuxerImpl demuxer{
      SourceAdaptor{}.get_interface(path, DemuxConfig{}),
      [&](AVFormatContext*) { ++num_probes; }};
  if (num_probes > 0) {
    GTEST_SKIP() << "The probe ran at the opening (SPDL_SKIP_H264_PROBE=0).";
  }
  const auto expected = "No audio stream was found in " + path + ".";
  try {
    demuxer.get_default_stream_index(MediaType::Audio);
    ADD_FAILURE() << "No error.";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string_view{e.what()}.find(expected), std::string::npos)
        << e.what();
  }
  EXPECT_EQ(num_probes, 0);
}

TEST(StreamInfoTest, FailedProbeAfterOpeningRunsAgain) {
  int num_probes = 0;
  bool fail = false;
  const auto probe = [&](AVFormatContext*) {
    ++num_probes;
    if (fail) {
      throw std::runtime_error("Injected probe failure.");
    }
  };
  DemuxerImpl demuxer{
      SourceAdaptor{}.get_interface(
          remux_with_subtitle(
              test::getTestDataPath("test_video.mp4"), "with_subtitle"),
          DemuxConfig{}),
      probe};
  if (num_probes > 0) {
    GTEST_SKIP() << "The probe ran at the opening (SPDL_SKIP_H264_PROBE=0).";
  }

  // A request for audio needs the probe. Each failed probe must leave the
  // codec parameters unfound, so that the next request runs it again.
  fail = true;
  for (int i = 1; i <= 2; ++i) {
    EXPECT_THROW(
        demuxer.get_default_stream_index(MediaType::Audio), std::runtime_error);
    EXPECT_EQ(num_probes, i);
  }
}

////////////////////////////////////////////////////////////////////////////////
// JPEG
////////////////////////////////////////////////////////////////////////////////

// A JPEG segment: the marker, the length and the payload.
Bytes segment(uint8_t marker, const Bytes& payload) {
  const size_t length = payload.size() + 2;
  Bytes ret{
      0xFF,
      marker,
      static_cast<uint8_t>(length >> 8),
      static_cast<uint8_t>(length & 0xFF)};
  ret.insert(ret.end(), payload.begin(), payload.end());
  return ret;
}

Bytes text(std::string_view s, bool nul = true) {
  Bytes ret(s.begin(), s.end());
  if (nul) {
    ret.push_back(0);
  }
  return ret;
}

// A JFIF segment with the pixel density `x`:`y`.
Bytes jfif(int x, int y) {
  auto payload = text("JFIF");
  const Bytes rest{
      1,
      2,
      0,
      static_cast<uint8_t>(x >> 8),
      static_cast<uint8_t>(x & 0xFF),
      static_cast<uint8_t>(y >> 8),
      static_cast<uint8_t>(y & 0xFF),
      0,
      0};
  payload.insert(payload.end(), rest.begin(), rest.end());
  return segment(0xE0, payload);
}

// A frame header of three components (IDs 1, 2, 3) of 96x64 8-bit samples,
// with the luma sampling factors `luma`.
Bytes sof(uint8_t marker = 0xC0, uint8_t luma = 0x22, uint8_t bits = 8) {
  return segment(
      marker, {bits, 0, 64, 0, 96, 3, 1, luma, 0, 2, 0x11, 1, 3, 0x11, 1});
}

// The start of an image: SOI, then `segments`.
Bytes image(const std::vector<Bytes>& segments) {
  Bytes ret{0xFF, 0xD8};
  for (const auto& s : segments) {
    ret.insert(ret.end(), s.begin(), s.end());
  }
  return ret;
}

JpegHeaderStatus parse(const Bytes& data, JpegStreamParameters& p) {
  return parse_jpeg_stream_parameters(data, p);
}

TEST(JpegParserTest, ParsesTheFrameHeader) {
  const Bytes tables = segment(0xDB, Bytes(65, 1));
  const std::tuple<uint8_t, uint8_t, AVPixelFormat> cases[] = {
      {0xC0, 0x22, AV_PIX_FMT_YUVJ420P},
      {0xC1, 0x21, AV_PIX_FMT_YUVJ422P},
      {0xC2, 0x11, AV_PIX_FMT_YUVJ444P}};
  for (const auto& [marker, luma, format] : cases) {
    JpegStreamParameters p;
    ASSERT_EQ(
        parse(image({jfif(1, 1), tables, sof(marker, luma)}), p),
        JpegHeaderStatus::Found);
    EXPECT_EQ(p.format, format);
    EXPECT_EQ(p.width, 96);
    EXPECT_EQ(p.height, 64);
    EXPECT_EQ(p.profile, marker);
    EXPECT_EQ(av_cmp_q(p.sample_aspect_ratio, AVRational{1, 1}), 0);
  }
}

TEST(JpegParserTest, TakesTheJfifDensityAsTheAspectRatio) {
  JpegStreamParameters p;
  ASSERT_EQ(parse(image({jfif(72, 96), sof()}), p), JpegHeaderStatus::Found);
  EXPECT_EQ(p.sample_aspect_ratio.num, 72);
  EXPECT_EQ(p.sample_aspect_ratio.den, 96);
  ASSERT_EQ(parse(image({jfif(0, 1), sof()}), p), JpegHeaderStatus::Found);
  EXPECT_EQ(p.sample_aspect_ratio.num, 0);
  EXPECT_EQ(p.sample_aspect_ratio.den, 1);
  ASSERT_EQ(parse(image({sof()}), p), JpegHeaderStatus::Found);
  EXPECT_EQ(p.sample_aspect_ratio.num, 0);
}

TEST(JpegParserTest, AcceptsMetadataSegmentsAndComments) {
  JpegStreamParameters p;
  EXPECT_EQ(
      parse(
          image(
              {segment(0xE1, text("Exif")),
               segment(0xE1, text("http://ns.adobe.com/xap/1.0/")),
               segment(0xE2, text("ICC_PROFILE")),
               segment(0xFE, text("Lavc61.19.100", false)),
               segment(0xC4, Bytes(29, 0)),
               segment(0xDD, {0, 4}),
               // Fill bytes before a marker.
               Bytes{0xFF, 0xFF},
               sof()}),
          p),
      JpegHeaderStatus::Found);
}

TEST(JpegParserTest, RejectsWhatTheDecoderInterprets) {
  const std::vector<std::pair<std::string, Bytes>> cases = {
      {"12-bit", sof(0xC0, 0x22, 12)},
      {"lossless", sof(0xC3)},
      {"arithmetic", sof(0xC9)},
      {"4:1:1", sof(0xC0, 0x41)},
      {"gray", segment(0xC0, {8, 0, 64, 0, 96, 1, 1, 0x11, 0})},
      {"RGB IDs",
       segment(
           0xC0,
           {8, 0, 64, 0, 96, 3, 'R', 0x11, 0, 'G', 0x11, 0, 'B', 0x11, 0})},
      {"chroma 2x1",
       segment(0xC0, {8, 0, 64, 0, 96, 3, 1, 0x22, 0, 2, 0x21, 1, 3, 0x11, 1})},
      {"zero height",
       segment(0xC0, {8, 0, 0, 0, 96, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1})},
      {"Adobe", segment(0xEE, text("Adobe", false))},
      {"AVI1", segment(0xE0, text("AVI1"))},
      {"short JFIF", segment(0xE0, text("JFIF"))},
      {"MPF", segment(0xE2, text("MPF"))},
      {"ITU601 comment", segment(0xFE, text("CS=ITU601", false))},
      {"scan before the frame", segment(0xDA, {1, 1, 0, 0, 63, 0})},
      {"short segment", Bytes{0xFF, 0xDB, 0, 1}},
  };
  for (const auto& [name, s] : cases) {
    SCOPED_TRACE(name);
    JpegStreamParameters p;
    EXPECT_EQ(
        parse(image({jfif(1, 1), s, sof()}), p), JpegHeaderStatus::Ineligible);
  }
  JpegStreamParameters p;
  EXPECT_EQ(parse(Bytes{0x89, 'P', 'N', 'G'}, p), JpegHeaderStatus::Ineligible);
}

TEST(JpegParserTest, ReportsTruncatedData) {
  const auto data = image({jfif(1, 1), segment(0xDB, Bytes(65, 1)), sof()});
  for (size_t size = 0; size < data.size(); ++size) {
    SCOPED_TRACE(size);
    JpegStreamParameters p;
    EXPECT_EQ(
        parse(Bytes(data.begin(), data.begin() + size), p),
        JpegHeaderStatus::Truncated);
  }
}

// A complete image: the header, a scan with stuffed bytes and a restart
// marker in its entropy-coded data, and the EOI.
Bytes complete_image() {
  auto ret = image(
      {jfif(1, 1),
       segment(0xDB, Bytes(65, 1)),
       sof(),
       segment(0xDA, {1, 1, 0, 0, 63, 0})});
  const Bytes entropy{0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD0, 0x56, 0xFF, 0xD9};
  ret.insert(ret.end(), entropy.begin(), entropy.end());
  return ret;
}

TEST(SingleJpegTest, AcceptsOneCompleteImage) {
  EXPECT_TRUE(is_single_jpeg(complete_image()));
  // A progressive image: several scans, with tables between them.
  auto progressive = complete_image();
  progressive.resize(progressive.size() - 2);
  for (const auto& s :
       {segment(0xC4, Bytes(29, 0)), segment(0xDA, {1, 1, 0, 0, 63, 0})}) {
    progressive.insert(progressive.end(), s.begin(), s.end());
  }
  const Bytes tail{0x78, 0xFF, 0x00, 0xFF, 0xD9};
  progressive.insert(progressive.end(), tail.begin(), tail.end());
  EXPECT_TRUE(is_single_jpeg(progressive));
}

TEST(SingleJpegTest, RejectsOtherData) {
  const auto one = complete_image();
  auto two = one;
  two.insert(two.end(), one.begin(), one.end());
  auto trailing = one;
  trailing.push_back(0);
  const Bytes truncated(one.begin(), one.end() - 2);
  // An EOI inside the entropy-coded data, before the end.
  auto early_eoi = one;
  early_eoi.insert(early_eoi.end() - 2, {0xFF, 0xD9, 0x00, 0xFF});
  // Another SOI inside the entropy-coded data.
  auto inner_soi = one;
  inner_soi.insert(inner_soi.end() - 2, {0xFF, 0xD8});
  const std::vector<std::pair<std::string, Bytes>> cases = {
      {"two images", two},
      {"data after the EOI", trailing},
      {"no EOI", truncated},
      {"early EOI", early_eoi},
      {"inner SOI", inner_soi},
      {"PNG", Bytes{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A}},
      {"empty", Bytes{}},
  };
  for (const auto& [name, data] : cases) {
    SCOPED_TRACE(name);
    EXPECT_FALSE(is_single_jpeg(data));
  }
}

TEST(SingleJpegTest, ChoosesTheInputFormatOfFFmpeg) {
  const auto data = complete_image();
  EXPECT_EQ(get_jpeg_input_format(data), "jpeg_pipe");
  auto two = data;
  two.insert(two.end(), data.begin(), data.end());
  EXPECT_EQ(get_jpeg_input_format(two), std::nullopt);

  const auto write = [](const std::string& name, const Bytes& content) {
    const auto path = ::testing::TempDir() + name;
    std::ofstream{path, std::ios::binary}.write(
        reinterpret_cast<const char*>(content.data()),
        static_cast<std::streamsize>(content.size()));
    return path;
  };
  // A `.jpg` or `.jpeg` file that starts with an SOI opens with `image2`, as
  // with the probe (also for several images), with the I/O context of the
  // file. The stream information then comes from the header.
  for (const auto& [name, content] : std::vector<std::pair<std::string, Bytes>>{
           {"a.JPG", data}, {"b.jpeg", two}}) {
    SCOPED_TRACE(name);
    auto fmt_ctx = open_jpeg_path(write(name, content));
    ASSERT_NE(fmt_ctx, nullptr);
    EXPECT_STREQ(fmt_ctx->iformat->name, "image2");
    ASSERT_NE(fmt_ctx->pb, nullptr);
    EXPECT_EQ(fmt_ctx->flags & AVFMT_FLAG_CUSTOM_IO, 0);
    EXPECT_EQ(fill_jpeg_stream_info(fmt_ctx.get()), 0);
    EXPECT_EQ(fmt_ctx->streams[0]->codecpar->width, 96);
    EXPECT_EQ(fmt_ctx->streams[0]->codecpar->height, 64);
  }
  // Other extensions, other content and missing files take the probe.
  EXPECT_EQ(open_jpeg_path(write("c.png", data)), nullptr);
  EXPECT_EQ(open_jpeg_path(write("d.jfif", data)), nullptr);
  EXPECT_EQ(
      open_jpeg_path(write("e.jpg", Bytes{0x89, 'P', 'N', 'G'})), nullptr);
  EXPECT_EQ(
      open_jpeg_path(write("f.jpg", Bytes{0xFF, 0xD8, 0xFF, 0xF7})), nullptr);
  EXPECT_EQ(open_jpeg_path("missing.jpg"), nullptr);
  EXPECT_EQ(open_jpeg_path(write("g%03d.jpg", data)), nullptr);
}

} // namespace
} // namespace spdl::core::detail
