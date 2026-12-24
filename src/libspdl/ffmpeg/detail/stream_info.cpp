/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/stream_info.h"

#include "libspdl/core/detail/env.h"
#include "libspdl/ffmpeg/detail/compat.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iterator>
#include <string_view>
#include <vector>

extern "C" {
#include <libavutil/imgutils.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
}

namespace spdl::core::detail {
namespace {

// NAL unit types (ITU-T H.264, Table 7-1).
constexpr int kNalSlice = 1;
constexpr int kNalIdrSlice = 5;
constexpr int kNalSei = 6;
constexpr int kNalSps = 7;
constexpr int kNalPps = 8;
constexpr int kNalAccessUnitDelimiter = 9;
constexpr int kNalFiller = 12;

// The SEI payload type of the alternative transfer characteristics message.
// The decoder uses it as the transfer characteristics of the stream.
constexpr uint32_t kSeiAlternativeTransfer = 147;

// The largest frame that the parser accepts, in macroblocks per side. Larger
// frames take the probe.
constexpr uint64_t kMaxMacroblocks = 1024;

// Removes the emulation prevention bytes of a NAL unit payload.
std::vector<uint8_t> unescape(std::span<const uint8_t> payload) {
  std::vector<uint8_t> ret;
  ret.reserve(payload.size());
  int zeros = 0;
  for (const auto b : payload) {
    if (zeros >= 2 && b == 3) {
      zeros = 0;
      continue;
    }
    zeros = b == 0 ? zeros + 1 : 0;
    ret.push_back(b);
  }
  return ret;
}

// Reads the payload (RBSP) of a NAL unit. The readable bits stop before the
// RBSP stop bit. A read past the end, or a value out of its allowed range,
// marks the reader as failed and returns 0, so the parser checks `failed`
// once per section instead of after each read.
class BitReader {
  std::vector<uint8_t> data_;
  size_t pos_ = 0;
  size_t end_ = 0;
  bool failed_ = false;

 public:
  explicit BitReader(std::span<const uint8_t> payload)
      : data_(unescape(payload)) {
    while (!data_.empty() && data_.back() == 0) {
      data_.pop_back();
    }
    if (!data_.empty()) {
      end_ = data_.size() * 8 -
          static_cast<size_t>(std::countr_zero(data_.back())) - 1;
    }
  }

  bool failed() const {
    return failed_;
  }

  size_t bits_left() const {
    return pos_ < end_ ? end_ - pos_ : 0;
  }

  uint32_t bit() {
    if (pos_ >= end_) {
      failed_ = true;
      return 0;
    }
    const uint32_t b = (data_[pos_ / 8] >> (7 - pos_ % 8)) & 1;
    ++pos_;
    return b;
  }

  bool flag() {
    return bit() != 0;
  }

  // Reads `n` bits (`n` <= 32).
  uint32_t bits(int n) {
    uint32_t v = 0;
    for (int i = 0; i < n; ++i) {
      v = (v << 1) | bit();
    }
    return v;
  }

  // Unsigned Exp-Golomb code, at most `max`.
  uint32_t ue(uint32_t max = UINT32_MAX - 1) {
    int zeros = 0;
    while (!bit()) {
      if (failed_ || ++zeros > 31) {
        failed_ = true;
        return 0;
      }
    }
    const uint32_t v = ((1u << zeros) - 1) + bits(zeros);
    if (failed_ || v > max) {
      failed_ = true;
      return 0;
    }
    return v;
  }

  // Signed Exp-Golomb code.
  int64_t se() {
    const int64_t k = ue();
    return (k & 1) ? (k + 1) / 2 : -(k / 2);
  }
};

// The SPS fields that set the codec parameters.
struct Sps {
  uint32_t id = 0;
  int profile_idc = 0;
  int constraint_flags = 0;
  int level_idc = 0;
  int chroma_format_idc = 1;
  int bit_depth = 8;
  int coded_width = 0;
  int coded_height = 0;
  int crop_left = 0;
  int crop_right = 0;
  int crop_top = 0;
  int crop_bottom = 0;
  AVRational sar = {0, 1};
  bool video_signal_type = false;
  bool full_range = false;
  bool colour_description = false;
  int colour_primaries = AVCOL_PRI_UNSPECIFIED;
  int transfer_characteristics = AVCOL_TRC_UNSPECIFIED;
  int matrix_coeffs = AVCOL_SPC_UNSPECIFIED;
  AVChromaLocation chroma_location = AVCHROMA_LOC_UNSPECIFIED;
  uint32_t num_units_in_tick = 0;
  uint32_t time_scale = 0;
  bool frame_mbs_only = true;
  // True if the top and bottom fields of a frame can have different picture
  // order counts.
  bool field_poc_offset = false;
  bool pic_struct_present = false;
  bool bitstream_restriction = false;
  int num_reorder_frames = 0;
};

bool has_chroma_format(int profile_idc) {
  switch (profile_idc) {
    case 100:
    case 110:
    case 122:
    case 244:
    case 44:
    case 83:
    case 86:
    case 118:
    case 128:
    case 138:
    case 144:
      return true;
    default:
      return false;
  }
}

// Profiles whose SPS has the chroma format fields in the standard, but which
// FFmpeg parses without them.
bool is_ambiguous_profile(int profile_idc) {
  return profile_idc == 134 || profile_idc == 135 || profile_idc == 139;
}

bool skip_scaling_list(BitReader& r, int size) {
  int last = 8;
  int next = 8;
  for (int i = 0; i < size && next != 0; ++i) {
    const auto delta = r.se();
    if (delta < -128 || delta > 127) {
      return false;
    }
    next = static_cast<int>((last + delta) & 0xff);
    last = next ? next : last;
  }
  return !r.failed();
}

bool skip_scaling_matrices(BitReader& r, int chroma_format_idc) {
  const int num_lists = chroma_format_idc == 3 ? 12 : 8;
  for (int i = 0; i < num_lists; ++i) {
    if (r.flag() && !skip_scaling_list(r, i < 6 ? 16 : 64)) {
      return false;
    }
  }
  return !r.failed();
}

bool skip_hrd_parameters(BitReader& r) {
  const auto cpb_count = r.ue(31) + 1;
  r.bits(8); // bit_rate_scale, cpb_size_scale
  for (uint32_t i = 0; i < cpb_count; ++i) {
    r.ue(); // bit_rate_value_minus1
    r.ue(); // cpb_size_value_minus1
    r.flag(); // cbr_flag
  }
  r.bits(20); // four delay and offset lengths
  return !r.failed();
}

// The sample aspect ratio (Table E-1). An unknown index is rejected.
std::optional<AVRational> get_sar(BitReader& r) {
  static constexpr AVRational kSars[] = {
      {0, 1},
      {1, 1},
      {12, 11},
      {10, 11},
      {16, 11},
      {40, 33},
      {24, 11},
      {20, 11},
      {32, 11},
      {80, 33},
      {18, 11},
      {15, 11},
      {64, 33},
      {160, 99},
      {4, 3},
      {3, 2},
      {2, 1},
  };
  constexpr uint32_t kExtendedSar = 255;
  const auto idc = r.bits(8);
  if (idc < std::size(kSars)) {
    return kSars[idc];
  }
  if (idc == kExtendedSar) {
    // A zero denominator is kept: `av_image_check_sar` rejects it later, as
    // in the decoder.
    const int num = static_cast<int>(r.bits(16));
    const int den = static_cast<int>(r.bits(16));
    return AVRational{num, den};
  }
  return std::nullopt;
}

// The decoder replaces invalid color values with "unspecified".
int valid_or(int value, const char* name, int unspecified) {
  return name ? value : unspecified;
}

void parse_video_signal_type(BitReader& r, Sps& sps) {
  sps.video_signal_type = r.flag();
  if (!sps.video_signal_type) {
    return;
  }
  r.bits(3); // video_format
  sps.full_range = r.flag();
  sps.colour_description = r.flag();
  if (sps.colour_description) {
    const auto pri = static_cast<int>(r.bits(8));
    const auto trc = static_cast<int>(r.bits(8));
    const auto space = static_cast<int>(r.bits(8));
    sps.colour_primaries = valid_or(
        pri,
        av_color_primaries_name(static_cast<AVColorPrimaries>(pri)),
        AVCOL_PRI_UNSPECIFIED);
    sps.transfer_characteristics = valid_or(
        trc,
        av_color_transfer_name(static_cast<AVColorTransferCharacteristic>(trc)),
        AVCOL_TRC_UNSPECIFIED);
    sps.matrix_coeffs = valid_or(
        space,
        av_color_space_name(static_cast<AVColorSpace>(space)),
        AVCOL_SPC_UNSPECIFIED);
  }
}

// The video usability information (Annex E). The value limits are those of
// the standard.
bool parse_vui(BitReader& r, Sps& sps) {
  if (r.flag()) {
    const auto sar = get_sar(r);
    if (!sar) {
      return false;
    }
    sps.sar = *sar;
  }
  if (r.flag()) { // overscan_info_present_flag
    r.flag();
  }
  parse_video_signal_type(r, sps);
  sps.chroma_location = AVCHROMA_LOC_LEFT;
  if (r.flag()) {
    const auto top = r.ue(5);
    r.ue(5); // chroma_sample_loc_type_bottom_field
    sps.chroma_location = static_cast<AVChromaLocation>(top + 1);
  }
  if (r.flag()) { // timing_info_present_flag
    sps.num_units_in_tick = r.bits(32);
    sps.time_scale = r.bits(32);
    r.flag(); // fixed_frame_rate_flag
  }
  const bool nal_hrd = r.flag();
  if (nal_hrd && !skip_hrd_parameters(r)) {
    return false;
  }
  const bool vcl_hrd = r.flag();
  if (vcl_hrd && !skip_hrd_parameters(r)) {
    return false;
  }
  if (nal_hrd || vcl_hrd) {
    r.flag(); // low_delay_hrd_flag
  }
  sps.pic_struct_present = r.flag();
  sps.bitstream_restriction = r.bits_left() > 0 && r.flag();
  if (sps.bitstream_restriction) {
    r.flag(); // motion_vectors_over_pic_boundaries_flag
    r.ue(16); // max_bytes_per_pic_denom
    r.ue(16); // max_bits_per_mb_denom
    r.ue(16); // log2_max_mv_length_horizontal
    r.ue(16); // log2_max_mv_length_vertical
    sps.num_reorder_frames = static_cast<int>(r.ue(16));
    r.ue(16); // max_dec_frame_buffering
  }
  return !r.failed();
}

bool parse_frame_size(BitReader& r, Sps& sps) {
  const uint64_t mb_width = uint64_t{r.ue()} + 1;
  const uint64_t map_units_height = uint64_t{r.ue()} + 1;
  sps.frame_mbs_only = r.flag();
  if (!sps.frame_mbs_only) {
    r.flag(); // mb_adaptive_frame_field_flag
  }
  const uint64_t mb_height = map_units_height * (sps.frame_mbs_only ? 1 : 2);
  if (r.failed() || mb_width > kMaxMacroblocks || mb_height > kMaxMacroblocks) {
    return false;
  }
  const uint64_t width = 16 * mb_width;
  const uint64_t height = 16 * mb_height;
  sps.coded_width = static_cast<int>(width);
  sps.coded_height = static_cast<int>(height);
  r.flag(); // direct_8x8_inference_flag
  if (r.flag()) { // frame_cropping_flag
    const uint64_t step_x =
        (sps.chroma_format_idc == 1 || sps.chroma_format_idc == 2) ? 2 : 1;
    const uint64_t step_y =
        (sps.frame_mbs_only ? 1 : 2) * (sps.chroma_format_idc == 1 ? 2 : 1);
    const uint64_t left = r.ue();
    const uint64_t right = r.ue();
    const uint64_t top = r.ue();
    const uint64_t bottom = r.ue();
    if (r.failed() || (left + right) * step_x >= width ||
        (top + bottom) * step_y >= height) {
      return false;
    }
    sps.crop_left = static_cast<int>(left * step_x);
    sps.crop_right = static_cast<int>(right * step_x);
    sps.crop_top = static_cast<int>(top * step_y);
    sps.crop_bottom = static_cast<int>(bottom * step_y);
  }
  return !r.failed();
}

bool parse_pic_order_count(BitReader& r, Sps& sps) {
  const auto poc_type = r.ue(2);
  if (poc_type == 0) {
    r.ue(12); // log2_max_pic_order_cnt_lsb_minus4
  } else if (poc_type == 1) {
    r.flag(); // delta_pic_order_always_zero_flag
    r.se(); // offset_for_non_ref_pic
    sps.field_poc_offset = r.se() != 0; // offset_for_top_to_bottom_field
    const auto cycle = r.ue(255);
    for (uint32_t i = 0; i < cycle; ++i) {
      r.se(); // offset_for_ref_frame
    }
  }
  return !r.failed();
}

bool parse_chroma_format(BitReader& r, Sps& sps) {
  sps.chroma_format_idc = static_cast<int>(r.ue(3));
  if (sps.chroma_format_idc == 3 && r.flag()) { // separate_colour_plane_flag
    return false;
  }
  const auto luma = r.ue(6); // bit_depth_luma_minus8
  const auto chroma = r.ue(6); // bit_depth_chroma_minus8
  if (r.failed() || luma != chroma) {
    return false;
  }
  sps.bit_depth = static_cast<int>(luma) + 8;
  r.flag(); // qpprime_y_zero_transform_bypass_flag
  if (r.flag() && !skip_scaling_matrices(r, sps.chroma_format_idc)) {
    return false;
  }
  return !r.failed();
}

std::optional<Sps> parse_sps(BitReader& r) {
  Sps sps;
  sps.profile_idc = static_cast<int>(r.bits(8));
  // Bit i is constraint_set<i>_flag.
  for (int i = 0; i < 6; ++i) {
    sps.constraint_flags |= static_cast<int>(r.bit()) << i;
  }
  r.bits(2); // reserved_zero_2bits
  sps.level_idc = static_cast<int>(r.bits(8));
  sps.id = r.ue(31);
  if (is_ambiguous_profile(sps.profile_idc)) {
    return std::nullopt;
  }
  if (has_chroma_format(sps.profile_idc) && !parse_chroma_format(r, sps)) {
    return std::nullopt;
  }
  r.ue(12); // log2_max_frame_num_minus4
  if (!parse_pic_order_count(r, sps)) {
    return std::nullopt;
  }
  r.ue(16); // max_num_ref_frames
  r.flag(); // gaps_in_frame_num_value_allowed_flag
  if (!parse_frame_size(r, sps)) {
    return std::nullopt;
  }
  // Without the VUI, the reorder depth is unknown.
  if (!r.flag() || !parse_vui(r, sps)) {
    return std::nullopt;
  }
  if (r.failed()) {
    return std::nullopt;
  }
  return sps;
}

// The PPS fields that set the codec parameters.
struct Pps {
  uint32_t sps_id = 0;
  bool bottom_field_poc = false;
};

std::optional<Pps> parse_pps(BitReader& r) {
  Pps pps;
  r.ue(255); // pic_parameter_set_id
  pps.sps_id = r.ue(31);
  r.flag(); // entropy_coding_mode_flag
  pps.bottom_field_poc = r.flag();
  if (r.failed()) {
    return std::nullopt;
  }
  return pps;
}

// The parameter sets of `avcC` extradata (ISO/IEC 14496-15). Each one is a
// whole NAL unit, with its header byte.
struct AvccRecord {
  int nal_length_size = 4;
  std::span<const uint8_t> sps;
  std::span<const uint8_t> pps;
};

// Gets one parameter set at `offset`, and moves `offset` after it.
std::optional<std::span<const uint8_t>>
get_parameter_set(std::span<const uint8_t> data, size_t& offset, int nal_type) {
  if (data.size() - offset < 2) {
    return std::nullopt;
  }
  const size_t size = (size_t{data[offset]} << 8) | data[offset + 1];
  offset += 2;
  if (size < 2 || size > data.size() - offset) {
    return std::nullopt;
  }
  const auto ret = data.subspan(offset, size);
  offset += size;
  // forbidden_zero_bit must be 0.
  if ((ret[0] & 0x80) || (ret[0] & 0x1f) != nal_type) {
    return std::nullopt;
  }
  return ret;
}

// Reads `avcC` extradata with one SPS and one PPS.
std::optional<AvccRecord> get_avcc_record(const AVCodecParameters* par) {
  if (!par->extradata || par->extradata_size < 7) {
    return std::nullopt;
  }
  const std::span<const uint8_t> data{
      par->extradata, static_cast<size_t>(par->extradata_size)};
  // configurationVersion, then the number of SPS in the low 5 bits of byte 5.
  if (data[0] != 1 || (data[5] & 0x1f) != 1) {
    return std::nullopt;
  }
  AvccRecord ret;
  ret.nal_length_size = (data[4] & 0x03) + 1;
  size_t offset = 6;
  const auto sps = get_parameter_set(data, offset, kNalSps);
  // The number of PPS.
  if (!sps || offset >= data.size() || data[offset] != 1) {
    return std::nullopt;
  }
  ++offset;
  const auto pps = get_parameter_set(data, offset, kNalPps);
  if (!pps) {
    return std::nullopt;
  }
  ret.sps = *sps;
  ret.pps = *pps;
  return ret;
}

std::optional<Sps> parse_avcc(const AVCodecParameters* par) {
  const auto avcc = get_avcc_record(par);
  if (!avcc) {
    return std::nullopt;
  }
  BitReader sps_reader{avcc->sps.subspan(1)};
  BitReader pps_reader{avcc->pps.subspan(1)};
  auto sps = parse_sps(sps_reader);
  const auto pps = parse_pps(pps_reader);
  if (!sps || !pps || pps->sps_id != sps->id) {
    return std::nullopt;
  }
  sps->field_poc_offset |= pps->bottom_field_poc;
  return sps;
}

// The pixel format that the software decoder selects. Only 8-bit and 10-bit
// formats are listed. Others return `AV_PIX_FMT_NONE`.
AVPixelFormat
get_pixel_format(const Sps& sps, AVColorSpace space, AVColorRange range) {
  const bool rgb = space == AVCOL_SPC_RGB;
  const bool full = range == AVCOL_RANGE_JPEG;
  if (sps.bit_depth == 8) {
    switch (sps.chroma_format_idc) {
      case 1:
        return full ? AV_PIX_FMT_YUVJ420P : AV_PIX_FMT_YUV420P;
      case 2:
        return full ? AV_PIX_FMT_YUVJ422P : AV_PIX_FMT_YUV422P;
      case 3:
        return rgb ? AV_PIX_FMT_GBRP
            : full ? AV_PIX_FMT_YUVJ444P
                   : AV_PIX_FMT_YUV444P;
      default:;
    }
  }
  if (sps.bit_depth == 10) {
    switch (sps.chroma_format_idc) {
      case 1:
        return AV_PIX_FMT_YUV420P10;
      case 2:
        return AV_PIX_FMT_YUV422P10;
      case 3:
        return rgb ? AV_PIX_FMT_GBRP10 : AV_PIX_FMT_YUV444P10;
      default:;
    }
  }
  return AV_PIX_FMT_NONE;
}

int get_profile(const Sps& sps) {
  constexpr int kBaseline = 66;
  constexpr int kHigh10 = 110;
  constexpr int kHigh422 = 122;
  constexpr int kHigh444Predictive = 244;
  constexpr int kConstrained = 1 << 9;
  constexpr int kIntra = 1 << 11;
  switch (sps.profile_idc) {
    case kBaseline:
      return sps.profile_idc |
          ((sps.constraint_flags & 0b10) ? kConstrained : 0);
    case kHigh10:
    case kHigh422:
    case kHigh444Predictive:
      return sps.profile_idc | ((sps.constraint_flags & 0b1000) ? kIntra : 0);
    default:
      return sps.profile_idc;
  }
}

// The output size. The container size applies when it only removes the
// bottom or right padding of the coded size, as in the decoder.
void set_size(
    const Sps& sps,
    const AVCodecParameters* par,
    H264StreamParameters& p) {
  p.width = sps.coded_width - (sps.crop_left + sps.crop_right);
  p.height = sps.coded_height - (sps.crop_top + sps.crop_bottom);
  const auto align = [](int v) { return (v + 15) & ~15; };
  if (par->width > 0 && par->height > 0 && !sps.crop_top && !sps.crop_left &&
      align(par->width) == align(p.width) &&
      align(par->height) == align(p.height) && par->width <= p.width &&
      par->height <= p.height) {
    p.width = par->width;
    p.height = par->height;
  }
}

// The field order that the parser finds in the first frame. Only progressive
// frames without picture timing are known without the frame.
bool set_field_order(
    const Sps& sps,
    const AVCodecParameters* par,
    H264StreamParameters& p) {
  p.field_order = par->field_order;
  if (p.field_order != AV_FIELD_UNKNOWN) {
    return true;
  }
  if (!sps.frame_mbs_only || sps.field_poc_offset || sps.pic_struct_present) {
    return false;
  }
  p.field_order = AV_FIELD_PROGRESSIVE;
  return true;
}

// Sets the color tags. The SPS values replace the container values.
// Returns false for values that FFmpeg builds can handle differently.
bool set_color_tags(
    const Sps& sps,
    const AVCodecParameters* par,
    H264StreamParameters& p) {
  p.color_range = par->color_range;
  p.color_primaries = par->color_primaries;
  p.color_trc = par->color_trc;
  p.color_space = par->color_space;
  if (sps.video_signal_type) {
    p.color_range = sps.full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    if (sps.colour_description) {
      p.color_primaries = static_cast<AVColorPrimaries>(sps.colour_primaries);
      p.color_trc = static_cast<AVColorTransferCharacteristic>(
          sps.transfer_characteristics);
      p.color_space = static_cast<AVColorSpace>(sps.matrix_coeffs);
    }
  }
  return p.color_space != AVCOL_SPC_RESERVED;
}

// `av_guess_frame_rate` can use the codec frame rate (of the SPS timing
// information) instead of the stream frame rates. After the probe, the codec
// context has that frame rate. Without the probe, it does not.
bool prefers_codec_frame_rate(const AVStream* st, AVRational codec_fr) {
  if (codec_fr.num <= 0 || codec_fr.den <= 0) {
    return false;
  }
  AVRational fr = st->r_frame_rate;
  const AVRational avg = st->avg_frame_rate;
  if (av_q2d(avg) < 70 && av_q2d(fr) > 210) {
    fr = avg;
  }
  return av_q2d(codec_fr) < av_q2d(fr) * 0.7 &&
      std::fabs(1.0 - av_q2d(av_div_q(avg, fr))) > 0.1;
}

void apply(const H264StreamParameters& p, AVCodecParameters* par) {
  par->format = p.format;
  par->width = p.width;
  par->height = p.height;
  par->sample_aspect_ratio = p.sample_aspect_ratio;
  par->field_order = p.field_order;
  par->color_range = p.color_range;
  par->color_primaries = p.color_primaries;
  par->color_trc = p.color_trc;
  par->color_space = p.color_space;
  par->chroma_location = p.chroma_location;
  par->profile = p.profile;
  par->level = p.level;
  par->bits_per_raw_sample = p.bits_per_raw_sample;
  par->video_delay = p.video_delay;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 11, 100)
  if (p.framerate.num > 0) {
    par->framerate = p.framerate;
  }
#endif
}

// Whether the SEI messages of an SEI NAL unit payload leave the codec
// parameters unchanged (ITU-T H.264, 7.3.2.3).
bool is_sei_neutral(std::span<const uint8_t> payload) {
  const auto rbsp = unescape(payload);
  const size_t n = rbsp.size();
  // Reads a payload type or a payload size: a run of 0xFF bytes, each adding
  // 255, then the last byte.
  const auto read_value = [&](size_t& i) -> std::optional<uint32_t> {
    uint32_t v = 0;
    while (i < n && rbsp[i] == 0xFF) {
      v += 255;
      ++i;
    }
    if (i >= n) {
      return std::nullopt;
    }
    return v + rbsp[i++];
  };
  size_t i = 0;
  while (i < n) {
    // The RBSP trailing bits end the messages.
    if (rbsp[i] == 0x80 &&
        std::all_of(
            rbsp.begin() + static_cast<std::ptrdiff_t>(i) + 1,
            rbsp.end(),
            [](uint8_t b) { return b == 0; })) {
      return true;
    }
    const auto type = read_value(i);
    const auto size = read_value(i);
    if (!type || !size || *size > n - i || *type == kSeiAlternativeTransfer) {
      return false;
    }
    i += *size;
  }
  return false;
}

// The bytes of the first sample of the stream that `is_first_sample_consistent`
// checks. The NAL units before the first slice are usually much smaller.
constexpr size_t kMaxSampleHeadBytes = 16 * 1024;

// Reads the start of the first sample of the stream, and restores the read
// position. The demuxer seeks to each sample before it reads it.
std::optional<std::vector<uint8_t>> read_first_sample_head(
    AVFormatContext* fmt_ctx,
    AVStream* st) {
  const AVIndexEntry* entry = get_index_entry(st, 0);
  AVIOContext* pb = fmt_ctx->pb;
  if (!entry || entry->size <= 0 || !pb ||
      !(pb->seekable & AVIO_SEEKABLE_NORMAL)) {
    return std::nullopt;
  }
  const int64_t saved = avio_tell(pb);
  if (saved < 0) {
    return std::nullopt;
  }
  std::vector<uint8_t> ret(
      std::min(static_cast<size_t>(entry->size), kMaxSampleHeadBytes));
  const bool ok = avio_seek(pb, entry->pos, SEEK_SET) == entry->pos &&
      avio_read(pb, ret.data(), static_cast<int>(ret.size())) ==
          static_cast<int>(ret.size());
  if (avio_seek(pb, saved, SEEK_SET) != saved || !ok) {
    return std::nullopt;
  }
  return ret;
}

} // namespace

std::optional<H264StreamParameters> parse_h264_stream_parameters(
    const AVCodecParameters* par) {
  if (par->codec_id != AV_CODEC_ID_H264) {
    return std::nullopt;
  }
  const auto sps = parse_avcc(par);
  if (!sps || !sps->bitstream_restriction) {
    return std::nullopt;
  }
  H264StreamParameters p;
  set_size(*sps, par, p);
  if (!set_field_order(*sps, par, p) || !set_color_tags(*sps, par, p)) {
    return std::nullopt;
  }
  p.format = get_pixel_format(*sps, p.color_space, p.color_range);
  if (p.format == AV_PIX_FMT_NONE) {
    return std::nullopt;
  }
  p.sample_aspect_ratio = av_image_check_sar(p.width, p.height, sps->sar) < 0
      ? AVRational{0, 1}
      : sps->sar;
  p.chroma_location = sps->chroma_location;
  p.profile = get_profile(*sps);
  p.level = sps->level_idc;
  p.bits_per_raw_sample = sps->bit_depth;
  p.video_delay = std::max(par->video_delay, sps->num_reorder_frames);
  if (sps->num_units_in_tick && sps->time_scale) {
    av_reduce(
        &p.framerate.den,
        &p.framerate.num,
        int64_t{sps->num_units_in_tick} * 2,
        sps->time_scale,
        1 << 30);
  }
  return p;
}

bool is_first_sample_consistent(
    std::span<const uint8_t> head,
    const AVCodecParameters* codecpar) {
  const auto avcc = get_avcc_record(codecpar);
  if (!avcc) {
    return false;
  }
  const auto length_size = static_cast<size_t>(avcc->nal_length_size);
  const auto same = [](std::span<const uint8_t> a, std::span<const uint8_t> b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end());
  };
  size_t pos = 0;
  while (head.size() - pos > length_size) {
    size_t size = 0;
    for (size_t i = 0; i < length_size; ++i) {
      size = (size << 8) | head[pos + i];
    }
    pos += length_size;
    const auto header = head[pos];
    const int type = header & 0x1f;
    if (size == 0 || (header & 0x80)) {
      return false;
    }
    if (type >= kNalSlice && type <= kNalIdrSlice) {
      return true;
    }
    if (size > head.size() - pos) {
      return false;
    }
    const auto nal = head.subspan(pos, size);
    pos += size;
    switch (type) {
      case kNalSps:
        if (!same(nal, avcc->sps)) {
          return false;
        }
        break;
      case kNalPps:
        if (!same(nal, avcc->pps)) {
          return false;
        }
        break;
      case kNalSei:
        if (!is_sei_neutral(nal.subspan(1))) {
          return false;
        }
        break;
      case kNalAccessUnitDelimiter:
      case kNalFiller:
        break;
      default:
        return false;
    }
  }
  return false;
}

int fill_stream_info_without_decoding(AVFormatContext* fmt_ctx) {
  if (std::string_view{fmt_ctx->iformat->name} != "mov,mp4,m4a,3gp,3g2,mj2") {
    return -1;
  }
  int index = -1;
  for (int i = 0; i < static_cast<int>(fmt_ctx->nb_streams); ++i) {
    if (fmt_ctx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
      if (index >= 0) {
        return -1;
      }
      index = i;
    }
  }
  if (index < 0) {
    return -1;
  }
  AVStream* st = fmt_ctx->streams[index];
  if ((st->disposition & AV_DISPOSITION_ATTACHED_PIC) ||
      st->r_frame_rate.num <= 0 || st->r_frame_rate.den <= 0 ||
      st->avg_frame_rate.num <= 0 || st->avg_frame_rate.den <= 0) {
    return -1;
  }
  const auto p = parse_h264_stream_parameters(st->codecpar);
  if (!p || prefers_codec_frame_rate(st, p->framerate)) {
    return -1;
  }
  const auto head = read_first_sample_head(fmt_ctx, st);
  if (!head || !is_first_sample_consistent(*head, st->codecpar)) {
    return -1;
  }
  apply(*p, st->codecpar);
  return index;
}

////////////////////////////////////////////////////////////////////////////////
// JPEG
////////////////////////////////////////////////////////////////////////////////
namespace {
// JPEG markers (ITU-T T.81, Table B.1).
constexpr uint8_t kSoi = 0xD8;
constexpr uint8_t kSof0 = 0xC0; // Baseline
constexpr uint8_t kSof1 = 0xC1; // Extended sequential, Huffman
constexpr uint8_t kSof2 = 0xC2; // Progressive, Huffman
constexpr uint8_t kDht = 0xC4;
constexpr uint8_t kDqt = 0xDB;
constexpr uint8_t kDri = 0xDD;
constexpr uint8_t kApp0 = 0xE0;
constexpr uint8_t kApp1 = 0xE1;
constexpr uint8_t kApp2 = 0xE2;
constexpr uint8_t kCom = 0xFE;

// The input is read in steps of this size, up to `kMaxJpegHeaderBytes`.
constexpr size_t kJpegReadBytes = 4 * 1024;
constexpr size_t kMaxJpegHeaderBytes = 256 * 1024;

bool starts_with(std::span<const uint8_t> data, std::string_view prefix) {
  return data.size() >= prefix.size() &&
      std::equal(
             prefix.begin(), prefix.end(), data.begin(), [](char a, uint8_t b) {
               return static_cast<uint8_t>(a) == b;
             });
}

int read_u16(std::span<const uint8_t> data, size_t pos) {
  return (data[pos] << 8) | data[pos + 1];
}

// JFIF sets the sample aspect ratio (its pixel density); JFXX, Exif, XMP and
// ICC profiles set no codec parameter.
bool parse_app(
    uint8_t marker,
    std::span<const uint8_t> segment,
    JpegStreamParameters& params) {
  using namespace std::string_view_literals;
  switch (marker) {
    case kApp0:
      if (starts_with(segment, "JFXX\0"sv)) {
        return true;
      }
      if (!starts_with(segment, "JFIF\0"sv) || segment.size() < 14) {
        return false;
      }
      {
        const int x = read_u16(segment, 8);
        const int y = read_u16(segment, 10);
        params.sample_aspect_ratio =
            x > 0 && y > 0 ? AVRational{x, y} : AVRational{0, 1};
      }
      return true;
    case kApp1:
      return starts_with(segment, "Exif\0"sv) ||
          starts_with(segment, "http:"sv);
    case kApp2:
      return starts_with(segment, "ICC_PROFILE\0"sv);
    default:
      return false;
  }
}

// The decoder interprets comments that start with these.
bool is_interpreted_comment(std::span<const uint8_t> segment) {
  for (const std::string_view prefix :
       {"AVID", "CS=ITU601", "Intel(R) JPEG", "Metasoft", "MULTISCOPE"}) {
    if (starts_with(segment, prefix)) {
      return true;
    }
  }
  return false;
}

bool parse_sof(
    uint8_t marker,
    std::span<const uint8_t> segment,
    JpegStreamParameters& params) {
  if (segment.size() < 15 || segment[0] != 8 || segment[5] != 3) {
    return false;
  }
  const int height = read_u16(segment, 1);
  const int width = read_u16(segment, 3);
  if (height <= 0 || width <= 0 ||
      av_image_check_size(
          static_cast<unsigned>(width),
          static_cast<unsigned>(height),
          0,
          nullptr) < 0) {
    return false;
  }
  // Each component: ID, sampling factors (horizontal << 4 | vertical) and
  // quantization table.
  const auto c = segment.subspan(6);
  if (c[0] == 'R' && c[3] == 'G' && c[6] == 'B') {
    return false;
  }
  if (c[4] != 0x11 || c[7] != 0x11) {
    return false;
  }
  switch (c[1]) {
    case 0x22:
      params.format = AV_PIX_FMT_YUVJ420P;
      break;
    case 0x21:
      params.format = AV_PIX_FMT_YUVJ422P;
      break;
    case 0x11:
      params.format = AV_PIX_FMT_YUVJ444P;
      break;
    default:
      return false;
  }
  params.width = width;
  params.height = height;
  params.profile = marker;
  return true;
}
} // namespace

JpegHeaderStatus parse_jpeg_stream_parameters(
    std::span<const uint8_t> data,
    JpegStreamParameters& params) {
  if (data.size() < 2) {
    return JpegHeaderStatus::Truncated;
  }
  if (data[0] != 0xFF || data[1] != kSoi) {
    return JpegHeaderStatus::Ineligible;
  }
  JpegStreamParameters ret;
  size_t pos = 2;
  while (true) {
    // A marker: 0xFF, optional fill bytes (0xFF), and its code.
    if (pos < data.size() && data[pos] != 0xFF) {
      return JpegHeaderStatus::Ineligible;
    }
    while (pos < data.size() && data[pos] == 0xFF) {
      ++pos;
    }
    // The code and the segment length.
    if (pos + 3 > data.size()) {
      return JpegHeaderStatus::Truncated;
    }
    const uint8_t marker = data[pos];
    const size_t length = static_cast<size_t>(read_u16(data, pos + 1));
    if (length < 2) {
      return JpegHeaderStatus::Ineligible;
    }
    if (pos + 1 + length > data.size()) {
      return JpegHeaderStatus::Truncated;
    }
    const auto segment = data.subspan(pos + 3, length - 2);
    bool ok = true;
    switch (marker) {
      case kSof0:
      case kSof1:
      case kSof2:
        if (!parse_sof(marker, segment, ret)) {
          return JpegHeaderStatus::Ineligible;
        }
        params = ret;
        return JpegHeaderStatus::Found;
      case kDht:
      case kDqt:
      case kDri:
        break;
      case kCom:
        ok = !is_interpreted_comment(segment);
        break;
      default:
        ok = parse_app(marker, segment, ret);
    }
    if (!ok) {
      return JpegHeaderStatus::Ineligible;
    }
    pos += 1 + length;
  }
}

namespace {
// Read the start of the input, from the current position, until the frame
// header of a JPEG image. The position does not change.
std::optional<JpegStreamParameters> read_jpeg_stream_parameters(
    AVIOContext* pb) {
  if (!pb || !(pb->seekable & AVIO_SEEKABLE_NORMAL)) {
    return std::nullopt;
  }
  const int64_t saved = avio_tell(pb);
  if (saved < 0) {
    return std::nullopt;
  }
  std::vector<uint8_t> data;
  JpegStreamParameters params;
  auto status = JpegHeaderStatus::Truncated;
  while (status == JpegHeaderStatus::Truncated &&
         data.size() < kMaxJpegHeaderBytes) {
    const size_t size = data.size();
    data.resize(size + kJpegReadBytes);
    const int n =
        avio_read(pb, data.data() + size, static_cast<int>(kJpegReadBytes));
    data.resize(size + static_cast<size_t>((std::max)(n, 0)));
    status = parse_jpeg_stream_parameters(data, params);
    if (n < static_cast<int>(kJpegReadBytes)) {
      break;
    }
  }
  if (avio_seek(pb, saved, SEEK_SET) != saved ||
      status != JpegHeaderStatus::Found) {
    return std::nullopt;
  }
  return params;
}
} // namespace

int fill_jpeg_stream_info(AVFormatContext* fmt_ctx) {
  const std::string_view name{fmt_ctx->iformat->name};
  if ((name != "jpeg_pipe" && name != "image2") || fmt_ctx->nb_streams != 1 ||
      fmt_ctx->streams[0]->codecpar->codec_id != AV_CODEC_ID_MJPEG) {
    return -1;
  }
  const auto p = read_jpeg_stream_parameters(fmt_ctx->pb);
  if (!p) {
    return -1;
  }
  AVCodecParameters* par = fmt_ctx->streams[0]->codecpar;
  par->format = p->format;
  par->width = p->width;
  par->height = p->height;
  par->profile = p->profile;
  par->sample_aspect_ratio = p->sample_aspect_ratio;
  par->bits_per_raw_sample = 8;
  par->color_range = AVCOL_RANGE_JPEG;
  par->color_space = AVCOL_SPC_BT470BG;
  par->chroma_location = AVCHROMA_LOC_CENTER;
  return 0;
}

////////////////////////////////////////////////////////////////////////////////
// JPEG input format
////////////////////////////////////////////////////////////////////////////////
namespace {
constexpr uint8_t kEoi = 0xD9;
constexpr uint8_t kSos = 0xDA;
constexpr uint8_t kJpegLs = 0xF7;

bool is_restart(uint8_t marker) {
  return marker >= 0xD0 && marker <= 0xD7;
}

// The position of the marker after the entropy-coded data that starts at
// `pos`, or the size of `data`. In the entropy-coded data, 0xFF is followed
// by a stuffed zero byte or a restart marker (RSTn).
size_t skip_entropy_coded_data(std::span<const uint8_t> data, size_t pos) {
  const size_t n = data.size();
  while (pos < n) {
    const auto* found = static_cast<const uint8_t*>(
        std::memchr(data.data() + pos, 0xFF, n - pos));
    if (!found) {
      return n;
    }
    const auto i = static_cast<size_t>(found - data.data());
    size_t next = i + 1;
    while (next < n && data[next] == 0xFF) {
      ++next;
    }
    if (next >= n) {
      return n;
    }
    if (data[next] != 0x00 && !is_restart(data[next])) {
      return i;
    }
    pos = next + 1;
  }
  return n;
}

bool jpeg_format_probe_skip_enabled() {
  static const bool enabled =
      !is_turned_off_by_env("SPDL_SKIP_JPEG_FORMAT_PROBE");
  return enabled;
}

bool has_jpeg_extension(std::string_view path) {
  const auto dot = path.rfind('.');
  if (dot == std::string_view::npos) {
    return false;
  }
  std::string ext{path.substr(dot + 1)};
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return ext == "jpg" || ext == "jpeg";
}

// Whether the I/O context starts with the JPEG start of image and a marker
// other than JPEG-LS. The position returns to the start.
bool starts_like_jpeg(AVIOContext* pb) {
  unsigned char head[4] = {};
  const bool ret = avio_read(pb, head, sizeof(head)) == sizeof(head) &&
      head[0] == 0xFF && head[1] == kSoi && head[2] == 0xFF &&
      head[3] != kJpegLs;
  return avio_seek(pb, 0, SEEK_SET) == 0 && ret;
}
} // namespace

bool is_single_jpeg(std::span<const uint8_t> data) {
  const size_t n = data.size();
  if (n < 4 || data[0] != 0xFF || data[1] != kSoi || data[n - 2] != 0xFF ||
      data[n - 1] != kEoi) {
    return false;
  }
  size_t pos = 2;
  while (pos < n) {
    // A marker: 0xFF, optional fill bytes (0xFF), and its code.
    if (data[pos] != 0xFF) {
      return false;
    }
    while (pos < n && data[pos] == 0xFF) {
      ++pos;
    }
    if (pos >= n) {
      return false;
    }
    const uint8_t marker = data[pos];
    if (marker == kEoi) {
      return pos == n - 1;
    }
    // Another image, or a marker without a segment where a segment must be.
    if (marker == kSoi || marker == 0x00 || marker == 0x01 ||
        is_restart(marker) || pos + 2 >= n) {
      return false;
    }
    const size_t length = static_cast<size_t>(read_u16(data, pos + 1));
    if (length < 2 || pos + 1 + length > n) {
      return false;
    }
    pos += 1 + length;
    if (marker == kSos) {
      pos = skip_entropy_coded_data(data, pos);
    }
  }
  return false;
}

std::optional<std::string> get_jpeg_input_format(
    std::span<const uint8_t> data) {
  if (!jpeg_format_probe_skip_enabled() || !is_single_jpeg(data)) {
    return std::nullopt;
  }
  return "jpeg_pipe";
}

std::optional<JpegStreamParameters> get_single_jpeg_parameters(
    std::span<const uint8_t> data) {
  if (!get_jpeg_input_format(data)) {
    return std::nullopt;
  }
  // `read_jpeg_stream_parameters` reads at most `kMaxJpegHeaderBytes`.
  JpegStreamParameters params;
  if (parse_jpeg_stream_parameters(
          data.first((std::min)(data.size(), kMaxJpegHeaderBytes)), params) !=
      JpegHeaderStatus::Found) {
    return std::nullopt;
  }
  return params;
}

AVFormatInputContextPtr open_jpeg_path(const std::string& path) {
  if (!jpeg_format_probe_skip_enabled() || !has_jpeg_extension(path) ||
      path.find("://") != std::string::npos ||
      path.find_first_of("*?{") != std::string::npos ||
      av_filename_number_test(path.c_str())) {
    return nullptr;
  }
  AVIOContext* pb = nullptr;
  if (avio_open2(&pb, path.c_str(), AVIO_FLAG_READ, nullptr, nullptr) < 0) {
    return nullptr;
  }
  AVFormatContext* fmt_ctx = nullptr;
  if (!starts_like_jpeg(pb) || !(fmt_ctx = avformat_alloc_context())) {
    avio_closep(&pb);
    return nullptr;
  }
  fmt_ctx->pb = pb;
  // On failure, `avformat_open_input` frees the format context, but not the
  // I/O context of the caller.
  if (avformat_open_input(
          &fmt_ctx, path.c_str(), av_find_input_format("image2"), nullptr) <
      0) {
    avio_closep(&pb);
    return nullptr;
  }
  // The format context now owns the I/O context, as when FFmpeg opens it:
  // `avformat_close_input` closes the I/O context of `image2`.
  fmt_ctx->flags &= ~AVFMT_FLAG_CUSTOM_IO;
  return AVFormatInputContextPtr{fmt_ctx};
}

} // namespace spdl::core::detail
