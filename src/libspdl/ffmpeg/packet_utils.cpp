/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/packet_utils.h>

#include <libspdl/core/rational_utils.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/filter_graph.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/payload_source.h"
#include "libspdl/ffmpeg/detail/rational.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <climits>
#include <cmath>
#include <concepts>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/mathematics.h>
#include <libavutil/rational.h>
}
namespace spdl::core {

namespace {
// What an H.264 access unit tells about splitting: whether it is an IDR
// access unit, and the ids of the parameter sets it carries in band.
struct H264AccessUnit {
  bool idr = false;
  std::bitset<32> sps;
  std::bitset<256> pps;
};

// The `skip`-th byte onward of a NAL unit payload (after its header), read as
// an unsigned Exp-Golomb code. Emulation prevention bytes are skipped.
std::optional<uint32_t> read_ue(const uint8_t* data, size_t size, size_t skip) {
  uint64_t bits = 0;
  int num_bits = 0;
  int zeros = 0;
  for (size_t i = 0, kept = 0; i < size && num_bits <= 56; ++i) {
    if (zeros >= 2 && data[i] == 3) {
      zeros = 0;
      continue;
    }
    zeros = data[i] ? 0 : zeros + 1;
    if (kept++ >= skip) {
      bits = (bits << 8) | data[i];
      num_bits += 8;
    }
  }
  int leading = 0;
  while (leading < num_bits && !((bits >> (num_bits - 1 - leading)) & 1)) {
    ++leading;
  }
  if (leading > 31 || 2 * leading + 1 > num_bits) {
    return std::nullopt;
  }
  const auto value = (bits >> (num_bits - 2 * leading - 1)) &
      ((uint64_t{1} << (leading + 1)) - 1);
  return static_cast<uint32_t>(value - 1);
}

// The bytes of a packet payload in memory.
class PacketBytes {
  const uint8_t* data_;
  size_t size_;

 public:
  explicit PacketBytes(const AVPacket& packet)
      : data_(packet.data),
        size_(packet.data && packet.size > 0 ? packet.size : 0) {}
  size_t size() const {
    return size_;
  }
  const uint8_t* at(size_t offset, size_t) const {
    return data_ + offset;
  }
};

// The bytes of a parameter set that its id can be in: the id is the first
// Exp-Golomb code after at most 3 bytes, and `read_ue` reads at most 8 bytes
// after them, plus the emulation prevention bytes.
constexpr size_t kMaxParameterSetIdBytes = 32;

// `Bytes` gives the bytes of the payload (`PacketBytes`, or
// `detail::PayloadBytes` for packets whose payloads are not read yet):
// `size()`, and `at(offset, len)`, a pointer to `len` bytes at `offset`.
template <typename Bytes>
std::optional<H264AccessUnit> h264_access_unit(
    const Bytes& bytes,
    const AVCodecParameters& codec) {
  const auto size = bytes.size();
  if (!size) {
    return std::nullopt;
  }
  H264AccessUnit unit;
  bool other_vcl = false;
  // In Annex B, finding the NAL units means searching the bytes for start
  // codes, so the search stops at the first slice instead of reading the
  // slice data: the NAL units before it decide (the parameter sets come
  // before it, and the other slices of a valid access unit are of the same
  // type). With length prefixes, every NAL unit is checked, since it costs
  // only a jump per NAL unit.
  const auto is_vcl = [&](size_t offset) {
    const auto type = bytes.at(offset, 1)[0] & 31;
    return type >= 1 && type <= 5;
  };
  const auto accept_nal = [&](size_t offset, size_t length) {
    if (length < 2) {
      return false;
    }
    const auto header = bytes.at(offset, 1)[0];
    if (header & 0x80) {
      return false;
    }
    const auto type = header & 31;
    if (type == 7 || type == 8) {
      // In-band parameter sets (e.g. Annex B) are accepted only before the
      // slices of the access unit; see `result`. The SPS id follows
      // profile_idc, the constraint flags and level_idc.
      if (unit.idr || other_vcl) {
        return false;
      }
      const auto n = (std::min)(length - 1, kMaxParameterSetIdBytes);
      const auto id = read_ue(bytes.at(offset + 1, n), n, type == 7 ? 3 : 0);
      if (!id || *id >= (type == 7 ? 32u : 256u)) {
        return false;
      }
      if (type == 7) {
        unit.sps.set(*id);
      } else {
        unit.pps.set(*id);
      }
      return true;
    }
    if (!type || type > 12) {
      return false;
    }
    if (type == 5) {
      if (!(header & 0x60) || other_vcl) {
        return false;
      }
      unit.idr = true;
    } else if (type <= 4) {
      if (unit.idr) {
        return false;
      }
      other_vcl = true;
    }
    return true;
  };
  // In-band parameter sets outside an IDR access unit may update the stream:
  // uncertain.
  const auto result = [&]() -> std::optional<H264AccessUnit> {
    if ((unit.sps.any() || unit.pps.any()) && !unit.idr) {
      return std::nullopt;
    }
    return unit;
  };
  if (codec.extradata && codec.extradata_size >= 5 && codec.extradata[0] == 1) {
    const size_t length_size = (codec.extradata[4] & 3) + 1;
    size_t offset = 0;
    while (offset < size) {
      if (size - offset < length_size) {
        return std::nullopt;
      }
      const auto* prefix = bytes.at(offset, length_size);
      uint32_t length = 0;
      for (size_t i = 0; i < length_size; ++i) {
        length = (length << 8) | prefix[i];
      }
      offset += length_size;
      if (length > size - offset || !accept_nal(offset, length)) {
        return std::nullopt;
      }
      offset += length;
    }
    return result();
  }
  const auto* data = bytes.at(0, size);
  std::optional<size_t> start;
  for (size_t i = 0; i + 3 < size; ++i) {
    if (data[i] || data[i + 1]) {
      continue;
    }
    const size_t prefix = data[i + 2] == 1       ? 3
        : (data[i + 2] == 0 && data[i + 3] == 1) ? 4
                                                 : 0;
    if (!prefix) {
      continue;
    }
    if (!start) {
      for (size_t j = 0; j < i; ++j) {
        if (data[j]) {
          return std::nullopt;
        }
      }
    }
    if (start && !accept_nal(*start, i - *start)) {
      return std::nullopt;
    }
    start = i + prefix;
    if (*start < size && is_vcl(*start)) {
      if (!accept_nal(*start, size - *start)) {
        return std::nullopt;
      }
      return result();
    }
    i += prefix - 1;
  }
  if (!start || *start >= size || !accept_nal(*start, size - *start)) {
    return std::nullopt;
  }
  return result();
}

std::vector<std::tuple<size_t, size_t, size_t>> get_keyframe_indices(
    const std::vector<AVPacket*>& packets,
    const AVCodecParameters* codec,
    const detail::PayloadSource* payload) {
  // Split the input video packets into multiple sets of packets,
  // each of which starts with a key frame.
  //
  // Originally, the algorithm was simply splitting the packets at key frames,
  // but it turned out that there are video files that have packets of which
  // PTSs are below the PTS of corresponding key frames. Decoders, once receive
  // a key frame packet, discard packets with PTS below the PTS of the key frame
  // packets, so this resulted in discarding some frames.
  //
  // Therefore, in this split algorithm, packets are split in a way so that all
  // the non-key frame packets of which PTS are below the PTS of the key frame
  // of the next split are contained in the current split, along with the key
  // frame packets.
  //
  // For example, say we have packets with the following PTS.
  //
  // 1, 3, 4, 5,  2, 6, 8, 7
  // I        I  ^^^
  //
  // The PTS of the key frame of the second split is 5, but the packet with
  // PTS=2 comes after that. If we simply split at key frames, then PTS=2 will
  // be discarded.
  //
  // 1, 3, 4,                -> 1, 3, 4
  // I
  //          5, 2, 6, 8, 7  -> 5, 6, 7, 8
  //          I
  //
  // So we split in a way that the stray packets are included in the previous
  // split.
  //
  // 1, 3, 4, 5, 2           -> 1, 2, 3, 4, 5
  //
  //          5, 2, 6, 8, 7  -> 5, 6, 7, 8
  //
  // The downside is that if we decode them as-is, the key frames are
  // duplicated. So care must be taken. The splitting algorithm is only used by
  // sample decoding, so we make sure that frames are not duplicated there.

  if (packets.size() == 0) {
    SPDL_FAIL("Packets cannot be empty");
  }

  // 1. Extract the PTS of key frames.
  // Recovery-point H.264 I pictures can still depend on the preceding GOP.
  std::vector<std::tuple<size_t, int64_t>> keyframe_pts;
  keyframe_pts.emplace_back(0, packets[0]->pts);
  bool can_split_h264 = true;
  // The parameter sets defined in band so far. An IDR access unit starts a
  // group only if it re-sends all of them, so that the group has every
  // parameter set its slices can refer to.
  std::bitset<32> sps;
  std::bitset<256> pps;
  for (size_t i = 0; i < packets.size(); ++i) {
    auto pkt = packets[i];
    bool independent = true;
    if (codec && codec->codec_id == AV_CODEC_ID_H264) {
      for (int j = 0; j < pkt->side_data_elems; ++j) {
        if (pkt->side_data[j].type == AV_PKT_DATA_NEW_EXTRADATA) {
          can_split_h264 = false;
        }
      }
      const auto unit = !can_split_h264 ? std::nullopt
          : payload                     ? h264_access_unit(
                          detail::PayloadBytes{*payload, i, pkt->pos}, *codec)
                    : h264_access_unit(PacketBytes{*pkt}, *codec);
      can_split_h264 = can_split_h264 && unit.has_value();
      independent = unit && unit->idr && (sps & ~unit->sps).none() &&
          (pps & ~unit->pps).none();
      if (unit) {
        sps |= unit->sps;
        pps |= unit->pps;
      }
    }
    // Demuxing H.264 in MP4 flags the IDR pictures as keyframes (with its
    // parser). The packets demuxed without payloads keep the flags of the
    // index, so the IDR check decides alone.
    const bool key = (pkt->flags & AV_PKT_FLAG_KEY) ||
        (payload && codec && codec->codec_id == AV_CODEC_ID_H264);
    if (i && key && independent) {
      keyframe_pts.emplace_back(i, pkt->pts);
    }
  }
  keyframe_pts.emplace_back(packets.size(), LLONG_MAX);

  // 2. Split the packets.
  // For N-th split, we extract the packets from the N-th key frame to the last
  // packet of which PTS is bellow the next split's key PTS.
  std::vector<std::tuple<size_t, size_t, size_t>> ret;
  ret.reserve(keyframe_pts.size() - 1);
  // The stray packets of a split are the packets after the next key frame
  // with a PTS below it; the split ends after the last of them. With the
  // suffix minimum of the PTS (non-decreasing), the last packet whose PTS is
  // below a value is the last index whose suffix minimum is below it, found
  // by bisection instead of a scan of the rest of the packets per split.
  std::vector<int64_t> suffix_min(packets.size() + 1, LLONG_MAX);
  for (size_t i = packets.size(); i-- > 0;) {
    suffix_min[i] = (std::min)(suffix_min[i + 1], packets[i]->pts);
  }
  // The largest i >= from with a PTS below `pts`, if any.
  const auto last_below = [&](size_t from,
                              int64_t pts) -> std::optional<size_t> {
    if (suffix_min[from] >= pts) {
      return std::nullopt;
    }
    size_t lo = from, hi = packets.size() - 1;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo + 1) / 2;
      if (suffix_min[mid] < pts) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    return lo;
  };
  for (size_t split = 0; split < keyframe_pts.size() - 1; ++split) {
    auto [start, min_pts] = keyframe_pts[split];
    auto [end, max_pts] = keyframe_pts[split + 1];

    // Check if there are stray packets
    if (end + 1 < packets.size()) {
      if (const auto last = last_below(end + 1, max_pts)) {
        end = *last + 1;
      }
    }

    // obtain the number of invalid packets
    // invalid packets mean the PTS are less than min_pts.
    // Such packet should have been part of the previous split.
    size_t num_invalid = 0;
    for (size_t i = start; i < end; ++i) {
      if (packets[i]->pts < min_pts) {
        num_invalid += 1;
      }
    }
    ret.emplace_back(start, end, num_invalid);
  }
  return ret;
}

using Groups = std::vector<std::tuple<size_t, size_t, size_t>>;

// `get_keyframe_indices`, cached on the packets: the scan of every packet is
// done once per packets object (and its copies), not once per call.
std::shared_ptr<const Groups> get_cached_keyframe_indices(
    const PacketSeries& series,
    const AVCodecParameters* codec,
    const detail::PayloadSource* payload) {
  std::string key = "keyframe_groups";
  if (codec) {
    key += detail::format(":{}:", int(codec->codec_id));
    if (codec->extradata && codec->extradata_size > 0) {
      key.append(
          reinterpret_cast<const char*>(codec->extradata),
          static_cast<size_t>(codec->extradata_size));
    }
  }
  return std::static_pointer_cast<const Groups>(series.get_cached(key, [&] {
    return std::make_shared<const Groups>(
        get_keyframe_indices(detail::get_packets(series), codec, payload));
  }));
}

// The frame of the packet is a frame of the packets' time window: it is
// displayed, and its timestamp is in the window.
bool is_window_frame(const VideoPackets& packets, const AVPacket& packet) {
  return !detail::is_decode_only(packet) &&
      (!packets.timestamp ||
       is_within_window(
           to_rational(packet.pts, packets.time_base),
           std::get<0>(*packets.timestamp),
           std::get<1>(*packets.timestamp)));
}

// The positions of the frames of the time window among the frames of all the
// packets (decode-only and outside of the window included), in presentation
// order. Decoding groups count their frames among all the frames.
std::vector<size_t> get_window_positions(const VideoPackets& packets) {
  const auto& pkts = detail::get_packets(packets.pkts);
  std::vector<size_t> order(pkts.size());
  for (size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return pkts[a]->pts < pkts[b]->pts;
  });
  std::vector<size_t> ret;
  for (size_t p = 0; p < order.size(); ++p) {
    if (is_window_frame(packets, *pkts[order[p]])) {
      ret.push_back(p);
    }
  }
  return ret;
}

// For each frame that decoding the group `[start, end)` outputs or drops (the
// packets presented from its keyframe on, in presentation order), the number
// of decode-only frames before it. Empty if the group has none.
std::vector<size_t> count_decode_only(
    const std::vector<AVPacket*>& pkts,
    size_t start,
    size_t end) {
  std::vector<std::pair<int64_t, bool>> frames;
  bool found = false;
  for (size_t i = start; i < end; ++i) {
    if (pkts[i]->pts >= pkts[start]->pts) {
      const bool decode_only = detail::is_decode_only(*pkts[i]);
      frames.emplace_back(pkts[i]->pts, decode_only);
      found = found || decode_only;
    }
  }
  if (!found) {
    return {};
  }
  std::stable_sort(
      frames.begin(), frames.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
      });
  std::vector<size_t> ret(frames.size());
  for (size_t k = 1; k < frames.size(); ++k) {
    ret[k] = ret[k - 1] + (frames[k - 1].second ? 1 : 0);
  }
  return ret;
}

VideoPacketsPtr
extract_packets(const VideoPacketsPtr& src, size_t start, size_t end) {
  auto ret = std::make_unique<VideoPackets>();
  ret->id = src->id;
  ret->src = src->src;
  ret->stream_index = src->stream_index;
  ret->time_base = src->time_base;
  ret->codec = src->codec;
  // Do not preserve timestamp as indices are already adjusted
  ret->timestamp = std::nullopt;
  ret->pkts = src->pkts.clone_range(start, end);
  if (src->payload_source) {
    const auto& packets = detail::get_packets(ret->pkts);
    for (size_t i = 0; i < packets.size(); ++i) {
      detail::read_payload(*src->payload_source, start + i, packets[i]);
    }
  }
  return ret;
}

} // namespace

std::vector<std::tuple<int64_t, int64_t, int64_t, int, int64_t>>
get_packet_metadata(const VideoPackets& packets) {
  std::vector<std::tuple<int64_t, int64_t, int64_t, int, int64_t>> ret;
  for (const auto* p : detail::get_packets(packets.pkts)) {
    ret.emplace_back(p->pts, p->dts, p->duration, p->flags, p->pos);
  }
  return ret;
}

std::vector<std::tuple<size_t, size_t, size_t>> get_keyframe_groups(
    const VideoPackets& packets) {
  if (detail::get_packets(packets.pkts).empty()) {
    return {};
  }
  return *get_cached_keyframe_indices(
      packets.pkts,
      packets.codec ? detail::get_codecpar(*packets.codec) : nullptr,
      packets.payload_source.get());
}

std::vector<GroupRange> get_group_ranges(
    const VideoPacketsPtr& src,
    std::vector<size_t> indices,
    bool h264_idr_split) {
  const auto& src_packets = detail::get_packets(src->pkts);
  // `indices` are of the frames of the time window. The groups count all the
  // frames of the packets, so the indices are shifted to their positions.
  if (src->timestamp ||
      std::any_of(src_packets.begin(), src_packets.end(), [](auto* p) {
        return detail::is_decode_only(*p);
      })) {
    const auto positions = get_window_positions(*src);
    for (size_t& i : indices) {
      // An index out of range stays out of the groups.
      i = i < positions.size() ? positions[i]
                               : src_packets.size() + (i - positions.size());
    }
  }
  // Keep the groups alive here: the cache may drop them.
  const auto groups = get_cached_keyframe_indices(
      src->pkts,
      h264_idr_split && src->codec ? detail::get_codecpar(*src->codec)
                                   : nullptr,
      src->payload_source.get());
  const auto& split_indices = *groups;

  std::vector<GroupRange> ret;
  size_t i = 0;
  for (auto& [start, end, num_invalid] : split_indices) {
    std::vector<size_t> indices_in_window;
    std::optional<std::vector<size_t>> decode_only;
    while (i < indices.size() && (start <= indices[i] && indices[i] < end)) {
      // The decoder counts only the frames it outputs (see
      // `get_selected_pts`), not the decode-only ones.
      if (!decode_only) {
        decode_only = count_decode_only(src_packets, start, end);
      }
      const size_t k = indices[i] - start - num_invalid;
      indices_in_window.push_back(
          k - (k < decode_only->size() ? (*decode_only)[k] : 0));
      ++i;
    }
    if (indices_in_window.size() > 0) {
      ret.push_back({start, end, std::move(indices_in_window)});
    }
    if (i >= indices.size()) {
      break;
    }
  }
  return ret;
}

VideoPacketsPtr
extract_packet_range(const VideoPacketsPtr& src, size_t start, size_t end) {
  return extract_packets(src, start, end);
}

std::vector<std::tuple<VideoPacketsPtr, std::vector<size_t>>>
extract_packets_at_indices(
    const VideoPacketsPtr& src,
    std::vector<size_t> indices,
    bool h264_idr_split) {
  std::vector<std::tuple<VideoPacketsPtr, std::vector<size_t>>> ret;
  for (auto& range :
       get_group_ranges(src, std::move(indices), h264_idr_split)) {
    ret.emplace_back(
        extract_packets(src, range.start, range.end), std::move(range.indices));
  }
  return ret;
}

std::vector<size_t> get_frame_indices_at(
    const VideoPackets& packets,
    const std::vector<double>& times) {
  for (const double t : times) {
    if (!std::isfinite(t)) {
      throw std::invalid_argument(
          detail::format("`timestamps` must be finite. Found {}.", t));
    }
  }
  // The presentation time and duration (seconds) of the frames in the window,
  // computed like `get_timestamps`, so that its values select their frames.
  std::vector<std::pair<double, double>> frames;
  for (const auto* pkt : detail::get_packets(packets.pkts)) {
    const auto pts = to_rational(pkt->pts, packets.time_base);
    if (is_window_frame(packets, *pkt)) {
      frames.emplace_back(
          to_double(pts),
          pkt->duration > 0
              ? to_double(to_rational(pkt->duration, packets.time_base))
              : 0.0);
    }
  }
  std::sort(frames.begin(), frames.end());
  if (frames.empty()) {
    throw std::out_of_range("The packets have no frames.");
  }
  auto [last_pts, last_duration] = frames.back();
  if (last_duration <= 0 && frames.size() > 1) {
    last_duration = last_pts - frames[frames.size() - 2].first;
  }
  const double end = last_pts + last_duration;
  std::vector<size_t> ret;
  ret.reserve(times.size());
  for (double t : times) {
    const auto it = std::upper_bound(
        frames.begin(),
        frames.end(),
        t,
        [](double v, const std::pair<double, double>& f) {
          return v < f.first;
        });
    const bool after_end = last_duration > 0 ? t >= end : t > last_pts;
    if (it == frames.begin() || after_end) {
      throw std::out_of_range(
          detail::format(
              "The time {} is outside of the frames ({} to {}).",
              t,
              frames.front().first,
              end));
    }
    ret.push_back(static_cast<size_t>(it - frames.begin()) - 1);
  }
  return ret;
}

namespace {
// SplitMix64: small, fast and the same on every platform.
class SplitMix64 {
  uint64_t state_;

 public:
  explicit SplitMix64(uint64_t seed) : state_(seed) {}
  uint64_t next() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  // Uniform in [0, n], by rejection, without modulo bias.
  uint64_t uniform_int(uint64_t n) {
    if (n == UINT64_MAX) {
      return next();
    }
    const uint64_t range = n + 1;
    const uint64_t limit = UINT64_MAX - UINT64_MAX % range;
    uint64_t x = next();
    while (x >= limit) {
      x = next();
    }
    return x % range;
  }
};

uint64_t random_seed() {
  std::random_device device;
  return (uint64_t{device()} << 32) ^ device();
}
} // namespace

namespace {
// A frame of the packets' time window: its pts and duration (packet time
// base).
struct WindowFrame {
  int64_t pts;
  int64_t duration;
};

// The frames of the packets' time window, in display order.
std::vector<WindowFrame> get_window_frames(const VideoPackets& packets) {
  std::vector<WindowFrame> ret;
  for (const auto* pkt : detail::get_packets(packets.pkts)) {
    if (is_window_frame(packets, *pkt)) {
      ret.push_back({pkt->pts, pkt->duration});
    }
  }
  std::stable_sort(
      ret.begin(), ret.end(), [](const WindowFrame& a, const WindowFrame& b) {
        return a.pts < b.pts;
      });
  return ret;
}

// A frame of the timeline: the index of its frame among the window frames,
// and its time (seconds).
struct Tick {
  size_t index;
  double time;
};

// The ticks of `fps=<rate>` over the window frames: placeholder frames with
// the timestamps and durations of the frames go through the filter, which
// copies them to its ticks.
std::vector<Tick> get_ticks(
    const VideoPackets& packets,
    const std::vector<WindowFrame>& frames,
    Rational rate) {
  // The time base of the frames when decoding (see `get_source_desc`).
  const auto tb =
      packets.codec ? packets.codec->get_time_base() : packets.time_base;
  detail::FilterGraphImpl graph{detail::format(
      "buffer=video_size=2x2:pix_fmt=gray:time_base={}/{}:pixel_aspect=1/1,"
      "fps=fps={}/{},buffersink",
      tb.num,
      tb.den,
      rate.num,
      rate.den)};
  const auto out_tb = graph.get_sink_time_base();
  std::vector<Tick> ret;
  const auto add = [&](AVFrame* frame) {
    for (auto&& out : graph.filter(frame)) {
      const auto* entry = av_dict_get(out->metadata, "spdl_index", nullptr, 0);
      if (!entry) {
        SPDL_FAIL_INTERNAL("A tick has no frame index.");
      }
      ret.push_back(
          {std::stoull(entry->value),
           to_double(to_rational(out->pts, out_tb))});
    }
  };
  for (size_t i = 0; i < frames.size(); ++i) {
    detail::AVFramePtr frame{CHECK_AVALLOCATE(av_frame_alloc())};
    frame->format = AV_PIX_FMT_GRAY8;
    frame->width = 2;
    frame->height = 2;
    CHECK_AVERROR(
        av_frame_get_buffer(frame.get(), 0), "Failed to allocate a frame.")
    frame->pts = frames[i].pts;
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 30, 100)
    frame->duration = frames[i].duration;
#else
    frame->pkt_duration = frames[i].duration;
#endif
    CHECK_AVERROR(
        av_dict_set(
            &frame->metadata, "spdl_index", std::to_string(i).c_str(), 0),
        "Failed to set frame metadata.")
    add(frame.get());
  }
  add(nullptr);
  return ret;
}

void check_frame_rate(Rational rate) {
  if (rate.num <= 0 || rate.den <= 0) {
    throw std::invalid_argument(
        detail::format(
            "`frame_rate` must be positive. Found {}/{}.", rate.num, rate.den));
  }
}

// The ticks at `rate` from the first frame to the end of the last one, each
// with the frame displayed at its time (as `TimestampSampling`). The tick
// times are compared with the frame times in integers of the time base, so
// that a tick at the start of a frame, or at the end of the last frame, is
// not moved by floating-point rounding.
std::vector<Tick> get_displayed_ticks(
    const VideoPackets& packets,
    const std::vector<WindowFrame>& frames,
    Rational rate) {
  check_frame_rate(rate);
  if (frames.empty()) {
    return {};
  }
  const auto& last = frames.back();
  int64_t end = last.pts;
  if (last.duration > 0) {
    end += last.duration;
  } else if (frames.size() > 1) {
    end += last.pts - frames[frames.size() - 2].pts;
  }
  const auto& tb = packets.time_base;
  if (tb.num <= 0 || tb.den <= 0) {
    SPDL_FAIL(
        detail::format("The time base is invalid: {}/{}.", tb.num, tb.den));
  }
  const auto first = frames.front().pts;
  const double first_time = to_double(to_rational(first, tb));
  // The tick `k` is `k * num / den` after the first frame, in the time base.
  const int64_t num = int64_t{rate.den} * tb.den;
  const int64_t den = int64_t{rate.num} * tb.num;
  // The first tick at or after `end` (the first tick if `end` is not after
  // the first frame).
  const int64_t last_k =
      end > first ? av_rescale_rnd(end - first, den, num, AV_ROUND_UP) : 0;
  std::vector<Tick> ret;
  for (int64_t k = 0; k <= last_k; ++k) {
    // Rounded down: a frame is at or before the tick if it is at or before
    // this pts, and the tick is at or after `end` if this pts is.
    const int64_t pts = first + av_rescale_rnd(k, num, den, AV_ROUND_DOWN);
    if (pts >= end && k > 0) {
      break;
    }
    const auto it = std::upper_bound(
        frames.begin(),
        frames.end(),
        pts,
        [](int64_t v, const WindowFrame& frame) { return v < frame.pts; });
    ret.push_back(
        {static_cast<size_t>(it - frames.begin()) - 1,
         first_time + static_cast<double>(k) * rate.den / rate.num});
  }
  return ret;
}

void check_time(const std::optional<double>& t, const char* name) {
  if (t && !std::isfinite(*t)) {
    throw std::invalid_argument(
        detail::format("`{}` must be finite. Found {}.", name, *t));
  }
}

std::vector<Tick> get_timeline(
    const VideoPackets& packets,
    const SamplingTimeline& timeline) {
  check_time(timeline.start, "start");
  check_time(timeline.end, "end");
  if (timeline.start && timeline.end && *timeline.start >= *timeline.end) {
    throw std::invalid_argument(
        detail::format(
            "`start` must be before `end`. Found {} and {}.",
            *timeline.start,
            *timeline.end));
  }
  const auto frames = get_window_frames(packets);
  std::vector<Tick> ticks;
  if (timeline.frame_rate) {
    const auto& rate = *timeline.frame_rate;
    check_frame_rate(rate);
    ticks =
        timeline.frame_selection == SamplingTimeline::FrameSelection::Nearest
        ? get_ticks(packets, frames, rate)
        : get_displayed_ticks(packets, frames, rate);
  } else {
    ticks.reserve(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
      ticks.push_back(
          {i, to_double(to_rational(frames[i].pts, packets.time_base))});
    }
  }
  std::vector<Tick> ret;
  ret.reserve(ticks.size());
  for (const auto& tick : ticks) {
    if ((!timeline.start || tick.time >= *timeline.start) &&
        (!timeline.end || tick.time < *timeline.end)) {
      ret.push_back(tick);
    }
  }
  if (ret.empty()) {
    throw std::invalid_argument(
        "No frame is on the timeline (between `start` and `end`).");
  }
  return ret;
}

// The positions on a timeline of `size` frames of the clips.
std::vector<size_t> get_clip_positions(size_t size, const ClipSampling& clips) {
  if (!clips.num_clips || !clips.frames_per_clip || !clips.step) {
    throw std::invalid_argument(
        "`num_clips`, `frames_per_clip` and `step` must be positive.");
  }
  const size_t n = clips.frames_per_clip;
  const size_t span = (n - 1) * clips.step + 1;
  if (size < span) {
    throw std::invalid_argument(
        detail::format(
            "The timeline has {} frames, too few for a clip of {} frames with "
            "step {} ({} frames).",
            size,
            n,
            clips.step,
            span));
  }
  SplitMix64 rng{clips.seed ? *clips.seed : random_seed()};
  const size_t last = size - span;
  std::vector<size_t> starts;
  starts.reserve(clips.num_clips);
  for (size_t k = 0; k < clips.num_clips; ++k) {
    starts.push_back(
        clips.regular
            ? (clips.num_clips > 1 ? k * last / (clips.num_clips - 1) : 0)
            : static_cast<size_t>(rng.uniform_int(last)));
  }
  std::sort(starts.begin(), starts.end());
  std::vector<size_t> ret;
  ret.reserve(clips.num_clips * n);
  for (const auto start : starts) {
    for (size_t j = 0; j < n; ++j) {
      ret.push_back(start + j * clips.step);
    }
  }
  return ret;
}

// The frames displayed at `times` (without a frame rate), which must be on
// the timeline.
std::vector<size_t> select_times(
    const VideoPackets& packets,
    const std::vector<double>& times,
    const std::vector<Tick>& ticks,
    const SamplingTimeline& timeline) {
  auto ret = get_frame_indices_at(packets, times);
  if (!timeline.start && !timeline.end) {
    return ret;
  }
  for (size_t i = 0; i < ret.size(); ++i) {
    if (ret[i] < ticks.front().index || ret[i] > ticks.back().index ||
        (timeline.end && times[i] >= *timeline.end)) {
      throw std::out_of_range(
          detail::format(
              "The frame displayed at {} is outside of `start` and `end`.",
              times[i]));
    }
  }
  return ret;
}

// The nearest ticks to `times`.
std::vector<size_t> select_nearest_ticks(
    const std::vector<double>& times,
    const std::vector<Tick>& ticks,
    const SamplingTimeline& timeline) {
  const double half = 0.5 *
      to_double(Rational{timeline.frame_rate->den, timeline.frame_rate->num});
  std::vector<size_t> ret;
  ret.reserve(times.size());
  for (const double t : times) {
    if (!std::isfinite(t)) {
      throw std::invalid_argument(
          detail::format("`timestamps` must be finite. Found {}.", t));
    }
    const auto it = std::lower_bound(
        ticks.begin(), ticks.end(), t, [](const Tick& tick, double v) {
          return tick.time < v;
        });
    auto nearest = it == ticks.end() ? std::prev(it) : it;
    if (it != ticks.begin() && it != ticks.end() &&
        t - std::prev(it)->time <= it->time - t) {
      nearest = std::prev(it);
    }
    if (std::abs(nearest->time - t) > half ||
        (timeline.start && t < *timeline.start) ||
        (timeline.end && t >= *timeline.end)) {
      throw std::out_of_range(
          detail::format(
              "The time {} is outside of the ticks ({} to {}).",
              t,
              ticks.front().time,
              ticks.back().time));
    }
    ret.push_back(nearest->index);
  }
  return ret;
}
} // namespace

std::vector<size_t> resolve_sampling(
    const VideoPackets& packets,
    const SamplingSpec& spec) {
  const auto ticks = get_timeline(packets, spec.timeline);
  std::vector<size_t> ret;
  switch (spec.kind) {
    case SamplingSpec::Kind::All:
      ret.reserve(ticks.size());
      for (const auto& tick : ticks) {
        ret.push_back(tick.index);
      }
      return ret;
    case SamplingSpec::Kind::Indices:
      ret.reserve(spec.indices.size());
      for (const auto k : spec.indices) {
        if (k < 0 || static_cast<size_t>(k) >= ticks.size()) {
          throw std::out_of_range(
              detail::format(
                  "Frame index must be [0, {}). Found {}.", ticks.size(), k));
        }
        ret.push_back(ticks[static_cast<size_t>(k)].index);
      }
      return ret;
    case SamplingSpec::Kind::Timestamps:
      return spec.timeline.frame_rate
          ? select_nearest_ticks(spec.timestamps, ticks, spec.timeline)
          : select_times(packets, spec.timestamps, ticks, spec.timeline);
    case SamplingSpec::Kind::Clips:
      for (const auto k : get_clip_positions(ticks.size(), spec.clips)) {
        ret.push_back(ticks[k].index);
      }
      return ret;
  }
  SPDL_FAIL_INTERNAL("Unexpected sampling kind.");
}

SamplingSpec make_sampling_spec(
    const std::string& kind,
    const std::vector<int64_t>& indices,
    const std::vector<double>& timestamps,
    const std::optional<
        std::tuple<size_t, size_t, size_t, bool, std::optional<uint64_t>>>&
        clips,
    const std::optional<std::tuple<int, int>>& frame_rate,
    const std::string& frame_selection,
    std::optional<double> start,
    std::optional<double> end) {
  SamplingSpec ret;
  ret.indices = indices;
  ret.timestamps = timestamps;
  ret.timeline.start = start;
  ret.timeline.end = end;
  if (frame_rate) {
    ret.timeline.frame_rate =
        Rational{std::get<0>(*frame_rate), std::get<1>(*frame_rate)};
  }
  if (frame_selection == "displayed") {
    ret.timeline.frame_selection = SamplingTimeline::FrameSelection::Displayed;
  } else if (frame_selection == "nearest") {
    ret.timeline.frame_selection = SamplingTimeline::FrameSelection::Nearest;
  } else {
    throw std::invalid_argument(
        detail::format("Unknown frame selection: {}", frame_selection));
  }
  if (kind == "all") {
    ret.kind = SamplingSpec::Kind::All;
  } else if (kind == "indices") {
    ret.kind = SamplingSpec::Kind::Indices;
  } else if (kind == "timestamps") {
    ret.kind = SamplingSpec::Kind::Timestamps;
  } else if (kind == "clips") {
    if (!clips) {
      throw std::invalid_argument("`clips` is required.");
    }
    const auto& [num, per_clip, step, regular, seed] = *clips;
    ret.kind = SamplingSpec::Kind::Clips;
    ret.clips = ClipSampling{
        .num_clips = num,
        .frames_per_clip = per_clip,
        .step = step,
        .regular = regular,
        .seed = seed};
  } else {
    throw std::invalid_argument(
        detail::format("Unknown sampling kind: {}", kind));
  }
  return ret;
}

template <MediaType media>
std::vector<double> get_timestamps(const Packets<media>& packets, bool raw) {
  const auto& pkts = detail::get_packets(packets.pkts);

  std::vector<double> ret{};
  ret.reserve(pkts.size());

  // When timestamp is not set, include all packets
  if (!packets.timestamp || raw) {
    for (const auto& pkt : pkts) {
      Rational pts = to_rational(pkt->pts, packets.time_base);
      ret.emplace_back(to_double(pts));
    }
  } else {
    // When timestamp is set, filter packets within the window
    auto [s, e] = *(packets.timestamp);
    for (const auto& pkt : pkts) {
      Rational pts = to_rational(pkt->pts, packets.time_base);
      if (is_within_window(pts, s, e)) {
        ret.emplace_back(to_double(pts));
      }
    }
  }

  if (!raw) {
    std::sort(ret.begin(), ret.end());
  }
  return ret;
}

template std::vector<double> get_timestamps(const AudioPackets&, bool);
template std::vector<double> get_timestamps(const VideoPackets&, bool);
template std::vector<double> get_timestamps(const ImagePackets&, bool);

////////////////////////////////////////////////////////////////////////////////
// Serialization helpers
////////////////////////////////////////////////////////////////////////////////

namespace {

constexpr uint32_t SERIALIZATION_MAGIC = 0x53504B54; // "SPKT"
// This same-build sanity marker is not a cross-build ABI or persistence
// contract. Bump it when changing the shared layout so stale blobs fail fast.
constexpr uint8_t SERIALIZATION_VERSION = 2;

// Each serialized packet payload is followed by this many zeroed bytes. FFmpeg
// decoders may over-read up to AV_INPUT_BUFFER_PADDING_SIZE past the end of
// packet data, so the padding lets a payload be restored as a zero-copy view
// (deserialize_packets_view) without copying it into an av_malloc'd buffer.
constexpr size_t SERIALIZATION_PADDING = AV_INPUT_BUFFER_PADDING_SIZE;

// Each payload is aligned to this many bytes *within the serialized blob*. When
// the arena writer also places the blob on an aligned boundary, a zero-copy
// view lands on an aligned address (some SIMD-optimized decoders need this). 64
// bytes matches av_malloc and the widest SIMD. Keep in sync with the arena
// writer's alignment (spdl/pipeline/_arena/_pool.py).
constexpr size_t SERIALIZATION_ALIGNMENT = 64;

class ByteWriter {
  std::vector<uint8_t>& buf_;

 public:
  explicit ByteWriter(std::vector<uint8_t>& buf) : buf_(buf) {}

  void write_raw(const void* data, size_t size) {
    auto* p = reinterpret_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + size);
  }

  template <std::integral T>
  void write(T val) {
    write_raw(&val, sizeof(T));
  }

  void write_bytes(const uint8_t* data, size_t size) {
    if (!data) {
      write<int32_t>(0);
      return;
    }
    write<int32_t>(static_cast<int32_t>(size));
    if (size > 0) {
      write_raw(data, size);
    }
  }

  void write_string(const std::string& s) {
    write<int32_t>(static_cast<int32_t>(s.size()));
    if (!s.empty()) {
      write_raw(s.data(), s.size());
    }
  }

  // Pad the buffer with zeros up to the next SERIALIZATION_ALIGNMENT boundary
  // (offsets are relative to the blob start).
  void pad_to_alignment() {
    if (auto rem = buf_.size() % SERIALIZATION_ALIGNMENT; rem != 0) {
      buf_.insert(buf_.end(), SERIALIZATION_ALIGNMENT - rem, 0);
    }
  }

  // Write a packet payload: size, alignment padding, raw bytes, then
  // SERIALIZATION_PADDING zeroed bytes. The alignment padding places the
  // payload on an aligned blob offset, and the trailing padding lets it be
  // restored as a zero-copy view (decoders over-read the trailing padding).
  void write_payload(const uint8_t* data, int size) {
    if (!data || size <= 0) {
      write<int32_t>(0);
      return;
    }
    write<int32_t>(size);
    pad_to_alignment();
    write_raw(data, size);
    buf_.insert(buf_.end(), SERIALIZATION_PADDING, 0);
  }
};

class ByteReader {
  std::span<const uint8_t> data_;
  size_t offset_ = 0;

 public:
  explicit ByteReader(std::span<const uint8_t> data) : data_(data) {}

  void read_raw(void* dst, size_t size) {
    if (offset_ + size > data_.size()) {
      throw std::runtime_error("Deserialization buffer underflow");
    }
    std::memcpy(dst, data_.data() + offset_, size);
    offset_ += size;
  }

  template <std::integral T>
  T read() {
    T val;
    read_raw(&val, sizeof(T));
    return val;
  }

  std::vector<uint8_t> read_bytes() {
    auto size = read<int32_t>();
    if (size < 0) {
      throw std::runtime_error("Deserialization error: negative size");
    }
    std::vector<uint8_t> result(size);
    if (size > 0) {
      read_raw(result.data(), size);
    }
    return result;
  }

  std::string read_string() {
    auto size = read<int32_t>();
    if (size < 0) {
      throw std::runtime_error("Deserialization error: negative size");
    }
    std::string result(size, '\0');
    if (size > 0) {
      read_raw(result.data(), size);
    }
    return result;
  }

  // Pointer to the current read position; valid while the buffer is alive.
  const uint8_t* peek() const {
    return data_.data() + offset_;
  }

  void skip(size_t size) {
    if (offset_ + size > data_.size()) {
      throw std::runtime_error("Deserialization buffer underflow");
    }
    offset_ += size;
  }

  // Advance to the next SERIALIZATION_ALIGNMENT boundary (mirrors
  // ByteWriter::pad_to_alignment).
  void align_to_alignment() {
    if (auto rem = offset_ % SERIALIZATION_ALIGNMENT; rem != 0) {
      skip(SERIALIZATION_ALIGNMENT - rem);
    }
  }

  // Copy out a payload written by ByteWriter::write_payload (consumes the
  // alignment padding and the trailing padding).
  std::vector<uint8_t> read_payload() {
    auto size = read<int32_t>();
    if (size < 0) {
      throw std::runtime_error("Deserialization error: negative size");
    }
    std::vector<uint8_t> result(size);
    if (size > 0) {
      align_to_alignment();
      read_raw(result.data(), size);
      skip(SERIALIZATION_PADDING);
    }
    return result;
  }

  // Return a pointer to a payload in place and advance past it (and its
  // padding) without copying. The pointer sits on an aligned blob offset and is
  // valid while the buffer is alive.
  std::pair<const uint8_t*, int> view_payload() {
    auto size = read<int32_t>();
    if (size < 0) {
      throw std::runtime_error("Deserialization error: negative size");
    }
    if (size == 0) {
      return {nullptr, 0};
    }
    align_to_alignment();
    const uint8_t* p = peek();
    skip(static_cast<size_t>(size) + SERIALIZATION_PADDING);
    return {p, size};
  }
};

void serialize_packet(ByteWriter& w, const AVPacket* pkt) {
#if LIBAVCODEC_VERSION_MAJOR >= 59
  if (pkt->opaque) {
    throw std::runtime_error(
        "Cannot serialize AVPacket with non-NULL opaque pointer");
  }
  if (pkt->opaque_ref) {
    throw std::runtime_error(
        "Cannot serialize AVPacket with non-NULL opaque_ref");
  }
#endif

  w.write<int64_t>(pkt->pts);
  w.write<int64_t>(pkt->dts);
  w.write<int32_t>(pkt->stream_index);
  w.write<int32_t>(pkt->flags);
  w.write<int64_t>(pkt->duration);
  w.write<int64_t>(pkt->pos);
#if LIBAVCODEC_VERSION_MAJOR >= 59
  w.write<int32_t>(pkt->time_base.num);
  w.write<int32_t>(pkt->time_base.den);
#else
  w.write<int32_t>(0);
  w.write<int32_t>(1);
#endif
  w.write_payload(pkt->data, pkt->size);

  w.write<int32_t>(pkt->side_data_elems);
  for (int i = 0; i < pkt->side_data_elems; ++i) {
    w.write<int32_t>(static_cast<int32_t>(pkt->side_data[i].type));
    w.write_bytes(pkt->side_data[i].data, pkt->side_data[i].size);
  }
}

Rational read_packet_time_base(ByteReader& r) {
  return Rational{r.read<int32_t>(), r.read<int32_t>()};
}

AVPacket* deserialize_packet(ByteReader& r) {
  detail::AVPacketPtr pkt(av_packet_alloc());
  if (!pkt) {
    throw std::runtime_error("Failed to allocate AVPacket");
  }

  auto pts = r.read<int64_t>();
  auto dts = r.read<int64_t>();
  auto stream_index = r.read<int32_t>();
  auto flags = r.read<int32_t>();
  auto duration = r.read<int64_t>();
  auto pos = r.read<int64_t>();
#if LIBAVCODEC_VERSION_MAJOR >= 59
  const auto packet_time_base = read_packet_time_base(r);
#else
  (void)read_packet_time_base(r);
#endif

  auto data = r.read_payload();
  if (!data.empty()) {
    if (av_new_packet(pkt.get(), static_cast<int>(data.size())) < 0) {
      throw std::runtime_error("Failed to allocate packet data");
    }
    std::memcpy(pkt->data, data.data(), data.size());
  }

  pkt->pts = pts;
  pkt->dts = dts;
  pkt->stream_index = stream_index;
  pkt->flags = flags;
  pkt->duration = duration;
  pkt->pos = pos;
#if LIBAVCODEC_VERSION_MAJOR >= 59
  pkt->time_base = {packet_time_base.num, packet_time_base.den};
#endif

  auto num_side_data = r.read<int32_t>();
  for (int32_t i = 0; i < num_side_data; ++i) {
    auto type = static_cast<AVPacketSideDataType>(r.read<int32_t>());
    auto sd_data = r.read_bytes();
    auto* sd = av_packet_new_side_data(
        pkt.get(), type, static_cast<int>(sd_data.size()));
    if (!sd) {
      throw std::runtime_error("Failed to allocate packet side data");
    }
    std::memcpy(sd, sd_data.data(), sd_data.size());
  }

  return pkt.release();
}

// Like deserialize_packet, but the payload is a non-owning view into the
// reader's buffer: pkt->data points into it and pkt->buf stays NULL. Side data
// is still copied (owned). The caller must keep the buffer alive for the
// packet's life.
AVPacket* deserialize_view_packet(ByteReader& r) {
  detail::AVPacketPtr pkt(av_packet_alloc());
  if (!pkt) {
    throw std::runtime_error("Failed to allocate AVPacket");
  }

  auto pts = r.read<int64_t>();
  auto dts = r.read<int64_t>();
  auto stream_index = r.read<int32_t>();
  auto flags = r.read<int32_t>();
  auto duration = r.read<int64_t>();
  auto pos = r.read<int64_t>();
#if LIBAVCODEC_VERSION_MAJOR >= 59
  const auto packet_time_base = read_packet_time_base(r);
#else
  (void)read_packet_time_base(r);
#endif

  auto [data_ptr, size] = r.view_payload();
  if (size > 0) {
    // Non-owning view: point at the buffer and leave buf == NULL so FFmpeg
    // treats the data as unreferenced (clones/refs deep-copy).
    pkt->data = const_cast<uint8_t*>(data_ptr);
    pkt->size = size;
  }

  pkt->pts = pts;
  pkt->dts = dts;
  pkt->stream_index = stream_index;
  pkt->flags = flags;
  pkt->duration = duration;
  pkt->pos = pos;
#if LIBAVCODEC_VERSION_MAJOR >= 59
  pkt->time_base = {packet_time_base.num, packet_time_base.den};
#endif

  auto num_side_data = r.read<int32_t>();
  for (int32_t i = 0; i < num_side_data; ++i) {
    auto type = static_cast<AVPacketSideDataType>(r.read<int32_t>());
    auto sd_data = r.read_bytes();
    auto* sd = av_packet_new_side_data(
        pkt.get(), type, static_cast<int>(sd_data.size()));
    if (!sd) {
      throw std::runtime_error("Failed to allocate packet side data");
    }
    std::memcpy(sd, sd_data.data(), sd_data.size());
  }

  return pkt.release();
}

void serialize_codec_parameters(ByteWriter& w, const AVCodecParameters* par) {
  w.write<int32_t>(static_cast<int32_t>(par->codec_type));
  w.write<int32_t>(static_cast<int32_t>(par->codec_id));
  w.write<uint32_t>(par->codec_tag);
  w.write<int32_t>(par->format);
  w.write<int64_t>(par->bit_rate);
  w.write<int32_t>(par->bits_per_coded_sample);
  w.write<int32_t>(par->bits_per_raw_sample);
  w.write<int32_t>(par->profile);
  w.write<int32_t>(par->level);
  w.write<int32_t>(par->width);
  w.write<int32_t>(par->height);
  w.write<int32_t>(par->sample_aspect_ratio.num);
  w.write<int32_t>(par->sample_aspect_ratio.den);
#if LIBAVCODEC_VERSION_MAJOR >= 60
  w.write<int32_t>(par->framerate.num);
  w.write<int32_t>(par->framerate.den);
#else
  w.write<int32_t>(0);
  w.write<int32_t>(1);
#endif
  w.write<int32_t>(par->field_order);
  w.write<int32_t>(par->color_range);
  w.write<int32_t>(par->color_primaries);
  w.write<int32_t>(par->color_trc);
  w.write<int32_t>(par->color_space);
  w.write<int32_t>(par->chroma_location);
  w.write<int32_t>(par->video_delay);
  w.write<int32_t>(par->sample_rate);
  w.write<int32_t>(par->block_align);
  w.write<int32_t>(par->frame_size);
  w.write<int32_t>(par->initial_padding);
  w.write<int32_t>(par->trailing_padding);
  w.write<int32_t>(par->seek_preroll);

  // Channel layout
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 17, 100)
  w.write<int32_t>(static_cast<int32_t>(par->ch_layout.order));
  w.write<int32_t>(par->ch_layout.nb_channels);
  if (par->ch_layout.order == AV_CHANNEL_ORDER_NATIVE ||
      par->ch_layout.order == AV_CHANNEL_ORDER_AMBISONIC) {
    w.write<uint64_t>(par->ch_layout.u.mask);
  } else if (par->ch_layout.order == AV_CHANNEL_ORDER_CUSTOM) {
    for (int i = 0; i < par->ch_layout.nb_channels; ++i) {
      if (par->ch_layout.u.map[i].opaque) {
        throw std::runtime_error(
            "Cannot serialize AVChannelCustom with non-NULL opaque pointer");
      }
      w.write<int32_t>(static_cast<int32_t>(par->ch_layout.u.map[i].id));
      w.write_raw(par->ch_layout.u.map[i].name, 16);
    }
  }
#else
  w.write<int32_t>(par->channels);
  w.write<uint64_t>(par->channel_layout);
#endif

  // Extradata
  w.write_bytes(par->extradata, par->extradata_size);

  // Coded side data (available in FFmpeg 6.1+ / libavcodec 60.31+)
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 31, 102)
  w.write<int32_t>(par->nb_coded_side_data);
  for (int i = 0; i < par->nb_coded_side_data; ++i) {
    w.write<int32_t>(static_cast<int32_t>(par->coded_side_data[i].type));
    w.write_bytes(par->coded_side_data[i].data, par->coded_side_data[i].size);
  }
#else
  w.write<int32_t>(0);
#endif
}

AVCodecParameters* deserialize_codec_parameters(ByteReader& r) {
  detail::AVCodecParametersPtr par(avcodec_parameters_alloc());
  if (!par) {
    throw std::runtime_error("Failed to allocate AVCodecParameters");
  }

  par->codec_type = static_cast<AVMediaType>(r.read<int32_t>());
  par->codec_id = static_cast<AVCodecID>(r.read<int32_t>());
  par->codec_tag = r.read<uint32_t>();
  par->format = r.read<int32_t>();
  par->bit_rate = r.read<int64_t>();
  par->bits_per_coded_sample = r.read<int32_t>();
  par->bits_per_raw_sample = r.read<int32_t>();
  par->profile = r.read<int32_t>();
  par->level = r.read<int32_t>();
  par->width = r.read<int32_t>();
  par->height = r.read<int32_t>();
  par->sample_aspect_ratio.num = r.read<int32_t>();
  par->sample_aspect_ratio.den = r.read<int32_t>();
#if LIBAVCODEC_VERSION_MAJOR >= 60
  par->framerate.num = r.read<int32_t>();
  par->framerate.den = r.read<int32_t>();
#else
  r.read<int32_t>(); // framerate.num (not available in this version)
  r.read<int32_t>(); // framerate.den
#endif
  par->field_order = static_cast<AVFieldOrder>(r.read<int32_t>());
  par->color_range = static_cast<AVColorRange>(r.read<int32_t>());
  par->color_primaries = static_cast<AVColorPrimaries>(r.read<int32_t>());
  par->color_trc =
      static_cast<AVColorTransferCharacteristic>(r.read<int32_t>());
  par->color_space = static_cast<AVColorSpace>(r.read<int32_t>());
  par->chroma_location = static_cast<AVChromaLocation>(r.read<int32_t>());
  par->video_delay = r.read<int32_t>();
  par->sample_rate = r.read<int32_t>();
  par->block_align = r.read<int32_t>();
  par->frame_size = r.read<int32_t>();
  par->initial_padding = r.read<int32_t>();
  par->trailing_padding = r.read<int32_t>();
  par->seek_preroll = r.read<int32_t>();

  // Channel layout
#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 17, 100)
  par->ch_layout.order = static_cast<AVChannelOrder>(r.read<int32_t>());
  par->ch_layout.nb_channels = r.read<int32_t>();
  if (par->ch_layout.order == AV_CHANNEL_ORDER_NATIVE ||
      par->ch_layout.order == AV_CHANNEL_ORDER_AMBISONIC) {
    par->ch_layout.u.mask = r.read<uint64_t>();
  } else if (par->ch_layout.order == AV_CHANNEL_ORDER_CUSTOM) {
    par->ch_layout.u.map = static_cast<AVChannelCustom*>(
        av_calloc(par->ch_layout.nb_channels, sizeof(AVChannelCustom)));
    if (!par->ch_layout.u.map) {
      throw std::runtime_error("Failed to allocate channel map");
    }
    for (int i = 0; i < par->ch_layout.nb_channels; ++i) {
      par->ch_layout.u.map[i].id = static_cast<AVChannel>(r.read<int32_t>());
      r.read_raw(par->ch_layout.u.map[i].name, 16);
      par->ch_layout.u.map[i].opaque = nullptr;
    }
  }
#else
  par->channels = r.read<int32_t>();
  par->channel_layout = r.read<uint64_t>();
#endif

  // Extradata
  auto extradata = r.read_bytes();
  if (!extradata.empty()) {
    par->extradata = static_cast<uint8_t*>(
        av_mallocz(extradata.size() + AV_INPUT_BUFFER_PADDING_SIZE));
    if (!par->extradata) {
      throw std::runtime_error("Failed to allocate extradata");
    }
    std::memcpy(par->extradata, extradata.data(), extradata.size());
    par->extradata_size = static_cast<int>(extradata.size());
  }

  // Coded side data (available in FFmpeg 6.1+ / libavcodec 60.31+)
  auto nb_coded_side_data = r.read<int32_t>();
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 31, 102)
  par->nb_coded_side_data = nb_coded_side_data;
  if (nb_coded_side_data > 0) {
    par->coded_side_data = static_cast<AVPacketSideData*>(
        av_calloc(nb_coded_side_data, sizeof(AVPacketSideData)));
    if (!par->coded_side_data) {
      throw std::runtime_error("Failed to allocate coded side data");
    }
    for (int32_t i = 0; i < nb_coded_side_data; ++i) {
      par->coded_side_data[i].type =
          static_cast<AVPacketSideDataType>(r.read<int32_t>());
      auto sd_data = r.read_bytes();
      par->coded_side_data[i].size = sd_data.size();
      par->coded_side_data[i].data =
          static_cast<uint8_t*>(av_malloc(sd_data.size()));
      if (!par->coded_side_data[i].data) {
        throw std::runtime_error("Failed to allocate coded side data payload");
      }
      std::memcpy(par->coded_side_data[i].data, sd_data.data(), sd_data.size());
    }
  }
#else
  // Older FFmpeg versions don't have coded_side_data on AVCodecParameters.
  // Just consume the data from the stream.
  for (int32_t i = 0; i < nb_coded_side_data; ++i) {
    r.read<int32_t>(); // type
    r.read_bytes(); // data
  }
#endif

  return par.release();
}

} // namespace

////////////////////////////////////////////////////////////////////////////////
// Serialization implementation
////////////////////////////////////////////////////////////////////////////////

template <MediaType media>
std::vector<uint8_t> serialize_packets(const Packets<media>& packets) {
  std::vector<uint8_t> buf;
  ByteWriter w(buf);

  w.write<uint32_t>(SERIALIZATION_MAGIC);
  w.write<uint8_t>(SERIALIZATION_VERSION);
  w.write<uint8_t>(static_cast<uint8_t>(media));

  w.write_string(packets.src);
  w.write<int32_t>(packets.stream_index);
  w.write<int32_t>(packets.time_base.num);
  w.write<int32_t>(packets.time_base.den);

  // Timestamp
  w.write<uint8_t>(packets.timestamp.has_value() ? 1 : 0);
  if (packets.timestamp) {
    auto [start, end] = *packets.timestamp;
    w.write<int32_t>(start.num);
    w.write<int32_t>(start.den);
    w.write<int32_t>(end.num);
    w.write<int32_t>(end.den);
  }

  // Codec
  w.write<uint8_t>(packets.codec.has_value() ? 1 : 0);
  if (packets.codec) {
    const auto* parameters = detail::get_codecpar(*packets.codec);
    if (!parameters) {
      throw std::runtime_error(
          "Cannot serialize Codec with null codec parameters");
    }
    auto tb = packets.codec->get_time_base();
    auto fr = packets.codec->get_frame_rate();
    w.write<int32_t>(tb.num);
    w.write<int32_t>(tb.den);
    w.write<int32_t>(fr.num);
    w.write<int32_t>(fr.den);
    serialize_codec_parameters(w, parameters);
  }

  // Packets
  const auto& pkts = detail::get_packets(packets.pkts);
  w.write<int32_t>(static_cast<int32_t>(pkts.size()));
  for (const auto* pkt : pkts) {
    serialize_packet(w, pkt);
  }

  return buf;
}

// Read everything up to (but not including) the packet count: the header,
// src/stream_index/time_base, timestamp and codec. Shared by the copy and view
// deserializers; leaves `r` positioned at the int32 packet count.
template <MediaType media>
static std::unique_ptr<Packets<media>> read_packets_header(ByteReader& r) {
  auto magic = r.read<uint32_t>();
  if (magic != SERIALIZATION_MAGIC) {
    throw std::runtime_error("Invalid serialization magic number");
  }
  auto version = r.read<uint8_t>();
  if (version != SERIALIZATION_VERSION) {
    throw std::runtime_error(
        detail::format(
            "Unsupported serialization version: {}",
            static_cast<int>(version)));
  }
  auto media_type = static_cast<MediaType>(r.read<uint8_t>());
  if (media_type != media) {
    throw std::runtime_error("Media type mismatch during deserialization");
  }

  auto result = std::make_unique<Packets<media>>();
  result->id = 0;
  result->src = r.read_string();
  result->stream_index = r.read<int32_t>();
  result->time_base.num = r.read<int32_t>();
  result->time_base.den = r.read<int32_t>();

  // Timestamp
  auto has_timestamp = r.read<uint8_t>();
  if (has_timestamp) {
    Rational start{}, end{};
    start.num = r.read<int32_t>();
    start.den = r.read<int32_t>();
    end.num = r.read<int32_t>();
    end.den = r.read<int32_t>();
    result->timestamp = TimeWindow{start, end};
  }

  // Codec
  auto has_codec = r.read<uint8_t>();
  if (has_codec) {
    Rational tb{}, fr{};
    tb.num = r.read<int32_t>();
    tb.den = r.read<int32_t>();
    fr.num = r.read<int32_t>();
    fr.den = r.read<int32_t>();
    auto* par = deserialize_codec_parameters(r);
    result->codec.emplace(detail::make_codec<media>(par, tb, fr));
    avcodec_parameters_free(&par);
  }

  return result;
}

template <MediaType media>
std::unique_ptr<Packets<media>> deserialize_packets(
    std::span<const uint8_t> data) {
  ByteReader r(data);
  auto result = read_packets_header<media>(r);

  auto num_packets = r.read<int32_t>();
  for (int32_t i = 0; i < num_packets; ++i) {
    detail::AVPacketPtr packet{deserialize_packet(r)};
    detail::push_packet(result->pkts, packet.get());
    (void)packet.release();
  }

  return result;
}

template <MediaType media>
std::unique_ptr<Packets<media>> deserialize_packets_view(
    std::span<const uint8_t> data) {
  ByteReader r(data);
  auto result = read_packets_header<media>(r);

  auto num_packets = r.read<int32_t>();
  for (int32_t i = 0; i < num_packets; ++i) {
    detail::AVPacketPtr packet{deserialize_view_packet(r)};
    detail::push_packet(result->pkts, packet.get());
    (void)packet.release();
  }
  result->is_view = true;

  return result;
}

template std::vector<uint8_t> serialize_packets(const AudioPackets&);
template std::vector<uint8_t> serialize_packets(const VideoPackets&);
template std::vector<uint8_t> serialize_packets(const ImagePackets&);

template std::unique_ptr<AudioPackets> deserialize_packets<MediaType::Audio>(
    std::span<const uint8_t>);
template std::unique_ptr<VideoPackets> deserialize_packets<MediaType::Video>(
    std::span<const uint8_t>);
template std::unique_ptr<ImagePackets> deserialize_packets<MediaType::Image>(
    std::span<const uint8_t>);

template std::unique_ptr<AudioPackets>
    deserialize_packets_view<MediaType::Audio>(std::span<const uint8_t>);
template std::unique_ptr<VideoPackets>
    deserialize_packets_view<MediaType::Video>(std::span<const uint8_t>);
template std::unique_ptr<ImagePackets>
    deserialize_packets_view<MediaType::Image>(std::span<const uint8_t>);

} // namespace spdl::core
