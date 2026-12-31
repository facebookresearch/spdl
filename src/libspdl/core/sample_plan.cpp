/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/sample_plan.h>

#include <libspdl/core/rational_utils.h>

#include "libspdl/core/detail/format.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <tuple>

namespace spdl::core {
namespace {

// What the start of a packet carries, for starting a new bitstream at it.
struct PacketStart {
  // The parameter sets (H.264 and HEVC, in Annex B) or the sequence header
  // (AV1) before its first picture: the parser of a new bitstream has no
  // other source of them.
  std::vector<std::string_view> parameter_sets;
  // It has all the kinds of them the codec needs (VP9 needs none).
  bool complete = false;
  // Its picture is an IDR picture (always for VP9 and AV1 keyframes).
  bool idr = false;
};

PacketStart scan_av1(const uint8_t* data, size_t size) {
  // Low overhead bitstream format: each OBU has a size field.
  PacketStart ret{.parameter_sets = {}, .idr = true};
  size_t pos = 0;
  while (pos < size) {
    const uint8_t header = data[pos];
    const int type = (header >> 3) & 15;
    if (!(header & 2) || type == 3 || type == 6) {
      // No size field, or the first frame (header) OBU.
      break;
    }
    pos += 1 + ((header >> 2) & 1);
    if (pos >= size) {
      break;
    }
    uint64_t length = 0;
    for (int shift = 0; pos < size; shift += 7) {
      const uint8_t byte = data[pos++];
      length |= uint64_t(byte & 0x7f) << shift;
      if (!(byte & 0x80) || shift > 49) {
        break;
      }
    }
    if (length > size - pos) {
      break;
    }
    if (type == 1 && length > 0) {
      ret.parameter_sets.emplace_back(
          reinterpret_cast<const char*>(data + pos), length);
      ret.complete = true;
    }
    pos += length;
  }
  return ret;
}

PacketStart scan_annex_b(bool hevc, const uint8_t* data, size_t size) {
  PacketStart ret;
  bool vps = !hevc, sps = false, pps = false;
  // The start of the current NAL unit's payload (after the start code).
  std::optional<size_t> nal;
  const auto end_nal = [&](size_t end) {
    while (end > *nal && data[end - 1] == 0) {
      --end;
    }
    ret.parameter_sets.emplace_back(
        reinterpret_cast<const char*>(data + *nal), end - *nal);
  };
  for (size_t i = 0; i + 3 < size; ++i) {
    if (data[i] || data[i + 1] || data[i + 2] != 1) {
      continue;
    }
    if (nal) {
      end_nal(i);
      nal.reset();
    }
    const uint8_t header = data[i + 3];
    const int type = hevc ? (header >> 1) & 63 : header & 31;
    if (hevc ? type < 32 : (type >= 1 && type <= 5)) {
      // The first slice: the parameter sets come before it.
      ret.complete = vps && sps && pps;
      ret.idr = hevc ? type == 19 || type == 20 : type == 5;
      return ret;
    }
    const bool parameter_set =
        hevc ? type >= 32 && type <= 34 : type == 7 || type == 8;
    if (parameter_set) {
      vps |= hevc && type == 32;
      sps |= type == (hevc ? 33 : 7);
      pps |= type == (hevc ? 34 : 8);
      nal = i + 3;
    }
    i += 3;
  }
  ret.parameter_sets.clear();
  return ret;
}

PacketStart scan_packet(CodecID codec, const uint8_t* data, size_t size) {
  switch (codec) {
    case CodecID::VP9:
      return PacketStart{.parameter_sets = {}, .complete = true, .idr = true};
    case CodecID::AV1:
      return scan_av1(data, size);
    case CodecID::H264:
    case CodecID::HEVC:
      return scan_annex_b(codec == CodecID::HEVC, data, size);
    default:
      return {};
  }
}

// How decoding can start at a group's keyframe as a new bitstream.
enum class Start {
  // Its packet lacks parameter sets that the packets before it defined (by
  // content, so an update is also missing), which its pictures can refer to.
  No,
  // Not an IDR picture (e.g. an HEVC CRA or BLA picture). Starting there
  // drops its leading (RASL) pictures, which refer to the previous group, and
  // NVDEC then outputs the keyframe with the wrong timestamp. Start at the
  // previous keyframe.
  AfterPrevious,
  Yes,
};

// The start of each group, from the parameter sets of all the packets up to
// its keyframe.
std::vector<Start> get_starts(
    CodecID codec,
    const std::vector<RawPacketData>& data,
    const std::vector<std::tuple<size_t, size_t, size_t>>& groups) {
  std::vector<Start> ret;
  std::set<std::string_view> defined;
  size_t g = 0;
  for (size_t i = 0; i < data.size() && g < groups.size(); ++i) {
    auto start = scan_packet(codec, data[i].data, (size_t)data[i].size);
    if (i == std::get<0>(groups[g])) {
      const std::set<std::string_view> carried(
          start.parameter_sets.begin(), start.parameter_sets.end());
      const bool covered = std::includes(
          carried.begin(), carried.end(), defined.begin(), defined.end());
      ret.push_back(
          !(start.complete && covered) ? Start::No
              : start.idr              ? Start::Yes
                                       : Start::AfterPrevious);
      ++g;
    }
    defined.insert(start.parameter_sets.begin(), start.parameter_sets.end());
  }
  return ret;
}

} // namespace

// With `frame_indices`, decode only the decoding groups (keyframe to
// keyframe) that hold a selected frame, as `sample_decode_video` does on the
// CPU. A frame belongs to the group of the last keyframe that does not come
// after it in presentation order, so a leading picture (decoded after a
// keyframe but presented before it) belongs to the previous group, whose
// packets include it. Consecutive groups are decoded as one range. Left unset
// (all packets are decoded) when every group is needed, or when timestamps
// cannot identify the frames.
std::optional<SamplePlan> plan_sample_decode(
    const VideoPackets& packets,
    const std::vector<int64_t>& frame_indices) {
  std::vector<RawPacketData> data;
  std::vector<int64_t> pts;
  for (auto pkt : packets.pkts.iter_data()) {
    if (pkt.pts == std::numeric_limits<int64_t>::min()) {
      return std::nullopt;
    }
    pts.push_back(pkt.pts);
    data.push_back(pkt);
  }
  std::vector<int64_t> window;
  // The frames of decode-only packets are not output.
  for (const auto& pkt : data) {
    if (!pkt.decode_only &&
        (!packets.timestamp ||
         is_within_window(
             to_rational(pkt.pts, packets.time_base),
             std::get<0>(*packets.timestamp),
             std::get<1>(*packets.timestamp)))) {
      window.push_back(pkt.pts);
    }
  }
  std::sort(window.begin(), window.end());
  if (std::adjacent_find(window.begin(), window.end()) != window.end()) {
    return std::nullopt;
  }
  std::vector<int64_t> selected;
  for (int64_t i : frame_indices) {
    if ((size_t)i >= window.size()) {
      // Out of range: the clip fails after decoding as usual.
      return std::nullopt;
    }
    selected.push_back(window[i]);
  }
  const auto groups = get_decoding_groups(packets);
  if (groups.size() < 2) {
    return std::nullopt;
  }
  // A clip that starts at a picture other than an IDR picture outputs fewer
  // frames than packets (e.g. without the leading pictures of a CRA), so
  // timestamps of packets do not identify the output frames.
  // Whether each group can start a bitstream depends only on the packets:
  // computed once per packets object (and its copies).
  const auto codec_id = packets.codec->get_codec_id();
  std::string key = detail::format("sample_starts:{}:", int(codec_id));
  key.append(
      reinterpret_cast<const char*>(groups.data()),
      groups.size() * sizeof(groups[0]));
  // Keep the starts alive here: the cache may drop them.
  const auto cached = std::static_pointer_cast<const std::vector<Start>>(
      packets.pkts.get_cached(key, [&] {
        return std::make_shared<const std::vector<Start>>(
            get_starts(codec_id, data, groups));
      }));
  const auto& starts = *cached;
  if (starts.size() != groups.size() || starts[0] != Start::Yes) {
    return std::nullopt;
  }
  std::vector<int64_t> keys;
  for (const auto& [start, end, num_invalid] : groups) {
    if (!keys.empty() && pts[start] <= keys.back()) {
      return std::nullopt;
    }
    keys.push_back(pts[start]);
  }
  std::vector<bool> needed(groups.size());
  // The group of each selected frame (sorted, as `selected` is).
  std::vector<size_t> selected_groups;
  for (int64_t p : selected) {
    const size_t g =
        std::upper_bound(keys.begin() + 1, keys.end(), p) - (keys.begin() + 1);
    needed[g] = true;
    selected_groups.push_back(g);
  }
  // Decoding a group that cannot start at its keyframe starts at an earlier
  // group's keyframe.
  std::vector<bool> decoded = needed;
  for (size_t g = groups.size() - 1; g > 0; --g) {
    if (!decoded[g]) {
      continue;
    }
    switch (starts[g]) {
      case Start::No:
        decoded[g - 1] = true;
        break;
      case Start::AfterPrevious:
        // Only the frames of a needed group must be output correctly.
        decoded[g - 1] = decoded[g - 1] || needed[g];
        break;
      case Start::Yes:
        break;
    }
  }
  std::vector<std::pair<size_t, size_t>> ranges;
  // The last group of each range.
  std::vector<size_t> last_groups;
  for (size_t g = 0; g < groups.size(); ++g) {
    if (!decoded[g]) {
      continue;
    }
    const auto [start, end, num_invalid] = groups[g];
    if (!ranges.empty() && start <= ranges.back().second) {
      ranges.back().second = (std::max)(ranges.back().second, end);
      last_groups.back() = g;
    } else {
      ranges.emplace_back(start, end);
      last_groups.push_back(g);
    }
  }
  std::vector<size_t> range_frames(ranges.size());
  for (size_t r = 0, k = 0; r < ranges.size(); ++r) {
    for (; k < selected_groups.size() && selected_groups[k] <= last_groups[r];
         ++k) {
      ++range_frames[r];
    }
  }
  // A range ends after the last packet of its selected frames: a picture
  // refers only to pictures decoded before it, so the later packets of the
  // range are not needed.
  for (size_t r = 0, k = 0; r < ranges.size(); ++r) {
    auto& [start, end] = ranges[r];
    size_t last = start;
    for (const size_t k_end = k + range_frames[r]; k < k_end; ++k) {
      for (size_t i = end; i > start; --i) {
        if (pts[i - 1] == selected[k]) {
          last = (std::max)(last, i);
          break;
        }
      }
    }
    if (last > start) {
      end = last;
    }
  }
  if (ranges.size() == 1 && ranges[0].first == 0 &&
      ranges[0].second == pts.size()) {
    return std::nullopt;
  }
  return SamplePlan{
      .ranges = std::move(ranges),
      .range_frames = std::move(range_frames),
      .selected_pts = std::move(selected)};
}

std::vector<size_t> sort_frame_indices(std::vector<int64_t>& frame_indices) {
  if (std::is_sorted(frame_indices.begin(), frame_indices.end())) {
    return {};
  }
  std::vector<size_t> slots(frame_indices.size());
  for (size_t i = 0; i < slots.size(); ++i) {
    slots[i] = i;
  }
  std::stable_sort(slots.begin(), slots.end(), [&](size_t a, size_t b) {
    return frame_indices[a] < frame_indices[b];
  });
  std::vector<int64_t> sorted(frame_indices.size());
  for (size_t n = 0; n < slots.size(); ++n) {
    sorted[n] = frame_indices[slots[n]];
  }
  frame_indices = std::move(sorted);
  return slots;
}

} // namespace spdl::core
