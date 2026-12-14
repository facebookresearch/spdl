/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvdec/decoders.h>

#include <libspdl/core/rational_utils.h>

#include <libspdl/core/packets.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/event.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/codec.h"
#include "libspdl/cuda/nvdec/detail/decoder_pool.h"
#include "libspdl/cuda/nvdec/detail/job.h"
#include "libspdl/cuda/nvdec/detail/lane.h"
#include "libspdl/cuda/nvdec/detail/stream.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <set>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

namespace spdl::cuda {
namespace detail {
namespace {
// The teardowns started by `shutdown(false)` that have not finished.
struct BackgroundTeardowns {
  std::mutex mutex;
  std::condition_variable cv;
  int running = 0;
};

// Never destroyed, so that teardown threads can use it during process exit.
BackgroundTeardowns& background_teardowns() {
  static auto* teardowns = new BackgroundTeardowns();
  return *teardowns;
}

// Counts one background teardown for as long as it exists. Held by the
// teardown thread's function, so the count also drops when the thread cannot
// be created.
class TeardownToken {
  BackgroundTeardowns* teardowns_;

 public:
  TeardownToken() : teardowns_{&background_teardowns()} {
    std::lock_guard<std::mutex> lock{teardowns_->mutex};
    ++teardowns_->running;
  }
  TeardownToken(TeardownToken&& other) noexcept
      : teardowns_{std::exchange(other.teardowns_, nullptr)} {}
  TeardownToken(const TeardownToken&) = delete;
  TeardownToken& operator=(const TeardownToken&) = delete;
  TeardownToken& operator=(TeardownToken&&) = delete;
  ~TeardownToken() {
    if (teardowns_ == nullptr) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock{teardowns_->mutex};
      --teardowns_->running;
    }
    teardowns_->cv.notify_all();
  }
};

constexpr uintptr_t kPerThreadDefaultStream = 0x2;
constexpr int kLanesPerEngine = 2;

void check_frame_indices(const std::vector<int64_t>& indices) {
  for (size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] < 0 || (i > 0 && indices[i] < indices[i - 1])) {
      throw std::invalid_argument(
          "The frame indices must be non-negative and non-decreasing.");
    }
  }
}

void check_crop_and_scale(
    const CudaDecodeOptions& options,
    size_t width,
    size_t height) {
  const auto& c = options.crop;
  if (c.left < 0 || c.top < 0 || c.right < 0 || c.bottom < 0) {
    throw std::invalid_argument(
        core::detail::format(
            "The crop must be non-negative. Found: left={}, top={}, right={}, "
            "bottom={}",
            c.left,
            c.top,
            c.right,
            c.bottom));
  }
  if (static_cast<size_t>(c.left) + c.right >= width ||
      static_cast<size_t>(c.top) + c.bottom >= height) {
    throw std::invalid_argument(
        core::detail::format(
            "The crop (left={}, top={}, right={}, bottom={}) leaves no pixels "
            "of the {}x{} frame.",
            c.left,
            c.top,
            c.right,
            c.bottom,
            width,
            height));
  }
  for (const auto& [name, v] :
       {std::pair{"scale_width", options.scale_width},
        std::pair{"scale_height", options.scale_height}}) {
    if (v != -1 && (v <= 0 || v % 2)) {
      throw std::invalid_argument(
          core::detail::format(
              "`{}` must be positive and even, or -1. Found: {}", name, v));
    }
  }
  if (options.odd_size == OddSize::Error) {
    for (const auto& [name, scale, v] :
         {std::tuple{"width", options.scale_width, width - c.left - c.right},
          std::tuple{
              "height", options.scale_height, height - c.top - c.bottom}}) {
      if (scale <= 0 && v % 2) {
        throw std::invalid_argument(
            core::detail::format(
                "The output {} ({}) is odd. Crop one more pixel, or use "
                "`odd_size=\"crop\"`.",
                name,
                v));
      }
    }
  }
}

// The size of the output frames.
std::pair<size_t, size_t>
get_output_size(const CudaDecodeOptions& options, size_t width, size_t height) {
  const auto& c = options.crop;
  // An odd cropped size loses its last column or row (`OddSize::Crop`).
  const auto even = [](size_t v) { return v - v % 2; };
  return {
      options.scale_width > 0 ? static_cast<size_t>(options.scale_width)
                              : even(width - c.left - c.right),
      options.scale_height > 0 ? static_cast<size_t>(options.scale_height)
                               : even(height - c.top - c.bottom)};
}

// The number of packets with a timestamp in the time window, which bounds the
// number of frames the parser outputs within the window.
size_t count_frames(const spdl::core::VideoPackets& packets) {
  size_t ret = 0;
  if (!packets.timestamp) {
    for ([[maybe_unused]] auto pkt : packets.pkts.iter_data()) {
      ++ret;
    }
    return ret;
  }
  auto [start, end] = *packets.timestamp;
  for (auto pkt : packets.pkts.iter_data()) {
    if (spdl::core::is_within_window(
            spdl::core::to_rational(pkt.pts, packets.time_base), start, end)) {
      ++ret;
    }
  }
  return ret;
}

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
  PacketStart ret{.idr = true};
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

PacketStart
scan_packet(spdl::core::CodecID codec, const uint8_t* data, size_t size) {
  using spdl::core::CodecID;
  switch (codec) {
    case CodecID::VP9:
      return PacketStart{.complete = true, .idr = true};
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
    spdl::core::CodecID codec,
    const std::vector<spdl::core::RawPacketData>& data,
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

// With `frame_indices`, decode only the decoding groups (keyframe to
// keyframe) that hold a selected frame, as `sample_decode_video` does on the
// CPU. A frame belongs to the group of the last keyframe that does not come
// after it in presentation order, so a leading picture (decoded after a
// keyframe but presented before it) belongs to the previous group, whose
// packets include it. Consecutive groups are decoded as one range. Left unset
// (all packets are decoded) when every group is needed, or when timestamps
// cannot identify the frames.
void plan_ranges(DecodeJob& job) {
  const auto& packets = *job.packets;
  std::vector<spdl::core::RawPacketData> data;
  std::vector<int64_t> pts;
  for (auto pkt : packets.pkts.iter_data()) {
    if (pkt.pts == std::numeric_limits<int64_t>::min()) {
      return;
    }
    pts.push_back(pkt.pts);
    data.push_back(pkt);
  }
  std::vector<int64_t> window;
  for (int64_t p : pts) {
    if (!packets.timestamp ||
        spdl::core::is_within_window(
            spdl::core::to_rational(p, packets.time_base),
            std::get<0>(*packets.timestamp),
            std::get<1>(*packets.timestamp))) {
      window.push_back(p);
    }
  }
  std::sort(window.begin(), window.end());
  if (std::adjacent_find(window.begin(), window.end()) != window.end()) {
    return;
  }
  std::vector<int64_t> selected;
  for (int64_t i : job.frame_indices) {
    if ((size_t)i >= window.size()) {
      // Out of range: the clip fails after decoding as usual.
      return;
    }
    selected.push_back(window[i]);
  }
  const auto groups = spdl::core::get_decoding_groups(packets);
  if (groups.size() < 2) {
    return;
  }
  // A clip that starts at a picture other than an IDR picture outputs fewer
  // frames than packets (e.g. without the leading pictures of a CRA), so
  // timestamps of packets do not identify the output frames.
  const auto starts = get_starts(packets.codec->get_codec_id(), data, groups);
  if (starts.size() != groups.size() || starts[0] != Start::Yes) {
    return;
  }
  std::vector<int64_t> keys;
  for (const auto& [start, end, num_invalid] : groups) {
    if (!keys.empty() && pts[start] <= keys.back()) {
      return;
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
  if (ranges.size() == 1 && ranges[0].first == 0 &&
      ranges[0].second == pts.size()) {
    return;
  }
  job.ranges = std::move(ranges);
  job.range_frames = std::move(range_frames);
  job.selected_pts = std::move(selected);
}

// Split a clip whose ranges can be decoded independently into at most
// `max_parts` parts, one per lane, each with consecutive ranges and about the
// same number of packets. The parts write their frames into the clip's output
// at their slots, so the output is the same as decoding the clip on one lane.
std::vector<DecodeJobPtr> split_clip(DecodeJobPtr clip, size_t max_parts) {
  const auto& ranges = clip->ranges;
  const size_t num_parts = (std::min)(ranges.size(), max_parts);
  size_t total = 0;
  for (const auto& [start, end] : ranges) {
    total += end - start;
  }
  auto split = std::make_shared<SplitClip>();
  split->pts.resize(clip->selected_pts.size());
  std::vector<DecodeJobPtr> parts;
  size_t r = 0, slot = 0, packets = 0;
  for (size_t p = 0; p < num_parts; ++p) {
    // Take ranges until this part has its share of the packets, leaving at
    // least one range for each later part.
    const size_t target = total * (p + 1) / num_parts;
    const size_t r0 = r;
    size_t frames = 0;
    do {
      packets += ranges[r].second - ranges[r].first;
      frames += clip->range_frames[r];
      ++r;
    } while (r < ranges.size() - (num_parts - p - 1) && packets < target);
    auto part = std::make_shared<DecodeJob>(
        nullptr,
        clip->format,
        clip->consumer_stream,
        clip->width,
        clip->height,
        frames,
        std::nullopt);
    part->ranges.assign(ranges.begin() + r0, ranges.begin() + r);
    part->range_frames.assign(
        clip->range_frames.begin() + r0, clip->range_frames.begin() + r);
    part->selected_pts.assign(
        clip->selected_pts.begin() + slot,
        clip->selected_pts.begin() + slot + frames);
    part->frame_indices.assign(
        clip->frame_indices.begin() + slot,
        clip->frame_indices.begin() + slot + frames);
    part->crop = clip->crop;
    part->scale_width = clip->scale_width;
    part->scale_height = clip->scale_height;
    part->odd_size = clip->odd_size;
    part->color_matrix = clip->color_matrix;
    part->color_range = clip->color_range;
    part->container_color = clip->container_color;
    part->alloc_event = clip->alloc_event;
    part->split = split;
    part->first_slot = slot;
    slot += frames;
    parts.push_back(std::move(part));
  }
  split->remaining = parts.size();
  split->clip = std::move(clip);
  return parts;
}

// Throws for codecs NVDEC cannot decode.
void check_codec(const spdl::core::VideoCodec& codec) {
  switch (codec.get_codec_id()) {
    case spdl::core::CodecID::MPEG1VIDEO:
    case spdl::core::CodecID::MPEG2VIDEO:
    case spdl::core::CodecID::WMV3:
    case spdl::core::CodecID::VC1:
    case spdl::core::CodecID::H264:
    case spdl::core::CodecID::HEVC:
    case spdl::core::CodecID::VP8:
    case spdl::core::CodecID::VP9:
    case spdl::core::CodecID::MJPEG:
    case spdl::core::CodecID::AV1:
      break;
    case spdl::core::CodecID::Unknown:
    case spdl::core::CodecID::MPEG4:
      throw NvDecUnsupportedStreamError(
          core::detail::format(
              "NVDEC decoding of codec \"{}\" is not supported.",
              codec.get_name()));
  }
}

// H.264 and HEVC packets must be in Annex B format.
void check_annex_b(
    const spdl::core::VideoPackets& packets,
    spdl::core::CodecID id,
    const std::string& codec_name) {
  if (id != spdl::core::CodecID::H264 && id != spdl::core::CodecID::HEVC) {
    return;
  }
  auto pkts = packets.pkts.iter_data();
  auto it = pkts.begin();
  if (it == pkts.end()) {
    return;
  }
  if (auto pkt = *it; !is_annex_b(
          std::string_view{
              reinterpret_cast<const char*>(pkt.data),
              static_cast<size_t>(pkt.size)})) {
    throw std::invalid_argument(
        core::detail::format(
            "The {0} packets are not in Annex B format. Demux them with "
            "`bsf=\"{0}_mp4toannexb\"`.",
            codec_name));
  }
}

// Check what can be checked before decoding. Throws for streams that cannot
// be decoded.
void check_packets(const spdl::core::VideoPackets& packets) {
  if (!packets.codec) {
    throw std::invalid_argument(
        "The packets must have codec information. Packets from streaming "
        "demuxing do not have it.");
  }
  check_codec(*packets.codec);
  check_annex_b(
      packets, packets.codec->get_codec_id(), packets.codec->get_name());
}

// The bit depth of a pixel format name, minus 8, if NVDEC supports it (8, 10
// or 12 bits): the trailing digits before "le"/"be" (yuv420p10le, gray12be,
// p010le), or 8 bits without them (yuv420p, gray) and for "nv12"/"nv21".
std::optional<unsigned int> parse_bit_depth_minus8(std::string_view name) {
  if (name.starts_with("nv")) {
    return 0;
  }
  if (name.ends_with("le") || name.ends_with("be")) {
    name.remove_suffix(2);
  }
  const auto pos = name.find_last_not_of("0123456789");
  const auto digits = name.substr(pos == std::string_view::npos ? 0 : pos + 1);
  if (digits.empty()) {
    return 0;
  }
  unsigned int depth = 0;
  std::from_chars(digits.data(), digits.data() + digits.size(), depth);
  if (depth == 8 || depth == 10 || depth == 12) {
    return depth - 8;
  }
  return std::nullopt;
}

// Map a pixel format name to the chroma format and bit depth of NVDEC.
std::optional<std::pair<cudaVideoChromaFormat, unsigned int>> parse_pix_fmt(
    std::string_view name) {
  const auto depth = parse_bit_depth_minus8(name);
  if (!depth) {
    return std::nullopt;
  }
  if (name.starts_with("gray")) {
    return std::pair{cudaVideoChromaFormat_Monochrome, *depth};
  }
  if (name.starts_with("yuv420") || name.starts_with("yuvj420") ||
      name.starts_with("nv12") || name.starts_with("p010")) {
    return std::pair{cudaVideoChromaFormat_420, *depth};
  }
  if (name.starts_with("yuv422") || name.starts_with("yuvj422")) {
    return std::pair{cudaVideoChromaFormat_422, *depth};
  }
  if (name.starts_with("yuv444") || name.starts_with("yuvj444")) {
    return std::pair{cudaVideoChromaFormat_444, *depth};
  }
  return std::nullopt;
}
} // namespace

////////////////////////////////////////////////////////////////////////////////
// CudaDecodersImpl
////////////////////////////////////////////////////////////////////////////////

class CudaDecodersImpl : public std::enable_shared_from_this<CudaDecodersImpl> {
  const CUDAConfig config_;
  // The same, for the streams (see `StreamState::config`).
  const std::shared_ptr<const CUDAConfig> shared_config_;
  const CudaDecodersOptions options_;

  std::mutex start_mutex_;
  bool started_ = false;
  bool shut_down_ = false;
  // Set once the teardown that follows `shut_down_` has finished.
  bool torn_down_ = false;
  std::condition_variable torn_down_cv_;

  // Created by `start`, in this order, and destroyed in reverse order.
  std::unique_ptr<DeviceState> device_;
  std::unique_ptr<Destroyer> destroyer_;
  std::unique_ptr<DecoderPool> pool_;
  JobQueue queue_;
  LaneCounters counters_;
  std::vector<std::unique_ptr<Lane>> lanes_;
  int engines_ = 0;
  // Open streams, whose decoders are taken back at shutdown.
  std::vector<std::weak_ptr<StreamState>> streams_;

  // Jobs finished by lanes. Released by caller threads (or, after a
  // background shutdown, by the shutdown thread), so that a lane never drops
  // the last reference to an output buffer: freeing one through a Python
  // allocator takes the GIL, which lanes must never wait for.
  std::mutex retired_mutex_;
  std::vector<DecodeJobPtr> retired_;

  void release_retired() {
    std::vector<DecodeJobPtr> jobs;
    {
      std::lock_guard<std::mutex> lock{retired_mutex_};
      jobs.swap(retired_);
    }
  }

  // The objects `start` creates. Destroyed in reverse order of creation.
  struct Resources {
    std::unique_ptr<DeviceState> device;
    std::unique_ptr<Destroyer> destroyer;
    std::unique_ptr<DecoderPool> pool;
    std::vector<std::unique_ptr<Lane>> lanes;
    std::vector<std::weak_ptr<StreamState>> streams;

    Resources() = default;
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;
    Resources(Resources&&) = default;
    Resources& operator=(Resources&&) = default;
    // Joins the lanes (the job queue must be closed), takes the decoders of
    // the open streams back, then hands the idle decoders to the destroyer
    // and waits for it.
    ~Resources() {
      lanes.clear();
      for (const auto& weak : streams) {
        if (auto stream = weak.lock()) {
          if (auto decoder = stream->reclaim(); decoder && pool) {
            pool->release(std::move(*decoder));
          }
        }
      }
      if (pool) {
        pool->clear();
      }
    }
  };

  Resources take_resources() {
    Resources r;
    r.device = std::move(device_);
    r.destroyer = std::move(destroyer_);
    r.pool = std::move(pool_);
    r.lanes.swap(lanes_);
    r.streams.swap(streams_);
    return r;
  }

  void teardown() {
    queue_.close();
    (void)take_resources();
  }

 public:
  CudaDecodersImpl(const CUDAConfig& config, const CudaDecodersOptions& options)
      : config_(config),
        shared_config_(std::make_shared<const CUDAConfig>(config)),
        options_(options) {
    if (options_.frames_in_flight == 0) {
      throw std::invalid_argument("`frames_in_flight` must be positive.");
    }
    if (options_.num_lanes && *options_.num_lanes <= 0) {
      throw std::invalid_argument("`num_lanes` must be positive.");
    }
    for (const auto& [w, h] : options_.size_buckets) {
      if (w <= 0 || h <= 0) {
        throw std::invalid_argument(
            core::detail::format(
                "Size buckets must be positive. Found: {}x{}", w, h));
      }
    }
  }

  ~CudaDecodersImpl() {
    teardown();
  }

  CudaDecodersImpl(const CudaDecodersImpl&) = delete;
  CudaDecodersImpl& operator=(const CudaDecodersImpl&) = delete;
  CudaDecodersImpl(CudaDecodersImpl&&) = delete;
  CudaDecodersImpl& operator=(CudaDecodersImpl&&) = delete;

  void start() {
    std::lock_guard<std::mutex> lock{start_mutex_};
    if (shut_down_) {
      throw std::runtime_error("The decoders have been shut down.");
    }
    if (started_) {
      return;
    }
    TRACE_EVENT("nvdec", "CudaDecoders::start");
    try {
      start_locked();
    } catch (...) {
      // Lanes that did start exit only when the queue closes, so a failed
      // start cannot be retried.
      shut_down_ = true;
      teardown();
      torn_down_ = true;
      throw;
    }
    started_ = true;
  }

  void start_locked() {
    device_ = std::make_unique<DeviceState>(config_.device_index);
    {
      CUDAContextPushGuard guard{config_.device_index};
      auto caps =
          device_->get_caps(cudaVideoCodec_H264, cudaVideoChromaFormat_420, 0);
      engines_ = std::max<int>(caps.nNumNVDECs, 1);
    }
    destroyer_ = std::make_unique<Destroyer>(device_->context());
    pool_ = std::make_unique<DecoderPool>(
        *destroyer_, options_.size_buckets, options_.max_memory_bytes);
    // A lane also spends time on the host per clip (parsing, waiting for
    // frames, setup), so one lane does not keep an engine busy on short clips.
    const int num_lanes =
        options_.num_lanes.value_or(kLanesPerEngine * engines_);
    for (int i = 0; i < num_lanes; ++i) {
      lanes_.push_back(
          std::make_unique<Lane>(
              *device_,
              *pool_,
              queue_,
              options_.frames_in_flight,
              [this](DecodeJobPtr job) {
                std::lock_guard<std::mutex> lock{retired_mutex_};
                retired_.push_back(std::move(job));
              },
              counters_));
    }
    // A lane whose CUDA setup failed takes no job, so fail the start instead
    // of running with fewer lanes than requested.
    for (const auto& lane : lanes_) {
      lane->wait_started();
    }
  }

  // A clip rejected at submission fails through its future, like decoding
  // errors.
  CudaFuture failed_job(
      std::exception_ptr error,
      std::optional<spdl::core::CompletionQueue> queue) {
    CudaFuture future{std::move(queue)};
    future.set_error(std::move(error));
    return future;
  }

  CudaFuture decode_future(
      spdl::core::VideoPacketsPtr packets,
      std::optional<spdl::core::CompletionQueue> queue,
      CudaDecodeOptions options) {
    release_retired();
    start();
    if (!packets) {
      throw std::invalid_argument("The packets must not be None.");
    }
    try {
      check_packets(*packets);
      check_frame_indices(options.frame_indices);
      check_crop_and_scale(
          options, packets->codec->get_width(), packets->codec->get_height());
    } catch (const NvDecUnsupportedStreamError&) {
      ++counters_.unsupported;
      ++counters_.failed;
      return failed_job(std::current_exception(), std::move(queue));
    } catch (...) {
      ++counters_.failed;
      return failed_job(std::current_exception(), std::move(queue));
    }
    const auto [width, height] = get_output_size(
        options, packets->codec->get_width(), packets->codec->get_height());
    size_t max_frames = std::max<size_t>(count_frames(*packets), 1);
    if (!options.frame_indices.empty()) {
      // A repeated index outputs its frame again.
      max_frames = options.frame_indices.size();
    }
    const auto format = options.format;
    auto job = std::make_shared<DecodeJob>(
        std::move(packets),
        format,
        config_.stream,
        width,
        height,
        max_frames,
        std::move(queue));
    job->frame_indices = std::move(options.frame_indices);
    if (!job->frame_indices.empty()) {
      plan_ranges(*job);
    }
    job->crop = options.crop;
    job->scale_width = options.scale_width;
    job->scale_height = options.scale_height;
    job->odd_size = options.odd_size;
    job->color_matrix = options.color_matrix;
    job->color_range = options.color_range;
    if (job->packets->codec) {
      job->container_color = job->packets->codec->get_color_tags();
    }
    job->output = cuda_buffer(
        get_output_shape(format, max_frames, width, height), config_);
    {
      CUDAContextPushGuard guard{config_.device_index};
      job->alloc_event = std::make_shared<ReadyEvent>(config_.device_index);
      job->alloc_event->record(reinterpret_cast<CUstream>(config_.stream));
    }
    auto future = job->future;
    // Spread the ranges of a clip over idle lanes, only when no clip waits.
    JobQueue::Split split;
    if (job->ranges.size() > 1) {
      split = [this](DecodeJobPtr clip, size_t idle) {
        ++counters_.split;
        return split_clip(std::move(clip), idle);
      };
    }
    if (!queue_.push(std::move(job), split)) {
      throw std::runtime_error("The decoders have been shut down.");
    }
    return future;
  }

  std::shared_ptr<StreamState> open_stream(
      const spdl::core::VideoCodec& codec,
      const CudaStreamOptions& options) {
    release_retired();
    start();
    check_codec(codec);
    CudaDecodeOptions clip_options{
        .format = options.format,
        .crop = options.crop,
        .scale_width = options.scale_width,
        .scale_height = options.scale_height,
        .odd_size = options.odd_size};
    check_crop_and_scale(clip_options, codec.get_width(), codec.get_height());
    auto stream = std::make_shared<StreamState>(
        codec.get_codec_id(),
        codec.get_name(),
        codec.get_color_tags(),
        options,
        shared_config_,
        [weak = weak_from_this()](PooledDecoder decoder) {
          if (auto impl = weak.lock()) {
            impl->give_back(std::move(decoder));
          }
        });
    std::lock_guard<std::mutex> lock{start_mutex_};
    if (shut_down_) {
      throw std::runtime_error("The decoders have been shut down.");
    }
    std::erase_if(streams_, [](const auto& w) { return w.expired(); });
    streams_.push_back(stream);
    return stream;
  }

  CudaStreamFuture push_chunk(
      const std::shared_ptr<StreamState>& stream,
      spdl::core::VideoPacketsPtr packets,
      std::optional<spdl::core::CompletionQueue> queue,
      bool flush) {
    release_retired();
    std::exception_ptr rejected;
    if (packets) {
      try {
        // Packets of streaming demuxing carry no codec; use the stream's.
        check_annex_b(*packets, stream->codec_id, stream->codec_name);
      } catch (...) {
        rejected = std::current_exception();
      }
    }
    auto job = std::make_shared<DecodeJob>(
        std::move(packets),
        stream->format,
        config_.stream,
        0,
        0,
        0,
        std::nullopt);
    job->crop = stream->crop;
    job->scale_width = stream->scale_width;
    job->scale_height = stream->scale_height;
    job->odd_size = stream->odd_size;
    job->color_matrix = stream->color_matrix;
    job->color_range = stream->color_range;
    job->container_color = stream->container_color;
    job->chunk = std::make_shared<StreamChunk>(stream, std::move(queue), flush);
    job->chunk->rejected = rejected;
    auto future = job->chunk->future;
    stream->submit(std::move(job), queue_);
    return future;
  }

  // A decoder of a stream destroyed before it was flushed.
  void give_back(PooledDecoder decoder) {
    std::lock_guard<std::mutex> lock{start_mutex_};
    if (pool_) {
      pool_->release(std::move(decoder));
      return;
    }
    // Shutting down: the pool is gone, destroy it here.
    CUDAContextPushGuard guard{config_.device_index};
    PooledDecoder discarded = std::move(decoder);
  }

  bool supports(const spdl::core::VideoCodec& codec) {
    start();
    cudaVideoCodec cdc;
    try {
      cdc = convert_codec_id(codec.get_codec_id());
    } catch (const std::domain_error&) {
      return false;
    }
    if (cdc == cudaVideoCodec_MPEG4) {
      return false;
    }
    auto fmt = parse_pix_fmt(codec.get_pix_fmt());
    if (!fmt || fmt->first == cudaVideoChromaFormat_444) {
      return false;
    }
    CUVIDDECODECAPS caps;
    {
      std::lock_guard<std::mutex> lock{start_mutex_};
      if (!device_) {
        throw std::runtime_error("The decoders have been shut down.");
      }
      CUDAContextPushGuard guard{config_.device_index};
      caps = device_->get_caps(cdc, fmt->first, fmt->second);
    }
    const unsigned w = codec.get_width(), h = codec.get_height();
    return caps.bIsSupported && w >= caps.nMinWidth && w <= caps.nMaxWidth &&
        h >= caps.nMinHeight && h <= caps.nMaxHeight &&
        ((w + 15) >> 4) * ((h + 15) >> 4) <= caps.nMaxMBCount &&
        (caps.nOutputFormatMask & (1 << cudaVideoSurfaceFormat_NV12));
  }

  spdl::core::DecodersStats stats() {
    release_retired();
    std::lock_guard<std::mutex> lock{start_mutex_};
    const int64_t now = steady_now_ns();
    int64_t idle_ns = counters_.idle_ns;
    for (const auto& lane : lanes_) {
      idle_ns += lane->pending_idle_ns(now);
    }
    const auto pool = pool_ ? pool_->stats() : DecoderPool::Stats{};
    return {
        .num_lanes = static_cast<int64_t>(lanes_.size()),
        .engines = engines_,
        .queued = static_cast<int64_t>(queue_.size()),
        .running = counters_.running,
        .clips = counters_.clips,
        .frames = counters_.frames,
        .failed = counters_.failed,
        .unsupported = counters_.unsupported,
        .skipped_pictures = counters_.skipped,
        .split_clips = counters_.split,
        .idle_ns = idle_ns,
        .queue_wait_ns = counters_.queue_wait_ns,
        .busy_ns = counters_.busy_ns,
        .sync_ns = counters_.sync_ns,
        .copy_wait_ns = counters_.copy_wait_ns,
        .setup_ns = counters_.setup_ns,
        .alloc_ns = pool.create_ns,
        .hits = pool.hits,
        .misses = pool.misses,
        .evictions = pool.evictions,
        .decoders = pool.decoders,
        .idle_decoders = pool.idle_decoders,
        .memory_bytes = pool.memory_bytes,
        .pending_destroys = destroyer_
            ? static_cast<int64_t>(destroyer_->pending())
            : int64_t{0},
        .destroy_ns = destroyer_ ? destroyer_->destroy_ns() : int64_t{0},
    };
  }

  // Returns whether the caller should run the teardown.
  bool is_shut_down() {
    std::lock_guard<std::mutex> lock{start_mutex_};
    return shut_down_;
  }

  bool begin_shutdown() {
    std::lock_guard<std::mutex> lock{start_mutex_};
    if (shut_down_) {
      return false;
    }
    shut_down_ = true;
    queue_.close();
    return true;
  }

  void finish_shutdown() {
    {
      Resources resources;
      {
        std::lock_guard<std::mutex> lock{start_mutex_};
        resources = take_resources();
      }
      // Joining the lanes waits for the queued clips, so it runs without the
      // lock: meanwhile, `stats` and `supports` return, and submissions fail,
      // without waiting.
    }
    {
      std::lock_guard<std::mutex> lock{start_mutex_};
      torn_down_ = true;
    }
    torn_down_cv_.notify_all();
  }

  // Wait for the teardown started by another `shutdown` call.
  void wait_torn_down() {
    std::unique_lock<std::mutex> lock{start_mutex_};
    torn_down_cv_.wait(lock, [this] { return torn_down_; });
  }

  void clear_retired() {
    release_retired();
  }
};

} // namespace detail

std::vector<CUDABuffer> get_frames(const CudaStreamFuture& future) {
  return future.get()->take();
}

CUDABuffer get_frames(const CudaFuture& future) {
  auto buffer = future.get();
  if (buffer.get_cuda_stream() == detail::kPerThreadDefaultStream) {
    // Order the per-thread default stream of the receiving thread after the
    // decoding.
    buffer.wait_ready(detail::kPerThreadDefaultStream);
  }
  return buffer;
}

////////////////////////////////////////////////////////////////////////////////
// CudaDecoders
////////////////////////////////////////////////////////////////////////////////

CudaDecoders::CudaDecoders(
    const CUDAConfig& config,
    const CudaDecodersOptions& options)
    : impl_(std::make_shared<detail::CudaDecodersImpl>(config, options)) {}

CudaDecoders::~CudaDecoders() {
  shutdown(false);
}

void CudaDecoders::start() {
  impl_->start();
}

CudaFuture CudaDecoders::decode_future(
    spdl::core::VideoPacketsPtr packets,
    CudaDecodeOptions options,
    const spdl::core::CompletionQueue* queue) {
  return impl_->decode_future(
      std::move(packets),
      queue ? std::optional{*queue} : std::nullopt,
      std::move(options));
}

CUDABuffer CudaDecoders::decode(
    spdl::core::VideoPacketsPtr packets,
    CudaDecodeOptions options) {
  return get_frames(decode_future(std::move(packets), std::move(options)));
}

CudaStream CudaDecoders::open_stream(
    const spdl::core::VideoCodec& codec,
    CudaStreamOptions options) {
  return CudaStream{impl_->open_stream(codec, options), impl_};
}

CudaStream::CudaStream(
    std::shared_ptr<detail::StreamState> state,
    std::shared_ptr<detail::CudaDecodersImpl> impl)
    : state_(std::move(state)), impl_(std::move(impl)) {}

CudaStreamFuture CudaStream::push(
    spdl::core::VideoPacketsPtr packets,
    const spdl::core::CompletionQueue* queue) {
  if (!packets) {
    throw std::invalid_argument("The packets must not be None.");
  }
  return impl_->push_chunk(
      state_,
      std::move(packets),
      queue ? std::optional{*queue} : std::nullopt,
      /*flush=*/false);
}

CudaStreamFuture CudaStream::flush(const spdl::core::CompletionQueue* queue) {
  return impl_->push_chunk(
      state_,
      nullptr,
      queue ? std::optional{*queue} : std::nullopt,
      /*flush=*/true);
}

bool CudaDecoders::supports(const spdl::core::VideoCodec& codec) {
  return impl_->supports(codec);
}

spdl::core::DecodersStats CudaDecoders::stats() const {
  return impl_->stats();
}

bool CudaDecoders::is_shut_down() const {
  return impl_->is_shut_down();
}

void CudaDecoders::shutdown(bool wait) {
  if (!impl_->begin_shutdown()) {
    // Another call started the shutdown. A waiting call still waits for the
    // teardown, e.g. after `shutdown(false)`.
    if (wait) {
      impl_->wait_torn_down();
      impl_->clear_retired();
    }
    return;
  }
  if (wait) {
    impl_->finish_shutdown();
    impl_->clear_retired();
    return;
  }
  impl_->clear_retired();
  // The lanes finish the queued clips, then the decoders are destroyed, in
  // the background. The thread is detached because it may hold the last
  // reference to `impl_`, so nothing could join it;
  // `wait_background_shutdowns` waits for it instead.
  std::thread thread{[impl = impl_, token = detail::TeardownToken{}]() mutable {
    impl->finish_shutdown();
    impl->clear_retired();
    // Before the token, which is destroyed with this function.
    impl.reset();
  }};
  thread.detach(); // NOLINT(facebook-hte-BadCall-detach)
}

bool CudaDecoders::wait_background_shutdowns(double timeout_seconds) {
  auto& teardowns = detail::background_teardowns();
  std::unique_lock<std::mutex> lock{teardowns.mutex};
  return teardowns.cv.wait_for(
      lock, std::chrono::duration<double>(timeout_seconds), [&teardowns] {
        return teardowns.running == 0;
      });
}

} // namespace spdl::cuda
