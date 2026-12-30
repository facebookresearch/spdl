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
#include <libspdl/core/sample_plan.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/event.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/codec.h"
#include "libspdl/cuda/nvdec/detail/create_info.h"
#include "libspdl/cuda/nvdec/detail/decoder_pool.h"
#include "libspdl/cuda/nvdec/detail/job.h"
#include "libspdl/cuda/nvdec/detail/lane.h"
#include "libspdl/cuda/nvdec/detail/stream.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <mutex>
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
// Without `num_lanes`: up to `kMaxLanesPerEngine` clips decode at once per
// engine, and `kMinLanesPerEngine` always can. Beyond those, a clip starts
// only while the load of the running clips stays within
// `kLoadPerEngine` 1080p pictures per engine (see `get_picture_load`).
//
// One session leaves its engine idle between pictures, longer for small
// pictures, which decode fast: small pictures need about 6 sessions per
// engine to keep it busy, 1080p about 3. Each session holds a decoder, so
// sizing the concurrency by picture size adds decoders only where they add
// throughput.
constexpr int kMinLanesPerEngine = 2;
constexpr int kMaxLanesPerEngine = 6;
constexpr int kLoadPerEngine = 3;

void check_frame_indices(const std::vector<int64_t>& indices) {
  for (const auto i : indices) {
    if (i < 0) {
      throw std::invalid_argument("The frame indices must be non-negative.");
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

// With `frame_indices`, decode only the decoding groups of the selected
// frames (see `plan_sample_decode`).
void plan_ranges(DecodeJob& job) {
  if (auto plan =
          spdl::core::plan_sample_decode(*job.packets, job.frame_indices)) {
    job.ranges = std::move(plan->ranges);
    job.range_frames = std::move(plan->range_frames);
    job.selected_pts = std::move(plan->selected_pts);
  }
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
    part->load = clip->load;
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
// CudaVideoDecodersImpl
////////////////////////////////////////////////////////////////////////////////

class CudaVideoDecodersImpl
    : public std::enable_shared_from_this<CudaVideoDecodersImpl> {
  const CUDAConfig config_;
  // The same, for the streams (see `StreamState::config`).
  const std::shared_ptr<const CUDAConfig> shared_config_;
  const CudaVideoDecodersOptions options_;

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
  CudaVideoDecodersImpl(
      const CUDAConfig& config,
      const CudaVideoDecodersOptions& options)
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

  ~CudaVideoDecodersImpl() {
    teardown();
  }

  CudaVideoDecodersImpl(const CudaVideoDecodersImpl&) = delete;
  CudaVideoDecodersImpl& operator=(const CudaVideoDecodersImpl&) = delete;
  CudaVideoDecodersImpl(CudaVideoDecodersImpl&&) = delete;
  CudaVideoDecodersImpl& operator=(CudaVideoDecodersImpl&&) = delete;

  void start() {
    std::lock_guard<std::mutex> lock{start_mutex_};
    if (shut_down_) {
      throw std::runtime_error("The decoders have been shut down.");
    }
    if (started_) {
      return;
    }
    TRACE_EVENT("nvdec", "CudaVideoDecoders::start");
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
    const int num_lanes =
        options_.num_lanes.value_or(kMaxLanesPerEngine * engines_);
    if (!options_.num_lanes) {
      queue_.set_admission(
          Admission{
              .min_running = static_cast<size_t>(kMinLanesPerEngine * engines_),
              .max_load =
                  kLoadPerEngine * engines_ * get_picture_load(1920, 1088)});
    }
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
    const auto load = get_picture_load(
        packets->codec->get_width(), packets->codec->get_height());
    auto job = std::make_shared<DecodeJob>(
        std::move(packets),
        format,
        config_.stream,
        width,
        height,
        max_frames,
        std::move(queue));
    job->load = load;
    job->frame_indices = std::move(options.frame_indices);
    // Frames selected out of order (e.g. overlapping clips) are decoded in
    // order and written to their output positions.
    job->output_slots = spdl::core::sort_frame_indices(job->frame_indices);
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
    stream->load = get_picture_load(codec.get_width(), codec.get_height());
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
    job->load = stream->load;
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
    if (!fmt) {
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
        (caps.nOutputFormatMask & get_supported_surface_formats(fmt->first));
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
// CudaVideoDecoders
////////////////////////////////////////////////////////////////////////////////

CudaVideoDecoders::CudaVideoDecoders(
    const CUDAConfig& config,
    const CudaVideoDecodersOptions& options)
    : impl_(std::make_shared<detail::CudaVideoDecodersImpl>(config, options)) {}

CudaVideoDecoders::~CudaVideoDecoders() {
  shutdown(false);
}

void CudaVideoDecoders::start() {
  impl_->start();
}

CudaFuture CudaVideoDecoders::decode_future(
    spdl::core::VideoPacketsPtr packets,
    CudaDecodeOptions options,
    const spdl::core::CompletionQueue* queue) {
  return impl_->decode_future(
      std::move(packets),
      queue ? std::optional{*queue} : std::nullopt,
      std::move(options));
}

CUDABuffer CudaVideoDecoders::decode(
    spdl::core::VideoPacketsPtr packets,
    CudaDecodeOptions options) {
  return get_frames(decode_future(std::move(packets), std::move(options)));
}

CudaStream CudaVideoDecoders::open_stream(
    const spdl::core::VideoCodec& codec,
    CudaStreamOptions options) {
  return CudaStream{impl_->open_stream(codec, options), impl_};
}

CudaStream::CudaStream(
    std::shared_ptr<detail::StreamState> state,
    std::shared_ptr<detail::CudaVideoDecodersImpl> impl)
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

bool CudaVideoDecoders::supports(const spdl::core::VideoCodec& codec) {
  return impl_->supports(codec);
}

spdl::core::DecodersStats CudaVideoDecoders::stats() const {
  return impl_->stats();
}

bool CudaVideoDecoders::is_shut_down() const {
  return impl_->is_shut_down();
}

void CudaVideoDecoders::shutdown(bool wait) {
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

bool CudaVideoDecoders::wait_background_shutdowns(double timeout_seconds) {
  auto& teardowns = detail::background_teardowns();
  std::unique_lock<std::mutex> lock{teardowns.mutex};
  return teardowns.cv.wait_for(
      lock, std::chrono::duration<double>(timeout_seconds), [&teardowns] {
        return teardowns.running == 0;
      });
}

} // namespace spdl::cuda
