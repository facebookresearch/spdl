/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/pool.h"

#include "libspdl/rocm/detail/rocdec.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/rocm/detail/hip.h"
#include "libspdl/rocm/detail/lane.h"
#include "libspdl/rocm/detail/va.h"

#include <libspdl/core/rational_utils.h>
#include <libspdl/core/sample_plan.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace spdl::rocm::detail {
namespace {

// How far a lane looks into the queue for a clip whose surfaces it holds.
constexpr size_t kLookAhead = 8;

// The parser needs a picture for each DPB frame (16 at most for any codec)
// plus as many as the display delay, and at least two.
constexpr int kMaxDpbFrames = 16;
constexpr int kMinDisplayDelay = 2;

int align16(int v) {
  return (v + 15) & ~15;
}

int round_up_even(int v) {
  return v + (v & 1);
}

RocmFuture failed(
    std::exception_ptr e,
    std::optional<core::CompletionQueue> queue) {
  RocmFuture f{std::move(queue)};
  f.set_error(std::move(e));
  return f;
}

std::optional<Codec> to_codec(core::CodecID id) {
  switch (id) {
    case core::CodecID::H264:
      return Codec::H264;
    case core::CodecID::HEVC:
      return Codec::HEVC;
    case core::CodecID::VP9:
      return Codec::VP9;
    case core::CodecID::AV1:
      return Codec::AV1;
    default:
      return std::nullopt;
  }
}

KernelCodec kernel_codec(Codec c) {
  switch (c) {
    case Codec::H264:
      return KernelCodec::H264;
    case Codec::HEVC:
      return KernelCodec::HEVC;
    case Codec::VP9:
      return KernelCodec::VP9;
    case Codec::AV1:
      return KernelCodec::AV1;
  }
  return KernelCodec::H264;
}

const char* codec_name(Codec c) {
  switch (c) {
    case Codec::H264:
      return "H.264";
    case Codec::HEVC:
      return "HEVC";
    case Codec::VP9:
      return "VP9";
    case Codec::AV1:
      return "AV1";
  }
  return "?";
}

// Bit depth from the demuxer's pixel format, or nullopt if it is not known
// yet (the parser checks the stream itself).
std::optional<bool> high_bit_depth(const std::string& pix_fmt) {
  if (pix_fmt.empty() || pix_fmt == "none") {
    return std::nullopt;
  }
  if (pix_fmt == "yuv420p" || pix_fmt == "yuvj420p" || pix_fmt == "nv12") {
    return false;
  }
  if (pix_fmt == "yuv420p10le" || pix_fmt == "yuv420p10be" ||
      pix_fmt == "p010le") {
    return true;
  }
  throw UnsupportedStreamError(
      core::detail::format(
          "The pixel format {} is not supported by the hardware decoder "
          "(supported: 8-bit and 10-bit 4:2:0).",
          pix_fmt));
}

bool is_annex_b(const uint8_t* d, int size) {
  return (size >= 3 && d[0] == 0 && d[1] == 0 && d[2] == 1) ||
      (size >= 4 && d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 1);
}

// The number of packets whose timestamps are inside the time window: an
// upper bound of the frames the clip outputs.
size_t count_frames(const core::VideoPackets& packets, bool& annex_b) {
  annex_b = true;
  bool first = true;
  size_t n = 0;
  for (auto pkt : packets.pkts.iter_data()) {
    if (first) {
      annex_b = is_annex_b(pkt.data, pkt.size);
      first = false;
    }
    if (packets.timestamp) {
      const auto& [start, end] = *packets.timestamp;
      if (!core::is_within_window(
              core::to_rational(pkt.pts, packets.time_base), start, end)) {
        continue;
      }
    }
    ++n;
  }
  return n;
}

} // namespace

Pool::Pool(ROCmConfig config_, RocmVideoDecodersOptions options_)
    : config{std::move(config_)},
      options{std::move(options_)},
      surfaces_per_set{
          kMaxDpbFrames +
          std::max(options.frames_in_flight, kMinDisplayDelay)} {
  if (options.frames_in_flight < 1) {
    throw std::invalid_argument("`frames_in_flight` must be at least 1.");
  }
  if (options.num_lanes && *options.num_lanes < 1) {
    throw std::invalid_argument("`num_lanes` must be at least 1.");
  }
  for (const auto& [w, h] : options.size_buckets) {
    if (w <= 0 || h <= 0) {
      throw std::invalid_argument("Size buckets must be positive.");
    }
  }
}

Pool::~Pool() {
  shutdown(true);
}

void Pool::start() {
  {
    std::lock_guard lock{mutex_};
    if (stopping_) {
      throw std::runtime_error("RocmVideoDecoders is shut down.");
    }
  }
  if (started_) {
    return;
  }
  (void)va();
  (void)rocdec::library_path();
  auto info = query_device(config.device_index);
  {
    // `stats()` reads it under the lock, possibly while the first clip
    // starts the pool.
    std::lock_guard lock{mutex_};
    device = std::move(info);
  }
  const int n = options.num_lanes
      ? *options.num_lanes
      : 2 * static_cast<int>(std::max<uint32_t>(device.num_decode_engines, 1));
  // Built aside, so that a failure leaves nothing behind.
  std::vector<std::unique_ptr<Lane>> lanes;
  for (int i = 0; i < n; ++i) {
    lanes.push_back(std::make_unique<Lane>(*this, i));
  }
  {
    std::lock_guard lock{mutex_};
    lanes_ = std::move(lanes);
  }
  try {
    release_thread_ =
        std::jthread([this](std::stop_token stop) { release_loop(stop); });
    for (auto& lane : lanes_) {
      threads_.emplace_back([l = lane.get()] { l->run(); });
    }
    for (auto& lane : lanes_) {
      lane->wait_started();
    }
  } catch (...) {
    stop_threads();
    throw;
  }
  started_ = true;
  SPDL_VLOG(3) << core::detail::format(
      "RocmVideoDecoders: {} lanes on {} ({} decode engines).",
      n,
      device.render_node,
      device.num_decode_engines);
}

bool Pool::is_bucket(const SurfaceKey& key) const {
  return std::ranges::any_of(options.size_buckets, [&](const auto& b) {
    return b.first == key.width && b.second == key.height;
  });
}

void Pool::stop_threads() {
  // No clip is queued before `start` returns, so the lanes exit at once.
  {
    std::lock_guard lock{mutex_};
    stopping_ = true;
  }
  cv_.notify_all();
  threads_.clear();
  release_thread_ = {};
  std::vector<std::unique_ptr<Lane>> lanes;
  {
    std::lock_guard lock{mutex_};
    lanes.swap(lanes_);
    stopping_ = false;
  }
}

SurfaceKey Pool::surface_key(bool high, int coded_w, int coded_h) const {
  SurfaceKey ret{high, align16(coded_w), align16(coded_h)};
  int64_t best_area = std::numeric_limits<int64_t>::max();
  for (const auto& [w, h] : options.size_buckets) {
    if (w >= coded_w && h >= coded_h && int64_t(w) * h < best_area) {
      best_area = int64_t(w) * h;
      ret.width = w;
      ret.height = h;
    }
  }
  return ret;
}

void Counters::fail(const std::exception_ptr& error) {
  failed += 1;
  try {
    std::rethrow_exception(error);
  } catch (const UnsupportedStreamError&) {
    unsupported += 1;
  } catch (...) {
  }
}

int64_t elapsed_ns(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

Codec Pool::check_supported(const core::VideoCodec& codec) const {
  const auto c = to_codec(codec.get_codec_id());
  if (!c) {
    throw UnsupportedStreamError(
        core::detail::format(
            "The codec {} is not supported by the hardware decoder "
            "(supported: H.264, HEVC, VP9, AV1).",
            codec.get_name()));
  }
  // Throws for the pixel formats no codec supports (4:2:2, 4:4:4, 12-bit).
  const auto high = high_bit_depth(codec.get_pix_fmt());
  if (*c == Codec::H264 && high.value_or(false)) {
    throw UnsupportedStreamError(
        "10-bit H.264 is not supported by the hardware decoder.");
  }
  const int w = codec.get_width();
  const int h = codec.get_height();
  const auto& caps = device.caps[static_cast<int>(kernel_codec(*c))];
  if (device.caps_reported && !caps.valid) {
    throw UnsupportedStreamError(
        core::detail::format(
            "The hardware decoder of this GPU does not decode {}.",
            codec_name(*c)));
  }
  if (caps.max_width && caps.max_height &&
      (uint32_t(w) > caps.max_width || uint32_t(h) > caps.max_height)) {
    throw UnsupportedStreamError(
        core::detail::format(
            "{}x{} {} exceeds the hardware decoder's maximum ({}x{}).",
            w,
            h,
            codec_name(*c),
            caps.max_width,
            caps.max_height));
  }
  return *c;
}

bool Pool::supports(const core::VideoCodec& codec) const {
  try {
    (void)check_supported(codec);
    return true;
  } catch (const UnsupportedStreamError&) {
    return false;
  }
}

std::unique_ptr<ROCmBuffer> allocate_output(
    RocmOutputFormat format,
    bool high_bit_depth,
    size_t capacity,
    int width,
    int height,
    const ROCmConfig& config,
    uintptr_t stream) {
  const bool nv12 = format == RocmOutputFormat::NV12;
  const size_t depth = nv12 && high_bit_depth ? 2 : 1;
  const size_t w = size_t(width);
  const size_t h = size_t(height);
  auto out = std::make_unique<ROCmBuffer>();
  out->device_index = config.device_index;
  out->depth = depth;
  out->shape = nv12 ? std::vector<size_t>{capacity, h * 3 / 2, w}
                    : std::vector<size_t>{capacity, 3, h, w};
  const size_t frame = nv12 ? w * h * 3 / 2 * depth : 3 * w * h;
  out->storage =
      std::make_shared<ROCmStorage>(capacity * frame, config, stream);
  return out;
}

RocmFuture Pool::submit(
    core::VideoPacketsPtr packets,
    RocmOutputFormat format,
    std::optional<core::CompletionQueue> queue,
    std::vector<int64_t> frame_indices,
    core::ColorMatrix color_matrix,
    core::ColorRange color_range) {
  if (!packets) {
    throw std::invalid_argument("`packets` must not be None.");
  }
  if (stopped_) {
    throw std::runtime_error("RocmVideoDecoders is shut down.");
  }
  release_dropped();
  Job job;
  try {
    if (!packets->codec) {
      throw std::runtime_error("The packets carry no codec information.");
    }
    const auto& codec = *packets->codec;
    const auto c = check_supported(codec);
    job.codec = c;
    job.format = format;
    job.color_matrix = color_matrix;
    job.color_range = color_range;
    job.container_color = codec.get_color_tags();
    const auto high = high_bit_depth(codec.get_pix_fmt());
    const int w = codec.get_width();
    const int h = codec.get_height();
    bool annex_b = true;
    job.capacity = count_frames(*packets, annex_b);
    if (job.capacity == 0) {
      throw std::runtime_error("No packets to decode.");
    }
    for (size_t i = 0; i < frame_indices.size(); ++i) {
      if (frame_indices[i] < 0) {
        throw std::invalid_argument("The frame indices must be non-negative.");
      }
    }
    if (!frame_indices.empty()) {
      // A repeated index outputs its frame again.
      job.capacity = frame_indices.size();
    }
    job.frame_indices = std::move(frame_indices);
    // Frames selected out of order (e.g. overlapping clips) are decoded in
    // order and written to their output positions.
    job.output_slots = core::sort_frame_indices(job.frame_indices);
    if ((c == Codec::H264 || c == Codec::HEVC) && !annex_b) {
      throw std::runtime_error(
          core::detail::format(
              "{} packets must be in Annex B format. Demux with "
              "`bsf=\"{}\"` (e.g. `spdl.io.demux_video(src, bsf=\"{}\")`).",
              codec_name(c),
              c == Codec::H264 ? "h264_mp4toannexb" : "hevc_mp4toannexb",
              c == Codec::H264 ? "h264_mp4toannexb" : "hevc_mp4toannexb"));
    }
    job.high_bit_depth = high.value_or(false);
    job.key = surface_key(job.high_bit_depth, align16(w), align16(h));
    if (w > 0 && h > 0 && high) {
      job.width = round_up_even(w);
      job.height = round_up_even(h);
      const DeviceGuard guard{config.device_index};
      job.output = allocate_output(
          format,
          *high,
          job.capacity,
          job.width,
          job.height,
          config,
          config.stream);
      // The memory may still be in use on the allocation stream.
      job.allocated = std::make_shared<Event>();
      job.allocated->record(reinterpret_cast<hipStream_t>(config.stream));
    }
    if (!job.frame_indices.empty()) {
      if (auto plan = core::plan_sample_decode(*packets, job.frame_indices)) {
        job.ranges = std::move(plan->ranges);
        job.selected_pts = std::move(plan->selected_pts);
      }
    }
  } catch (...) {
    counters.fail(std::current_exception());
    return failed(std::current_exception(), std::move(queue));
  }
  job.packets = std::move(packets);
  job.future.emplace(std::move(queue));
  auto ret = *job.future;
  {
    std::lock_guard lock{mutex_};
    if (stopping_) {
      throw std::runtime_error("RocmVideoDecoders is shut down.");
    }
    job.queued_at = std::chrono::steady_clock::now();
    queue_.push_back(std::move(job));
  }
  cv_.notify_one();
  return ret;
}

void Pool::dispose(Job job) {
  // If the caller drops the future first, the lane would release its memory,
  // and the user deleter may need the GIL. The lane's references (the future,
  // and the output if the clip failed before taking it) are released on a
  // caller thread instead.
  if (config.allocator) {
    std::lock_guard lock{mutex_};
    if (job.future) {
      dropped_.push_back(std::move(*job.future));
    }
    if (job.output) {
      dropped_buffers_.push_back(std::move(job.output));
    }
  }
}

void Pool::defer_release(ROCmBufferPtr buffer) {
  std::lock_guard lock{mutex_};
  dropped_buffers_.push_back(std::move(buffer));
}

void Pool::release_dropped() {
  std::vector<RocmFuture> dropped;
  std::vector<ROCmBufferPtr> buffers;
  {
    std::lock_guard lock{mutex_};
    dropped.swap(dropped_);
    buffers.swap(dropped_buffers_);
  }
}

std::optional<Job> Pool::next_job(const Lane& lane) {
  const auto t0 = std::chrono::steady_clock::now();
  std::unique_lock lock{mutex_};
  cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
  counters.idle_ns += elapsed_ns(t0);
  if (queue_.empty()) {
    return std::nullopt;
  }
  auto pick = queue_.begin();
  // A clip at the head is skipped at most `kLookAhead` times, so that a clip
  // of a size no lane holds is not starved by clips of sizes they do.
  const auto end = queue_.front().skipped >= kLookAhead ? queue_.begin()
                                                        : queue_.begin() +
          static_cast<std::ptrdiff_t>(std::min(queue_.size(), kLookAhead));
  for (auto it = queue_.begin(); it != end; ++it) {
    bool held = false;
    for (const auto& s : lane.sets) {
      held |= !s->in_use && s->key == it->key;
    }
    if (held) {
      pick = it;
      break;
    }
  }
  if (pick != queue_.begin()) {
    queue_.front().skipped += 1;
  }
  Job job = std::move(*pick);
  queue_.erase(pick);
  counters.queue_wait_ns += elapsed_ns(job.queued_at);
  counters.running += 1;
  return job;
}

SurfaceSet* Pool::acquire(Lane& lane, const SurfaceKey& key) {
  {
    std::lock_guard lock{mutex_};
    for (auto& s : lane.sets) {
      if (!s->in_use && s->key == key) {
        s->in_use = true;
        s->last_used = ++clock_;
        counters.hits += 1;
        return s.get();
      }
    }
  }
  if (!is_bucket(key)) {
    // A size outside the buckets keeps at most one set per lane, so that a
    // stream of distinct large sizes does not grow the cache without bound.
    std::lock_guard lock{mutex_};
    auto& sets = lane.sets;
    for (auto it = sets.begin(); it != sets.end();) {
      if (!(*it)->in_use && !is_bucket((*it)->key)) {
        memory_bytes_ -= (*it)->bytes;
        counters.evictions += 1;
        retire(std::move(*it));
        it = sets.erase(it);
      } else {
        ++it;
      }
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto set = std::make_unique<SurfaceSet>(
      lane.display(),
      config.device_index,
      key,
      surfaces_per_set,
      lane.linear_modifier());
  counters.alloc_ns += elapsed_ns(t0);
  set->in_use = true;
  auto* ret = set.get();
  std::lock_guard lock{mutex_};
  set->last_used = ++clock_;
  memory_bytes_ += set->bytes;
  lane.sets.push_back(std::move(set));
  counters.misses += 1;
  evict_locked();
  return ret;
}

void Pool::release(SurfaceSet* set) {
  if (!set) {
    return;
  }
  std::lock_guard lock{mutex_};
  set->in_use = false;
  set->last_used = ++clock_;
  evict_locked();
}

void Pool::evict_locked() {
  if (!options.max_memory_bytes) {
    return;
  }
  while (memory_bytes_ > *options.max_memory_bytes) {
    Lane* owner = nullptr;
    size_t index = 0;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (auto& lane : lanes_) {
      for (size_t i = 0; i < lane->sets.size(); ++i) {
        const auto& s = lane->sets[i];
        if (!s->in_use && s->last_used < oldest) {
          oldest = s->last_used;
          owner = lane.get();
          index = i;
        }
      }
    }
    if (!owner) {
      return;
    }
    auto set = std::move(owner->sets[index]);
    owner->sets.erase(owner->sets.begin() + static_cast<std::ptrdiff_t>(index));
    memory_bytes_ -= set->bytes;
    counters.evictions += 1;
    retire(std::move(set));
  }
}

void Pool::retire(SurfaceSetPtr set) {
  {
    std::lock_guard lock{release_mutex_};
    release_queue_.push_back(std::move(set));
  }
  release_cv_.notify_one();
}

void Pool::release_loop(std::stop_token stop) {
  // Wake the wait below when a stop is requested (by `shutdown`).
  std::stop_callback wake{stop, [this] {
                            std::lock_guard lock{release_mutex_};
                            release_cv_.notify_all();
                          }};
  bool device_set = false;
  while (true) {
    SurfaceSetPtr set;
    {
      std::unique_lock lock{release_mutex_};
      release_cv_.wait(lock, [&] {
        return stop.stop_requested() || !release_queue_.empty();
      });
      if (release_queue_.empty()) {
        return;
      }
      set = std::move(release_queue_.front());
      release_queue_.pop_front();
    }
    if (!device_set) {
      device_set = hipSetDevice(config.device_index) == hipSuccess;
    }
    set.reset();
  }
}

core::DecodersStats Pool::stats() {
  core::DecodersStats s;
  s.clips = counters.clips.load();
  s.frames = counters.frames.load();
  s.failed = counters.failed.load();
  s.unsupported = counters.unsupported.load();
  s.running = counters.running.load();
  s.hits = counters.hits.load();
  s.misses = counters.misses.load();
  s.evictions = counters.evictions.load();
  s.idle_ns = counters.idle_ns.load();
  s.queue_wait_ns = counters.queue_wait_ns.load();
  s.busy_ns = counters.busy_ns.load();
  s.setup_ns = counters.setup_ns.load();
  s.alloc_ns = counters.alloc_ns.load();
  s.sync_ns = counters.sync_ns.load();
  s.copy_wait_ns = counters.copy_wait_ns.load();
  std::lock_guard lock{mutex_};
  // A lane's surface sets and VA-API context play the role of a decoder.
  for (const auto& lane : lanes_) {
    s.decoders += static_cast<int64_t>(lane->sets.size());
  }
  s.idle_decoders = std::max<int64_t>(s.decoders - s.running, 0);
  s.memory_bytes = static_cast<int64_t>(memory_bytes_);
  s.num_lanes = static_cast<int64_t>(lanes_.size());
  s.engines = static_cast<int64_t>(device.num_decode_engines);
  s.queued = static_cast<int64_t>(queue_.size());
  return s;
}

void Pool::shutdown(bool wait) {
  if (stopped_) {
    return;
  }
  std::deque<Job> dropped;
  {
    std::lock_guard lock{mutex_};
    stopping_ = true;
    if (!wait) {
      dropped.swap(queue_);
    }
  }
  cv_.notify_all();
  for (auto& job : dropped) {
    auto error = std::make_exception_ptr(
        std::runtime_error("RocmVideoDecoders was shut down."));
    counters.fail(error);
    job.future->set_error(std::move(error));
  }
  // Joins the lanes' threads.
  threads_.clear();
  {
    std::lock_guard lock{mutex_};
    for (auto& lane : lanes_) {
      for (auto& s : lane->sets) {
        retire(std::move(s));
      }
      lane->sets.clear();
    }
    memory_bytes_ = 0;
  }
  // Releases the sets still queued, then stops and joins the thread.
  release_thread_ = {};
  std::vector<std::unique_ptr<Lane>> lanes;
  {
    std::lock_guard lock{mutex_};
    lanes.swap(lanes_);
  }
  lanes.clear();
  stopped_ = true;
  release_dropped();
}

} // namespace spdl::rocm::detail
