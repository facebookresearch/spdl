/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/lane.h"
#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/format.h"

#include <libspdl/core/rational_utils.h>
#include <libspdl/core/sample_plan.h>
#include <libspdl/cuda/nvdec/decoders.h>

#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/codec.h"
#include "libspdl/cuda/nvdec/detail/create_info.h"
#include "libspdl/cuda/nvdec/detail/write_frame.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>

namespace spdl::cuda::detail {
namespace {

// The stream of a lane, with the highest priority of the device, unless
// `SPDL_NVDEC_HIGH_PRIORITY_STREAM=0`.
//
// The work of a lane on the GPU (the post-processing of `cuvidMapVideoFrame`,
// the copies and the color conversion) is small, and the lane waits for it
// before it reuses a decode surface. When other work fills the GPU, for example
// a training step, this small work waits until running kernels of the other
// work complete. On a stream with a higher priority, it starts as soon as
// blocks of the running kernels complete.
CUstream create_lane_stream() {
  static const bool high_priority =
      !core::detail::is_turned_off_by_env("SPDL_NVDEC_HIGH_PRIORITY_STREAM");
  CUstream stream = nullptr;
  if (!high_priority) {
    CHECK_CU(
        cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING),
        "Failed to create a CUDA stream.");
    return stream;
  }
  int least = 0, greatest = 0;
  CHECK_CU(
      cuCtxGetStreamPriorityRange(&least, &greatest),
      "Failed to get the range of stream priorities.");
  CHECK_CU(
      cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, greatest),
      "Failed to create a CUDA stream.");
  return stream;
}

} // namespace

int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

namespace {
// Adds the lifetime of the object to a counter.
class ScopedTimer {
  std::atomic<int64_t>& total_;
  const int64_t start_ = steady_now_ns();

 public:
  explicit ScopedTimer(std::atomic<int64_t>& total) : total_(total) {}
  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;
  ScopedTimer(ScopedTimer&&) = delete;
  ScopedTimer& operator=(ScopedTimer&&) = delete;
  ~ScopedTimer() {
    total_ += steady_now_ns() - start_;
  }
};

bool is_unsupported(const std::exception_ptr& error) {
  try {
    std::rethrow_exception(error);
  } catch (const NvDecUnsupportedStreamError&) {
    return true;
  } catch (...) {
    return false;
  }
}

constexpr int kParserCallbackFailure = 0;
// FFmpeg's AV_NOPTS_VALUE.
constexpr int64_t kNoPts = std::numeric_limits<int64_t>::min();
// More than the decode surfaces of any decoder.
constexpr size_t kMaxSurfaces = 64;
// The per-thread default stream. A lane cannot use the one of the submitting
// thread, so the consumer orders itself after the ready event instead.
constexpr uintptr_t kPerThreadDefaultStream = 0x2;

int CUDAAPI on_sequence(void* p, CUVIDEOFORMAT* fmt) noexcept {
  auto* lane = static_cast<ParserContext*>(p)->lane;
  return lane->invoke(
      [&] { return lane->handle_video_sequence(fmt); }, kParserCallbackFailure);
}

int CUDAAPI on_decode(void* p, CUVIDPICPARAMS* params) noexcept {
  auto* lane = static_cast<ParserContext*>(p)->lane;
  return lane->invoke(
      [&] { return lane->handle_decode_picture(params); },
      kParserCallbackFailure);
}

int CUDAAPI on_display(void* p, CUVIDPARSERDISPINFO* info) noexcept {
  auto* lane = static_cast<ParserContext*>(p)->lane;
  return lane->invoke(
      [&] { return lane->handle_display_picture(info); },
      kParserCallbackFailure);
}

int CUDAAPI on_operating_point(void*, CUVIDOPERATINGPOINTINFO*) noexcept {
  // Operating point 0, without all layers.
  return 0;
}

void check_supported(const CUVIDEOFORMAT& fmt, const CUVIDDECODECAPS& caps) {
  if (!caps.bIsSupported) {
    throw NvDecUnsupportedStreamError(
        core::detail::format(
            "Codec not supported on this GPU. Codec: {}, Bit Depth: {}, "
            "Chroma Format: {}",
            get_codec_name(fmt.codec),
            fmt.bit_depth_luma_minus8 + 8,
            get_chroma_name(fmt.chroma_format)));
  }
  if (fmt.coded_width < caps.nMinWidth || fmt.coded_width > caps.nMaxWidth ||
      fmt.coded_height < caps.nMinHeight ||
      fmt.coded_height > caps.nMaxHeight ||
      (fmt.coded_width >> 4) * (fmt.coded_height >> 4) > caps.nMaxMBCount) {
    throw NvDecUnsupportedStreamError(
        core::detail::format(
            "The resolution {}x{} is outside of the range the GPU decodes for "
            "{} ({}x{} to {}x{}, at most {} macroblocks).",
            fmt.coded_width,
            fmt.coded_height,
            get_codec_name(fmt.codec),
            caps.nMinWidth,
            caps.nMinHeight,
            caps.nMaxWidth,
            caps.nMaxHeight,
            caps.nMaxMBCount));
  }
}

bool needs_reconfigure(
    const CUVIDDECODECREATEINFO& cur,
    const CUVIDDECODECREATEINFO& next) {
  return cur.ulWidth != next.ulWidth || cur.ulHeight != next.ulHeight ||
      cur.ulTargetWidth != next.ulTargetWidth ||
      cur.ulTargetHeight != next.ulTargetHeight ||
      cur.ulNumDecodeSurfaces != next.ulNumDecodeSurfaces ||
      cur.display_area.left != next.display_area.left ||
      cur.display_area.top != next.display_area.top ||
      cur.display_area.right != next.display_area.right ||
      cur.display_area.bottom != next.display_area.bottom ||
      cur.target_rect.right != next.target_rect.right ||
      cur.target_rect.bottom != next.target_rect.bottom;
}

size_t count_packets(const spdl::core::VideoPacketsPtr& packets) {
  return packets ? packets->pkts.size() : 0;
}
} // namespace

CUvideoparserPtr make_parser(
    cudaVideoCodec codec,
    unsigned int display_delay,
    ParserContext* ctx) {
  CUVIDPARSERPARAMS params{
      .CodecType = codec,
      .ulMaxNumDecodeSurfaces = 1,
      .ulClockRate = 1,
      .ulMaxDisplayDelay = display_delay,
      .pUserData = ctx,
      .pfnSequenceCallback = on_sequence,
      .pfnDecodePicture = on_decode,
      .pfnDisplayPicture = on_display,
      .pfnGetOperatingPoint = on_operating_point,
  };
  CUvideoparser parser;
  {
    TRACE_EVENT("nvdec", "cuvidCreateVideoParser");
    CHECK_CU(
        cuvidCreateVideoParser(&parser, &params), "Failed to create parser.");
  }
  return CUvideoparserPtr{parser};
}

Lane::Lane(
    DeviceState& device,
    DecoderPool& pool,
    JobQueue& queue,
    unsigned int frames_in_flight,
    std::function<void(DecodeJobPtr)> retire,
    LaneCounters& counters)
    : device_(device),
      pool_(pool),
      queue_(queue),
      frames_in_flight_(frames_in_flight),
      retire_(std::move(retire)),
      counters_(counters),
      thread_([this] { run(); }) {}

void Lane::wait_started() {
  started_future_.get();
}

void Lane::run() {
  try {
    CHECK_CU(cuCtxSetCurrent(device_.context()), "Failed to set the context.");
    stream_ = create_lane_stream();
  } catch (...) {
    started_.set_exception(std::current_exception());
    return;
  }
  started_.set_value();
  while (true) {
    idle_since_ns_ = steady_now_ns();
    auto job = queue_.pop();
    const int64_t now = steady_now_ns();
    counters_.idle_ns += now - idle_since_ns_.exchange(0);
    if (!job) {
      break;
    }
    counters_.queue_wait_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - job->queued_at)
            .count();
    ++counters_.running;
    {
      ScopedTimer busy{counters_.busy_ns};
      process(job);
    }
    --counters_.running;
    retire_(std::move(job));
  }
  release_decoder();
  own_mapped_.release();
  parsers_.clear();
  if (stream_) {
    if (auto status = cuStreamDestroy(stream_); status != CUDA_SUCCESS) {
      SPDL_LOG(WARNING)
          << "Failed to destroy the CUDA stream of an NVDEC lane ("
          << get_error_name(status) << ")";
    }
  }
}

void Lane::process(const DecodeJobPtr& job) {
  if (job->chunk) {
    process_chunk(job);
    return;
  }
  TRACE_EVENT("nvdec", "Lane::process");
  job_ = job.get();
  num_frames_ = 0;
  frame_pts_.clear();
  try {
    decode(*job);
    // A split clip is counted once, when its last part completes it.
    if (!job->split) {
      ++counters_.clips;
      counters_.frames += static_cast<int64_t>(num_frames_);
    }
  } catch (...) {
    auto error = std::current_exception();
    abort_clip();
    // The output may still be written on the device. Wait, so that the
    // caller can free it safely.
    (void)cuStreamSynchronize(stream_);
    if (job->split) {
      complete_part(*job, nullptr, error);
    } else {
      job->packets.reset();
      count_failure(error);
      job->future.set_error(error);
    }
  }
  job_ = nullptr;
}

void Lane::count_failure(const std::exception_ptr& error) {
  ++counters_.failed;
  if (is_unsupported(error)) {
    ++counters_.unsupported;
  }
}

// The lane that completes the last part completes the clip: on success, its
// stream waits for the other parts, so that the clip's ready event covers
// all of them; on failure, it waits for the parts that wrote frames, so that
// the caller can free the output.
void Lane::complete_part(
    DecodeJob& part,
    std::shared_ptr<ReadyEvent> done,
    std::exception_ptr error) {
  auto& split = *part.split;
  {
    std::lock_guard<std::mutex> lock{split.mutex};
    if (done) {
      std::copy(
          frame_pts_.begin(),
          frame_pts_.end(),
          split.pts.begin() + static_cast<std::ptrdiff_t>(part.first_slot));
      split.done.push_back(std::move(done));
    }
    if (error && !split.error) {
      split.error = error;
    }
    if (--split.remaining) {
      return;
    }
  }
  // Called once per clip. It must not throw: the caller completes the part,
  // not the clip, on an exception.
  auto& clip = *split.clip;
  clip.packets.reset();
  try {
    if (split.error) {
      std::rethrow_exception(split.error);
    }
    for (const auto& event : split.done) {
      event->wait_on(stream_);
    }
    auto ready = std::make_shared<ReadyEvent>(device_.device_index());
    ready->record(stream_);
    if (clip.consumer_stream != kPerThreadDefaultStream) {
      ready->wait_on(reinterpret_cast<CUstream>(clip.consumer_stream));
    }
    clip.output->shape[0] = split.pts.size();
    clip.output->ready_event = std::move(ready);
    clip.output->metadata =
        std::make_shared<spdl::core::FramesMetadata>(spdl::core::FramesMetadata{
            .pts = spdl::core::to_output_order(
                std::move(split.pts), clip.output_slots),
            .time_base = time_base_});
    ++counters_.clips;
    counters_.frames += static_cast<int64_t>(clip.output->shape[0]);
    clip.future.set_result(std::move(*clip.output));
  } catch (...) {
    // The output may still be written by the parts. Wait, so that the caller
    // can free it safely.
    for (const auto& event : split.done) {
      try {
        event->synchronize();
      } catch (...) {
      }
    }
    (void)cuStreamSynchronize(stream_);
    const auto failure = split.error ? split.error : std::current_exception();
    count_failure(failure);
    clip.future.set_error(failure);
  }
}

int64_t Lane::pending_idle_ns(int64_t now_ns) const {
  const int64_t since = idle_since_ns_;
  return since ? now_ns - since : 0;
}

void Lane::decode(DecodeJob& job) {
  const auto& packets = get_packets(job);
  {
    ScopedTimer setup{counters_.setup_ns};
    parser_ = &get_parser(convert_codec_id(packets.codec->get_codec_id()));
  }
  time_base_ = packets.time_base;
  window_ = packets.timestamp;
  window_index_ = 0;
  next_index_ = 0;
  decode_only_pts_.clear();
  yuv_to_rgb_ = std::nullopt;
  callback_error_ = nullptr;
  job.alloc_event->wait_on(stream_);
  plan_skip(job);

  CUVIDSOURCEDATAPACKET eos{};
  eos.flags = CUVID_PKT_ENDOFSTREAM;
  // With `ranges`, only those packets are decoded, each range as a separate
  // bitstream: it starts at a keyframe decoding can start from.
  const auto& ranges = job.ranges;
  size_t index = 0;
  size_t range = 0;
  for (auto pkt : packets.pkts.iter_data()) {
    const size_t i = index++;
    if (!ranges.empty()) {
      if (range == ranges.size()) {
        break;
      }
      if (i < ranges[range].first) {
        continue;
      }
    }
    current_pts_ = pkt.pts;
    if (pkt.decode_only) {
      decode_only_pts_.push_back(pkt.pts);
    }
    parse(
        CUVIDSOURCEDATAPACKET{
            .flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE,
            .payload_size = static_cast<unsigned long>(pkt.size),
            .payload = pkt.data,
            .timestamp = pkt.pts});
    if (!ranges.empty() && i + 1 == ranges[range].second) {
      parse(eos);
      ++range;
    }
  }
  if (ranges.empty()) {
    parse(eos);
  }
  // Wait for the last copies (normally done already) and return the surfaces.
  mapped_->unmap_all();

  if (!job.selected_pts.empty() && next_index_ < job.selected_pts.size()) {
    SPDL_FAIL_INTERNAL(
        core::detail::format(
            "{} of the {} selected frames were not output by their decoding "
            "groups.",
            job.selected_pts.size() - next_index_,
            job.selected_pts.size()));
  }
  if (const auto& indices = job.frame_indices; next_index_ < indices.size()) {
    SPDL_FAIL(
        core::detail::format(
            "Frame index {} is out of range: the time window has {} frames.",
            indices[next_index_],
            window_index_));
  }

  if (num_frames_ == 0) {
    SPDL_FAIL("No frames were decoded.");
  }
  if (job.split) {
    auto done = std::make_shared<ReadyEvent>(device_.device_index());
    done->record(stream_);
    release_decoder();
    complete_part(job, std::move(done), nullptr);
    return;
  }
  // The output stays in the job until it succeeds: on failure, the retired job
  // releases it on a caller thread.
  auto ready = std::make_shared<ReadyEvent>(device_.device_index());
  ready->record(stream_);
  if (job.consumer_stream != kPerThreadDefaultStream) {
    ready->wait_on(reinterpret_cast<CUstream>(job.consumer_stream));
  }
  job.output->shape[0] = num_frames_;
  job.output->ready_event = std::move(ready);
  job.output->metadata =
      std::make_shared<spdl::core::FramesMetadata>(spdl::core::FramesMetadata{
          .pts = spdl::core::to_output_order(
              std::exchange(frame_pts_, {}), job.output_slots),
          .time_base = time_base_});
  release_decoder();
  job.packets.reset();
  job.future.set_result(std::move(*job.output));
}

// A clip often outputs a few frames of a time window, but decoding starts at
// the key frame before the window. A picture that is neither output nor
// referenced by another picture (a non-reference picture outside the window,
// or not selected by `frame_indices`) is not decoded.
//
// The output frames are known before decoding: the pts of the packets in the
// window, in display order, and of those, the ones `frame_indices` selects. A
// picture is matched to its pts through the packet being parsed, since each
// packet carries one picture.
//
// H.264 only: the parser reports every HEVC picture as a reference picture,
// and VP9 and AV1 superframes carry hidden frames.
void Lane::plan_skip(const DecodeJob& job) {
  skip_ = false;
  output_pts_.clear();
  surface_pts_.assign(kMaxSurfaces, kNoPts);
  surface_skipped_.assign(kMaxSurfaces, 0);
  const auto& packets = get_packets(job);
  const auto id = packets.codec->get_codec_id();
  if (id != spdl::core::CodecID::H264 ||
      (!window_ && job.frame_indices.empty())) {
    return;
  }
  std::vector<int64_t> pts;
  for (auto pkt : packets.pkts.iter_data()) {
    if (pkt.pts == kNoPts) {
      return;
    }
    if (pkt.decode_only) {
      continue;
    }
    if (!window_ ||
        spdl::core::is_within_window(
            spdl::core::to_rational(pkt.pts, time_base_),
            std::get<0>(*window_),
            std::get<1>(*window_))) {
      pts.push_back(pkt.pts);
    }
  }
  std::sort(pts.begin(), pts.end());
  // `frame_indices` is non-decreasing (checked at submission), so the
  // selected pts stay sorted.
  if (const auto& indices = job.frame_indices; !indices.empty()) {
    std::vector<int64_t> selected;
    selected.reserve(indices.size());
    for (int64_t i : indices) {
      if ((size_t)i >= pts.size()) {
        // Out of range: the clip fails after decoding as usual.
        return;
      }
      selected.push_back(pts[i]);
    }
    pts = std::move(selected);
  }
  output_pts_ = std::move(pts);
  skip_ = true;
}

void Lane::process_chunk(const DecodeJobPtr& job) {
  TRACE_EVENT("nvdec", "Lane::process_chunk");
  auto& chunk = *job->chunk;
  auto& stream = *chunk.stream;
  if (chunk.rejected) {
    // The chunk, and the ones after it, fail with this error.
    ++counters_.failed;
    stream.fail(chunk.rejected);
  }
  if (auto failed = stream.error()) {
    // The stream failed earlier: return its decoder, and fail the chunk.
    release_stream(stream);
    chunk.future.set_error(failed);
  } else {
    job_ = job.get();
    chunk_stream_ = &stream;
    num_frames_ = 0;
    try {
      decode_chunk(*job, chunk);
      counters_.frames += (int64_t)num_frames_;
    } catch (...) {
      auto error = std::current_exception();
      abort_chunk(stream);
      ++counters_.failed;
      if (is_unsupported(error)) {
        ++counters_.unsupported;
      }
      stream.fail(error);
      chunk.future.set_error(error);
    }
    job_ = nullptr;
    chunk_stream_ = nullptr;
    parser_ = nullptr;
  }
  job->packets.reset();
  stream.chunk_done(queue_);
}

void Lane::decode_chunk(DecodeJob& job, StreamChunk& chunk) {
  auto& stream = *chunk.stream;
  stream.ctx.lane = this;
  if (!stream.parser.parser) {
    ScopedTimer setup{counters_.setup_ns};
    stream.parser.parser =
        make_parser(stream.codec, frames_in_flight_, &stream.ctx);
  }
  parser_ = &stream.parser;
  decoder_ = std::exchange(stream.decoder, std::nullopt);
  if (!stream.mapped) {
    stream.mapped = std::make_unique<MappedFrames>();
  }
  mapped_ = stream.mapped.get();
  window_ = std::nullopt;
  window_index_ = 0;
  next_index_ = 0;
  decode_only_pts_ = std::exchange(stream.decode_only_pts, {});
  yuv_to_rgb_ = std::nullopt;
  callback_error_ = nullptr;
  staged_.clear();
  // The frames held back from earlier chunks: at most the decoder's decode
  // surfaces, whatever the counts say.
  const int64_t held = std::clamp<int64_t>(
      stream.decoded - stream.displayed,
      0,
      decoder_ ? (int64_t)decoder_->info.ulNumDecodeSurfaces : 0);
  chunk_bound_ = (size_t)held + count_packets(job.packets) + 1;
  if (job.packets) {
    if (stream.time_base.num == 0) {
      stream.time_base = job.packets->time_base;
    }
    for (auto pkt : job.packets->pkts.iter_data()) {
      if (pkt.decode_only) {
        decode_only_pts_.push_back(pkt.pts);
      }
      parse(
          CUVIDSOURCEDATAPACKET{
              .flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE,
              .payload_size = static_cast<unsigned long>(pkt.size),
              .payload = pkt.data,
              .timestamp = pkt.pts});
    }
  }
  if (chunk.flush) {
    CUVIDSOURCEDATAPACKET eos{};
    eos.flags = CUVID_PKT_ENDOFSTREAM;
    parse(eos);
  }
  // The frames stay mapped for the next chunk, and the pictures the parser
  // still holds stay in the decoder's decode surfaces.
  auto ready = std::make_shared<ReadyEvent>(device_.device_index());
  ready->record(stream_);
  auto outputs = std::make_shared<StreamOutputs>(
      stream.config, std::move(ready), std::exchange(staged_, {}));
  if (chunk.flush) {
    release_decoder();
    stream.parser = ParserState{};
  } else {
    stream.decoder = std::exchange(decoder_, std::nullopt);
    stream.decode_only_pts = std::exchange(decode_only_pts_, {});
  }
  mapped_ = &own_mapped_;
  stream.ctx.lane = nullptr;
  chunk.future.set_result(std::move(outputs));
}

void Lane::release_stream(StreamState& stream) noexcept {
  if (!stream.decoder) {
    return;
  }
  decoder_ = std::exchange(stream.decoder, std::nullopt);
  mapped_ = stream.mapped ? stream.mapped.get() : &own_mapped_;
  release_decoder();
  mapped_ = &own_mapped_;
  stream.parser = ParserState{};
}

void Lane::abort_chunk(StreamState& stream) noexcept {
  abort_clip();
  // The outputs may still be written on the device; free them after.
  for (auto& out : staged_) {
    free_staged(out, stream_);
  }
  staged_.clear();
  (void)cuStreamSynchronize(stream_);
  // The stream has failed, so its parser is not used again.
  stream.parser = ParserState{};
  mapped_ = &own_mapped_;
  stream.ctx.lane = nullptr;
}

uint8_t* Lane::next_stream_slot(size_t width, size_t height, int64_t pts) {
  auto* out = staged_.empty() ? nullptr : &staged_.back();
  if (!out || out->frames == out->capacity || out->width != width ||
      out->height != height) {
    const size_t max_frames = chunk_stream_->max_frames;
    // At most the frames the chunk can still output.
    const size_t remaining =
        (std::max)(chunk_bound_ - (std::min)(chunk_bound_, num_frames_),
                   size_t{1});
    StagedOutput next{
        .capacity = max_frames ? (std::min)(max_frames, remaining) : remaining,
        .width = width,
        .height = height,
        .format = job_->format,
        .time_base = chunk_stream_->time_base};
    CHECK_CU(
        cuMemAllocAsync(
            &next.data, next.capacity * next.frame_bytes(), stream_),
        "Failed to allocate the staging memory of a stream output.");
    staged_.push_back(next);
    out = &staged_.back();
  }
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  auto* base = reinterpret_cast<uint8_t*>(out->data);
  auto* dst = base + out->frames * out->frame_bytes();
  ++out->frames;
  out->pts.push_back(pts);
  return dst;
}

void Lane::parse(const CUVIDSOURCEDATAPACKET& packet) {
  TRACE_EVENT("nvdec", "cuvidParseVideoData");
  auto status = cuvidParseVideoData(
      parser_->parser.get(), const_cast<CUVIDSOURCEDATAPACKET*>(&packet));
  if (auto error = std::exchange(callback_error_, nullptr)) {
    std::rethrow_exception(error);
  }
  CHECK_CU(status, "Failed to parse video data.");
}

void Lane::abort_clip() noexcept {
  if (parser_) {
    // Drop the frames of the failed clip, so they do not come out later.
    callbacks_disabled_ = true;
    CUVIDSOURCEDATAPACKET eos{};
    eos.flags = CUVID_PKT_ENDOFSTREAM;
    (void)cuvidParseVideoData(parser_->parser.get(), &eos);
    callbacks_disabled_ = false;
    callback_error_ = nullptr;
  }
  release_decoder();
}

void Lane::release_decoder() noexcept {
  bool unmapped = true;
  try {
    mapped_->unmap_all();
  } catch (const std::exception& e) {
    SPDL_LOG(WARNING)
        << "Failed to unmap NVDEC frames. The decoder is destroyed "
        << "instead of reused: " << e.what();
    // Frames may still be mapped on the decoder, so no other lane may lease
    // it. Destroying it releases the mappings.
    mapped_->abandon();
    unmapped = false;
  }
  if (decoder_) {
    if (decoder_->maps_since_reconfigure < decoder_->info.ulNumOutputSurfaces) {
      // Some output surfaces may still have the size before the last
      // reconfiguration. A target width that no stream has makes the next
      // user reconfigure it again.
      decoder_->info.ulTargetWidth = 0;
    }
    if (unmapped) {
      pool_.release(std::move(*decoder_));
    } else {
      pool_.discard(std::move(*decoder_));
    }
    decoder_.reset();
  }
}

ParserState& Lane::get_parser(cudaVideoCodec codec) {
  if (auto it = parsers_.find(codec); it != parsers_.end()) {
    return it->second;
  }
  auto& state = parsers_[codec];
  state.parser = make_parser(codec, frames_in_flight_, &ctx_);
  return state;
}

int Lane::handle_video_sequence(CUVIDEOFORMAT* fmt, bool from_parser) {
  TRACE_EVENT("nvdec", "Lane::handle_video_sequence");
  ScopedTimer setup{counters_.setup_ns};
  if (from_parser) {
    parser_->format = *fmt;
  }
  auto caps = device_.get_caps(
      fmt->codec, fmt->chroma_format, fmt->bit_depth_luma_minus8);
  check_supported(*fmt, caps);
  auto output_format = get_output_surface_format(fmt, &caps);
  if (!(get_supported_surface_formats(fmt->chroma_format) &
        (1u << output_format))) {
    throw NvDecUnsupportedStreamError(
        core::detail::format(
            "Only streams that NVDEC can output as NV12, P016 (10-bit 4:2:0) "
            "or YUV444 (4:4:4) are supported. Found: {} (chroma format {}).",
            get_surface_format_name(output_format),
            get_chroma_name(fmt->chroma_format)));
  }
  if (decoder_ && !can_decode(decoder_->info, *fmt)) {
    release_decoder();
  }
  if (!decoder_) {
    decoder_ = pool_.lease(*fmt, caps, output_format, frames_in_flight_);
  }
  auto next = get_create_info(
      reinterpret_cast<CUvideoctxlock>(decoder_->lock.get()),
      fmt,
      output_format,
      decoder_->info.ulMaxWidth,
      decoder_->info.ulMaxHeight,
      job_->crop,
      job_->scale_width,
      job_->scale_height,
      frames_in_flight_,
      job_->odd_size);
  // `can_decode` guarantees enough surfaces; keep the count it was created
  // with.
  next.ulNumDecodeSurfaces = decoder_->info.ulNumDecodeSurfaces;
  if (needs_reconfigure(decoder_->info, next)) {
    mapped_->unmap_all();
    reconfigure_decoder(decoder_->decoder.get(), next);
    decoder_->maps_since_reconfigure = 0;
  }
  decoder_->info = next;

  // Tell the parser the number of decode surfaces only when it changes. Outside
  // of the sequence callback, the parser cannot be told.
  if (!from_parser ||
      parser_->num_decode_surfaces == next.ulNumDecodeSurfaces) {
    return 1;
  }
  parser_->num_decode_surfaces = next.ulNumDecodeSurfaces;
  return static_cast<int>(next.ulNumDecodeSurfaces);
}

int Lane::handle_decode_picture(CUVIDPICPARAMS* params) {
  if (!decoder_) {
    if (!parser_->format) {
      SPDL_FAIL_INTERNAL("Decoder not initialized.");
    }
    // The parser did not report the sequence again (it is unchanged since an
    // earlier clip), so it keeps using its current number of decode surfaces,
    // and the decoder must have at least that many.
    auto fmt = *parser_->format;
    fmt.min_num_decode_surfaces = static_cast<unsigned char>(
        (std::max)(static_cast<unsigned long>(fmt.min_num_decode_surfaces),
                   parser_->num_decode_surfaces));
    handle_video_sequence(&fmt, /*from_parser=*/false);
  }
  if (const auto idx = (size_t)params->CurrPicIdx;
      !chunk_stream_ && idx < surface_pts_.size()) {
    const bool skip = skip_ && !params->ref_pic_flag &&
        !std::binary_search(
                          output_pts_.begin(), output_pts_.end(), current_pts_);
    surface_pts_[idx] = current_pts_;
    surface_skipped_[idx] = skip;
    if (skip) {
      ++counters_.skipped;
      return 1;
    }
  }
  TRACE_EVENT("nvdec", "cuvidDecodePicture");
  // Blocks while the engine has no free decode surface.
  ScopedTimer sync{counters_.sync_ns};
  CHECK_CU(
      cuvidDecodePicture(
          static_cast<CUvideodecoder>(decoder_->decoder.get()), params),
      "Failed to decode picture.");
  // A frame coded as two fields is decoded in two calls; count it once.
  if (chunk_stream_ && (!params->field_pic_flag || params->second_field)) {
    ++chunk_stream_->decoded;
  }
  return 1;
}

int Lane::handle_display_picture(CUVIDPARSERDISPINFO* info) {
  TRACE_EVENT("nvdec", "Lane::handle_display_picture");
  if (chunk_stream_) {
    ++chunk_stream_->displayed;
  }
  bool skipped = false;
  // The number of times a repeated index outputs this frame again.
  size_t repeats = 0;
  if (const auto idx = (size_t)info->picture_index;
      !chunk_stream_ && idx < surface_pts_.size()) {
    if (surface_pts_[idx] != info->timestamp) {
      // The picture did not come from the packet it was matched to, so pts do
      // not identify pictures in this clip: decode everything from here on.
      skip_ = false;
    }
    skipped = surface_skipped_[idx];
  }
  // The frame of a decode-only packet is not displayed, as FFmpeg's decoders
  // do not output it.
  if (std::find(
          decode_only_pts_.begin(), decode_only_pts_.end(), info->timestamp) !=
      decode_only_pts_.end()) {
    return 1;
  }
  if (window_) {
    auto [start, end] = *window_;
    if (!spdl::core::is_within_window(
            spdl::core::to_rational(info->timestamp, time_base_), start, end)) {
      return 1;
    }
  }
  // Frames that are not selected stay unmapped: no copy, no conversion.
  if (const auto& indices = job_->frame_indices; !indices.empty()) {
    const int64_t index = window_index_++;
    if (const auto& selected = job_->selected_pts; !selected.empty()) {
      // Only the selected frames' groups are decoded: match by timestamp.
      if (next_index_ >= selected.size() ||
          selected[next_index_] != info->timestamp) {
        return 1;
      }
      while (++next_index_ < selected.size() &&
             selected[next_index_] == info->timestamp) {
        ++repeats;
      }
    } else if (next_index_ >= indices.size() || indices[next_index_] != index) {
      return 1;
    } else {
      while (++next_index_ < indices.size() && indices[next_index_] == index) {
        ++repeats;
      }
    }
  }
  if (skipped) {
    SPDL_FAIL_INTERNAL(
        "A picture that was not decoded is output. The packets' timestamps "
        "do not identify their pictures.");
  }
  if (!chunk_stream_ && num_frames_ + repeats >= job_->max_frames) {
    SPDL_FAIL(
        core::detail::format(
            "The stream produced more frames than its {} packets in the time "
            "window.",
            job_->max_frames));
  }
  const auto& di = decoder_->info;
  const size_t width = di.ulTargetWidth, height = di.ulTargetHeight;
  if (!chunk_stream_ && (width != job_->width || height != job_->height)) {
    SPDL_FAIL(
        core::detail::format(
            "The decoded frame size ({}x{}) differs from the size reported by "
            "the demuxer ({}x{}).",
            width,
            height,
            job_->width,
            job_->height));
  }
  CUVIDPROCPARAMS proc{
      .progressive_frame = info->progressive_frame,
      .second_field = info->repeat_first_field + 1,
      .top_field_first = info->top_field_first,
      .unpaired_field = info->repeat_first_field < 0,
      .output_stream = stream_};
  unsigned int pitch = 0;
  // Mapping waits for the engine to finish the picture, after waiting for the
  // copies of older frames if `frames_in_flight` frames are mapped.
  const int64_t copy_wait0 = mapped_->copy_wait_ns();
  const int64_t t0 = steady_now_ns();
  const CUdeviceptr frame = mapped_->map(
      static_cast<CUvideodecoder>(decoder_->decoder.get()),
      info->picture_index,
      &proc,
      &pitch,
      frames_in_flight_);
  const int64_t copy_wait = mapped_->copy_wait_ns() - copy_wait0;
  counters_.copy_wait_ns += copy_wait;
  counters_.sync_ns += steady_now_ns() - t0 - copy_wait;
  try {
    const size_t bytes = get_frame_bytes(job_->format, width, height);
    // The output of the n-th selected frame in decoding order.
    const auto slot_data = [&](size_t n) {
      return get_output_data(*job_) +
          spdl::core::get_output_slot(
              get_output_slots(*job_), job_->first_slot + n) *
          bytes;
    };
    uint8_t* dst = nullptr;
    if (chunk_stream_) {
      dst = next_stream_slot(width, height, info->timestamp);
    } else {
      dst = slot_data(num_frames_);
      frame_pts_.push_back(info->timestamp);
    }
    write_frame(
        stream_,
        di.OutputFormat,
        job_->format,
        reinterpret_cast<void*>(frame),
        pitch,
        dst,
        width,
        height,
        job_->format == NvDecOutputFormat::NV12 ? spdl::core::YuvToRgb{}
                                                : get_yuv_to_rgb());
    for (size_t i = 1; i <= repeats; ++i) {
      CHECK_CU(
          cuMemcpyDtoDAsync(
              reinterpret_cast<CUdeviceptr>(slot_data(num_frames_ + i)),
              reinterpret_cast<CUdeviceptr>(dst),
              bytes,
              stream_),
          "Failed to copy a repeated frame.");
      frame_pts_.push_back(info->timestamp);
    }
  } catch (...) {
    mapped_->unmap_now(frame, stream_);
    throw;
  }
  mapped_->release_after(frame, stream_);
  if (decoder_->maps_since_reconfigure != SIZE_MAX) {
    ++decoder_->maps_since_reconfigure;
  }
  num_frames_ += 1 + repeats;
  return 1;
}

// The container's tags come first; the parser reports the bitstream's (VUI).
// Without a VUI, it reports matrix 2 (unspecified), or 0 for codecs without
// one, and limited range.
const spdl::core::YuvToRgb& Lane::get_yuv_to_rgb() {
  if (!yuv_to_rgb_) {
    spdl::core::ColorTags bitstream{};
    if (parser_->format) {
      const auto& signal = parser_->format->video_signal_description;
      bitstream.matrix =
          signal.matrix_coefficients ? signal.matrix_coefficients : 2;
      bitstream.range = signal.video_full_range_flag ? 2 : 1;
    }
    const auto [matrix, range] = spdl::core::resolve_color(
        job_->color_matrix,
        job_->color_range,
        job_->container_color,
        bitstream);
    yuv_to_rgb_ = spdl::core::get_yuv_to_rgb(matrix, range);
  }
  return *yuv_to_rgb_;
}

} // namespace spdl::cuda::detail
