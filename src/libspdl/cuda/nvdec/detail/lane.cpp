/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/lane.h"
#include "libspdl/core/detail/format.h"

#include <libspdl/core/rational_utils.h>
#include <libspdl/cuda/nvdec/decoders.h>

#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/buffer.h"
#include "libspdl/cuda/nvdec/detail/utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>

namespace spdl::cuda::detail {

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
  auto* lane = static_cast<Lane*>(p);
  return lane->invoke(
      [&] { return lane->handle_video_sequence(fmt); }, kParserCallbackFailure);
}

int CUDAAPI on_decode(void* p, CUVIDPICPARAMS* params) noexcept {
  auto* lane = static_cast<Lane*>(p);
  return lane->invoke(
      [&] { return lane->handle_decode_picture(params); },
      kParserCallbackFailure);
}

int CUDAAPI on_display(void* p, CUVIDPARSERDISPINFO* info) noexcept {
  auto* lane = static_cast<Lane*>(p);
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
            "The GPU cannot decode this stream. Codec: {}, Bit Depth: {}, "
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

size_t get_frame_bytes(NvDecOutputFormat format, size_t width, size_t height) {
  return format == NvDecOutputFormat::NV12 ? width * (height + height / 2)
                                           : 3 * width * height;
}
} // namespace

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
    CHECK_CU(
        cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING),
        "Failed to create a CUDA stream.");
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
  mapped_.release();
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
  TRACE_EVENT("nvdec", "Lane::process");
  job_ = job.get();
  num_frames_ = 0;
  frame_pts_.clear();
  try {
    decode(*job);
    ++counters_.clips;
    counters_.frames += static_cast<int64_t>(num_frames_);
  } catch (...) {
    auto error = std::current_exception();
    abort_clip();
    // The output may still be written on the device. Wait, so that the
    // caller can free it safely.
    (void)cuStreamSynchronize(stream_);
    job->packets.reset();
    ++counters_.failed;
    if (is_unsupported(error)) {
      ++counters_.unsupported;
    }
    job->future.set_error(error);
  }
  job_ = nullptr;
}

int64_t Lane::pending_idle_ns(int64_t now_ns) const {
  const int64_t since = idle_since_ns_;
  return since ? now_ns - since : 0;
}

void Lane::decode(DecodeJob& job) {
  auto& packets = *job.packets;
  {
    ScopedTimer setup{counters_.setup_ns};
    parser_ = &get_parser(convert_codec_id(packets.codec->get_codec_id()));
  }
  time_base_ = packets.time_base;
  window_ = packets.timestamp;
  window_index_ = 0;
  next_index_ = 0;
  callback_error_ = nullptr;
  job.alloc_event->wait_on(stream_);
  plan_skip(job);

  for (auto pkt : packets.pkts.iter_data()) {
    current_pts_ = pkt.pts;
    parse(
        CUVIDSOURCEDATAPACKET{
            .flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE,
            .payload_size = static_cast<unsigned long>(pkt.size),
            .payload = pkt.data,
            .timestamp = pkt.pts});
  }
  CUVIDSOURCEDATAPACKET eos{};
  eos.flags = CUVID_PKT_ENDOFSTREAM;
  parse(eos);
  // Wait for the last copies (normally done already) and return the surfaces.
  mapped_.unmap_all();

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
          .pts = std::exchange(frame_pts_, {}), .time_base = time_base_});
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
  const auto& packets = *job.packets;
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
    if (!window_ ||
        spdl::core::is_within_window(
            spdl::core::to_rational(pkt.pts, time_base_),
            std::get<0>(*window_),
            std::get<1>(*window_))) {
      pts.push_back(pkt.pts);
    }
  }
  std::sort(pts.begin(), pts.end());
  // `frame_indices` is strictly increasing (checked at submission), so the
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
    mapped_.unmap_all();
  } catch (const std::exception& e) {
    SPDL_LOG(WARNING)
        << "Failed to unmap NVDEC frames. The decoder is destroyed "
        << "instead of reused: " << e.what();
    // Frames may still be mapped on the decoder, so no other lane may lease
    // it. Destroying it releases the mappings.
    mapped_.abandon();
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

Lane::Parser& Lane::get_parser(cudaVideoCodec codec) {
  if (auto it = parsers_.find(codec); it != parsers_.end()) {
    return it->second;
  }
  CUVIDPARSERPARAMS params{
      .CodecType = codec,
      .ulMaxNumDecodeSurfaces = 1,
      .ulClockRate = 1,
      .ulMaxDisplayDelay = frames_in_flight_,
      .pUserData = this,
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
  return parsers_[codec] = Parser{CUvideoparserPtr{parser}, 1, std::nullopt};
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
  auto output_format = get_output_sufrace_format(fmt, &caps);
  if (output_format != cudaVideoSurfaceFormat_NV12) {
    throw NvDecUnsupportedStreamError(
        core::detail::format(
            "Only streams that NVDEC can output as NV12 are supported. "
            "Found: {} (chroma format {}).",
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
      frames_in_flight_);
  // `can_decode` guarantees enough surfaces; keep the count it was created
  // with.
  next.ulNumDecodeSurfaces = decoder_->info.ulNumDecodeSurfaces;
  if (needs_reconfigure(decoder_->info, next)) {
    mapped_.unmap_all();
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
  if (const auto idx = (size_t)params->CurrPicIdx; idx < surface_pts_.size()) {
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
  return 1;
}

int Lane::handle_display_picture(CUVIDPARSERDISPINFO* info) {
  TRACE_EVENT("nvdec", "Lane::handle_display_picture");
  bool skipped = false;
  if (const auto idx = (size_t)info->picture_index; idx < surface_pts_.size()) {
    if (surface_pts_[idx] != info->timestamp) {
      // The picture did not come from the packet it was matched to, so pts do
      // not identify pictures in this clip: decode everything from here on.
      skip_ = false;
    }
    skipped = surface_skipped_[idx];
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
    if (next_index_ >= indices.size() || indices[next_index_] != index) {
      return 1;
    }
    ++next_index_;
  }
  if (skipped) {
    SPDL_FAIL_INTERNAL(
        "A picture that was not decoded is output. The packets' timestamps "
        "do not identify their pictures.");
  }
  if (num_frames_ >= job_->max_frames) {
    SPDL_FAIL(
        core::detail::format(
            "The stream produced more frames than its {} packets in the time "
            "window.",
            job_->max_frames));
  }
  const auto& di = decoder_->info;
  const size_t width = di.ulTargetWidth, height = di.ulTargetHeight;
  if (width != job_->width || height != job_->height) {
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
  const int64_t copy_wait0 = mapped_.copy_wait_ns();
  const int64_t t0 = steady_now_ns();
  const CUdeviceptr frame = mapped_.map(
      static_cast<CUvideodecoder>(decoder_->decoder.get()),
      info->picture_index,
      &proc,
      &pitch,
      frames_in_flight_);
  const int64_t copy_wait = mapped_.copy_wait_ns() - copy_wait0;
  counters_.copy_wait_ns += copy_wait;
  counters_.sync_ns += steady_now_ns() - t0 - copy_wait;
  auto* dst = static_cast<uint8_t*>(job_->output->data()) +
      num_frames_ * get_frame_bytes(job_->format, width, height);
  frame_pts_.push_back(info->timestamp);
  try {
    write_frame(
        stream_,
        job_->format,
        reinterpret_cast<void*>(frame),
        pitch,
        dst,
        width,
        height);
  } catch (...) {
    mapped_.unmap_now(frame, stream_);
    throw;
  }
  mapped_.release_after(frame, stream_);
  if (decoder_->maps_since_reconfigure != SIZE_MAX) {
    ++decoder_->maps_since_reconfigure;
  }
  ++num_frames_;
  return 1;
}

} // namespace spdl::cuda::detail
