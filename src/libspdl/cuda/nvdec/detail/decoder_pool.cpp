/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/nvdec/detail/decoder_pool.h"
#include "libspdl/core/detail/format.h"

#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/cuda/detail/utils.h"
#include "libspdl/cuda/nvdec/detail/create_info.h"

#include <algorithm>
#include <chrono>

namespace spdl::cuda::detail {

////////////////////////////////////////////////////////////////////////////////
// DeviceState
////////////////////////////////////////////////////////////////////////////////

DeviceState::DeviceState(int device_index) : device_index_(device_index) {
  CHECK_CU(cuInit(0), "Failed to initialize the CUDA driver.");
  CHECK_CU(cuDeviceGet(&device_, device_index), "Failed to get the device.");
  CHECK_CU(
      cuDevicePrimaryCtxRetain(&ctx_, device_),
      "Failed to retain the primary context.");
}

DeviceState::~DeviceState() {
  if (auto status = cuDevicePrimaryCtxRelease(device_);
      status != CUDA_SUCCESS) {
    SPDL_LOG(WARNING) << "Failed to release the primary context ("
                      << get_error_name(status) << ")";
  }
}

CUVIDDECODECAPS DeviceState::get_caps(
    cudaVideoCodec codec,
    cudaVideoChromaFormat chroma,
    unsigned int bit_depth_minus8) {
  std::lock_guard<std::mutex> lock{mutex_};
  for (const auto& caps : caps_) {
    if (caps.eCodecType == codec && caps.eChromaFormat == chroma &&
        caps.nBitDepthMinus8 == bit_depth_minus8) {
      return caps;
    }
  }
  CUVIDDECODECAPS caps{
      .eCodecType = codec,
      .eChromaFormat = chroma,
      .nBitDepthMinus8 = bit_depth_minus8};
  {
    TRACE_EVENT("nvdec", "cuvidGetDecoderCaps");
    CHECK_CU(cuvidGetDecoderCaps(&caps), "Failed to get decoder capabilities.");
  }
  caps_.push_back(caps);
  return caps;
}

////////////////////////////////////////////////////////////////////////////////
// Destroyer
////////////////////////////////////////////////////////////////////////////////

Destroyer::Destroyer(CUcontext ctx)
    : ctx_(ctx), thread_([this](const std::stop_token& stop) { run(stop); }) {}

void Destroyer::push(PooledDecoder decoder) {
  ++pending_;
  {
    std::lock_guard<std::mutex> lock{mutex_};
    queue_.push_back(std::move(decoder));
  }
  cv_.notify_one();
}

void Destroyer::run(const std::stop_token& stop) {
  if (auto status = cuCtxSetCurrent(ctx_); status != CUDA_SUCCESS) {
    SPDL_LOG(ERROR) << "Failed to set the CUDA context of the NVDEC decoder "
                    << "destroyer (" << get_error_name(status) << ")";
  }
  // Wake the wait below when a stop is requested (by the destructor).
  std::stop_callback wake{stop, [this] {
                            std::lock_guard<std::mutex> lock{mutex_};
                            cv_.notify_all();
                          }};
  while (true) {
    PooledDecoder decoder;
    {
      std::unique_lock<std::mutex> lock{mutex_};
      cv_.wait(lock, [&] { return stop.stop_requested() || !queue_.empty(); });
      if (queue_.empty()) {
        return;
      }
      decoder = std::move(queue_.front());
      queue_.pop_front();
    }
    {
      TRACE_EVENT("nvdec", "cuvidDestroyDecoder");
      const auto t0 = std::chrono::steady_clock::now();
      decoder.decoder.reset();
      destroy_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    }
    decoder.lock.reset();
    --pending_;
  }
}

////////////////////////////////////////////////////////////////////////////////
// DecoderPool
////////////////////////////////////////////////////////////////////////////////

std::vector<std::pair<int, int>> default_size_buckets() {
  return {
      {1280, 720},
      {720, 1280},
      {1920, 1088},
      {1088, 1920},
      {3840, 2160},
      {2160, 3840}};
}

namespace {
unsigned long align16(unsigned long v) {
  return (v + 15) & ~15ul;
}

// The decode surfaces to create a decoder with: the minimum of the stream and
// a few more, so that a later stream of the codec that needs a few more can
// use the decoder too.
unsigned long get_num_decode_surfaces(const CUVIDEOFORMAT& fmt) {
  constexpr unsigned long kExtra = 4;
  // The NVDEC limit on the decode surfaces of a decoder. A stream that needs
  // more still gets what it needs, and creating the decoder fails with the
  // error of the driver.
  constexpr unsigned long kMax = 32;
  const unsigned long needed = fmt.min_num_decode_surfaces;
  return std::max<unsigned long>(
      needed, std::min<unsigned long>(needed + kExtra, kMax));
}

// The maximum size of a new decoder for `fmt`: the smallest bucket covering
// the coded size, within the hardware limits.
std::pair<unsigned long, unsigned long> get_max_size(
    const CUVIDEOFORMAT& fmt,
    const CUVIDDECODECAPS& caps,
    const std::vector<std::pair<int, int>>& buckets) {
  const unsigned long w = fmt.coded_width, h = fmt.coded_height;
  std::optional<std::pair<unsigned long, unsigned long>> best;
  for (const auto& [bw, bh] : buckets) {
    if (static_cast<unsigned long>(bw) < w ||
        static_cast<unsigned long>(bh) < h) {
      continue;
    }
    if (!best ||
        static_cast<unsigned long>(bw) * bh < best->first * best->second) {
      best = {bw, bh};
    }
  }
  auto [mw, mh] = best.value_or(std::pair{align16(w), align16(h)});
  mw = std::max<unsigned long>(w, std::min<unsigned long>(mw, caps.nMaxWidth));
  mh = std::max<unsigned long>(h, std::min<unsigned long>(mh, caps.nMaxHeight));
  if ((mw >> 4) * (mh >> 4) > caps.nMaxMBCount) {
    return {w, h};
  }
  return {mw, mh};
}

size_t estimate_bytes(const CUVIDDECODECREATEINFO& info) {
  const size_t pixels = align16(info.ulMaxWidth) * align16(info.ulMaxHeight);
  // Samples per pixel, times 2: 3 (4:2:0) or 6 (4:4:4).
  const size_t samples_x2 =
      info.ChromaFormat == cudaVideoChromaFormat_444 ? 6 : 3;
  const size_t decode_bpp = info.bitDepthMinus8 ? 2 : 1;
  const size_t output_bpp = info.OutputFormat == cudaVideoSurfaceFormat_P016 ||
          info.OutputFormat == cudaVideoSurfaceFormat_YUV444_16Bit
      ? 2
      : 1;
  return pixels * samples_x2 / 2 *
      (info.ulNumDecodeSurfaces * decode_bpp +
       info.ulNumOutputSurfaces * output_bpp);
}
} // namespace

bool can_decode(const CUVIDDECODECREATEINFO& info, const CUVIDEOFORMAT& fmt) {
  const auto deinterlace = fmt.progressive_sequence
      ? cudaVideoDeinterlaceMode_Weave
      : cudaVideoDeinterlaceMode_Adaptive;
  return info.CodecType == fmt.codec &&
      info.ChromaFormat == fmt.chroma_format &&
      info.bitDepthMinus8 == fmt.bit_depth_luma_minus8 &&
      info.DeinterlaceMode == deinterlace &&
      info.ulMaxWidth >= fmt.coded_width &&
      info.ulMaxHeight >= fmt.coded_height &&
      info.ulNumDecodeSurfaces >= fmt.min_num_decode_surfaces;
}

DecoderPool::DecoderPool(
    Destroyer& destroyer,
    std::vector<std::pair<int, int>> buckets,
    std::optional<size_t> max_memory_bytes)
    : destroyer_(destroyer),
      buckets_(buckets.empty() ? default_size_buckets() : std::move(buckets)),
      max_memory_bytes_(max_memory_bytes) {}

PooledDecoder DecoderPool::lease(
    const CUVIDEOFORMAT& fmt,
    const CUVIDDECODECAPS& caps,
    cudaVideoSurfaceFormat output_format,
    unsigned int num_output_surfaces) {
  {
    std::lock_guard<std::mutex> lock{mutex_};
    auto best = idle_.end();
    for (auto it = idle_.begin(); it != idle_.end(); ++it) {
      if (it->info.ulNumOutputSurfaces != num_output_surfaces ||
          it->info.OutputFormat != output_format ||
          !can_decode(it->info, fmt)) {
        continue;
      }
      if (best == idle_.end() ||
          it->info.ulMaxWidth * it->info.ulMaxHeight <
              best->info.ulMaxWidth * best->info.ulMaxHeight) {
        best = it;
      }
    }
    if (best != idle_.end()) {
      PooledDecoder ret = std::move(*best);
      idle_.erase(best);
      idle_bytes_ -= ret.bytes;
      ++leased_;
      leased_bytes_ += ret.bytes;
      ++hits_;
      return ret;
    }
  }
  ++misses_;
  PooledDecoder ret;
  {
    CUcontext ctx = nullptr;
    CHECK_CU(cuCtxGetCurrent(&ctx), "Failed to get the current context.");
    CUvideoctxlock lock;
    CHECK_CU(cuvidCtxLockCreate(&lock, ctx), "Failed to create context lock.");
    ret.lock.reset(lock);
  }
  auto [max_w, max_h] = get_max_size(fmt, caps, buckets_);
  // The lane sets the output size of each clip; until then, the even part of
  // the display area.
  const int display_w = fmt.display_area.right - fmt.display_area.left;
  const int display_h = fmt.display_area.bottom - fmt.display_area.top;
  ret.info = get_create_info(
      reinterpret_cast<CUvideoctxlock>(ret.lock.get()),
      const_cast<CUVIDEOFORMAT*>(&fmt),
      output_format,
      max_w,
      max_h,
      CropArea{},
      display_w - display_w % 2,
      display_h - display_h % 2,
      num_output_surfaces);
  ret.info.ulNumDecodeSurfaces = get_num_decode_surfaces(fmt);
  const auto t0 = std::chrono::steady_clock::now();
  ret.decoder.reset(create_decoder(&ret.info));
  create_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
  ret.bytes = estimate_bytes(ret.info);
  std::lock_guard<std::mutex> lock{mutex_};
  ++leased_;
  leased_bytes_ += ret.bytes;
  return ret;
}

void DecoderPool::release(PooledDecoder decoder) {
  // An adaptive deinterlacer keeps the fields of the frames it output, which
  // would change the first frames of the next clip or stream.
  if (decoder.info.DeinterlaceMode != cudaVideoDeinterlaceMode_Weave) {
    discard(std::move(decoder));
    return;
  }
  std::lock_guard<std::mutex> lock{mutex_};
  --leased_;
  leased_bytes_ -= decoder.bytes;
  idle_bytes_ += decoder.bytes;
  idle_.push_front(std::move(decoder));
  evict_locked();
}

void DecoderPool::discard(PooledDecoder decoder) {
  {
    std::lock_guard<std::mutex> lock{mutex_};
    --leased_;
    leased_bytes_ -= decoder.bytes;
  }
  destroyer_.push(std::move(decoder));
}

void DecoderPool::evict_locked() {
  if (!max_memory_bytes_) {
    return;
  }
  // Keep at least one decoder alive: destroying the last decoder of a context
  // is the most expensive.
  while (idle_bytes_ > *max_memory_bytes_ && idle_.size() + leased_ > 1 &&
         !idle_.empty()) {
    idle_bytes_ -= idle_.back().bytes;
    destroyer_.push(std::move(idle_.back()));
    idle_.pop_back();
    ++evictions_;
  }
}

void DecoderPool::clear() {
  std::lock_guard<std::mutex> lock{mutex_};
  for (auto& d : idle_) {
    destroyer_.push(std::move(d));
  }
  idle_.clear();
  idle_bytes_ = 0;
}

DecoderPool::Stats DecoderPool::stats() const {
  std::lock_guard<std::mutex> lock{mutex_};
  return {
      .decoders = static_cast<int64_t>(idle_.size() + leased_),
      .idle_decoders = static_cast<int64_t>(idle_.size()),
      .memory_bytes = static_cast<int64_t>(idle_bytes_ + leased_bytes_),
      .hits = hits_,
      .misses = misses_,
      .evictions = evictions_,
      .create_ns = create_ns_};
}

} // namespace spdl::cuda::detail
