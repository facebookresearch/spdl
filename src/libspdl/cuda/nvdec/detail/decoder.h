/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/packets.h>
#include <libspdl/core/types.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/nvdec/decoder.h>

#include "libspdl/cuda/nvdec/detail/buffer.h"
#include "libspdl/cuda/nvdec/detail/wrapper.h"

#include <cuda.h>
#include <nvcuvid.h>

#include <concepts>
#include <deque>
#include <exception>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace spdl::cuda::detail {
using spdl::core::Rational;

// NOTE
// This class is designed to be used as thread local.
// This is because the creation/destruction of NVDEC decoder object
// (call to `cuvidCreateDecoder`/`cuvidDestroyDecoder`) is very expensive.
// Creating one takes tens of milliseconds and destroying one hundreds of
// milliseconds, which voids the benefit of using NVDEC video decoder.
//
// Before the start of each job, `init` method must be called to
// re-configure the decoder. If the decoder is compatible with the
// previous job, then the decoder will be retained as-is or
// reconfigured using `cuvidReconfigureDecoder`.
//
// Decoders and parsers of other codecs, chroma formats and bit depths are
// kept for reuse (up to `NvDecOptions::max_cached_decoders`). A decoder is
// re-created only when the stream exceeds its maximum size or the output
// configuration changes.
class NvDecDecoderCore {
  friend struct NvDecDecoderCoreTestAccess;

  //---------------------------------------------------------------------------
  // Device config
  //---------------------------------------------------------------------------
  // used to check if decoder configuration needs to be updated.
  // or allocating new memory
  CUDAConfig device_config_{
      .device_index = -1
      // Initialize with invalid index, otherwise when `init` is called, it
      // cannot tell whether it's genuinely initialized.
  };
  //---------------------------------------------------------------------------

  NvDecOptions options_;

  //---------------------------------------------------------------------------
  // Codec config
  //---------------------------------------------------------------------------
  // Codec associated with the parser
  cudaVideoCodec codec_{};
  // The number of decode surfaces the parser was last told to use.
  unsigned long parser_num_decode_surfaces_ = 1;
  // Params from previous decoder creation.
  CUVIDDECODECREATEINFO decoder_param_{};
  //---------------------------------------------------------------------------

  //---------------------------------------------------------------------------
  // Global objects (handle to device)
  //---------------------------------------------------------------------------
  using PushCurrentFn = decltype(&cuCtxPushCurrent);
  CUcontext cu_ctx_ = nullptr;
  PushCurrentFn push_current_ = cuCtxPushCurrent;
  CUvideoctxlockPtr lock_{nullptr};
  //---------------------------------------------------------------------------

  // Cache the result of `cuvidGetDecoderCaps` as
  // `cuvidGetDecoderCaps` is expensive.
  std::vector<CUVIDDECODECAPS> cap_cache_{};

  // Core decoder objects
  CUvideoparserPtr parser_{nullptr};
  CUvideodecoderPtr decoder_{nullptr};
  // Decoded frames still mapped while their copies run. Must be emptied before
  // `decoder_` is reconfigured or destroyed.
  MappedFrames mapped_frames_;

  // Parsers and decoders of other codecs, chroma formats and bit depths, kept
  // for reuse. Most recently used first.
  struct CachedParser {
    cudaVideoCodec codec;
    CUvideoparserPtr parser;
    unsigned long num_decode_surfaces;
  };
  struct CachedDecoder {
    CUvideodecoderPtr decoder;
    CUVIDDECODECREATEINFO param;
  };
  std::deque<CachedParser> cached_parsers_;
  std::deque<CachedDecoder> cached_decoders_;

  // Make the parser of `codec` active, caching the current one.
  void switch_parser(cudaVideoCodec codec);
  // Make the cached decoder compatible with `fmt` active (or none, if there is
  // no such decoder), caching the current one.
  void switch_decoder(const CUVIDEOFORMAT& fmt);

 private:
  void abandon_device_resources() noexcept;
  void wait_for_copies() const;
  // Discard the state of the current stream after an error, keeping the
  // parser and decoder for reuse.
  void abort_stream() noexcept;
  void release_device_resources() noexcept;
  void release_device_resources_in_context() noexcept;

  // Source packet information. Initialized in init
  int src_width_ = 0;
  int src_height_ = 0;
  spdl::core::CodecID codec_id_{};
  spdl::core::Rational timebase_{}; // Time base of the PTS

  //---------------------------------------------------------------------------
  // Post processing params
  //---------------------------------------------------------------------------
  // Resize option Negative values mean not resizing.
  int target_width_ = -1;
  int target_height_ = -1;
  // Cropping options
  CropArea crop_;
  //---------------------------------------------------------------------------

  // Used to disable all the callbacks during reset.
  bool cb_disabled_ = false;

  bool initialization_failed_ = false;

  // Exceptions must not unwind through the C callbacks registered with
  // NVDEC. The callback stores the first exception here so decode_packet can
  // rethrow it after cuvidParseVideoData returns.
  std::exception_ptr callback_error_;

  //---------------------------------------------------------------------------
  // Attributes used for decoding, only during the decoding.
  // Should be set at the beginning of decoding, and should be only accessed
  // from callbacks.
  //---------------------------------------------------------------------------
  // FrameBuffer for batch mode decoding
  std::unique_ptr<FrameBuffer> frame_buffer_;
  // The user-specified timestamp. Frames outside of this will be discarded.
  std::optional<std::tuple<Rational, Rational>> time_window_ = std::nullopt;
  //---------------------------------------------------------------------------

 public:
  explicit NvDecDecoderCore(const NvDecOptions& options = {});
  NvDecDecoderCore(const NvDecDecoderCore&) = delete;
  NvDecDecoderCore& operator=(const NvDecDecoderCore&) = delete;
  NvDecDecoderCore(NvDecDecoderCore&&) = delete;
  NvDecDecoderCore& operator=(NvDecDecoderCore&&) noexcept = delete;
  ~NvDecDecoderCore() noexcept;

  // Reset the state of decoder
  void reset();

  // Needs to be called before the start of new decoding stream.
  void init_decoder(
      const CUDAConfig& device_config,
      const spdl::core::VideoCodec& codec,
      const CropArea& crop,
      int target_width = -1,
      int target_height = -1);

 public:
  // Decode one packet using `cuvidParseVideoData`. It synchronously triggers
  // callbacks. Frames accumulate in frame_buffer_.
  // If pkt.data is nullptr and flags contains CUVID_PKT_ENDOFSTREAM, this
  // flushes the decoder.
  void decode_packet(
      const spdl::core::RawPacketData& pkt,
      unsigned long flags = CUVID_PKT_TIMESTAMP | CUVID_PKT_ENDOFPICTURE);

  // Initialize frame buffer for streaming decode
  void init_buffer(
      size_t num_frames,
      NvDecOutputFormat format = NvDecOutputFormat::NV12,
      bool growable = false);

  // Check if a batch is ready in the frame buffer
  bool has_batch_ready() const;

  // Pop a ready batch from the frame buffer
  CUDABuffer pop_batch();

  // Flush the decoder and frame buffer. Batches must be retrieved separately
  // using has_batch_ready() and pop_batch().
  void flush();

  // Decode all packets into an internally allocated output buffer.
  // Returns a CUDABuffer with shape [actual_frames, height*1.5, width] (NV12)
  // or [actual_frames, 3, height, width] (RGB/BGR).
  // The buffer is allocated based on the number of packets in the time window.
  // The decoder is always flushed after decoding all packets.
  CUDABuffer decode_packets(
      spdl::core::VideoPackets* packets,
      NvDecOutputFormat format = NvDecOutputFormat::NV12);

  template <typename Callback>
    requires std::invocable<Callback> &&
      std::convertible_to<std::invoke_result_t<Callback>, int>
  int invoke_callback(Callback&& callback, int failure_result) noexcept {
    if (callback_error_) {
      return failure_result;
    }
    try {
      return std::forward<Callback>(callback)();
    } catch (...) {
      if (!callback_error_) {
        callback_error_ = std::current_exception();
      }
      return failure_result;
    }
  }

  void rethrow_callback_error();

  ////////////////////////////////////////////////////////////////////////////
  // Callbacks required by CUVID API
  ////////////////////////////////////////////////////////////////////////////
  int handle_video_sequence(CUVIDEOFORMAT*);
  int handle_decode_picture(CUVIDPICPARAMS*);
  int handle_display_picture(CUVIDPARSERDISPINFO*);
  int handle_operating_point(CUVIDOPERATINGPOINTINFO*);
  int handle_sei_msg(CUVIDSEIMESSAGEINFO*);
};

} // namespace spdl::cuda::detail
