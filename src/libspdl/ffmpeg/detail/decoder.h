/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/buffer.h>
#include <libspdl/core/codec.h>
#include <libspdl/core/generator.h>
#include <libspdl/core/packets.h>
#include <libspdl/core/types.h>
#include <libspdl/ffmpeg/frames.h>

#include "libspdl/ffmpeg/detail/filter_graph.h"
#include "libspdl/ffmpeg/detail/mjpeg_decoder_cache.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

namespace spdl::core::detail {
class VideoBufferWriter;

////////////////////////////////////////////////////////////////////////////////
// DecoderImpl
////////////////////////////////////////////////////////////////////////////////
template <MediaType media>
class DecoderImpl {
  // Set for an MJPEG decoder that the thread can keep after use (see
  // `mjpeg_decoder_cache.h`).
  std::optional<MjpegDecoderState> mjpeg_;
  AVCodecContextPtr codec_ctx_;
  // The configured `skip_frame`, restored by `reset`.
  int skip_frame_;
  std::optional<std::string> filter_desc_;
  // Whether the filter graph is built on first use: for images whose filter
  // graph only converts the pixel format to RGB24, which most images do not
  // use (see `convert_to_rgb24`).
  bool lazy_filter_graph_;
  std::optional<FilterGraphImpl> filter_graph_;
  // The chroma upsampling of the direct conversions to RGB24.
  ChromaUpsamplingMode chroma_;
  // For video whose filter graph only converts the pixel format to RGB24:
  // the frames that `convert_to_rgb24` converts skip the filter graph, as
  // when they are decoded into a buffer.
  std::optional<ChromaUpsamplingMode> direct_;

  // Used only for video streaming decoding.
  size_t buffer_size_ = 0;

  // Decodes a PNG image to RGB24 without FFmpeg's decoder (see
  // `png_decoder.h`), or returns nullptr if the decoder cannot decode it.
  CPUBufferPtr decode_png_to_buffer(
      const Packets<media>& packets,
      VideoBufferWriter& writer);

  // Pass the decoded frames of the time window to `sink`, filtered, or as
  // decoded if `raw`.
  template <typename Sink>
  void decode_window(
      PacketsPtr<media> packets,
      int num_frames,
      Sink&& sink,
      bool raw = false)
    requires VideoMedia<media>;

 public:
  DecoderImpl(
      const Codec<media>& codec,
      const std::optional<DecodeConfig>& cfg,
      const std::optional<std::string>& filter_desc);
  // Frees the context off the calling thread (see `release_codec_context`),
  // or keeps it for the thread (see `put_mjpeg_decoder`).
  ~DecoderImpl();

  DecoderImpl(const DecoderImpl&) = delete;
  DecoderImpl& operator=(const DecoderImpl&) = delete;
  DecoderImpl(DecoderImpl&&) = delete;
  DecoderImpl& operator=(DecoderImpl&&) = delete;

  Rational get_output_time_base() const;

  void reset();

  FramesPtr<media> decode_packets(
      PacketsPtr<media> packets,
      int num_frames = -1);
  FramesPtr<media> decode_packets(
      PacketsPtr<media> packets,
      const std::vector<int64_t>& frame_indices)
    requires VideoMedia<media>;
  void decode_packets(
      PacketsPtr<media> packets,
      const std::vector<int64_t>& frame_indices,
      const std::function<void(const AVFrame*)>& sink)
    requires VideoMedia<media>;
  // Pass the selected frames, filtered, to `sink` (`AVFramePtr`).
  template <typename Sink>
  void decode_selected(
      PacketsPtr<media> packets,
      const std::vector<int64_t>& frame_indices,
      Sink&& sink)
    requires VideoMedia<media>;
  CPUBufferPtr decode_packets_to_buffer(
      PacketsPtr<media> packets,
      int num_frames,
      std::shared_ptr<CPUStorage> storage)
    requires VisualMedia<media>;
  CPUBufferPtr decode_packets_to_buffer(
      PacketsPtr<media> packets,
      int num_frames,
      std::shared_ptr<CPUStorage> storage)
    requires AudioMedia<media>;

  void set_buffer_size(size_t num_frames)
    requires VideoMedia<media>;
  Generator<FramesPtr<media>> streaming_decode_packets(
      PacketsPtr<media> packets)
    requires TemporalMedia<media>;
  Generator<FramesPtr<media>> flush()
    requires TemporalMedia<media>;
};

} // namespace spdl::core::detail
