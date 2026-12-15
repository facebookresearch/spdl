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

#include <memory>
#include <optional>

namespace spdl::core {

////////////////////////////////////////////////////////////////////////////////
// Decoder
////////////////////////////////////////////////////////////////////////////////
namespace detail {
template <MediaType media>
class DecoderImpl;
}

/// Media decoder for audio, video, or image data.
///
/// Decoder converts compressed packets into raw frames using FFmpeg codecs.
/// It supports optional filtering of decoded frames.
///
/// @tparam media The media type (Audio, Video, or Image).
template <MediaType media>
class Decoder {
  std::unique_ptr<detail::DecoderImpl<media>> pImpl_;

 public:
  /// Construct a decoder.
  ///
  /// @param codec Codec information for the decoder.
  /// @param cfg Optional decode configuration.
  /// @param filter_desc Optional FFmpeg filter description to apply to decoded
  /// frames.
  Decoder(
      const Codec<media>& codec,
      const std::optional<DecodeConfig>& cfg,
      const std::optional<std::string>& filter_desc);

  /// Deleted copy constructor.
  Decoder(const Decoder&) = delete;

  /// Deleted copy assignment operator.
  Decoder& operator=(const Decoder&) = delete;

  /// Deleted move constructor.
  Decoder(Decoder&&) = delete;

  /// Deleted move assignment operator.
  Decoder& operator=(Decoder&&) = delete;

  /// Destructor.
  ~Decoder();

  ////////////////////////////////////////////////////////////////////////////
  // One-off decoding
  ////////////////////////////////////////////////////////////////////////////

  /// Decode all packets and flush the decoder in one operation.
  ///
  /// @param packets Packets to decode.
  /// @param num_frames Maximum number of frames to decode. Negative values
  /// decode all frames.
  /// @return Decoded frames.
  FramesPtr<media> decode_packets(
      PacketsPtr<media> packets,
      int num_frames = -1);

  /// Decode only the frames at the given indices (one-off).
  ///
  /// The indices count, in display order, the frames of the packets' time
  /// window, or without a window the frames from the first packet on. Only
  /// the selected frames go through the filter graph, and decoding stops after
  /// the last of them. A H.264 picture that is neither selected nor referenced
  /// by another picture is not decoded. Used by sample decoding
  /// (`spdl.io.sample_decode_video`) for each group of pictures.
  ///
  /// @param packets Packets to decode.
  /// @param frame_indices Strictly increasing indices of the frames to output.
  /// @return Decoded frames.
  FramesPtr<media> decode_packets(
      PacketsPtr<media> packets,
      const std::vector<int64_t>& frame_indices)
    requires VideoMedia<media>;

  /// Decode video packets into one buffer.
  ///
  /// The same as `convert_frames(decode_packets(packets, num_frames).get())`,
  /// but each frame is copied into the buffer as it is decoded, and is not
  /// kept.
  ///
  /// @param packets Packets to decode.
  /// @param num_frames Maximum number of frames to decode. -1 for all.
  /// @return The buffer of the frames, with their metadata.
  CPUBufferPtr decode_packets_to_buffer(
      PacketsPtr<media> packets,
      int num_frames = -1)
    requires VideoMedia<media>;

  ////////////////////////////////////////////////////////////////////////////
  // Streaming decoding
  ////////////////////////////////////////////////////////////////////////////

  /// Set the frame buffer size for streaming decode.
  /// Effective only for video streaming decoding.
  void set_buffer_size(size_t num_frames)
    requires VideoMedia<media>;

  /// Streaming decode packets and yield frames.
  ///
  /// This method decodes packets and yields frames as they become ready.
  ///
  /// @param packets Packets to decode.
  /// @return Generator that yields decoded frames.
  Generator<FramesPtr<media>> streaming_decode_packets(
      PacketsPtr<media> packets)
    requires TemporalMedia<media>;

  /// Flush the decoder and yield remaining frames.
  ///
  /// Call this method at the end of stream to flush the decoder
  /// and retrieve any remaining buffered frames.
  ///
  /// @return Generator that yields remaining decoded frames.
  Generator<FramesPtr<media>> flush()
    requires TemporalMedia<media>;
};

/// Unique pointer to a Decoder instance.
template <MediaType media>
using DecoderPtr = std::unique_ptr<Decoder<media>>;

} // namespace spdl::core
