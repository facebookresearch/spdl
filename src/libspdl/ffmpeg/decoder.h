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

#include <functional>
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

  /// Flush the decoder and recreate the filter graph, to decode packets that
  /// do not continue the packets decoded before (e.g. another decoding
  /// group). Keeps the decoder and its threads.
  void reset();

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

  /// Decode the frames at the given indices, as `decode_packets` with frame
  /// indices, and pass each frame to `sink` as it is decoded (and filtered),
  /// instead of keeping them.
  ///
  /// @param packets Packets to decode.
  /// @param frame_indices Indices of the frames, strictly increasing.
  /// @param sink Called with each frame, which is valid during the call.
  void decode_packets(
      PacketsPtr<media> packets,
      const std::vector<int64_t>& frame_indices,
      const std::function<void(const AVFrame*)>& sink)
    requires VideoMedia<media>;

  /// Decode audio, video or image packets into one buffer.
  ///
  /// The same as `convert_frames(decode_packets(packets, num_frames).get())`,
  /// but each frame is copied into the buffer as it is decoded, and is not
  /// kept. When the filter graph only converts the pixel format to RGB24, the
  /// frames are converted straight into the buffer.
  ///
  /// @param packets Packets to decode.
  /// @param num_frames Maximum number of frames to decode. -1 for all.
  /// @param storage Optional storage of the buffer, as `convert_frames`
  /// takes. The frames are written into it, and a frame that does not fit
  /// raises an error.
  /// @return The buffer of the frames, with their metadata.
  CPUBufferPtr decode_packets_to_buffer(
      PacketsPtr<media> packets,
      int num_frames = -1,
      std::shared_ptr<CPUStorage> storage = nullptr);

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

/// Decode the frames at the given indices of the packets' time window, in
/// the order of the indices.
///
/// The indices count the frames of the time window in display order, and
/// can repeat (a repeated frame is decoded once) and go back. The packets
/// are split into decoding groups (see `extract_packets_at_indices`), and
/// only the groups of the selected frames are decoded. One decoder decodes
/// the groups one after another, reset between them. When the decoder threads
/// (`threads` of the decoder options; `0` for as many as the CPUs, at most 16)
/// are more than one and there are several groups, the groups are decoded in
/// parallel instead, by as many decoders as the threads (at most one per
/// group), which share the threads for frame threading. The frames are the
/// same either way. Without `h264_idr_split` (the original grouping), each
/// group is decoded by a new decoder, one after another.
///
/// @param packets Video packets.
/// @param indices Indices of the frames, each less than the number of frames
/// of the time window.
/// @param cfg Decoder configuration.
/// @param filter_desc Filter graph description.
/// @param h264_idr_split Split H.264 at IDR access units only.
/// @param selected Decode only the selected frames (see
/// `Decoder::decode_packets` with frame indices), and pass them, from all the
/// groups in display order, through one filter graph. Otherwise, all the
/// frames of a group up to its last selected frame are decoded and filtered
/// (one filter graph per group), and the selected ones are taken from the
/// filtered frames.
/// @return The frames. If the filter graph outputs a different number of
/// frames than selected (e.g. `fps=`), the frames it outputs from the
/// selected frames, each selected once, in display order.
VideoFramesPtr decode_frames_at(
    const VideoPacketsPtr& packets,
    const std::vector<size_t>& indices,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool h264_idr_split,
    bool selected);

/// `convert_frames(decode_frames_at(...))`, but with a pixel format conversion
/// (or no filter), each selected frame is written into its place in the
/// buffer as it is decoded (with swscale straight into the buffer, see
/// `DirectConverter`), and a repeated frame is copied there; the frames are
/// not kept. Other filters take `decode_frames_at`. `storage` is the optional
/// storage of the buffer, as `convert_frames` takes.
CPUBufferPtr decode_frames_at_to_buffer(
    const VideoPacketsPtr& packets,
    const std::vector<size_t>& indices,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool h264_idr_split,
    bool selected,
    std::shared_ptr<CPUStorage> storage = nullptr);

} // namespace spdl::core
