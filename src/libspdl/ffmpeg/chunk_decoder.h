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
#include <libspdl/core/packets.h>
#include <libspdl/ffmpeg/decoder.h>

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace spdl::core {

namespace detail {
class DirectConverter;
class VideoBufferWriter;
} // namespace detail

/// Decodes a video stream into buffers of a fixed number of frames.
///
/// The same as `convert_frames` of each chunk of `num_frames` frames that
/// streaming decoding yields, but each frame is written into the buffer of
/// its chunk as it leaves the decoder (and the filter graph), and is not
/// kept. When the filter graph only converts the pixel format, the
/// conversion writes straight into the buffer (see `DirectConverter`).
///
/// With a storage, every chunk handed out is entirely in it, as
/// `convert_frames` of each chunk with the storage gives, and is valid until
/// the next call. A storage smaller than a chunk raises an error. The frames
/// of a chunk are written straight into the storage when no earlier chunk
/// waits in it. Otherwise, and for the frames past the storage (the frames of
/// the next chunk that the decoder or the filter graph outputs with the
/// current chunk), the frames go to a buffer of their own, and the chunk is
/// copied into the storage when it is complete or handed out.
class VideoChunkDecoder {
  size_t num_frames_;
  std::shared_ptr<CPUStorage> storage_;
  std::unique_ptr<detail::DirectConverter> converter_;
  Decoder<MediaType::Video> decoder_;
  // Created for the first frame of each chunk.
  std::unique_ptr<detail::VideoBufferWriter> writer_;
  std::optional<Rational> time_base_;
  // The complete chunks, with the conversions to wait for before handing
  // them out (see `DirectConverter::mark`).
  std::deque<std::pair<CPUBufferPtr, uint64_t>> ready_;

  detail::VideoBufferWriter& get_writer();
  void write(const FramesPtr<MediaType::Video>& frames);
  void finish_full_chunks();

 public:
  /// @param codec The codec of the stream.
  /// @param cfg Decoder configuration.
  /// @param filter_desc Filter graph description.
  /// @param num_frames The number of frames of a chunk.
  /// @param storage Optional storage of the chunks.
  VideoChunkDecoder(
      const Codec<MediaType::Video>& codec,
      const std::optional<DecodeConfig>& cfg,
      const std::optional<std::string>& filter_desc,
      size_t num_frames,
      std::shared_ptr<CPUStorage> storage = nullptr);
  ~VideoChunkDecoder();

  VideoChunkDecoder(const VideoChunkDecoder&) = delete;
  VideoChunkDecoder& operator=(const VideoChunkDecoder&) = delete;
  VideoChunkDecoder(VideoChunkDecoder&&) = delete;
  VideoChunkDecoder& operator=(VideoChunkDecoder&&) = delete;

  /// Decode packets of the stream.
  void add_packets(VideoPacketsPtr packets);

  /// Flush the decoder at the end of the stream. The remaining frames make the
  /// last chunk, which can have fewer frames.
  void flush();

  /// The next complete chunk, or nullptr if none is ready.
  CPUBufferPtr pop();
};

} // namespace spdl::core
