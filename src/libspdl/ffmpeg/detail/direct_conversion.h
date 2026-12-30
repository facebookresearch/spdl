/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/core/types.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

struct AVFrame;

namespace spdl::core::detail {

class VideoBufferWriter;
class VideoSlotWriter;

// Whether the filter graph only converts the pixel format
// (`buffer=...,format=pix_fmts=X,buffersink`), so that it outputs one frame
// per frame.
bool is_pixel_format_conversion(const std::string& filter_desc);

// Whether the filter graph only converts the pixel format to RGB24
// (`buffer=...,format=pix_fmts=rgb24,buffersink`), as `DirectConverter`
// handles.
bool is_rgb24_conversion(const std::string& filter_desc);

// Whether `convert_to_rgb24` converts `frame` with `chroma`: a decoded YUV
// frame that `DirectConverter` converts directly (the same pixel formats,
// color matrices, ranges, chroma locations and sizes), or a frame of the PNG
// decoder's RGBA, PAL8 or gray (8-bit, with alpha, or 16-bit big-endian; not
// limited range) formats, which `swscale` converts without interpolation or
// dithering.
bool can_convert_to_rgb24(const AVFrame* frame, ChromaUpsamplingMode chroma);

// Convert `frame` to RGB24 with `yuv_to_rgb`, as `DirectConverter` converts
// it, or for the PNG decoder's formats, as `swscale` converts it, into `dst`
// (rows `linesize` bytes apart).
// Throws if `can_convert_to_rgb24` is false.
void convert_to_rgb24(
    const AVFrame* frame,
    uint8_t* dst,
    ptrdiff_t linesize,
    ChromaUpsamplingMode chroma);

// Convert `frame` to a new RGB24 frame, or return nullptr if
// `can_convert_to_rgb24` is false. The new frame takes the properties of
// `frame` (timestamp, metadata), tagged as full-range RGB.
AVFramePtr convert_to_rgb24(const AVFrame* frame, ChromaUpsamplingMode chroma);

// Converts decoded YUV video frames to RGB, for a filter graph that only
// converts the pixel format (`buffer=...,format=pix_fmts=rgb24,buffersink`,
// the default of `get_video_filter_desc`), straight into the output buffer (see
// `yuv_to_rgb`), instead of converting them into frames of the filter graph
// and copying those. The color matrix and range follow the frame's tags, as
// the filter graph's `scale` filter does (untagged: BT.601, limited range).
// With `ChromaUpsamplingMode::Bilinear`, the chroma is interpolated
// (`ChromaUpsampling::Bilinear`) at the frame's chroma location (untagged:
// center, as the `scale` filter takes it), and 8-bit full-range BT.601
// frames (JPEG) take the arithmetic of the reference JPEG decoder; frames
// whose chroma is at the bottom of its block take the filter graph.
// With `ChromaUpsamplingMode::Nearest`, the chroma of a 2x2 or 2x1 block
// applies to each of its pixels, except that the chroma rows of 10-bit
// 4:2:0 frames are interpolated (`ChromaUpsampling::Bicubic`), as the filter
// graph's `swscale` does; with an odd width or height, the last column or
// row takes the last chroma sample, and 10-bit frames whose subsampled width
// or height is odd take the filter graph. Frames of other formats or
// matrices take the filter graph.
class DirectConverter {
  struct Impl;
  std::unique_ptr<Impl> impl_;

  explicit DirectConverter(std::unique_ptr<Impl> impl);

 public:
  // nullptr if `filter_desc` does more than converting the pixel format to
  // RGB. With `async`, the direct conversions run on worker threads while the
  // caller decodes the next frames; `wait` waits for them. There is one
  // thread, and up to `max_threads` (default: `get_max_conversion_threads`)
  // when the conversions do not keep up with the caller (8 frames wait for
  // conversion), each converting a different frame.
  // With `never_direct` (for tests), every frame takes the filter graph.
  // `ten_bit` says whether 10-bit frames are converted directly (default:
  // `is_10bit_conversion_enabled`); without it, they take the filter graph.
  static std::unique_ptr<DirectConverter> create(
      const std::string& filter_desc,
      ChromaUpsamplingMode chroma,
      bool async = false,
      bool never_direct = false,
      std::optional<bool> ten_bit = std::nullopt,
      std::optional<int> max_threads = std::nullopt);
  ~DirectConverter();

  DirectConverter(const DirectConverter&) = delete;
  DirectConverter& operator=(const DirectConverter&) = delete;
  DirectConverter(DirectConverter&&) = delete;
  DirectConverter& operator=(DirectConverter&&) = delete;

  // Write a frame into the next place of `writer`. With `async`, the frames
  // written are complete only after `wait`.
  void write(const AVFrame* frame, VideoBufferWriter& writer);
  // Write a frame into the `k`-th place of `writer`. With `async`, the frame
  // is complete only after `wait`.
  void write(const AVFrame* frame, VideoSlotWriter& writer, size_t k);
  // Flush the filter graph, after the last frame, and wait.
  void flush(VideoBufferWriter& writer);
  // Wait for the conversions started; rethrow their error, if any.
  void wait();
  // The conversions started so far, to wait for with `wait(mark)`.
  uint64_t mark();
  void wait(uint64_t mark);

  // The number of frames converted directly (for tests).
  size_t num_direct() const;
  // The number of worker threads (for tests).
  size_t num_threads() const;
};

} // namespace spdl::core::detail
