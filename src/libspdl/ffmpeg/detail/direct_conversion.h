/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <memory>
#include <string>

struct AVFrame;

namespace spdl::core::detail {

class VideoBufferWriter;

// Whether the filter graph only converts the pixel format
// (`buffer=...,format=pix_fmts=X,buffersink`), so that it outputs one frame
// per frame.
bool is_pixel_format_conversion(const std::string& filter_desc);

// Whether the filter graph only converts the pixel format to RGB24
// (`buffer=...,format=pix_fmts=rgb24,buffersink`), as `DirectConverter`
// handles.
bool is_rgb24_conversion(const std::string& filter_desc);

// Converts decoded YUV video frames to RGB, for a filter graph that only
// converts the pixel format (`buffer=...,format=pix_fmts=rgb24,buffersink`,
// the default of `get_video_filter_desc`), straight into the output buffer (see
// `yuv_to_rgb`), instead of converting them into frames of the filter graph
// and copying those. The color matrix and range follow the frame's tags, as
// the filter graph's `scale` filter does (untagged: BT.601, limited range);
// the chroma of a 2x2 or 2x1 block applies to each of its pixels. Frames of
// other formats or matrices take the filter graph.
class DirectConverter {
  struct Impl;
  std::unique_ptr<Impl> impl_;

  explicit DirectConverter(std::unique_ptr<Impl> impl);

 public:
  // nullptr if `filter_desc` does more than converting the pixel format to
  // RGB. With `never_direct` (for tests), every frame takes the filter graph.
  static std::unique_ptr<DirectConverter> create(
      const std::string& filter_desc,
      bool never_direct = false);
  ~DirectConverter();

  DirectConverter(const DirectConverter&) = delete;
  DirectConverter& operator=(const DirectConverter&) = delete;
  DirectConverter(DirectConverter&&) = delete;
  DirectConverter& operator=(DirectConverter&&) = delete;

  void write(const AVFrame* frame, VideoBufferWriter& writer);
  // Flush the filter graph, after the last frame.
  void flush(VideoBufferWriter& writer);

  // The number of frames converted directly (for tests).
  size_t num_direct() const;
};

} // namespace spdl::core::detail
