/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <span>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

namespace spdl::core::detail {

// The codec parameters that the stream-info probe sets for an H.264 stream.
// The decoder gets them from the sequence parameter set (SPS) when it
// decodes the first frame, and the parser sets the field order.
struct H264StreamParameters {
  AVPixelFormat format = AV_PIX_FMT_NONE;
  int width = 0;
  int height = 0;
  AVRational sample_aspect_ratio = {0, 1};
  AVFieldOrder field_order = AV_FIELD_UNKNOWN;
  AVColorRange color_range = AVCOL_RANGE_UNSPECIFIED;
  AVColorPrimaries color_primaries = AVCOL_PRI_UNSPECIFIED;
  AVColorTransferCharacteristic color_trc = AVCOL_TRC_UNSPECIFIED;
  AVColorSpace color_space = AVCOL_SPC_UNSPECIFIED;
  AVChromaLocation chroma_location = AVCHROMA_LOC_UNSPECIFIED;
  int profile = 0;
  int level = 0;
  int bits_per_raw_sample = 0;
  int video_delay = 0;
  // The frame rate of the SPS timing information. {0, 1} if it is absent.
  AVRational framerate = {0, 1};
};

// Gets the parameters of an H.264 stream from the only SPS and the only
// picture parameter set (PPS) of its `avcC` extradata. The container values
// in `codecpar` are the starting values, as in the decoder.
//
// Returns `std::nullopt` when the result can differ from the values that the
// probe gives: no `avcC` extradata, more than one SPS or PPS, malformed or
// out-of-range values, no reorder depth (bitstream restriction), interlaced
// or field-coded frames without a known field order, or a pixel format other
// than 8-bit or 10-bit 4:2:0, 4:2:2 and 4:4:4.
std::optional<H264StreamParameters> parse_h264_stream_parameters(
    const AVCodecParameters* codecpar);

// Checks the NAL units of the first sample of an H.264 stream in an MP4/MOV
// input, up to its first slice. `head` is the start of the sample. The
// `avcC` extradata of `codecpar` sets the NAL unit length size.
//
// Returns true when the decoder gets the same codec parameters from the
// sample as from the extradata: each SPS and PPS of the sample is a copy of
// the one in the extradata, and no supplemental enhancement information
// (SEI) message changes a codec parameter. Returns false for other NAL unit
// types, malformed data, and when `head` ends before the first slice.
bool is_first_sample_consistent(
    std::span<const uint8_t> head,
    const AVCodecParameters* codecpar);

// Fills the codec parameters of the only video stream of an MP4/MOV input
// without decoding frames, so that `avformat_find_stream_info` is not
// necessary for it. The stream must be H.264 with its parameter sets in the
// `avcC` extradata (see `parse_h264_stream_parameters`), and its first sample
// must agree with them (see `is_first_sample_consistent`).
//
// Returns the index of the stream, or -1 when the input is not eligible.
// Then the caller must call `avformat_find_stream_info`. The codec
// parameters do not change when the function returns -1.
int fill_stream_info_without_decoding(AVFormatContext* fmt_ctx);

} // namespace spdl::core::detail
