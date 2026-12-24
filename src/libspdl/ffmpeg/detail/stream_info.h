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
#include <string>

#include "libspdl/ffmpeg/detail/wrappers.h"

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

// The codec parameters that the stream-info probe sets for a JPEG image. The
// decoder gets them from the frame header (SOF) and the JFIF segment. The
// other values that the probe sets are the same for every such image: 8-bit
// samples, full range, the BT.601 matrix and centered chroma.
struct JpegStreamParameters {
  AVPixelFormat format = AV_PIX_FMT_NONE;
  int width = 0;
  int height = 0;
  // The profile of FFmpeg's decoder, which is the code of the SOF marker.
  int profile = 0;
  AVRational sample_aspect_ratio = {0, 1};
};

// The result of `parse_jpeg_stream_parameters`.
enum class JpegHeaderStatus {
  Found, ///< The parameters are known.
  Truncated, ///< `data` ends before the frame header.
  Ineligible, ///< The probe is necessary (see `parse_jpeg_stream_parameters`).
};

// Parses the segments of a JPEG image from its start (`data`) to its frame
// header.
//
// The parameters are found only for baseline, extended or progressive
// Huffman-coded images of 8-bit YCbCr samples, whose chroma is 4:2:0, 4:2:2
// or 4:4:4 (luma sampling factors 2x2, 2x1 or 1x1, and 1x1 for chroma), and
// whose segments before the frame header are only JFIF, Exif, XMP or ICC
// profile segments, comments, quantization and Huffman tables, and restart
// intervals. Other images are ineligible: other sample formats, RGB component
// IDs, other application segments (for example Adobe), comments that the
// decoder interprets, and malformed segments.
JpegHeaderStatus parse_jpeg_stream_parameters(
    std::span<const uint8_t> data,
    JpegStreamParameters& params);

// Fills the codec parameters of a JPEG image input (`jpeg_pipe`, or `image2`
// with one MJPEG stream) without decoding, so that `avformat_find_stream_info`
// is not necessary for it. The image must be eligible (see
// `parse_jpeg_stream_parameters`), and the input seekable, so that the header
// can be read and the position restored.
//
// Returns the index of the stream (0), or -1 when the input is not eligible.
// Then the caller must call `avformat_find_stream_info`. The codec
// parameters do not change when the function returns -1.
int fill_jpeg_stream_info(AVFormatContext* fmt_ctx);

// Whether `data` is one complete JPEG image: the start of image (SOI) at the
// start, then segments and entropy-coded data, and the end of image (EOI) as
// its last two bytes, with no other SOI or EOI. Several images in a row (for
// example raw MJPEG, or an MPO file) and data after the EOI are not.
bool is_single_jpeg(std::span<const uint8_t> data);

// The input format that FFmpeg chooses for in-memory `data` that is one
// complete JPEG image (`jpeg_pipe`, see `is_single_jpeg`), so that the caller
// can open it without FFmpeg's format probe, which tries every input format.
// `std::nullopt` for other data, and when the environment variable
// `SPDL_SKIP_JPEG_FORMAT_PROBE` is "0" (read once per process).
std::optional<std::string> get_jpeg_input_format(std::span<const uint8_t> data);

// Open a local file with the extension `.jpg` or `.jpeg` (any case) whose
// first bytes are the JPEG start of image (and not JPEG-LS) with `image2`,
// the input format that FFmpeg's format probe chooses for such a file,
// without the probe. As the probe does, it opens the I/O context of the file
// first, so the image is read from the file that is opened (`image2` alone
// opens the file by its name when it reads the image), and the stream
// information can come from the header (see `fill_jpeg_stream_info`). Only
// the first 4 bytes are read.
//
// Returns nullptr for other paths (URLs and the image sequence patterns of
// `image2`), other files, and when the environment variable
// `SPDL_SKIP_JPEG_FORMAT_PROBE` is "0" (read once per process). Then the
// caller opens the input with the probe.
AVFormatInputContextPtr open_jpeg_path(const std::string& path);

// The stream parameters of in-memory `data` that `get_jpeg_input_format`
// opens with `jpeg_pipe`, and whose parameters `fill_jpeg_stream_info` finds
// from the header. `std::nullopt` for other data.
std::optional<JpegStreamParameters> get_single_jpeg_parameters(
    std::span<const uint8_t> data);

} // namespace spdl::core::detail
