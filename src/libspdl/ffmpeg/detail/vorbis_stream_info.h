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
#include <libavformat/avformat.h>
}

namespace spdl::core::detail {

// The values of the identification header of a Vorbis stream that the
// decoder uses for the codec parameters.
struct VorbisStreamParameters {
  int num_channels = 0;
  int sample_rate = 0;
};

// Parses the Vorbis headers of `extradata` (the identification, comment and
// setup headers, laced as the Ogg demuxer stores them).
//
// Returns `std::nullopt` when the decoder can reject the headers or can set
// other values than the probe: malformed lacing or identification header,
// invalid block sizes, a third header that is not the setup header, or more
// than 8 channels.
std::optional<VorbisStreamParameters> parse_vorbis_stream_parameters(
    std::span<const uint8_t> extradata);

// Fills the codec parameters of the only stream of an Ogg Vorbis input
// without decoding, so that `avformat_find_stream_info` is not necessary:
// the planar float sample format and the channel layout of the decoder. The
// input must be seekable (its duration is known), and the headers must be
// eligible (see `parse_vorbis_stream_parameters`) and agree with the values
// of the demuxer.
//
// Returns the index of the stream (0), or -1 when the input is not eligible.
// Then the caller must call `avformat_find_stream_info`. The codec parameters
// do not change when the function returns -1.
int fill_vorbis_stream_info(AVFormatContext* fmt_ctx);

} // namespace spdl::core::detail
