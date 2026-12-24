/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/ffmpeg/detail/wrappers.h"

#include <string_view>

struct AVFormatContext;
struct AVStream;

namespace spdl::core::detail {

// FLAC data in memory, as one packet.
//
// FFmpeg's FLAC demuxer finds the frames with a parser, which checks the
// CRC of the candidate frames byte by byte. This takes about a third of the
// time to decode a FLAC file. The FLAC decoder does not need it: given the
// frames as one packet, it decodes one frame per call and returns the size
// of the frame, and libavcodec passes it the rest of the packet.
//
// So for the whole FLAC data in memory, the demuxer outputs all the frames
// (the data after the metadata blocks) as one packet, with the duration of
// the stream. The output of the decoder does not change.
//
// `SPDL_FLAC_SINGLE_PACKET=0`, read once, turns it off.

// The packet of all the frames of `data`, the FLAC data that `fmt_ctx`
// opened, for `stream`. nullptr if the data cannot be read this way (not
// FLAC, unknown duration, or broken metadata blocks).
AVPacketPtr make_flac_packet(
    std::string_view data,
    const AVFormatContext* fmt_ctx,
    const AVStream* stream);

} // namespace spdl::core::detail
