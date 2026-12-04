/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>
#include <libspdl/cuda/types.h>

#include <cuviddec.h>
#include <nvcuvid.h>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace spdl::cuda::detail {

cudaVideoCodec convert_codec_id(spdl::core::CodecID);

// Whether an H.264/HEVC packet is in Annex B format (start codes), as NVDEC
// requires, rather than length-prefixed (AVCC/HVCC, as in MP4). A packet that
// starts with a 3-byte start code but is exactly a sequence of 4-byte
// big-endian lengths and NAL units is length-prefixed: its first NAL unit has
// 256 to 511 bytes.
bool is_annex_b(std::string_view packet);

const char* get_codec_name(cudaVideoCodec codec);

const char* get_chroma_name(cudaVideoChromaFormat chroma);

void check_support(CUVIDEOFORMAT* fmt, CUVIDDECODECAPS caps);

bool is_compatible(const CUVIDEOFORMAT* fmt, const CUVIDDECODECAPS& caps);

void reconfigure_decoder(
    CUvideodecoder decoder,
    const CUVIDDECODECREATEINFO& create_info);

CUvideodecoder get_decoder(CUVIDDECODECREATEINFO* param);

CUVIDDECODECREATEINFO get_create_info(
    CUvideoctxlock lock,
    CUVIDEOFORMAT* video_fmt,
    cudaVideoSurfaceFormat surface_fmt,
    unsigned long max_width,
    unsigned long max_height,
    const CropArea& crop,
    int target_width,
    int target_height,
    unsigned int num_output_surfaces);

cudaVideoSurfaceFormat get_output_sufrace_format(
    CUVIDEOFORMAT* video_fmt,
    CUVIDDECODECAPS* decode_caps);

CUVIDDECODECAPS check_capacity(
    CUVIDEOFORMAT* video_fmt,
    std::vector<CUVIDDECODECAPS>& cache);

const char* get_surface_format_name(cudaVideoSurfaceFormat surface_fmt);

std::string print(const CUVIDEOFORMAT*);
std::string print(const CUVIDDECODECAPS*);
std::string print(const CUVIDPICPARAMS*);
std::string print(const CUVIDPARSERDISPINFO*);
std::string print(const CUVIDSEIMESSAGEINFO*);
std::string print(const CUVIDDECODECREATEINFO*);

std::string get_diff(
    const CUVIDDECODECREATEINFO& i1,
    const CUVIDDECODECREATEINFO& i2);

} // namespace spdl::cuda::detail
