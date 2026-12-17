/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/cuda/nvdec/types.h>
#include <libspdl/cuda/types.h>

#include <cuviddec.h>
#include <nvcuvid.h>

namespace spdl::cuda::detail {

CUVIDDECODECREATEINFO get_create_info(
    CUvideoctxlock lock,
    CUVIDEOFORMAT* video_fmt,
    cudaVideoSurfaceFormat surface_fmt,
    unsigned long max_width,
    unsigned long max_height,
    const CropArea& crop,
    int target_width,
    int target_height,
    unsigned int num_output_surfaces,
    OddSize odd_size = OddSize::Crop);

cudaVideoSurfaceFormat get_output_surface_format(
    CUVIDEOFORMAT* video_fmt,
    CUVIDDECODECAPS* decode_caps);

const char* get_surface_format_name(cudaVideoSurfaceFormat surface_fmt);

// The output surface formats (a mask of `1 << cudaVideoSurfaceFormat`) that
// SPDL converts frames from, for streams of `chroma`.
unsigned int get_supported_surface_formats(cudaVideoChromaFormat chroma);

CUvideodecoder create_decoder(CUVIDDECODECREATEINFO* param);

void reconfigure_decoder(
    CUvideodecoder decoder,
    const CUVIDDECODECREATEINFO& create_info);

} // namespace spdl::cuda::detail
