/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/color.h>

#include <cstdint>

struct CUstream_st;
using CUstream = CUstream_st*;

namespace spdl::cuda::detail {

// Batched version (multiple frames in single kernel launch)
void nv12_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int dst_pitch,
    int width,
    int height,
    int num_frames,
    const core::YuvToRgb& coefficients);

void nv12_to_planar_bgr(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int dst_pitch,
    int width,
    int height,
    int num_frames,
    const core::YuvToRgb& coefficients);

// Converts one frame of 10-bit 4:2:0 YUV in an NVDEC P016 surface (`height`
// rows of luma, then `height / 2` rows of interleaved chroma, `src_pitch`
// bytes apart, with the value in the 10 most significant bits of each 16-bit
// sample) into planar RGB (or BGR) of `[3, height, width]`. The width and the
// height must be even.
//
// The chroma is interpolated as the CPU conversion of 10-bit frames does it
// (`core::detail::ChromaUpsampling::Bicubic`): each luma row takes 4 chroma
// rows with the weights `core::detail::kChromaTaps`, and a chroma sample
// applies to its two pixels of a row. The conversion uses the fixed-point
// arithmetic of `core::detail::YuvToRgbCoefficients`, so the result is the
// same as the CPU's.
void p016_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& coefficients);

// Converts one frame in a P016 surface (see `p016_to_planar_rgb`) into NV12
// of `[height * 3 / 2, width]`, with each sample rounded to 8 bits.
void p016_to_nv12(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    uint8_t* dst,
    int width,
    int height);

// Converts one frame of planar 4:4:4 YUV in an NVDEC YUV444 surface (three
// planes of `height` rows of `src_pitch` bytes) into planar RGB (or BGR) of
// `[3, height, width]`. With `high_depth` (a YUV444_16Bit surface), the
// samples are 16 bits with the value in the most significant bits, and the
// conversion uses their 10 most significant bits. The conversion uses the
// fixed-point arithmetic of `core::detail::YuvToRgbCoefficients`, so the
// result is the same as the CPU's.
void yuv444_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    bool high_depth,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& coefficients);

// Converts one frame in a 4:4:4 surface (see `yuv444_to_planar_rgb`) into
// NV12 of `[height * 3 / 2, width]`: the luma samples, and each chroma sample
// the mean of a 2x2 block, rounded to 8 bits. The width and the height must be
// even.
void yuv444_to_nv12(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    bool high_depth,
    uint8_t* dst,
    int width,
    int height);

} // namespace spdl::cuda::detail
