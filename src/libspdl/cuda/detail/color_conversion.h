/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/color.h>
#include <libspdl/core/detail/yuv_to_rgb.h>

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

// Converts one frame of 4:2:0 YUV in an NVDEC NV12 surface (8 bits) or, with
// `high_depth`, P016 surface (`height` rows of luma, then `(height + 1) / 2`
// rows of `(width + 1) / 2` interleaved chroma pairs, `src_pitch` bytes
// apart, with the value in the 10 most significant bits of each 16-bit
// sample) into planar RGB (or BGR) of `[3, height, width]`.
//
// The conversion is that of the CPU (`core::detail::yuv_to_rgb`) with
// `core::detail::ChromaUpsampling::Bilinear` at the siting `h_siting` and
// `v_siting`, the fixed-point arithmetic of
// `core::detail::YuvToRgbCoefficients` of `coefficients`, and with `jpeg`
// (8-bit samples only), the arithmetic of the reference JPEG decoder. Thus,
// the result is the same as the CPU's.
void yuv420_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    bool high_depth,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& coefficients,
    bool jpeg,
    core::ChromaSiting h_siting,
    core::ChromaSiting v_siting);

// Converts one frame in a P016 surface (see `yuv420_to_planar_rgb`) into NV12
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
// fixed-point arithmetic of `core::detail::YuvToRgbCoefficients`, and with
// `jpeg` (8-bit samples only), the arithmetic of the reference JPEG decoder,
// so the result is the same as the CPU's.
void yuv444_to_planar_rgb(
    CUstream stream,
    const uint8_t* src,
    int src_pitch,
    bool high_depth,
    uint8_t* dst,
    int width,
    int height,
    bool bgr,
    const core::YuvToRgb& coefficients,
    bool jpeg);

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
