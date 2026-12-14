/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include <cuviddec.h>
#include <nvcuvid.h>

#include <string_view>

namespace spdl::cuda::detail {

cudaVideoCodec convert_codec_id(spdl::core::CodecID);

const char* get_codec_name(cudaVideoCodec codec);

const char* get_chroma_name(cudaVideoChromaFormat chroma);

// Whether an H.264/HEVC packet is in Annex B format (start codes), as NVDEC
// requires, rather than length-prefixed (AVCC/HVCC, as in MP4). A packet that
// starts with a 3-byte start code but is exactly a sequence of 4-byte
// big-endian lengths and NAL units is length-prefixed: its first NAL unit has
// 256 to 511 bytes.
bool is_annex_b(std::string_view packet);

} // namespace spdl::cuda::detail
