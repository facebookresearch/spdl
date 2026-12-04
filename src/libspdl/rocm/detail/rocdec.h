/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/// @file rocdec.h
/// @brief rocDecode's bitstream parser as `spdl::rocm::rocdec`.
///
/// The names libspdl_rocm uses from rocDecode (`rocdecode/rocparser.h`).

#include <rocdecode/rocparser.h>

#include <string>
#include <vector>

namespace spdl::rocm::rocdec {

// Types.
using ::RocdecAv1PicParams;
using ::RocdecAv1SliceParams;
using ::RocdecAvcIQMatrix;
using ::RocdecAvcPicParams;
using ::RocdecAvcSliceParams;
using ::RocdecHevcIQMatrix;
using ::RocdecHevcPicParams;
using ::RocdecHevcSliceParams;
using ::RocdecParserDispInfo;
using ::RocdecParserParams;
using ::RocdecPicParams;
using ::RocdecSourceDataPacket;
using ::rocDecStatus;
using ::RocdecTimeStamp;
using ::rocDecVideoChromaFormat;
using ::rocDecVideoCodec;
using ::RocdecVideoFormat;
using ::RocdecVideoParser;
using ::RocdecVp9PicParams;
using ::RocdecVp9SliceParams;

// Enumerators.
using ::ROCDEC_PKT_ENDOFPICTURE;
using ::ROCDEC_PKT_ENDOFSTREAM;
using ::ROCDEC_PKT_TIMESTAMP;
using ::ROCDEC_SUCCESS;
using ::rocDecVideoChromaFormat_420;
using ::rocDecVideoCodec_AV1;
using ::rocDecVideoCodec_AVC;
using ::rocDecVideoCodec_HEVC;
using ::rocDecVideoCodec_VP9;

// The parser API of `librocdecode.so.1`, which is loaded at run time (so that
// libspdl_rocm links no second HIP runtime). The first call loads it.
rocDecStatus rocDecCreateVideoParser(
    RocdecVideoParser* parser_handle,
    RocdecParserParams* params);
rocDecStatus rocDecParseVideoData(
    RocdecVideoParser parser_handle,
    RocdecSourceDataPacket* packet);
rocDecStatus rocDecDestroyVideoParser(RocdecVideoParser parser_handle);

/// Directories searched for `librocdecode.so.1` first. Must be called before
/// the first decode to take effect.
void set_search_dirs(std::vector<std::string> dirs);

/// Loads `librocdecode.so.1` (if not yet loaded) and returns its path.
/// Throws if it cannot be loaded.
const std::string& library_path();

} // namespace spdl::rocm::rocdec
