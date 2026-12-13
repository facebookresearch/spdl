/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuviddec.h>
#include <nvcuvid.h>

#include <string>
#include <vector>

namespace spdl::cuda::detail {

void check_support(CUVIDEOFORMAT* fmt, CUVIDDECODECAPS caps);

bool is_compatible(const CUVIDEOFORMAT* fmt, const CUVIDDECODECAPS& caps);

CUVIDDECODECAPS check_capacity(
    CUVIDEOFORMAT* video_fmt,
    std::vector<CUVIDDECODECAPS>& cache);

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
