/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

namespace spdl::core {

//////////////////////////////////////////////////////////////////////////////////
// Glog utilities
//////////////////////////////////////////////////////////////////////////////////

/// Initialize Google logging (glog). Does nothing when libspdl is built
/// without glog.
///
/// @param name Program name for logging.
void init_glog(const char* name);

} // namespace spdl::core
