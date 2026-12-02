/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/logging.h>

#include <glog/logging.h>

#ifdef GLOG_NEWER_THAN_FIVE
using google::IsGoogleLoggingInitialized;
#else
namespace google {
namespace glog_internal_namespace_ {
bool IsGoogleLoggingInitialized();
} // namespace glog_internal_namespace_
} // namespace google

using google::glog_internal_namespace_::IsGoogleLoggingInitialized;
#endif

namespace spdl::core {

//////////////////////////////////////////////////////////////////////////////////
// Utilities for Glog
//////////////////////////////////////////////////////////////////////////////////
void init_glog(const char* name) {
  if (!IsGoogleLoggingInitialized()) {
    ::google::InitGoogleLogging(name);
    ::google::InstallFailureSignalHandler();
  }
}

} // namespace spdl::core
