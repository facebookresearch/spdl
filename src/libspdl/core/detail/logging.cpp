/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/format.h"

#ifndef SPDL_USE_GLOG
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#endif

namespace spdl::core::detail {

// TODO: Add stacktrace
std::string get_err_str(
    const std::string_view msg,
    const source_location& location) {
  return detail::format(
      "{} ({}:{})", msg, location.file_name(), location.line());
}

std::string get_internal_err_str(
    const std::string_view msg,
    const source_location& location) {
  return detail::format(
      "[INTERNAL ASSERTION FAILED] {} ({}:{})",
      msg,
      location.file_name(),
      location.line());
}

#ifndef SPDL_USE_GLOG

namespace {
int env_int(const char* name, int default_value) {
  const char* value = std::getenv(name);
  if (!value) {
    return default_value;
  }
  int ret = default_value;
  std::from_chars(value, value + std::strlen(value), ret);
  return ret;
}

int stderr_threshold() {
  static const int threshold =
      env_int("GLOG_stderrthreshold", kLogSeverity_WARNING);
  return threshold;
}

int verbosity() {
  static const int level = env_int("GLOG_v", 0);
  return level;
}

std::string_view basename(std::string_view path) {
  if (auto pos = path.find_last_of("/\\"); pos != std::string_view::npos) {
    return path.substr(pos + 1);
  }
  return path;
}
} // namespace

bool log_is_on(int severity) {
  return severity >= stderr_threshold();
}

bool vlog_is_on(int level) {
  return level <= verbosity();
}

LogMessage::LogMessage(int severity, const char* file, int line)
    : severity_(severity), file_(file), line_(line) {}

LogMessage::~LogMessage() {
  constexpr std::string_view kLetters = "IWE";
  const auto msg = detail::format(
      "{} {}:{}] {}\n",
      kLetters[severity_],
      basename(file_),
      line_,
      stream_.str());
  std::fwrite(msg.data(), 1, msg.size(), stderr);
}

#endif // SPDL_USE_GLOG

} // namespace spdl::core::detail
