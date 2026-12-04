/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include <exception>
#include <string_view>
#include <version>

// CUDA interferes with <source_location> header
// https://forums.developer.nvidia.com/t/c-20s-source-location-compilation-error-when-using-nvcc-12-1/258026
#if defined SPDL_USE_CUDA && __has_include(<experimental/source_location>)
#include <experimental/source_location>
#elif defined __cpp_lib_source_location
#include <source_location>
#elif __has_include(<experimental/source_location>)
#include <experimental/source_location>
#else
#error \
    "Neither <source_location> or <experimental/source_location> is available."
#endif

namespace spdl::core::detail {

#if defined SPDL_USE_CUDA && __has_include(<experimental/source_location>)
using std::experimental::source_location;
#elif defined __cpp_lib_source_location
using std::source_location;
#else
using std::experimental::source_location;
#endif

std::string get_err_str(
    const std::string_view msg,
    const source_location& location);

std::string get_internal_err_str(
    const std::string_view msg,
    const source_location& location);

} // namespace spdl::core::detail

#define SPDL_FAIL(msg)                 \
  throw std::runtime_error(            \
      spdl::core::detail::get_err_str( \
          msg, spdl::core::detail::source_location::current()))

#define SPDL_FAIL_INTERNAL(msg)                 \
  throw spdl::core::InternalError(              \
      spdl::core::detail::get_internal_err_str( \
          msg, spdl::core::detail::source_location::current()))

////////////////////////////////////////////////////////////////////////////////
// Logging
////////////////////////////////////////////////////////////////////////////////
//
// libspdl logs only through these macros:
//
//   SPDL_LOG(severity) << ...;          // severity: INFO, WARNING or ERROR
//   SPDL_LOG_EVERY_N(severity, n) << ...;
//   SPDL_LOG_FIRST_N(severity, n) << ...;
//   SPDL_VLOG(level) << ...;
//   SPDL_VLOG_IS_ON(level)
//
// With `SPDL_USE_GLOG`, which the Buck build defines, they are glog's `LOG`,
// `LOG_EVERY_N`, `LOG_FIRST_N`, `VLOG` and `VLOG_IS_ON`. Otherwise (the CMake
// build) a minimal logger writes each message to stderr as one line. It reads
// glog's environment variables: a message is written if its severity is at
// least `GLOG_stderrthreshold` (0: INFO, 1: WARNING, 2: ERROR; default 1, since
// there are no log files), and `SPDL_VLOG(level)` if `level` is at most
// `GLOG_v` (default 0).
//
// To drop glog: delete the glog block below, `init_glog`'s glog code and the
// build dependency. Call sites do not change.

#ifdef SPDL_USE_GLOG

#include <glog/logging.h>

#define SPDL_LOG(severity) LOG(severity)
#define SPDL_LOG_EVERY_N(severity, n) LOG_EVERY_N(severity, n)
#define SPDL_LOG_FIRST_N(severity, n) LOG_FIRST_N(severity, n)
#define SPDL_VLOG(level) VLOG(level)
#define SPDL_VLOG_IS_ON(level) VLOG_IS_ON(level)

#else // Minimal logger.

#include <atomic>
#include <cstdint>
#include <ostream>
#include <sstream>

namespace spdl::core::detail {

// Severities, pasted onto the macro argument (`kLogSeverity_##severity`) so
// that a macro named like a severity (e.g. `ERROR` from <windows.h>) does not
// interfere.
inline constexpr int kLogSeverity_INFO = 0;
inline constexpr int kLogSeverity_WARNING = 1;
inline constexpr int kLogSeverity_ERROR = 2;

bool log_is_on(int severity);
bool vlog_is_on(int level);

inline bool every_n(std::atomic<uint64_t>& counter, uint64_t n) {
  return counter.fetch_add(1, std::memory_order_relaxed) % n == 0;
}

inline bool first_n(std::atomic<uint64_t>& counter, uint64_t n) {
  return counter.load(std::memory_order_relaxed) < n &&
      counter.fetch_add(1, std::memory_order_relaxed) < n;
}

// Collects one message and writes it to stderr on destruction.
class LogMessage {
  std::ostringstream stream_;
  int severity_;
  const char* file_;
  int line_;

 public:
  LogMessage(int severity, const char* file, int line);
  ~LogMessage();
  LogMessage(const LogMessage&) = delete;
  LogMessage& operator=(const LogMessage&) = delete;
  LogMessage(LogMessage&&) = delete;
  LogMessage& operator=(LogMessage&&) = delete;

  std::ostream& stream() {
    return stream_;
  }
};

// Turns `stream << ...` into a `void` expression for the conditional below.
struct LogVoidify {
  void operator&(std::ostream&) {}
};

} // namespace spdl::core::detail

// The message expression is evaluated only if `condition` holds.
#define SPDL_DETAIL_LOG_IF(severity_value, condition)                          \
  !(condition) ? (void)0                                                       \
               : ::spdl::core::detail::LogVoidify() &                          \
          ::spdl::core::detail::LogMessage(severity_value, __FILE__, __LINE__) \
              .stream()

#define SPDL_LOG(severity)                           \
  SPDL_DETAIL_LOG_IF(                                \
      ::spdl::core::detail::kLogSeverity_##severity, \
      ::spdl::core::detail::log_is_on(               \
          ::spdl::core::detail::kLogSeverity_##severity))

#define SPDL_LOG_EVERY_N(severity, n)                \
  SPDL_DETAIL_LOG_IF(                                \
      ::spdl::core::detail::kLogSeverity_##severity, \
      ::spdl::core::detail::every_n(                 \
          []() -> std::atomic<uint64_t>& {           \
            static std::atomic<uint64_t> counter{0}; \
            return counter;                          \
          }(),                                       \
          (n)) &&                                    \
          ::spdl::core::detail::log_is_on(           \
              ::spdl::core::detail::kLogSeverity_##severity))

#define SPDL_LOG_FIRST_N(severity, n)                \
  SPDL_DETAIL_LOG_IF(                                \
      ::spdl::core::detail::kLogSeverity_##severity, \
      ::spdl::core::detail::first_n(                 \
          []() -> std::atomic<uint64_t>& {           \
            static std::atomic<uint64_t> counter{0}; \
            return counter;                          \
          }(),                                       \
          (n)) &&                                    \
          ::spdl::core::detail::log_is_on(           \
              ::spdl::core::detail::kLogSeverity_##severity))

#define SPDL_VLOG(level)                       \
  SPDL_DETAIL_LOG_IF(                          \
      ::spdl::core::detail::kLogSeverity_INFO, \
      ::spdl::core::detail::vlog_is_on(level))

#define SPDL_VLOG_IS_ON(level) ::spdl::core::detail::vlog_is_on(level)

#endif

#define SPDL_WARN(msg)                                   \
  SPDL_LOG(WARNING) << (spdl::core::detail::get_err_str( \
      msg, spdl::core::detail::source_location::current()))
