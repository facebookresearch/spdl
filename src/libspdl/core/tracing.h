/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <concepts>
#include <memory>
#include <string>

namespace spdl::core {

//////////////////////////////////////////////////////////////////////////////////
// Tracing utilities
//////////////////////////////////////////////////////////////////////////////////

/// Tracing session for performance profiling.
///
/// TracingSession manages Perfetto tracing for profiling media operations.
class TracingSession {
  void* sess_ = nullptr;

 public:
  /// Construct a tracing session.
  ///
  /// @param sess Optional session pointer.
  explicit TracingSession(void* sess = nullptr);

  /// Deleted copy constructor.
  TracingSession(const TracingSession&) = delete;

  /// Deleted copy assignment operator.
  TracingSession& operator=(const TracingSession&) = delete;

  /// Move constructor.
  TracingSession(TracingSession&& other) noexcept;

  /// Move assignment operator.
  TracingSession& operator=(TracingSession&& other) noexcept;

  /// Destructor.
  ~TracingSession();

  /// Initialize the tracing session.
  void init();

  /// Configure the tracing session.
  ///
  /// @param process_name Name of the process being traced.
  void config(const std::string& process_name);

  /// Start tracing to a file descriptor.
  ///
  /// @param fd File descriptor to write trace data.
  /// @param buffer_size_in_kb Buffer size in kilobytes.
  void start(int fd, int buffer_size_in_kb);

  /// Stop tracing.
  void stop();
};

/// Initialize a tracing session.
///
/// @return Unique pointer to a TracingSession.
[[nodiscard]] std::unique_ptr<TracingSession> init_tracing();

/// Record a counter value for tracing.
///
/// @tparam Number `int` or `double`.
/// @param i Counter ID.
/// @param counter Counter value.
template <typename Number>
  requires std::same_as<Number, int> || std::same_as<Number, double>
void trace_counter(int i, Number counter);

/// Begin a trace event.
///
/// @param name Event name.
void trace_event_begin(const std::string& name);

/// End the current trace event.
void trace_event_end();

} // namespace spdl::core
