/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/tracing.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"

#include <memory>
#include <utility>

// Workaround for -Werror,-Wunused-variable in case SPDL_USE_TRACING
// is not defined. It hides the variable name.
#ifdef SPDL_USE_TRACING
#define _(var_name) var_name
#else
#define _(var_name)
#endif

namespace spdl::core {

////////////////////////////////////////////////////////////////////////////////
// Tracing
////////////////////////////////////////////////////////////////////////////////
TracingSession::TracingSession(void* s) : sess_(s) {}
TracingSession::TracingSession(TracingSession&& other) noexcept {
  *this = std::move(other);
}
TracingSession& TracingSession::operator=(TracingSession&& other) noexcept {
  using std::swap;
  swap(sess_, other.sess_);
  return *this;
}
TracingSession::~TracingSession() {
  if (sess_) {
    stop();
  }
}

void TracingSession::init() {
  static const bool initialized = [] {
#ifdef SPDL_USE_TRACING
    detail::init_perfetto();
#else
    SPDL_LOG(WARNING) << "Tracing is not enabled.";
#endif
    return true;
  }();
  (void)initialized;
}

void TracingSession::config(const std::string& _(process_name)) {
#ifdef SPDL_USE_TRACING
  detail::configure_perfetto(process_name);
#endif
}

void TracingSession::start(int _(fd), int _(buffer_size_in_kb)) {
#ifdef SPDL_USE_TRACING
  if (sess_) {
    SPDL_FAIL("Tracing session is active.");
  }
  sess_ = static_cast<void*>(
      detail::start_tracing_session(fd, buffer_size_in_kb).release());
#endif
}

void TracingSession::stop() {
#ifdef SPDL_USE_TRACING
  if (!sess_) {
    SPDL_FAIL("Tracing session is not active.");
  }
  std::unique_ptr<perfetto::TracingSession> p;
  p.reset(static_cast<perfetto::TracingSession*>(sess_));
  sess_ = nullptr;
  detail::stop_tracing_session(std::move(p));
#endif
}

std::unique_ptr<TracingSession> init_tracing() {
  return std::make_unique<TracingSession>();
}

template <typename Number>
  requires std::same_as<Number, int> || std::same_as<Number, double>
void trace_counter(int _(i), Number _(val)) {
#ifdef SPDL_USE_TRACING

#define _CASE(i)                                \
  case i: {                                     \
    TRACE_COUNTER("other", "Counter " #i, val); \
    return;                                     \
  }

  switch (i) {
    _CASE(0)
    _CASE(1)
    _CASE(2)
    _CASE(3)
    _CASE(4)
    _CASE(5)
    _CASE(6)
    _CASE(7)
    default:
      SPDL_FAIL(
          detail::format(
              "Counter {} is not supported. The valid value range is [0, 7].",
              i));
  }
#undef _CASE

#endif
}

template void trace_counter<int>(int i, int counter);
template void trace_counter<double>(int i, double counter);

void trace_event_begin(const std::string& _(name)) {
#ifdef SPDL_USE_TRACING
  TRACE_EVENT_BEGIN("other", perfetto::DynamicString{name});
#endif
}

void trace_event_end() {
#ifdef SPDL_USE_TRACING
  TRACE_EVENT_END("other");
#endif
}

} // namespace spdl::core
