/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#ifndef SPDL_USE_TRACING

#define TRACE_COUNTER(...)
#define TRACE_EVENT(...)
#define TRACE_EVENT_BEGIN(...)
#define TRACE_EVENT_END(...)
#define TRACE_EVENT_INSTANT(...)

#else

#include <perfetto.h>

PERFETTO_DEFINE_CATEGORIES(
    perfetto::Category("demuxing").SetDescription("Demuxing events"),
    perfetto::Category("decoding").SetDescription("Decoding events"),
    perfetto::Category("encoding").SetDescription("Encoding events"),
    perfetto::Category("nvdec").SetDescription("Decoding events using NVDEC"),
    perfetto::Category("other").SetDescription(
        "Other events used for testing"));

namespace spdl::core::detail {
void init_perfetto();
void configure_perfetto(const std::string& process_name);

std::unique_ptr<perfetto::TracingSession> start_tracing_session(
    int fd,
    int buffer_size_in_kb);
void stop_tracing_session(std::unique_ptr<perfetto::TracingSession> sess);

} // namespace spdl::core::detail

#ifdef SPDL_USE_TORCH_RECORD_FUNCTION

// Use PyTorch record_function for TRACE_EVENT so that the trace shows
// up on PyTorch profiler.
// Note: Currently `_ExperimentalConfig(profile_all_threads=True)` is required
// to show the traces in subthreads.

#include <ATen/record_function.h>
#include <torch/csrc/autograd/record_function_ops.h>

#include <string>
#include <string_view>

#define SPDL_CONCAT_IMPL(x, y) x##y
#define SPDL_CONCAT(x, y) SPDL_CONCAT_IMPL(x, y)

namespace spdl::core::detail {

// A scope that the PyTorch profiler records. When no profiler (or other
// callback) is active, it creates no record, and costs one atomic load.
class TorchRecordScope {
  c10::intrusive_ptr<torch::autograd::profiler::PythonRecordFunction> rec_;

 public:
  explicit TorchRecordScope(std::string_view name) {
    if (at::hasCallbacksForScope(at::RecordScope::USER_SCOPE)) {
      rec_ = torch::autograd::profiler::record_function_enter_new(
          std::string{name});
    }
  }
  TorchRecordScope(const TorchRecordScope&) = delete;
  TorchRecordScope& operator=(const TorchRecordScope&) = delete;
  TorchRecordScope(TorchRecordScope&&) = delete;
  TorchRecordScope& operator=(TorchRecordScope&&) = delete;
  ~TorchRecordScope() {
    if (rec_) {
      rec_->record.end();
    }
  }
};

} // namespace spdl::core::detail

#undef TRACE_EVENT
#define TRACE_EVENT(category, name, ...)                  \
  const spdl::core::detail::TorchRecordScope SPDL_CONCAT( \
      pytorch_record_scope_, __COUNTER__) {               \
    name                                                  \
  }
#endif

#endif
