/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// String formatting for libspdl and its Python bindings.
//
// Code formats strings only through this header: `format`, `format_string`
// and `join` in `spdl::core::detail`. They come from C++20 `<format>` when
// the standard library implements it, and from {fmt} otherwise.
//
// The {fmt} fallback exists for standard libraries without `std::format`
// (libstdc++ before 13, which includes fbcode's default platform, and libc++
// before 17). Defining `SPDL_USE_FMT` forces it, for toolchains whose
// `<format>` exists but cannot be used (e.g. a macOS deployment target older
// than 13.3, where formatting floating-point numbers is unavailable).
//
// To drop {fmt} once every supported toolchain has `std::format`: delete the
// selection and the {fmt} block below, and the {fmt} dependency from the
// build files. Call sites do not change.

#include <version>

#if !defined(SPDL_USE_FMT) && __has_include(<format>) && \
    (defined(__cpp_lib_format) ||                         \
     (defined(_LIBCPP_VERSION) && _LIBCPP_VERSION >= 170000))
// libc++ 17 and 18 implement `std::format` but do not define
// `__cpp_lib_format`.
#define SPDL_FORMAT_USE_STD 1
#else
#define SPDL_FORMAT_USE_STD 0
#endif

#if SPDL_FORMAT_USE_STD

#include <format>

namespace spdl::core::detail {
using std::format;
template <typename... Args>
using format_string = std::format_string<Args...>;
} // namespace spdl::core::detail

#else // {fmt} fallback.

#include <fmt/format.h>

namespace spdl::core::detail {
using fmt::format;
template <typename... Args>
using format_string = fmt::format_string<Args...>;
} // namespace spdl::core::detail

#endif

#include <ranges>
#include <string>
#include <string_view>

namespace spdl::core::detail {

/// Format each element of `range` with "{}" and join them with `sep`.
template <std::ranges::input_range Range>
std::string join(Range&& range, std::string_view sep) {
  std::string ret;
  bool first = true;
  for (auto&& v : range) {
    if (!first) {
      ret.append(sep);
    }
    first = false;
    ret.append(detail::format("{}", v));
  }
  return ret;
}

} // namespace spdl::core::detail
