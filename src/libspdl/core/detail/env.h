/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdlib>
#include <optional>
#include <string>

namespace spdl::core::detail {

// The value of the environment variable `name`, if set.
inline std::optional<std::string> read_env(const char* name) {
#ifdef _MSC_VER
  char* value = nullptr;
  size_t size = 0;
  if (_dupenv_s(&value, &size, name) || !value) {
    return std::nullopt;
  }
  std::string ret{value};
  std::free(value);
  return ret;
#else
  const char* value = std::getenv(name);
  if (!value) {
    return std::nullopt;
  }
  return std::string{value};
#endif
}

// Whether the environment variable `name` turns off a feature that is on by
// default. Only the value `0` turns it off.
inline bool is_turned_off_by_env(const char* name) {
  return read_env(name) == "0";
}

} // namespace spdl::core::detail
