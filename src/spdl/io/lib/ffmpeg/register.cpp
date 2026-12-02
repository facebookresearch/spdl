/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef SPDL_FFMPEG_EXT_NAME
#error SPDL_FFMPEG_EXT_NAME must be defined.
#endif

#include "register_spdl_ffmpeg_extensions.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include <string>

namespace nb = nanobind;

namespace {
// `_spdl_core` exposes libspdl_core, such as packets and buffers. Import it and
// expose its symbols here too, so that this module provides the whole API.
nb::module_ import_core(nb::module_& m) {
  auto name = nb::cast<std::string>(m.attr("__name__"));
  auto pos = name.rfind('.');
  auto core = nb::module_::import_((pos == std::string::npos
                                        ? std::string{"_spdl_core"}
                                        : name.substr(0, pos) + "._spdl_core")
                                       .c_str());
  for (auto item : core.attr("__dict__").attr("items")()) {
    auto [key, value] = nb::cast<std::pair<std::string, nb::object>>(item);
    if (!key.starts_with("_")) {
      m.attr(key.c_str()) = value;
    }
  }
  return core;
}

NB_MODULE(SPDL_FFMPEG_EXT_NAME, m) {
  auto core = import_core(m);
  spdl::core::register_packets(m, core);
  spdl::core::register_frames(m);
  spdl::core::register_utils(m);
  spdl::core::register_demuxing(m);
  spdl::core::register_decoding(m);
  spdl::core::register_conversion(m);
  spdl::core::register_encoding(m);
  spdl::core::register_filtering(m);
  spdl::core::register_bsf(m);
  spdl::core::register_fused(m);
}
} // namespace
