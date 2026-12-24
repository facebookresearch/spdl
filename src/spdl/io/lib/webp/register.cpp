/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/webp/decoding.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <tuple>

#include "memoryview_utils.h"

namespace nb = nanobind;

namespace spdl::webp {
namespace {

std::span<const uint8_t> as_span(const nb::memoryview& data) {
  const auto sv = detail::memoryview_to_sv(data);
  return {reinterpret_cast<const uint8_t*>(sv.data()), sv.size()};
}

// `CPUBuffer` and `CPUStorage` are registered by the sibling `_spdl_core`
// extension.
void import_core_types(nb::module_& m) {
  auto name = nb::cast<std::string>(m.attr("__name__"));
  auto pos = name.rfind('.');
  nb::module_::import_((pos == std::string::npos
                            ? std::string{"_spdl_core"}
                            : name.substr(0, pos) + "._spdl_core")
                           .c_str());
}

void register_decoding(nb::module_& m) {
  m.def(
      "get_webp_info",
      [](const nb::memoryview& data)
          -> std::optional<std::tuple<int, int, bool, bool, bool>> {
        const auto info = get_webp_info(as_span(data));
        if (!info) {
          return std::nullopt;
        }
        return std::make_tuple(
            info->width,
            info->height,
            info->has_alpha,
            info->has_animation,
            info->lossless);
      },
      nb::arg("data"),
      "Read the header of a WebP image.\n\n"
      "Returns:\n"
      "    ``(width, height, has_alpha, has_animation, lossless)``, or\n"
      "    ``None`` when the data does not start with a WebP header.");

  m.def(
      "decode_webp_rgb24",
      [](const nb::memoryview& data,
         std::shared_ptr<core::CPUStorage> storage) -> core::CPUBufferPtr {
        const auto encoded = as_span(data);
        nb::gil_scoped_release _;
        return decode_webp_rgb24(encoded, std::move(storage));
      },
      nb::arg("data"),
      nb::kw_only(),
      nb::arg("storage") = nb::none(),
      "Decode a still WebP image to RGB24 (``height, width, 3``) with\n"
      "libwebp. The alpha channel is dropped.");
}

void register_module(nb::module_& m) {
  import_core_types(m);
  register_decoding(m);
}

} // namespace
} // namespace spdl::webp

NB_MODULE(_spdl_webp, m) {
  spdl::webp::register_module(m);
}
