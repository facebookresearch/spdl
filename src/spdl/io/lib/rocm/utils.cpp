/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_rocm_extensions.h"

#include <libspdl/rocm/caps.h>
#include <libspdl/rocm/utils.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace spdl::rocm {
void register_utils(nb::module_& m) {
  m.def(
      "init",
      [](std::vector<std::string> va_search_dirs,
         std::vector<std::string> rocdecode_search_dirs) {
        set_va_search_dirs(std::move(va_search_dirs));
        set_rocdecode_search_dirs(std::move(rocdecode_search_dirs));
      },
      nb::arg("va_search_dirs") = std::vector<std::string>{},
      nb::arg("rocdecode_search_dirs") = std::vector<std::string>{});
  m.def(
      "hip_runtime_path",
      &hip_runtime_path,
      nb::call_guard<nb::gil_scoped_release>());
  // The records are converted to `spdl.io.utils.VideoDecoderCaps` in Python.
  m.def(
      "_get_rocm_decoder_caps",
      [](int device_index) {
        std::vector<RocmDecoderCaps> caps;
        {
          nb::gil_scoped_release release;
          caps = get_rocm_decoder_caps(device_index);
        }
        nb::list ret;
        for (const auto& c : caps) {
          nb::dict d;
          d["codec"] = c.codec;
          d["chroma_format"] = c.chroma_format;
          d["bit_depth"] = c.bit_depth;
          d["supported"] = c.supported;
          d["spdl_supported"] = c.spdl_supported;
          d["num_engines"] = c.num_engines;
          d["max_width"] = c.max_width;
          d["max_height"] = c.max_height;
          d["output_format"] = c.output_format;
          ret.append(d);
        }
        return ret;
      },
      nb::arg("device_index"));
}
} // namespace spdl::rocm
