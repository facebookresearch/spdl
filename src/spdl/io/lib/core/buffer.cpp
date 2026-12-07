/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/buffer.h>

#include "libspdl/core/detail/format.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace spdl::core {
namespace {
////////////////////////////////////////////////////////////////////////////////
// Array interface supplements
////////////////////////////////////////////////////////////////////////////////
std::string get_typestr(const ElemClass elem_class, size_t depth) {
  const auto key = [&]() {
    switch (elem_class) {
      case ElemClass::UInt:
        return "u";
      case ElemClass::Int:
        return "i";
      case ElemClass::Float:
        return "f";
      default:
        throw std::runtime_error(
            core::detail::format("Unsupported class {}.", int(elem_class)));
    }
  }();
  return core::detail::format("|{}{}", key, depth);
}

nb::dict get_array_interface(CPUBuffer& b) {
  auto typestr = get_typestr(b.elem_class, b.depth);
  nb::dict ret;
  ret["version"] = 3;
  ret["shape"] = nb::tuple(nb::cast(b.shape));
  ret["typestr"] = typestr;
  ret["data"] = std::tuple<size_t, bool>{(uintptr_t)b.data(), false};
  ret["strides"] = nb::none();
  ret["descr"] =
      std::vector<std::tuple<std::string, std::string>>{{"", typestr}};
  return ret;
}
} // namespace

namespace ext {
void register_buffers(nb::module_& m) {
  nb::class_<CPUBuffer>(
      m,
      "CPUBuffer",
      "Buffer implements array interface.\n\n"
      "To be passed to casting functions like :py:func:`~spdl.io.to_numpy`,\n"
      ":py:func:`~spdl.io.to_torch` and :py:func:`~spdl.io.to_numba`.")
      .def_prop_ro(
          "metadata",
          [](const CPUBuffer& self) -> nb::object {
            if (self.metadata.empty()) {
              return nb::none();
            }
            if (self.batch_metadata) {
              return nb::cast(self.metadata);
            }
            return nb::cast(self.metadata[0]);
          },
          nb::for_getter(
              nb::sig(
                  "def metadata(self, /) -> FramesMetadata | "
                  "list[FramesMetadata] | None")),
          R"(Metadata of the frames (:py:class:`FramesMetadata`), or ``None``
if the producer provides none.

A buffer converted from frames (:py:func:`convert_frames`) has the metadata of
the frames. A buffer converted from a list of frames has a list, with the
metadata of each item.

.. versionadded:: 0.10.0
)")
      .def_prop_ro(
          "__array_interface__",
          [](CPUBuffer& self) { return get_array_interface(self); },
          "See https://numpy.org/doc/stable/reference/arrays.interface.html.");
}
} // namespace ext
} // namespace spdl::core
