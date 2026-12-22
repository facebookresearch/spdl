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

#include <algorithm>
#include <new>
#include <vector>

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

// The format of the buffer protocol, or `nullptr` if it has none.
const char* get_format(const ElemClass elem_class, size_t depth) {
  switch (elem_class) {
    case ElemClass::UInt:
      return depth == 1 ? "B"
          : depth == 2  ? "H"
          : depth == 4  ? "I"
          : depth == 8  ? "Q"
                        : nullptr;
    case ElemClass::Int:
      return depth == 1 ? "b"
          : depth == 2  ? "h"
          : depth == 4  ? "i"
          : depth == 8  ? "q"
                        : nullptr;
    case ElemClass::Float:
      return depth == 2 ? "e" : depth == 4 ? "f" : depth == 8 ? "d" : nullptr;
    default:
      return nullptr;
  }
}

// Export the memory of a buffer with the buffer protocol. NumPy reads the
// buffer protocol before the array interface, and it takes less time than
// reading the array interface dictionary.
// The buffer is C-contiguous. It is also Fortran-contiguous when it has no
// element, or when at most one dimension has more than one element.
bool is_f_contiguous(const std::vector<size_t>& shape) {
  if (std::find(shape.begin(), shape.end(), size_t{0}) != shape.end()) {
    return true;
  }
  return std::count_if(
             shape.begin(), shape.end(), [](size_t s) { return s > 1; }) <= 1;
}

bool buffer_error(const char* message) {
  PyErr_SetString(PyExc_BufferError, message);
  return false;
}

// Whether the buffer can be exported for the flags. If not, it sets
// `BufferError`.
bool check_flags(const CPUBuffer& b, int flags) {
  if ((flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS &&
      !is_f_contiguous(b.shape)) {
    return buffer_error("The buffer is not Fortran-contiguous.");
  }
  if ((flags & PyBUF_ND) != PyBUF_ND &&
      (flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
    return buffer_error("The format cannot be given without the shape.");
  }
  if (!get_format(b.elem_class, b.depth)) {
    return buffer_error("The element type has no format.");
  }
  return true;
}

int get_buffer(PyObject* self, Py_buffer* view, int flags) {
  view->obj = nullptr;
  const auto* b = nb::inst_ptr<CPUBuffer>(self);
  if (!check_flags(*b, flags)) {
    return -1;
  }
  const char* format = get_format(b->elem_class, b->depth);
  const auto ndim = b->shape.size();
  // The shape, then the strides.
  auto* dims = new (std::nothrow) Py_ssize_t[2 * ndim + 1];
  if (!dims) {
    PyErr_NoMemory();
    return -1;
  }
  auto stride = static_cast<Py_ssize_t>(b->depth);
  for (size_t i = ndim; i-- > 0;) {
    dims[i] = static_cast<Py_ssize_t>(b->shape[i]);
    dims[ndim + i] = stride;
    stride *= dims[i];
  }
  const bool nd = (flags & PyBUF_ND) == PyBUF_ND;
  view->buf = b->data();
  view->obj = self;
  Py_INCREF(self);
  view->len = stride;
  view->readonly = 0;
  view->itemsize = static_cast<Py_ssize_t>(b->depth);
  view->format = (flags & PyBUF_FORMAT) == PyBUF_FORMAT
      ? const_cast<char*>(format)
      : nullptr;
  view->ndim = nd ? static_cast<int>(ndim) : 1;
  view->shape = nd ? dims : nullptr;
  view->strides =
      (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? dims + ndim : nullptr;
  view->suboffsets = nullptr;
  view->internal = dims;
  return 0;
}

void release_buffer(PyObject*, Py_buffer* view) {
  delete[] static_cast<Py_ssize_t*>(view->internal);
}

const PyType_Slot buffer_slots[] = {
    {Py_bf_getbuffer, reinterpret_cast<void*>(get_buffer)},
    {Py_bf_releasebuffer, reinterpret_cast<void*>(release_buffer)},
    {0, nullptr}};
} // namespace

namespace ext {
void register_buffers(nb::module_& m) {
  nb::class_<CPUBuffer>(
      m,
      "CPUBuffer",
      nb::type_slots(buffer_slots),
      "Buffer implements array interface and buffer protocol.\n\n"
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
