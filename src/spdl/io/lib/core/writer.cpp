/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/writer.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <new>
#include <string_view>
#include <tuple>
#include <utility>

namespace nb = nanobind;

namespace spdl::core::ext {
namespace {
// The bytes of a bytes-like object (any object with the buffer protocol that
// gives contiguous bytes).
class BytesView {
  Py_buffer view_{};

 public:
  explicit BytesView(const nb::handle& obj) {
    if (PyObject_GetBuffer(obj.ptr(), &view_, PyBUF_SIMPLE) != 0) {
      throw nb::python_error();
    }
  }
  ~BytesView() {
    PyBuffer_Release(&view_);
  }
  BytesView(const BytesView&) = delete;
  BytesView& operator=(const BytesView&) = delete;
  BytesView(BytesView&&) = delete;
  BytesView& operator=(BytesView&&) = delete;

  const uint8_t* data() const {
    return static_cast<const uint8_t*>(view_.buf);
  }
  size_t size() const {
    return static_cast<size_t>(view_.len);
  }
};

// The writers lock a mutex, which another thread can hold during a long write,
// so the GIL is released before they are called.
size_t write(Writer& self, const nb::handle& data) {
  BytesView view{data};
  nb::gil_scoped_release release;
  self.write(view.data(), view.size());
  return view.size();
}

// A `bytes` of `n` bytes, which `fill(dst, n)` writes without the GIL, so the
// bytes are copied once. `fill` returns the number of bytes it wrote, which is
// smaller only if another thread changed the buffer in between.
template <typename Fill>
nb::bytes make_bytes(size_t n, Fill&& fill) {
  auto ret = nb::steal<nb::bytes>(
      PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(n)));
  if (!ret.is_valid()) {
    throw nb::python_error();
  }
  auto* dst = reinterpret_cast<uint8_t*>(PyBytes_AsString(ret.ptr()));
  size_t written = 0;
  {
    nb::gil_scoped_release release;
    written = fill(dst, n);
  }
  if (written == n) {
    return ret;
  }
  return nb::bytes(dst, written);
}

size_t unread_size(const ChainedBuffer& self, int64_t n) {
  nb::gil_scoped_release release;
  const size_t size = self.size();
  return n < 0 ? size : std::min(size, static_cast<size_t>(n));
}

////////////////////////////////////////////////////////////////////////////////
// The buffer protocol of ChainedBuffer
////////////////////////////////////////////////////////////////////////////////
int chained_buffer_get_buffer(PyObject* self, Py_buffer* view, int flags) {
  view->obj = nullptr;
  if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE) {
    PyErr_SetString(PyExc_BufferError, "The buffer is read-only.");
    return -1;
  }
  auto* b = nb::inst_ptr<ChainedBuffer>(self);
  // The slot is called by CPython, so no C++ exception may leave it.
  std::pair<const uint8_t*, size_t> exported;
  try {
    nb::gil_scoped_release release;
    exported = b->export_view();
  } catch (const std::bad_alloc&) {
    PyErr_NoMemory();
    return -1;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_BufferError, e.what());
    return -1;
  }
  const auto [data, size] = exported;
  view->buf = const_cast<uint8_t*>(data);
  view->obj = self;
  Py_INCREF(self);
  view->len = static_cast<Py_ssize_t>(size);
  view->readonly = 1;
  view->itemsize = 1;
  view->format =
      (flags & PyBUF_FORMAT) == PyBUF_FORMAT ? const_cast<char*>("B") : nullptr;
  view->ndim = 1;
  view->shape = (flags & PyBUF_ND) == PyBUF_ND ? &view->len : nullptr;
  view->strides =
      (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? &view->itemsize : nullptr;
  view->suboffsets = nullptr;
  view->internal = nullptr;
  return 0;
}

void chained_buffer_release_buffer(PyObject* self, Py_buffer*) {
  try {
    nb::gil_scoped_release release;
    nb::inst_ptr<ChainedBuffer>(self)->release_view();
  } catch (...) {
    // Only locking the mutex can fail, which leaves the view counted.
  }
}

const PyType_Slot chained_buffer_slots[] = {
    {Py_bf_getbuffer, reinterpret_cast<void*>(chained_buffer_get_buffer)},
    {Py_bf_releasebuffer,
     reinterpret_cast<void*>(chained_buffer_release_buffer)},
    {0, nullptr}};
} // namespace

void register_writers(nb::module_& m) {
  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const BufferExportedError& e) {
      PyErr_SetString(PyExc_BufferError, e.what());
    } catch (const FileError& e) {
      // `OSError(errno, message)` makes the subclass that matches the error
      // number, for example `FileNotFoundError`. The message has the path,
      // whose bytes are not always valid UTF-8, so they are replaced.
      const std::string_view what{e.what()};
      PyObject* args = Py_BuildValue(
          "(iN)",
          e.code().value(),
          PyUnicode_DecodeUTF8(
              what.data(), static_cast<Py_ssize_t>(what.size()), "replace"));
      if (args) {
        PyErr_SetObject(PyExc_OSError, args);
        Py_DECREF(args);
      }
    }
  });

  nb::class_<Writer>(
      m,
      "Writer",
      R"(The base class of the destinations of bytes, such as
:py:class:`ChainedBuffer` and :py:class:`FileWriter`.

The encoders of SPDL write their output to a ``Writer`` in native code,
without the GIL. This class has no constructor; use one of its subclasses.

.. versionadded:: 0.10.0
)")
      .def(
          "write",
          &write,
          nb::arg("data"),
          nb::sig("def write(self, data: collections.abc.Buffer, /) -> int"),
          R"(Write the bytes of a bytes-like object.

The GIL is released while the bytes are written.

Args:
    data: The bytes, as any object with the buffer protocol that gives
        contiguous bytes (``bytes``, ``bytearray``, ``memoryview``, a
        contiguous NumPy array, ...).

Returns:
    The number of bytes written.
)")
      .def(
          "flush",
          [](Writer& self) {
            nb::gil_scoped_release release;
            self.flush();
          },
          "Send the written bytes to their destination, if the writer keeps "
          "some.");

  nb::class_<ChainedBuffer, Writer>(
      m,
      "ChainedBuffer",
      nb::type_slots(chained_buffer_slots),
      R"(A buffer in memory, made of a chain of memory blocks.

A block is never reallocated or moved. A write fills the last block, then adds
new blocks: the first block holds 16 KiB, and each new block is twice the size
of the previous one, up to 4 MiB. A write that does not fit in the next block
gets a block of its own size, so that it is copied once. So writing many bytes
costs one copy of them, and no reallocation.

The bytes are read from the front with :py:meth:`read`, which removes them,
like a stream. :py:meth:`getvalue` gives a copy of the bytes that are not
read yet, and ``len(buffer)`` their number.

The buffer supports the buffer protocol (read only). The first export, for
example ``memoryview(buffer)``, moves the bytes that are not read yet into one
block, and later exports use this block without a copy. While a view is
exported, :py:meth:`write` and :py:meth:`read` raise ``BufferError``, as
those of ``io.BytesIO`` do.

The member functions can be called from several threads; they are done one at
a time.

Example:

    .. code-block:: python

       buffer = spdl.io.ChainedBuffer()
       buffer.write(b"abc")
       buffer.write(b"def")
       assert bytes(memoryview(buffer)) == b"abcdef"

.. versionadded:: 0.10.0
)")
      .def(nb::init<>())
      .def(
          "__len__",
          &ChainedBuffer::size,
          nb::call_guard<nb::gil_scoped_release>(),
          "The number of bytes that are not read yet.")
      .def(
          "tell",
          &ChainedBuffer::written,
          nb::call_guard<nb::gil_scoped_release>(),
          "The number of bytes written since the buffer was created.")
      .def(
          "read",
          [](ChainedBuffer& self, int64_t n) {
            return make_bytes(
                unread_size(self, n), [&](uint8_t* dst, size_t size) {
                  return self.read_to(dst, size);
                });
          },
          nb::arg("n") = -1,
          R"(Read up to ``n`` bytes from the front, and remove them.

Args:
    n: The number of bytes. All the bytes if negative.

Returns:
    The bytes.
)")
      .def(
          "getvalue",
          [](const ChainedBuffer& self) {
            return make_bytes(
                unread_size(self, -1), [&](uint8_t* dst, size_t size) {
                  return self.copy_to(dst, size);
                });
          },
          "A copy of the bytes that are not read yet. The buffer does not "
          "change.")
      .def(
          "_blocks",
          [](const ChainedBuffer& self) {
            std::vector<std::tuple<uintptr_t, size_t, size_t>> ret;
            const auto blocks = self.blocks();
            ret.reserve(blocks.size());
            for (const auto& b : blocks) {
              ret.emplace_back(
                  reinterpret_cast<uintptr_t>(b.data), b.capacity, b.used);
            }
            return ret;
          },
          "The address, capacity and used size of each block. For tests.");

  nb::class_<FileWriter, Writer>(
      m,
      "FileWriter",
      R"(Write bytes to a file.

The writes, :py:meth:`~Writer.flush` and :py:meth:`close` release the GIL. The
file is closed when the writer is closed, used as a context manager, or
destroyed.

The member functions can be called from several threads; they are done one at
a time.

Example:

    .. code-block:: python

       with spdl.io.FileWriter("out.bin") as writer:
           writer.write(data)

The bytes are collected in a buffer of 1 MiB and written when it is full, at
:py:meth:`~Writer.flush` and at :py:meth:`close`.

By default (``direct=True``), the data does not fill the page cache of the
operating system, because a training job rarely reads back the files that it
writes, and the page cache would take memory that the job needs. On Linux, the file is opened with
``O_DIRECT``: the buffer is aligned, the writes are multiples of the block size
of the file system (at least 4096 bytes), the last block is padded with zeros,
and the file is truncated to the real size at ``flush`` and ``close``. Where
the file system does not support ``O_DIRECT`` (for example some network file
systems), the writes are normal, and the written pages are written to the disk
and dropped from the page cache each 8 MiB and at ``close``. On macOS,
``F_NOCACHE`` is used. Other systems write normally. :py:attr:`mode` tells
which way is in use.

Args:
    path: The path of the file. An existing file is truncated.
    append: Append to an existing file instead. With ``direct=True``, an
        appending writer uses the fallback of ``O_DIRECT``, because direct
        writes need an aligned start.
    direct: Write without filling the page cache (the default). Use
        ``direct=False`` for the most files per second when the page cache
        is not a concern; it can be several times faster for small files.

.. versionadded:: 0.10.0
)")
      .def(
          "__init__",
          [](FileWriter* self,
             const std::filesystem::path& path,
             bool append,
             bool direct,
             bool force_fallback) {
            nb::gil_scoped_release release;
            new (self) FileWriter(
                path,
                {.append = append,
                 .direct = direct,
                 .force_fallback = force_fallback});
          },
          nb::arg("path"),
          nb::kw_only(),
          nb::arg("append") = false,
          nb::arg("direct") = true,
          nb::arg("_force_fallback") = false)
      .def_prop_ro(
          "mode",
          [](const FileWriter& self) {
            nb::gil_scoped_release release;
            return std::string{to_string(self.mode())};
          },
          R"(How the data is written: ``"buffered"`` (through the page cache),
``"direct"`` (Linux, ``O_DIRECT``), ``"dontneed"`` (Linux, where the file system
does not support ``O_DIRECT``: normal writes, then the pages are written to the
disk and dropped from the page cache), or ``"nocache"`` (macOS, ``F_NOCACHE``).
A ``"direct"`` writer changes to ``"dontneed"`` if the file system refuses a
direct write.)")
      .def_prop_ro(
          "_alignment",
          &FileWriter::alignment,
          "The alignment of direct writes. For tests.")
      .def_prop_ro(
          "_buffer_size",
          &FileWriter::buffer_size,
          "The size of the buffer of the writer. For tests.")
      .def(
          "write",
          [](FileWriter& self, const nb::handle& data) {
            BytesView view{data};
            nb::gil_scoped_release release;
            self.write(view.data(), view.size());
            return view.size();
          },
          nb::arg("data"),
          nb::sig("def write(self, data: collections.abc.Buffer, /) -> int"),
          "Write the bytes of a bytes-like object, without the GIL. Returns "
          "the number of bytes written.")
      .def(
          "close",
          [](FileWriter& self) {
            nb::gil_scoped_release release;
            self.close();
          },
          "Flush and close the file. It does nothing if the file is closed.")
      .def_prop_ro(
          "closed",
          [](const FileWriter& self) {
            nb::gil_scoped_release release;
            return self.closed();
          },
          "Whether the file is closed.")
      .def(
          "tell",
          &FileWriter::written,
          nb::call_guard<nb::gil_scoped_release>(),
          "The number of bytes written since the file was opened.")
      .def(
          "__enter__",
          [](const nb::object& self) { return self; },
          nb::sig("def __enter__(self) -> FileWriter"))
      .def(
          "__exit__",
          [](FileWriter& self, const nb::args&) {
            nb::gil_scoped_release release;
            self.close();
          },
          nb::sig("def __exit__(self, *args: object) -> None"));
}
} // namespace spdl::core::ext
