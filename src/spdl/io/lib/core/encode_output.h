/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// The output of the image encoders in the bindings: the `out` argument of
// Python (an SPDL writer, or an object with `write`), or `bytes` objects when
// `out` is `None`.

#include <libspdl/core/detail/parallel_encode.h>
#include <libspdl/core/writer.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace spdl::ext {

namespace nb = nanobind;

/// A writer for a Python object with `write` (for example `io.BytesIO`, or a
/// file). The encoders write to it without the GIL; it takes the GIL for each
/// call of `write`, with a `bytes` copy of the piece, which Python owns. An
/// exception of `write` is thrown as `nb::python_error`, which is raised again
/// when it reaches Python. If `write` returns an `int` that is smaller than the
/// piece (a raw file), the rest is written again.
class PyFileWriter : public core::Writer {
  nb::object write_;

 public:
  explicit PyFileWriter(nb::handle out) : write_(out.attr("write")) {}
  PyFileWriter(const PyFileWriter&) = delete;
  PyFileWriter& operator=(const PyFileWriter&) = delete;
  PyFileWriter(PyFileWriter&&) = delete;
  PyFileWriter& operator=(PyFileWriter&&) = delete;

  ~PyFileWriter() override {
    nb::gil_scoped_acquire gil;
    write_.reset();
  }

  void write(const uint8_t* data, size_t size) override {
    nb::gil_scoped_acquire gil;
    while (size > 0) {
      nb::object ret = write_(nb::bytes(data, size));
      size_t written = size;
      // `None` (or another object that is not an `int`) means all the bytes.
      if (PyLong_Check(ret.ptr()) && !PyBool_Check(ret.ptr())) {
        const auto n = nb::cast<long long>(ret);
        if (n <= 0 || static_cast<size_t>(n) > size) {
          throw nb::value_error(("`out.write` wrote " + std::to_string(n) +
                                 " of " + std::to_string(size) + " bytes.")
                                    .c_str());
        }
        written = static_cast<size_t>(n);
      }
      data += written;
      size -= written;
    }
  }
};

/// A new `bytes` object of `size` bytes, and its data. Needs the GIL.
inline nb::bytes new_bytes(size_t size, char** data) {
  nb::object ret = nb::steal(
      PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size)));
  if (!ret.is_valid()) {
    throw nb::python_error();
  }
  *data = PyBytes_AS_STRING(ret.ptr());
  return nb::borrow<nb::bytes>(ret);
}

/// Encoded data that is kept in memory, to be returned as `bytes`.
class Collected : public core::detail::ChunkList {
 public:
  /// Copy the data to `dst`, which has room for `size()` bytes, and return the
  /// end of the copy.
  char* copy_to(char* dst) const {
    for (const auto& c : chunks()) {
      std::memcpy(dst, c.data(), c.size());
      dst += c.size();
    }
    return dst;
  }

  /// The data as one `bytes` object. Needs the GIL.
  nb::bytes bytes() const {
    char* dst = nullptr;
    auto ret = new_bytes(size(), &dst);
    copy_to(dst);
    return ret;
  }
};

/// The offsets of a batch, as a NumPy array of `int64`.
inline nb::object offsets_array(std::vector<int64_t> offsets) {
  auto* data = new std::vector<int64_t>(std::move(offsets));
  nb::capsule owner(data, [](void* p) noexcept {
    delete static_cast<std::vector<int64_t>*>(p);
  });
  return nb::cast(
      nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(
          data->data(), {data->size()}, owner));
}

/// Call `fn(writer)` without the GIL, with the writer for `out`: the SPDL
/// writer itself (`spdl.io.ChainedBuffer`, `spdl.io.FileWriter`, ...), which
/// needs no GIL, or a `PyFileWriter` for another object with `write`.
template <typename Fn>
auto with_writer(nb::handle out, Fn&& fn) {
  core::Writer* native = nullptr;
  if (nb::try_cast<core::Writer*>(out, native) && native) {
    nb::gil_scoped_release _;
    return std::forward<Fn>(fn)(*native);
  }
  PyFileWriter writer{out};
  nb::gil_scoped_release _;
  return std::forward<Fn>(fn)(static_cast<core::Writer&>(writer));
}

/// Encode one image with `encode(writer)`, to `out`, or to `bytes` when `out`
/// is `None`. Returns the number of bytes written, or the `bytes`.
template <typename Encode>
nb::object encode_one(nb::handle out, Encode&& encode) {
  if (!out.is_none()) {
    return nb::int_(with_writer(out, std::forward<Encode>(encode)));
  }
  Collected collected;
  {
    nb::gil_scoped_release _;
    std::forward<Encode>(encode)(static_cast<core::Writer&>(collected));
  }
  return collected.bytes();
}

/// Encode a batch of `n` images. With `out`, `encode_all(writer)` writes the
/// images to it one after another and returns their offsets, which are
/// returned. Without `out`, `encode_each(writers, done)` writes image `i` to
/// `writers[i]` and calls `done(i)` on the calling thread when it is written,
/// and the images are returned as a list of `bytes` (with `packed`, one
/// `bytes` object and the offsets). The list is made while the threads encode
/// the next images.
template <typename EncodeAll, typename EncodeEach>
nb::object encode_many(
    nb::handle out,
    bool packed,
    size_t n,
    EncodeAll&& encode_all,
    EncodeEach&& encode_each) {
  if (!out.is_none()) {
    if (packed) {
      throw nb::value_error("`packed` does not apply with `out`.");
    }
    return offsets_array(with_writer(out, std::forward<EncodeAll>(encode_all)));
  }
  std::vector<std::unique_ptr<Collected>> collected;
  std::vector<core::Writer*> writers;
  collected.reserve(n);
  writers.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    writers.push_back(
        collected.emplace_back(std::make_unique<Collected>()).get());
  }
  if (packed) {
    {
      nb::gil_scoped_release _;
      std::forward<EncodeEach>(encode_each)(
          std::span<core::Writer* const>{writers}, [](size_t) {});
    }
    std::vector<int64_t> offsets(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      offsets[i + 1] = offsets[i] + static_cast<int64_t>(collected[i]->size());
    }
    char* dst = nullptr;
    auto data = new_bytes(static_cast<size_t>(offsets.back()), &dst);
    for (const auto& c : collected) {
      dst = c->copy_to(dst);
    }
    return nb::make_tuple(std::move(data), offsets_array(std::move(offsets)));
  }
  nb::object ret = nb::steal(PyList_New(static_cast<Py_ssize_t>(n)));
  if (!ret.is_valid()) {
    throw nb::python_error();
  }
  {
    nb::gil_scoped_release _;
    std::forward<EncodeEach>(encode_each)(
        std::span<core::Writer* const>{writers}, [&](size_t i) {
          nb::gil_scoped_acquire gil;
          PyList_SET_ITEM(
              ret.ptr(),
              static_cast<Py_ssize_t>(i),
              collected[i]->bytes().release().ptr());
          collected[i].reset();
        });
  }
  return ret;
}

} // namespace spdl::ext
