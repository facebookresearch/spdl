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

/// Encoded data that is kept in memory, to be returned as `bytes`.
class Collected : public core::detail::ChunkList {
  // Copy the bytes `[start, start + size)`, which begin in chunk `*chunk` at
  // `*pos` (the offset of that chunk), to `dst`, and move the cursor to the
  // chunk that holds the next byte.
  void copy(size_t start, size_t size, char* dst, size_t* chunk, size_t* pos)
      const {
    const auto& cs = chunks();
    while (size > 0) {
      const auto& c = cs[*chunk];
      const size_t from = start - *pos;
      const size_t n = std::min(size, c.size() - from);
      std::memcpy(dst, c.data() + from, n);
      dst += n;
      start += n;
      size -= n;
      if (start == *pos + c.size()) {
        *pos += c.size();
        ++*chunk;
      }
    }
  }

  static nb::bytes new_bytes(size_t size, char** data) {
    nb::object ret = nb::steal(
        PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(size)));
    if (!ret.is_valid()) {
      throw nb::python_error();
    }
    *data = PyBytes_AS_STRING(ret.ptr());
    return nb::borrow<nb::bytes>(ret);
  }

 public:
  /// All the data as one `bytes` object. Needs the GIL.
  nb::bytes bytes() const {
    char* dst = nullptr;
    auto ret = new_bytes(size(), &dst);
    size_t chunk = 0, pos = 0;
    copy(0, size(), dst, &chunk, &pos);
    return ret;
  }

  /// The images of a batch as `bytes` objects, cut at `offsets`, in one pass
  /// over the chunks. Needs the GIL.
  nb::list split(const std::vector<int64_t>& offsets) const {
    nb::list ret;
    size_t chunk = 0, pos = 0;
    for (size_t i = 0; i + 1 < offsets.size(); ++i) {
      const auto start = static_cast<size_t>(offsets[i]);
      const auto n = static_cast<size_t>(offsets[i + 1] - offsets[i]);
      char* dst = nullptr;
      auto b = new_bytes(n, &dst);
      copy(start, n, dst, &chunk, &pos);
      ret.append(std::move(b));
    }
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

/// Encode a batch with `encode(writer)`, which returns the offsets, to `out`
/// (returns the offsets), or to a list of `bytes` when `out` is `None` (with
/// `packed`, one `bytes` object and the offsets).
template <typename Encode>
nb::object encode_many(nb::handle out, bool packed, Encode&& encode) {
  if (!out.is_none()) {
    if (packed) {
      throw nb::value_error("`packed` does not apply with `out`.");
    }
    return offsets_array(with_writer(out, std::forward<Encode>(encode)));
  }
  Collected collected;
  std::vector<int64_t> offsets;
  {
    nb::gil_scoped_release _;
    offsets =
        std::forward<Encode>(encode)(static_cast<core::Writer&>(collected));
  }
  if (packed) {
    return nb::make_tuple(collected.bytes(), offsets_array(std::move(offsets)));
  }
  return collected.split(offsets);
}

} // namespace spdl::ext
