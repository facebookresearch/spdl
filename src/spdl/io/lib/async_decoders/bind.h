/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Python binding shared by the asynchronous decoders (`CudaVideoDecoders`,
// `RocmVideoDecoders`). Each backend extension binds its constructor and its
// `Options`, and calls these templates for the rest, so the Python surface of
// the backends cannot drift apart.

#include <libspdl/core/async_decoders.h>
#include <libspdl/core/future.h>
#include <libspdl/core/packets.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/unique_ptr.h>

#include <optional>
#include <utility>

namespace spdl::async_decoders {

namespace nb = nanobind;

namespace detail {
// Wait with the GIL released. Raise TimeoutError if not done in time.
template <typename Buffer>
void wait_or_raise(
    const spdl::core::Future<Buffer>& future,
    std::optional<double> timeout) {
  bool done = false;
  {
    nb::gil_scoped_release release;
    done = future.wait(timeout);
  }
  if (!done) {
    PyErr_SetString(PyExc_TimeoutError, "The clip is not decoded yet.");
    throw nb::python_error();
  }
}
} // namespace detail

/// Bind `Future<T>`, the native future of a clip (or of a chunk of a stream),
/// as `name`.
///
/// It implements ``result``, ``exception`` and ``done`` of
/// `concurrent.futures.Future`, and ``id``. `get_frames` returns the result on
/// the calling thread, with the stream ordering the backend needs.
template <typename T, typename R = T>
void bind_future(
    nb::module_& m,
    const char* name,
    R (*get_frames)(const spdl::core::Future<T>&)) {
  using Future = spdl::core::Future<T>;
  nb::class_<Future>(
      m,
      name,
      "The result of one clip, or of one chunk of a stream, completed by a "
      "decoding thread without the GIL.\n\n"
      "Implements ``result``, ``exception`` and ``done`` of "
      ":py:class:`concurrent.futures.Future`.")
      .def(
          "result",
          [get_frames](const Future& self, std::optional<double> timeout) {
            detail::wait_or_raise(self, timeout);
            nb::gil_scoped_release release;
            return get_frames(self);
          },
          nb::arg("timeout") = nb::none(),
          "Wait for the clip and return its frames, or raise its error. "
          "Raise ``TimeoutError`` if it is not decoded within ``timeout`` "
          "seconds.")
      .def(
          "exception",
          // `timeout` is taken as a handle: with `std::optional<double>`
          // next to `nb::handle self`, GCC reports a false
          // `-Wmaybe-uninitialized` in the argument caster.
          [](nb::handle self, nb::handle timeout) -> nb::object {
            const auto& future = nb::cast<const Future&>(self);
            detail::wait_or_raise(
                future,
                timeout.is_none()
                    ? std::nullopt
                    : std::optional<double>{nb::cast<double>(timeout)});
            if (!future.exception()) {
              return nb::none();
            }
            // Raise through `result` to get the translated Python exception.
            try {
              self.attr("result")();
            } catch (nb::python_error& e) {
              return nb::borrow(e.value());
            }
            return nb::none();
          },
          nb::arg("timeout") = nb::none(),
          "Wait for the clip and return its error, or ``None`` if it "
          "succeeded. Raise ``TimeoutError`` if it is not decoded within "
          "``timeout`` seconds.")
      .def(
          "done",
          &Future::done,
          "Return whether the clip has been decoded (or has failed).")
      .def_prop_ro("id", &Future::id);
}

/// Bind the methods of an asynchronous decoder: ``start``, ``decode``,
/// ``decode_future``, ``supports``, ``stats`` and ``shutdown``.
///
/// ``decode`` and ``decode_future`` take the backend's `D::Options`, which the
/// backend binds; the methods that wait release the GIL.
template <typename D, typename Buffer>
  requires spdl::core::AsyncDecoders<D, Buffer>
void bind_methods(nb::class_<D>& cls) {
  using Options = typename D::Options;
  cls.def("start", &D::start, nb::call_guard<nb::gil_scoped_release>())
      .def(
          "decode",
          [](D& self, spdl::core::VideoPacketsPtr packets, Options options) {
            nb::gil_scoped_release release;
            return self.decode(std::move(packets), std::move(options));
          },
          nb::arg("packets"),
          nb::arg("options"))
      .def(
          "decode_future",
          [](D& self,
             spdl::core::VideoPacketsPtr packets,
             Options options,
             const spdl::core::CompletionQueue* queue) {
            nb::gil_scoped_release release;
            return self.decode_future(
                std::move(packets), std::move(options), queue);
          },
          nb::arg("packets"),
          nb::arg("options"),
          nb::arg("queue").none())
      .def("supports", &D::supports, nb::call_guard<nb::gil_scoped_release>())
      .def("stats", &D::stats, nb::call_guard<nb::gil_scoped_release>())
      .def(
          "shutdown",
          &D::shutdown,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("wait") = true);
}

} // namespace spdl::async_decoders
