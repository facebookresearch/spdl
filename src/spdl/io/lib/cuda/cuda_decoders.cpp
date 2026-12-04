/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_cuda_extensions.h"

#ifdef SPDL_USE_NVCODEC
#include <libspdl/core/packets.h>
#include <libspdl/cuda/nvdec/decoders.h>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <limits>
#include <string>
#include <tuple>
#endif

#include <nanobind/nanobind.h>

#include <stdexcept>

namespace nb = nanobind;

namespace spdl::cuda {
#ifdef SPDL_USE_NVCODEC
namespace {
NvDecOutputFormat to_output_format(const std::string& pix_fmt) {
  if (pix_fmt == "nv12") {
    return NvDecOutputFormat::NV12;
  }
  if (pix_fmt == "rgb") {
    return NvDecOutputFormat::RGB;
  }
  if (pix_fmt == "bgr") {
    return NvDecOutputFormat::BGR;
  }
  throw std::invalid_argument(
      "`pix_fmt` must be one of \"nv12\", \"rgb\" or \"bgr\". Found: \"" +
      pix_fmt + "\"");
}

CudaDecodeOptions to_options(
    const std::string& pix_fmt,
    std::vector<int64_t> frame_indices,
    std::tuple<int, int, int, int> crop,
    int scale_width,
    int scale_height) {
  const auto [left, top, right, bottom] = crop;
  for (int v : {left, top, right, bottom}) {
    if (v < 0 || v > std::numeric_limits<short>::max()) {
      throw std::invalid_argument(
          "The crop must be non-negative and at most 32767 pixels on each "
          "side.");
    }
  }
  return CudaDecodeOptions{
      .format = to_output_format(pix_fmt),
      .frame_indices = std::move(frame_indices),
      .crop =
          CropArea{
              .left = (short)left,
              .top = (short)top,
              .right = (short)right,
              .bottom = (short)bottom},
      .scale_width = scale_width,
      .scale_height = scale_height};
}

// Wait with the GIL released. Raise TimeoutError if not done in time.
void wait_or_raise(const CudaFuture& future, std::optional<double> timeout) {
  bool done;
  {
    nb::gil_scoped_release release;
    done = future.wait(timeout);
  }
  if (!done) {
    PyErr_SetString(PyExc_TimeoutError, "The clip is not decoded yet.");
    throw nb::python_error();
  }
}
} // namespace

void register_cuda_decoders(nb::module_& m) {
  nb::exception<NvDecUnsupportedStreamError>(
      m, "NvDecUnsupportedStreamError", PyExc_RuntimeError);

  nb::class_<CudaFuture>(
      m,
      "_CudaFuture",
      "The result of one clip, completed by a lane without the GIL.\n\n"
      "Implements ``result``, ``exception`` and ``done`` of "
      ":py:class:`concurrent.futures.Future`.")
      .def(
          "result",
          [](const CudaFuture& self,
             std::optional<double> timeout) -> CUDABuffer {
            wait_or_raise(self, timeout);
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
            const auto& future = nb::cast<const CudaFuture&>(self);
            wait_or_raise(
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
          &CudaFuture::done,
          "Return whether the clip has been decoded (or has failed).")
      .def_prop_ro("id", &CudaFuture::id);

  nb::class_<CudaDecoders>(
      m, "_CudaDecoders", "The native implementation of `CudaDecoders`.")
      .def(
          "__init__",
          [](CudaDecoders* self,
             const CUDAConfig& device_config,
             unsigned int frames_in_flight,
             std::vector<std::pair<int, int>> size_buckets,
             std::optional<size_t> max_memory_bytes,
             std::optional<int> num_lanes) {
            new (self) CudaDecoders(
                device_config,
                CudaDecodersOptions{
                    .frames_in_flight = frames_in_flight,
                    .size_buckets = std::move(size_buckets),
                    .max_memory_bytes = max_memory_bytes,
                    .num_lanes = num_lanes});
          },
          nb::arg("device_config"),
          nb::arg("frames_in_flight"),
          nb::arg("size_buckets"),
          nb::arg("max_memory_bytes").none(),
          nb::arg("num_lanes").none())
      .def(
          "start",
          &CudaDecoders::start,
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "decode",
          [](CudaDecoders& self,
             spdl::core::VideoPacketsPtr packets,
             const std::string& pix_fmt,
             std::vector<int64_t> frame_indices,
             std::tuple<int, int, int, int> crop,
             int scale_width,
             int scale_height) {
            auto options = to_options(
                pix_fmt,
                std::move(frame_indices),
                crop,
                scale_width,
                scale_height);
            nb::gil_scoped_release release;
            return self.decode(std::move(packets), std::move(options));
          },
          nb::arg("packets"),
          nb::arg("pix_fmt"),
          nb::arg("frame_indices"),
          nb::arg("crop"),
          nb::arg("scale_width"),
          nb::arg("scale_height"))
      .def(
          "decode_future",
          [](CudaDecoders& self,
             spdl::core::VideoPacketsPtr packets,
             const std::string& pix_fmt,
             const spdl::core::CompletionQueue* queue,
             std::vector<int64_t> frame_indices,
             std::tuple<int, int, int, int> crop,
             int scale_width,
             int scale_height) {
            auto options = to_options(
                pix_fmt,
                std::move(frame_indices),
                crop,
                scale_width,
                scale_height);
            nb::gil_scoped_release release;
            return self.decode_future(
                std::move(packets), std::move(options), queue);
          },
          nb::arg("packets"),
          nb::arg("pix_fmt"),
          nb::arg("queue").none(),
          nb::arg("frame_indices"),
          nb::arg("crop"),
          nb::arg("scale_width"),
          nb::arg("scale_height"))
      .def(
          "supports",
          &CudaDecoders::supports,
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "stats",
          &CudaDecoders::stats,
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "shutdown",
          &CudaDecoders::shutdown,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("wait"));
}
#else
namespace {
// Never raised without NVDEC support; registered so that the module, and its
// stub, have the same names with and without it.
class NvDecUnsupportedStreamError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};
} // namespace

void register_cuda_decoders(nb::module_& m) {
  nb::exception<NvDecUnsupportedStreamError>(
      m, "NvDecUnsupportedStreamError", PyExc_RuntimeError);
}
#endif
} // namespace spdl::cuda
