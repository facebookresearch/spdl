/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/cuda/nvjpeg/caps.h>
#include <libspdl/cuda/nvjpeg/decoders.h>
#include <libspdl/cuda/nvjpeg/decoding.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include "memoryview_utils.h"

#if defined(__clang__) && !defined(SPDL_USE_NVJPEG)
// Without nvJPEG, some of these functions only raise an error. Newer Clang
// reports such functions as candidates for `[[noreturn]]`.
#pragma clang diagnostic ignored "-Wmissing-noreturn"
#endif

namespace nb = nanobind;

namespace spdl::cuda {

#define NOT_SUPPORTED_NVJPEG \
  throw std::runtime_error("SPDL is not built with NVJPEG support.")

// Workaround for -Werror,-Wunused-variable in case SPDL_USE_NVJPEG
// is not defined. It hides the variable name.
#ifdef SPDL_USE_NVJPEG
#define _(var_name) var_name
#else
#define _(var_name)
#endif

using namespace spdl::core;

void register_decoding_nvjpeg(nb::module_& m) {
  // The record is converted to `spdl.io.utils.NvJpegCaps` in Python.
  m.def(
      "_get_nvjpeg_caps",
      [](int _(device_index)) -> nb::dict {
#ifndef SPDL_USE_NVJPEG
        NOT_SUPPORTED_NVJPEG;
#else
        NvJpegCaps caps;
        {
          nb::gil_scoped_release release;
          caps = get_nvjpeg_caps(device_index);
        }
        nb::dict d;
        d["hardware_available"] = caps.hardware_available;
        d["num_engines"] = caps.num_engines;
        d["num_cores_per_engine"] = caps.num_cores_per_engine;
        d["default_backend"] = caps.default_backend;
        nb::list inputs;
        for (const auto& [encoding, subsampling] : caps.hardware_inputs) {
          inputs.append(nb::make_tuple(encoding, subsampling));
        }
        d["hardware_inputs"] = nb::tuple(inputs);
        return d;
#endif
      },
      nb::arg("device_index"));

  m.def(
      "decode_image_nvjpeg",
      [](const nb::memoryview& _(data),
         const CUDAConfig& _(cuda_config),
         int _(scale_width),
         int _(scale_height),
         const std::string& _(pix_fmt),
         bool _(sync)) -> CUDABufferPtr {
#ifndef SPDL_USE_NVJPEG
        NOT_SUPPORTED_NVJPEG;
#else
        const auto encoded = detail::memoryview_to_sv(data);
        nb::gil_scoped_release _;
        return decode_image_nvjpeg(
            encoded, cuda_config, scale_width, scale_height, pix_fmt, sync);
#endif
      },
      nb::arg("data"),
      nb::kw_only(),
      nb::arg("device_config"),
      nb::arg("scale_width") = -1,
      nb::arg("scale_height") = -1,
      nb::arg("pix_fmt") = "rgb",
      nb::arg("sync") = true);

  m.def(
      "decode_image_nvjpeg",
      [](const std::vector<nb::memoryview>& _(data),
         const CUDAConfig& _(cuda_config),
         int _(scale_width),
         int _(scale_height),
         const std::string& _(pix_fmt),
         const std::optional<std::string>& _(backend),
         bool _(sync)) -> CUDABufferPtr {
#ifndef SPDL_USE_NVJPEG
        NOT_SUPPORTED_NVJPEG;
#else
        std::vector<std::string_view> dataset;
        dataset.reserve(data.size());
        for (const auto& d : data) {
          dataset.emplace_back(detail::memoryview_to_sv(d));
        }
        nb::gil_scoped_release _;
        return decode_image_nvjpeg(
            dataset,
            cuda_config,
            scale_width,
            scale_height,
            pix_fmt,
            sync,
            backend);
#endif
      },
      nb::arg("data"),
      nb::kw_only(),
      nb::arg("device_config"),
      nb::arg("scale_width") = -1,
      nb::arg("scale_height") = -1,
      nb::arg("pix_fmt") = "rgb",
      nb::arg("backend") = nb::none(),
      nb::arg("sync") = true);

#ifdef SPDL_USE_NVJPEG
  nb::class_<CudaJpegDecoders>(m, "_CudaJpegDecoders")
      .def(
          "__init__",
          [](CudaJpegDecoders* self,
             const CUDAConfig& cuda_config,
             size_t max_batch_size,
             const std::optional<std::string>& backend,
             std::optional<size_t> max_states,
             std::optional<size_t> decode_buffer_bytes) {
            new (self) CudaJpegDecoders(
                cuda_config.device_index,
                {.backend = backend,
                 .max_batch_size = max_batch_size,
                 .max_states = max_states,
                 .decode_buffer_bytes = decode_buffer_bytes});
          },
          nb::arg("device_config"),
          nb::kw_only(),
          nb::arg("max_batch_size") = 64,
          nb::arg("backend") = nb::none(),
          nb::arg("max_states") = nb::none(),
          nb::arg("decode_buffer_bytes") = nb::none())
      .def(
          "start",
          &CudaJpegDecoders::start,
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "decode",
          [](CudaJpegDecoders& self,
             const std::vector<nb::memoryview>& data,
             const CUDAConfig& cuda_config,
             int scale_width,
             int scale_height,
             const std::string& pix_fmt,
             bool sync) -> CUDABufferPtr {
            std::vector<std::string_view> dataset;
            dataset.reserve(data.size());
            for (const auto& d : data) {
              dataset.emplace_back(detail::memoryview_to_sv(d));
            }
            nb::gil_scoped_release _;
            return self.decode(
                dataset, cuda_config, scale_width, scale_height, pix_fmt, sync);
          },
          nb::arg("data"),
          nb::kw_only(),
          nb::arg("device_config"),
          nb::arg("scale_width") = -1,
          nb::arg("scale_height") = -1,
          nb::arg("pix_fmt") = "rgb",
          nb::arg("sync") = true)
      .def(
          "decode_image",
          [](CudaJpegDecoders& self,
             const nb::memoryview& data,
             const CUDAConfig& cuda_config,
             int scale_width,
             int scale_height,
             const std::string& pix_fmt,
             bool sync) -> CUDABufferPtr {
            const auto encoded = detail::memoryview_to_sv(data);
            nb::gil_scoped_release _;
            return self.decode_image(
                encoded, cuda_config, scale_width, scale_height, pix_fmt, sync);
          },
          nb::arg("data"),
          nb::kw_only(),
          nb::arg("device_config"),
          nb::arg("scale_width") = -1,
          nb::arg("scale_height") = -1,
          nb::arg("pix_fmt") = "rgb",
          nb::arg("sync") = true)
      .def(
          "shutdown",
          &CudaJpegDecoders::shutdown,
          nb::arg("wait") = true,
          nb::call_guard<nb::gil_scoped_release>())
      .def("is_shut_down", &CudaJpegDecoders::is_shut_down)
      .def_prop_ro("device_index", &CudaJpegDecoders::device_index)
      .def_prop_ro(
          "backend",
          &CudaJpegDecoders::backend,
          nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro(
          "has_hardware",
          &CudaJpegDecoders::has_hardware,
          nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("max_batch_size", &CudaJpegDecoders::max_batch_size)
      .def_prop_ro("num_states", &CudaJpegDecoders::num_states)
      .def_prop_ro(
          "decode_buffer_bytes", &CudaJpegDecoders::decode_buffer_bytes);
#endif
}
} // namespace spdl::cuda
