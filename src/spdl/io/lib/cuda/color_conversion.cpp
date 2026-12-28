/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_cuda_extensions.h"

#include <libspdl/core/color.h>
#include <libspdl/cuda/buffer.h>

#ifdef SPDL_USE_CUDA
#include <libspdl/cuda/color_conversion.h>
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#if defined(__clang__) && !defined(SPDL_USE_CUDA)
// Without CUDA, some of these functions only raise an error. Newer Clang
// reports such functions as candidates for `[[noreturn]]`.
#pragma clang diagnostic ignored "-Wmissing-noreturn"
#endif

namespace nb = nanobind;

namespace spdl::cuda {
void register_color_conversion(nb::module_& m) {
  m.def(
      "nv12_to_planar_rgb",
#ifndef SPDL_USE_CUDA
      [](const CUDABuffer&,
         const CUDAConfig&,
         const std::string&,
         const std::string&,
         bool) -> CUDABufferPtr {
        throw std::runtime_error("SPDL is not built with CUDA support.");
      },
#else
      [](const CUDABuffer& buffer,
         const CUDAConfig& config,
         const std::string& color_matrix,
         const std::string& color_range,
         bool sync) {
        return nv12_to_planar_rgb(
            buffer,
            config,
            core::to_color_matrix(color_matrix),
            core::to_color_range(color_range),
            sync);
      },
#endif
      R"(Convert batched NV12 frames to planar RGB.

Args:
    buffer: 3D buffer with shape ``[num_frames, height*1.5, width]``.
    device_config: The CUDA device configuration.
    color_matrix: ``"bt601"``, ``"bt709"`` (default) or ``"bt2020"``.
    color_range: ``"limited"`` (default) or ``"full"``.
    sync: If ``True``, synchronizes the stream before returning.

Returns:
    CUDA buffer containing planar RGB data with shape ``[num_frames, 3, height, width]``.
)",
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("buffer"),
      nb::kw_only(),
      nb::arg("device_config"),
      nb::arg("color_matrix") = "bt709",
      nb::arg("color_range") = "limited",
      nb::arg("sync") = true);
  m.def(
      "nv12_to_planar_bgr",
#ifndef SPDL_USE_CUDA
      [](const CUDABuffer&,
         const CUDAConfig&,
         const std::string&,
         const std::string&,
         bool) -> CUDABufferPtr {
        throw std::runtime_error("SPDL is not built with CUDA support.");
      },
#else
      [](const CUDABuffer& buffer,
         const CUDAConfig& config,
         const std::string& color_matrix,
         const std::string& color_range,
         bool sync) {
        return nv12_to_planar_bgr(
            buffer,
            config,
            core::to_color_matrix(color_matrix),
            core::to_color_range(color_range),
            sync);
      },
#endif
      R"(Convert batched NV12 frames to planar BGR.

Args:
    buffer: 3D buffer with shape ``[num_frames, height*1.5, width]``.
    device_config: The CUDA device configuration.
    color_matrix: ``"bt601"``, ``"bt709"`` (default) or ``"bt2020"``.
    color_range: ``"limited"`` (default) or ``"full"``.
    sync: If ``True``, synchronizes the stream before returning.

Returns:
    CUDA buffer containing planar BGR data with shape ``[num_frames, 3, height, width]``.
)",
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("buffer"),
      nb::kw_only(),
      nb::arg("device_config"),
      nb::arg("color_matrix") = "bt709",
      nb::arg("color_range") = "limited",
      nb::arg("sync") = true);
}
} // namespace spdl::cuda
