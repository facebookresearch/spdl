/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_rocm_extensions.h"

#include <libspdl/core/color.h>
#include <libspdl/core/future.h>
#include <libspdl/rocm/decoders.h>

#include "spdl/io/lib/async_decoders/bind.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

namespace spdl::rocm {
namespace {

RocmVideoDecodersOptions make_options(
    std::optional<std::vector<SizeBucket>> size_buckets,
    int frames_in_flight,
    std::optional<size_t> max_memory_bytes,
    std::optional<int> num_lanes) {
  RocmVideoDecodersOptions o;
  if (size_buckets) {
    o.size_buckets = std::move(*size_buckets);
  }
  o.frames_in_flight = frames_in_flight;
  o.max_memory_bytes = max_memory_bytes;
  o.num_lanes = num_lanes;
  return o;
}

RocmOutputFormat to_output_format(const std::string& pix_fmt) {
  if (pix_fmt == "nv12") {
    return RocmOutputFormat::NV12;
  }
  if (pix_fmt == "rgb") {
    return RocmOutputFormat::RGB;
  }
  if (pix_fmt == "bgr") {
    return RocmOutputFormat::BGR;
  }
  throw std::invalid_argument(
      "`pix_fmt` must be one of \"nv12\", \"rgb\" or \"bgr\". Found: \"" +
      pix_fmt + "\"");
}

ROCmBuffer get_frames(const RocmFuture& future) {
  return future.get();
}

} // namespace

void register_decoders(nb::module_& m) {
  auto unsupported = nb::exception<UnsupportedStreamError>(
      m, "RocDecUnsupportedStreamError", PyExc_RuntimeError);
  unsupported.doc() =
      "Raised for a stream the AMD GPU's video decoder cannot decode, such as "
      "4:2:2 or 4:4:4 chroma, 12-bit, 10-bit H.264, H.264 above 4096 pixels, "
      "MPEG-2, MPEG-4 Part 2 or VC-1. Decode such clips on the CPU.\n\n"
      ".. versionadded:: 0.10.0";

  spdl::async_decoders::bind_future<ROCmBuffer>(m, "_RocmFuture", &get_frames);

  nb::class_<RocmDecodeOptions>(
      m, "_RocmDecodeOptions", "Per-clip options of `RocmVideoDecoders`.")
      .def(
          "__init__",
          [](RocmDecodeOptions* self,
             const std::string& pix_fmt,
             std::vector<int64_t> frame_indices,
             const std::string& color_matrix,
             const std::string& color_range) {
            new (self) RocmDecodeOptions{
                .format = to_output_format(pix_fmt),
                .frame_indices = std::move(frame_indices),
                .color_matrix = core::to_color_matrix(color_matrix),
                .color_range = core::to_color_range(color_range)};
          },
          nb::arg("pix_fmt"),
          nb::arg("frame_indices"),
          nb::arg("color_matrix"),
          nb::arg("color_range"));

  nb::class_<RocmVideoDecoders> decoders(
      m,
      "_RocmVideoDecoders",
      "The native implementation of `RocmVideoDecoders`.");
  spdl::async_decoders::bind_methods<RocmVideoDecoders, ROCmBuffer>(decoders);

  m.def(
      "_rocm_video_decoders",
      [](ROCmConfig config,
         std::optional<std::vector<SizeBucket>> size_buckets,
         int frames_in_flight,
         std::optional<size_t> max_memory_bytes,
         std::optional<int> num_lanes) {
        return std::make_unique<RocmVideoDecoders>(
            std::move(config),
            make_options(
                std::move(size_buckets),
                frames_in_flight,
                max_memory_bytes,
                num_lanes));
      },
      nb::arg("device_config"),
      nb::kw_only(),
      nb::arg("size_buckets") = nb::none(),
      nb::arg("frames_in_flight") = 2,
      nb::arg("max_memory_bytes") = nb::none(),
      nb::arg("num_lanes") = nb::none());
}
} // namespace spdl::rocm
