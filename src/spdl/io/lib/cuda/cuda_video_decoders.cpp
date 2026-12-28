/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_cuda_extensions.h"

#ifdef SPDL_USE_NVCODEC
#include <libspdl/core/color.h>
#include <libspdl/core/packets.h>
#include <libspdl/cuda/nvdec/batcher.h>
#include <libspdl/cuda/nvdec/caps.h>
#include <libspdl/cuda/nvdec/decoders.h>
#include <libspdl/cuda/nvdec/shared.h>

#include "crop_area.h"
#include "spdl/io/lib/async_decoders/bind.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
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

#if defined(__clang__) && !defined(SPDL_USE_NVCODEC)
// Without NVDEC, some of these functions only raise an error. Newer Clang
// reports such functions as candidates for `[[noreturn]]`.
#pragma clang diagnostic ignored "-Wmissing-noreturn"
#endif

namespace nb = nanobind;

namespace spdl::cuda {
namespace {
constexpr const char* kNvDecUnsupportedStreamErrorDoc =
    "Raised for a stream that the GPU's video decoder (NVDEC) cannot decode: "
    "a codec, profile, chroma format, bit depth or size that it does not "
    "support. Decode such clips on the CPU.\n\n"
    ".. versionadded:: 0.10.0";
} // namespace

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

CropArea to_crop(std::tuple<int, int, int, int> crop) {
  const auto [left, top, right, bottom] = crop;
  for (int v : {left, top, right, bottom}) {
    if (v < 0 || v > std::numeric_limits<short>::max()) {
      throw std::invalid_argument(
          "The crop must be non-negative and at most 32767 pixels on each "
          "side.");
    }
  }
  return CropArea{
      .left = (short)left,
      .top = (short)top,
      .right = (short)right,
      .bottom = (short)bottom};
}

CudaDecodeOptions to_options(
    const std::string& pix_fmt,
    std::vector<int64_t> frame_indices,
    std::tuple<int, int, int, int> crop,
    int scale_width,
    int scale_height,
    const std::string& odd_size,
    const std::string& color_matrix,
    const std::string& color_range) {
  return CudaDecodeOptions{
      .format = to_output_format(pix_fmt),
      .frame_indices = std::move(frame_indices),
      .crop = to_crop(crop),
      .scale_width = scale_width,
      .scale_height = scale_height,
      .odd_size = to_odd_size(odd_size),
      .color_matrix = spdl::core::to_color_matrix(color_matrix),
      .color_range = spdl::core::to_color_range(color_range)};
}

} // namespace

void register_cuda_video_decoders(nb::module_& m) {
  nb::exception<NvDecUnsupportedStreamError>(
      m, "NvDecUnsupportedStreamError", PyExc_RuntimeError)
      .doc() = kNvDecUnsupportedStreamErrorDoc;

  spdl::async_decoders::bind_future<CUDABuffer>(m, "_CudaFuture", &get_frames);
  spdl::async_decoders::bind_future<
      std::shared_ptr<detail::StreamOutputs>,
      std::vector<CUDABuffer>>(m, "_CudaStreamFuture", &get_frames);

  nb::class_<CudaStreamOptions>(
      m, "_CudaStreamOptions", "Options of a stream of `CudaVideoDecoders`.")
      .def(
          "__init__",
          [](CudaStreamOptions* self,
             const std::string& pix_fmt,
             std::tuple<int, int, int, int> crop,
             int scale_width,
             int scale_height,
             size_t max_frames,
             const std::string& odd_size,
             const std::string& color_matrix,
             const std::string& color_range) {
            new (self) CudaStreamOptions{
                .format = to_output_format(pix_fmt),
                .crop = to_crop(crop),
                .scale_width = scale_width,
                .scale_height = scale_height,
                .odd_size = to_odd_size(odd_size),
                .color_matrix = spdl::core::to_color_matrix(color_matrix),
                .color_range = spdl::core::to_color_range(color_range),
                .max_frames = max_frames};
          },
          nb::arg("pix_fmt"),
          nb::arg("crop"),
          nb::arg("scale_width"),
          nb::arg("scale_height"),
          nb::arg("max_frames"),
          nb::arg("odd_size"),
          nb::arg("color_matrix"),
          nb::arg("color_range"));

  nb::class_<CudaStream>(
      m, "_CudaStream", "The native implementation of a stream.")
      .def(
          "push",
          [](CudaStream& self,
             spdl::core::VideoPacketsPtr packets,
             const spdl::core::CompletionQueue* queue) {
            nb::gil_scoped_release release;
            return self.push(std::move(packets), queue);
          },
          nb::arg("packets"),
          nb::arg("queue").none())
      .def(
          "flush",
          [](CudaStream& self, const spdl::core::CompletionQueue* queue) {
            nb::gil_scoped_release release;
            return self.flush(queue);
          },
          nb::arg("queue").none());

  nb::class_<CudaDecodeOptions>(
      m, "_CudaDecodeOptions", "Per-clip options of `CudaVideoDecoders`.")
      .def(
          "__init__",
          [](CudaDecodeOptions* self,
             const std::string& pix_fmt,
             std::vector<int64_t> frame_indices,
             std::tuple<int, int, int, int> crop,
             int scale_width,
             int scale_height,
             const std::string& odd_size,
             const std::string& color_matrix,
             const std::string& color_range) {
            new (self) CudaDecodeOptions(to_options(
                pix_fmt,
                std::move(frame_indices),
                crop,
                scale_width,
                scale_height,
                odd_size,
                color_matrix,
                color_range));
          },
          nb::arg("pix_fmt"),
          nb::arg("frame_indices"),
          nb::arg("crop"),
          nb::arg("scale_width"),
          nb::arg("scale_height"),
          nb::arg("odd_size"),
          nb::arg("color_matrix"),
          nb::arg("color_range"));

  nb::class_<CudaVideoDecoders> decoders(
      m,
      "_CudaVideoDecoders",
      "The native implementation of `CudaVideoDecoders`.");
  decoders.def(
      "__init__",
      [](CudaVideoDecoders* self,
         const CUDAConfig& device_config,
         unsigned int frames_in_flight,
         std::vector<std::pair<int, int>> size_buckets,
         std::optional<size_t> max_memory_bytes,
         std::optional<int> num_lanes) {
        new (self) CudaVideoDecoders(
            device_config,
            CudaVideoDecodersOptions{
                .frames_in_flight = frames_in_flight,
                .size_buckets = std::move(size_buckets),
                .max_memory_bytes = max_memory_bytes,
                .num_lanes = num_lanes});
      },
      nb::arg("device_config"),
      nb::arg("frames_in_flight"),
      nb::arg("size_buckets"),
      nb::arg("max_memory_bytes").none(),
      nb::arg("num_lanes").none());
  spdl::async_decoders::bind_methods<CudaVideoDecoders, CUDABuffer>(decoders);
  decoders.def(
      "open_stream",
      [](CudaVideoDecoders& self,
         const spdl::core::VideoCodec& codec,
         CudaStreamOptions options) {
        nb::gil_scoped_release release;
        return self.open_stream(codec, options);
      },
      nb::arg("codec"),
      nb::arg("options"));
  decoders.def(
      "is_shut_down",
      &CudaVideoDecoders::is_shut_down,
      "Whether `shutdown` has been called.");
  nb::class_<FrameBatcher>(
      m,
      "_FrameBatcher",
      "Collects buffers of frames into batches of a fixed number of frames.")
      .def(
          nb::init<const CUDAConfig&, size_t>(),
          nb::arg("device_config"),
          nb::arg("num_frames"))
      .def(
          "push",
          &FrameBatcher::push,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("frames"))
      .def(
          "flush",
          &FrameBatcher::flush,
          nb::call_guard<nb::gil_scoped_release>());
  m.def(
      "_shared_cuda_video_decoders",
      [](const CUDAConfig& config) {
        return shared_cuda_video_decoders(config.device_index);
      },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("device_config"));
  m.def(
      "_decode_clip",
      [](spdl::core::VideoPacketsPtr packets,
         const CUDAConfig& config,
         const std::string& pix_fmt,
         int crop_left,
         int crop_top,
         int crop_right,
         int crop_bottom,
         int scale_width,
         int scale_height,
         const std::string& odd_size,
         const std::string& color_matrix,
         const std::string& color_range) {
        return decode_clip(
            config,
            std::move(packets),
            to_output_format(pix_fmt),
            to_crop_area(crop_left, crop_top, crop_right, crop_bottom),
            scale_width,
            scale_height,
            to_odd_size(odd_size),
            spdl::core::to_color_matrix(color_matrix),
            spdl::core::to_color_range(color_range));
      },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("packets"),
      nb::arg("device_config"),
      nb::arg("pix_fmt"),
      nb::arg("crop_left"),
      nb::arg("crop_top"),
      nb::arg("crop_right"),
      nb::arg("crop_bottom"),
      nb::arg("scale_width"),
      nb::arg("scale_height"),
      nb::arg("odd_size"),
      nb::arg("color_matrix") = "auto",
      nb::arg("color_range") = "auto");
  m.def(
      "_device_index",
      [](const CUDAConfig& config) { return config.device_index; },
      nb::arg("device_config"));
  m.def(
      "_wait_background_shutdowns",
      &CudaVideoDecoders::wait_background_shutdowns,
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("timeout"));
  // The records are converted to `spdl.io.utils.VideoDecoderCaps` in Python.
  m.def(
      "_get_nvdec_caps",
      [](int device_index) {
        std::vector<NvDecCaps> caps;
        {
          nb::gil_scoped_release release;
          caps = get_nvdec_caps(device_index);
        }
        nb::list ret;
        for (const auto& c : caps) {
          nb::dict d;
          d["codec"] = c.codec;
          d["chroma_format"] = c.chroma_format;
          d["bit_depth"] = c.bit_depth;
          d["supported"] = c.supported;
          d["spdl_supported"] = c.spdl_supported;
          d["num_engines"] = c.num_engines;
          d["min_width"] = c.min_width;
          d["min_height"] = c.min_height;
          d["max_width"] = c.max_width;
          d["max_height"] = c.max_height;
          d["max_macroblocks"] = c.max_macroblocks;
          d["output_formats"] = nb::tuple(nb::cast(c.output_formats));
          ret.append(d);
        }
        return ret;
      },
      nb::arg("device_index"));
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

void register_cuda_video_decoders(nb::module_& m) {
  nb::exception<NvDecUnsupportedStreamError>(
      m, "NvDecUnsupportedStreamError", PyExc_RuntimeError)
      .doc() = kNvDecUnsupportedStreamErrorDoc;
  m.def(
      "_get_nvdec_caps",
      [](int) -> nb::list {
        throw std::runtime_error("SPDL is not built with NVCODEC support.");
      },
      nb::arg("device_index"));
}
#endif
} // namespace spdl::cuda
