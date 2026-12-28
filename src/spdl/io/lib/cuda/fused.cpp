/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "crop_area.h"
#include "register_spdl_cuda_extensions.h"
#include "spdl/io/lib/fused/external.h"

#include <libspdl/core/color.h>
#include <libspdl/cuda/buffer.h>
#include <libspdl/cuda/transfer.h>
#include <libspdl/cuda/types.h>

#ifdef SPDL_USE_CUDA
#include <libspdl/cuda/color_conversion.h>
#endif
#ifdef SPDL_USE_NVCODEC
#include <libspdl/cuda/nvdec/shared.h>
#endif

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__clang__) && \
    (!defined(SPDL_USE_CUDA) || !defined(SPDL_USE_NVCODEC))
// Without CUDA or NVDEC, some of these functions only raise an error. Newer
// Clang reports such functions as candidates for `[[noreturn]]`.
#pragma clang diagnostic ignored "-Wmissing-noreturn"
#endif

namespace nb = nanobind;

namespace spdl::cuda {
namespace {
#ifdef SPDL_USE_CUDA
struct CUDAValue : fused::ExternalValue {
  CUDABufferPtr buffer;

  explicit CUDAValue(CUDABufferPtr value) : buffer{std::move(value)} {}

  nb::object to_python() override {
    return nb::cast(std::move(buffer));
  }
};

template <typename T>
T& input(const std::vector<fused::ExternalInput>& inputs) {
  if (inputs.size() != 1) {
    throw std::invalid_argument("CUDA fused operations require one input.");
  }
  const auto& value = inputs.front();
  auto* ptr = std::get_if<T*>(&value);
  if (!ptr || !**ptr) {
    throw std::invalid_argument("Unexpected CUDA fused operation input.");
  }
  return **ptr;
}

struct TransferOp : fused::ExternalOp {
  CUDAConfig config;

  explicit TransferOp(const CUDAConfig& cfg) : config{cfg} {}

  fused::ExternalValuePtr run(
      const std::vector<fused::ExternalInput>& inputs) const override {
    return std::make_shared<CUDAValue>(
        transfer_buffer(std::move(input<core::CPUBufferPtr>(inputs)), config));
  }
};

struct ColorOp : fused::ExternalOp {
  CUDAConfig config;
  bool bgr;
  core::ColorMatrix matrix;
  core::ColorRange range;
  bool sync;

  ColorOp(
      const CUDAConfig& cfg,
      bool bgr_,
      core::ColorMatrix matrix_,
      core::ColorRange range_,
      bool sync_)
      : config{cfg}, bgr{bgr_}, matrix{matrix_}, range{range_}, sync{sync_} {}

  fused::ExternalValuePtr run(
      const std::vector<fused::ExternalInput>& inputs) const override {
    const auto* value =
        dynamic_cast<CUDAValue*>(input<fused::ExternalValuePtr>(inputs).get());
    if (!value || !value->buffer) {
      throw std::invalid_argument(
          "Expected a CUDA buffer for NV12 conversion.");
    }
    return std::make_shared<CUDAValue>(
        bgr ? nv12_to_planar_bgr(*value->buffer, config, matrix, range, sync)
            : nv12_to_planar_rgb(*value->buffer, config, matrix, range, sync));
  }
};

#ifdef SPDL_USE_NVCODEC
struct DecodeOp : fused::ExternalOp {
  CUDAConfig config;
  bool bgr;
  CropArea crop;
  int width;
  int height;
  OddSize odd_size;
  core::ColorMatrix matrix;
  core::ColorRange range;

  DecodeOp(
      const CUDAConfig& cfg,
      bool bgr_,
      CropArea crop_,
      int w,
      int h,
      OddSize odd_size_,
      core::ColorMatrix matrix_,
      core::ColorRange range_)
      : config{cfg},
        bgr{bgr_},
        crop{crop_},
        width{w},
        height{h},
        odd_size{odd_size_},
        matrix{matrix_},
        range{range_} {}

  std::optional<std::string> get_packets_bsf(
      const std::string& codec_name) const override {
    if (codec_name == "h264" || codec_name == "hevc") {
      return codec_name + "_mp4toannexb";
    }
    return std::nullopt;
  }

  fused::ExternalValuePtr run(
      const std::vector<fused::ExternalInput>& inputs) const override {
    auto packets = std::move(input<core::VideoPacketsPtr>(inputs));
    if (!packets->codec) {
      throw std::invalid_argument("The packets must have codec.");
    }
    return std::make_shared<CUDAValue>(std::make_unique<CUDABuffer>(decode_clip(
        config,
        std::move(packets),
        bgr ? NvDecOutputFormat::BGR : NvDecOutputFormat::RGB,
        crop,
        width,
        height,
        odd_size,
        matrix,
        range)));
  }
};
#endif
#endif
} // namespace

void register_fused(nb::module_& m) {
  // The factories are defined in every build, so that the stubs do not
  // depend on the build. They return the operation as a capsule, typed as
  // `object` so that the stubs do not depend on the Python version either.
  m.def(
      "_fused_transfer_buffer",
      [](const CUDAConfig& cfg [[maybe_unused]]) -> nb::object {
#ifdef SPDL_USE_CUDA
        return fused::to_capsule(std::make_shared<TransferOp>(cfg));
#else
        throw std::runtime_error("SPDL is not built with CUDA support");
#endif
      },
      nb::arg("device_config"));
  m.def(
      "_fused_nv12_convert",
      [](const CUDAConfig& cfg [[maybe_unused]],
         bool bgr [[maybe_unused]],
         const std::string& color_matrix [[maybe_unused]],
         const std::string& color_range [[maybe_unused]],
         bool sync [[maybe_unused]]) -> nb::object {
#ifdef SPDL_USE_CUDA
        return fused::to_capsule(
            std::make_shared<ColorOp>(
                cfg,
                bgr,
                core::to_color_matrix(color_matrix),
                core::to_color_range(color_range),
                sync));
#else
        throw std::runtime_error("SPDL is not built with CUDA support");
#endif
      },
      nb::arg("device_config"),
      nb::arg("bgr"),
      nb::arg("color_matrix"),
      nb::arg("color_range"),
      nb::arg("sync"));
  m.def(
      "_fused_decode_nvdec",
      [](const CUDAConfig& cfg [[maybe_unused]],
         bool bgr [[maybe_unused]],
         int left [[maybe_unused]],
         int top [[maybe_unused]],
         int right [[maybe_unused]],
         int bottom [[maybe_unused]],
         int width [[maybe_unused]],
         int height [[maybe_unused]],
         const std::string& odd_size [[maybe_unused]],
         const std::string& color_matrix [[maybe_unused]],
         const std::string& color_range [[maybe_unused]]) -> nb::object {
#if defined(SPDL_USE_CUDA) && defined(SPDL_USE_NVCODEC)
        return fused::to_capsule(
            std::make_shared<DecodeOp>(
                cfg,
                bgr,
                to_crop_area(left, top, right, bottom),
                width,
                height,
                to_odd_size(odd_size),
                core::to_color_matrix(color_matrix),
                core::to_color_range(color_range)));
#else
        throw std::runtime_error("SPDL is not built with NVCODEC support.");
#endif
      },
      nb::arg("device_config"),
      nb::arg("bgr"),
      nb::arg("crop_left"),
      nb::arg("crop_top"),
      nb::arg("crop_right"),
      nb::arg("crop_bottom"),
      nb::arg("scale_width"),
      nb::arg("scale_height"),
      nb::arg("odd_size"),
      nb::arg("color_matrix"),
      nb::arg("color_range"));
}
} // namespace spdl::cuda
