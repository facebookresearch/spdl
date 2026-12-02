/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/types.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <optional>
#include <string>
#include <tuple>

namespace nb = nanobind;

namespace spdl::core::ext {
void register_types(nb::module_& m) {
  nb::class_<DemuxConfig>(
      m,
      "DemuxConfig",
      "Demux configuration.\n\nSee the factory function :py:func:`~spdl.io.demux_config`.")
      .def(
          nb::init<
              const std::optional<std::string>,
              const std::optional<OptionDict>,
              int>(),
          nb::arg("format") = nb::none(),
          nb::arg("format_options") = nb::none(),
          nb::arg("buffer_size") = SPDL_DEFAULT_BUFFER_SIZE);

  nb::class_<DecodeConfig>(
      m,
      "DecodeConfig",
      "Decode configuration.\n\nSee the factory function :py:func:`~spdl.io.decode_config`.")
      .def(
          nb::init<
              const std::optional<std::string>&,
              const std::optional<OptionDict>&>(),
          nb::arg("decoder") = nb::none(),
          nb::arg("decoder_options") = nb::none());

  nb::class_<AudioEncodeConfig>(
      m,
      "AudioEncodeConfig",
      "Configuration for encoding audio.\n\n"
      "See the factory function :py:func:`~spdl.io.audio_encode_config`.");

  m.def(
      "audio_encode_config",
      [](int num_channels,
         const std::optional<std::string>& sample_fmt,
         const std::optional<int> sample_rate,
         int bit_rate,
         int compression_level,
         int qscale) {
        return AudioEncodeConfig{
            .num_channels = num_channels,
            .sample_fmt = sample_fmt,
            .sample_rate = sample_rate,
            .bit_rate = bit_rate,
            .compression_level = compression_level,
            .qscale = qscale};
      },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::kw_only(),
      nb::arg("num_channels"),
      nb::arg("sample_fmt") = std::nullopt,
      nb::arg("sample_rate") = std::nullopt,
      nb::arg("bit_rate") = -1,
      nb::arg("compression_level") = -1,
      nb::arg("qscale") = -1);

  nb::class_<VideoEncodeConfig>(
      m,
      "VideoEncodeConfig",
      "Configuration for encoding video.\n\n"
      "See the factory function :py:func:`~spdl.io.video_encode_config`.");

  m.def(
      "video_encode_config",
      [](int height,
         int width,
         const std::optional<std::tuple<int, int>>& frame_rate,
         const std::optional<std::string>& pix_fmt,
         int bit_rate,
         int compression_level,
         int qscale,
         int gop_size,
         int max_b_frames,
         const std::optional<std::string>& colorspace,
         const std::optional<std::string>& color_primaries,
         const std::optional<std::string>& color_trc) {
        auto fr = [&]() -> std::optional<Rational> {
          if (frame_rate) {
            auto rate = *frame_rate;
            return Rational{std::get<0>(rate), std::get<1>(rate)};
          }
          return std::nullopt;
        }();
        return VideoEncodeConfig{
            .height = height,
            .width = width,
            .pix_fmt = pix_fmt,
            .frame_rate = fr,
            .bit_rate = bit_rate,
            .compression_level = compression_level,
            .qscale = qscale,
            .gop_size = gop_size,
            .max_b_frames = max_b_frames,
            .colorspace = colorspace,
            .color_primaries = color_primaries,
            .color_trc = color_trc};
      },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::kw_only(),
      nb::arg("height"),
      nb::arg("width"),
      nb::arg("frame_rate") = std::nullopt,
      nb::arg("pix_fmt") = std::nullopt,
      nb::arg("bit_rate") = -1,
      nb::arg("compression_level") = -1,
      nb::arg("qscale") = -1,
      nb::arg("gop_size") = -1,
      nb::arg("max_b_frames") = -1,
      nb::arg("colorspace") = std::nullopt,
      nb::arg("color_primaries") = std::nullopt,
      nb::arg("color_trc") = std::nullopt);

  nb::exception<spdl::core::InternalError>(
      m, "InternalError", PyExc_AssertionError);
}
} // namespace spdl::core::ext
