/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_ffmpeg_extensions.h"

#include <libspdl/ffmpeg/encoder.h>
#include <libspdl/ffmpeg/muxer.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>

namespace nb = nanobind;

namespace spdl::core {
void register_encoding(nb::module_& m) {
  nb::class_<Muxer>(m, "Muxer")
      .def(
          "open",
          &Muxer::open,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("muxer_config") = std::nullopt)
      .def(
          "add_encode_stream",
          &Muxer::add_encode_stream<MediaType::Audio>,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("config"),
          nb::arg("encoder") = std::nullopt,
          nb::arg("encoder_config") = std::nullopt)
      .def(
          "add_encode_stream",
          &Muxer::add_encode_stream<MediaType::Video>,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("config"),
          nb::arg("encoder") = std::nullopt,
          nb::arg("encoder_config") = std::nullopt)
      .def(
          "add_remux_stream",
          &Muxer::add_remux_stream<MediaType::Audio>,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("codec"))
      .def(
          "add_remux_stream",
          &Muxer::add_remux_stream<MediaType::Video>,
          nb::call_guard<nb::gil_scoped_release>(),
          nb::arg("codec"))
      .def(
          "write",
          &Muxer::write<MediaType::Audio>,
          nb::call_guard<nb::gil_scoped_release>())
      .def(
          "write",
          &Muxer::write<MediaType::Video>,
          nb::call_guard<nb::gil_scoped_release>())
      .def("flush", &Muxer::flush, nb::call_guard<nb::gil_scoped_release>())
      .def("close", &Muxer::close, nb::call_guard<nb::gil_scoped_release>());

  m.def(
      "muxer",
      [](const std::string& uri, const std::optional<std::string>& format) {
        return std::make_unique<Muxer>(uri, format);
      },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg(), // Positional-only
      nb::kw_only(),
      nb::arg("format") = std::nullopt);

  nb::class_<VideoEncoder>(
      m,
      "VideoEncoder",
      "Video encoder.\n\nReturned by :py:meth:`Muxer.add_encode_stream`.")
      .def(
          "encode",
          &VideoEncoder::encode,
          nb::call_guard<nb::gil_scoped_release>(),
          "Encode video frames.\n\n"
          "Args:\n"
          "    frames: Audio frames. Use :py:func:`create_reference_video_frame` to convert\n"
          "        tensor/array objects into frames.\n\n"
          "Returns:\n"
          "    Packets objects if encoder generates one.")
      .def(
          "flush",
          &VideoEncoder::flush,
          nb::call_guard<nb::gil_scoped_release>(),
          "Notify the encoder of the end of the stream and fetch the buffered packets.");

  nb::class_<AudioEncoder>(
      m,
      "AudioEncoder",
      "Audio encoder.\n\nReturned by :py:meth:`Muxer.add_encode_stream`.")
      .def(
          "encode",
          &AudioEncoder::encode,
          nb::call_guard<nb::gil_scoped_release>(),
          "Encode audio frames.\n\n"
          "Args:\n"
          "    frames: Audio frames. Use :py:func:`create_reference_audio_frame` to convert\n"
          "        tensor/array objects into frames.\n\n"
          "Returns:\n"
          "    Packets objects if encoder generates one.")
      .def(
          "flush",
          &AudioEncoder::flush,
          nb::call_guard<nb::gil_scoped_release>(),
          "Notify the encoder of the end of the stream and fetch the buffered packets.")
      .def_prop_ro(
          "frame_size",
          &AudioEncoder::get_frame_size,
          nb::call_guard<nb::gil_scoped_release>(),
          "The number of frames that the internal encoder can handle at a time.\n\n"
          "Some audio encoders are strict on the number of frames it can handle at a time.\n"
          "In such case, retrieve the number of expected frames (par channel) here,\n"
          "slice data accordingly, then encode slice by slice.");
}

} // namespace spdl::core
