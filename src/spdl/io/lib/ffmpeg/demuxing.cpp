/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_ffmpeg_extensions.h"

#include <libspdl/core/rational_utils.h>
#include <libspdl/ffmpeg/demuxing.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/variant.h>

#include "memoryview_utils.h"

namespace nb = nanobind;

namespace spdl::core {
namespace {

// Wrap Demuxer to
// 1. Release GIL
// 2. Allow explicit deallocation with `drop` method, so that it can be
//    deallocated in a thread other than the main thread.

struct PyDemuxer {
  DemuxerPtr demuxer;

  explicit PyDemuxer(DemuxerPtr&& demuxer_) : demuxer(std::move(demuxer_)) {}

  bool has_audio() {
    nb::gil_scoped_release __g;
    return demuxer->has_audio();
  }

  template <MediaType media>
  Codec<media> get_default_codec() const {
    return demuxer->get_default_codec<media>();
  }

  template <MediaType media>
  int get_default_stream_index() const {
    return demuxer->get_default_stream_index<media>();
  }

  template <MediaType media>
  PacketsPtr<media> demux(
      const std::optional<std::tuple<
          std::tuple<int64_t, int64_t>,
          std::tuple<int64_t, int64_t>>>& window,
      const std::optional<std::string>& bsf) {
    nb::gil_scoped_release __g;

    // Convert from Python format ((num1, den1), (num2, den2)) to C++ AVRational
    // format
    std::optional<std::tuple<Rational, Rational>> w = std::nullopt;
    if (window) {
      w = std::make_tuple(
          make_rational(std::get<0>(*window)),
          make_rational(std::get<1>(*window)));
    }
    return demuxer->demux_window<media>(w, bsf);
  }

  PacketsPtr<MediaType::Image> demux_image(
      const std::optional<std::string>& bsf) {
    nb::gil_scoped_release __g;
    return demuxer->demux_window<MediaType::Image>(std::nullopt, bsf);
  }

  std::unique_ptr<AnyPacketsGenerator> streaming_demux(
      const std::set<int>& indices,
      int num_packets,
      double duration) {
    nb::gil_scoped_release __g;
    return std::make_unique<AnyPacketsGenerator>(
        demuxer->streaming_demux(indices, num_packets, duration));
  }

  void _drop() {
    nb::gil_scoped_release __g;
    demuxer.reset();
  }
};

using PyDemuxerPtr = std::unique_ptr<PyDemuxer>;

PyDemuxerPtr _make_demuxer(
    const std::string& src,
    const std::optional<DemuxConfig>& dmx_cfg,
    SourceAdaptorPtr _adaptor,
    const std::optional<std::string>& name) {
  nb::gil_scoped_release __g;
  return std::make_unique<PyDemuxer>(
      make_demuxer(src, _adaptor, dmx_cfg, name));
}

PyDemuxerPtr _make_demuxer_memoryview(
    const nb::memoryview& data,
    const std::optional<DemuxConfig>& dmx_cfg,
    const std::optional<std::string>& name) {
  auto data_ = ::spdl::detail::memoryview_to_sv(data);
  nb::gil_scoped_release __g;
  return std::make_unique<PyDemuxer>(make_demuxer(data_, dmx_cfg, name));
}

// The packets of the video stream for sample decoding (see
// `Demuxer::demux_video_for_sampling`). For `sample_decode_video` of a source.
VideoPacketsPtr _demux_video_for_sampling(
    const std::string& src,
    const std::optional<DemuxConfig>& dmx_cfg) {
  nb::gil_scoped_release __g;
  return make_demuxer_for_sampling(src, dmx_cfg)->demux_video_for_sampling();
}

VideoPacketsPtr _demux_video_for_sampling_memoryview(
    const nb::memoryview& data,
    const std::optional<DemuxConfig>& dmx_cfg) {
  auto data_ = ::spdl::detail::memoryview_to_sv(data);
  nb::gil_scoped_release __g;
  return make_demuxer_for_sampling(data_, dmx_cfg)->demux_video_for_sampling();
}

} // namespace

void register_demuxing(nb::module_& m) {
  ///////////////////////////////////////////////////////////////////////////////
  // AnyPacketsGenerator - bind Generator directly with Python iterator
  // protocol
  ///////////////////////////////////////////////////////////////////////////////
  nb::class_<AnyPacketsGenerator>(m, "PacketsIterator")
      .def(
          "__iter__",
          [](AnyPacketsGenerator& self) -> AnyPacketsGenerator& {
            return self;
          },
          nb::rv_policy::reference)
      .def(
          "__next__",
          [](AnyPacketsGenerator& self) -> std::map<int, AnyPackets> {
            if (!self) {
              throw nb::stop_iteration();
            }
            return self();
          },
          nb::call_guard<nb::gil_scoped_release>());

  nb::class_<PyDemuxer>(m, "Demuxer")
      .def(
          "demux_audio",
          &PyDemuxer::demux<MediaType::Audio>,
          nb::arg("window") = nb::none(),
          nb::arg("bsf") = nb::none())
      .def(
          "demux_video",
          &PyDemuxer::demux<MediaType::Video>,
          nb::arg("window") = nb::none(),
          nb::arg("bsf") = nb::none())
      .def("demux_image", &PyDemuxer::demux_image, nb::arg("bsf") = nb::none())
      .def("has_audio", &PyDemuxer::has_audio)
      .def_prop_ro(
          "audio_stream_index",
          &PyDemuxer::get_default_stream_index<MediaType::Audio>)
      .def_prop_ro(
          "video_stream_index",
          &PyDemuxer::get_default_stream_index<MediaType::Video>)
      .def_prop_ro(
          "audio_codec", &PyDemuxer::get_default_codec<MediaType::Audio>)
      .def_prop_ro(
          "video_codec", &PyDemuxer::get_default_codec<MediaType::Video>)
      .def_prop_ro(
          "image_codec", &PyDemuxer::get_default_codec<MediaType::Image>)
      .def(
          "streaming_demux",
          &PyDemuxer::streaming_demux,
          nb::arg("indices"),
          nb::kw_only(),
          nb::arg("num_packets"),
          nb::arg("duration"))
      .def("_drop", &PyDemuxer::_drop);

  m.def(
      "make_demuxer",
      &_make_demuxer,
      nb::arg("src"),
      nb::kw_only(),
      nb::arg("demux_config") = nb::none(),
      nb::arg("_adaptor") = nullptr,
      nb::arg("name") = nb::none());

  m.def(
      "make_demuxer",
      &_make_demuxer_memoryview,
      nb::arg("src"),
      nb::kw_only(),
      nb::arg("demux_config") = nb::none(),
      nb::arg("name") = nb::none(),
      nb::keep_alive<0, 1>());

  m.def(
      "_demux_video_for_sampling",
      &_demux_video_for_sampling,
      nb::arg("src"),
      nb::kw_only(),
      nb::arg("demux_config") = nb::none());

  m.def(
      "_demux_video_for_sampling",
      &_demux_video_for_sampling_memoryview,
      nb::arg("src"),
      nb::kw_only(),
      nb::arg("demux_config") = nb::none(),
      nb::keep_alive<0, 1>());

  m.def(
      "_has_deferred_payloads",
      [](const VideoPackets& packets) {
        return packets.payload_source != nullptr;
      },
      nb::arg("packets"));
}
} // namespace spdl::core
