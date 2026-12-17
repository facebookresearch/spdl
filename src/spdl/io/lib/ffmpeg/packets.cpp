/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_ffmpeg_extensions.h"

#include "spdl/io/lib/core/ffmpeg_hooks.h"

#include <libspdl/core/packets.h>
#include <libspdl/ffmpeg/packet_utils.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace spdl::core {
namespace {
template <MediaType media>
constexpr ext::PacketsHooks<media> packets_hooks() {
  return {
      .serialize = &serialize_packets<media>,
      .deserialize = &deserialize_packets<media>,
      .deserialize_view = &deserialize_packets_view<media>,
      .get_timestamps = &get_timestamps<media>,
  };
}

constexpr ext::FFmpegHooks ffmpeg_hooks{
    .audio = packets_hooks<MediaType::Audio>(),
    .video = packets_hooks<MediaType::Video>(),
    .image = packets_hooks<MediaType::Image>(),
};
} // namespace

void register_packets(nb::module_& m, nb::module_& core) {
  // The packets classes are registered by `_spdl_core`.
  // Provide the operations that need FFmpeg to it.
  core.attr("_set_ffmpeg_hooks")(
      nb::capsule(&ffmpeg_hooks, ext::kFFmpegHooksCapsule));

  m.def(
      "_packet_metadata",
      &get_packet_metadata,
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("packets"));
  m.def(
      "_keyframe_groups",
      &get_keyframe_groups,
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("packets"));
  m.def(
      "_extract_packets_at_indices",
      &extract_packets_at_indices,
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("packets"),
      nb::arg("indices"),
      nb::arg("h264_idr_split") = true);
  m.def(
      "_frame_indices_at",
      [](const VideoPackets& packets, const std::vector<double>& times) {
        return get_frame_indices_at(packets, times);
      },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("packets"),
      nb::arg("timestamps"));
  m.def(
      "_resolve_sampling",
      [](const VideoPackets& packets,
         const std::string& kind,
         const std::vector<int64_t>& indices,
         const std::vector<double>& timestamps,
         const std::optional<
             std::tuple<size_t, size_t, size_t, bool, std::optional<uint64_t>>>&
             clips,
         const std::optional<std::tuple<int, int>>& frame_rate,
         const std::string& frame_selection,
         std::optional<double> start,
         std::optional<double> end) {
        return resolve_sampling(
            packets,
            make_sampling_spec(
                kind,
                indices,
                timestamps,
                clips,
                frame_rate,
                frame_selection,
                start,
                end));
      },
      nb::call_guard<nb::gil_scoped_release>(),
      nb::arg("packets"),
      nb::kw_only(),
      nb::arg("kind"),
      nb::arg("indices") = std::vector<int64_t>{},
      nb::arg("timestamps") = std::vector<double>{},
      nb::arg("clips") = nb::none(),
      nb::arg("frame_rate") = nb::none(),
      nb::arg("frame_selection") = "displayed",
      nb::arg("start") = nb::none(),
      nb::arg("end") = nb::none());
}
} // namespace spdl::core
