/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/decoders_stats.h>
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

  nb::class_<DecodersStats>(
      m,
      "DecodersStats",
      R"(Counters of a bulk hardware video decoder, for performance analysis.

Returned by the ``stats()`` method of the bulk hardware video decoders, which
decode many clips concurrently on worker threads (lanes) with a pool of
hardware decoder sessions.

Counters and times (``*_ns``, summed over the lanes) only increase: take two
snapshots and divide the differences by the elapsed wall time (times also by
:py:attr:`num_lanes`) to get rates and fractions of lane time. The other
fields are gauges of the current state. A backend leaves the fields that do
not apply to it at zero.

How to read them:

- **Starved**: a large share of :py:attr:`idle_ns`. The producer (demuxing,
  submission) is the bottleneck, or too few clips are in flight.
- **Saturated**: :py:attr:`queue_wait_ns` and :py:attr:`queued` grow. Clips
  are submitted faster than they are decoded.
- **Engine-bound**: :py:attr:`sync_ns` is close to :py:attr:`busy_ns`. More
  lanes do not help.
- **Setup-bound**: a large :py:attr:`setup_ns` with many :py:attr:`misses`.
  The decoder cache (``max_memory_bytes``) is too small, or the clip sizes
  are too varied for the ``size_buckets``.
- **Copy-bound**: a large :py:attr:`copy_wait_ns`. ``frames_in_flight`` is too
  low.

The rest of :py:attr:`busy_ns` is bitstream parsing and submission to the
driver (CPU).

.. versionadded:: 0.10.0
)")
      .def_ro(
          "num_lanes",
          &DecodersStats::num_lanes,
          "Number of lanes (worker threads).")
      .def_ro(
          "engines",
          &DecodersStats::engines,
          "Number of hardware decode engines of the device.")
      .def_ro(
          "queued",
          &DecodersStats::queued,
          "Clips waiting for a lane now. Their outputs are already allocated.")
      .def_ro("running", &DecodersStats::running, "Clips being decoded now.")
      .def_ro("clips", &DecodersStats::clips, "Clips decoded.")
      .def_ro(
          "frames",
          &DecodersStats::frames,
          "Frames output (with ``frame_indices``, only the selected ones).")
      .def_ro(
          "failed",
          &DecodersStats::failed,
          "Clips that failed, including :py:attr:`unsupported`.")
      .def_ro(
          "unsupported",
          &DecodersStats::unsupported,
          "Clips the hardware cannot decode. Decode them on the CPU.")
      .def_ro(
          "skipped_pictures",
          &DecodersStats::skipped_pictures,
          "Pictures not decoded because no output frame needs them: "
          "non-reference pictures outside the time window or not selected by "
          "``frame_indices`` (H.264).\n\n.. versionadded:: 0.10.0")
      .def_ro(
          "idle_ns",
          &DecodersStats::idle_ns,
          "Time the lanes waited for a clip.")
      .def_ro(
          "queue_wait_ns",
          &DecodersStats::queue_wait_ns,
          "Time the clips spent queued before a lane took them. Divide by "
          "``clips + failed`` for the mean.")
      .def_ro(
          "busy_ns",
          &DecodersStats::busy_ns,
          "Time the lanes spent decoding clips. "
          "``busy_ns / (num_lanes * wall)`` is the lane utilization.")
      .def_ro(
          "sync_ns",
          &DecodersStats::sync_ns,
          "Part of :py:attr:`busy_ns` spent waiting for the decode engine: "
          "for a decoded frame to be ready, or for a free decode surface.")
      .def_ro(
          "copy_wait_ns",
          &DecodersStats::copy_wait_ns,
          "Part of :py:attr:`busy_ns` spent waiting for older frames to be "
          "copied out before taking another one.")
      .def_ro(
          "setup_ns",
          &DecodersStats::setup_ns,
          "Part of :py:attr:`busy_ns` spent on per-clip setup: the parser, and "
          "leasing and reconfiguring a decoder. Includes :py:attr:`alloc_ns`.")
      .def_ro(
          "alloc_ns",
          &DecodersStats::alloc_ns,
          "Time spent creating decoders on cache misses.")
      .def_ro(
          "hits",
          &DecodersStats::hits,
          "Decoder leases served by a cached decoder.")
      .def_ro(
          "misses",
          &DecodersStats::misses,
          "Decoder leases that created a decoder.")
      .def_ro(
          "evictions",
          &DecodersStats::evictions,
          "Idle decoders released under ``max_memory_bytes``.")
      .def_ro(
          "decoders",
          &DecodersStats::decoders,
          "Cached decoders now, idle or in use.")
      .def_ro(
          "idle_decoders",
          &DecodersStats::idle_decoders,
          "Cached decoders not in use now.")
      .def_ro(
          "memory_bytes",
          &DecodersStats::memory_bytes,
          "Estimated GPU memory of the cached decoders now.")
      .def_ro(
          "pending_destroys",
          &DecodersStats::pending_destroys,
          "Evicted decoders waiting for destruction in the background.")
      .def_ro(
          "destroy_ns",
          &DecodersStats::destroy_ns,
          "Time spent destroying decoders in the background.");
}
} // namespace spdl::core::ext
