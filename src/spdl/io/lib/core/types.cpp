/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <libspdl/core/decoders_stats.h>
#include <libspdl/core/frames_metadata.h>
#include <libspdl/core/types.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace spdl::core::ext {
namespace {
ChromaUpsamplingMode to_chroma_upsampling(const std::string& name) {
  if (name == "bilinear") {
    return ChromaUpsamplingMode::Bilinear;
  }
  if (name == "nearest") {
    return ChromaUpsamplingMode::Nearest;
  }
  throw std::invalid_argument(
      "`chroma_upsampling` must be \"bilinear\" or \"nearest\". Found: \"" +
      name + "\".");
}

const FramesMetadata& raw(nb::handle self) {
  return nb::cast<const FramesMetadata&>(self);
}

// The Python values derived from the raw data are built on first access and
// kept in the instance's `__dict__`, so later accesses return the same object.
template <typename Make>
nb::object cached(nb::handle self, const char* key, Make&& make) {
  auto d = nb::borrow<nb::dict>(nb::getattr(self, "__dict__"));
  if (d.contains(key)) {
    nb::object value = d[key];
    return value;
  }
  nb::object value = make(raw(self));
  d[key] = value;
  return value;
}

nb::object pts_list(nb::handle self) {
  return cached(
      self, "_pts", [](const FramesMetadata& m) { return nb::cast(m.pts); });
}

nb::object timestamps_list(nb::handle self) {
  return cached(self, "_timestamps", [](const FramesMetadata& m) {
    return nb::cast(timestamps_in_seconds(m));
  });
}

// Read-only, so that the cached value cannot diverge from the raw tags (used
// by `__len__` and `__eq__`) or leak to other readers of the same metadata.
nb::object tags_map(nb::handle self) {
  return cached(self, "_tags", [](const FramesMetadata& m) {
    nb::dict ret;
    for (const auto& [key, value] : m.tags) {
      ret[key.c_str()] = value;
    }
    return nb::module_::import_("types").attr("MappingProxyType")(ret);
  });
}

// The dictionary access to the tags is deprecated: warn, attributed to the
// caller, and return the tags. The GIL must be held.
nb::object deprecated_tags(nb::handle self, const char* member) {
  const auto message = std::string{"`FramesMetadata."} + member +
      "` (dictionary access to the tags) is deprecated. "
      "Use `FramesMetadata.tags` instead.";
  if (PyErr_WarnEx(PyExc_DeprecationWarning, message.c_str(), 1) < 0) {
    throw nb::python_error();
  }
  return tags_map(self);
}

// The state for pickling: `pts`, `time_base` and `tags`.
using MetadataState = std::tuple<
    std::vector<int64_t>,
    std::tuple<int, int>,
    std::vector<std::pair<std::string, std::string>>>;

constexpr const char* kDeprecatedDictAccess =
    "Dictionary access to :py:attr:`tags`.\n\n"
    ".. deprecated:: 0.10.0\n\n"
    "   Use :py:attr:`tags` instead.";

void register_frames_metadata(nb::module_& m) {
  nb::class_<FramesMetadata>(
      m,
      "FramesMetadata",
      nb::dynamic_attr(),
      R"(Metadata of decoded frames.

Read it from the ``metadata`` attribute of frames or of a buffer, e.g.
:py:attr:`VideoFrames.metadata` or :py:attr:`CPUBuffer.metadata`. It holds a
copy of the raw values only; the Python values of its attributes are built on
first access, and later accesses return the same objects, so do not modify
them (copy them first, e.g. ``list(meta.pts)``). More fields may be added in
later versions; a field that the producer does not know is empty. It can be
pickled and copied.

.. versionadded:: 0.10.0
)")
      .def_prop_ro(
          "pts",
          &pts_list,
          nb::for_getter(nb::sig("def pts(self) -> list[int]")),
          "Presentation timestamps of the frames, in :py:attr:`time_base` "
          "units. ``-2**63`` where the source has none.")
      .def_prop_ro(
          "time_base",
          [](const FramesMetadata& self) -> std::tuple<int, int> {
            return {self.time_base.num, self.time_base.den};
          },
          "The unit of :py:attr:`pts`, as ``(numerator, denominator)``.")
      .def_prop_ro(
          "timestamps",
          &timestamps_list,
          nb::for_getter(nb::sig("def timestamps(self) -> list[float]")),
          "Presentation timestamps of the frames, in seconds. NaN where the "
          "source has none, or the time base is unknown.")
      .def_prop_ro(
          "tags",
          &tags_map,
          nb::for_getter(
              nb::sig("def tags(self) -> collections.abc.Mapping[str, str]")),
          "Free-form tags of the source, e.g. the metadata FFmpeg attaches to "
          "a decoded frame (of the first frame for several). Empty for the "
          "hardware decoders. A read-only mapping: ``dict(meta.tags)`` makes "
          "a modifiable copy.")
      // Dictionary access to `tags`, for compatibility with
      // `ImageFrames.metadata`, which was a `dict` of the tags. Deprecated.
      .def(
          "__getitem__",
          [](nb::handle self, const std::string& key) -> nb::object {
            nb::object value =
                deprecated_tags(self, "__getitem__")[key.c_str()];
            return value;
          },
          nb::sig("def __getitem__(self, arg: str, /) -> str"),
          kDeprecatedDictAccess)
      .def(
          "get",
          [](nb::handle self, const std::string& key, nb::handle default_) {
            return deprecated_tags(self, "get").attr("get")(key, default_);
          },
          nb::arg("key"),
          nb::arg("default") = nb::none(),
          nb::sig(
              "def get(self, key: str, default: object | None = None) -> object"),
          kDeprecatedDictAccess)
      .def(
          "keys",
          [](nb::handle self) {
            return deprecated_tags(self, "keys").attr("keys")();
          },
          nb::sig("def keys(self) -> collections.abc.KeysView[str]"),
          kDeprecatedDictAccess)
      .def(
          "items",
          [](nb::handle self) {
            return deprecated_tags(self, "items").attr("items")();
          },
          nb::sig("def items(self) -> collections.abc.ItemsView[str, str]"),
          kDeprecatedDictAccess)
      .def(
          "values",
          [](nb::handle self) {
            return deprecated_tags(self, "values").attr("values")();
          },
          nb::sig("def values(self) -> collections.abc.ValuesView[str]"),
          kDeprecatedDictAccess)
      .def(
          "__contains__",
          [](nb::handle self, const std::string& key) {
            return nb::cast<bool>(deprecated_tags(self, "__contains__")
                                      .attr("__contains__")(key));
          },
          nb::sig("def __contains__(self, arg: str, /) -> bool"),
          kDeprecatedDictAccess)
      .def(
          "__iter__",
          [](nb::handle self) {
            return nb::iter(deprecated_tags(self, "__iter__"));
          },
          nb::sig("def __iter__(self) -> collections.abc.Iterator[str]"),
          kDeprecatedDictAccess)
      .def(
          "__len__",
          [](nb::handle self) {
            return nb::len(deprecated_tags(self, "__len__"));
          },
          nb::sig("def __len__(self) -> int"),
          kDeprecatedDictAccess)
      // `__len__` counts the tags: without this, metadata without tags would
      // be false.
      .def("__bool__", [](const FramesMetadata&) { return true; })
      .def(
          "__eq__",
          [](const FramesMetadata& self, const FramesMetadata& other) {
            return self.pts == other.pts && self.time_base == other.time_base &&
                self.tags == other.tags;
          },
          nb::is_operator())
      .def(
          "__eq__",
          [](nb::handle self, const nb::dict& other) {
            return deprecated_tags(self, "__eq__").equal(other);
          },
          nb::is_operator(),
          nb::sig("def __eq__(self, arg: dict[str, str], /) -> bool"),
          "Compare with another :py:class:`FramesMetadata`, or (deprecated) "
          "compare the tags with a ``dict``.\n\n"
          ".. deprecated:: 0.10.0\n\n"
          "   Comparing with a ``dict``: compare :py:attr:`tags` instead.")
      .def(
          "__getstate__",
          [](const FramesMetadata& self) -> MetadataState {
            return {
                self.pts, {self.time_base.num, self.time_base.den}, self.tags};
          })
      .def(
          "__setstate__",
          [](FramesMetadata& self, const MetadataState& state) {
            const auto& [pts, time_base, tags] = state;
            new (&self) FramesMetadata{
                .pts = pts,
                .time_base = {std::get<0>(time_base), std::get<1>(time_base)},
                .tags = tags};
          })
      .def("__repr__", [](const FramesMetadata& self) {
        return "FramesMetadata(num_frames=" + std::to_string(self.pts.size()) +
            ", time_base=" + std::to_string(self.time_base.num) + "/" +
            std::to_string(self.time_base.den) + ")";
      });
}
} // namespace

void register_types(nb::module_& m) {
  register_frames_metadata(m);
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
          "__init__",
          [](DecodeConfig* self,
             const std::optional<std::string>& decoder,
             const std::optional<OptionDict>& decoder_options,
             const std::string& chroma_upsampling) {
            new (self) DecodeConfig{
                .decoder = decoder,
                .decoder_options = decoder_options,
                .chroma_upsampling = to_chroma_upsampling(chroma_upsampling)};
          },
          nb::arg("decoder") = nb::none(),
          nb::arg("decoder_options") = nb::none(),
          nb::arg("chroma_upsampling") = "bilinear");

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
          "split_clips",
          &DecodersStats::split_clips,
          "Clips whose selected frames were decoded as several parts on idle "
          "lanes in parallel. A clip is split only when no other clip waits "
          "for a lane.\n\n.. versionadded:: 0.10.0")
      .def_ro(
          "idle_ns",
          &DecodersStats::idle_ns,
          "Time the lanes waited for a clip, including the time the next "
          "clip waited for running clips to finish because its pictures did "
          "not fit (the default of ``CudaVideoDecoders``). So with the "
          "default, the lane utilization stays below 1 when the engines are "
          "full.")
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
