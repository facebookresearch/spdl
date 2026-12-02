/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include "memoryview_utils.h"
#include "spdl/io/lib/core/ffmpeg_hooks.h"

#include <libspdl/core/packets.h>
#include <libspdl/core/rational_utils.h>
#include <libspdl/core/types.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

namespace spdl::core::ext {

namespace {
struct FFmpegExtension {
  std::atomic<const FFmpegHooks*> hooks{nullptr};
  // The package whose loader imports `_spdl_ffmpeg`.
  std::string loader_module;
};

FFmpegExtension& ffmpeg_extension() {
  static FFmpegExtension ext;
  return ext;
}

// Packets can exist without `_spdl_ffmpeg` being loaded in this process,
// for example when they are restored from pickled bytes. Load the extension,
// which registers the hooks.
const FFmpegHooks& get_ffmpeg_hooks() {
  auto& ext = ffmpeg_extension();
  if (const auto* hooks = ext.hooks.load(std::memory_order_acquire)) {
    return *hooks;
  }
  {
    nb::gil_scoped_acquire g;
    if (!ext.loader_module.empty()) {
      nb::module_::import_(ext.loader_module.c_str()).attr("_import_libspdl")();
    }
  }
  const auto* hooks = ext.hooks.load(std::memory_order_acquire);
  if (!hooks) {
    throw std::runtime_error("_spdl_ffmpeg is not loaded.");
  }
  return *hooks;
}

template <MediaType media>
const PacketsHooks<media>& hooks() {
  const auto& h = get_ffmpeg_hooks();
  if constexpr (media == MediaType::Audio) {
    return h.audio;
  } else if constexpr (media == MediaType::Video) {
    return h.video;
  } else {
    return h.image;
  }
}

template <MediaType media>
std::vector<double> get_timestamps(
    const Packets<media>& packets,
    bool raw = false) {
  return hooks<media>().get_timestamps(packets, raw);
}

template <MediaType media>
std::vector<uint8_t> serialize_packets(const Packets<media>& packets) {
  return hooks<media>().serialize(packets);
}

template <MediaType media>
PacketsPtr<media> deserialize_packets(const std::vector<uint8_t>& data) {
  return hooks<media>().deserialize(data);
}

template <MediaType media>
PacketsPtr<media> deserialize_packets_view(const uint8_t* data, size_t size) {
  return hooks<media>().deserialize_view(data, size);
}

template <MediaType media>
std::string get_summary(const Codec<media>& c) {
  std::vector<std::string> p;

  p.emplace_back(fmt::format("bit_rate={}", c.get_bit_rate()));
  p.emplace_back(fmt::format("bits_per_sample={}", c.get_bits_per_sample()));
  p.emplace_back(fmt::format("codec=\"{}\"", c.get_name()));

  if constexpr (media == MediaType::Audio) {
    p.emplace_back(fmt::format("sample_format=\"{}\"", c.get_sample_fmt()));
    p.emplace_back(fmt::format("sample_rate={}", c.get_sample_rate()));
    p.emplace_back(fmt::format("num_channels={}", c.get_num_channels()));
  }
  if constexpr (media == MediaType::Video || media == MediaType::Image) {
    p.emplace_back(fmt::format("pixel_format=\"{}\"", c.get_pix_fmt()));
    if constexpr (media == MediaType::Video) {
      const auto& r = c.get_frame_rate();
      p.emplace_back(fmt::format("frame_rate={}/{}", r.num, r.den));
    }
    p.emplace_back(fmt::format("width={}", c.get_width()));
    p.emplace_back(fmt::format("height={}", c.get_height()));
  }
  return fmt::format("Codec=<{}>", fmt::join(p, ", "));
}

std::string get_ts(const TimeWindow& ts) {
  auto [start, end] = ts;
  return fmt::format("timestamp=({}, {})", to_double(start), to_double(end));
}

template <MediaType media>
const Codec<media>& get_ref(const std::optional<Codec<media>>& c) {
  if (!c) {
    throw std::runtime_error("Packet does not have codec info.");
  }
  return *c;
}

template <MediaType media>
size_t num_packets(const Packets<media>& packets) {
  return get_timestamps(packets).size();
}

} // namespace

void register_packets(nb::module_& m) {
  // `_spdl_ffmpeg` in the same package registers the hooks.
  auto name = nb::cast<std::string>(m.attr("__name__"));
  if (auto pos = name.rfind('.'); pos != std::string::npos) {
    ffmpeg_extension().loader_module = name.substr(0, pos);
  }
  m.def(
      "_set_ffmpeg_hooks",
      [](const nb::capsule& capsule) {
        ffmpeg_extension().hooks.store(
            static_cast<const FFmpegHooks*>(capsule.data(kFFmpegHooksCapsule)),
            std::memory_order_release);
      },
      nb::arg("hooks"));

  nb::class_<AudioPackets>(
      m,
      "AudioPackets",
      "Packets object containing audio samples.\n\n"
      "See :doc:`../io/packets_frames_concepts` for information about the Packets base concept.",
      // Weak-referenceable so the memory arena can use a restored (view)
      // packets object as the lifetime anchor for its shared-memory segment.
      nb::is_weak_referenceable())
      .def(
          "__getstate__",
          [](const AudioPackets& self) {
            std::vector<uint8_t> bytes;
            {
              nb::gil_scoped_release g;
              bytes = serialize_packets(self);
            }
            return nb::bytes(
                reinterpret_cast<const char*>(bytes.data()), bytes.size());
          })
      .def_static(
          "deserialize",
          [](const nb::bytes& state) -> AudioPacketsPtr {
            std::vector<uint8_t> data(
                state.c_str(), state.c_str() + state.size());
            nb::gil_scoped_release g;
            return deserialize_packets<MediaType::Audio>(data);
          },
          nb::arg("data"),
          "Reconstruct packets from the bytes returned by ``__getstate__``.\n\n"
          "Args:\n"
          "    data: The serialized packets.\n\n"
          "Returns:\n"
          "    The reconstructed packets.\n\n"
          ".. versionadded:: 0.5.0")
      .def_static(
          "deserialize_view",
          [](const nb::memoryview& data) -> AudioPacketsPtr {
            auto sv = ::spdl::detail::memoryview_to_sv(data);
            const auto* p = reinterpret_cast<const uint8_t*>(sv.data());
            auto n = sv.size();
            nb::gil_scoped_release g;
            return deserialize_packets_view<MediaType::Audio>(p, n);
          },
          nb::arg("data"),
          nb::keep_alive<0, 1>(),
          "Reconstruct packets as a zero-copy view into ``data``.\n\n"
          "The bytes are not copied: the packets point directly into ``data``,\n"
          "which is kept alive for their lifetime. ``data`` must come from\n"
          "``__getstate__`` and must not be modified while the packets (or\n"
          "non-clone references to them) are alive.\n\n"
          "Args:\n"
          "    data: A memoryview over the serialized packets.\n\n"
          "Returns:\n"
          "    The packets viewing ``data``.\n\n"
          ".. versionadded:: 0.5.0")
      .def(
          "__repr__",
          [](const AudioPackets& self) {
            std::vector<std::string> parts{
                fmt::format("src=\"{}:{}\"", self.src, self.stream_index)};
            if (auto ts = get_timestamps(self); !ts.empty()) {
              parts.push_back(fmt::format("num_packets={}", num_packets(self)));
              parts.push_back(
                  fmt::format(
                      "pts=[{:.3f}, {:.3f}~]", ts[0], ts[ts.size() - 1]));
              // Note: Audio end time is not precise due to the fact that
              // one packet contains multiple samples.
              // So we add tilde
            }
            if (self.timestamp) {
              parts.push_back(get_ts(*self.timestamp));
            }
            if (self.codec) {
              parts.push_back(get_summary(*self.codec));
            }
            return fmt::format("AudioPackets<{}>", fmt::join(parts, ", "));
          })
      .def(
          "__len__", [](const AudioPackets& self) { return num_packets(self); })
      // Note: this is a window timestamp specified by user.
      .def_prop_ro(
          "timestamp",
          [](const AudioPackets& self)
              -> std::optional<std::tuple<double, double>> {
            nb::gil_scoped_release __g;
            if (self.timestamp) {
              auto [s, e] = *self.timestamp;
              return std::make_tuple(to_double(s), to_double(e));
            }
            return std::nullopt;
          },
          "The window this packets covers, denoted by start and end time in second.\n\n"
          "This is the value specified by user when demuxing the stream.")
      .def_prop_ro(
          "sample_rate",
          [](const AudioPackets& self) {
            return get_ref(self.codec).get_sample_rate();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The sample rate of the audio.")
      .def_prop_ro(
          "num_channels",
          [](const AudioPackets& self) {
            return get_ref(self.codec).get_num_channels();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The number of channels.")
      .def_prop_ro(
          "codec",
          [](const AudioPackets& self) -> std::optional<AudioCodec> {
            if (self.codec) {
              return AudioCodec{*self.codec};
            }
            return std::nullopt;
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The codec.")
      .def(
          "clone",
          [](const AudioPackets& self) -> AudioPacketsPtr {
            return std::make_unique<AudioPackets>(self);
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "Clone the packets, so that data can be decoded multiple times.\n\n"
          "Returns:\n"
          "    A clone of the packets.");

  nb::class_<VideoPackets>(
      m,
      "VideoPackets",
      "Packets object containing video frames.\n\n"
      "See :doc:`../io/packets_frames_concepts` for information about the Packets base concept.",
      // Weak-referenceable so the memory arena can use a restored (view)
      // packets object as the lifetime anchor for its shared-memory segment.
      nb::is_weak_referenceable())
      .def(
          "__getstate__",
          [](const VideoPackets& self) {
            std::vector<uint8_t> bytes;
            {
              nb::gil_scoped_release g;
              bytes = serialize_packets(self);
            }
            return nb::bytes(
                reinterpret_cast<const char*>(bytes.data()), bytes.size());
          })
      .def_static(
          "deserialize",
          [](const nb::bytes& state) -> VideoPacketsPtr {
            std::vector<uint8_t> data(
                state.c_str(), state.c_str() + state.size());
            nb::gil_scoped_release g;
            return deserialize_packets<MediaType::Video>(data);
          },
          nb::arg("data"),
          "Reconstruct packets from the bytes returned by ``__getstate__``.\n\n"
          "Args:\n"
          "    data: The serialized packets.\n\n"
          "Returns:\n"
          "    The reconstructed packets.\n\n"
          ".. versionadded:: 0.5.0")
      .def_static(
          "deserialize_view",
          [](const nb::memoryview& data) -> VideoPacketsPtr {
            auto sv = ::spdl::detail::memoryview_to_sv(data);
            const auto* p = reinterpret_cast<const uint8_t*>(sv.data());
            auto n = sv.size();
            nb::gil_scoped_release g;
            return deserialize_packets_view<MediaType::Video>(p, n);
          },
          nb::arg("data"),
          nb::keep_alive<0, 1>(),
          "Reconstruct packets as a zero-copy view into ``data``.\n\n"
          "The bytes are not copied: the packets point directly into ``data``,\n"
          "which is kept alive for their lifetime. ``data`` must come from\n"
          "``__getstate__`` and must not be modified while the packets (or\n"
          "non-clone references to them) are alive.\n\n"
          "Args:\n"
          "    data: A memoryview over the serialized packets.\n\n"
          "Returns:\n"
          "    The packets viewing ``data``.\n\n"
          ".. versionadded:: 0.5.0")
      .def(
          "get_timestamps",
          [](const VideoPackets& self, bool raw) -> std::vector<double> {
            return get_timestamps(self, raw);
          },
          nb::call_guard<nb::gil_scoped_release>(),
          nb::kw_only(),
          nb::arg("raw") = false,
          "Get the timestamp of packets.\n\n"
          "By default, the returned timestamps are sorted by display time,\n"
          "and if user specified a time window when demuxing, the timestamps\n"
          "outside of the window is discatded.\n\n"
          "Args:\n"
          "    raw: If ``True``, the order of timestamps correspond to the\n"
          "        order of packets, which is not necessarily ordered by\n"
          "        display time.\n"
          "        Also the user-specified window is not applied, so timestamps\n"
          "        for all the packets are returned.\n\n"
          "        This option is mainly for debugging.")
      // Note: this is a window timestamp specified by user.
      .def_prop_ro(
          "timestamp",
          [](const VideoPackets& self)
              -> std::optional<std::tuple<double, double>> {
            nb::gil_scoped_release __g;
            if (self.timestamp) {
              auto [s, e] = *self.timestamp;
              return std::make_tuple(to_double(s), to_double(e));
            }
            return std::nullopt;
          },
          "The window this packets covers, denoted by start and end time in second.\n\n"
          "This is the value specified by user when demuxing the stream.")
      .def_prop_ro(
          "pix_fmt",
          [](const VideoPackets& self) {
            return get_ref(self.codec).get_pix_fmt();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The name of the pixel format, such as ``\"yuv420p\"``.")
      .def_prop_ro(
          "width",
          [](const VideoPackets& self) {
            return get_ref(self.codec).get_width();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The width of video.")
      .def_prop_ro(
          "height",
          [](const VideoPackets& self) {
            return get_ref(self.codec).get_height();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The height of video.")
      .def_prop_ro(
          "frame_rate",
          [](const VideoPackets& self) {
            auto rate = get_ref(self.codec).get_frame_rate();
            return std::tuple<int, int>(rate.num, rate.den);
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The frame rate of the video in the form of ``(numerator, denominator)``.")
      .def_prop_ro(
          "codec",
          [](const VideoPackets& self) -> std::optional<VideoCodec> {
            if (self.codec) {
              return VideoCodec{*self.codec};
            }
            return std::nullopt;
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The codec.")
      .def(
          "__len__",
          [](const VideoPackets& self) { return num_packets(self); },
          "Returns the number of packets.\n\n"
          ".. note::\n\n"
          "   Each packet typically contains one compressed frame, but it is not guaranteed.")
      .def(
          "__repr__",
          [](const VideoPackets& self) {
            std::vector<std::string> parts{
                fmt::format("src=\"{}:{}\"", self.src, self.stream_index)};
            if (auto ts = get_timestamps(self); !ts.empty()) {
              parts.push_back(fmt::format("num_packets={}", num_packets(self)));
              parts.push_back(
                  fmt::format(
                      "pts=[{:.3f}, {:.3f}]", ts[0], ts[ts.size() - 1]));
            }
            if (self.timestamp) {
              parts.push_back(get_ts(*self.timestamp));
            }
            if (self.codec) {
              parts.push_back(get_summary(*self.codec));
            }
            return fmt::format("VideoPackets<{}>", fmt::join(parts, ", "));
          })
      .def(
          "clone",
          [](const VideoPackets& self) -> VideoPacketsPtr {
            return std::make_unique<VideoPackets>(self);
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "Clone the packets, so that data can be decoded multiple times.\n\n"
          "Returns:\n"
          "    A clone of the packets.");

  nb::class_<ImagePackets>(
      m,
      "ImagePackets",
      "Packets object contain an image frame.\n\n"
      "See :doc:`../io/packets_frames_concepts` for information about the Packets base concept.",
      // Weak-referenceable so the memory arena can use a restored (view)
      // packets object as the lifetime anchor for its shared-memory segment.
      nb::is_weak_referenceable())
      .def(
          "__getstate__",
          [](const ImagePackets& self) {
            std::vector<uint8_t> bytes;
            {
              nb::gil_scoped_release g;
              bytes = serialize_packets(self);
            }
            return nb::bytes(
                reinterpret_cast<const char*>(bytes.data()), bytes.size());
          })
      .def_static(
          "deserialize",
          [](const nb::bytes& state) -> ImagePacketsPtr {
            std::vector<uint8_t> data(
                state.c_str(), state.c_str() + state.size());
            nb::gil_scoped_release g;
            return deserialize_packets<MediaType::Image>(data);
          },
          nb::arg("data"),
          "Reconstruct packets from the bytes returned by ``__getstate__``.\n\n"
          "Args:\n"
          "    data: The serialized packets.\n\n"
          "Returns:\n"
          "    The reconstructed packets.\n\n"
          ".. versionadded:: 0.5.0")
      .def_static(
          "deserialize_view",
          [](const nb::memoryview& data) -> ImagePacketsPtr {
            auto sv = ::spdl::detail::memoryview_to_sv(data);
            const auto* p = reinterpret_cast<const uint8_t*>(sv.data());
            auto n = sv.size();
            nb::gil_scoped_release g;
            return deserialize_packets_view<MediaType::Image>(p, n);
          },
          nb::arg("data"),
          nb::keep_alive<0, 1>(),
          "Reconstruct packets as a zero-copy view into ``data``.\n\n"
          "The bytes are not copied: the packets point directly into ``data``,\n"
          "which is kept alive for their lifetime. ``data`` must come from\n"
          "``__getstate__`` and must not be modified while the packets (or\n"
          "non-clone references to them) are alive.\n\n"
          "Args:\n"
          "    data: A memoryview over the serialized packets.\n\n"
          "Returns:\n"
          "    The packets viewing ``data``.\n\n"
          ".. versionadded:: 0.5.0")
      .def_prop_ro(
          "pix_fmt",
          [](const ImagePackets& self) {
            return get_ref(self.codec).get_pix_fmt();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The name of the pixel format, such as ``\"yuv420p\"``.")
      .def_prop_ro(
          "width",
          [](const ImagePackets& self) {
            return get_ref(self.codec).get_width();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The width of image.")
      .def_prop_ro(
          "height",
          [](const ImagePackets& self) {
            return get_ref(self.codec).get_height();
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The height of image.")
      .def_prop_ro(
          "codec",
          [](const ImagePackets& self) -> std::optional<ImageCodec> {
            if (self.codec) {
              return ImageCodec{*self.codec};
            }
            return std::nullopt;
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "The codec.")
      .def(
          "__repr__",
          [](const ImagePackets& self) {
            return fmt::format(
                "ImagePackets<src=\"{}\", {}>",
                self.src,
                get_summary(*self.codec));
          })
      .def(
          "clone",
          [](const ImagePackets& self) -> ImagePacketsPtr {
            return std::make_unique<ImagePackets>(self);
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "Clone the packets, so that data can be decoded multiple times.\n\n"
          "Returns:\n"
          "    A clone of the packets.");
}
} // namespace spdl::core::ext
