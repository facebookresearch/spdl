/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_ffmpeg_extensions.h"

#include <libspdl/core/rational_utils.h>
#include <libspdl/ffmpeg/bsf.h>
#include <libspdl/ffmpeg/chunk_decoder.h>
#include <libspdl/ffmpeg/conversion.h>
#include <libspdl/ffmpeg/decoder.h>
#include <libspdl/ffmpeg/demuxing.h>
#include <libspdl/ffmpeg/filter_graph.h>
#include <libspdl/ffmpeg/packet_utils.h>

#include "libspdl/core/detail/format.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include "memoryview_utils.h"
#include "spdl/io/lib/fused/external.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace nb = nanobind;

namespace spdl::core {
namespace {

// An attribute of `FramesMetadata` (e.g. `pts`), read from the Python object
// when it is returned, so that it is the same value as without fusion (type,
// order, read-only-ness and caching).
struct FramesMetadataAttr {
  FramesMetadataPtr metadata;
  std::string name;
};

// Metadata produced by queries. Converted to Python objects after execution.
using Meta = std::variant<
    std::monostate,
    bool,
    int64_t,
    double,
    std::string,
    std::vector<int64_t>,
    std::vector<double>,
    std::tuple<int64_t, int64_t>,
    std::tuple<double, double>,
    FramesMetadataPtr,
    FramesMetadataAttr>;

// A value held by a register of the fused program.
// Sources are borrowed from Python for the duration of `FusedPlan::run`.
using Value = std::variant<
    std::monostate,
    std::string,
    std::string_view,
    DemuxerPtr,
    AudioPacketsPtr,
    VideoPacketsPtr,
    ImagePacketsPtr,
    AudioFramesPtr,
    VideoFramesPtr,
    ImageFramesPtr,
    AudioCodec,
    VideoCodec,
    ImageCodec,
    CPUBufferPtr,
    // A destination input: the storage of a conversion, passed on each call.
    std::shared_ptr<CPUStorage>,
    fused::ExternalValuePtr,
    Meta>;

using Registers = std::vector<Value>;

using PyWindow =
    std::tuple<std::tuple<int64_t, int64_t>, std::tuple<int64_t, int64_t>>;

// Python slice. `std::nullopt` stands for `None`.
using PySlice = std::tuple<
    std::optional<int64_t>,
    std::optional<int64_t>,
    std::optional<int64_t>>;

using SliceKey = std::variant<int64_t, PySlice, std::vector<int64_t>>;

struct OpenOp {
  int src;
  int out;
  std::optional<DemuxConfig> demux_config;
  std::optional<std::string> name;
  // Open with `make_demuxer_for_sampling` (see `DemuxOp::for_sampling`).
  bool for_sampling = false;
};

struct DemuxOp {
  MediaType media;
  int src;
  int out;
  std::optional<TimeWindow> window;
  std::optional<std::string> bsf;
  // Demux with `Demuxer::demux_video_for_sampling`: the packets have no
  // payloads when the container allows, and only sample decoding reads them.
  // `sample_decode_video` of a source records it.
  bool for_sampling = false;
};

struct DropOp {
  std::vector<int> regs;
};

struct BSFOp {
  MediaType media;
  int src;
  int out;
  std::string bsf;
};

struct DecodeOp {
  MediaType media;
  int src;
  int out;
  // The filter body between the buffer source and the sink.
  // The source part depends on the codec, so it is attached at run time.
  std::optional<std::string> filter_desc;
  std::optional<DecodeConfig> decode_config;
  int num_frames;
  // Output the buffer of the frames, as `ConvertOp` does (video only).
  bool to_buffer = false;
  // The storage of the buffer (`to_buffer`), or the register of a
  // destination input that holds it.
  std::shared_ptr<CPUStorage> storage;
  std::optional<int> dest;
};

// `sample_decode_video`: one output per selected frame. The selection is
// resolved when the packets are known (see `spdl.io._sampling`).
struct SampleDecodeOp {
  int src;
  std::vector<int> outs;
  SamplingSpec spec;
  std::optional<std::string> filter_desc;
  std::optional<DecodeConfig> decode_config;
  bool optimized;
  // Output the buffer of the frames, as `ConvertOp` of the frames does (batch
  // conversion): `outs` is the buffer, of `num_frames` frames.
  bool to_buffer = false;
  size_t num_frames = 0;
  // The storage of the buffer (`to_buffer`), or the register of a
  // destination input that holds it.
  std::shared_ptr<CPUStorage> storage;
  std::optional<int> dest;
  // Output all the selected frames as one `VideoFrames` in `outs`, or with
  // `to_buffer`, one buffer of any number of frames. For a selection whose
  // number of frames is known only from the packets (`AllFrames`).
  bool as_video = false;
};

struct ConvertOp {
  MediaType media;
  std::vector<int> srcs;
  int out;
  bool batch;
  // The storage of the buffer, or the register of a destination input that
  // holds it.
  std::shared_ptr<CPUStorage> storage;
  std::optional<int> dest;
  // One metadata entry per frame, as the conversion of a list of images
  // gives (`SampleDecodeOp::as_video`).
  bool per_frame_metadata = false;
};

struct ExternalOp {
  fused::ExternalOpPtr op;
  std::vector<int> srcs;
  int out;
};

struct CloneOp {
  int src;
  int out;
};

struct SliceOp {
  int src;
  int out;
  SliceKey key;
};

struct QueryOp {
  int src;
  int out;
  std::string name;
  bool raw;
};

using Op = std::variant<
    OpenOp,
    DemuxOp,
    DropOp,
    BSFOp,
    DecodeOp,
    SampleDecodeOp,
    ConvertOp,
    ExternalOp,
    CloneOp,
    SliceOp,
    QueryOp>;

MediaType parse_media(const std::string& media) {
  if (media == "audio") {
    return MediaType::Audio;
  }
  if (media == "video") {
    return MediaType::Video;
  }
  if (media == "image") {
    return MediaType::Image;
  }
  throw std::invalid_argument(
      core::detail::format("Unexpected media type: {}", media));
}

template <typename F>
auto dispatch(MediaType media, F&& f) {
  switch (media) {
    case MediaType::Audio:
      return f(std::integral_constant<MediaType, MediaType::Audio>{});
    case MediaType::Video:
      return f(std::integral_constant<MediaType, MediaType::Video>{});
    case MediaType::Image:
      return f(std::integral_constant<MediaType, MediaType::Image>{});
  }
  throw std::runtime_error("Unexpected media type.");
}

template <typename T>
T& get(Registers& regs, int i) {
  auto* v = std::get_if<T>(&regs.at(i));
  if (!v) {
    throw std::runtime_error(
        core::detail::format(
            "Register {} does not hold the expected value. "
            "(It was released already, or the program is malformed.)",
            i));
  }
  return *v;
}

template <typename T>
T take(Registers& regs, int i) {
  T ret = std::move(get<T>(regs, i));
  regs.at(i) = std::monostate{};
  return ret;
}

// The storage of an operation: its own, or the one of its destination input.
std::shared_ptr<CPUStorage> get_storage(
    Registers& regs,
    const std::shared_ptr<CPUStorage>& storage,
    const std::optional<int>& dest) {
  return dest ? get<std::shared_ptr<CPUStorage>>(regs, *dest) : storage;
}

////////////////////////////////////////////////////////////////////////////////
// Demux
////////////////////////////////////////////////////////////////////////////////
DemuxerPtr open_source(const Value& src, const OpenOp& op) {
  if (const auto* path = std::get_if<std::string>(&src)) {
    return op.for_sampling
        ? make_demuxer_for_sampling(*path, op.demux_config, op.name)
        : make_demuxer(*path, nullptr, op.demux_config, op.name);
  }
  if (const auto* data = std::get_if<std::string_view>(&src)) {
    return op.for_sampling
        ? make_demuxer_for_sampling(*data, op.demux_config, op.name)
        : make_demuxer(*data, op.demux_config, op.name);
  }
  throw std::runtime_error("Demuxer input is not a source.");
}

void execute(Registers& regs, const OpenOp& op) {
  regs.at(op.out) = open_source(regs.at(op.src), op);
}

void execute(Registers& regs, const DemuxOp& op) {
  auto& demuxer = get<DemuxerPtr>(regs, op.src);
  if (op.for_sampling) {
    regs.at(op.out) = demuxer->demux_video_for_sampling();
    return;
  }
  regs.at(op.out) = dispatch(op.media, [&](auto media) -> Value {
    return demuxer->demux_window<media.value>(op.window, op.bsf);
  });
}

void execute(Registers& regs, const DropOp& op) {
  for (const int i : op.regs) {
    regs.at(i) = std::monostate{};
  }
}

void execute(Registers& regs, const BSFOp& op) {
  regs.at(op.out) = dispatch(op.media, [&](auto media) -> Value {
    auto packets = take<PacketsPtr<media.value>>(regs, op.src);
    if (!packets->codec) {
      throw std::runtime_error("The packets do not have codec.");
    }
    BSF<media.value> bsf{*packets->codec, op.bsf};
    auto ret = bsf.filter(std::move(packets), true);
    if (!ret) {
      throw std::runtime_error("Bit stream filtering produced no packets.");
    }
    return std::move(*ret);
  });
}

////////////////////////////////////////////////////////////////////////////////
// Decode
////////////////////////////////////////////////////////////////////////////////
template <MediaType media>
std::string get_source_desc(const Codec<media>& codec) {
  const auto tb = codec.get_time_base();
  if constexpr (media == MediaType::Audio) {
    return core::detail::format(
        "abuffer=time_base={}/{}:sample_rate={}:sample_fmt={}:channel_layout={}",
        tb.num,
        tb.den,
        codec.get_sample_rate(),
        codec.get_sample_fmt(),
        codec.get_channel_layout());
  } else {
    const auto sar = codec.get_sample_aspect_ratio();
    return core::detail::format(
        "buffer=video_size={}x{}:pix_fmt={}:time_base={}/{}:pixel_aspect={}/{}{}",
        codec.get_width(),
        codec.get_height(),
        codec.get_pix_fmt(),
        tb.num,
        tb.den,
        sar.num,
        sar.den,
        get_buffer_color_options(codec));
  }
}

template <MediaType media>
std::optional<std::string> get_filter_graph(
    const Codec<media>& codec,
    const std::optional<std::string>& body) {
  if (!body) {
    return std::nullopt;
  }
  constexpr auto sink =
      media == MediaType::Audio ? "abuffersink" : "buffersink";
  return core::detail::format("{},{},{}", get_source_desc(codec), *body, sink);
}

template <MediaType media>
FramesPtr<media> decode(
    PacketsPtr<media> packets,
    const std::optional<DecodeConfig>& decode_config,
    const std::optional<std::string>& filter_desc,
    int num_frames) {
  if (!packets->codec) {
    throw std::runtime_error("Packets does not have codec info.");
  }
  Decoder<media> decoder{
      *packets->codec,
      decode_config,
      get_filter_graph(*packets->codec, filter_desc)};
  return decoder.decode_packets(std::move(packets), num_frames);
}

void execute(Registers& regs, const DecodeOp& op) {
  if (op.to_buffer) {
    regs.at(op.out) = dispatch(op.media, [&](auto media) -> Value {
      if constexpr (media.value == MediaType::Image) {
        throw std::invalid_argument("Images cannot be decoded to a buffer.");
      } else {
        auto packets = take<PacketsPtr<media.value>>(regs, op.src);
        if (!packets->codec) {
          throw std::runtime_error("Packets does not have codec info.");
        }
        Decoder<media.value> decoder{
            *packets->codec,
            op.decode_config,
            get_filter_graph(*packets->codec, op.filter_desc)};
        return decoder.decode_packets_to_buffer(
            std::move(packets),
            op.num_frames,
            get_storage(regs, op.storage, op.dest));
      }
    });
    return;
  }
  regs.at(op.out) = dispatch(op.media, [&](auto media) -> Value {
    return decode<media.value>(
        take<PacketsPtr<media.value>>(regs, op.src),
        op.decode_config,
        op.filter_desc,
        op.num_frames);
  });
}

// Mirrors `spdl.io._composite.sample_decode_video`.
// One metadata entry per frame, as `convert_frames` of the frames one by one
// gives.
void split_metadata(CPUBuffer& buffer) {
  const auto metadata = buffer.metadata.at(0);
  buffer.metadata.clear();
  for (const auto pts : metadata->pts) {
    buffer.metadata.push_back(
        std::make_shared<FramesMetadata>(FramesMetadata{
            .pts = {pts},
            .time_base = metadata->time_base,
            .tags = metadata->tags}));
  }
  buffer.batch_metadata = true;
}

void check_num_frames(size_t expected, size_t num_frames) {
  if (num_frames != expected) {
    throw std::runtime_error(
        core::detail::format(
            "Expected {} frames but decoded {}.", expected, num_frames));
  }
}

void execute(Registers& regs, const SampleDecodeOp& op) {
  const auto& packets = get<VideoPacketsPtr>(regs, op.src);
  if (!packets->codec) {
    throw std::runtime_error("Packets does not have codec info.");
  }
  if (op.to_buffer) {
    auto buffer = decode_frames_at_to_buffer(
        packets,
        resolve_sampling(*packets, op.spec),
        op.decode_config,
        get_filter_graph(*packets->codec, op.filter_desc),
        op.optimized,
        op.optimized,
        get_storage(regs, op.storage, op.dest));
    if (!op.as_video) {
      check_num_frames(op.num_frames, buffer->shape.at(0));
    }
    split_metadata(*buffer);
    regs.at(op.outs.at(0)) = std::move(buffer);
    return;
  }
  auto frames = decode_frames_at(
      packets,
      resolve_sampling(*packets, op.spec),
      op.decode_config,
      get_filter_graph(*packets->codec, op.filter_desc),
      op.optimized,
      op.optimized);
  if (op.as_video) {
    regs.at(op.outs.at(0)) = std::move(frames);
    return;
  }
  check_num_frames(op.outs.size(), frames->get_num_frames());
  for (size_t i = 0; i < op.outs.size(); ++i) {
    regs.at(op.outs[i]) = frames->slice(static_cast<int64_t>(i));
  }
}

////////////////////////////////////////////////////////////////////////////////
// Convert
////////////////////////////////////////////////////////////////////////////////
template <MediaType media>
CPUBufferPtr convert(Registers& regs, const ConvertOp& op) {
  std::vector<const Frames<media>*> refs;
  refs.reserve(op.srcs.size());
  for (const int src : op.srcs) {
    refs.push_back(get<FramesPtr<media>>(regs, src).get());
  }
  auto storage = get_storage(regs, op.storage, op.dest);
  if (!op.batch) {
    return convert_frames<media>(refs.at(0), std::move(storage));
  }
  return convert_frames<media>(refs, std::move(storage));
}

void execute(Registers& regs, const ConvertOp& op) {
  auto buffer = dispatch(
      op.media, [&](auto media) { return convert<media.value>(regs, op); });
  if (op.per_frame_metadata) {
    split_metadata(*buffer);
  }
  regs.at(op.out) = std::move(buffer);
}

////////////////////////////////////////////////////////////////////////////////
// External operations
////////////////////////////////////////////////////////////////////////////////
fused::ExternalInput external_input(Value& value) {
  return std::visit(
      [](auto& v) -> fused::ExternalInput {
        using T = std::decay_t<decltype(v)>;
        if constexpr (
            std::is_same_v<T, CPUBufferPtr> ||
            std::is_same_v<T, VideoPacketsPtr> ||
            std::is_same_v<T, ImagePacketsPtr> ||
            std::is_same_v<T, fused::ExternalValuePtr>) {
          if (!v) {
            throw std::runtime_error("External operation input was consumed.");
          }
          return &v;
        } else {
          throw std::runtime_error("Unsupported external operation input.");
        }
      },
      value);
}

// Apply the bit stream filter that the operation requests for packets.
void apply_packets_bsf(Value& value, const fused::ExternalOp& op) {
  std::visit(
      [&](auto& packets) {
        using T = std::decay_t<decltype(packets)>;
        if constexpr (
            std::is_same_v<T, VideoPacketsPtr> ||
            std::is_same_v<T, ImagePacketsPtr>) {
          if (!packets || !packets->codec) {
            return;
          }
          const auto& codec = *packets->codec;
          if (auto name = op.get_packets_bsf(codec.get_name())) {
            BSF bsf{codec, *name};
            auto ret = bsf.filter(std::move(packets), true);
            if (!ret) {
              throw std::runtime_error(
                  "Bit stream filtering produced no packets.");
            }
            packets = std::move(*ret);
          }
        }
      },
      value);
}

void execute(Registers& regs, const ExternalOp& op) {
  std::vector<fused::ExternalInput> inputs;
  inputs.reserve(op.srcs.size());
  for (const int src : op.srcs) {
    apply_packets_bsf(regs.at(src), *op.op);
    inputs.push_back(external_input(regs.at(src)));
  }
  auto value = op.op->run(inputs);
  if (!value) {
    throw std::runtime_error("External operation returned no value.");
  }
  regs.at(op.out) = std::move(value);
}

////////////////////////////////////////////////////////////////////////////////
// Clone / slice
////////////////////////////////////////////////////////////////////////////////
void execute(Registers& regs, const CloneOp& op) {
  regs.at(op.out) = std::visit(
      [](const auto& v) -> Value {
        using T = std::decay_t<decltype(v)>;
        if constexpr (
            std::is_same_v<T, AudioPacketsPtr> ||
            std::is_same_v<T, VideoPacketsPtr> ||
            std::is_same_v<T, ImagePacketsPtr>) {
          return std::make_unique<typename T::element_type>(*v);
        } else if constexpr (
            std::is_same_v<T, AudioFramesPtr> ||
            std::is_same_v<T, VideoFramesPtr> ||
            std::is_same_v<T, ImageFramesPtr>) {
          return v->clone();
        } else {
          throw std::runtime_error("Only packets and frames can be cloned.");
        }
      },
      regs.at(op.src));
}

// Mirrors `PySlice_Unpack` followed by `PySlice_AdjustIndices`.
// The results fit in `int`: start and stop are adjusted to [-1, len], and
// a step larger than `len` in magnitude selects the same frames as `len`.
std::tuple<int, int, int> adjust_slice(const PySlice& s, int64_t len) {
  const int64_t requested_step = std::get<2>(s).value_or(1);
  if (requested_step == 0) {
    throw std::invalid_argument("slice step cannot be zero");
  }
  const int64_t max_step = std::max<int64_t>(len, 1);
  const int64_t step = std::clamp(requested_step, -max_step, max_step);
  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  constexpr auto kMin = std::numeric_limits<int64_t>::min();
  int64_t start = std::get<0>(s).value_or(step < 0 ? kMax : 0);
  int64_t stop = std::get<1>(s).value_or(step < 0 ? kMin : kMax);
  auto adjust = [&](int64_t& v) {
    if (v < 0) {
      v += len;
      if (v < 0) {
        v = step < 0 ? -1 : 0;
      }
    } else if (v >= len) {
      v = step < 0 ? len - 1 : len;
    }
  };
  adjust(start);
  adjust(stop);
  return {
      static_cast<int>(start), static_cast<int>(stop), static_cast<int>(step)};
}

void execute(Registers& regs, const SliceOp& op) {
  const auto& frames = get<VideoFramesPtr>(regs, op.src);
  regs.at(op.out) = std::visit(
      [&](const auto& key) -> Value {
        using T = std::decay_t<decltype(key)>;
        if constexpr (std::is_same_v<T, PySlice>) {
          auto [start, stop, step] =
              adjust_slice(key, frames->get_num_frames());
          return frames->slice(start, stop, step);
        } else {
          return frames->slice(key);
        }
      },
      op.key);
}

////////////////////////////////////////////////////////////////////////////////
// Query
////////////////////////////////////////////////////////////////////////////////
[[noreturn]] void unsupported_query(std::string_view type, const QueryOp& op) {
  throw std::invalid_argument(
      core::detail::format("`{}` does not support query `{}`.", type, op.name));
}

std::tuple<int64_t, int64_t> to_tuple(const Rational& r) {
  return {r.num, r.den};
}

template <MediaType media>
Value query_codec(const Codec<media>& c, const QueryOp& op) {
  const auto& n = op.name;
  if (n == "name") {
    return Meta{c.get_name()};
  }
  if (n == "time_base") {
    return Meta{to_tuple(c.get_time_base())};
  }
  if constexpr (media == MediaType::Audio) {
    if (n == "sample_rate") {
      return Meta{int64_t{c.get_sample_rate()}};
    }
    if (n == "num_channels") {
      return Meta{int64_t{c.get_num_channels()}};
    }
    if (n == "sample_fmt") {
      return Meta{c.get_sample_fmt()};
    }
    if (n == "channel_layout") {
      return Meta{c.get_channel_layout()};
    }
  } else {
    if (n == "width") {
      return Meta{int64_t{c.get_width()}};
    }
    if (n == "height") {
      return Meta{int64_t{c.get_height()}};
    }
    if (n == "pix_fmt") {
      return Meta{c.get_pix_fmt()};
    }
    if (n == "sample_aspect_ratio") {
      return Meta{to_tuple(c.get_sample_aspect_ratio())};
    }
    if constexpr (media == MediaType::Video) {
      if (n == "frame_rate") {
        return Meta{to_tuple(c.get_frame_rate())};
      }
    }
  }
  unsupported_query("Codec", op);
}

template <MediaType media>
const Codec<media>& get_codec(const Packets<media>& p) {
  if (!p.codec) {
    throw std::runtime_error("Packet does not have codec info.");
  }
  return *p.codec;
}

template <MediaType media>
Value query_packets(const Packets<media>& p, const QueryOp& op) {
  const auto& n = op.name;
  if (n == "codec") {
    if (!p.codec) {
      return Meta{};
    }
    return Value{std::in_place_type<Codec<media>>, *p.codec};
  }
  if constexpr (media != MediaType::Image) {
    if (n == "timestamp") {
      if (!p.timestamp) {
        return Meta{};
      }
      auto [s, e] = *p.timestamp;
      return Meta{std::tuple<double, double>{to_double(s), to_double(e)}};
    }
  }
  if constexpr (media == MediaType::Audio) {
    if (n == "sample_rate") {
      return Meta{int64_t{get_codec(p).get_sample_rate()}};
    }
    if (n == "num_channels") {
      return Meta{int64_t{get_codec(p).get_num_channels()}};
    }
  } else {
    if (n == "width") {
      return Meta{int64_t{get_codec(p).get_width()}};
    }
    if (n == "height") {
      return Meta{int64_t{get_codec(p).get_height()}};
    }
    if (n == "pix_fmt") {
      return Meta{get_codec(p).get_pix_fmt()};
    }
  }
  if constexpr (media != MediaType::Image) {
    if (n == "__len__") {
      return Meta{static_cast<int64_t>(get_timestamps(p).size())};
    }
  }
  if constexpr (media == MediaType::Video) {
    if (n == "frame_rate") {
      return Meta{to_tuple(get_codec(p).get_frame_rate())};
    }
    if (n == "get_timestamps") {
      return Meta{get_timestamps(p, op.raw)};
    }
  }
  unsupported_query("Packets", op);
}

template <MediaType media>
Value query_frames(const Frames<media>& f, const QueryOp& op) {
  const auto& n = op.name;
  if constexpr (media != MediaType::Image) {
    if (n == "__len__") {
      return Meta{int64_t{f.get_num_frames()}};
    }
  }
  if constexpr (media == MediaType::Audio) {
    if (n == "num_frames") {
      return Meta{int64_t{f.get_num_frames()}};
    }
    if (n == "sample_rate") {
      return Meta{int64_t{f.get_sample_rate()}};
    }
    if (n == "num_channels") {
      return Meta{int64_t{f.get_num_channels()}};
    }
    if (n == "sample_fmt") {
      return Meta{std::string{f.get_media_format_name()}};
    }
  } else {
    if (n == "num_planes") {
      return Meta{int64_t{f.get_num_planes()}};
    }
    if (n == "width") {
      return Meta{int64_t{f.get_width()}};
    }
    if (n == "height") {
      return Meta{int64_t{f.get_height()}};
    }
    if (n == "pix_fmt") {
      return Meta{std::string{f.get_media_format_name()}};
    }
    if (n == "metadata") {
      return Meta{f.get_frames_metadata()};
    }
  }
  if constexpr (media == MediaType::Video) {
    const int num = f.get_num_frames();
    if (n == "num_frames") {
      return Meta{int64_t{num}};
    }
    if (n == "time_base") {
      return Meta{to_tuple(f.get_time_base())};
    }
    if (n == "get_pts") {
      std::vector<int64_t> ret;
      ret.reserve(num);
      for (int i = 0; i < num; ++i) {
        ret.push_back(f.get_pts(i));
      }
      return Meta{std::move(ret)};
    }
    if (n == "get_timestamps") {
      std::vector<double> ret;
      ret.reserve(num);
      for (int i = 0; i < num; ++i) {
        ret.push_back(f.get_timestamp(i));
      }
      return Meta{std::move(ret)};
    }
  }
  if constexpr (media == MediaType::Image) {
    if (n == "pts") {
      return Meta{f.get_timestamp()};
    }
  }
  unsupported_query("Frames", op);
}

Value query_demuxer(const Demuxer& d, const QueryOp& op) {
  const auto& n = op.name;
  if (n == "has_audio") {
    return Meta{d.has_audio()};
  }
  if (n == "audio_stream_index") {
    return Meta{int64_t{d.get_default_stream_index<MediaType::Audio>()}};
  }
  if (n == "video_stream_index") {
    return Meta{int64_t{d.get_default_stream_index<MediaType::Video>()}};
  }
  if (n == "audio_codec") {
    return d.get_default_codec<MediaType::Audio>();
  }
  if (n == "video_codec") {
    return d.get_default_codec<MediaType::Video>();
  }
  if (n == "image_codec") {
    return d.get_default_codec<MediaType::Image>();
  }
  unsupported_query("Demuxer", op);
}

Value query_frames_metadata(const FramesMetadataPtr& m, const QueryOp& op) {
  const auto& n = op.name;
  if (n == "pts" || n == "timestamps" || n == "time_base" || n == "tags") {
    return Meta{FramesMetadataAttr{m, n}};
  }
  unsupported_query("FramesMetadata", op);
}

Value query_meta(const Meta& meta, const QueryOp& op) {
  if (const auto* m = std::get_if<FramesMetadataPtr>(&meta); m && *m) {
    return query_frames_metadata(*m, op);
  }
  unsupported_query("The value", op);
}

void execute(Registers& regs, const QueryOp& op) {
  regs.at(op.out) = std::visit(
      [&](const auto& v) -> Value {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, DemuxerPtr>) {
          return query_demuxer(*v, op);
        } else if constexpr (
            std::is_same_v<T, AudioPacketsPtr> ||
            std::is_same_v<T, VideoPacketsPtr> ||
            std::is_same_v<T, ImagePacketsPtr>) {
          return query_packets(*v, op);
        } else if constexpr (
            std::is_same_v<T, AudioFramesPtr> ||
            std::is_same_v<T, VideoFramesPtr> ||
            std::is_same_v<T, ImageFramesPtr>) {
          return query_frames(*v, op);
        } else if constexpr (
            std::is_same_v<T, AudioCodec> || std::is_same_v<T, VideoCodec> ||
            std::is_same_v<T, ImageCodec>) {
          return query_codec(v, op);
        } else if constexpr (std::is_same_v<T, Meta>) {
          return query_meta(v, op);
        } else {
          unsupported_query("The value", op);
        }
      },
      regs.at(op.src));
}

////////////////////////////////////////////////////////////////////////////////
// Python conversion
////////////////////////////////////////////////////////////////////////////////
Value to_source(nb::handle obj) {
  if (nb::isinstance<nb::str>(obj)) {
    return nb::cast<std::string>(obj);
  }
  if (PyMemoryView_Check(obj.ptr())) {
    return ::spdl::detail::memoryview_to_sv(nb::borrow<nb::memoryview>(obj));
  }
  if (nb::isinstance<CPUStorage>(obj)) {
    return nb::cast<std::shared_ptr<CPUStorage>>(obj);
  }
  throw nb::type_error(
      "Fused function inputs must be `str`, `memoryview` or `CPUStorage`.");
}

nb::object to_python(Meta&& meta) {
  return std::visit(
      [](auto&& v) -> nb::object {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return nb::none();
        } else if constexpr (std::is_same_v<T, FramesMetadataAttr>) {
          return nb::getattr(nb::cast(v.metadata), v.name.c_str());
        } else {
          return nb::cast(std::move(v));
        }
      },
      std::move(meta));
}

nb::object to_python(Value&& value) {
  return std::visit(
      [](auto&& v) -> nb::object {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, Meta>) {
          return to_python(std::move(v));
        } else if constexpr (std::is_same_v<T, fused::ExternalValuePtr>) {
          if (!v) {
            throw std::runtime_error("External value was released already.");
          }
          return v->to_python();
        } else if constexpr (
            std::is_same_v<T, std::monostate> ||
            std::is_same_v<T, std::string> ||
            std::is_same_v<T, std::string_view> ||
            std::is_same_v<T, DemuxerPtr>) {
          throw std::runtime_error("The value cannot be returned.");
        } else {
          return nb::cast(std::move(v));
        }
      },
      std::move(value));
}

// Convert a register to Python for an intermediate flush of a lazy run.
// Metadata and codecs are copied, so that they remain usable by later
// operations. Other values are moved.
nb::object export_value(Value& value) {
  if (const auto* meta = std::get_if<Meta>(&value)) {
    return to_python(Meta{*meta});
  }
  if (const auto* c = std::get_if<AudioCodec>(&value)) {
    return nb::cast(AudioCodec{*c});
  }
  if (const auto* c = std::get_if<VideoCodec>(&value)) {
    return nb::cast(VideoCodec{*c});
  }
  if (const auto* c = std::get_if<ImageCodec>(&value)) {
    return nb::cast(ImageCodec{*c});
  }
  auto ret = to_python(std::move(value));
  value = std::monostate{};
  return ret;
}

// Registers that persist across multiple plans, used when a fused function
// needs intermediate values in Python (lazy execution).
struct FusedState {
  Registers regs;

  FusedState() = default;
  FusedState(const FusedState&) = delete;
  FusedState& operator=(const FusedState&) = delete;
  FusedState(FusedState&&) = delete;
  FusedState& operator=(FusedState&&) = delete;
  ~FusedState() = default;

  void bind(const std::vector<int>& inputs, const nb::list& srcs) {
    if (inputs.size() != nb::len(srcs)) {
      throw std::invalid_argument("The number of inputs and sources differ.");
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (static_cast<size_t>(inputs[i]) >= regs.size()) {
        regs.resize(inputs[i] + 1);
      }
      regs.at(inputs[i]) = to_source(srcs[i]);
    }
  }

  // The values of the dead symbols are released in the native calls (see
  // `_LazyGraph`), so the remaining values are cheap to release. Releasing
  // them without releasing the GIL avoids waiting for the GIL once more.
  void close() {
    regs.clear();
  }

  size_t num_values() const {
    return std::count_if(regs.begin(), regs.end(), [](const Value& v) {
      return !std::holds_alternative<std::monostate>(v);
    });
  }
};

std::optional<TimeWindow> to_window(const std::optional<PyWindow>& window) {
  if (!window) {
    return std::nullopt;
  }
  return std::make_tuple(
      make_rational(std::get<0>(*window)), make_rational(std::get<1>(*window)));
}

////////////////////////////////////////////////////////////////////////////////
// Plan
////////////////////////////////////////////////////////////////////////////////

// A straight-line program of SPDL IO operations executed with one call
// from Python. Registers are allocated per call, so a plan can be run
// concurrently from multiple threads.
class FusedPlan {
  int num_registers_;
  std::vector<int> inputs_;
  std::vector<int> outputs_;
  std::vector<Op> ops_;

  void check(int i) const {
    if (i < 0 || i >= num_registers_) {
      throw std::out_of_range(core::detail::format("Invalid register: {}", i));
    }
  }

  void check(const std::vector<int>& regs) const {
    for (const int i : regs) {
      check(i);
    }
  }

  void check_storage(
      bool to_buffer,
      const std::shared_ptr<CPUStorage>& storage,
      const std::optional<int>& dest) const {
    if (dest) {
      check(*dest);
    }
    if ((storage || dest) && !to_buffer) {
      throw std::invalid_argument(
          "A storage is only for decoding to a buffer.");
    }
    if (storage && dest) {
      throw std::invalid_argument(
          "A storage and a destination input are exclusive.");
    }
  }

  void execute_ops(Registers& regs) const {
    for (const auto& op : ops_) {
      std::visit([&](const auto& o) { execute(regs, o); }, op);
    }
  }

  std::vector<Value> execute_all(Registers& regs) const {
    execute_ops(regs);
    std::vector<Value> ret;
    ret.reserve(outputs_.size());
    for (const int o : outputs_) {
      ret.push_back(std::move(regs.at(o)));
    }
    regs.clear();
    return ret;
  }

 public:
  FusedPlan(
      int num_registers,
      std::vector<int> inputs,
      std::vector<int> outputs)
      : num_registers_{num_registers},
        inputs_{std::move(inputs)},
        outputs_{std::move(outputs)} {
    check(inputs_);
    check(outputs_);
  }

  void add_open(
      int src,
      int out,
      const std::optional<DemuxConfig>& demux_config,
      const std::optional<std::string>& name,
      bool for_sampling) {
    check({src, out});
    ops_.emplace_back(
        OpenOp{
            .src = src,
            .out = out,
            .demux_config = demux_config,
            .name = name,
            .for_sampling = for_sampling});
  }

  void add_demux(
      const std::string& media,
      int src,
      int out,
      const std::optional<PyWindow>& window,
      const std::optional<std::string>& bsf,
      bool for_sampling) {
    check({src, out});
    const auto media_ = parse_media(media);
    if (for_sampling && (media_ != MediaType::Video || window || bsf)) {
      throw std::invalid_argument(
          "Demuxing for sampling is only for the whole video stream.");
    }
    ops_.emplace_back(
        DemuxOp{
            .media = media_,
            .src = src,
            .out = out,
            .window = to_window(window),
            .bsf = bsf,
            .for_sampling = for_sampling});
  }

  void add_drop(const std::vector<int>& regs) {
    check(regs);
    ops_.emplace_back(DropOp{.regs = regs});
  }

  void
  add_bsf(const std::string& media, int src, int out, const std::string& bsf) {
    check({src, out});
    ops_.emplace_back(
        BSFOp{.media = parse_media(media), .src = src, .out = out, .bsf = bsf});
  }

  void add_decode(
      const std::string& media,
      int src,
      int out,
      const std::optional<std::string>& filter_desc,
      const std::optional<DecodeConfig>& decode_config,
      int num_frames,
      bool to_buffer,
      std::shared_ptr<CPUStorage> storage,
      std::optional<int> dest) {
    check({src, out});
    const auto m = parse_media(media);
    if (to_buffer && m == MediaType::Image) {
      throw std::invalid_argument(
          "Only audio and video can be decoded to a buffer.");
    }
    check_storage(to_buffer, storage, dest);
    ops_.emplace_back(
        DecodeOp{
            .media = m,
            .src = src,
            .out = out,
            .filter_desc = filter_desc,
            .decode_config = decode_config,
            .num_frames = num_frames,
            .to_buffer = to_buffer,
            .storage = std::move(storage),
            .dest = dest});
  }

  void add_sample_decode(
      int src,
      const std::vector<int>& outs,
      const std::string& kind,
      const std::vector<int64_t>& indices,
      const std::vector<double>& timestamps,
      const std::optional<
          std::tuple<size_t, size_t, size_t, bool, std::optional<uint64_t>>>&
          clips,
      const std::optional<std::tuple<int, int>>& frame_rate,
      const std::string& frame_selection,
      std::optional<double> start,
      std::optional<double> end,
      const std::optional<std::string>& filter_desc,
      const std::optional<DecodeConfig>& decode_config,
      bool optimized,
      bool to_buffer,
      size_t num_frames,
      bool as_video,
      std::shared_ptr<CPUStorage> storage,
      std::optional<int> dest) {
    check(src);
    check(outs);
    if (outs.empty() || ((to_buffer || as_video) && outs.size() != 1) ||
        (to_buffer && !as_video && !num_frames)) {
      throw std::invalid_argument("Invalid outputs for sample decoding.");
    }
    check_storage(to_buffer, storage, dest);
    ops_.emplace_back(
        SampleDecodeOp{
            .src = src,
            .outs = outs,
            .spec = make_sampling_spec(
                kind,
                indices,
                timestamps,
                clips,
                frame_rate,
                frame_selection,
                start,
                end),
            .filter_desc = filter_desc,
            .decode_config = decode_config,
            .optimized = optimized,
            .to_buffer = to_buffer,
            .num_frames = num_frames,
            .storage = std::move(storage),
            .dest = dest,
            .as_video = as_video});
  }

  void add_convert(
      const std::string& media,
      const std::vector<int>& srcs,
      int out,
      bool batch,
      std::shared_ptr<CPUStorage> storage,
      std::optional<int> dest,
      bool per_frame_metadata) {
    if (srcs.empty() || (!batch && srcs.size() != 1)) {
      throw std::invalid_argument("Invalid number of inputs for conversion.");
    }
    if (per_frame_metadata &&
        (batch || parse_media(media) != MediaType::Video)) {
      throw std::invalid_argument(
          "Per-frame metadata is only for the conversion of one VideoFrames.");
    }
    check(srcs);
    check(out);
    check_storage(true, storage, dest);
    ops_.emplace_back(
        ConvertOp{
            .media = parse_media(media),
            .srcs = srcs,
            .out = out,
            .batch = batch,
            .storage = std::move(storage),
            .dest = dest,
            .per_frame_metadata = per_frame_metadata});
  }

  // `op` is a capsule, typed as `object` so that the stubs do not depend on
  // the Python version.
  void
  add_external(const nb::object& op, const std::vector<int>& srcs, int out) {
    if (!PyCapsule_CheckExact(op.ptr())) {
      throw nb::type_error("Expected a fused external operation capsule.");
    }
    check(srcs);
    check(out);
    if (srcs.empty() ||
        std::find(srcs.begin(), srcs.end(), out) != srcs.end()) {
      throw std::invalid_argument("Invalid external operation registers.");
    }
    ops_.emplace_back(
        ExternalOp{
            fused::from_capsule(nb::borrow<nb::capsule>(op)), srcs, out});
  }

  void add_clone(int src, int out) {
    check({src, out});
    ops_.emplace_back(CloneOp{.src = src, .out = out});
  }

  void add_slice(int src, int out, SliceKey key) {
    check({src, out});
    ops_.emplace_back(SliceOp{.src = src, .out = out, .key = std::move(key)});
  }

  void add_query(int src, int out, const std::string& name, bool raw) {
    check({src, out});
    ops_.emplace_back(
        QueryOp{.src = src, .out = out, .name = name, .raw = raw});
  }

  size_t num_ops() const {
    return ops_.size();
  }

  // Execute the plan on registers that persist across plans.
  // The caller must keep the sources bound to `state` alive.
  nb::list run_on(FusedState& state, const std::vector<int>& exports) const {
    if (state.regs.size() < static_cast<size_t>(num_registers_)) {
      state.regs.resize(num_registers_);
    }
    for (const int i : exports) {
      check(i);
    }
    {
      nb::gil_scoped_release __g;
      execute_ops(state.regs);
    }
    nb::list ret;
    for (const int i : exports) {
      ret.append(export_value(state.regs.at(i)));
    }
    return ret;
  }

  // The caller must keep `srcs` alive until this function returns.
  nb::list run(const nb::list& srcs) const {
    if (nb::len(srcs) != inputs_.size()) {
      throw nb::value_error(
          core::detail::format(
              "Expected {} sources. Found {}.", inputs_.size(), nb::len(srcs))
              .c_str());
    }
    Registers regs(num_registers_);
    for (size_t i = 0; i < inputs_.size(); ++i) {
      regs[inputs_[i]] = to_source(srcs[i]);
    }
    std::vector<Value> outputs;
    {
      nb::gil_scoped_release __g;
      outputs = execute_all(regs);
    }
    nb::list ret;
    for (auto& v : outputs) {
      ret.append(to_python(std::move(v)));
    }
    return ret;
  }
};

////////////////////////////////////////////////////////////////////////////////
// Streaming
////////////////////////////////////////////////////////////////////////////////

// Loads a stream chunk by chunk. Each `next` call demuxes and decodes as
// many packets as needed for one chunk, and converts the frames, in one
// native call. The chunks have `num_frames` frames, except the last one.
// The demuxer and the decoder are created in the first `next` call, so that
// creating the loader does not need a native call without the GIL.
template <MediaType media>
class StreamingLoader {
  // Keeps the source buffer alive while the demuxer reads it.
  nb::object src_;
  Value source_;
  size_t num_frames_;
  std::optional<DemuxConfig> demux_config_;
  std::optional<DecodeConfig> decode_config_;
  std::optional<std::string> filter_desc_;
  std::shared_ptr<CPUStorage> storage_;
  std::optional<std::string> name_;

  DemuxerPtr demuxer_;
  int index_ = -1;
  DecoderPtr<media> decoder_;
  // Generators reference the demuxer and the decoder, so they are declared
  // (and destroyed) after them.
  std::optional<AnyPacketsGenerator> packets_;
  std::optional<Generator<FramesPtr<media>>> decoding_;
  FramesPtr<media> pending_;
  // Video: the frames are written into the buffer of their chunk as they are
  // decoded (`VideoChunkDecoder`), instead of `decoder_` and `pending_`.
  std::unique_ptr<VideoChunkDecoder> chunks_;
  bool flushed_ = false;
  std::mutex mutex_;

  // Builds everything before assigning the members, so that a failure leaves
  // the loader uninitialized and the next call to `next()` tries again.
  void init() {
    auto demuxer = open_source(
        source_,
        OpenOp{
            .src = 0, .out = 0, .demux_config = demux_config_, .name = name_});
    const int index = demuxer->template get_default_stream_index<media>();
    const auto codec = demuxer->template get_default_codec<media>();
    std::unique_ptr<VideoChunkDecoder> chunks;
    std::unique_ptr<Decoder<media>> decoder;
    if constexpr (media == MediaType::Video) {
      chunks = std::make_unique<VideoChunkDecoder>(
          codec,
          decode_config_,
          get_filter_graph(codec, filter_desc_),
          num_frames_,
          storage_);
    } else {
      decoder = std::make_unique<Decoder<media>>(
          codec, decode_config_, get_filter_graph(codec, filter_desc_));
    }
    // A packet usually decodes to one frame.
    auto packets = demuxer->streaming_demux(
        {index}, chunks ? 1 : static_cast<int>(num_frames_), -1);
    auto pending = std::make_unique<Frames<media>>(
        reinterpret_cast<uintptr_t>(this), codec.get_time_base());

    demuxer_ = std::move(demuxer);
    index_ = index;
    decoder_ = std::move(decoder);
    chunks_ = std::move(chunks);
    packets_.emplace(std::move(packets));
    pending_ = std::move(pending);
  }

  // Decode the next chunk of packets into `pending_`.
  // Returns false when the stream is exhausted.
  bool decode_more() {
    if (decoding_ && *decoding_) {
      pending_->extend(std::move(*(*decoding_)()));
      return true;
    }
    decoding_.reset();
    if (flushed_) {
      return false;
    }
    while (*packets_) {
      auto chunk = (*packets_)();
      if (auto it = chunk.find(index_); it != chunk.end()) {
        decoding_.emplace(decoder_->streaming_decode_packets(
            std::move(std::get<PacketsPtr<media>>(it->second))));
        return true;
      }
    }
    flushed_ = true;
    decoding_.emplace(decoder_->flush());
    return true;
  }

 public:
  StreamingLoader(
      nb::object src,
      size_t num_frames,
      const std::optional<DemuxConfig>& demux_config,
      const std::optional<DecodeConfig>& decode_config,
      const std::optional<std::string>& filter_desc,
      std::shared_ptr<CPUStorage> storage,
      const std::optional<std::string>& name)
      : src_{std::move(src)},
        source_{to_source(src_)},
        num_frames_{num_frames},
        demux_config_{demux_config},
        decode_config_{decode_config},
        filter_desc_{filter_desc},
        storage_{std::move(storage)},
        name_{name} {
    if (num_frames < 1) {
      throw std::invalid_argument("`num_frames` must be positive.");
    }
  }

  StreamingLoader(const StreamingLoader&) = delete;
  StreamingLoader& operator=(const StreamingLoader&) = delete;
  StreamingLoader(StreamingLoader&&) = delete;
  StreamingLoader& operator=(StreamingLoader&&) = delete;
  ~StreamingLoader() = default;

  // The next chunk of `chunks_`, or nullptr at the end of the stream.
  CPUBufferPtr next_chunk() {
    while (true) {
      if (auto ret = chunks_->pop()) {
        return ret;
      }
      if (flushed_) {
        return nullptr;
      }
      bool added = false;
      while (!added && *packets_) {
        auto chunk = (*packets_)();
        if (auto it = chunk.find(index_); it != chunk.end()) {
          chunks_->add_packets(
              std::move(std::get<VideoPacketsPtr>(it->second)));
          added = true;
        }
      }
      if (!added) {
        flushed_ = true;
        chunks_->flush();
      }
    }
  }

  // Returns nullptr at the end of the stream. Called without the GIL.
  CPUBufferPtr next() {
    std::lock_guard lock{mutex_};
    if (!pending_) {
      init();
    }
    if (chunks_) {
      return next_chunk();
    }
    // `get_num_frames` counts samples for audio, so count `AVFrame`s.
    while (pending_->get_frames().size() < num_frames_) {
      if (!decode_more()) {
        break;
      }
    }
    if (pending_->get_frames().empty()) {
      return nullptr;
    }
    auto frames = pending_->take_front(num_frames_);
    return convert_frames<media>(frames.get(), storage_);
  }
};

template <MediaType media>
void register_streaming_loader(nb::module_& m, const char* name) {
  using Loader = StreamingLoader<media>;
  nb::class_<Loader>(m, name)
      .def(
          nb::init<
              nb::object,
              size_t,
              const std::optional<DemuxConfig>&,
              const std::optional<DecodeConfig>&,
              const std::optional<std::string>&,
              std::shared_ptr<CPUStorage>,
              const std::optional<std::string>&>(),
          nb::arg("src"),
          nb::arg("num_frames"),
          nb::kw_only(),
          nb::arg("demux_config") = nb::none(),
          nb::arg("decode_config") = nb::none(),
          nb::arg("filter_desc") = nb::none(),
          nb::arg("storage") = nb::none(),
          nb::arg("name") = nb::none())
      .def(
          "__iter__",
          [](Loader& self) -> Loader& { return self; },
          nb::rv_policy::reference)
      .def(
          "__next__",
          [](Loader& self) -> CPUBufferPtr {
            auto ret = self.next();
            if (!ret) {
              throw nb::stop_iteration();
            }
            return ret;
          },
          nb::call_guard<nb::gil_scoped_release>());
}

} // namespace

void register_fused(nb::module_& m) {
  register_streaming_loader<MediaType::Audio>(m, "StreamingAudioLoader");
  register_streaming_loader<MediaType::Video>(m, "StreamingVideoLoader");

  nb::class_<FusedState>(m, "FusedState")
      .def(nb::init<>())
      .def("bind", &FusedState::bind, nb::arg("inputs"), nb::arg("srcs"))
      .def("close", &FusedState::close)
      .def_prop_ro("num_values", &FusedState::num_values);

  nb::class_<FusedPlan>(m, "FusedPlan")
      .def(
          nb::init<int, std::vector<int>, std::vector<int>>(),
          nb::arg("num_registers"),
          nb::arg("inputs"),
          nb::arg("outputs"))
      .def(
          "add_open",
          &FusedPlan::add_open,
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("demux_config") = nb::none(),
          nb::arg("name") = nb::none(),
          nb::arg("for_sampling") = false)
      .def(
          "add_demux",
          &FusedPlan::add_demux,
          nb::arg("media"),
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("window") = nb::none(),
          nb::arg("bsf") = nb::none(),
          nb::arg("for_sampling") = false)
      .def("add_drop", &FusedPlan::add_drop, nb::arg("regs"))
      .def(
          "add_bsf",
          &FusedPlan::add_bsf,
          nb::arg("media"),
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("bsf"))
      .def(
          "add_decode",
          &FusedPlan::add_decode,
          nb::arg("media"),
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("filter_desc") = nb::none(),
          nb::arg("decode_config") = nb::none(),
          nb::arg("num_frames") = -1,
          nb::arg("to_buffer") = false,
          nb::arg("storage") = nullptr,
          nb::arg("dest") = nb::none())
      .def(
          "add_sample_decode",
          &FusedPlan::add_sample_decode,
          nb::arg("src"),
          nb::arg("outs"),
          nb::kw_only(),
          nb::arg("kind"),
          nb::arg("indices") = std::vector<int64_t>{},
          nb::arg("timestamps") = std::vector<double>{},
          nb::arg("clips") = nb::none(),
          nb::arg("frame_rate") = nb::none(),
          nb::arg("frame_selection") = "displayed",
          nb::arg("start") = nb::none(),
          nb::arg("end") = nb::none(),
          nb::arg("filter_desc") = nb::none(),
          nb::arg("decode_config") = nb::none(),
          nb::arg("optimized") = true,
          nb::arg("to_buffer") = false,
          nb::arg("num_frames") = 0,
          nb::arg("as_video") = false,
          nb::arg("storage") = nullptr,
          nb::arg("dest") = nb::none())
      .def(
          "add_convert",
          &FusedPlan::add_convert,
          nb::arg("media"),
          nb::arg("srcs"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("batch"),
          nb::arg("storage") = nullptr,
          nb::arg("dest") = nb::none(),
          nb::arg("per_frame_metadata") = false)
      .def(
          "add_external",
          &FusedPlan::add_external,
          nb::arg("op"),
          nb::arg("srcs"),
          nb::arg("out"))
      .def("add_clone", &FusedPlan::add_clone, nb::arg("src"), nb::arg("out"))
      .def(
          "add_slice_index",
          [](FusedPlan& self, int src, int out, int64_t index) {
            self.add_slice(src, out, index);
          },
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("index"))
      .def(
          "add_slice_range",
          [](FusedPlan& self,
             int src,
             int out,
             std::optional<int64_t> start,
             std::optional<int64_t> stop,
             std::optional<int64_t> step) {
            self.add_slice(src, out, PySlice{start, stop, step});
          },
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("start").none(),
          nb::arg("stop").none(),
          nb::arg("step").none())
      .def(
          "add_slice_indices",
          [](FusedPlan& self, int src, int out, std::vector<int64_t> indices) {
            self.add_slice(src, out, std::move(indices));
          },
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("indices"))
      .def(
          "add_query",
          &FusedPlan::add_query,
          nb::arg("src"),
          nb::arg("out"),
          nb::kw_only(),
          nb::arg("name"),
          nb::arg("raw") = false)
      .def_prop_ro("num_ops", &FusedPlan::num_ops)
      .def_static(
          "window_to_timestamp",
          [](const PyWindow& window) {
            auto [start, end] = *to_window(window);
            return std::make_tuple(to_double(start), to_double(end));
          },
          nb::arg("window"),
          "The value of ``packets.timestamp`` for packets demuxed with ``window``.")
      .def_static(
          "filter_graph",
          &get_filter_graph<MediaType::Audio>,
          nb::arg("codec"),
          nb::arg("filter_desc").none(),
          "The filter graph that decoding builds for the codec and the filter body.")
      .def_static(
          "filter_graph",
          &get_filter_graph<MediaType::Video>,
          nb::arg("codec"),
          nb::arg("filter_desc").none())
      .def_static(
          "filter_graph",
          &get_filter_graph<MediaType::Image>,
          nb::arg("codec"),
          nb::arg("filter_desc").none())
      .def("run", &FusedPlan::run, nb::arg("srcs"))
      .def("run_on", &FusedPlan::run_on, nb::arg("state"), nb::arg("exports"));
}
} // namespace spdl::core
