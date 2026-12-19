/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/decoder.h>

#include <libspdl/core/rational_utils.h>
#include <libspdl/ffmpeg/conversion.h>
#include <libspdl/ffmpeg/packet_utils.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/conversion.h"
#include "libspdl/ffmpeg/detail/decoder.h"
#include "libspdl/ffmpeg/detail/direct_conversion.h"
#include "libspdl/ffmpeg/detail/filter_graph.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/rational.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

extern "C" {
#include <libavutil/cpu.h>
#include <libavutil/frame.h>
}

namespace spdl::core {
////////////////////////////////////////////////////////////////////////////////
// Decoder
////////////////////////////////////////////////////////////////////////////////
namespace {
template <MediaType media>
void check_payloads(const PacketsPtr<media>& packets) {
  if (packets && packets->payload_source) {
    throw std::invalid_argument(
        "The packets have no payloads: they were demuxed for sample "
        "decoding, which reads only the payloads it decodes. Demux the "
        "packets as usual to decode them.");
  }
}
} // namespace

template <MediaType media>
Decoder<media>::Decoder(
    const Codec<media>& codec,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc)
    : pImpl_(
          std::make_unique<detail::DecoderImpl<media>>(
              codec,
              cfg,
              filter_desc)) {}

template <MediaType media>
Decoder<media>::~Decoder() = default;

template <MediaType media>
void Decoder<media>::reset() {
  pImpl_->reset();
}

template <MediaType media>
void Decoder<media>::set_buffer_size(size_t size)
  requires VideoMedia<media>
{
  pImpl_->set_buffer_size(size);
}

template <MediaType media>
FramesPtr<media> Decoder<media>::decode_packets(
    PacketsPtr<media> packets,
    int num_frames) {
  check_payloads(packets);
  return pImpl_->decode_packets(std::move(packets), num_frames);
}

template <MediaType media>
FramesPtr<media> Decoder<media>::decode_packets(
    PacketsPtr<media> packets,
    const std::vector<int64_t>& frame_indices)
  requires VideoMedia<media>
{
  check_payloads(packets);
  return pImpl_->decode_packets(std::move(packets), frame_indices);
}

template <MediaType media>
void Decoder<media>::decode_packets(
    PacketsPtr<media> packets,
    const std::vector<int64_t>& frame_indices,
    const std::function<void(const AVFrame*)>& sink)
  requires VideoMedia<media>
{
  check_payloads(packets);
  pImpl_->decode_packets(std::move(packets), frame_indices, sink);
}

template <MediaType media>
CPUBufferPtr Decoder<media>::decode_packets_to_buffer(
    PacketsPtr<media> packets,
    int num_frames,
    std::shared_ptr<CPUStorage> storage)
  requires TemporalMedia<media>
{
  check_payloads(packets);
  return pImpl_->decode_packets_to_buffer(
      std::move(packets), num_frames, std::move(storage));
}

template <MediaType media>
Generator<FramesPtr<media>> Decoder<media>::streaming_decode_packets(
    PacketsPtr<media> packets)
  requires TemporalMedia<media>
{
  check_payloads(packets);
  return pImpl_->streaming_decode_packets(std::move(packets));
}

template <MediaType media>
Generator<FramesPtr<media>> Decoder<media>::flush()
  requires TemporalMedia<media>
{
  return pImpl_->flush();
}

template class Decoder<MediaType::Audio>;
template class Decoder<MediaType::Video>;
template class Decoder<MediaType::Image>;

////////////////////////////////////////////////////////////////////////////////
// Decoding the frames at indices
////////////////////////////////////////////////////////////////////////////////
namespace {
// FFmpeg's limit of automatic threads.
constexpr int kMaxAutoThreads = 16;

int get_num_threads(const std::optional<DecodeConfig>& cfg) {
  if (!cfg || !cfg->decoder_options) {
    return 1;
  }
  const auto it = cfg->decoder_options->find("threads");
  if (it == cfg->decoder_options->end()) {
    return 1;
  }
  const auto& value = it->second;
  int num_threads = 0;
  if (value != "auto") {
    const auto parsed =
        std::from_chars(value.data(), value.data() + value.size(), num_threads);
    if (parsed.ec != std::errc{}) {
      return 1;
    }
  }
  if (num_threads <= 0) {
    num_threads = (std::min)(av_cpu_count(), kMaxAutoThreads);
  }
  return (std::max)(num_threads, 1);
}

// The decoder threads of each of `num_workers` group workers. The groups are
// often unequal (e.g. 250 and 50 frames), so an equal share would leave the
// threads of the shorter groups idle: each worker gets twice its share, up to
// all the threads.
int threads_per_worker(int num_threads, size_t num_workers) {
  const auto workers = static_cast<int>(num_workers);
  return (std::min)(num_threads, (2 * num_threads + workers - 1) / workers);
}

std::optional<DecodeConfig> with_threads(
    const std::optional<DecodeConfig>& cfg,
    int num_threads) {
  DecodeConfig ret = cfg ? *cfg : DecodeConfig{};
  if (!ret.decoder_options) {
    ret.decoder_options = OptionDict{};
  }
  (*ret.decoder_options)["threads"] = std::to_string(num_threads);
  return ret;
}

using Group = std::tuple<VideoPacketsPtr, std::vector<size_t>>;

// The frames of one decoding group, at its (sorted, unique) local indices.
VideoFramesPtr
decode_group(Decoder<MediaType::Video>& decoder, Group& group, bool selected) {
  auto& [packets, indices] = group;
  if (selected) {
    return decoder.decode_packets(
        std::move(packets),
        std::vector<int64_t>(indices.begin(), indices.end()));
  }
  const auto max = *std::max_element(indices.begin(), indices.end());
  auto frames =
      decoder.decode_packets(std::move(packets), static_cast<int>(max + 1));
  return frames->slice(std::vector<int64_t>(indices.begin(), indices.end()));
}

// Call `fn(decoder, g, w)` for the groups `next` hands out, with one decoder,
// reset between them when `reuse`, else created for each group. `w` is the
// worker.
template <typename Fn>
void decode_groups(
    const Codec<MediaType::Video>& codec,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool reuse,
    size_t worker,
    std::vector<std::exception_ptr>& errors,
    std::atomic<size_t>& next,
    const Fn& fn) {
  std::unique_ptr<Decoder<MediaType::Video>> decoder;
  for (size_t g = next++; g < errors.size(); g = next++) {
    try {
      if (decoder && reuse) {
        decoder->reset();
      } else {
        decoder = std::make_unique<Decoder<MediaType::Video>>(
            codec, cfg, filter_desc);
      }
      fn(*decoder, g, worker);
    } catch (...) {
      errors[g] = std::current_exception();
      next = errors.size();
    }
  }
}

// The workers that decode the groups. When the decoder threads (`threads` of
// the decoder options; `0` for as many as the CPUs, at most 16) are more than
// one and there are several groups, the groups are decoded in parallel, by as
// many decoders as the threads (at most one per group), which share the
// threads for frame threading. Otherwise, one decoder decodes the groups one
// after another.
size_t get_num_workers(
    const std::optional<DecodeConfig>& cfg,
    size_t num_groups,
    bool reuse) {
  return reuse
      ? (std::min)(static_cast<size_t>(get_num_threads(cfg)), num_groups)
      : size_t{1};
}

// Call `fn(decoder, g, w)` for each group `g`, on `num_workers` workers `w`.
template <typename Fn>
void for_each_group(
    const Codec<MediaType::Video>& codec,
    size_t num_groups,
    size_t num_workers,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool reuse,
    const Fn& fn) {
  std::vector<std::exception_ptr> errors(num_groups);
  std::atomic<size_t> next{0};
  if (num_workers <= 1) {
    decode_groups(codec, cfg, filter_desc, reuse, 0, errors, next, fn);
  } else {
    // The threads are shared among the workers; each decoder uses up to twice
    // its share for frame threading (see `threads_per_worker`).
    const auto worker_cfg = with_threads(
        cfg, threads_per_worker(get_num_threads(cfg), num_workers));
    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    try {
      for (size_t w = 0; w < num_workers; ++w) {
        workers.emplace_back([&, w] {
          decode_groups(
              codec, worker_cfg, filter_desc, reuse, w, errors, next, fn);
        });
      }
    } catch (...) {
      // The workers started use the locals: stop and join them first.
      next = num_groups;
      for (auto& worker : workers) {
        worker.join();
      }
      throw;
    }
    for (auto& worker : workers) {
      worker.join();
    }
  }
  for (const auto& error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

// The frames of the groups, in order.
std::vector<VideoFramesPtr> decode_all_groups(
    const Codec<MediaType::Video>& codec,
    std::vector<Group>& groups,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool selected,
    bool reuse) {
  std::vector<VideoFramesPtr> results(groups.size());
  for_each_group(
      codec,
      groups.size(),
      get_num_workers(cfg, groups.size(), reuse),
      cfg,
      filter_desc,
      reuse,
      [&](Decoder<MediaType::Video>& decoder, size_t g, size_t) {
        results[g] = decode_group(decoder, groups[g], selected);
      });
  return results;
}

// The frames before the time window and the decode-only frames, which one
// pass decodes too (and which the indices of the first group count, see
// `extract_packets_at_indices`).
size_t count_hidden_frames(const VideoPackets& packets) {
  size_t ret = 0;
  for (const auto* packet : detail::get_packets(packets.pkts)) {
    if (detail::is_decode_only(*packet) ||
        (packets.timestamp &&
         av_cmp_q(
             detail::to_av(to_rational(packet->pts, packets.time_base)),
             detail::to_av(std::get<0>(*packets.timestamp))) < 0)) {
      ++ret;
    }
  }
  return ret;
}

// Whether decoding the groups costs less than decoding up to the last
// selected frame in one pass. Each group decodes up to its last selected
// frame, and each group after the first also costs about as many frames as
// the decoder threads, which go idle while a decoder drains at the end of a
// group and fills again at the start of the next.
// `local(group)` is the selected frames of a group.
template <typename Groups, typename Local>
bool saves_decoding(
    const VideoPackets& packets,
    const Groups& groups,
    const Local& local,
    const std::vector<size_t>& indices,
    int num_threads) {
  const auto one_pass = count_hidden_frames(packets) + indices.back() + 1;
  // Fewer frames: the frames each group decodes, plus, for each group after
  // the first, as many frames as the decoder threads (the drain and fill).
  size_t num_split = (groups.size() - 1) * static_cast<size_t>(num_threads);
  // Or faster in parallel: the decoding time in frames per thread, where a
  // decoder with `t` frame threads decodes `n` frames in about `(n + t) / t`,
  // and the workers share the threads (see `threads_per_worker`).
  const auto threads = static_cast<double>(num_threads);
  const auto per_worker = static_cast<double>(threads_per_worker(
      num_threads,
      (std::min)(groups.size(), static_cast<size_t>(num_threads))));
  double total = 0, longest = 0;
  for (const auto& group : groups) {
    const auto& selected = local(group);
    const auto n = *std::max_element(selected.begin(), selected.end()) + 1;
    num_split += n;
    total += static_cast<double>(n) + per_worker;
    longest =
        (std::max)(longest, (static_cast<double>(n) + per_worker) / per_worker);
  }
  return num_split < one_pass ||
      (std::max)(longest, total / threads) <
      (static_cast<double>(one_pass) + threads) / threads;
}

// The groups of packets without payloads (see `Packets::payload_source`):
// the groups are planned from the packets, and only the packets to decode
// are read.
std::vector<Group> plan_payload_groups(
    const VideoPacketsPtr& packets,
    const std::vector<size_t>& unique,
    const std::optional<DecodeConfig>& cfg) {
  auto ranges = get_group_ranges(packets, unique);
  std::vector<Group> ret;
  if (ranges.size() > 1 &&
      !saves_decoding(
          *packets,
          ranges,
          [](const GroupRange& r) -> const auto& { return r.indices; },
          unique,
          get_num_threads(cfg))) {
    // One pass, as below. Decoding stops after the last selected frame, so
    // the packets after the last group are not read.
    auto pass = extract_packet_range(packets, 0, ranges.back().end);
    pass->timestamp = packets->timestamp;
    ret.emplace_back(std::move(pass), unique);
    return ret;
  }
  ret.reserve(ranges.size());
  for (auto& range : ranges) {
    ret.emplace_back(
        extract_packet_range(packets, range.start, range.end),
        std::move(range.indices));
  }
  return ret;
}

// The sorted unique indices, and the groups to decode them.
std::pair<std::vector<size_t>, std::vector<Group>> plan_groups(
    const VideoPacketsPtr& packets,
    const std::vector<size_t>& indices,
    const std::optional<DecodeConfig>& cfg,
    bool h264_idr_split) {
  if (!packets->codec) {
    throw std::runtime_error("Packets does not have codec info.");
  }
  if (indices.empty()) {
    throw std::invalid_argument("No frame is selected.");
  }
  std::vector<size_t> unique{indices};
  std::sort(unique.begin(), unique.end());
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  if (packets->payload_source) {
    if (!h264_idr_split) {
      // Without the IDR check, the groups start at the keyframe flags of
      // demuxing, which the packets without payloads do not have for H.264.
      auto all = extract_packet_range(
          packets, 0, detail::get_packets(packets->pkts).size());
      all->timestamp = packets->timestamp;
      return plan_groups(all, indices, cfg, h264_idr_split);
    }
    auto split = plan_payload_groups(packets, unique, cfg);
    return {std::move(unique), std::move(split)};
  }
  auto split = extract_packets_at_indices(packets, unique, h264_idr_split);
  if (h264_idr_split && split.size() > 1 &&
      !saves_decoding(
          *packets,
          split,
          [](const Group& g) -> const auto& { return std::get<1>(g); },
          unique,
          get_num_threads(cfg))) {
    // The groups would cost about as much as one pass (e.g. a dense
    // selection): decode in one pass.
    split.clear();
    split.emplace_back(std::make_unique<VideoPackets>(*packets), unique);
  }
  return {std::move(unique), std::move(split)};
}

// Pass the frames of the groups, in order, through one filter graph.
VideoFramesPtr filter_all(
    uint64_t id,
    const std::vector<VideoFramesPtr>& groups,
    const std::string& filter_desc) {
  detail::FilterGraphImpl graph{filter_desc};
  auto ret = std::make_unique<VideoFrames>(id, graph.get_sink_time_base());
  const auto add = [&](AVFrame* frame) {
    for (auto&& f : graph.filter(frame)) {
      ret->push_back(f.release());
    }
  };
  for (const auto& frames : groups) {
    for (auto* f : frames->get_frames()) {
      add(f);
    }
  }
  add(nullptr);
  return ret;
}
} // namespace

VideoFramesPtr decode_frames_at(
    const VideoPacketsPtr& packets,
    const std::vector<size_t>& indices,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool h264_idr_split,
    bool selected) {
  auto [unique, split] = plan_groups(packets, indices, cfg, h264_idr_split);
  // Without the IDR split (the original grouping), the groups are decoded as
  // originally: one after another, each by a new decoder. A reset decoder can
  // output the leading pictures of an HEVC CRA keyframe that a new decoder
  // drops, which shifts the frames counted up to the last selected one.
  // With `selected`, the selected frames of all the groups go through one
  // filter graph, in display order. A pixel format conversion outputs one
  // frame per frame, so it runs in the group decoders instead, overlapping the
  // decoding, with the same output.
  const bool filter_in_decoders = !selected ||
      (filter_desc && detail::is_pixel_format_conversion(*filter_desc));
  auto groups = decode_all_groups(
      *packets->codec,
      split,
      cfg,
      filter_in_decoders ? filter_desc : std::nullopt,
      selected,
      h264_idr_split);
  if (!filter_in_decoders && filter_desc) {
    auto filtered = filter_all(packets->id, groups, *filter_desc);
    groups.clear();
    groups.push_back(std::move(filtered));
  }
  size_t num_frames = 0;
  for (const auto& frames : groups) {
    num_frames += frames->get_num_frames();
  }
  auto ret =
      std::make_unique<VideoFrames>(packets->id, groups.at(0)->get_time_base());
  if (num_frames != unique.size()) {
    if (filter_in_decoders || !filter_desc) {
      throw std::runtime_error(
          detail::format(
              "Decoded {} frames for the {} selected frames.",
              num_frames,
              unique.size()));
    }
    // The filter graph changed the number of frames: the frames cannot be
    // placed in the order of the selection, so they are output as the filter
    // graph outputs them.
    for (const auto& frames : groups) {
      for (const auto* f : frames->get_frames()) {
        ret->push_back(CHECK_AVALLOCATE(av_frame_clone(f)));
      }
    }
    return ret;
  }
  std::vector<const AVFrame*> by_index;
  by_index.reserve(unique.size());
  for (const auto& frames : groups) {
    for (const auto* f : frames->get_frames()) {
      by_index.push_back(f);
    }
  }
  for (const auto i : indices) {
    const auto k = static_cast<size_t>(
        std::lower_bound(unique.begin(), unique.end(), i) - unique.begin());
    ret->push_back(CHECK_AVALLOCATE(av_frame_clone(by_index[k])));
  }
  return ret;
}

CPUBufferPtr decode_frames_at_to_buffer(
    const VideoPacketsPtr& packets,
    const std::vector<size_t>& indices,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool h264_idr_split,
    bool selected,
    std::shared_ptr<CPUStorage> storage) {
  if (!selected ||
      (filter_desc && !detail::is_rgb24_conversion(*filter_desc))) {
    // The filter can change the number of frames, or is not converted
    // directly: convert the frames.
    auto frames = decode_frames_at(
        packets, indices, cfg, filter_desc, h264_idr_split, selected);
    return convert_frames<MediaType::Video>(frames.get(), std::move(storage));
  }
  auto [unique, groups] = plan_groups(packets, indices, cfg, h264_idr_split);
  // The output places of each unique frame.
  std::vector<std::vector<size_t>> places(unique.size());
  for (size_t n = 0; n < indices.size(); ++n) {
    const auto k = static_cast<size_t>(
        std::lower_bound(unique.begin(), unique.end(), indices[n]) -
        unique.begin());
    places[k].push_back(n);
  }
  // The position of the first frame of each group among the unique frames.
  std::vector<size_t> offsets(groups.size());
  for (size_t g = 1; g < groups.size(); ++g) {
    offsets[g] = offsets[g - 1] + std::get<1>(groups[g - 1]).size();
  }
  const auto num_workers = get_num_workers(cfg, groups.size(), h264_idr_split);
  // Declared before the converters, whose pending conversions write into it.
  detail::VideoSlotWriter writer{indices.size(), std::move(storage)};
  // One converter per worker. With one worker and decoder threads, the
  // conversions run on a thread of their own, so that converting a frame does
  // not delay feeding the decoder; with several workers, they run in parallel
  // already.
  std::vector<std::unique_ptr<detail::DirectConverter>> converters(num_workers);
  if (filter_desc) {
    const bool async = num_workers == 1 && get_num_threads(cfg) > 1;
    for (auto& converter : converters) {
      converter = detail::DirectConverter::create(*filter_desc, async);
    }
  }
  for_each_group(
      *packets->codec,
      groups.size(),
      num_workers,
      cfg,
      std::nullopt,
      h264_idr_split,
      [&](Decoder<MediaType::Video>& decoder, size_t g, size_t w) {
        auto& [split, local] = groups[g];
        auto* converter = converters[w].get();
        size_t k = offsets[g];
        decoder.decode_packets(
            std::move(split),
            std::vector<int64_t>(local.begin(), local.end()),
            [&](const AVFrame* frame) {
              const auto place = places.at(k++).front();
              if (converter) {
                converter->write(frame, writer, place);
              } else {
                writer.write(place, frame);
              }
            });
        if (converter) {
          converter->wait();
        }
      });
  for (const auto& kplaces : places) {
    for (size_t i = 1; i < kplaces.size(); ++i) {
      writer.copy(kplaces[0], kplaces[i]);
    }
  }
  return writer.finish(packets->codec->get_time_base());
}

} // namespace spdl::core
