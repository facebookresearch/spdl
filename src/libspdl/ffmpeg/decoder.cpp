/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/decoder.h>

#include <libspdl/ffmpeg/packet_utils.h>

#include "libspdl/ffmpeg/detail/decoder.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>

extern "C" {
#include <libavutil/cpu.h>
}

namespace spdl::core {
////////////////////////////////////////////////////////////////////////////////
// Decoder
////////////////////////////////////////////////////////////////////////////////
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
  return pImpl_->decode_packets(std::move(packets), num_frames);
}

template <MediaType media>
FramesPtr<media> Decoder<media>::decode_packets(
    PacketsPtr<media> packets,
    const std::vector<int64_t>& frame_indices)
  requires VideoMedia<media>
{
  return pImpl_->decode_packets(std::move(packets), frame_indices);
}

template <MediaType media>
CPUBufferPtr Decoder<media>::decode_packets_to_buffer(
    PacketsPtr<media> packets,
    int num_frames)
  requires VideoMedia<media>
{
  return pImpl_->decode_packets_to_buffer(std::move(packets), num_frames);
}

template <MediaType media>
Generator<FramesPtr<media>> Decoder<media>::streaming_decode_packets(
    PacketsPtr<media> packets)
  requires TemporalMedia<media>
{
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

std::vector<ImageFramesPtr>
decode_group(Decoder<MediaType::Video>& decoder, Group& group, bool selected) {
  auto& [packets, indices] = group;
  std::vector<ImageFramesPtr> ret;
  if (selected) {
    auto frames = decoder.decode_packets(
        std::move(packets),
        std::vector<int64_t>(indices.begin(), indices.end()));
    for (size_t i = 0; i < indices.size(); ++i) {
      ret.push_back(frames->slice(static_cast<int64_t>(i)));
    }
    return ret;
  }
  const auto max = *std::max_element(indices.begin(), indices.end());
  auto frames =
      decoder.decode_packets(std::move(packets), static_cast<int>(max + 1));
  for (const auto i : indices) {
    ret.push_back(frames->slice(static_cast<int64_t>(i)));
  }
  return ret;
}

// Decode the groups `next` hands out with one decoder, reset between them
// when `reuse`, else created for each group.
void decode_groups(
    const Codec<MediaType::Video>& codec,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool selected,
    bool reuse,
    std::vector<Group>& groups,
    std::vector<std::vector<ImageFramesPtr>>& results,
    std::vector<std::exception_ptr>& errors,
    std::atomic<size_t>& next) {
  std::unique_ptr<Decoder<MediaType::Video>> decoder;
  for (size_t g = next++; g < groups.size(); g = next++) {
    try {
      if (decoder && reuse) {
        decoder->reset();
      } else {
        decoder = std::make_unique<Decoder<MediaType::Video>>(
            codec, cfg, filter_desc);
      }
      results[g] = decode_group(*decoder, groups[g], selected);
    } catch (...) {
      errors[g] = std::current_exception();
      next = groups.size();
    }
  }
}
} // namespace

std::vector<ImageFramesPtr> decode_frames_at_indices(
    const VideoPacketsPtr& packets,
    std::vector<size_t> indices,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    bool h264_idr_split,
    bool selected) {
  if (!packets->codec) {
    throw std::runtime_error("Packets does not have codec info.");
  }
  auto groups =
      extract_packets_at_indices(packets, std::move(indices), h264_idr_split);
  // Without the IDR split (the original grouping), the groups are decoded as
  // originally: one after another, each by a new decoder. A reset decoder can
  // output the leading pictures of an HEVC CRA keyframe that a new decoder
  // drops, which shifts the frames counted up to the last selected one.
  const bool reuse = h264_idr_split;
  const int num_threads = get_num_threads(cfg);
  const auto num_workers = reuse
      ? (std::min)(static_cast<size_t>(num_threads), groups.size())
      : size_t{1};
  std::vector<std::vector<ImageFramesPtr>> results(groups.size());
  std::vector<std::exception_ptr> errors(groups.size());
  std::atomic<size_t> next{0};
  if (num_workers <= 1) {
    decode_groups(
        *packets->codec,
        cfg,
        filter_desc,
        selected,
        reuse,
        groups,
        results,
        errors,
        next);
  } else {
    // The threads are shared among the workers; each decoder uses its share
    // for frame threading.
    const auto worker_cfg =
        with_threads(cfg, num_threads / static_cast<int>(num_workers));
    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    try {
      for (size_t w = 0; w < num_workers; ++w) {
        workers.emplace_back([&] {
          decode_groups(
              *packets->codec,
              worker_cfg,
              filter_desc,
              selected,
              reuse,
              groups,
              results,
              errors,
              next);
        });
      }
    } catch (...) {
      // The workers started use the locals: stop and join them first.
      next = groups.size();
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
  std::vector<ImageFramesPtr> ret;
  for (auto& frames : results) {
    for (auto& frame : frames) {
      ret.push_back(std::move(frame));
    }
  }
  return ret;
}

} // namespace spdl::core
