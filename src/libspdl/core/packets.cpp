/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/packets.h>

#include "libspdl/core/detail/container_ops.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/tracing.h"

#include <array>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace spdl::core {
namespace detail {
struct SeriesCache {
  std::mutex mutex;
  std::map<std::string, std::shared_ptr<const void>> entries;
};
} // namespace detail

PacketSeries::PacketSeries()
    : cache_(std::make_shared<detail::SeriesCache>()) {}

PacketSeries::PacketSeries(const PacketSeries& other) {
  PacketSeries tmp = other.clone_range(0, other.container_.size());
  *this = std::move(tmp);
  // The same packets: share the results of their analyses.
  if (other.cache_) {
    cache_ = other.cache_;
  }
}

PacketSeries::PacketSeries(PacketSeries&& other) noexcept {
  *this = std::move(other);
}

PacketSeries& PacketSeries::operator=(const PacketSeries& other) {
  PacketSeries tmp(other);
  *this = std::move(tmp);
  return *this;
}

PacketSeries& PacketSeries::operator=(PacketSeries&& other) noexcept {
  using std::swap;
  swap(container_, other.container_);
  swap(cache_, other.cache_);
  return *this;
}

void PacketSeries::reset_cache() {
  if (cache_ && cache_.use_count() == 1) {
    std::lock_guard<std::mutex> lock{cache_->mutex};
    cache_->entries.clear();
  } else {
    cache_ = std::make_shared<detail::SeriesCache>();
  }
}

std::shared_ptr<const void> PacketSeries::get_cached(
    const std::string& key,
    const std::function<std::shared_ptr<const void>()>& compute) const {
  // A moved-from series has no cache.
  if (!cache_) {
    return compute();
  }
  std::lock_guard<std::mutex> lock{cache_->mutex};
  auto& entry = cache_->entries[key];
  if (!entry) {
    entry = compute();
  }
  return entry;
}

PacketSeries::~PacketSeries() {
  if (!container_.empty()) {
    detail::get_container_ops().free_packets(
        container_.data(), container_.size());
  }
}

size_t PacketSeries::size() const {
  return container_.size();
}

template <MediaType media>
Packets<media>::Packets(
    const std::string& src_,
    int index,
    Codec<media>&& codec_,
    const std::optional<TimeWindow>& timestamp_)
    : id(reinterpret_cast<uintptr_t>(this)),
      src(src_),
      stream_index(index),
      time_base(codec_.get_time_base()),
      timestamp(timestamp_),
      codec(std::move(codec_)) {
  TRACE_EVENT(
      "decoding", "Packets::Packets", perfetto::Flow::ProcessScoped(id));
}

template <MediaType media>
Packets<media>::Packets(
    const std::string& src_,
    int index,
    const Rational& time_base_,
    const std::optional<TimeWindow>& timestamp_)
    : id(reinterpret_cast<uintptr_t>(this)),
      src(src_),
      stream_index(index),
      time_base(time_base_),
      timestamp(timestamp_),
      codec(std::nullopt) {
  TRACE_EVENT(
      "decoding", "Packets::Packets", perfetto::Flow::ProcessScoped(id));
}
template <MediaType media>
Packets<media>::Packets(uintptr_t id_, int index, Rational time_base_)
    : id(id_),
      src(detail::format("{}", id_)),
      stream_index(index),
      time_base(time_base_),
      timestamp(std::nullopt),
      codec(std::nullopt) {
  TRACE_EVENT(
      "decoding", "Packets::Packets", perfetto::Flow::ProcessScoped(id));
}

template <MediaType media>
Packets<media>::Packets(const Packets<media>& other)
    : id(other.id),
      src(other.src),
      stream_index(other.stream_index),
      pkts(other.pkts),
      time_base(other.time_base),
      timestamp(other.timestamp),
      codec(other.codec),
      payload_source(other.payload_source) {}

template <MediaType media>
Packets<media>& Packets<media>::operator=(const Packets<media>& other) {
  Packets<media> tmp{other};
  *this = std::move(tmp);
  return *this;
}

template <MediaType media>
Packets<media>::Packets(Packets<media>&& other) noexcept {
  *this = std::move(other);
}

template <MediaType media>
Packets<media>& Packets<media>::operator=(Packets<media>&& other) noexcept {
  using std::swap;
  swap(id, other.id);
  swap(src, other.src);
  swap(stream_index, other.stream_index);
  swap(pkts, other.pkts);
  swap(time_base, other.time_base);
  swap(timestamp, other.timestamp);
  swap(codec, other.codec);
  swap(is_view, other.is_view);
  swap(payload_source, other.payload_source);
  return *this;
}

PacketSeries PacketSeries::clone_range(size_t start, size_t end) const {
  if (start > end || end > container_.size()) {
    throw std::out_of_range("Invalid PacketSeries clone range");
  }

  PacketSeries result;
  if (start < end) {
    result.container_.reserve(end - start);
    detail::get_container_ops().clone_packets(
        container_.data() + start, end - start, result.container_);
  }
  return result;
}

Generator<RawPacketData> PacketSeries::iter_data() const {
  if (container_.empty()) {
    co_return;
  }
  const auto get_packet_data = detail::get_container_ops().get_packet_data;
  // Fetch the data in chunks, so that the call into libspdl_ffmpeg is
  // amortized without allocating a buffer for all the packets.
  std::array<RawPacketData, 32> chunk{};
  for (size_t i = 0; i < container_.size(); i += chunk.size()) {
    const size_t remaining = container_.size() - i;
    const size_t n = remaining < chunk.size() ? remaining : chunk.size();
    get_packet_data(container_.data() + i, n, chunk.data());
    for (size_t j = 0; j < n; ++j) {
      co_yield chunk[j];
    }
  }
}

std::vector<std::tuple<size_t, size_t, size_t>> get_decoding_groups(
    const VideoPackets& packets) {
  if (packets.pkts.size() == 0) {
    return {};
  }
  return detail::get_container_ops().get_decoding_groups(packets);
}

template struct Packets<MediaType::Audio>;
template struct Packets<MediaType::Video>;
template struct Packets<MediaType::Image>;

} // namespace spdl::core
