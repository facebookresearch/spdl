/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/ffmpeg/chunk_decoder.h>

#include "libspdl/ffmpeg/detail/conversion.h"
#include "libspdl/ffmpeg/detail/direct_conversion.h"

#include <stdexcept>
#include <utility>

namespace spdl::core {

namespace {
// Whether the decoder runs more than one thread. Then the conversions run on
// a thread of their own, so that converting a frame does not delay feeding
// the decoder.
bool is_multithreaded(const std::optional<DecodeConfig>& cfg) {
  if (!cfg || !cfg->decoder_options) {
    return false;
  }
  const auto it = cfg->decoder_options->find("threads");
  return it != cfg->decoder_options->end() && it->second != "1";
}

std::unique_ptr<detail::DirectConverter> make_converter(
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc) {
  return filter_desc
      ? detail::DirectConverter::create(*filter_desc, is_multithreaded(cfg))
      : nullptr;
}
} // namespace

VideoChunkDecoder::VideoChunkDecoder(
    const Codec<MediaType::Video>& codec,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    size_t num_frames)
    : num_frames_{num_frames},
      converter_{make_converter(cfg, filter_desc)},
      // With the direct conversion, the decoder outputs the decoded frames,
      // and the converter applies the filter.
      decoder_{codec, cfg, converter_ ? std::nullopt : filter_desc},
      writer_{std::make_unique<detail::VideoBufferWriter>(num_frames)} {
  if (num_frames < 1) {
    throw std::invalid_argument("`num_frames` must be positive.");
  }
  decoder_.set_buffer_size(0);
}

VideoChunkDecoder::~VideoChunkDecoder() {
  // The pending conversions write into the buffers of the chunks, which are
  // destroyed before the converter.
  if (converter_) {
    try {
      converter_->wait();
    } catch (...) { // NOLINT(bugprone-empty-catch)
      // The error is of a chunk that is not handed out anymore.
    }
  }
}

void VideoChunkDecoder::finish_full_chunks() {
  while (writer_->num_frames() >= num_frames_) {
    // The chunk is handed out once its conversions are done, so decoding
    // continues meanwhile. Moving extra frames to the next chunk reads them,
    // so it waits.
    if (converter_ && writer_->num_frames() > num_frames_) {
      converter_->wait();
    }
    const uint64_t mark = converter_ ? converter_->mark() : 0;
    auto next = std::make_unique<detail::VideoBufferWriter>(num_frames_);
    writer_->move_tail(num_frames_, *next);
    ready_.emplace_back(writer_->finish(*time_base_), mark);
    writer_ = std::move(next);
  }
}

void VideoChunkDecoder::write(const FramesPtr<MediaType::Video>& frames) {
  if (!time_base_) {
    time_base_ = frames->get_time_base();
  }
  for (const auto* frame : frames->get_frames()) {
    if (converter_) {
      converter_->write(frame, *writer_);
    } else {
      writer_->write(frame);
    }
    finish_full_chunks();
  }
}

void VideoChunkDecoder::add_packets(VideoPacketsPtr packets) {
  for (auto&& frames : decoder_.streaming_decode_packets(std::move(packets))) {
    write(frames);
  }
}

void VideoChunkDecoder::flush() {
  for (auto&& frames : decoder_.flush()) {
    write(frames);
  }
  if (converter_) {
    converter_->flush(*writer_);
    finish_full_chunks();
  }
  if (writer_->num_frames()) {
    ready_.emplace_back(writer_->finish(*time_base_), 0);
    writer_ = std::make_unique<detail::VideoBufferWriter>(num_frames_);
  }
}

CPUBufferPtr VideoChunkDecoder::pop() {
  if (ready_.empty()) {
    return nullptr;
  }
  auto item = std::move(ready_.front());
  ready_.pop_front();
  if (converter_) {
    converter_->wait(item.second);
  }
  return std::move(item.first);
}

} // namespace spdl::core
