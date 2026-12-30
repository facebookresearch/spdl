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

#include <cstring>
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
      ? detail::DirectConverter::create(
            *filter_desc,
            cfg ? cfg->chroma_upsampling : ChromaUpsamplingMode::Bilinear,
            is_multithreaded(cfg))
      : nullptr;
}

CPUBufferPtr copy_to(
    const CPUBuffer& src,
    std::shared_ptr<CPUStorage> storage) {
  auto ret =
      cpu_buffer(src.shape, src.elem_class, src.depth, std::move(storage));
  size_t size = src.depth;
  for (const auto s : src.shape) {
    size *= s;
  }
  std::memcpy(ret->data(), src.data(), size);
  ret->metadata = src.metadata;
  ret->batch_metadata = src.batch_metadata;
  return ret;
}
} // namespace

VideoChunkDecoder::VideoChunkDecoder(
    const Codec<MediaType::Video>& codec,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc,
    size_t num_frames,
    std::shared_ptr<CPUStorage> storage)
    : num_frames_{num_frames},
      storage_{std::move(storage)},
      converter_{make_converter(cfg, filter_desc)},
      // With the direct conversion, the decoder outputs the decoded frames,
      // and the converter applies the filter.
      decoder_{codec, cfg, converter_ ? std::nullopt : filter_desc} {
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

detail::VideoBufferWriter& VideoChunkDecoder::get_writer() {
  if (!writer_) {
    // An earlier chunk that is not handed out yet can be in the storage.
    writer_ = std::make_unique<detail::VideoBufferWriter>(
        num_frames_, ready_.empty() ? storage_ : nullptr, /*grow=*/true);
  }
  return *writer_;
}

void VideoChunkDecoder::finish_full_chunks() {
  while (writer_ && writer_->num_frames() >= num_frames_) {
    // The chunk is handed out once its conversions are done, so decoding
    // continues meanwhile. Moving extra frames to the next chunk reads them,
    // so it waits.
    std::unique_ptr<detail::VideoBufferWriter> next;
    if (writer_->num_frames() > num_frames_) {
      if (converter_) {
        converter_->wait();
      }
      // Not in the storage, which this chunk can use.
      next = std::make_unique<detail::VideoBufferWriter>(num_frames_);
      writer_->move_tail(num_frames_, *next);
    }
    const uint64_t mark = converter_ ? converter_->mark() : 0;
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
      converter_->write(frame, get_writer());
    } else {
      get_writer().write(frame);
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
    converter_->flush(get_writer());
    finish_full_chunks();
  }
  if (writer_ && writer_->num_frames()) {
    ready_.emplace_back(writer_->finish(*time_base_), 0);
  }
  writer_.reset();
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
  if (storage_ && item.first->storage != storage_) {
    return copy_to(*item.first, storage_);
  }
  return std::move(item.first);
}

} // namespace spdl::core
