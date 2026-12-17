/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/packets.h>
#include <libspdl/core/types.h>
#include <libspdl/ffmpeg/adaptor.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct AVFormatContext;
struct AVPacket;

namespace spdl::core::detail {

////////////////////////////////////////////////////////////////////////////////
// Byte sources
////////////////////////////////////////////////////////////////////////////////

// Random access to the bytes of a source (a local file or memory). Reads are
// thread safe.
class ByteSource {
 public:
  virtual ~ByteSource() = default;
  virtual int64_t size() const = 0;
  // The bytes, when the source is in memory.
  virtual const uint8_t* data() const {
    return nullptr;
  }
  // Read `len` bytes at `offset`. Returns the number of bytes read (fewer at
  // the end of the source).
  virtual size_t read(int64_t offset, uint8_t* dst, size_t len) = 0;
};

// The source of a local regular file. `nullptr` if `path` is not one (e.g. a
// URL), or if positional reads are not available on the platform (Windows).
std::shared_ptr<ByteSource> open_file_source(const std::string& path);

// The source of bytes in memory, which the caller keeps alive.
std::shared_ptr<ByteSource> make_memory_source(std::string_view data);

////////////////////////////////////////////////////////////////////////////////
// Payloads
////////////////////////////////////////////////////////////////////////////////

// Where the payloads of payload-less packets are: the source, and the size of
// each packet of the series (the position is `AVPacket::pos`).
struct PayloadSource {
  std::shared_ptr<ByteSource> source;
  std::vector<int> sizes;
};

// Read the payload of the packet `index` of the series into `packet`, which
// has no payload.
void read_payload(const PayloadSource& src, size_t index, AVPacket* packet);

// The bytes of the payload of a packet, read on demand: the bytes in memory,
// or the bytes read with small reads around the requested offsets.
class PayloadBytes {
  const uint8_t* data_ = nullptr;
  ByteSource* source_ = nullptr;
  int64_t pos_ = 0;
  size_t size_ = 0;
  // The bytes `[block_offset_, block_offset_ + block_.size())` of the payload.
  mutable std::vector<uint8_t> block_;
  mutable size_t block_offset_ = 0;

 public:
  PayloadBytes(const PayloadSource& src, size_t index, int64_t pos);
  size_t size() const {
    return size_;
  }
  // A pointer to the bytes `[offset, offset + len)` of the payload, valid
  // until the next call.
  const uint8_t* at(size_t offset, size_t len) const;
};

////////////////////////////////////////////////////////////////////////////////
// Demuxing for sample decoding
////////////////////////////////////////////////////////////////////////////////

// A data interface whose I/O can skip the payload bytes of the samples: the
// reads of the bytes from the first sample to `end` return without reading
// (the first bytes of each sample are zeros), so that demuxing the packets
// gives their metadata without reading their payloads.
class SamplingInterface : public DataInterface {
 public:
  ~SamplingInterface() override = default;
  virtual const std::shared_ptr<ByteSource>& get_source() const = 0;
  virtual void skip_reads(std::vector<int64_t> sample_starts, int64_t end) = 0;
  // Open the source again with the default data interface.
  virtual DataInterfacePtr reopen() const = 0;
};

// Whether demuxing with `dmx_cfg` can skip the payloads. Options that change
// the payloads while demuxing (e.g. a decryption key) prevent it.
bool can_skip_payloads(const DemuxConfig& dmx_cfg);

// `path` is the local file of `source`.
DataInterfacePtr make_sampling_interface(
    const std::string& path,
    std::shared_ptr<ByteSource> source,
    const DemuxConfig& dmx_cfg,
    const std::optional<std::string>& name);

// `data` is the bytes in memory, which the caller keeps alive.
DataInterfacePtr make_sampling_interface(
    std::string_view data,
    const DemuxConfig& dmx_cfg,
    const std::optional<std::string>& name);

// The packets of the video stream `stream_index` without payloads, with a
// payload source, if the container has a complete index of the stream (MP4
// and MOV without fragments or edit lists that drop or repeat samples).
// Demuxes the packets (their timestamps, durations and flags are those of
// demuxing) without reading the payloads. `std::nullopt` if the stream is not
// supported; no packet is read then. Throws `std::runtime_error` if demuxing
// does not give what the index promises; the demuxer is unusable then.
std::optional<VideoPacketsPtr> demux_video_metadata(
    AVFormatContext* fmt_ctx,
    SamplingInterface& di,
    int stream_index);

} // namespace spdl::core::detail
