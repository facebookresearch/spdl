/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/payload_source.h"

#include <libspdl/core/rational_utils.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/bytes.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/ctx_utils.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/rational.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/mem.h>
}

namespace spdl::core::detail {

////////////////////////////////////////////////////////////////////////////////
// Byte sources
////////////////////////////////////////////////////////////////////////////////
namespace {
#ifndef _WIN32
class FileSource : public ByteSource {
  int fd_;
  int64_t size_;

 public:
  FileSource(int fd, int64_t size) : fd_(fd), size_(size) {}
  FileSource(const FileSource&) = delete;
  FileSource& operator=(const FileSource&) = delete;
  FileSource(FileSource&&) = delete;
  FileSource& operator=(FileSource&&) = delete;
  ~FileSource() override {
    ::close(fd_);
  }

  int64_t size() const override {
    return size_;
  }

  size_t read(int64_t offset, uint8_t* dst, size_t len) override {
    size_t done = 0;
    while (done < len) {
      const auto n = ::pread(
          fd_, dst + done, len - done, static_cast<off_t>(offset + done));
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        throw std::runtime_error(
            detail::format(
                "Failed to read the file: {}", std::strerror(errno)));
      }
      if (n == 0) {
        break;
      }
      done += static_cast<size_t>(n);
    }
    return done;
  }
};

// Whether FFmpeg reads `path` with a protocol other than `file` (e.g.
// `http://...`, `file:...`, `subfile,...`): a scheme followed by `:` or `,`.
bool has_protocol(std::string_view path) {
  constexpr std::string_view kSchemeChars =
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-.";
  const auto n = path.find_first_not_of(kSchemeChars);
  return n != std::string_view::npos && n > 0 &&
      (path[n] == ':' || path[n] == ',');
}
#endif

class MemorySource : public ByteSource {
  std::string_view data_;

 public:
  explicit MemorySource(std::string_view data) : data_(data) {}

  int64_t size() const override {
    return static_cast<int64_t>(data_.size());
  }

  const uint8_t* data() const override {
    return reinterpret_cast<const uint8_t*>(data_.data());
  }

  size_t read(int64_t offset, uint8_t* dst, size_t len) override {
    if (offset < 0 || static_cast<size_t>(offset) >= data_.size()) {
      return 0;
    }
    len = (std::min)(len, data_.size() - static_cast<size_t>(offset));
    std::memcpy(dst, data_.data() + offset, len);
    return len;
  }
};

} // namespace

std::shared_ptr<ByteSource> open_file_source(const std::string& path) {
#ifdef _WIN32
  (void)path;
  return nullptr;
#else
  if (has_protocol(path)) {
    return nullptr;
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return nullptr;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    return nullptr;
  }
  return std::make_shared<FileSource>(fd, static_cast<int64_t>(st.st_size));
#endif
}

std::shared_ptr<ByteSource> make_memory_source(std::string_view data) {
  return std::make_shared<MemorySource>(data);
}

////////////////////////////////////////////////////////////////////////////////
// Payloads
////////////////////////////////////////////////////////////////////////////////
void read_payload(const PayloadSource& src, size_t index, AVPacket* packet) {
  const auto size = src.sizes.at(index);
  AVBufferRef* buf =
      CHECK_AVALLOCATE(av_buffer_alloc(size + AV_INPUT_BUFFER_PADDING_SIZE));
  const auto num_read = src.source->read(packet->pos, buf->data, size);
  if (num_read != static_cast<size_t>(size)) {
    av_buffer_unref(&buf);
    throw std::runtime_error(
        detail::format(
            "Failed to read the payload of a packet: {} bytes at {} (read {}).",
            size,
            packet->pos,
            num_read));
  }
  std::memset(buf->data + size, 0, AV_INPUT_BUFFER_PADDING_SIZE);
  av_buffer_unref(&packet->buf);
  packet->buf = buf;
  packet->data = buf->data;
  packet->size = size;
}

namespace {
// The bytes read around a requested offset, so that walking the NAL units of
// a packet costs one read per NAL unit header at most.
constexpr size_t kPayloadBlockSize = 64;
} // namespace

PayloadBytes::PayloadBytes(const PayloadSource& src, size_t index, int64_t pos)
    : source_(src.source.get()),
      pos_(pos),
      size_(static_cast<size_t>(src.sizes.at(index))) {
  if (const auto* data = src.source->data()) {
    data_ = data + pos;
  }
}

const uint8_t* PayloadBytes::at(size_t offset, size_t len) const {
  if (data_) {
    return data_ + offset;
  }
  if (offset >= block_offset_ &&
      offset + len <= block_offset_ + block_.size()) {
    return block_.data() + (offset - block_offset_);
  }
  const auto n = (std::min)((std::max)(len, kPayloadBlockSize), size_ - offset);
  block_.resize(n);
  block_offset_ = offset;
  if (source_->read(pos_ + static_cast<int64_t>(offset), block_.data(), n) !=
      n) {
    throw std::runtime_error("Failed to read the payload of a packet.");
  }
  return block_.data();
}

////////////////////////////////////////////////////////////////////////////////
// Data interface
////////////////////////////////////////////////////////////////////////////////
namespace {
// The AVIO for sample decoding: reads from a byte source, except the reads of
// bytes in `[skip_begin, skip_end)`, which return without reading. Demuxing
// may run a parser on the payloads (e.g. H.264 and VP9 in MP4), which can
// add flags. So that it finds nothing in a skipped payload, whatever the
// buffer held, the first bytes of each skipped sample are zeros.
class SkippingIO {
  std::shared_ptr<ByteSource> source_;
  size_t pos_ = 0;
  int64_t skip_begin_ = 0;
  int64_t skip_end_ = 0;
  // The sorted positions of the samples in the skipped bytes.
  std::vector<int64_t> sample_starts_;

  static constexpr size_t kZeroedBytes = 64;

  void zero_sample_starts(int64_t begin, uint8_t* buf, size_t n) const {
    const auto end = begin + static_cast<int64_t>(n);
    for (auto it = std::lower_bound(
             sample_starts_.begin(), sample_starts_.end(), begin);
         it != sample_starts_.end() && *it < end;
         ++it) {
      const auto offset = static_cast<size_t>(*it - begin);
      std::memset(buf + offset, 0, (std::min)(kZeroedBytes, n - offset));
    }
  }

  int read_packet(uint8_t* buf, int buf_size) {
    const auto size = static_cast<size_t>(source_->size());
    if (pos_ >= size || buf_size <= 0) {
      return AVERROR_EOF;
    }
    const auto n = (std::min)(static_cast<size_t>(buf_size), size - pos_);
    const auto begin = static_cast<int64_t>(pos_);
    if (begin >= skip_begin_ && begin + static_cast<int64_t>(n) <= skip_end_) {
      zero_sample_starts(begin, buf, n);
      pos_ += n;
      return static_cast<int>(n);
    }
    const auto num_read = source_->read(begin, buf, n);
    if (!num_read) {
      return AVERROR_EOF;
    }
    pos_ += num_read;
    return static_cast<int>(num_read);
  }

  int64_t seek(int64_t offset, int whence) {
    return seek_bytes(
        static_cast<size_t>(source_->size()), pos_, offset, whence);
  }

 public:
  explicit SkippingIO(std::shared_ptr<ByteSource> source)
      : source_(std::move(source)) {}

  void skip_reads(std::vector<int64_t> sample_starts, int64_t end) {
    std::sort(sample_starts.begin(), sample_starts.end());
    skip_begin_ = sample_starts.empty() ? 0 : sample_starts.front();
    skip_end_ = sample_starts.empty() ? 0 : end;
    sample_starts_ = std::move(sample_starts);
  }

  const std::shared_ptr<ByteSource>& get_source() const {
    return source_;
  }

  static int read_packet(void* opaque, uint8_t* buf, int buf_size) {
    return static_cast<SkippingIO*>(opaque)->read_packet(buf, buf_size);
  }

  static int64_t seek(void* opaque, int64_t offset, int whence) {
    return static_cast<SkippingIO*>(opaque)->seek(offset, whence);
  }
};

class SamplingInterfaceImpl : public SamplingInterface {
  // The source, for `reopen`: a path, or bytes kept alive by the caller.
  std::optional<std::string> path_;
  std::string_view data_;
  DemuxConfig dmx_cfg_;
  std::optional<std::string> name_;

  SkippingIO io_;
  AVIOContextPtr io_ctx_;
  AVFormatInputContextPtr fmt_ctx_;

 public:
  SamplingInterfaceImpl(
      std::optional<std::string> path,
      std::string_view data,
      std::shared_ptr<ByteSource> source,
      const DemuxConfig& dmx_cfg,
      const std::optional<std::string>& name)
      : path_(std::move(path)),
        data_(data),
        dmx_cfg_(dmx_cfg),
        name_(name),
        io_(std::move(source)),
        io_ctx_(get_io_ctx(
            &io_,
            dmx_cfg.buffer_size,
            SkippingIO::read_packet,
            SkippingIO::seek)),
        fmt_ctx_(get_input_format_ctx(
            io_ctx_.get(),
            dmx_cfg.format,
            dmx_cfg.format_options)) {
    const auto url = name ? *name
        : path_
        ? *path_
        : detail::format("<Bytes: {}>", static_cast<const void*>(data.data()));
    if (fmt_ctx_->url) {
      av_freep(&fmt_ctx_->url);
    }
    fmt_ctx_->url = av_strdup(url.c_str());
  }

  AVFormatContext* get_fmt_ctx() override {
    return fmt_ctx_.get();
  }

  const std::shared_ptr<ByteSource>& get_source() const override {
    return io_.get_source();
  }

  void skip_reads(std::vector<int64_t> sample_starts, int64_t end) override {
    io_.skip_reads(std::move(sample_starts), end);
  }

  DataInterfacePtr reopen() const override {
    if (path_) {
      return SourceAdaptor{}.get_interface(*path_, dmx_cfg_, name_);
    }
    return BytesAdaptor{}.get_interface(data_, dmx_cfg_, name_);
  }
};
} // namespace

bool can_skip_payloads(const DemuxConfig& dmx_cfg) {
  if (!dmx_cfg.format_options) {
    return true;
  }
  // The MP4 demuxer decrypts the payloads with these options.
  for (const auto* key :
       {"decryption_key", "activation_bytes", "audible_key"}) {
    if (dmx_cfg.format_options->count(key)) {
      return false;
    }
  }
  return true;
}

DataInterfacePtr make_sampling_interface(
    const std::string& path,
    std::shared_ptr<ByteSource> source,
    const DemuxConfig& dmx_cfg,
    const std::optional<std::string>& name) {
  return std::make_unique<SamplingInterfaceImpl>(
      path, std::string_view{}, std::move(source), dmx_cfg, name);
}

DataInterfacePtr make_sampling_interface(
    std::string_view data,
    const DemuxConfig& dmx_cfg,
    const std::optional<std::string>& name) {
  return std::make_unique<SamplingInterfaceImpl>(
      std::nullopt, data, make_memory_source(data), dmx_cfg, name);
}

////////////////////////////////////////////////////////////////////////////////
// Demuxing
////////////////////////////////////////////////////////////////////////////////
namespace {
struct IndexEntry {
  int64_t pos;
  int size;
  bool key;
};

bool is_mp4(const AVFormatContext* fmt_ctx) {
  return fmt_ctx->iformat &&
      std::string_view{fmt_ctx->iformat->name}.find("mp4") !=
      std::string_view::npos;
}

// Demuxing runs a parser on the payloads of some codecs, which decides the
// keyframe flags. Only the parsers of H.264, HEVC and VP9 are supported (see
// `set_key_flags`).
bool has_supported_parser(AVStream* stream) {
  if (!av_stream_get_parser(stream)) {
    return true;
  }
  switch (stream->codecpar->codec_id) {
    case AV_CODEC_ID_H264:
    case AV_CODEC_ID_HEVC:
    case AV_CODEC_ID_VP9:
      return true;
    default:
      return false;
  }
}

// The index entries of the stream, if the index is complete and maps each
// sample once: the container is MP4 or MOV, every sample is in the index
// (no fragments, and no edit list that drops samples), and no sample is in
// the index twice (no edit list that repeats samples).
std::optional<std::vector<IndexEntry>> get_complete_index(
    const AVFormatContext* fmt_ctx,
    AVStream* stream) {
  if (!is_mp4(fmt_ctx) || !has_supported_parser(stream)) {
    return std::nullopt;
  }
  const int num_entries = get_num_index_entries(stream);
  if (num_entries <= 0 || stream->nb_frames != num_entries) {
    return std::nullopt;
  }
  std::vector<IndexEntry> ret;
  ret.reserve(num_entries);
  std::vector<int64_t> positions;
  positions.reserve(num_entries);
  for (int i = 0; i < num_entries; ++i) {
    const auto* entry = get_index_entry(stream, i);
    if (!entry || entry->pos < 0 || entry->size <= 0) {
      return std::nullopt;
    }
    ret.push_back(
        {entry->pos, entry->size, (entry->flags & AVINDEX_KEYFRAME) != 0});
    positions.push_back(entry->pos);
  }
  std::sort(positions.begin(), positions.end());
  if (std::adjacent_find(positions.begin(), positions.end()) !=
      positions.end()) {
    return std::nullopt;
  }
  return ret;
}

// Whether the VP9 parser flags the frame as a keyframe: a keyframe that is
// not a repeated frame (the bits after the frame marker and the profile).
bool is_vp9_keyframe(const PayloadBytes& bytes) {
  if (!bytes.size()) {
    throw std::runtime_error("An empty VP9 packet.");
  }
  const auto* p = bytes.at(0, (std::min)(bytes.size(), size_t{2}));
  const auto bit = [&](int i) {
    return static_cast<size_t>(i / 8) < bytes.size() &&
        ((p[i / 8] >> (7 - i % 8)) & 1);
  };
  int i = 2;
  int profile = bit(i) | (bit(i + 1) << 1);
  i += 2;
  if (profile == 3) {
    profile += bit(i++);
  }
  if (profile > 3) {
    throw std::runtime_error("An unsupported VP9 profile.");
  }
  if (bit(i++)) {
    return false;
  }
  return !bit(i);
}

// Whether the HEVC parser flags the access unit as a keyframe: its first
// slice of the base layer is an IRAP picture (BLA, IDR or CRA).
bool is_hevc_keyframe(const PayloadBytes& bytes, size_t length_size) {
  const auto size = bytes.size();
  size_t offset = 0;
  while (offset + length_size <= size) {
    const auto* prefix = bytes.at(offset, length_size);
    size_t length = 0;
    for (size_t i = 0; i < length_size; ++i) {
      length = (length << 8) | prefix[i];
    }
    offset += length_size;
    if (length < 2 || length > size - offset) {
      throw std::runtime_error("An invalid HEVC NAL unit.");
    }
    const auto* header = bytes.at(offset, 2);
    const int type = (header[0] >> 1) & 0x3f;
    const int layer = ((header[0] & 1) << 5) | (header[1] >> 3);
    if (layer == 0 && (type <= 9 || (type >= 16 && type <= 21))) {
      return type >= 16;
    }
    offset += length;
  }
  return false;
}

// The keyframe flags that demuxing gives. Without a parser, the flags of the
// index (the container). With a parser, the parser decides them from the
// payloads: the VP9 parser flags the keyframes of the frame headers, and the
// HEVC parser the IRAP pictures, which are read here. The H.264 parser flags
// IDR pictures, recovery points and I pictures with one reference frame. Of
// these, sample decoding splits only at IDR pictures, which it finds from
// the payloads (see `get_keyframe_groups`), so the flags of the index are
// kept for H.264.
void set_key_flags(
    VideoPackets& packets,
    const std::vector<IndexEntry>& entries,
    const PayloadSource& payload,
    const AVStream* stream) {
  const auto* par = stream->codecpar;
  const bool parser = av_stream_get_parser(stream) != nullptr;
  if (parser && par->codec_id == AV_CODEC_ID_HEVC &&
      !(par->extradata_size >= 23 && par->extradata[0] == 1)) {
    throw std::runtime_error("HEVC without the hvcC configuration.");
  }
  const auto& pkts = get_packets(packets.pkts);
  for (size_t i = 0; i < pkts.size(); ++i) {
    bool key = entries[i].key;
    if (parser && par->codec_id == AV_CODEC_ID_VP9) {
      key = is_vp9_keyframe(PayloadBytes{payload, i, pkts[i]->pos});
    } else if (parser && par->codec_id == AV_CODEC_ID_HEVC) {
      key = is_hevc_keyframe(
          PayloadBytes{payload, i, pkts[i]->pos}, (par->extradata[21] & 3) + 1);
    }
    pkts[i]->flags =
        (pkts[i]->flags & ~AV_PKT_FLAG_KEY) | (key ? AV_PKT_FLAG_KEY : 0);
  }
}

// Checks that skipping the payload did not change the packet: it matches the
// index entry, it is not encrypted, and (with a parser, which can compute a
// missing duration from the payload) its duration comes from the container.
void check_packet(
    const AVPacket* packet,
    const IndexEntry* entry,
    bool parser) {
  if (!entry || packet->pos != entry->pos || packet->size != entry->size) {
    throw std::runtime_error("The packets do not match the index.");
  }
  for (int i = 0; i < packet->side_data_elems; ++i) {
    if (packet->side_data[i].type == AV_PKT_DATA_ENCRYPTION_INFO) {
      throw std::runtime_error("The packets are encrypted.");
    }
  }
  if (parser && packet->duration <= 0) {
    throw std::runtime_error("A packet has no duration.");
  }
}

void read_metadata(
    AVFormatContext* fmt_ctx,
    int stream_index,
    const std::vector<IndexEntry>& entries,
    VideoPackets& packets,
    PayloadSource& payload) {
  auto* stream = fmt_ctx->streams[stream_index];
  while (true) {
    AVPacketPtr packet{CHECK_AVALLOCATE(av_packet_alloc())};
    const int errnum = av_read_frame(fmt_ctx, packet.get());
    if (errnum == AVERROR_EOF) {
      break;
    }
    CHECK_AVERROR_NUM(
        errnum, detail::format("Failed to read a packet. ({})", fmt_ctx->url))
    if (packet->stream_index != stream_index) {
      continue;
    }
    const auto k = payload.sizes.size();
    check_packet(
        packet.get(),
        k < entries.size() ? &entries[k] : nullptr,
        av_stream_get_parser(stream) != nullptr);
    payload.sizes.push_back(packet->size);
    av_buffer_unref(&packet->buf);
    packet->data = nullptr;
    packet->size = 0;
    push_packet(packets.pkts, packet.release());
  }
  if (payload.sizes.size() != entries.size()) {
    throw std::runtime_error("The packets do not match the index.");
  }
  // Without the stream-info probe at the opening, demuxing makes the parser
  // at the first read, so it is checked again.
  if (!has_supported_parser(stream)) {
    throw std::runtime_error("The parser of the codec is not supported.");
  }
}
} // namespace

std::optional<VideoPacketsPtr> demux_video_metadata(
    AVFormatContext* fmt_ctx,
    SamplingInterface& di,
    int stream_index) {
  TRACE_EVENT("demuxing", "detail::demux_video_metadata");
  auto* stream = fmt_ctx->streams[stream_index];
  const auto entries = get_complete_index(fmt_ctx, stream);
  if (!entries) {
    return std::nullopt;
  }
  for (int i = 0; i < static_cast<int>(fmt_ctx->nb_streams); ++i) {
    fmt_ctx->streams[i]->discard =
        i == stream_index ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
  }
  std::vector<int64_t> starts;
  starts.reserve(entries->size());
  int64_t end = 0;
  for (const auto& e : *entries) {
    starts.push_back(e.pos);
    end = (std::max)(end, e.pos + e.size);
  }

  auto ret = std::make_unique<VideoPackets>(
      fmt_ctx->url,
      stream_index,
      make_codec<MediaType::Video>(
          stream->codecpar,
          from_av(stream->time_base),
          from_av(av_guess_frame_rate(fmt_ctx, stream, nullptr))));
  auto payload = std::make_shared<PayloadSource>();
  payload->source = di.get_source();
  payload->sizes.reserve(entries->size());

  di.skip_reads(std::move(starts), end);
  try {
    read_metadata(fmt_ctx, stream_index, *entries, *ret, *payload);
  } catch (...) {
    di.skip_reads({}, 0);
    throw;
  }
  di.skip_reads({}, 0);
  set_key_flags(*ret, *entries, *payload, stream);
  ret->payload_source = std::move(payload);
  return ret;
}

} // namespace spdl::core::detail
