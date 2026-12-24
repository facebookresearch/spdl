/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/demuxer.h"
#include "libspdl/core/detail/format.h"
#include "libspdl/ffmpeg/detail/flac_packet.h"

#include <libspdl/core/rational_utils.h>

#include "libspdl/core/detail/env.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/payload_source.h"
#include "libspdl/ffmpeg/detail/png_stream_info.h"
#include "libspdl/ffmpeg/detail/rational.h"
#include "libspdl/ffmpeg/detail/stream_info.h"
#include "libspdl/ffmpeg/detail/vorbis_stream_info.h"
#include "libspdl/ffmpeg/detail/webp_stream_info.h"

#include <cstring>
#include <set>

#define POS_INF std::numeric_limits<double>::infinity()
#define NEG_INF -std::numeric_limits<double>::infinity()

namespace spdl::core::detail {
namespace {

// Seek to the last key frame at or before the timestamp.
// If the timestamp is before the start of the stream, the generic seek of
// FFmpeg (for example, for MP3) finds no key frame and fails.
// In this case, seek to the first key frame.
int seek_backward(AVFormatContext* fmt_ctx, int stream_index, int64_t ts) {
  int ret = av_seek_frame(fmt_ctx, stream_index, ts, AVSEEK_FLAG_BACKWARD);
  auto start = fmt_ctx->streams[stream_index]->start_time;
  if (ret < 0 && start != AV_NOPTS_VALUE && ts < start) {
    ret = av_seek_frame(fmt_ctx, stream_index, ts, 0);
  }
  return ret;
}

// `SPDL_SKIP_H264_PROBE=0` turns off `fill_stream_info_without_decoding`,
// so every input takes the stream-info probe. The value is read once.
bool probe_skip_enabled() {
  static const bool enabled = !is_turned_off_by_env("SPDL_SKIP_H264_PROBE");
  return enabled;
}

// `SPDL_SKIP_JPEG_PROBE=0` turns off `fill_jpeg_stream_info`. The value is
// read once.
bool jpeg_probe_skip_enabled() {
  static const bool enabled = !is_turned_off_by_env("SPDL_SKIP_JPEG_PROBE");
  return enabled;
}

// `SPDL_SKIP_PNG_PROBE=0` turns off `fill_png_stream_info`. The value is read
// once.
bool png_probe_skip_enabled() {
  static const bool enabled = !is_turned_off_by_env("SPDL_SKIP_PNG_PROBE");
  return enabled;
}

// `SPDL_SKIP_WEBP_PROBE=0` turns off `fill_webp_stream_info`. The value is
// read once.
bool webp_probe_skip_enabled() {
  static const bool enabled = !is_turned_off_by_env("SPDL_SKIP_WEBP_PROBE");
  return enabled;
}

// `SPDL_SKIP_VORBIS_PROBE=0` turns off `fill_vorbis_stream_info`. The value
// is read once.
bool vorbis_probe_skip_enabled() {
  static const bool enabled = !is_turned_off_by_env("SPDL_SKIP_VORBIS_PROBE");
  return enabled;
}

void find_stream_info(AVFormatContext* fmt_ctx) {
  TRACE_EVENT("demuxing", "avformat_find_stream_info");
  CHECK_AVERROR(
      avformat_find_stream_info(fmt_ctx, nullptr),
      detail::format("Failed to find stream information: {}.", fmt_ctx->url))
}

// Reads the audio and video streams, and discards the others.
void enable_media_streams(AVFormatContext* fmt_ctx) {
  for (int i = 0; i < static_cast<int>(fmt_ctx->nb_streams); ++i) {
    switch (fmt_ctx->streams[i]->codecpar->codec_type) {
      case AVMEDIA_TYPE_AUDIO:
      case AVMEDIA_TYPE_VIDEO:
        fmt_ctx->streams[i]->discard = AVDISCARD_DEFAULT;
        break;
      default:
        fmt_ctx->streams[i]->discard = AVDISCARD_ALL;
    }
  }
}

// Returns the index of the stream whose codec parameters were filled without
// the probe, or -1 when the probe ran.
int init_fmt_ctx(AVFormatContext* fmt_ctx, const StreamInfoProbe& probe) {
  int filled_stream = -1;
  if (probe_skip_enabled()) {
    TRACE_EVENT("demuxing", "fill_stream_info_without_decoding");
    filled_stream = fill_stream_info_without_decoding(fmt_ctx);
  }
  if (filled_stream < 0 && jpeg_probe_skip_enabled()) {
    TRACE_EVENT("demuxing", "fill_jpeg_stream_info");
    filled_stream = fill_jpeg_stream_info(fmt_ctx);
  }
  if (filled_stream < 0 && png_probe_skip_enabled()) {
    TRACE_EVENT("demuxing", "fill_png_stream_info");
    filled_stream = fill_png_stream_info(fmt_ctx);
  }
  if (filled_stream < 0 && webp_probe_skip_enabled()) {
    TRACE_EVENT("demuxing", "fill_webp_stream_info");
    filled_stream = fill_webp_stream_info(fmt_ctx);
  }
  if (filled_stream < 0 && vorbis_probe_skip_enabled()) {
    TRACE_EVENT("demuxing", "fill_vorbis_stream_info");
    filled_stream = fill_vorbis_stream_info(fmt_ctx);
  }
  if (filled_stream < 0) {
    probe(fmt_ctx);
  }
  enable_media_streams(fmt_ctx);
  return filled_stream;
}

void enable_for_stream(AVFormatContext* fmt_ctx, const std::set<int>& indices) {
  for (auto i : indices) {
    if (i < 0 || static_cast<int>(fmt_ctx->nb_streams) <= i) {
      SPDL_FAIL(
          detail::format(
              "Stream index must be in range of [0, {}). Found: {}",
              fmt_ctx->nb_streams,
              i));
    }
    auto t = fmt_ctx->streams[i]->codecpar->codec_type;
    if (!(t == AVMEDIA_TYPE_AUDIO || t == AVMEDIA_TYPE_VIDEO)) {
      SPDL_FAIL(
          detail::format(
              "Only audio/video streams are supported. Stream index {} is {}.",
              i,
              av_get_media_type_string(t)));
    }
  }
  // Disable other streams
  for (int i = 0; i < static_cast<int>(fmt_ctx->nb_streams); ++i) {
    if (indices.contains(i)) {
      fmt_ctx->streams[i]->discard = AVDISCARD_DEFAULT;
    } else {
      fmt_ctx->streams[i]->discard = AVDISCARD_ALL;
    }
  }
}

} // namespace

DemuxerImpl::DemuxerImpl(DataInterfacePtr di)
    : DemuxerImpl(std::move(di), &find_stream_info) {}

DemuxerImpl::DemuxerImpl(DataInterfacePtr di, StreamInfoProbe probe)
    : di_(std::move(di)), probe_(std::move(probe)) {
  fmt_ctx_ = di_->get_fmt_ctx();
  filled_stream_ = init_fmt_ctx(fmt_ctx_, probe_);
}

DemuxerImpl::DemuxerImpl(
    std::string_view data,
    JpegStreamParameters params,
    std::string url,
    std::function<DataInterfacePtr()> open)
    : open_(std::move(open)),
      jpeg_data_(data),
      jpeg_(params),
      jpeg_url_(std::move(url)),
      probe_(&find_stream_info) {}

AVFormatContext* DemuxerImpl::fmt() const {
  if (!fmt_ctx_) {
    di_ = open_();
    fmt_ctx_ = di_->get_fmt_ctx();
    filled_stream_ = init_fmt_ctx(fmt_ctx_, probe_);
    if (jpeg_read_) {
      // The image was read, as if libavformat had read it.
      avio_seek(fmt_ctx_->pb, 0, SEEK_END);
      packets_read_ = true;
    }
  }
  return fmt_ctx_;
}

ImagePacketsPtr DemuxerImpl::demux_single_jpeg() {
  TRACE_EVENT("demuxing", "detail::demux_single_jpeg");
  jpeg_read_ = true;
  // The stream of `jpeg_pipe`, with the parameters of
  // `fill_jpeg_stream_info`.
  AVCodecParametersPtr par{CHECK_AVALLOCATE(avcodec_parameters_alloc())};
  par->codec_type = AVMEDIA_TYPE_VIDEO;
  par->codec_id = AV_CODEC_ID_MJPEG;
  par->format = jpeg_->format;
  par->width = jpeg_->width;
  par->height = jpeg_->height;
  par->profile = jpeg_->profile;
  par->sample_aspect_ratio = jpeg_->sample_aspect_ratio;
  par->bits_per_raw_sample = 8;
  par->color_range = AVCOL_RANGE_JPEG;
  par->color_space = AVCOL_SPC_BT470BG;
  par->chroma_location = AVCHROMA_LOC_CENTER;
  // `image2pipe`'s default frame rate.
  constexpr AVRational kFrameRate{25, 1};
  constexpr AVRational kTimeBase{1, 25};
  auto ret = std::make_unique<ImagePackets>(
      jpeg_url_,
      0,
      make_codec<MediaType::Image>(
          par.get(), from_av(kTimeBase), from_av(kFrameRate)));
  AVPacketPtr pkt{CHECK_AVALLOCATE(av_packet_alloc())};
  const auto size = static_cast<int>(jpeg_data_.size());
  CHECK_AVERROR(av_new_packet(pkt.get(), size), "Failed to allocate a packet.")
  std::memcpy(pkt->data, jpeg_data_.data(), jpeg_data_.size());
  pkt->pts = 0;
  pkt->dts = 0;
  pkt->duration = 1;
  pkt->pos = 0;
  pkt->flags |= AV_PKT_FLAG_KEY;
  detail::push_packet(ret->pkts, pkt.release());
  return ret;
}

void DemuxerImpl::ensure_stream_info(int stream_index) const {
  // `stream_index < 0` needs the information of all the streams, which the
  // filled stream has when it is the only stream.
  if (filled_stream_ < 0 || stream_index == filled_stream_ ||
      (stream_index < 0 && fmt()->nb_streams == 1)) {
    return;
  }
  // Run the probe as at the opening: from the first sample, on all the media
  // streams. Reading packets moved the read position and discarded the
  // streams that were not read.
  if (packets_read_) {
    TRACE_EVENT("demuxing", "av_seek_frame");
    const auto* entry = get_index_entry(fmt()->streams[filled_stream_], 0);
    CHECK_AVERROR(
        av_seek_frame(
            fmt(),
            filled_stream_,
            entry ? entry->timestamp : 0,
            AVSEEK_FLAG_BACKWARD),
        "Failed to seek to the start of {}.",
        fmt()->url)
  }
  enable_media_streams(fmt());
  probe_(fmt());
  filled_stream_ = -1;
}

DemuxerImpl::~DemuxerImpl() {
  TRACE_EVENT("demuxing", "Demuxer::~Demuxer");
  di_.reset();
  // Technically, this is not necessary, but doing it here puts
  // the destruction of AVFormatContext under ~StreamingDemuxe, which
  // makes the trace easier to interpret.
}

template <MediaType media>
Codec<media> DemuxerImpl::get_default_codec() const {
  int i = get_default_stream_index(media);
  AVStream* stream = fmt()->streams[i];
  auto frame_rate = av_guess_frame_rate(fmt(), stream, nullptr);
  return make_codec<media>(
      stream->codecpar, from_av(stream->time_base), from_av(frame_rate));
}

template Codec<MediaType::Audio>
DemuxerImpl::get_default_codec<MediaType::Audio>() const;
template Codec<MediaType::Video>
DemuxerImpl::get_default_codec<MediaType::Video>() const;
template Codec<MediaType::Image>
DemuxerImpl::get_default_codec<MediaType::Image>() const;

template <MediaType media>
int DemuxerImpl::get_default_stream_index() const {
  enum AVMediaType t = []() {
    if constexpr (media == MediaType::Audio) {
      return AVMEDIA_TYPE_AUDIO;
    }
    if constexpr (media == MediaType::Video || media == MediaType::Image) {
      return AVMEDIA_TYPE_VIDEO;
    }
    SPDL_FAIL_INTERNAL("Unexpected media type.");
  }();
  if (t != AVMEDIA_TYPE_VIDEO) {
    ensure_stream_info(-1);
  }
  int i = av_find_best_stream(fmt(), t, -1, -1, nullptr, 0);
  CHECK_AVERROR_NUM(
      i, detail::format("Failed to find an audio stream in {}", fmt()->url))
  ensure_stream_info(i);
  return i;
}

template int DemuxerImpl::get_default_stream_index<MediaType::Audio>() const;
template int DemuxerImpl::get_default_stream_index<MediaType::Video>() const;
template int DemuxerImpl::get_default_stream_index<MediaType::Image>() const;

bool DemuxerImpl::has_audio() const {
  for (int i = 0; i < static_cast<int>(fmt()->nb_streams); ++i) {
    if (AVMEDIA_TYPE_AUDIO == fmt()->streams[i]->codecpar->codec_type) {
      return true;
    }
  }
  return false;
}

int DemuxerImpl::get_default_stream_index(MediaType media) const {
  AVMediaType type = [&]() {
    switch (media) {
      case MediaType::Audio:
        return AVMEDIA_TYPE_AUDIO;
      case MediaType::Image:
        [[fallthrough]];
      case MediaType::Video:
        return AVMEDIA_TYPE_VIDEO;
      default:;
    }
    SPDL_FAIL("Unexpected media type.");
  }();
  if (type != AVMEDIA_TYPE_VIDEO) {
    ensure_stream_info(-1);
  }
  int idx;
  {
    TRACE_EVENT("demuxing", "av_find_best_stream");
    idx = av_find_best_stream(fmt(), type, -1, -1, nullptr, 0);
  }
  if (idx < 0) {
    SPDL_FAIL(
        detail::format(
            "No {} stream was found in {}.",
            av_get_media_type_string(type),
            fmt()->url));
  }
  ensure_stream_info(idx);
  return idx;
}
Generator<AVPacketPtr> DemuxerImpl::demux(
    int stream_index,
    std::optional<Rational> seek_time) {
  if (seek_time && stream_index >= 0) {
    auto tb = fmt()->streams[stream_index]->time_base;
    auto t = av_rescale(seek_time->num, tb.den, seek_time->den * tb.num);
    auto start = to_double(*seek_time);
    {
      TRACE_EVENT("demuxing", "av_seek_frame");
      CHECK_AVERROR(
          seek_backward(fmt(), stream_index, t - 1),
          "Failed to seek to the timestamp {} ({}/{}) [sec]",
          start,
          seek_time->num,
          seek_time->den);
    }
  }

  int errnum = 0;
  bool is_first_packet = (seek_time && stream_index >= 0);
  packets_read_ = true;

  while (errnum >= 0) {
    AVPacketPtr packet{CHECK_AVALLOCATE(av_packet_alloc())};
    {
      TRACE_EVENT("demuxing", "av_read_frame");
      errnum = av_read_frame(fmt(), packet.get());
    }
    if (errnum < 0 && errnum != AVERROR_EOF) {
      CHECK_AVERROR_NUM(
          errnum, detail::format("Failed to read a packet. ({})", fmt()->url))
    }
    if (errnum == AVERROR_EOF) {
      break;
    }

    // Handle RASL frames on best-effort basis
    //
    // RASL (Random Access Skipped Leading) frames in HEVC (H.265) refers to
    // special pictures that appear after a key random access point
    // (like a CRA picture) but depend on pictures that come before the random
    // access point in coding order, making them undecodable if you start from
    // the CRA picture; they are typically skipped during playback to enable
    // clean, immediate starts at CRA points, unlike RADL (Random Access
    // Decodable Leading) pictures which are decodable.
    //
    // Here, if the first packet has PTS higher than seek time, it might be
    // RASL. So we seek again using DTS - 1
    if (is_first_packet) {
      is_first_packet = false;
      auto tb = fmt()->streams[stream_index]->time_base;
      auto t = av_rescale(seek_time->num, tb.den, seek_time->den * tb.num);

      // If packet PTS is higher than seek time, it might be RASL.
      // seek again using DTS - 1
      if (packet->pts > t) {
        auto dts_seek_target = packet->dts - 1;
        {
          TRACE_EVENT("demuxing", "av_seek_frame (retry)");
          CHECK_AVERROR(
              seek_backward(fmt(), stream_index, dts_seek_target),
              "Failed to seek to DTS-based timestamp {} [{}/{}]",
              dts_seek_target,
              tb.den,
              tb.num);
        }
        // Continue to read from the new position
        continue;
      }
    }

    co_yield std::move(packet);
  }
}

Generator<AVPacketPtr> DemuxerImpl::demux_window(
    AVStream* stream,
    const Rational end,
    std::optional<BSFImpl>& filter,
    std::optional<Rational> seek_time) {
  for (auto&& packet : this->demux(stream->index, seek_time)) {
    if (packet->stream_index != stream->index) {
      continue;
    }
    if (!filter) {
      auto pts = to_rational(packet->pts, from_av(stream->time_base));
      if (av_cmp_q(to_av(pts), to_av(end)) >= 0) {
        co_return;
      }
      co_yield std::move(packet);
    } else {
      for (auto&& filtered : filter->filter(packet.get())) {
        auto pts = to_rational(filtered->pts, from_av(stream->time_base));
        if (av_cmp_q(to_av(pts), to_av(end)) >= 0) {
          co_return;
        }
        co_yield std::move(filtered);
      }
    }
  }
}

template <MediaType media>
PacketsPtr<media> DemuxerImpl::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf) {
  TRACE_EVENT("demuxing", "detail::demux_window");
  if constexpr (media == MediaType::Image) {
    if (jpeg_ && !fmt_ctx_ && !jpeg_read_ && !window && !bsf) {
      return demux_single_jpeg();
    }
  }

  auto index = get_default_stream_index(media);
  enable_for_stream(fmt(), {index});
  auto* stream = fmt()->streams[index];

  std::optional<Rational> seek_time = std::nullopt;
  if (window) {
    seek_time = std::get<0>(*window);
  }

  auto filter = bsf ? std::optional<BSFImpl>{BSFImpl{
                          *bsf, stream->codecpar, stream->time_base}}
                    : std::nullopt;

  auto ret = std::make_unique<Packets<media>>(
      fmt()->url,
      stream->index,
      make_codec<media>(
          bsf ? filter->get_output_codec_par() : stream->codecpar,
          // Bit stream filters keep the timestamps, as in `BSF::get_codec`.
          from_av(stream->time_base),
          from_av(av_guess_frame_rate(fmt(), stream, nullptr))),
      window);

  if constexpr (media == MediaType::Audio) {
    if (auto data = di_->get_data(); data && !window && !bsf) {
      if (auto pkt = make_flac_packet(*data, fmt_ctx_, stream)) {
        detail::push_packet(ret->pkts, pkt.release());
        // The stream is read, as after reading all its packets.
        avio_seek(fmt_ctx_->pb, 0, SEEK_END);
        packets_read_ = true;
        return ret;
      }
    }
  }

  Rational end = {1, 0};
  if (window) {
    end = std::get<1>(*window);
    if constexpr (media == MediaType::Video) {
      // Note:
      // Since the video frames can be non-chronological order,
      // we add small margin to the end
      end = from_av(av_add_q(to_av(end), {3, 10}));
    }
  }
  for (auto&& packet : this->demux_window(stream, end, filter, seek_time)) {
    detail::push_packet(ret->pkts, packet.release());
  }
  return ret;
}

template PacketsPtr<MediaType::Audio> DemuxerImpl::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf);

template PacketsPtr<MediaType::Video> DemuxerImpl::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf);

template PacketsPtr<MediaType::Image> DemuxerImpl::demux_window(
    const std::optional<TimeWindow>& window,
    const std::optional<std::string>& bsf);

VideoPacketsPtr DemuxerImpl::demux_video_for_sampling() {
  auto* di = dynamic_cast<SamplingInterface*>(di_.get());
  if (!di) {
    return demux_window<MediaType::Video>();
  }
  const auto index = get_default_stream_index(MediaType::Video);
  packets_read_ = true;
  try {
    if (auto packets = demux_video_metadata(fmt(), *di, index)) {
      return std::move(*packets);
    }
  } catch (const std::runtime_error& e) {
    // Packets were read: demux all the packets with a new demuxer.
    SPDL_VLOG(1) << "Demuxing all the packets of " << fmt()->url << ": "
                 << e.what();
    DemuxerImpl demuxer{di->reopen()};
    return demuxer.demux_window<MediaType::Video>();
  }
  return demux_window<MediaType::Video>();
}

namespace {
AnyPackets
mk_packets(AVStream* stream, const char* src, std::vector<AVPacketPtr>&& pkts) {
  switch (stream->codecpar->codec_type) {
    case AVMEDIA_TYPE_AUDIO: {
      auto ret = std::make_unique<AudioPackets>(
          src, stream->index, from_av(stream->time_base));
      for (auto& p : pkts) {
        detail::push_packet(ret->pkts, p.release());
      }
      return ret;
    }
    case AVMEDIA_TYPE_VIDEO: {
      auto ret = std::make_unique<VideoPackets>(
          src, stream->index, from_av(stream->time_base));
      for (auto& p : pkts) {
        detail::push_packet(ret->pkts, p.release());
      }
      return ret;
    }
    default:;
  }
  SPDL_FAIL(
      detail::format(
          "Unexpected media type was provided: {}",
          av_get_media_type_string(stream->codecpar->codec_type)));
}
} // namespace

Generator<std::map<int, AnyPackets>> DemuxerImpl::streaming_demux(
    // NOLINTNEXTLINE(facebook-hte-ConstantArgumentPassByValue): coroutine copy
    const std::set<int> stream_indices,
    int num_packets,
    double duration) {
  if (num_packets <= 0 && duration <= 0) {
    SPDL_FAIL("Either `duration` or `num_packets` must be specified.");
  }
  if (num_packets > 0 && duration > 0) {
    SPDL_FAIL("Only one of `duration` or `num_packets` can be specified.");
  }

  for (auto i : stream_indices) {
    ensure_stream_info(i);
  }
  enable_for_stream(fmt(), stream_indices);
  std::map<int, AnyPackets> ret;

  // Some samples can start from negative PTS, like -0.023, so we use much
  // bigger number.
  double t0 = -100;

#define YIELD                        \
  co_yield std::move(ret);           \
  ret = std::map<int, AnyPackets>{}; \
  t0 = pts

  for (auto&& packet : this->demux()) {
    auto i = packet->stream_index;
    auto* stream = fmt()->streams[i];
    double pts =
        to_double(to_rational(packet->pts, from_av(stream->time_base)));
    if (t0 < -99) {
      t0 = pts;
    }

    if (duration > 0 && (pts - t0 > duration)) {
      YIELD;
    }

    if (stream_indices.contains(i)) {
      if (!ret.contains(i)) {
        ret.emplace(i, mk_packets(stream, fmt()->url, {}));
      }
      std::visit(
          [&](auto& v) { detail::push_packet(v->pkts, packet.release()); },
          ret[i]);
      int num_pkts = std::visit(
          [&](auto& v) -> int { return static_cast<int>(v->pkts.size()); },
          ret[i]);
      if (num_packets > 0 && num_pkts >= num_packets) {
        YIELD;
      }
    }
  }
  if (ret.size()) {
    co_yield std::move(ret);
  }
}

} // namespace spdl::core::detail
