/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/decoder.h"
#include "libspdl/core/detail/logging.h"

#include <libspdl/core/rational_utils.h>
#include <libspdl/ffmpeg/packet_utils.h>
#include <libspdl/ffmpeg/utils.h>

#include "libspdl/core/detail/tracing.h"
#include "libspdl/ffmpeg/detail/codec_context_release.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/conversion.h"
#include "libspdl/ffmpeg/detail/ctx_utils.h"
#include "libspdl/ffmpeg/detail/direct_conversion.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/png_decoder.h"
#include "libspdl/ffmpeg/detail/rational.h"
#include "libspdl/ffmpeg/detail/wrappers.h"

#include <algorithm>
#include <charconv>
#include <string_view>

namespace spdl::core::detail {
namespace {
Generator<AVPacket*> _stream_packet(
    const std::vector<AVPacket*>& packets,
    bool flush) {
  for (auto& packet : packets) {
    co_yield packet;
  }
  if (flush) {
    co_yield nullptr;
  }
}

#define TS(OBJ, BASE) (static_cast<double>(OBJ->pts) * BASE.num / BASE.den)

Generator<AVFramePtr> _decode_packet(
    AVCodecContextPtr& codec_ctx,
    AVPacket* packet,
    bool flush_null) {
  SPDL_VLOG(9)
      << ((!packet) ? detail::format(" -- flush decoder")
                    : detail::format(
                          "{:21s} {:.3f} ({})",
                          " -- packet:",
                          TS(packet, codec_ctx->pkt_timebase),
                          packet->pts));

  int errnum;

  {
    TRACE_EVENT("decoding", "avcodec_send_packet");
    errnum = avcodec_send_packet(codec_ctx.get(), packet);
  }
  if (errnum < 0) {
    SPDL_LOG(WARNING) << av_error(errnum, "Failed to pass a frame to decoder.");
    co_return;
  }

  while (errnum >= 0) {
    auto frame = AVFramePtr{CHECK_AVALLOCATE(av_frame_alloc())};

    {
      TRACE_EVENT("decoding", "avcodec_receive_frame");
      errnum = avcodec_receive_frame(codec_ctx.get(), frame.get());
    }

    switch (errnum) {
      case AVERROR(EAGAIN):
        co_return;
      case AVERROR_EOF: {
        if (flush_null) {
          co_yield nullptr;
        }
        co_return;
      }
      default: {
        if (errnum < 0) {
          SPDL_LOG(WARNING) << av_error(errnum, "Failed to decode a packet.");
          co_return;
        }

        SPDL_VLOG(9) << detail::format(
            "{:21s} {:.3f} ({})",
            " --- raw frame:",
            TS(frame, codec_ctx->pkt_timebase),
            frame->pts);

        co_yield std::move(frame);
      }
    }
  }
}

#undef TS

// With `direct`, the frames that `convert_to_rgb24` converts are converted
// with it instead of the filter graph.
Generator<AVFramePtr> decode_packets(
    AVCodecContextPtr& codec_ctx,
    const std::vector<AVPacket*>& packets,
    std::optional<FilterGraphImpl>& filter,
    bool flush,
    std::optional<ChromaUpsamplingMode> direct = std::nullopt) {
  for (auto* packet : _stream_packet(packets, flush)) {
    if (!filter) {
      for (auto&& frame : _decode_packet(codec_ctx, packet, false)) {
        co_yield std::move(frame);
      }
    } else {
      for (auto&& frame : _decode_packet(codec_ctx, packet, !packet)) {
        if (frame && direct && can_convert_to_rgb24(frame.get(), *direct)) {
          co_yield convert_to_rgb24(frame.get(), *direct);
          continue;
        }
        for (auto&& filtered : filter->filter(frame.get())) {
          co_yield std::move(filtered);
        }
      }
    }
  }
}
} // namespace

////////////////////////////////////////////////////////////////////////////////
// DecoderImpl
////////////////////////////////////////////////////////////////////////////////

namespace {
// Whether the buffer source of `filter_desc` (`buffer=...,...`) has the time
// base `time_base`, written as `time_base=N/D`.
bool has_source_time_base(
    const std::string& filter_desc,
    AVRational time_base) {
  constexpr std::string_view key = "time_base=";
  const auto args = std::string_view{filter_desc}.substr(
      0, (std::min)(filter_desc.find(','), filter_desc.size()));
  for (size_t pos = args.find(key); pos != std::string_view::npos;
       pos = args.find(key, pos + 1)) {
    if (pos == 0 || (args[pos - 1] != '=' && args[pos - 1] != ':')) {
      continue;
    }
    const auto value = args.substr(pos + key.size());
    const auto end = (std::min)(value.find(':'), value.size());
    int num = 0, den = 0;
    const auto slash = value.find('/');
    if (slash == std::string_view::npos || slash > end) {
      return false;
    }
    const auto* first = value.data();
    const auto [p1, e1] = std::from_chars(first, first + slash, num);
    const auto [p2, e2] = std::from_chars(first + slash + 1, first + end, den);
    return e1 == std::errc{} && e2 == std::errc{} && p1 == first + slash &&
        p2 == first + end && num == time_base.num && den == time_base.den;
  }
  return false;
}

// The filter graph of an image decoder is built on first use when it only
// converts the pixel format to RGB24, and its output time base is that of
// the decoded frames, so that the decoder outputs the same time base without
// it.
template <MediaType media>
bool is_lazy_filter_graph(
    const std::optional<std::string>& filter_desc,
    AVRational time_base) {
  return media == MediaType::Image && filter_desc &&
      is_rgb24_conversion(*filter_desc) &&
      has_source_time_base(*filter_desc, time_base);
}

std::optional<FilterGraphImpl> make_filter_graph(
    const std::optional<std::string>& filter_desc,
    bool lazy) {
  if (!filter_desc || lazy) {
    return std::nullopt;
  }
  return std::optional<FilterGraphImpl>{std::in_place, *filter_desc};
}
} // namespace

template <MediaType media>
DecoderImpl<media>::DecoderImpl(
    const Codec<media>& codec,
    const std::optional<DecodeConfig>& cfg,
    const std::optional<std::string>& filter_desc)
    : codec_ctx_([this, &codec, &cfg]() {
        static const std::optional<std::string> default_decoder = std::nullopt;
        static const std::optional<OptionDict> empty_option = std::nullopt;
        const auto* params = detail::get_codecpar(codec);
        const auto& decoder = cfg ? cfg->decoder : default_decoder;
        const auto& options = cfg ? cfg->decoder_options : empty_option;
        if (media == MediaType::Image &&
            is_reusable_mjpeg_decoder(params, decoder, options)) {
          mjpeg_.emplace();
          return get_mjpeg_decoder(params, codec.get_time_base(), *mjpeg_);
        }
        return get_decode_codec_ctx_ptr(
            params, codec.get_time_base(), decoder, options);
      }()),
      skip_frame_(codec_ctx_->skip_frame),
      filter_desc_(filter_desc),
      lazy_filter_graph_(
          is_lazy_filter_graph<media>(filter_desc, codec_ctx_->pkt_timebase)),
      filter_graph_(make_filter_graph(filter_desc, lazy_filter_graph_)),
      chroma_(cfg ? cfg->chroma_upsampling : ChromaUpsamplingMode::Bilinear),
      direct_(
          media == MediaType::Video && filter_desc &&
                  is_rgb24_conversion(*filter_desc)
              ? std::optional{chroma_}
              : std::nullopt) {}

template <MediaType media>
DecoderImpl<media>::~DecoderImpl() {
  if (mjpeg_) {
    put_mjpeg_decoder(std::move(codec_ctx_), *mjpeg_);
    return;
  }
  release_codec_context(std::move(codec_ctx_));
}

template <MediaType media>
void DecoderImpl<media>::reset() {
  avcodec_flush_buffers(codec_ctx_.get());
  codec_ctx_->skip_frame = static_cast<AVDiscard>(skip_frame_);
  filter_graph_ = make_filter_graph(filter_desc_, lazy_filter_graph_);
}

template <MediaType media>
Rational DecoderImpl<media>::get_output_time_base() const {
  if (filter_graph_) {
    return filter_graph_->get_sink_time_base();
  }
  // Decoded frames keep the packets' timestamps. A decoder does not set
  // `time_base`. (A filter graph that is not built yet outputs this time
  // base.)
  return from_av(codec_ctx_->pkt_timebase);
}

// For audio and image.
// Note: when decoding audio with timestamp, we rely on `atrim` filter
// for handling timestamp.
// This is handled through high-level Python interface.
namespace {
template <MediaType media>
FramesPtr<media> decode_all(
    AVCodecContextPtr& codec_ctx,
    const Packets<media>& packets,
    std::optional<FilterGraphImpl>& filter,
    Rational time_base,
    int num_frames,
    std::optional<ChromaUpsamplingMode> direct) {
  auto ret = std::make_unique<Frames<media>>(packets.id, time_base);
  int num_yielded = 0;
  for (auto&& frame : detail::decode_packets(
           codec_ctx,
           detail::get_packets(packets.pkts),
           filter,
           true,
           direct)) {
    ret->push_back(frame.release());
    num_yielded += 1;
    if (num_frames > 0 && num_yielded >= num_frames) {
      break;
    }
  }
  return ret;
}
} // namespace

template <MediaType media>
FramesPtr<media> DecoderImpl<media>::decode_packets(
    PacketsPtr<media> packets,
    int num_frames) {
  return decode_all(
      codec_ctx_,
      *packets,
      filter_graph_,
      get_output_time_base(),
      num_frames,
      direct_);
}

namespace {
// Decode the first frame of an image. The input can have more frames (for
// example, two JPEG images in a row, or an animated PNG): decoding stops at
// the first frame, as when the file of such an image is decoded. When the
// filter graph only converts the pixel format to RGB24 (`direct`), the frame
// that `convert_to_rgb24` converts goes to `convert`, an RGB24 frame (which
// the filter graph outputs as it is) goes to `sink`, and only the others
// take the filter graph. `sink` takes the frame of the filter graph (or the
// decoded frame, without a filter graph).
template <typename Convert, typename Sink>
void decode_image(
    AVCodecContextPtr& codec_ctx,
    const std::vector<AVPacket*>& packets,
    const std::optional<std::string>& filter_desc,
    std::optional<FilterGraphImpl>& filter,
    bool direct,
    ChromaUpsamplingMode chroma,
    Convert&& convert,
    Sink&& sink) {
  auto done = [] { return true; };
  if (!direct) {
    for (auto&& frame : decode_packets(codec_ctx, packets, filter, true)) {
      sink(std::move(frame));
      if (done()) {
        return;
      }
    }
    return;
  }
  std::optional<FilterGraphImpl> no_filter;
  bool filtered = false;
  for (auto&& frame : decode_packets(codec_ctx, packets, no_filter, true)) {
    if (can_convert_to_rgb24(frame.get(), chroma)) {
      convert(frame.get());
      if (done()) {
        return;
      }
      continue;
    }
    if (frame->format == AV_PIX_FMT_RGB24 && !filtered) {
      sink(std::move(frame));
      if (done()) {
        return;
      }
      continue;
    }
    if (!filter) {
      filter.emplace(*filter_desc);
    }
    filtered = true;
    for (auto&& out : filter->filter(frame.get())) {
      sink(std::move(out));
      if (done()) {
        return;
      }
    }
  }
  if (filtered) {
    for (auto&& out : filter->filter(nullptr)) {
      sink(std::move(out));
      if (done()) {
        return;
      }
    }
  }
}
} // namespace

// Specialization for image (see `decode_image`).
template <>
ImageFramesPtr DecoderImpl<MediaType::Image>::decode_packets(
    ImagePacketsPtr packets,
    int /*num_frames*/) {
  const auto skipped = mjpeg_
      ? prepare_mjpeg_decoder(
            codec_ctx_, *mjpeg_, detail::get_packets(packets->pkts))
      : SkippedHuffmanTables{};
  auto ret = std::make_unique<ImageFrames>(packets->id, get_output_time_base());
  decode_image(
      codec_ctx_,
      detail::get_packets(packets->pkts),
      filter_desc_,
      filter_graph_,
      filter_desc_ && is_rgb24_conversion(*filter_desc_),
      chroma_,
      [&](const AVFrame* frame) {
        ret->push_back(convert_to_rgb24(frame, chroma_).release());
      },
      [&](AVFramePtr frame) { ret->push_back(frame.release()); });
  if (mjpeg_) {
    mark_mjpeg_decoded(*mjpeg_);
  }
  return ret;
}

// Specialization for video.
// For video we want to ensure the half-open range.
// Originally we used `trim` filter like how audio is processed above,
// but this was not properly handling the half-open range, so we have
// specialization for video.
template <MediaType media>
template <typename Sink>
void DecoderImpl<media>::decode_window(
    PacketsPtr<media> packets,
    int num_frames,
    Sink&& sink,
    bool raw)
  requires VideoMedia<media>
{
  std::optional<FilterGraphImpl> no_filter;
  auto tb = raw ? from_av(codec_ctx_->pkt_timebase) : get_output_time_base();
  Rational s{}, e{};
  if (packets->timestamp) {
    std::tie(s, e) = *(packets->timestamp);
  }
  int num_yielded = 0;
  for (auto&& frame : detail::decode_packets(
           codec_ctx_,
           detail::get_packets(packets->pkts),
           raw ? no_filter : filter_graph_,
           true,
           raw ? std::nullopt : direct_)) {
    // For video, we manualy apply timestamps.
    if (packets->timestamp && frame &&
        !is_within_window(to_rational(frame->pts, tb), s, e)) {
      continue;
    }
    sink(std::move(frame));
    num_yielded += 1;
    if (num_frames > 0 && num_yielded >= num_frames) {
      break;
    }
  }
}

template <>
VideoFramesPtr DecoderImpl<MediaType::Video>::decode_packets(
    VideoPacketsPtr packets,
    int num_frames) {
  auto ret = std::make_unique<VideoFrames>(packets->id, get_output_time_base());
  decode_window(std::move(packets), num_frames, [&](AVFramePtr frame) {
    ret->push_back(frame.release());
  });
  return ret;
}

template <MediaType media>
CPUBufferPtr DecoderImpl<media>::decode_png_to_buffer(
    const Packets<media>& packets,
    VideoBufferWriter& writer) {
  const auto& pkts = detail::get_packets(packets.pkts);
  if (codec_ctx_->codec_id != AV_CODEC_ID_PNG || pkts.size() != 1 ||
      !filter_desc_ || !is_rgb24_conversion(*filter_desc_) ||
      !is_native_png_enabled()) {
    return nullptr;
  }
  const auto* pkt = pkts[0];
  const auto image = parse_png({pkt->data, static_cast<size_t>(pkt->size)});
  // For broken image data, FFmpeg's decoder reports the error.
  if (!image || !inflate_png(*image)) {
    return nullptr;
  }
  int align = 1;
  if (auto* dst = writer.next(
          AV_PIX_FMT_RGB24,
          static_cast<int>(image->width),
          static_cast<int>(image->height),
          pkt->pts,
          nullptr,
          align)) {
    write_png_rgb24(*image, dst, ptrdiff_t{3} * image->width);
  }
  auto ret = writer.finish(get_output_time_base());
  ret->shape.erase(ret->shape.begin());
  return ret;
}

template <MediaType media>
CPUBufferPtr DecoderImpl<media>::decode_packets_to_buffer(
    PacketsPtr<media> packets,
    int num_frames,
    std::shared_ptr<CPUStorage> storage)
  requires VisualMedia<media>
{
  if constexpr (media == MediaType::Image) {
    const auto skipped = mjpeg_
        ? prepare_mjpeg_decoder(
              codec_ctx_, *mjpeg_, detail::get_packets(packets->pkts))
        : SkippedHuffmanTables{};
    // The frame is converted straight into the buffer (see `decode_image`).
    VideoBufferWriter writer{1, std::move(storage)};
    if (auto ret = decode_png_to_buffer(*packets, writer)) {
      return ret;
    }
    auto check = [&] {
      if (writer.num_frames() > 0) {
        SPDL_FAIL_INTERNAL("Attempted to store multiple frames to ImageFrames");
      }
    };
    decode_image(
        codec_ctx_,
        detail::get_packets(packets->pkts),
        filter_desc_,
        filter_graph_,
        filter_desc_ && is_rgb24_conversion(*filter_desc_),
        chroma_,
        [&](const AVFrame* frame) {
          check();
          int align = 1;
          auto* dst = writer.next(
              AV_PIX_FMT_RGB24,
              frame->width,
              frame->height,
              frame->pts,
              frame->metadata,
              align);
          if (dst) {
            convert_to_rgb24(frame, dst, ptrdiff_t{3} * frame->width, chroma_);
          }
        },
        [&](AVFramePtr frame) {
          check();
          writer.write(frame.get());
        });
    auto ret = writer.finish(get_output_time_base());
    // Remove the frame dimension, as `convert_frames` of an image does.
    ret->shape.erase(ret->shape.begin());
    if (mjpeg_) {
      mark_mjpeg_decoded(*mjpeg_);
    }
    return ret;
  } else {
    // Each packet of the window carries one frame.
    size_t capacity = get_timestamps(*packets).size();
    if (num_frames > 0) {
      capacity = (std::min)(capacity, static_cast<size_t>(num_frames));
    }
    VideoBufferWriter writer{capacity, std::move(storage)};
    // With decoder threads, the conversions run on a thread of their own, so
    // that converting a frame does not delay feeding the decoder.
    if (auto converter = filter_desc_
            ? DirectConverter::create(
                  *filter_desc_, chroma_, codec_ctx_->thread_count != 1)
            : nullptr) {
      decode_window(
          std::move(packets),
          num_frames,
          [&](AVFramePtr frame) { converter->write(frame.get(), writer); },
          true);
      converter->flush(writer);
    } else {
      decode_window(std::move(packets), num_frames, [&](AVFramePtr frame) {
        writer.write(frame.get());
      });
    }
    return writer.finish(get_output_time_base());
  }
}

template <MediaType media>
CPUBufferPtr DecoderImpl<media>::decode_packets_to_buffer(
    PacketsPtr<media> packets,
    int num_frames,
    std::shared_ptr<CPUStorage> storage)
  requires AudioMedia<media>
{
  const auto& pkts = detail::get_packets(packets->pkts);
  int64_t duration = 0;
  for (const auto* packet : pkts) {
    duration += (std::max)(packet->duration, int64_t{0});
  }
  AudioBufferWriter writer{
      duration, from_av(codec_ctx_->pkt_timebase), std::move(storage)};
  int num_written = 0;
  for (auto&& frame :
       detail::decode_packets(codec_ctx_, pkts, filter_graph_, true)) {
    writer.write(frame.get());
    if (num_frames > 0 && ++num_written >= num_frames) {
      break;
    }
  }
  return writer.finish(get_output_time_base());
}

namespace {
// The pts of the frames that `frame_indices` selects among the frames of the
// time window, in display order.
std::vector<int64_t> get_selected_pts(
    const std::vector<AVPacket*>& packets,
    const std::optional<TimeWindow>& window,
    Rational time_base,
    const std::vector<int64_t>& frame_indices) {
  std::vector<int64_t> pts;
  pts.reserve(packets.size());
  for (const auto* packet : packets) {
    if (packet->pts == AV_NOPTS_VALUE) {
      SPDL_FAIL("Frame selection needs the pts of every packet.");
    }
    // Without a window, the frames start at the first (key) packet. A packet
    // shown before it belongs to the previous group of pictures. The decoder
    // does not output the frames of decode-only packets.
    const bool in_range = !detail::is_decode_only(*packet) &&
        (window ? is_within_window(
                      to_rational(packet->pts, time_base),
                      std::get<0>(*window),
                      std::get<1>(*window))
                : packet->pts >= packets.front()->pts);
    if (in_range) {
      pts.push_back(packet->pts);
    }
  }
  std::sort(pts.begin(), pts.end());
  std::vector<int64_t> selected;
  selected.reserve(frame_indices.size());
  for (size_t i = 0; i < frame_indices.size(); ++i) {
    auto index = frame_indices[i];
    if (index < 0 || (i > 0 && index <= frame_indices[i - 1])) {
      SPDL_FAIL(
          "`frame_indices` must be non-negative and strictly increasing.");
    }
    if (static_cast<size_t>(index) >= pts.size()) {
      SPDL_FAIL(
          detail::format(
              "Frame index {} is out of range: there are {} frames.",
              index,
              pts.size()));
    }
    selected.push_back(pts[index]);
  }
  return selected;
}
} // namespace

// The frames to output are known before decoding: each packet carries one
// picture, so a picture is matched to its pts through its packet. Only the
// selected frames go through the filter graph, and decoding stops once the
// last of them is decoded. H.264 marks the pictures that no other picture
// references, which FFmpeg does not decode with `AVDISCARD_NONREF`. Other
// codecs decode every picture.
template <MediaType media>
FramesPtr<media> DecoderImpl<media>::decode_packets(
    PacketsPtr<media> packets,
    const std::vector<int64_t>& frame_indices)
  requires VideoMedia<media>
{
  auto ret =
      std::make_unique<Frames<media>>(packets->id, get_output_time_base());
  decode_selected(std::move(packets), frame_indices, [&](AVFramePtr frame) {
    ret->push_back(frame.release());
  });
  return ret;
}

template <MediaType media>
void DecoderImpl<media>::decode_packets(
    PacketsPtr<media> packets,
    const std::vector<int64_t>& frame_indices,
    const std::function<void(const AVFrame*)>& sink)
  requires VideoMedia<media>
{
  decode_selected(std::move(packets), frame_indices, [&](AVFramePtr frame) {
    sink(frame.get());
  });
}

template <MediaType media>
template <typename Sink>
void DecoderImpl<media>::decode_selected(
    PacketsPtr<media> packets,
    const std::vector<int64_t>& frame_indices,
    Sink&& sink)
  requires VideoMedia<media>
{
  const auto& pkts = detail::get_packets(packets->pkts);
  if (pkts.empty()) {
    SPDL_FAIL("Packets cannot be empty.");
  }
  const auto selected = get_selected_pts(
      pkts,
      packets->timestamp,
      from_av(codec_ctx_->pkt_timebase),
      frame_indices);
  auto is_selected = [&](int64_t pts) {
    return std::binary_search(selected.begin(), selected.end(), pts);
  };
  // Packets can share a pts. Each selected index takes one frame of its pts.
  std::vector<bool> taken(selected.size(), false);
  auto take = [&](int64_t pts) {
    auto it = std::lower_bound(selected.begin(), selected.end(), pts);
    for (; it != selected.end() && *it == pts; ++it) {
      auto i = static_cast<size_t>(it - selected.begin());
      if (!taken[i]) {
        taken[i] = true;
        return true;
      }
    }
    return false;
  };
  const bool skip = codec_ctx_->codec_id == AV_CODEC_ID_H264;
  // `frame == nullptr` flushes the filter graph.
  auto add = [&](AVFramePtr frame) {
    if (!filter_graph_) {
      sink(std::move(frame));
      return;
    }
    if (frame && direct_ && can_convert_to_rgb24(frame.get(), *direct_)) {
      sink(convert_to_rgb24(frame.get(), *direct_));
      return;
    }
    for (auto&& filtered : filter_graph_->filter(frame.get())) {
      sink(std::move(filtered));
    }
  };
  size_t remaining = selected.size();
  // The last iteration sends nullptr to flush the decoder.
  for (size_t p = 0; p <= pkts.size(); ++p) {
    AVPacket* packet = p < pkts.size() ? pkts[p] : nullptr;
    if (skip && packet) {
      codec_ctx_->skip_frame =
          is_selected(packet->pts) ? AVDISCARD_DEFAULT : AVDISCARD_NONREF;
    }
    for (auto&& frame :
         _decode_packet(codec_ctx_, packet, filter_graph_ && !packet)) {
      if (!frame) {
        add(nullptr);
        continue;
      }
      if (!take(frame->pts)) {
        continue;
      }
      add(std::move(frame));
      if (--remaining == 0) {
        if (filter_graph_) {
          add(nullptr);
        }
        codec_ctx_->skip_frame = AVDISCARD_DEFAULT;
        return;
      }
    }
  }
  codec_ctx_->skip_frame = AVDISCARD_DEFAULT;
  SPDL_FAIL(
      detail::format(
          "Decoded {} of the {} selected frames.",
          selected.size() - remaining,
          selected.size()));
}

template <MediaType media>
void DecoderImpl<media>::set_buffer_size(size_t buffer_size)
  requires VideoMedia<media>
{
  buffer_size_ = buffer_size;
}

namespace {
Generator<VideoFramesPtr> yield_video_frames(
    Generator<AVFramePtr> decoding,
    uintptr_t id,
    Rational tb,
    std::optional<TimeWindow> timestamp,
    size_t buffer_size) {
  auto ret = std::make_unique<VideoFrames>(id, tb);
  for (auto&& frame : decoding) {
    if (timestamp && frame) {
      auto [s, e] = *timestamp;
      if (!is_within_window(to_rational(frame->pts, tb), s, e)) {
        auto* raw_frame = frame.release();
        av_frame_free(&raw_frame);
        continue;
      }
    }

    ret->push_back(frame.release());
    if (buffer_size > 0 && ret->get_frames().size() >= buffer_size) {
      co_yield std::move(ret);
      ret = std::make_unique<VideoFrames>(id, tb);
    }
  }
  if (ret->get_frames().size() > 0) {
    co_yield std::move(ret);
  }
}

Generator<AudioFramesPtr>
yield_audio_frames(Generator<AVFramePtr> decoding, uintptr_t id, Rational tb) {
  auto ret = std::make_unique<AudioFrames>(id, tb);
  for (auto&& frame : decoding) {
    ret->push_back(frame.release());
  }
  if (ret->get_frames().size() > 0) {
    co_yield std::move(ret);
  }
}
} // namespace

template <MediaType media>
Generator<FramesPtr<media>> DecoderImpl<media>::flush()
  requires TemporalMedia<media>
{
  std::vector<AVPacket*> dummy{};
  auto decoding =
      detail::decode_packets(codec_ctx_, dummy, filter_graph_, true, direct_);

  if constexpr (media == MediaType::Video) {
    for (auto&& frames : yield_video_frames(
             std::move(decoding),
             reinterpret_cast<uintptr_t>(this),
             get_output_time_base(),
             std::nullopt,
             buffer_size_)) {
      co_yield std::move(frames);
    }
  }

  if constexpr (media == MediaType::Audio) {
    for (auto&& frames : yield_audio_frames(
             std::move(decoding),
             reinterpret_cast<uintptr_t>(this),
             get_output_time_base())) {
      co_yield std::move(frames);
    }
  }
}

template <MediaType media>
Generator<FramesPtr<media>> DecoderImpl<media>::streaming_decode_packets(
    PacketsPtr<media> packets)
  requires TemporalMedia<media>
{
  auto tb = get_output_time_base();
  auto decoding = detail::decode_packets(
      codec_ctx_,
      detail::get_packets(packets->pkts),
      filter_graph_,
      false,
      direct_);

  if constexpr (media == MediaType::Video) {
    for (auto&& frames : yield_video_frames(
             std::move(decoding),
             packets->id,
             tb,
             packets->timestamp,
             buffer_size_)) {
      co_yield std::move(frames);
    }
  }

  // For audio.
  // Note: when decoding audio with timestamp, we rely on `atrim` filter
  // for handling timestamp.
  // This is handled through high-level Python interface.
  if constexpr (media == MediaType::Audio) {
    for (auto&& frames :
         yield_audio_frames(std::move(decoding), packets->id, tb)) {
      co_yield std::move(frames);
    }
  }
}

template class DecoderImpl<MediaType::Audio>;
template class DecoderImpl<MediaType::Video>;
template class DecoderImpl<MediaType::Image>;
} // namespace spdl::core::detail
