/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/encoder.h"
#include "libspdl/core/detail/format.h"

#include <libspdl/core/generator.h>
#include "libspdl/core/detail/logging.h"
#include "libspdl/ffmpeg/detail/compat.h"
#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/ctx_utils.h"
#include "libspdl/ffmpeg/detail/logging.h"
#include "libspdl/ffmpeg/detail/rational.h"

extern "C" {
#include <libavcodec/avcodec.h>
}

namespace spdl::core::detail {
namespace {
bool is_pix_fmt_supported(
    const AVPixelFormat fmt,
    const AVPixelFormat* pix_fmts) {
  if (!pix_fmts) {
    return true;
  }
  while (*pix_fmts != AV_PIX_FMT_NONE) {
    if (fmt == *pix_fmts) {
      return true;
    }
    ++pix_fmts;
  }
  return false;
}

std::string to_str(const AVPixelFormat* pix_fmts) {
  std::vector<std::string> ret;
  while (*pix_fmts != AV_PIX_FMT_NONE) {
    ret.emplace_back(av_get_pix_fmt_name(*pix_fmts));
    ++pix_fmts;
  }
  return detail::join(ret, ", ");
}

AVPixelFormat get_pix_fmt(
    const AVCodecContext* ctx,
    const std::optional<std::string>& override) {
  const enum AVPixelFormat* pix_fmts = nullptr;
#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 13, 100)
  pix_fmts = ctx->codec->pix_fmts;
#else
  CHECK_AVERROR(
      avcodec_get_supported_config(
          ctx,
          ctx->codec,
          AV_CODEC_CONFIG_PIX_FORMAT,
          0,
          (const void**)&pix_fmts,
          nullptr),
      "Failed to fetch supported pixel formats.")
#endif
  if (override) {
    auto fmt = av_get_pix_fmt(override.value().c_str());
    if (fmt == AV_PIX_FMT_NONE) {
      SPDL_FAIL(
          detail::format("Unexpected pixel format: {}.", override.value()));
    }
    if (!is_pix_fmt_supported(fmt, pix_fmts)) {
      SPDL_FAIL(
          detail::format(
              "`{}` does not support the pixel format `{}`. "
              "Supported values are {}",
              ctx->codec->name,
              override.value(),
              to_str(pix_fmts)));
    }
    return fmt;
  }
  if (pix_fmts) {
    return pix_fmts[0];
  }
  SPDL_FAIL(
      detail::format(
          "`{}` does not have a default pixel format. Please specify one.",
          ctx->codec->name));
}

bool is_frame_rate_supported(AVRational rate, const AVRational* rates) {
  if (!rates) {
    return true;
  }
  for (; !(rates->num == 0 && rates->den == 0); ++rates) {
    if (av_cmp_q(rate, *rates) == 0) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> to_str(const AVRational* rates) {
  std::vector<std::string> ret;
  for (; !(rates->num == 0 && rates->den == 0); ++rates) {
    ret.push_back(detail::format("{}/{}", rates->num, rates->den));
  }
  return ret;
}

AVRational get_frame_rate(
    const AVCodecContext* ctx,
    const std::optional<Rational>& override) {
  const AVRational* supported_framerates = nullptr;
#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 13, 100)
  supported_framerates = ctx->codec->supported_framerates;
#else
  CHECK_AVERROR(
      avcodec_get_supported_config(
          ctx,
          ctx->codec,
          AV_CODEC_CONFIG_FRAME_RATE,
          0,
          (const void**)&supported_framerates,
          nullptr),
      "Failed to fetch supported frame rates.")
#endif

  if (override) {
    const auto& rate = override.value();
    if (rate.num <= 0 || rate.den <= 0) {
      SPDL_FAIL(
          detail::format(
              "Frame rate must be positive finite. Found: {}/{}",
              rate.num,
              rate.den));
    }
    if (supported_framerates &&
        !is_frame_rate_supported(to_av(rate), supported_framerates)) {
      SPDL_FAIL(
          detail::format(
              "Codec `{}` does not support the frame rate `{}/{}`. "
              "Supported values are {}",
              ctx->codec->name,
              rate.num,
              rate.den,
              detail::join(to_str(supported_framerates), ", ")));
    }
    return to_av(rate);
  }
  if (supported_framerates) {
    return supported_framerates[0];
  }
  SPDL_FAIL(
      detail::format(
          "Codec `{}` does not have a default frame rate. Please specify one.",
          ctx->codec->name));
}

AVCodecContextPtr get_codec_context(
    const AVCodec* codec,
    const VideoEncodeConfig& encode_config) {
  auto ctx = AVCodecContextPtr{CHECK_AVALLOCATE(avcodec_alloc_context3(codec))};

  ctx->pix_fmt = get_pix_fmt(ctx.get(), encode_config.pix_fmt);
  ctx->width = encode_config.width;
  ctx->height = encode_config.height;
  ctx->framerate = get_frame_rate(ctx.get(), encode_config.frame_rate);
  ctx->time_base = av_inv_q(ctx->framerate);

  if (encode_config.bit_rate > 0) {
    ctx->bit_rate = encode_config.bit_rate;
  }
  if (encode_config.compression_level != -1) {
    ctx->compression_level = encode_config.compression_level;
  }
  if (encode_config.gop_size != -1) {
    ctx->gop_size = encode_config.gop_size;
  }
  if (encode_config.max_b_frames != -1) {
    ctx->max_b_frames = encode_config.max_b_frames;
  }
  if (encode_config.qscale >= 0) {
    ctx->flags |= AV_CODEC_FLAG_QSCALE;
    ctx->global_quality = FF_QP2LAMBDA * encode_config.qscale;
  }
  if (encode_config.colorspace) {
    auto& name = encode_config.colorspace.value();
    int val = av_color_space_from_name(name.c_str());
    CHECK_AVERROR_NUM(val, detail::format("Unexpected color space: {}", name))
    ctx->colorspace = static_cast<AVColorSpace>(val);
  }
  if (encode_config.color_primaries) {
    auto& name = encode_config.color_primaries.value();
    int val = av_color_primaries_from_name(name.c_str());
    CHECK_AVERROR_NUM(
        val, detail::format("Unexpected color primaries: {}", name))
    ctx->color_primaries = static_cast<AVColorPrimaries>(val);
  }
  if (encode_config.color_trc) {
    auto& name = encode_config.color_trc.value();
    int val = av_color_transfer_from_name(name.c_str());
    CHECK_AVERROR_NUM(
        val,
        detail::format("Unexpected color transfer characteristic: {}", name))
    ctx->color_trc = static_cast<AVColorTransferCharacteristic>(val);
  }

  return ctx;
}

bool is_sample_fmt_supported(AVSampleFormat fmt, const AVSampleFormat* fmts) {
  if (!fmts) {
    return true;
  }
  while (*fmts != AV_SAMPLE_FMT_NONE) {
    if (fmt == *fmts) {
      return true;
    }
    ++fmts;
  }
  return false;
}

std::vector<std::string> to_str(const AVSampleFormat* fmts) {
  std::vector<std::string> ret;
  for (; *fmts != AV_SAMPLE_FMT_NONE; ++fmts) {
    ret.emplace_back(av_get_sample_fmt_name(*fmts));
  }
  return ret;
}

AVSampleFormat get_sample_fmt(
    const AVCodecContext* ctx,
    const std::optional<std::string>& override) {
  const enum AVSampleFormat* sample_fmts = nullptr;
#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 13, 100)
  sample_fmts = ctx->codec->sample_fmts;
#else
  CHECK_AVERROR(
      avcodec_get_supported_config(
          ctx,
          ctx->codec,
          AV_CODEC_CONFIG_SAMPLE_FORMAT,
          0,
          (const void**)&sample_fmts,
          nullptr),
      "Failed to fetch supported sample formats.")
#endif
  if (override) {
    auto fmt = av_get_sample_fmt(override.value().c_str());
    if (fmt == AV_SAMPLE_FMT_NONE) {
      SPDL_FAIL(
          detail::format("Unexpected sample format: {}", override.value()));
    }
    if (!is_sample_fmt_supported(fmt, sample_fmts)) {
      SPDL_FAIL(
          detail::format(
              "Codec `{}` does not support the sample format `{}`. Supported values are `{}`",
              ctx->codec->name,
              override.value(),
              detail::join(to_str(sample_fmts), ", ")));
    }
    return fmt;
  }
  if (sample_fmts) {
    return sample_fmts[0];
  }
  SPDL_FAIL(
      detail::format(
          "Codec `{}` does not have a default sample format. Please specify one.",
          ctx->codec->name));
}

bool is_sample_rate_supported(int rate, const int* rates) {
  if (!rates) {
    return true;
  }
  for (; *rates; ++rates) {
    if (rate == *rates) {
      return true;
    }
  }
  return false;
}

std::vector<int> to_str(const int* rates) {
  std::vector<int> ret;
  for (; *rates; ++rates) {
    ret.push_back(*rates);
  }
  return ret;
}

int get_sample_rate(
    const AVCodecContext* ctx,
    const std::optional<int>& override) {
  const int* supported_samplerates = nullptr;
#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 13, 100)
  supported_samplerates = ctx->codec->supported_samplerates;
#else
  avcodec_get_supported_config(
      ctx,
      ctx->codec,
      AV_CODEC_CONFIG_SAMPLE_RATE,
      0,
      (const void**)&supported_samplerates,
      nullptr);
#endif
  // G.722 only supports 16000 Hz, but it does not list the sample rate in
  // supported_samplerates so we hard code it here.
  if (ctx->codec->id == AV_CODEC_ID_ADPCM_G722) {
    if (override && *override != 16'000) {
      SPDL_FAIL(
          detail::format(
              "Codec `{}` does not support the sample rate `{}`. "
              "Supported values are 16000.",
              ctx->codec->name,
              *override));
    }
    return 16'000;
  }

  if (override) {
    auto rate = override.value();
    if (rate <= 0) {
      SPDL_FAIL(
          detail::format(
              "Sample rate must be greater than 0. Found: {}", rate));
    }
    if (!is_sample_rate_supported(rate, supported_samplerates)) {
      SPDL_FAIL(
          detail::format(
              "Codec `{}` does not support the sample rate `{}`. Supported values are {}",
              ctx->codec->name,
              rate,
              detail::join(to_str(supported_samplerates), ", ")));
    }
    return rate;
  }
  if (supported_samplerates) {
    return supported_samplerates[0];
  }
  SPDL_FAIL(
      detail::format(
          "Codec `{}` does not have a default sample rate. Please specify one.",
          ctx->codec->name));
}

#if LIBAVUTIL_VERSION_INT >= AV_VERSION_INT(57, 17, 100)
std::vector<std::string> to_str(const AVChannelLayout* p) {
  std::vector<std::string> ret;
#define BUF_SIZE 64
  char buf[BUF_SIZE];
  while (p->nb_channels) {
    auto size = av_channel_layout_describe(p, buf, BUF_SIZE);
    CHECK_AVERROR_NUM(size, "Failed to fetch a channel layout name.")
    if (size > BUF_SIZE) {
      size = BUF_SIZE;
    }
    ret.emplace_back(buf, static_cast<size_t>(size));
    p++;
  }
#undef BUF_SIZE
  return ret;
}
void set_channels(AVCodecContext* ctx, int num_channels) {
  const AVChannelLayout* ch_layouts = nullptr;
#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 13, 100)
  ch_layouts = ctx->codec->ch_layouts;
#else
  CHECK_AVERROR(
      avcodec_get_supported_config(
          ctx,
          ctx->codec,
          AV_CODEC_CONFIG_CHANNEL_LAYOUT,
          0,
          (const void**)&ch_layouts,
          nullptr),
      "Failed to fetch supported channel layouts.")
#endif

  if (!ch_layouts) {
    av_channel_layout_default(&ctx->ch_layout, num_channels);
    return;
  }
  const auto* p = ch_layouts;
  while (p->nb_channels) {
    if (p->nb_channels == num_channels) {
      CHECK_AVERROR(
          av_channel_layout_copy(&ctx->ch_layout, p),
          "Failed to copy channel layout.")
      return;
    }
    p++;
  }
  SPDL_FAIL(
      detail::format(
          "Codec `{}` does not support {} channels. Supported values are {}.",
          ctx->codec->name,
          num_channels,
          detail::join(to_str(ch_layouts), ", ")));
}
#else
std::vector<std::string> to_str(const uint64_t* layouts) {
  std::vector<std::string> ret;
  for (; *layouts; ++layouts) {
    ret.emplace_back(av_get_channel_name(*layouts));
  }
  return ret;
}

int64_t get_channel_layout(const AVCodec* codec, int num_channels) {
  if (!codec->channel_layouts) {
    return av_get_default_channel_layout(num_channels);
  }
  for (const uint64_t* it = codec->channel_layouts; *it; ++it) {
    if (av_get_channel_layout_nb_channels(*it) == num_channels) {
      return *it;
    }
  }
  SPDL_FAIL(
      detail::format(
          "Codec `{}` does not support {} channels. Supported values are {}",
          codec->name,
          num_channels,
          detail::join(to_str(codec->channel_layouts), ", ")));
}

void set_channels(AVCodecContext* ctx, int num_channels) {
  ctx->channel_layout = get_channel_layout(ctx->codec, num_channels);
  ctx->channels = num_channels;
}
#endif

AVCodecContextPtr get_codec_context(
    const AVCodec* codec,
    const AudioEncodeConfig& encode_config) {
  auto ctx = AVCodecContextPtr{CHECK_AVALLOCATE(avcodec_alloc_context3(codec))};

  ctx->sample_fmt = get_sample_fmt(ctx.get(), encode_config.sample_fmt);
  ctx->sample_rate = get_sample_rate(ctx.get(), encode_config.sample_rate);
  ctx->time_base = AVRational{1, ctx->sample_rate};
  set_channels(ctx.get(), encode_config.num_channels);

  // Set optional stuff
  if (encode_config.bit_rate > 0) {
    ctx->bit_rate = encode_config.bit_rate;
  }
  if (encode_config.compression_level != -1) {
    ctx->compression_level = encode_config.compression_level;
  }
  if (encode_config.qscale >= 0) {
    ctx->flags |= AV_CODEC_FLAG_QSCALE;
    ctx->global_quality = FF_QP2LAMBDA * encode_config.qscale;
  }
  return ctx;
}
} // namespace
template <MediaType media>
  requires TemporalMedia<media>
EncoderImpl<media>::EncoderImpl(AVCodecContextPtr codec_ctx, int index)
    : codec_ctx_(std::move(codec_ctx)), stream_index_(index) {}

template <MediaType media>
  requires TemporalMedia<media>
AVRational EncoderImpl<media>::get_time_base() const {
  return codec_ctx_->time_base;
}

template <MediaType media>
  requires TemporalMedia<media>
AVCodecParameters* EncoderImpl<media>::get_codec_par(
    AVCodecParameters* out) const {
  if (!out) {
    out = CHECK_AVALLOCATE(avcodec_parameters_alloc());
  }

  CHECK_AVERROR(
      avcodec_parameters_from_context(out, codec_ctx_.get()),
      "Failed to copy codec context.")
  return out;
}

template <MediaType media>
  requires TemporalMedia<media>
EncoderImplPtr<media> make_encoder(
    const AVCodec* codec,
    const EncodeConfigBase<media>& encode_config,
    const std::optional<OptionDict>& encoder_config,
    int stream_index,
    bool global_header) {
  auto codec_ctx = get_codec_context(codec, encode_config);
  if (global_header) {
    codec_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
  }
  open_codec_for_encode(codec_ctx.get(), encoder_config);
  return std::make_unique<EncoderImpl<media>>(
      std::move(codec_ctx), stream_index);
}

template AudioEncoderImplPtr make_encoder(
    const AVCodec* codec,
    const AudioEncodeConfig& encode_config,
    const std::optional<OptionDict>& encoder_config,
    int stream_index,
    bool global_header);

template VideoEncoderImplPtr make_encoder(
    const AVCodec* codec,
    const VideoEncodeConfig& encode_config,
    const std::optional<OptionDict>& encoder_config,
    int stream_index,
    bool global_header);

namespace {

Generator<AVFrame*> stream_frame(
    const std::vector<AVFrame*>& frames,
    bool flush) {
  for (auto* f : frames) {
    co_yield f;
  }
  if (flush) {
    co_yield nullptr;
  }
}

const std::string parse_unmatch(AVCodecContext* c, AVFrame* f) {
  std::vector<std::string> parts;
  switch (c->codec_type) {
    case AVMEDIA_TYPE_VIDEO: {
      if (c->pix_fmt != f->format) {
        parts.emplace_back(
            detail::format(
                "pix_fmt ({} != {})",
                av_get_pix_fmt_name(c->pix_fmt),
                av_get_pix_fmt_name(static_cast<AVPixelFormat>(f->format))));
      }
      if (c->width != f->width || c->height != f->height) {
        parts.emplace_back(
            detail::format(
                "video_size ({}x{} != {}x{})",
                c->width,
                c->height,
                f->width,
                f->height));
      }
      break;
    }
    case AVMEDIA_TYPE_AUDIO: {
      if (c->sample_fmt != f->format) {
        parts.emplace_back(
            detail::format(
                "sample_fmt ({} != {})",
                av_get_sample_fmt_name(c->sample_fmt),
                av_get_sample_fmt_name(
                    static_cast<AVSampleFormat>(f->format))));
      }
      if (c->sample_rate != f->sample_rate) {
        parts.emplace_back(
            detail::format(
                "sample_rate ({} != {})", c->sample_rate, f->sample_rate));
      }
      if (c->frame_size != f->nb_samples) {
        parts.emplace_back(
            detail::format(
                "frame_size ({} != {})", c->frame_size, f->nb_samples));
      }
      if (GET_NUM_CHANNELS(c) != GET_NUM_CHANNELS(f)) {
        parts.emplace_back(
            detail::format(
                "num_channels ({} != {})",
                GET_NUM_CHANNELS(c),
                GET_NUM_CHANNELS(f)));
      }
      if (GET_LAYOUT(c) != GET_LAYOUT(f)) {
        parts.emplace_back(
            detail::format(
                "channel_layout ({} != {})",
                GET_CHANNEL_LAYOUT_STRING(c),
                GET_CHANNEL_LAYOUT_STRING(f)));
      }
      break;
    }
    default:;
  }

  if (parts.size()) {
    return detail::format(
        "The following arguments do not match: {}", detail::join(parts, ", "));
  }
  return {};
}

Generator<AVPacketPtr> _encode(
    AVCodecContext* codec_ctx,
    const std::vector<AVFrame*>& frames,
    bool flush) {
  int ret = 0;
  auto frame_stream = stream_frame(frames, flush);
  while (frame_stream) {
    auto* f = frame_stream();
    ret = avcodec_send_frame(codec_ctx, f);
    CHECK_AVERROR_NUM(
        ret,
        detail::format(
            "Failed to send frame to encode context. {}",
            parse_unmatch(codec_ctx, f)))
    while (ret >= 0) {
      auto pkt = AVPacketPtr{CHECK_AVALLOCATE(av_packet_alloc())};
      ret = avcodec_receive_packet(codec_ctx, pkt.get());
      switch (ret) {
        case AVERROR_EOF:
          co_return;
        case AVERROR(EAGAIN):
          break;
        default: {
          CHECK_AVERROR_NUM(ret, "Failed to fetch encooded packet.")
          // https://github.com/pytorch/audio/issues/2790
          // If this is not set, the last frame is not properly saved, as
          // the encoder cannot figure out when the packet should finish.
          if (pkt->duration == 0 &&
              codec_ctx->codec_type == AVMEDIA_TYPE_VIDEO) {
            // 1 means that 1 frame (in codec time base, which is the frame
            // rate) This has to be set before av_packet_rescale_ts bellow.
            pkt->duration = 1;
          }
          co_yield std::move(pkt);
        }
      }
    }
  }
}

} // namespace

template <MediaType media>
  requires TemporalMedia<media>
PacketsPtr<media> EncoderImpl<media>::encode(const FramesPtr<media>&& frames) {
  auto ret = std::make_unique<Packets<media>>(
      frames->get_id(), stream_index_, from_av(codec_ctx_->time_base));
  auto encoding = _encode(codec_ctx_.get(), frames->get_frames(), false);
  while (encoding) {
    detail::push_packet(ret->pkts, encoding().release());
  }
  return ret;
}

template <MediaType media>
  requires TemporalMedia<media>
PacketsPtr<media> EncoderImpl<media>::flush() {
  auto ret = std::make_unique<Packets<media>>(
      0, stream_index_, from_av(codec_ctx_->time_base));
  std::vector<AVFrame*> dummy{};
  auto encoding = _encode(codec_ctx_.get(), dummy, true);
  while (encoding) {
    detail::push_packet(ret->pkts, encoding().release());
  }
  return ret;
}

template <MediaType media>
  requires TemporalMedia<media>
int EncoderImpl<media>::get_frame_size() const
  requires AudioMedia<media>
{
  return codec_ctx_->frame_size;
}

template class EncoderImpl<MediaType::Audio>;
template class EncoderImpl<MediaType::Video>;
} // namespace spdl::core::detail
