/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/png_stream_info.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/crc.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
}

namespace spdl::core::detail {
namespace {

using Bytes = std::vector<uint8_t>;

void append_u32(Bytes& out, uint32_t v) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    out.push_back(static_cast<uint8_t>(v >> shift));
  }
}

// A chunk with its length, type, data and CRC.
Bytes make_chunk(const std::string& type, const Bytes& data) {
  Bytes ret;
  append_u32(ret, static_cast<uint32_t>(data.size()));
  ret.insert(ret.end(), type.begin(), type.end());
  ret.insert(ret.end(), data.begin(), data.end());
  const auto* table = av_crc_get_table(AV_CRC_32_IEEE_LE);
  uint32_t crc = av_crc(table, UINT32_MAX, ret.data() + 4, ret.size() - 4);
  append_u32(ret, crc ^ UINT32_MAX);
  return ret;
}

Bytes make_ihdr(
    uint32_t width,
    uint32_t height,
    uint8_t bit_depth,
    uint8_t color_type,
    uint8_t interlace = 0) {
  Bytes data;
  append_u32(data, width);
  append_u32(data, height);
  data.insert(data.end(), {bit_depth, color_type, 0, 0, interlace});
  return make_chunk("IHDR", data);
}

Bytes make_phys(uint32_t x, uint32_t y, uint8_t unit) {
  Bytes data;
  append_u32(data, x);
  append_u32(data, y);
  data.push_back(unit);
  return make_chunk("pHYs", data);
}

const Bytes kSignature{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};

// The start of a PNG image: the signature, the given chunks and the header of
// an image data chunk.
Bytes make_head(const std::vector<Bytes>& chunks) {
  Bytes ret = kSignature;
  for (const auto& c : chunks) {
    ret.insert(ret.end(), c.begin(), c.end());
  }
  append_u32(ret, 100);
  ret.insert(ret.end(), {'I', 'D', 'A', 'T'});
  return ret;
}

std::tuple<PngHeaderStatus, PngStreamParameters> parse(const Bytes& data) {
  PngStreamParameters params;
  const auto status = parse_png_stream_parameters(data, params);
  return {status, params};
}

auto as_tuple(const PngStreamParameters& p) {
  return std::make_tuple(
      p.format,
      p.width,
      p.height,
      p.sample_aspect_ratio.num,
      p.sample_aspect_ratio.den);
}

TEST(PngParserTest, ParsesTheHeader) {
  const std::vector<std::tuple<uint8_t, uint8_t, AVPixelFormat>> cases{
      {8, 0, AV_PIX_FMT_GRAY8},
      {16, 0, AV_PIX_FMT_GRAY16BE},
      {8, 2, AV_PIX_FMT_RGB24},
      {16, 2, AV_PIX_FMT_RGB48BE},
      {8, 4, AV_PIX_FMT_YA8},
      {16, 4, AV_PIX_FMT_YA16BE},
      {8, 6, AV_PIX_FMT_RGBA},
      {16, 6, AV_PIX_FMT_RGBA64BE},
  };
  for (const auto& [depth, type, format] : cases) {
    const auto [status, params] =
        parse(make_head({make_ihdr(456, 256, depth, type)}));
    ASSERT_EQ(status, PngHeaderStatus::Found);
    EXPECT_EQ(as_tuple(params), std::make_tuple(format, 456, 256, 0, 1));
  }
}

TEST(PngParserTest, ParsesThePixelDimensionsAsIs) {
  const auto [status, params] = parse(make_head(
      {make_ihdr(16, 8, 8, 2),
       make_phys(512, 512, 1),
       make_chunk("tIME", {})}));
  ASSERT_EQ(status, PngHeaderStatus::Found);
  EXPECT_EQ(
      as_tuple(params), std::make_tuple(AV_PIX_FMT_RGB24, 16, 8, 512, 512));

  // The decoder reads the values as signed numbers.
  const auto [status2, params2] =
      parse(make_head({make_ihdr(16, 8, 8, 2), make_phys(0x80000000, 1, 0)}));
  ASSERT_EQ(status2, PngHeaderStatus::Found);
  EXPECT_EQ(as_tuple(params2), std::make_tuple(AV_PIX_FMT_RGB24, 16, 8, 0, 1));
}

TEST(PngParserTest, AcceptsTextAndInterlacing) {
  const auto [status, params] = parse(make_head(
      {make_ihdr(16, 8, 8, 6, 1),
       make_chunk("tEXt", {'a', 0, 'b'}),
       make_chunk("zTXt", {'a', 0, 0}),
       make_chunk("iTXt", {'a', 0, 0, 0, 0, 0})}));
  ASSERT_EQ(status, PngHeaderStatus::Found);
  EXPECT_EQ(as_tuple(params), std::make_tuple(AV_PIX_FMT_RGBA, 16, 8, 0, 1));
}

TEST(PngParserTest, ReportsTruncatedInput) {
  const auto head = make_head({make_ihdr(16, 8, 8, 2), make_phys(1, 1, 0)});
  for (const size_t size : {size_t{4}, size_t{8}, size_t{20}, size_t{40}}) {
    const Bytes part(head.begin(), head.begin() + size);
    EXPECT_EQ(std::get<0>(parse(part)), PngHeaderStatus::Truncated) << size;
  }
}

TEST(PngParserTest, RejectsOtherImages) {
  const auto ihdr = make_ihdr(16, 8, 8, 2);
  const std::vector<std::pair<std::string, Bytes>> cases{
      {"palette", make_head({make_ihdr(16, 8, 8, 3)})},
      {"1-bit gray", make_head({make_ihdr(16, 8, 1, 0)})},
      {"4-bit gray", make_head({make_ihdr(16, 8, 4, 0)})},
      {"zero width", make_head({make_ihdr(0, 8, 8, 2)})},
      {"huge", make_head({make_ihdr(0x7FFFFFFF, 0x7FFFFFFF, 8, 2)})},
      {"interlace method 2", make_head({make_ihdr(16, 8, 8, 2, 2)})},
      {"no header", make_head({})},
      {"text before header",
       make_head({make_chunk("tEXt", {'a', 0, 'b'}), ihdr})},
      {"two headers", make_head({ihdr, ihdr})},
      {"two pHYs", make_head({ihdr, make_phys(1, 1, 0), make_phys(1, 1, 0)})},
      {"short pHYs", make_head({ihdr, make_chunk("pHYs", {0, 0, 0, 1})})},
      {"tRNS", make_head({ihdr, make_chunk("tRNS", {0, 0, 0, 0, 0, 0})})},
      {"PLTE", make_head({ihdr, make_chunk("PLTE", {0, 0, 0})})},
      {"gAMA", make_head({ihdr, make_chunk("gAMA", {0, 0, 0xB1, 0x8F})})},
      {"sRGB", make_head({ihdr, make_chunk("sRGB", {0})})},
      {"cHRM", make_head({ihdr, make_chunk("cHRM", Bytes(32))})},
      {"iCCP", make_head({ihdr, make_chunk("iCCP", {'a', 0, 0})})},
      {"cICP", make_head({ihdr, make_chunk("cICP", {1, 13, 0, 1})})},
      {"sBIT", make_head({ihdr, make_chunk("sBIT", {5, 6, 5})})},
      {"acTL", make_head({ihdr, make_chunk("acTL", Bytes(8))})},
      {"unknown", make_head({ihdr, make_chunk("abCD", {})})},
  };
  for (const auto& [name, data] : cases) {
    EXPECT_EQ(std::get<0>(parse(data)), PngHeaderStatus::Ineligible) << name;
  }
  Bytes mng = make_head({ihdr});
  mng[1] = 'M';
  EXPECT_EQ(std::get<0>(parse(mng)), PngHeaderStatus::Ineligible);
}

////////////////////////////////////////////////////////////////////////////////
// Comparison with the probe
////////////////////////////////////////////////////////////////////////////////

// A PNG image of the given pixel format, encoded by FFmpeg's encoder.
Bytes encode_png(
    AVPixelFormat format,
    int width,
    int height,
    AVRational sar,
    int dpm = 0) {
  const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_PNG);
  if (!codec) {
    return {};
  }
  AVCodecContext* ctx = avcodec_alloc_context3(codec);
  ctx->width = width;
  ctx->height = height;
  ctx->pix_fmt = format;
  ctx->time_base = {1, 25};
  ctx->sample_aspect_ratio = sar;
  if (dpm) {
    av_opt_set_int(ctx->priv_data, "dpm", dpm, 0);
  }
  Bytes ret;
  if (avcodec_open2(ctx, codec, nullptr) >= 0) {
    AVFrame* frame = av_frame_alloc();
    frame->format = format;
    frame->width = width;
    frame->height = height;
    frame->sample_aspect_ratio = sar;
    if (av_frame_get_buffer(frame, 0) >= 0) {
      for (int i = 0; i < 4 && frame->data[i]; ++i) {
        for (int y = 0; y < height; ++y) {
          auto* row = frame->data[i] + y * frame->linesize[i];
          for (int x = 0; x < frame->linesize[i]; ++x) {
            row[x] = static_cast<uint8_t>(x * 7 + y * 13 + i * 31);
          }
        }
      }
      AVPacket* pkt = av_packet_alloc();
      if (avcodec_send_frame(ctx, frame) >= 0 &&
          avcodec_receive_packet(ctx, pkt) >= 0) {
        ret.assign(pkt->data, pkt->data + pkt->size);
      }
      av_packet_free(&pkt);
    }
    av_frame_free(&frame);
  }
  avcodec_free_context(&ctx);
  return ret;
}

// Insert `chunk` before the first image data chunk.
Bytes insert_chunk(const Bytes& png, const Bytes& chunk) {
  size_t pos = kSignature.size();
  while (pos + 8 <= png.size() &&
         std::memcmp(png.data() + pos + 4, "IDAT", 4) != 0) {
    const uint32_t length = (png[pos] << 24) | (png[pos + 1] << 16) |
        (png[pos + 2] << 8) | png[pos + 3];
    pos += 12 + length;
  }
  Bytes ret(png.begin(), png.begin() + pos);
  ret.insert(ret.end(), chunk.begin(), chunk.end());
  ret.insert(ret.end(), png.begin() + pos, png.end());
  return ret;
}

// Reads from bytes in memory, as SPDL does for a source given as bytes.
class MemoryInput {
  Bytes data_;
  int64_t pos_ = 0;
  AVFormatContext* fmt_ctx_ = nullptr;

  static int read(void* opaque, uint8_t* buf, int size) {
    auto* self = static_cast<MemoryInput*>(opaque);
    const auto left = static_cast<int64_t>(self->data_.size()) - self->pos_;
    const int n = static_cast<int>((std::min)(left, int64_t{size}));
    if (n <= 0) {
      return AVERROR_EOF;
    }
    std::memcpy(buf, self->data_.data() + self->pos_, n);
    self->pos_ += n;
    return n;
  }

  static int64_t seek(void* opaque, int64_t offset, int whence) {
    auto* self = static_cast<MemoryInput*>(opaque);
    const auto size = static_cast<int64_t>(self->data_.size());
    switch (whence & ~AVSEEK_FORCE) {
      case AVSEEK_SIZE:
        return size;
      case SEEK_SET:
        self->pos_ = offset;
        break;
      case SEEK_CUR:
        self->pos_ += offset;
        break;
      case SEEK_END:
        self->pos_ = size + offset;
        break;
      default:
        return AVERROR(EINVAL);
    }
    return self->pos_;
  }

 public:
  explicit MemoryInput(Bytes data) : data_(std::move(data)) {
    constexpr int kBufferSize = 4096;
    auto* buffer = static_cast<uint8_t*>(av_malloc(kBufferSize));
    AVIOContext* pb =
        avio_alloc_context(buffer, kBufferSize, 0, this, &read, nullptr, &seek);
    fmt_ctx_ = avformat_alloc_context();
    fmt_ctx_->pb = pb;
    fmt_ctx_->flags |= AVFMT_FLAG_CUSTOM_IO;
    if (avformat_open_input(&fmt_ctx_, nullptr, nullptr, nullptr) < 0) {
      fmt_ctx_ = nullptr;
      av_freep(&pb->buffer);
      avio_context_free(&pb);
    }
  }
  MemoryInput(const MemoryInput&) = delete;
  MemoryInput& operator=(const MemoryInput&) = delete;
  MemoryInput(MemoryInput&&) = delete;
  MemoryInput& operator=(MemoryInput&&) = delete;
  ~MemoryInput() {
    if (fmt_ctx_) {
      AVIOContext* pb = fmt_ctx_->pb;
      avformat_close_input(&fmt_ctx_);
      av_freep(&pb->buffer);
      avio_context_free(&pb);
    }
  }
  AVFormatContext* get() const {
    return fmt_ctx_;
  }
};

// The codec parameters that the probe can change.
auto get_stream_info(AVFormatContext* fmt_ctx) {
  const auto* p = fmt_ctx->streams[0]->codecpar;
  return std::make_tuple(
      p->format,
      p->width,
      p->height,
      p->sample_aspect_ratio.num,
      p->sample_aspect_ratio.den,
      p->field_order,
      p->color_range,
      p->color_primaries,
      p->color_trc,
      p->color_space,
      p->chroma_location,
      p->profile,
      p->level,
      p->bits_per_raw_sample,
      p->bits_per_coded_sample,
      p->video_delay);
}

// pts, dts, duration, flags and size of each packet.
std::vector<std::tuple<int64_t, int64_t, int64_t, int, int>> read_packets(
    AVFormatContext* fmt_ctx) {
  std::vector<std::tuple<int64_t, int64_t, int64_t, int, int>> ret;
  AVPacket* pkt = av_packet_alloc();
  while (av_read_frame(fmt_ctx, pkt) >= 0) {
    ret.emplace_back(pkt->pts, pkt->dts, pkt->duration, pkt->flags, pkt->size);
    av_packet_unref(pkt);
  }
  av_packet_free(&pkt);
  return ret;
}

// Opens `png` twice, runs the probe on one and fills the other without it,
// and checks that both give the same stream information and packets.
void expect_same_as_probe(const Bytes& png) {
  ASSERT_FALSE(png.empty());
  MemoryInput probed{png};
  MemoryInput filled{png};
  ASSERT_TRUE(probed.get() && filled.get());
  ASSERT_STREQ(filled.get()->iformat->name, "png_pipe");
  ASSERT_GE(avformat_find_stream_info(probed.get(), nullptr), 0);

  if (LIBAVCODEC_VERSION_MAJOR == 60) {
    EXPECT_EQ(fill_png_stream_info(filled.get()), -1);
    return;
  }
  ASSERT_EQ(fill_png_stream_info(filled.get()), 0);
  EXPECT_EQ(get_stream_info(filled.get()), get_stream_info(probed.get()));
  EXPECT_EQ(read_packets(filled.get()), read_packets(probed.get()));
}

TEST(PngStreamInfoTest, MatchesProbe) {
  for (const auto format :
       {AV_PIX_FMT_RGB24,
        AV_PIX_FMT_RGBA,
        AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_YA8,
        AV_PIX_FMT_RGB48BE,
        AV_PIX_FMT_RGBA64BE,
        AV_PIX_FMT_GRAY16BE,
        AV_PIX_FMT_YA16BE}) {
    SCOPED_TRACE(format);
    expect_same_as_probe(encode_png(format, 37, 21, {0, 1}));
  }
}

TEST(PngStreamInfoTest, PixelDimensionsMatchProbe) {
  expect_same_as_probe(encode_png(AV_PIX_FMT_RGB24, 32, 16, {4, 3}));
  expect_same_as_probe(encode_png(AV_PIX_FMT_RGB24, 32, 16, {0, 1}, 512));
}

TEST(PngStreamInfoTest, TextMatchesProbe) {
  expect_same_as_probe(insert_chunk(
      encode_png(AV_PIX_FMT_RGB24, 32, 16, {1, 1}),
      make_chunk("tEXt", {'k', 0, 'v'})));
}

TEST(PngStreamInfoTest, OtherChunksNeedProbe) {
  const auto png = encode_png(AV_PIX_FMT_RGB24, 32, 16, {1, 1});
  for (const auto& chunk :
       {make_chunk("gAMA", {0, 0, 0xB1, 0x8F}),
        make_chunk("sRGB", {0}),
        make_chunk("tRNS", {0, 0, 0, 0, 0, 0})}) {
    MemoryInput input{insert_chunk(png, chunk)};
    ASSERT_TRUE(input.get());
    const auto before = get_stream_info(input.get());
    const auto position = avio_tell(input.get()->pb);
    EXPECT_EQ(fill_png_stream_info(input.get()), -1);
    EXPECT_EQ(get_stream_info(input.get()), before);
    EXPECT_EQ(avio_tell(input.get()->pb), position);
  }
}

////////////////////////////////////////////////////////////////////////////////
// Input format
////////////////////////////////////////////////////////////////////////////////
const Bytes kIend = make_chunk("IEND", {});

Bytes concat(const std::vector<Bytes>& parts) {
  Bytes ret;
  for (const auto& p : parts) {
    ret.insert(ret.end(), p.begin(), p.end());
  }
  return ret;
}

// A PNG image of the given chunks after the signature.
Bytes make_png(const std::vector<Bytes>& chunks) {
  return concat({kSignature, concat(chunks)});
}

// The demuxer that FFmpeg's format probe chooses for `data` (as bytes,
// without a file name).
std::string probe_format(const Bytes& data) {
  Bytes buf = data;
  buf.resize(data.size() + AVPROBE_PADDING_SIZE, 0);
  AVProbeData pd{};
  pd.buf = buf.data();
  pd.buf_size = static_cast<int>(data.size());
  pd.filename = "";
  const auto* fmt = av_probe_input_format(&pd, 1);
  return fmt ? fmt->name : "";
}

// Each case: the data, and whether `is_plain_png` accepts it.
std::vector<std::tuple<std::string, Bytes, bool>> png_head_cases() {
  const auto ihdr = make_ihdr(16, 8, 8, 2);
  const auto idat = make_chunk("IDAT", Bytes(20, 0));
  const auto actl = make_chunk("acTL", {0, 0, 0, 2, 0, 0, 0, 0});
  const auto png = make_png({ihdr, idat, kIend});
  return {
      {"one image", png, true},
      {"two image data chunks", make_png({ihdr, idat, idat, kIend}), true},
      {"text before the image data",
       make_png({ihdr, make_chunk("tEXt", {'a', 0}), idat, kIend}),
       true},
      // The probe does not read past the first image data.
      {"animation control after the image data",
       make_png({ihdr, idat, actl, kIend}),
       true},
      {"trailing data", concat({png, Bytes{0}}), true},
      {"two images", concat({png, png}), true},
      {"no end", make_png({ihdr, idat}), true},
      {"truncated end", Bytes(png.begin(), png.end() - 4), true},
      {"encoded", encode_png(AV_PIX_FMT_RGB24, 32, 16, {1, 1}), true},
      {"animated", make_png({ihdr, actl, idat, kIend}), false},
      {"no header", make_png({idat, kIend}), false},
      {"header not first",
       make_png({make_chunk("tEXt", {'a', 0}), ihdr, idat, kIend}),
       false},
      {"no image data", make_png({ihdr, kIend}), false},
      {"signature only", kSignature, false},
      {"empty", {}, false},
      {"JPEG", Bytes{0xFF, 0xD8, 0xFF, 0xE0, 0, 16}, false},
  };
}

TEST(PlainPngTest, AcceptsThePngImagesThatAreNotAnimated) {
  for (const auto& [name, data, expected] : png_head_cases()) {
    EXPECT_EQ(is_plain_png(data), expected) << name;
  }
}

// When `is_plain_png` accepts the data, the format probe chooses `png_pipe`
// too. When it does not, the probe runs, so its choice does not matter.
TEST(PlainPngTest, MatchesTheFormatProbe) {
  for (const auto& [name, data, expected] : png_head_cases()) {
    if (is_plain_png(data)) {
      EXPECT_EQ(probe_format(data), "png_pipe") << name;
    }
  }
}

TEST(PlainPngTest, InputFormatOfBytes) {
  const auto png = encode_png(AV_PIX_FMT_RGB24, 32, 16, {1, 1});
  const std::string_view data{
      reinterpret_cast<const char*>(png.data()), png.size()};
  EXPECT_EQ(get_png_input_format(data, std::nullopt), "png_pipe");
  EXPECT_EQ(get_png_input_format(data, OptionDict{}), "png_pipe");
  EXPECT_EQ(
      get_png_input_format(data, OptionDict{{"probesize", "32"}}),
      std::nullopt);
  const std::string jpeg{"\xFF\xD8\xFF\xE0"};
  EXPECT_EQ(get_png_input_format(jpeg, std::nullopt), std::nullopt);
}

// A file that is removed with the object.
class TempFile {
  std::filesystem::path path_;

 public:
  TempFile(const std::string& name, const Bytes& data)
      : path_(
            std::filesystem::temp_directory_path() /
            ("spdl_" + std::to_string(std::random_device{}()) + "_" + name)) {
    std::ofstream out{path_, std::ios::binary};
    out.write(reinterpret_cast<const char*>(data.data()), data.size());
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  TempFile(TempFile&&) = delete;
  TempFile& operator=(TempFile&&) = delete;
  ~TempFile() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }
  std::string str() const {
    return path_.string();
  }
};

TEST(PlainPngTest, OpensPngPaths) {
  const auto png = encode_png(AV_PIX_FMT_RGB24, 32, 16, {1, 1});
  const std::vector<std::pair<std::string, Bytes>> pngs{
      {"single.png", png},
      {"single.PNG", png},
      {"trailing.png", concat({png, Bytes{0}})},
      {"two.png", concat({png, png})},
  };
  for (const auto& [name, data] : pngs) {
    TempFile file{name, data};
    auto fmt_ctx = open_png_path(file.str(), std::nullopt);
    ASSERT_TRUE(fmt_ctx) << name;
    EXPECT_STREQ(fmt_ctx->iformat->name, "png_pipe");
    EXPECT_EQ(avio_tell(fmt_ctx->pb), 0);
    // With FFmpeg 6, the stream-info probe runs (see `fill_png_stream_info`).
    EXPECT_EQ(
        fill_png_stream_info(fmt_ctx.get()),
        LIBAVCODEC_VERSION_MAJOR == 60 ? -1 : 0);
  }
  const Bytes jpeg{0xFF, 0xD8, 0xFF, 0xE0, 0, 16};
  const auto ihdr = make_ihdr(16, 8, 8, 2);
  const auto animated = make_png(
      {ihdr,
       make_chunk("acTL", {0, 0, 0, 2, 0, 0, 0, 0}),
       make_chunk("IDAT", Bytes(20, 0)),
       kIend});
  const std::vector<std::pair<std::string, Bytes>> others{
      {"single.jpg", png},
      {"jpeg.png", jpeg},
      {"animated.png", animated},
      {"frame%03d.png", png},
      {"frame*.png", png},
  };
  for (const auto& [name, data] : others) {
    TempFile file{name, data};
    EXPECT_FALSE(open_png_path(file.str(), std::nullopt)) << name;
  }
  EXPECT_FALSE(open_png_path("/nonexistent/single.png", std::nullopt));
  TempFile file{"options.png", png};
  EXPECT_FALSE(open_png_path(file.str(), OptionDict{{"probesize", "32"}}));
}

} // namespace
} // namespace spdl::core::detail
