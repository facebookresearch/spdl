/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/detail/yuv_to_rgb.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace spdl::core::detail {
namespace {

// A random YUV image, with the planes padded like decoded frames.
struct Image {
  std::vector<uint8_t> planes[3];
  YuvPlanes yuv{};

  Image(int width, int height, YuvSubsampling s, int bits, uint32_t seed) {
    std::mt19937 rng{seed};
    const int bytes = bits > 8 ? 2 : 1;
    const int cw = s == YuvSubsampling::S444 ? width : (width + 1) / 2;
    const int ch = s == YuvSubsampling::S420 ? (height + 1) / 2 : height;
    const int max = (1 << bits) - 1;
    yuv.width = width;
    yuv.height = height;
    yuv.subsampling = s;
    yuv.bits = bits;
    for (int p = 0; p < 3; ++p) {
      const int w = p == 0 ? width : cw;
      const int h = p == 0 ? height : ch;
      const ptrdiff_t linesize = (w * bytes + 63) / 64 * 64 + 32;
      planes[p].assign(static_cast<size_t>(linesize * h), 0);
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const int v = static_cast<int>(rng() % (max + 1));
          uint8_t* q = planes[p].data() + linesize * y + x * bytes;
          if (bytes == 1) {
            *q = static_cast<uint8_t>(v);
          } else {
            const auto w16 = static_cast<uint16_t>(v);
            std::memcpy(q, &w16, 2);
          }
        }
      }
      yuv.data[p] = planes[p].data();
      yuv.linesize[p] = linesize;
    }
  }

  int sample(int p, int x, int y) const {
    const int hs = p > 0 && yuv.subsampling != YuvSubsampling::S444;
    const int vs = p > 0 && yuv.subsampling == YuvSubsampling::S420;
    const uint8_t* q = yuv.data[p] + yuv.linesize[p] * (y >> vs) +
        (x >> hs) * (yuv.bits > 8 ? 2 : 1);
    if (yuv.bits == 8) {
      return *q;
    }
    uint16_t w16 = 0;
    std::memcpy(&w16, q, 2);
    return w16;
  }
};

std::vector<uint8_t> convert(
    const Image& image,
    const YuvToRgbCoefficients& c,
    RgbOrder order,
    YuvToRgbImpl impl) {
  const ptrdiff_t linesize = image.yuv.width * 3 + 5;
  std::vector<uint8_t> out(static_cast<size_t>(linesize * image.yuv.height), 0);
  yuv_to_rgb(
      image.yuv, c, order, out.data(), linesize, 0, image.yuv.height, impl);
  return out;
}

constexpr ColorMatrix kMatrices[] = {
    ColorMatrix::BT601,
    ColorMatrix::BT709,
    ColorMatrix::BT2020};
constexpr ColorRange kRanges[] = {ColorRange::Limited, ColorRange::Full};
constexpr YuvToRgbImpl kImpls[] = {
    YuvToRgbImpl::Scalar,
    YuvToRgbImpl::Vector,
    YuvToRgbImpl::AVX2,
    YuvToRgbImpl::AVX512,
    YuvToRgbImpl::NEON};
constexpr YuvSubsampling kSubsamplings[] = {
    YuvSubsampling::S420,
    YuvSubsampling::S422,
    YuvSubsampling::S444};

TEST(YuvToRgbTest, ImplementationsAreBitExact) {
  // Widths with and without a tail of the vector loops.
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const auto s : kSubsamplings) {
      for (const int bits : {8, 10}) {
        for (const int width : {1, 15, 16, 33, 64, 95, 257, 340}) {
          for (const auto order : {RgbOrder::RGB, RgbOrder::BGR}) {
            for (const auto m : kMatrices) {
              for (const auto r : kRanges) {
                SCOPED_TRACE(
                    std::string(to_string(impl)) + " bits=" +
                    std::to_string(bits) + " width=" + std::to_string(width) +
                    " subsampling=" + std::to_string(static_cast<int>(s)));
                const Image image{width, 7, s, bits, 7};
                const auto c =
                    make_yuv_to_rgb_coefficients(get_yuv_to_rgb(m, r), bits);
                EXPECT_EQ(
                    convert(image, c, order, impl),
                    convert(image, c, order, YuvToRgbImpl::Scalar));
              }
            }
          }
        }
      }
    }
  }
}

TEST(YuvToRgbTest, NoWritesPastTheOutput) {
  // Rows packed without padding, into a buffer of exactly their size: no
  // implementation writes past the last row (checked by guard bytes, and by
  // AddressSanitizer on the exact allocation), for every width up to 128,
  // and wide rows, with odd and even heights.
  constexpr size_t kGuard = 64;
  std::vector<int> widths;
  for (int w = 1; w <= 128; ++w) {
    widths.push_back(w);
  }
  widths.insert(widths.end(), {456, 1288, 1920});
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const auto s : kSubsamplings) {
      for (const int bits : {8, 10}) {
        const auto c = make_yuv_to_rgb_coefficients(
            get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), bits);
        for (const int width : widths) {
          for (const int height : {1, 2, 3}) {
            SCOPED_TRACE(
                std::string(to_string(impl)) + " bits=" + std::to_string(bits) +
                " width=" + std::to_string(width) +
                " height=" + std::to_string(height));
            const Image image{width, height, s, bits, 13};
            const size_t size = static_cast<size_t>(3 * width * height);
            std::vector<uint8_t> guarded(size + kGuard, 0xAB);
            yuv_to_rgb(
                image.yuv,
                c,
                RgbOrder::RGB,
                guarded.data(),
                3 * width,
                0,
                height,
                impl);
            EXPECT_TRUE(
                std::all_of(
                    guarded.begin() + static_cast<ptrdiff_t>(size),
                    guarded.end(),
                    [](uint8_t b) { return b == 0xAB; }));
            auto exact = std::make_unique<uint8_t[]>(size);
            yuv_to_rgb(
                image.yuv,
                c,
                RgbOrder::RGB,
                exact.get(),
                3 * width,
                0,
                height,
                impl);
            EXPECT_TRUE(
                std::equal(exact.get(), exact.get() + size, guarded.begin()));
          }
        }
      }
    }
  }
}

TEST(YuvToRgbTest, WithinOneOfFloat) {
  // The float conversion, rounded half up and clamped.
  for (const int bits : {8, 10}) {
    for (const auto m : kMatrices) {
      for (const auto r : kRanges) {
        const auto f = get_yuv_to_rgb(m, r);
        const auto c = make_yuv_to_rgb_coefficients(f, bits);
        const Image image{64, 64, YuvSubsampling::S444, bits, 11};
        const auto out = convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
        const ptrdiff_t linesize = 64 * 3 + 5;
        const double scale = 1 << (bits - 8);
        int max_diff = 0;
        for (int y = 0; y < 64; ++y) {
          for (int x = 0; x < 64; ++x) {
            const double yy = image.sample(0, x, y) / scale - f.y_offset;
            const double u = image.sample(1, x, y) / scale - 128;
            const double v = image.sample(2, x, y) / scale - 128;
            for (int k = 0; k < 3; ++k) {
              const double ref = f.m[k][0] * yy + f.m[k][1] * u + f.m[k][2] * v;
              const int expected =
                  std::clamp(static_cast<int>(std::floor(ref + 0.5)), 0, 255);
              const int got =
                  out[static_cast<size_t>(linesize * y + 3 * x + k)];
              max_diff = (std::max)(max_diff, std::abs(got - expected));
            }
          }
        }
        EXPECT_LE(max_diff, 1);
      }
    }
  }
}

TEST(YuvToRgbTest, ChromaIsSharedByItsBlock) {
  // Constant chroma of each 2x2 block: the four pixels differ only by luma.
  Image image{4, 2, YuvSubsampling::S420, 8, 3};
  std::fill(image.planes[0].begin(), image.planes[0].end(), 100);
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), 8);
  const auto out = convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Scalar);
  const ptrdiff_t linesize = 4 * 3 + 5;
  for (int k = 0; k < 3; ++k) {
    EXPECT_EQ(out[k], out[3 + k]);
    EXPECT_EQ(out[k], out[linesize + k]);
    EXPECT_EQ(out[k], out[linesize + 3 + k]);
  }
}

TEST(YuvToRgbTest, Rows) {
  // Rows converted in parts give the same output.
  const Image image{40, 9, YuvSubsampling::S420, 8, 5};
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Limited), 8);
  const auto whole = convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
  const ptrdiff_t linesize = 40 * 3 + 5;
  std::vector<uint8_t> parts(whole.size(), 0);
  yuv_to_rgb(image.yuv, c, RgbOrder::RGB, parts.data(), linesize, 0, 4);
  yuv_to_rgb(image.yuv, c, RgbOrder::RGB, parts.data(), linesize, 4, 9);
  EXPECT_EQ(parts, whole);
}

// The conversion of `YuvToRgbCoefficients`, one pixel at a time, with
// pixel (x, y) taking the chroma sample (x >> hs, y >> vs). With an odd
// width or height, the last column or row takes the last chroma sample.
std::vector<uint8_t> nearest_chroma_reference(
    const Image& image,
    const YuvToRgbCoefficients& c,
    ptrdiff_t linesize) {
  const int shift = image.yuv.bits > 8 ? 5 : 7;
  const auto mul = [](int32_t a, int32_t k) {
    return (a * k + (1 << 14)) >> 15;
  };
  const auto sat = [](int32_t v) {
    return static_cast<uint8_t>(std::clamp((v + 16) >> 5, 0, 255));
  };
  std::vector<uint8_t> out(static_cast<size_t>(linesize * image.yuv.height), 0);
  for (int y = 0; y < image.yuv.height; ++y) {
    for (int x = 0; x < image.yuv.width; ++x) {
      const int32_t yy =
          mul((image.sample(0, x, y) - c.y_offset) * (1 << shift), c.cy);
      const int32_t u = (image.sample(1, x, y) - c.c_offset) * (1 << shift);
      const int32_t v = (image.sample(2, x, y) - c.c_offset) * (1 << shift);
      uint8_t* p = out.data() + linesize * y + 3 * x;
      p[0] = sat(yy + mul(v, c.crv));
      p[1] = sat(yy + mul(u, c.cgu) + mul(v, c.cgv));
      p[2] = sat(yy + mul(u, c.cbu));
    }
  }
  return out;
}

TEST(YuvToRgbTest, OddSizesTakeTheNearestChroma) {
  // 4:2:0 sizes with an odd width, an odd height or both: the chroma planes
  // are ceil(W/2) x ceil(H/2), and every implementation gives the reference,
  // the last column and row included.
  const std::pair<int, int> sizes[] = {
      {1, 1}, {3, 3}, {499, 375}, {499, 376}, {500, 375}};
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Full), 8);
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const auto& [width, height] : sizes) {
      SCOPED_TRACE(
          std::string(to_string(impl)) + " " + std::to_string(width) + "x" +
          std::to_string(height));
      const Image image{width, height, YuvSubsampling::S420, 8, 17};
      EXPECT_EQ(
          convert(image, c, RgbOrder::RGB, impl),
          nearest_chroma_reference(image, c, width * 3 + 5));
    }
  }
}

// A random 10-bit 4:2:0 image with `ChromaUpsampling::Bicubic`.
Image bicubic_image(int width, int height, uint32_t seed) {
  Image image{width, height, YuvSubsampling::S420, 10, seed};
  image.yuv.chroma = ChromaUpsampling::Bicubic;
  return image;
}

TEST(YuvToRgbTest, BicubicImplementationsAreBitExact) {
  // Widths with and without a tail of the vector loops (of 8, 16 and 32
  // chroma samples), and heights with one or two chroma rows, where the
  // rows beyond the edges repeat.
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const int width : {1, 2, 15, 16, 17, 31, 32, 33, 64, 95, 257, 340}) {
      for (const int height : {1, 2, 3, 4, 7}) {
        for (const auto order : {RgbOrder::RGB, RgbOrder::BGR}) {
          for (const auto m : kMatrices) {
            SCOPED_TRACE(
                std::string(to_string(impl)) + " width=" +
                std::to_string(width) + " height=" + std::to_string(height));
            const auto image = bicubic_image(width, height, 7);
            const auto c = make_yuv_to_rgb_coefficients(
                get_yuv_to_rgb(m, ColorRange::Limited), 10);
            EXPECT_EQ(
                convert(image, c, order, impl),
                convert(image, c, order, YuvToRgbImpl::Scalar));
          }
        }
      }
    }
  }
}

TEST(YuvToRgbTest, BicubicNoWritesPastTheOutput) {
  // As `NoWritesPastTheOutput`, with interpolated chroma rows.
  constexpr size_t kGuard = 64;
  std::vector<int> widths;
  for (int w = 1; w <= 128; ++w) {
    widths.push_back(w);
  }
  widths.insert(widths.end(), {456, 1288, 1920});
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT2020, ColorRange::Limited), 10);
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const int width : widths) {
      for (const int height : {1, 2, 3}) {
        SCOPED_TRACE(
            std::string(to_string(impl)) + " width=" + std::to_string(width) +
            " height=" + std::to_string(height));
        const auto image = bicubic_image(width, height, 13);
        const size_t size = static_cast<size_t>(3 * width * height);
        std::vector<uint8_t> guarded(size + kGuard, 0xAB);
        yuv_to_rgb(
            image.yuv,
            c,
            RgbOrder::RGB,
            guarded.data(),
            3 * width,
            0,
            height,
            impl);
        EXPECT_TRUE(
            std::all_of(
                guarded.begin() + static_cast<ptrdiff_t>(size),
                guarded.end(),
                [](uint8_t b) { return b == 0xAB; }));
        auto exact = std::make_unique<uint8_t[]>(size);
        yuv_to_rgb(
            image.yuv,
            c,
            RgbOrder::RGB,
            exact.get(),
            3 * width,
            0,
            height,
            impl);
        EXPECT_TRUE(
            std::equal(exact.get(), exact.get() + size, guarded.begin()));
      }
    }
  }
}

// The interpolated chroma of plane `p` at the pixel `(x, y)`, as
// `kChromaTermBits` defines it.
int interpolate(const Image& image, int p, int x, int y) {
  const int last = (image.yuv.height + 1) / 2 - 1;
  const int parity = y & 1;
  const double scale = 1 << (kChromaTapBits - kChromaTermBits);
  int sum = 0;
  for (int t = 0; t < 4; ++t) {
    const int r = std::clamp((y >> 1) - 2 + parity + t, 0, last);
    const int s = image.sample(p, x, 2 * r);
    sum += static_cast<int>(std::floor(s * kChromaTaps[parity][t] / scale));
  }
  const int round = 1 << (kChromaTermBits - 1);
  return std::clamp((sum + round) >> kChromaTermBits, 0, 1023);
}

TEST(YuvToRgbTest, BicubicFollowsTheDefinition) {
  // The chroma interpolated as `kChromaTermBits` defines it, then converted
  // with the arithmetic of `YuvToRgbCoefficients`, gives the same bytes.
  constexpr int kWidth = 38;
  constexpr int kHeight = 11;
  for (const auto m : kMatrices) {
    for (const auto r : kRanges) {
      const auto c = make_yuv_to_rgb_coefficients(get_yuv_to_rgb(m, r), 10);
      const auto image = bicubic_image(kWidth, kHeight, 29);
      const auto mul = [](int a, int k) { return (a * k + (1 << 14)) >> 15; };
      const auto sat = [](int v) { return std::clamp(v >> 5, 0, 255); };
      const ptrdiff_t linesize = kWidth * 3 + 5;
      std::vector<uint8_t> expected(static_cast<size_t>(linesize * kHeight), 0);
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
          const int yy = mul((image.sample(0, x, y) - c.y_offset) << 5, c.cy);
          const int u = (interpolate(image, 1, x, y) - c.c_offset) << 5;
          const int v = (interpolate(image, 2, x, y) - c.c_offset) << 5;
          uint8_t* out = expected.data() + linesize * y + 3 * x;
          out[0] = static_cast<uint8_t>(sat(yy + mul(v, c.crv) + 16));
          out[1] = static_cast<uint8_t>(
              sat(yy + mul(u, c.cgu) + mul(v, c.cgv) + 16));
          out[2] = static_cast<uint8_t>(sat(yy + mul(u, c.cbu) + 16));
        }
      }
      EXPECT_EQ(
          convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Scalar), expected);
      EXPECT_EQ(convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto), expected);
    }
  }
}

// The bicubic kernel (B = 0, C = 0.6) at the distance `d`.
double bicubic(double d) {
  constexpr double kC = 0.6;
  d = std::abs(d);
  if (d < 1) {
    return (2 - kC) * d * d * d - (3 - kC) * d * d + 1;
  }
  if (d < 2) {
    return kC * (-d * d * d + 5 * d * d - 8 * d + 4);
  }
  return 0;
}

TEST(YuvToRgbTest, BicubicWithinOneOfFloat) {
  // The chroma rows interpolated in floating point to each luma row (the
  // chroma row `k` is midway between the luma rows `2k` and `2k + 1`, and the
  // rows beyond the edges repeat the edge rows), clamped to the sample
  // range, then converted in floating point, rounded half up and clamped.
  constexpr int kSize = 64;
  for (const auto m : kMatrices) {
    for (const auto r : kRanges) {
      const auto f = get_yuv_to_rgb(m, r);
      const auto c = make_yuv_to_rgb_coefficients(f, 10);
      const auto image = bicubic_image(kSize, kSize, 17);
      const auto out = convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
      const ptrdiff_t linesize = kSize * 3 + 5;
      int max_diff = 0;
      for (int y = 0; y < kSize; ++y) {
        const double pos = (y >> 1) - 0.25 + 0.5 * (y & 1);
        for (int x = 0; x < kSize; ++x) {
          double chroma[2] = {0, 0};
          for (int p = 1; p < 3; ++p) {
            double v = 0;
            for (int k = (y >> 1) - 2; k <= (y >> 1) + 2; ++k) {
              const int row = std::clamp(k, 0, kSize / 2 - 1);
              v += bicubic(pos - k) * image.sample(p, x, 2 * row);
            }
            chroma[p - 1] = std::clamp(v, 0.0, 1023.0) / 4 - 128;
          }
          const double yy = image.sample(0, x, y) / 4.0 - f.y_offset;
          for (int k = 0; k < 3; ++k) {
            const double ref =
                f.m[k][0] * yy + f.m[k][1] * chroma[0] + f.m[k][2] * chroma[1];
            const int expected =
                std::clamp(static_cast<int>(std::floor(ref + 0.5)), 0, 255);
            const int got = out[static_cast<size_t>(linesize * y + 3 * x + k)];
            max_diff = (std::max)(max_diff, std::abs(got - expected));
          }
        }
      }
      EXPECT_LE(max_diff, 1);
    }
  }
}

TEST(YuvToRgbTest, BicubicOfConstantColumnsIsReplicate) {
  // Chroma that is the same in every row of a column: the interpolation gives
  // it back, so the output is that of replicated chroma.
  auto image = bicubic_image(40, 10, 19);
  for (int p = 1; p < 3; ++p) {
    const ptrdiff_t ls = image.yuv.linesize[p];
    for (int y = 1; y < 5; ++y) {
      std::memcpy(
          image.planes[p].data() + ls * y,
          image.planes[p].data(),
          static_cast<size_t>(ls));
    }
  }
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), 10);
  const auto interpolated =
      convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
  image.yuv.chroma = ChromaUpsampling::Replicate;
  EXPECT_EQ(
      interpolated, convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Scalar));
}

TEST(YuvToRgbTest, BicubicRows) {
  // Rows converted in parts (each starting at an odd or an even row) give the
  // same output.
  const auto image = bicubic_image(40, 9, 23);
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT2020, ColorRange::Limited), 10);
  const auto whole = convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
  const ptrdiff_t linesize = 40 * 3 + 5;
  std::vector<uint8_t> parts(whole.size(), 0);
  for (const auto& [begin, end] :
       {std::pair{0, 3}, std::pair{3, 4}, std::pair{4, 9}}) {
    yuv_to_rgb(image.yuv, c, RgbOrder::RGB, parts.data(), linesize, begin, end);
  }
  EXPECT_EQ(parts, whole);
}

TEST(YuvToRgbTest, BicubicOnlyChangesTenBit420) {
  // 4:2:2 and 4:4:4 samples have a chroma row for each luma row, so
  // `Bicubic` does not change them.
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), 10);
  for (const auto s : {YuvSubsampling::S422, YuvSubsampling::S444}) {
    Image image{33, 5, s, 10, 31};
    const auto replicated =
        convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
    image.yuv.chroma = ChromaUpsampling::Bicubic;
    EXPECT_EQ(convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto), replicated);
  }
}

// A random 4:2:0 or 4:2:2 image with `ChromaUpsampling::Bilinear`.
Image bilinear_image(
    int width,
    int height,
    YuvSubsampling s,
    int bits,
    uint32_t seed,
    ChromaSiting h = ChromaSiting::Center,
    ChromaSiting v = ChromaSiting::Center) {
  Image image{width, height, s, bits, seed};
  image.yuv.chroma = ChromaUpsampling::Bilinear;
  image.yuv.h_siting = h;
  image.yuv.v_siting = v;
  return image;
}

constexpr ChromaSiting kSitings[] = {
    ChromaSiting::Center,
    ChromaSiting::Cosited};

TEST(YuvToRgbTest, BilinearImplementationsAreBitExact) {
  // Widths with and without a tail of the vector loops (of 8 and 16 chroma
  // samples, and of the 4:4:4 conversion), heights with one or more chroma
  // rows, every siting, and the arithmetic of `YuvToRgbCoefficients` and of
  // the reference JPEG decoder.
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const auto s : {YuvSubsampling::S420, YuvSubsampling::S422}) {
      for (const int bits : {8, 10}) {
        for (const int width :
             {5, 6, 7, 15, 16, 17, 31, 32, 33, 34, 64, 95, 257, 340}) {
          for (const int height : {1, 2, 3, 7}) {
            for (const auto h : kSitings) {
              for (const auto v : kSitings) {
                for (const bool jpeg : {false, true}) {
                  if (jpeg && bits != 8) {
                    continue;
                  }
                  SCOPED_TRACE(
                      std::string(to_string(impl)) +
                      " bits=" + std::to_string(bits) + " " +
                      std::to_string(width) + "x" + std::to_string(height) +
                      " subsampling=" + std::to_string(static_cast<int>(s)) +
                      " jpeg=" + std::to_string(jpeg));
                  const auto image =
                      bilinear_image(width, height, s, bits, 7, h, v);
                  const auto c = jpeg
                      ? make_jpeg_yuv_to_rgb_coefficients()
                      : make_yuv_to_rgb_coefficients(
                            get_yuv_to_rgb(
                                ColorMatrix::BT709, ColorRange::Limited),
                            bits);
                  for (const auto order : {RgbOrder::RGB, RgbOrder::BGR}) {
                    EXPECT_EQ(
                        convert(image, c, order, impl),
                        convert(image, c, order, YuvToRgbImpl::Scalar));
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST(YuvToRgbTest, JpegArithmeticImplementationsAreBitExact) {
  // The arithmetic of the reference JPEG decoder with replicated chroma, as
  // tiny images take it.
  const auto c = make_jpeg_yuv_to_rgb_coefficients();
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const auto s : kSubsamplings) {
      for (const int width : {1, 15, 16, 33, 64, 95, 257, 340}) {
        SCOPED_TRACE(
            std::string(to_string(impl)) + " width=" + std::to_string(width));
        const Image image{width, 7, s, 8, 7};
        EXPECT_EQ(
            convert(image, c, RgbOrder::RGB, impl),
            convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Scalar));
      }
    }
  }
}

TEST(YuvToRgbTest, BilinearNoWritesPastTheOutput) {
  // As `NoWritesPastTheOutput`, with interpolated chroma.
  constexpr size_t kGuard = 64;
  std::vector<int> widths;
  for (int w = 1; w <= 128; ++w) {
    widths.push_back(w);
  }
  widths.insert(widths.end(), {456, 1288, 1920});
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const auto s : {YuvSubsampling::S420, YuvSubsampling::S422}) {
      for (const int bits : {8, 10}) {
        const auto c = make_yuv_to_rgb_coefficients(
            get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), bits);
        for (const int width : widths) {
          for (const int height : {1, 2, 3}) {
            SCOPED_TRACE(
                std::string(to_string(impl)) + " bits=" + std::to_string(bits) +
                " width=" + std::to_string(width) +
                " height=" + std::to_string(height));
            const auto image = bilinear_image(width, height, s, bits, 13);
            const size_t size = static_cast<size_t>(3 * width * height);
            std::vector<uint8_t> guarded(size + kGuard, 0xAB);
            yuv_to_rgb(
                image.yuv,
                c,
                RgbOrder::RGB,
                guarded.data(),
                3 * width,
                0,
                height,
                impl);
            EXPECT_TRUE(
                std::all_of(
                    guarded.begin() + static_cast<ptrdiff_t>(size),
                    guarded.end(),
                    [](uint8_t b) { return b == 0xAB; }));
            auto exact = std::make_unique<uint8_t[]>(size);
            yuv_to_rgb(
                image.yuv,
                c,
                RgbOrder::RGB,
                exact.get(),
                3 * width,
                0,
                height,
                impl);
            EXPECT_TRUE(
                std::equal(exact.get(), exact.get() + size, guarded.begin()));
          }
        }
      }
    }
  }
}

// The decoding of the reference JPEG decoder (IJG's `jdsample.c` and
// `jdcolor.c`), written from its definition: the chroma of each plane is
// upsampled with the triangle filter ("fancy upsampling") of 2:1 horizontal
// (4:2:2) or 2:1 horizontal and vertical (4:2:0) subsampling, with its
// rounding, then converted with its tables. Planes at most 2 samples wide
// are replicated. The rows beyond the edges repeat the edge rows.
std::vector<uint8_t> reference_jpeg_decoding(
    const Image& image,
    ptrdiff_t linesize) {
  const int width = image.yuv.width;
  const int height = image.yuv.height;
  const bool v2 = image.yuv.subsampling == YuvSubsampling::S420;
  const int cw = (width + 1) / 2;
  const int ch = v2 ? (height + 1) / 2 : height;
  const auto c = [&](int p, int x, int y) {
    const uint8_t* q = image.yuv.data[p] + image.yuv.linesize[p] * y;
    return static_cast<int>(q[std::clamp(x, 0, cw - 1)]);
  };
  // The upsampled planes, `2 * cw` wide.
  std::vector<int> up[2];
  for (int p = 1; p < 3; ++p) {
    auto& out = up[p - 1];
    out.assign(static_cast<size_t>(2 * cw * height), 0);
    for (int y = 0; y < height; ++y) {
      int* o = out.data() + static_cast<ptrdiff_t>(2 * cw) * y;
      if (cw <= 2) {
        for (int x = 0; x < 2 * cw; ++x) {
          o[x] = c(p, x / 2, v2 ? y / 2 : y);
        }
        continue;
      }
      if (!v2) {
        // h2v1_fancy_upsample
        o[0] = c(p, 0, y);
        o[1] = (c(p, 0, y) * 3 + c(p, 1, y) + 2) >> 2;
        for (int k = 1; k < cw - 1; ++k) {
          o[2 * k] = (c(p, k, y) * 3 + c(p, k - 1, y) + 1) >> 2;
          o[2 * k + 1] = (c(p, k, y) * 3 + c(p, k + 1, y) + 2) >> 2;
        }
        o[2 * cw - 2] = (c(p, cw - 1, y) * 3 + c(p, cw - 2, y) + 1) >> 2;
        o[2 * cw - 1] = c(p, cw - 1, y);
        continue;
      }
      // h2v2_fancy_upsample: the nearer row, and the row above (even luma
      // rows) or below (odd luma rows).
      const int r0 = y / 2;
      const int r1 = std::clamp(y & 1 ? r0 + 1 : r0 - 1, 0, ch - 1);
      const auto colsum = [&](int k) { return c(p, k, r0) * 3 + c(p, k, r1); };
      o[0] = (colsum(0) * 4 + 8) >> 4;
      o[1] = (colsum(0) * 3 + colsum(1) + 7) >> 4;
      for (int k = 1; k < cw - 1; ++k) {
        o[2 * k] = (colsum(k) * 3 + colsum(k - 1) + 8) >> 4;
        o[2 * k + 1] = (colsum(k) * 3 + colsum(k + 1) + 7) >> 4;
      }
      o[2 * cw - 2] = (colsum(cw - 1) * 3 + colsum(cw - 2) + 8) >> 4;
      o[2 * cw - 1] = (colsum(cw - 1) * 4 + 7) >> 4;
    }
  }
  // build_ycc_rgb_table and ycc_rgb_convert
  constexpr int kHalf = 1 << 15;
  const auto fix = [](double v) {
    return static_cast<int>(v * (1 << 16) + 0.5);
  };
  const auto limit = [](int v) {
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
  };
  std::vector<uint8_t> out(static_cast<size_t>(linesize * height), 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int yy = image.sample(0, x, y);
      const size_t i = static_cast<size_t>(2 * cw * y + x);
      const int cb = up[0][i] - 128;
      const int cr = up[1][i] - 128;
      uint8_t* o = out.data() + linesize * y + 3 * x;
      o[0] = limit(yy + ((fix(1.40200) * cr + kHalf) >> 16));
      o[1] =
          limit(yy + ((-fix(0.34414) * cb + kHalf - fix(0.71414) * cr) >> 16));
      o[2] = limit(yy + ((fix(1.77200) * cb + kHalf) >> 16));
    }
  }
  return out;
}

TEST(YuvToRgbTest, BilinearJpegIsTheReferenceDecoding) {
  // Every implementation gives the decoding of the reference JPEG decoder,
  // for even and odd sizes, tiny ones (whose chroma is replicated) included.
  const std::pair<int, int> sizes[] = {
      {1, 1},
      {2, 2},
      {3, 3},
      {4, 4},
      {5, 5},
      {6, 2},
      {7, 1},
      {17, 9},
      {455, 255},
      {456, 256},
      {499, 376}};
  const auto c = make_jpeg_yuv_to_rgb_coefficients();
  for (const auto impl : kImpls) {
    if (!is_available(impl)) {
      continue;
    }
    for (const auto s : {YuvSubsampling::S420, YuvSubsampling::S422}) {
      for (const auto& [width, height] : sizes) {
        SCOPED_TRACE(
            std::string(to_string(impl)) + " " + std::to_string(width) + "x" +
            std::to_string(height) +
            " subsampling=" + std::to_string(static_cast<int>(s)));
        const auto image = bilinear_image(width, height, s, 8, 41);
        EXPECT_EQ(
            convert(image, c, RgbOrder::RGB, impl),
            reference_jpeg_decoding(image, width * 3 + 5));
      }
    }
  }
}

// The bilinearly interpolated chroma of plane `p` at the pixel `(x, y)`, as
// `ChromaUpsampling::Bilinear` defines it for chroma planes more than 2 samples
// wide.
int interpolate_bilinear(const Image& image, int p, int x, int y) {
  const auto& yuv = image.yuv;
  const bool v2 = yuv.subsampling == YuvSubsampling::S420;
  const int cw = (yuv.width + 1) / 2;
  const int ch = v2 ? (yuv.height + 1) / 2 : yuv.height;
  // The weights (summing to 4) of the samples `k - 1`, `k` and `k + 1` for
  // the position `i` (`2k` or `2k + 1`).
  const auto weights = [](ChromaSiting siting, int i) {
    const bool center = siting == ChromaSiting::Center;
    if (i & 1) {
      return center ? std::array{0, 3, 1} : std::array{0, 2, 2};
    }
    return center ? std::array{1, 3, 0} : std::array{0, 4, 0};
  };
  const auto sample = [&](int cx, int cy) {
    return image.sample(
        p,
        2 * std::clamp(cx, 0, cw - 1),
        (v2 ? 2 : 1) * std::clamp(cy, 0, ch - 1));
  };
  const auto wh = weights(yuv.h_siting, x);
  const auto row = [&](int cy) {
    int sum = 0;
    for (int t = 0; t < 3; ++t) {
      sum += wh[t] * sample(x / 2 - 1 + t, cy);
    }
    return sum;
  };
  if (!v2) {
    return (row(y) + (x & 1 ? 2 : 1)) >> 2;
  }
  const auto wv = weights(yuv.v_siting, y);
  int sum = 0;
  for (int t = 0; t < 3; ++t) {
    sum += wv[t] * row(y / 2 - 1 + t);
  }
  return (sum + (x & 1 ? 7 : 8)) >> 4;
}

TEST(YuvToRgbTest, BilinearFollowsTheDefinition) {
  // The chroma interpolated as `ChromaUpsampling::Bilinear` defines it, for
  // every siting, as a 4:4:4 image, gives the same bytes.
  for (const auto s : {YuvSubsampling::S420, YuvSubsampling::S422}) {
    for (const int bits : {8, 10}) {
      for (const auto h : kSitings) {
        for (const auto v : kSitings) {
          for (const auto& [width, height] :
               {std::pair{38, 11}, std::pair{37, 12}, std::pair{5, 3}}) {
            const auto image = bilinear_image(width, height, s, bits, 43, h, v);
            Image full{width, height, YuvSubsampling::S444, bits, 43};
            full.planes[0] = image.planes[0];
            full.yuv.data[0] = full.planes[0].data();
            full.yuv.linesize[0] = image.yuv.linesize[0];
            for (int p = 1; p < 3; ++p) {
              for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                  const auto value = static_cast<uint16_t>(
                      interpolate_bilinear(image, p, x, y));
                  uint8_t* q = full.planes[p].data() +
                      full.yuv.linesize[p] * y + x * (bits > 8 ? 2 : 1);
                  if (bits == 8) {
                    *q = static_cast<uint8_t>(value);
                  } else {
                    std::memcpy(q, &value, 2);
                  }
                }
              }
            }
            const auto c = make_yuv_to_rgb_coefficients(
                get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), bits);
            EXPECT_EQ(
                convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto),
                convert(full, c, RgbOrder::RGB, YuvToRgbImpl::Scalar));
          }
        }
      }
    }
  }
}

TEST(YuvToRgbTest, BilinearRows) {
  // Rows converted in parts (each starting at an odd or an even row) give the
  // same output.
  const auto image = bilinear_image(40, 9, YuvSubsampling::S420, 8, 23);
  const auto c = make_jpeg_yuv_to_rgb_coefficients();
  const auto whole = convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
  const ptrdiff_t linesize = 40 * 3 + 5;
  std::vector<uint8_t> parts(whole.size(), 0);
  for (const auto& [begin, end] :
       {std::pair{0, 3}, std::pair{3, 4}, std::pair{4, 9}}) {
    yuv_to_rgb(image.yuv, c, RgbOrder::RGB, parts.data(), linesize, begin, end);
  }
  EXPECT_EQ(parts, whole);
}

TEST(YuvToRgbTest, BilinearOfConstantChromaIsReplicate) {
  // Constant chroma: the interpolation gives it back.
  auto image = bilinear_image(40, 10, YuvSubsampling::S420, 8, 19);
  for (int p = 1; p < 3; ++p) {
    std::fill(image.planes[p].begin(), image.planes[p].end(), 90 + 40 * p);
  }
  const auto c = make_yuv_to_rgb_coefficients(
      get_yuv_to_rgb(ColorMatrix::BT709, ColorRange::Limited), 8);
  const auto interpolated =
      convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Auto);
  image.yuv.chroma = ChromaUpsampling::Replicate;
  EXPECT_EQ(
      interpolated, convert(image, c, RgbOrder::RGB, YuvToRgbImpl::Scalar));
}

TEST(YuvToRgbTest, Errors) {
  const auto f = get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Limited);
  EXPECT_THROW(make_yuv_to_rgb_coefficients(f, 12), std::invalid_argument);
  auto g = f;
  g.m[0][1] = 0.1f;
  EXPECT_THROW(make_yuv_to_rgb_coefficients(g, 8), std::invalid_argument);
  // Interpolated chroma rows need 10-bit samples.
  Image image{8, 4, YuvSubsampling::S420, 8, 37};
  image.yuv.chroma = ChromaUpsampling::Bicubic;
  EXPECT_THROW(
      convert(
          image,
          make_yuv_to_rgb_coefficients(f, 8),
          RgbOrder::RGB,
          YuvToRgbImpl::Auto),
      std::invalid_argument);
  // The JPEG arithmetic needs 8-bit samples.
  const Image ten{8, 4, YuvSubsampling::S444, 10, 37};
  EXPECT_THROW(
      convert(
          ten,
          make_jpeg_yuv_to_rgb_coefficients(),
          RgbOrder::RGB,
          YuvToRgbImpl::Auto),
      std::invalid_argument);
}

} // namespace
} // namespace spdl::core::detail
