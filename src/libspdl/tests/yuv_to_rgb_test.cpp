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
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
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

TEST(YuvToRgbTest, Errors) {
  const auto f = get_yuv_to_rgb(ColorMatrix::BT601, ColorRange::Limited);
  EXPECT_THROW(make_yuv_to_rgb_coefficients(f, 12), std::invalid_argument);
  auto g = f;
  g.m[0][1] = 0.1f;
  EXPECT_THROW(make_yuv_to_rgb_coefficients(g, 8), std::invalid_argument);
}

} // namespace
} // namespace spdl::core::detail
