/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include "encode_output.h"

#include <libspdl/core/png_encoding.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <climits>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace nb = nanobind;

namespace spdl::core::ext {
namespace {

constexpr std::array<std::string_view, 6> kFilters =
    {"none", "sub", "up", "average", "paeth", "adaptive"};

PngFilter to_filter(std::string_view name) {
  for (size_t i = 0; i < kFilters.size(); ++i) {
    if (kFilters[i] == name) {
      return static_cast<PngFilter>(i);
    }
  }
  throw nb::value_error(
      ("`filter` must be one of \"none\", \"sub\", \"up\", \"average\", "
       "\"paeth\" and \"adaptive\". Found: \"" +
       std::string{name} + "\".")
          .c_str());
}

PngEncodeConfig make_config(int compression_level, std::string_view filter) {
  return {.compression_level = compression_level, .filter = to_filter(filter)};
}

using Images = nb::ndarray<const uint8_t, nb::device::cpu, nb::c_contig>;

std::vector<PngImage> to_images(const Images& data, bool batch) {
  const size_t ndim = batch ? 4 : 3;
  if (data.ndim() != ndim) {
    throw nb::value_error((std::string{"The data must have the shape "} +
                           (batch ? "(N, H, W, C)" : "(H, W, C)") + ". Found " +
                           std::to_string(data.ndim()) + " dimensions.")
                              .c_str());
  }
  const size_t n = batch ? data.shape(0) : 1;
  const size_t h = data.shape(ndim - 3), w = data.shape(ndim - 2),
               c = data.shape(ndim - 1);
  // PNG images are at most 2^31 - 1 pixels on each side.
  if (h > INT_MAX || w > INT_MAX || c > INT_MAX) {
    throw nb::value_error("The image is too large.");
  }
  std::vector<PngImage> images;
  images.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    images.push_back(
        {.data = data.data() + i * h * w * c,
         .height = static_cast<int>(h),
         .width = static_cast<int>(w),
         .channels = static_cast<int>(c)});
  }
  return images;
}

std::vector<PngImage> to_images(const std::vector<Images>& frames) {
  std::vector<PngImage> images;
  images.reserve(frames.size());
  for (const auto& f : frames) {
    images.push_back(to_images(f, false).front());
  }
  return images;
}

nb::object encode_batch(
    const std::vector<PngImage>& images,
    const PngEncodeConfig& config,
    int num_threads,
    bool packed,
    nb::handle out) {
  return ::spdl::ext::encode_many(
      out,
      packed,
      images.size(),
      [&](Writer& writer) {
        return encode_png_batch(images, config, num_threads, writer);
      },
      [&](std::span<Writer* const> writers,
          const std::function<void(size_t)>& done) {
        encode_png_batch(images, config, num_threads, writers, done);
      });
}

} // namespace

void register_png(nb::module_& m) {
  m.def(
      "encode_png",
      [](const Images& data,
         int compression_level,
         const std::string& filter,
         nb::handle out) {
        const auto image = to_images(data, false).front();
        const auto config = make_config(compression_level, filter);
        return ::spdl::ext::encode_one(out, [&](Writer& writer) {
          return encode_png(image, config, writer);
        });
      },
      nb::arg("data").noconvert(),
      nb::kw_only(),
      nb::arg("compression_level"),
      nb::arg("filter"),
      nb::arg("out").none(),
      "Encode an image (``H, W, C``; ``C`` from 1 to 4, ``uint8``) to PNG. "
      "Returns ``bytes``, or with ``out``, the number of bytes written to "
      "``out.write``.");
  m.def(
      "encode_png_batch",
      [](const Images& frames,
         int compression_level,
         const std::string& filter,
         int num_threads,
         bool packed,
         nb::handle out) {
        return encode_batch(
            to_images(frames, true),
            make_config(compression_level, filter),
            num_threads,
            packed,
            out);
      },
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      nb::arg("compression_level"),
      nb::arg("filter"),
      nb::arg("num_threads"),
      nb::arg("packed"),
      nb::arg("out").none());
  m.def(
      "encode_png_batch",
      [](const std::vector<Images>& frames,
         int compression_level,
         const std::string& filter,
         int num_threads,
         bool packed,
         nb::handle out) {
        return encode_batch(
            to_images(frames),
            make_config(compression_level, filter),
            num_threads,
            packed,
            out);
      },
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      nb::arg("compression_level"),
      nb::arg("filter"),
      nb::arg("num_threads"),
      nb::arg("packed"),
      nb::arg("out").none(),
      "Encode images to PNG on ``num_threads`` threads (``0``: the number of "
      "CPUs). Returns a list of ``bytes``, or with ``packed``, one ``bytes`` "
      "object and the offsets of the images in it. With ``out``, writes the "
      "images to ``out.write`` one after another and returns the offsets.");

  auto save = [](const std::vector<std::string>& paths,
                 const std::vector<PngImage>& images,
                 const PngEncodeConfig& config,
                 int num_threads) {
    nb::gil_scoped_release _;
    save_png_batch(images, paths, config, num_threads);
  };
  m.def(
      "save_png_batch",
      [save](
          const std::vector<std::string>& paths,
          const Images& frames,
          int compression_level,
          const std::string& filter,
          int num_threads) {
        save(
            paths,
            to_images(frames, true),
            make_config(compression_level, filter),
            num_threads);
      },
      nb::arg("paths"),
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      nb::arg("compression_level"),
      nb::arg("filter"),
      nb::arg("num_threads"));
  m.def(
      "save_png_batch",
      [save](
          const std::vector<std::string>& paths,
          const std::vector<Images>& frames,
          int compression_level,
          const std::string& filter,
          int num_threads) {
        save(
            paths,
            to_images(frames),
            make_config(compression_level, filter),
            num_threads);
      },
      nb::arg("paths"),
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      nb::arg("compression_level"),
      nb::arg("filter"),
      nb::arg("num_threads"),
      "Encode images to PNG and write each to its path, on ``num_threads`` "
      "threads (``0``: the number of CPUs).");
}

} // namespace spdl::core::ext
