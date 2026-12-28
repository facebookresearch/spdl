/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/webp/decoding.h>
#include <libspdl/webp/encoding.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <climits>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "encode_output.h"
#include "memoryview_utils.h"

namespace nb = nanobind;

namespace spdl::webp {
namespace {

std::span<const uint8_t> as_span(const nb::memoryview& data) {
  const auto sv = detail::memoryview_to_sv(data);
  return {reinterpret_cast<const uint8_t*>(sv.data()), sv.size()};
}

// `CPUBuffer` and `CPUStorage` are registered by the sibling `_spdl_core`
// extension.
void import_core_types(nb::module_& m) {
  auto name = nb::cast<std::string>(m.attr("__name__"));
  auto pos = name.rfind('.');
  nb::module_::import_((pos == std::string::npos
                            ? std::string{"_spdl_core"}
                            : name.substr(0, pos) + "._spdl_core")
                           .c_str());
}

void register_decoding(nb::module_& m) {
  m.def(
      "get_webp_info",
      [](const nb::memoryview& data)
          -> std::optional<std::tuple<int, int, bool, bool, bool>> {
        const auto info = get_webp_info(as_span(data));
        if (!info) {
          return std::nullopt;
        }
        return std::make_tuple(
            info->width,
            info->height,
            info->has_alpha,
            info->has_animation,
            info->lossless);
      },
      nb::arg("data"),
      "Read the header of a WebP image.\n\n"
      "Returns:\n"
      "    ``(width, height, has_alpha, has_animation, lossless)``, or\n"
      "    ``None`` when the data does not start with a WebP header.");

  m.def(
      "decode_webp_rgb24",
      [](const nb::memoryview& data,
         std::shared_ptr<core::CPUStorage> storage) -> core::CPUBufferPtr {
        const auto encoded = as_span(data);
        nb::gil_scoped_release _;
        return decode_webp_rgb24(encoded, std::move(storage));
      },
      nb::arg("data"),
      nb::kw_only(),
      nb::arg("storage") = nb::none(),
      "Decode a still WebP image to RGB24 (``height, width, 3``) with\n"
      "libwebp. The alpha channel is dropped.");
}

// An image (H, W, C) or images (N, H, W, C) of interleaved 8-bit samples.
using Images = nb::ndarray<const uint8_t, nb::device::cpu, nb::c_contig>;

std::vector<WebpImage> to_images(const Images& data, bool batch) {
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
  // Larger values do not fit in `int`. libwebp rejects them anyway.
  if (h > INT_MAX || w > INT_MAX || c > INT_MAX) {
    throw std::invalid_argument("The image is too large.");
  }
  std::vector<WebpImage> images;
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

std::vector<WebpImage> to_images(const std::vector<Images>& frames) {
  std::vector<WebpImage> images;
  images.reserve(frames.size());
  for (const auto& f : frames) {
    images.push_back(to_images(f, false).front());
  }
  return images;
}

WebPEncodeConfig make_config(
    bool lossless,
    std::optional<float> quality,
    std::optional<int> effort) {
  return {.lossless = lossless, .quality = quality, .effort = effort};
}

// The encoding options, as keyword arguments of each binding.
#define SPDL_WEBP_OPTIONS \
  nb::arg("lossless"), nb::arg("quality").none(), nb::arg("effort").none()

nb::object encode_batch(
    std::vector<WebpImage> images,
    const WebPEncodeConfig& config,
    int num_threads,
    bool packed,
    nb::handle out) {
  return ext::encode_many(
      out,
      packed,
      images.size(),
      [&](core::Writer& writer) {
        return encode_webp_batch(images, config, num_threads, writer);
      },
      [&](std::span<core::Writer* const> writers,
          const std::function<void(size_t)>& done) {
        encode_webp_batch(images, config, num_threads, writers, done);
      });
}

void save_batch(
    const std::vector<std::string>& paths,
    const std::vector<WebpImage>& images,
    const WebPEncodeConfig& config,
    int num_threads) {
  nb::gil_scoped_release _;
  save_webp_batch(images, paths, config, num_threads);
}

void register_encoding(nb::module_& m) {
  m.def(
      "encode_webp",
      [](const Images& data,
         bool lossless,
         std::optional<float> quality,
         std::optional<int> effort,
         nb::handle out) {
        const auto image = to_images(data, false).front();
        const auto config = make_config(lossless, quality, effort);
        return ext::encode_one(out, [&](core::Writer& writer) {
          return encode_webp(image, config, writer);
        });
      },
      nb::arg("data").noconvert(),
      nb::kw_only(),
      SPDL_WEBP_OPTIONS,
      nb::arg("out").none(),
      "Encode an image (``H, W, C``; RGB or RGBA, ``uint8``) to WebP. "
      "Returns ``bytes``, or with ``out``, the number of bytes written to "
      "``out.write``.");

  // `frames` is one array (N, H, W, C) or a list of arrays (H, W, C).
  m.def(
      "encode_webp_batch",
      [](const Images& frames,
         bool lossless,
         std::optional<float> quality,
         std::optional<int> effort,
         int num_threads,
         bool packed,
         nb::handle out) {
        return encode_batch(
            to_images(frames, true),
            make_config(lossless, quality, effort),
            num_threads,
            packed,
            out);
      },
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      SPDL_WEBP_OPTIONS,
      nb::arg("num_threads"),
      nb::arg("packed"),
      nb::arg("out").none());
  m.def(
      "encode_webp_batch",
      [](const std::vector<Images>& frames,
         bool lossless,
         std::optional<float> quality,
         std::optional<int> effort,
         int num_threads,
         bool packed,
         nb::handle out) {
        return encode_batch(
            to_images(frames),
            make_config(lossless, quality, effort),
            num_threads,
            packed,
            out);
      },
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      SPDL_WEBP_OPTIONS,
      nb::arg("num_threads"),
      nb::arg("packed"),
      nb::arg("out").none(),
      "Encode images to WebP on ``num_threads`` threads (``0``: the number "
      "of CPUs). Returns a list of ``bytes``, or with ``packed``, one "
      "``bytes`` object and the offsets of the images in it. With ``out``, "
      "writes the images to ``out.write`` one after another and returns the "
      "offsets.");
}

void register_saving(nb::module_& m) {
  m.def(
      "save_webp_batch",
      [](const std::vector<std::string>& paths,
         const Images& frames,
         bool lossless,
         std::optional<float> quality,
         std::optional<int> effort,
         int num_threads) {
        save_batch(
            paths,
            to_images(frames, true),
            make_config(lossless, quality, effort),
            num_threads);
      },
      nb::arg("paths"),
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      SPDL_WEBP_OPTIONS,
      nb::arg("num_threads"));
  m.def(
      "save_webp_batch",
      [](const std::vector<std::string>& paths,
         const std::vector<Images>& frames,
         bool lossless,
         std::optional<float> quality,
         std::optional<int> effort,
         int num_threads) {
        save_batch(
            paths,
            to_images(frames),
            make_config(lossless, quality, effort),
            num_threads);
      },
      nb::arg("paths"),
      nb::arg("frames").noconvert(),
      nb::kw_only(),
      SPDL_WEBP_OPTIONS,
      nb::arg("num_threads"),
      "Encode images to WebP and write each to its path, on "
      "``num_threads`` threads (``0``: the number of CPUs).");
}

#undef SPDL_WEBP_OPTIONS

void register_module(nb::module_& m) {
  import_core_types(m);
  register_decoding(m);
  register_encoding(m);
  register_saving(m);
}

} // namespace
} // namespace spdl::webp

NB_MODULE(_spdl_webp, m) {
  spdl::webp::register_module(m);
}
