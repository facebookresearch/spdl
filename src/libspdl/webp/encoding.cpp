/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/webp/encoding.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/tracing.h"

#include <webp/encode.h>

#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace spdl::webp {
namespace {

void check(const WebpImage& image) {
  if (!image.data || image.height <= 0 || image.width <= 0) {
    throw std::invalid_argument("The image must not be empty.");
  }
  if (image.height > WEBP_MAX_DIMENSION || image.width > WEBP_MAX_DIMENSION) {
    throw std::invalid_argument(
        core::detail::format(
            "WebP images are at most {0}x{0} pixels. Found: {1}x{2}.",
            WEBP_MAX_DIMENSION,
            image.width,
            image.height));
  }
  if (image.channels != 3 && image.channels != 4) {
    throw std::invalid_argument(
        core::detail::format(
            "The image must have 3 (RGB) or 4 (RGBA) channels. Found: {}.",
            image.channels));
  }
}

WebPConfig make_config(const WebPEncodeConfig& c) {
  WebPConfig config;
  if (!WebPConfigInit(&config)) {
    throw std::runtime_error("The libwebp version does not match.");
  }
  if (c.lossless) {
    WebPConfigLosslessPreset(&config, c.effort.value_or(0));
  } else {
    config.quality = c.quality.value_or(90.f);
    config.method = c.effort.value_or(4);
  }
  return config;
}

struct PictureDeleter {
  void operator()(WebPPicture* p) const {
    WebPPictureFree(p);
  }
};

// The context of `write_piece`: the writer, the number of bytes written to
// it, and the exception that it threw.
struct WriteContext {
  core::Writer* out;
  size_t size = 0;
  std::exception_ptr error{};
};

// The writer of the WebP picture. It must not throw through libwebp, so it
// keeps the exception and stops the encoding.
int write_piece(const uint8_t* data, size_t size, const WebPPicture* picture) {
  auto* ctx = static_cast<WriteContext*>(picture->custom_ptr);
  if (size == 0) {
    return 1;
  }
  try {
    ctx->out->write(data, size);
    ctx->size += size;
    return 1;
  } catch (...) {
    ctx->error = std::current_exception();
    return 0;
  }
}

size_t
encode(const WebpImage& image, const WebPConfig& config, core::Writer& out) {
  WebPPicture picture;
  if (!WebPPictureInit(&picture)) {
    throw std::runtime_error("The libwebp version does not match.");
  }
  std::unique_ptr<WebPPicture, PictureDeleter> picture_guard{&picture};
  // The lossless encoder works on ARGB samples. The lossy encoder converts
  // them to YUV.
  picture.use_argb = config.lossless;
  picture.width = image.width;
  picture.height = image.height;
  const int stride = image.width * image.channels;
  const int imported = image.channels == 3
      ? WebPPictureImportRGB(&picture, image.data, stride)
      : WebPPictureImportRGBA(&picture, image.data, stride);
  if (!imported) {
    throw std::runtime_error("Failed to allocate the WebP picture.");
  }
  WriteContext ctx{.out = &out};
  picture.writer = write_piece;
  picture.custom_ptr = &ctx;
  if (!WebPEncode(&config, &picture)) {
    if (ctx.error) {
      std::rethrow_exception(ctx.error);
    }
    throw std::runtime_error(
        core::detail::format(
            "Failed to encode the WebP image (libwebp error {}).",
            static_cast<int>(picture.error_code)));
  }
  return ctx.size;
}

// Encode into chunks of up to `kWriteChunkSize` bytes.
std::unique_ptr<core::detail::ChunkList> encode_chunks(
    const WebpImage& image,
    const WebPConfig& config) {
  auto chunks = std::make_unique<core::detail::ChunkList>();
  encode(image, config, *chunks);
  return chunks;
}

} // namespace

void validate(const WebPEncodeConfig& config) {
  if (config.lossless && config.quality) {
    throw std::invalid_argument(
        "`quality` applies to lossy encoding only. "
        "For lossless encoding, use `effort`.");
  }
  if (config.quality && (*config.quality < 0 || *config.quality > 100)) {
    throw std::invalid_argument(
        core::detail::format(
            "`quality` must be from 0 to 100. Found: {}.", *config.quality));
  }
  const int max_effort = config.lossless ? 9 : 6;
  if (config.effort && (*config.effort < 0 || *config.effort > max_effort)) {
    throw std::invalid_argument(
        core::detail::format(
            "`effort` must be from 0 to {} for {} encoding. Found: {}.",
            max_effort,
            config.lossless ? "lossless" : "lossy",
            *config.effort));
  }
}

size_t encode_webp(
    const WebpImage& image,
    const WebPEncodeConfig& config,
    core::Writer& out) {
  TRACE_EVENT("encoding", "encode_webp");
  validate(config);
  check(image);
  core::detail::ChunkedWriter writer{out};
  const auto size = encode(image, make_config(config), writer);
  writer.flush();
  return size;
}

std::vector<int64_t> encode_webp_batch(
    std::span<const WebpImage> images,
    const WebPEncodeConfig& config,
    int num_threads,
    core::Writer& out) {
  TRACE_EVENT("encoding", "encode_webp_batch");
  validate(config);
  for (const auto& image : images) {
    check(image);
  }
  const auto webp_config = make_config(config);
  std::vector<int64_t> offsets(images.size() + 1, 0);
  core::detail::parallel_ordered<std::unique_ptr<core::detail::ChunkList>>(
      images.size(),
      core::detail::get_num_threads(num_threads, images.size()),
      [&](size_t i) { return encode_chunks(images[i], webp_config); },
      [&](size_t i, std::unique_ptr<core::detail::ChunkList> chunks) {
        offsets[i + 1] = offsets[i] + static_cast<int64_t>(chunks->size());
        chunks->write_to(out);
      });
  return offsets;
}

void encode_webp_batch(
    std::span<const WebpImage> images,
    const WebPEncodeConfig& config,
    int num_threads,
    std::span<core::Writer* const> outs,
    const std::function<void(size_t)>& done) {
  TRACE_EVENT("encoding", "encode_webp_batch");
  if (images.size() != outs.size()) {
    throw std::invalid_argument(
        core::detail::format(
            "The numbers of images ({}) and writers ({}) differ.",
            images.size(),
            outs.size()));
  }
  validate(config);
  for (const auto& image : images) {
    check(image);
  }
  const auto webp_config = make_config(config);
  core::detail::parallel_ordered<bool>(
      images.size(),
      core::detail::get_num_threads(num_threads, images.size()),
      [&](size_t i) {
        core::detail::ChunkedWriter writer{*outs[i]};
        encode(images[i], webp_config, writer);
        writer.flush();
        return true;
      },
      [&](size_t i, bool) { done(i); });
}

void save_webp_batch(
    std::span<const WebpImage> images,
    std::span<const std::string> paths,
    const WebPEncodeConfig& config,
    int num_threads) {
  TRACE_EVENT("encoding", "save_webp_batch");
  if (images.size() != paths.size()) {
    throw std::invalid_argument(
        core::detail::format(
            "The numbers of images ({}) and paths ({}) differ.",
            images.size(),
            paths.size()));
  }
  validate(config);
  for (size_t i = 0; i < images.size(); ++i) {
    try {
      check(images[i]);
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(
          core::detail::format("{} (the image for {})", e.what(), paths[i]));
    }
  }
  const auto webp_config = make_config(config);
  core::detail::run_parallel(
      images.size(),
      core::detail::get_num_threads(num_threads, images.size()),
      [&](size_t i) {
        std::optional<core::FileWriter> file;
        try {
          file.emplace(paths[i]);
        } catch (const std::exception& e) {
          throw std::runtime_error(
              core::detail::format("{} (the file {})", e.what(), paths[i]));
        }
        try {
          core::detail::ChunkedWriter writer{*file};
          encode(images[i], webp_config, writer);
          writer.flush();
          file->close();
        } catch (const std::exception& e) {
          // Only a file that this call opened (and truncated) is removed.
          file.reset();
          core::detail::remove_partial_file(paths[i]);
          throw std::runtime_error(
              core::detail::format("{} (the file {})", e.what(), paths[i]));
        }
      });
}

} // namespace spdl::webp
