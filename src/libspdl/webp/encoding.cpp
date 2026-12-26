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

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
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

struct WriterDeleter {
  void operator()(WebPMemoryWriter* w) const {
    WebPMemoryWriterClear(w);
  }
};

std::string encode(const WebpImage& image, const WebPConfig& config) {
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
  WebPMemoryWriter writer;
  WebPMemoryWriterInit(&writer);
  std::unique_ptr<WebPMemoryWriter, WriterDeleter> writer_guard{&writer};
  picture.writer = WebPMemoryWrite;
  picture.custom_ptr = &writer;
  if (!WebPEncode(&config, &picture)) {
    throw std::runtime_error(
        core::detail::format(
            "Failed to encode the WebP image (libwebp error {}).",
            static_cast<int>(picture.error_code)));
  }
  return {reinterpret_cast<const char*>(writer.mem), writer.size};
}

int get_num_threads(int num_threads, size_t num_images) {
  if (num_threads < 0) {
    throw std::invalid_argument(
        core::detail::format(
            "`num_threads` must not be negative. Found: {}.", num_threads));
  }
  if (num_threads == 0) {
    num_threads =
        static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  }
  return static_cast<int>(
      std::min<size_t>(static_cast<size_t>(num_threads), num_images));
}

// Threads that are joined when the group is destroyed, also when an exception
// leaves the scope.
class ThreadGroup {
 public:
  ThreadGroup() = default;
  ThreadGroup(const ThreadGroup&) = delete;
  ThreadGroup& operator=(const ThreadGroup&) = delete;
  ~ThreadGroup() {
    for (auto& t : threads_) {
      t.join();
    }
  }

  template <typename Fn>
  void add(Fn& fn) {
    threads_.emplace_back(std::ref(fn));
  }

 private:
  std::vector<std::thread> threads_;
};

// Run `fn(i)` for each `i` in `[0, n)` on `num_threads` threads. The calling
// thread is one of them. The first exception stops the work and is rethrown.
template <typename Fn>
void parallel_for(size_t n, int num_threads, Fn&& fn) {
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  std::exception_ptr error;
  std::mutex mutex;
  auto work = [&] {
    while (!failed) {
      const size_t i = next++;
      if (i >= n) {
        return;
      }
      try {
        fn(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock{mutex};
        if (!error) {
          error = std::current_exception();
        }
        failed = true;
      }
    }
  };
  {
    ThreadGroup threads;
    for (int t = 1; t < num_threads; ++t) {
      threads.add(work);
    }
    work();
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

void write_file(const std::string& path, const std::string& data) {
  const std::filesystem::path p{std::u8string{
      reinterpret_cast<const char8_t*>(path.data()), path.size()}};
  errno = 0;
  std::ofstream f{p, std::ios::binary | std::ios::trunc};
  if (f) {
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    f.close();
  }
  if (!f) {
    throw std::runtime_error(
        core::detail::format(
            "Failed to write the WebP image to {}: {}",
            path,
            errno ? std::generic_category().message(errno)
                  : std::string{"I/O error"}));
  }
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

std::string encode_webp(
    const WebpImage& image,
    const WebPEncodeConfig& config) {
  TRACE_EVENT("encoding", "encode_webp");
  validate(config);
  check(image);
  return encode(image, make_config(config));
}

std::vector<std::string> encode_webp_batch(
    std::span<const WebpImage> images,
    const WebPEncodeConfig& config,
    int num_threads) {
  TRACE_EVENT("encoding", "encode_webp_batch");
  validate(config);
  for (const auto& image : images) {
    check(image);
  }
  const auto webp_config = make_config(config);
  std::vector<std::string> ret(images.size());
  parallel_for(
      images.size(),
      get_num_threads(num_threads, images.size()),
      [&](size_t i) { ret[i] = encode(images[i], webp_config); });
  return ret;
}

std::pair<std::string, std::vector<int64_t>> encode_webp_packed(
    std::span<const WebpImage> images,
    const WebPEncodeConfig& config,
    int num_threads) {
  auto encoded = encode_webp_batch(images, config, num_threads);
  std::vector<int64_t> offsets(encoded.size() + 1, 0);
  for (size_t i = 0; i < encoded.size(); ++i) {
    offsets[i + 1] = offsets[i] + static_cast<int64_t>(encoded[i].size());
  }
  std::string data;
  data.reserve(static_cast<size_t>(offsets.back()));
  for (const auto& e : encoded) {
    data += e;
  }
  return {std::move(data), std::move(offsets)};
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
  parallel_for(
      images.size(),
      get_num_threads(num_threads, images.size()),
      [&](size_t i) {
        std::string encoded;
        try {
          encoded = encode(images[i], webp_config);
        } catch (const std::exception& e) {
          throw std::runtime_error(
              core::detail::format(
                  "{} (the image for {})", e.what(), paths[i]));
        }
        write_file(paths[i], encoded);
      });
}

} // namespace spdl::webp
