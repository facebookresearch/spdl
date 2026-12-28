/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/detail/parallel_encode.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace spdl::webp {

/// The configuration of WebP encoding. An unset value takes the default of
/// the mode.
struct WebPEncodeConfig {
  /// Encode without loss (VP8L). Otherwise, the lossy format (VP8) is used.
  bool lossless = true;
  /// The quality of lossy encoding, from 0 to 100. The default is 90. It
  /// must be unset for lossless encoding.
  std::optional<float> quality;
  /// How much CPU time the encoder spends to make the output smaller.
  /// Lossless: 0 to 9 (libwebp's lossless presets; the default is 0).
  /// Lossy: 0 to 6 (the method; the default is 4). 0 is the fastest.
  std::optional<int> effort;
};

/// Check the values of `config`.
/// @throws std::invalid_argument When a value is out of its range.
void validate(const WebPEncodeConfig& config);

/// An image to encode: interleaved 8-bit RGB (3 channels) or RGBA
/// (4 channels), rows without padding.
struct WebpImage {
  const uint8_t* data = nullptr;
  int height = 0;
  int width = 0;
  int channels = 3;
};

/// Encode one image to WebP, and write the encoded data to `out` in pieces.
///
/// The function keeps no state, so it can run in many threads at the same
/// time. `out` is written on the calling thread.
///
/// @return The number of bytes written.
/// @throws std::invalid_argument When the image or the configuration is not
/// valid.
/// @throws std::runtime_error When libwebp fails. An exception of `out`
/// stops the encoding and is rethrown.
size_t encode_webp(
    const WebpImage& image,
    const WebPEncodeConfig& config,
    core::Writer& out);

/// Encode images to WebP with `num_threads` threads, and write the encoded
/// data to `out`, one image after another in the order of `images`.
///
/// The threads encode the images into pieces; `out` is written on the
/// calling thread.
///
/// @param num_threads The number of threads. `0` uses the number of CPUs.
/// The number is capped by the number of images.
/// @return The offsets of the images in the written data: image `i` is
/// `[offsets[i], offsets[i + 1])`. `offsets` has `images.size() + 1` values.
std::vector<int64_t> encode_webp_batch(
    std::span<const WebpImage> images,
    const WebPEncodeConfig& config,
    int num_threads,
    core::Writer& out);

/// Encode images to WebP with `num_threads` threads, and write image `i` to
/// `outs[i]`.
///
/// The threads write to the writers at the same time; each writer is written
/// by one thread. When image `i` is written, `done(i)` is called on the
/// calling thread, in the order of the images, while the threads go on with
/// the next images. The first error (also of `done`) stops the work and is
/// thrown.
void encode_webp_batch(
    std::span<const WebpImage> images,
    const WebPEncodeConfig& config,
    int num_threads,
    std::span<core::Writer* const> outs,
    const std::function<void(size_t)>& done);

/// Encode images to WebP and write each to its file, with `num_threads`
/// threads. The threads encode and write.
///
/// @param paths The output files, one for each image. Existing files are
/// overwritten.
/// @throws std::invalid_argument When the numbers of images and paths differ,
/// or an image or the configuration is not valid.
/// @throws std::runtime_error When an image cannot be encoded or written. The
/// message names the path. The first error stops the work; files written
/// before it stay.
void save_webp_batch(
    std::span<const WebpImage> images,
    std::span<const std::string> paths,
    const WebPEncodeConfig& config,
    int num_threads);

} // namespace spdl::webp
