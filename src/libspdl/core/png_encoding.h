/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/writer.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace spdl::core {

/// The filter that the encoder applies to each row before compression.
/// `None` is the fastest to encode and to decode. `Adaptive` tries the five
/// filters on each row and keeps the one that is likely to compress best.
enum class PngFilter { None, Sub, Up, Average, Paeth, Adaptive };

/// The configuration of PNG encoding.
struct PngEncodeConfig {
  /// The deflate compression level, from 0 (no compression) to 12 (the
  /// smallest output).
  int compression_level = 3;
  /// The row filter.
  PngFilter filter = PngFilter::None;
};

/// Check the values of `config`.
/// @throws std::invalid_argument When a value is out of its range.
void validate(const PngEncodeConfig& config);

/// An image to encode: interleaved 8-bit samples, rows without padding.
/// `channels` is 1 (gray), 2 (gray and alpha), 3 (RGB) or 4 (RGBA).
struct PngImage {
  const uint8_t* data = nullptr;
  int height = 0;
  int width = 0;
  int channels = 3;
};

/// Encode one image to PNG, and write the encoded data to `out` in pieces.
///
/// libdeflate compresses in one call, so the compressed data is made in a
/// scratch buffer of the thread (reused by the next image), then given to
/// `out` as data chunks (IDAT) of up to 64 KiB, between the header chunk
/// (IHDR) and the end chunk (IEND). The function keeps no other state, so it
/// can run in many threads at the same time. `out` is written on the calling
/// thread.
///
/// @return The number of bytes written.
/// @throws std::invalid_argument When the image or the configuration is not
/// valid. An exception of `out` stops the encoding and is rethrown.
size_t
encode_png(const PngImage& image, const PngEncodeConfig& config, Writer& out);

/// Encode images to PNG with `num_threads` threads (`0`: the number of CPUs,
/// capped by the number of images), and write the encoded data to `out`, one
/// image after another in the order of `images`.
///
/// The threads encode the images into pieces; `out` is written on the
/// calling thread. The first error stops the work and is thrown.
///
/// @return The offsets of the images in the written data: image `i` is
/// `[offsets[i], offsets[i + 1])`. `offsets` has `images.size() + 1` values.
std::vector<int64_t> encode_png_batch(
    std::span<const PngImage> images,
    const PngEncodeConfig& config,
    int num_threads,
    Writer& out);

/// Encode images to PNG with `num_threads` threads (`0`: the number of CPUs,
/// capped by the number of images), and write image `i` to `outs[i]`.
///
/// The threads write to the writers at the same time; each writer is written
/// by one thread. When image `i` is written, `done(i)` is called on the
/// calling thread, in the order of the images, while the threads go on with
/// the next images. The first error (also of `done`) stops the work and is
/// thrown.
void encode_png_batch(
    std::span<const PngImage> images,
    const PngEncodeConfig& config,
    int num_threads,
    std::span<Writer* const> outs,
    const std::function<void(size_t)>& done);

/// Encode images to PNG and write each to its file, with `num_threads`
/// threads. The threads encode and write.
///
/// @param paths The output files, one for each image. Existing files are
/// overwritten.
/// @throws std::invalid_argument When the numbers of images and paths differ,
/// or an image or the configuration is not valid.
/// @throws std::runtime_error When an image cannot be encoded or written. The
/// message names the path. The first error stops the work; files written
/// before it stay.
void save_png_batch(
    std::span<const PngImage> images,
    std::span<const std::string> paths,
    const PngEncodeConfig& config,
    int num_threads);

} // namespace spdl::core
