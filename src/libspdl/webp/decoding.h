/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/buffer.h>
#include <libspdl/core/storage.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace spdl::webp {

/// The properties of a WebP image, from its header.
struct WebpInfo {
  /// Width of the image in pixels.
  int width = 0;
  /// Height of the image in pixels.
  int height = 0;
  /// Whether the image has an alpha channel.
  bool has_alpha = false;
  /// Whether the image is animated.
  bool has_animation = false;
  /// Whether the image is lossless (VP8L). `false` for lossy (VP8) images and
  /// for animated images, whose frames can mix both.
  bool lossless = false;
};

/// Read the header of a WebP image with libwebp.
///
/// @param data The whole file, or its start.
/// @return The properties of the image, or `std::nullopt` when `data` does not
/// start with a WebP header that libwebp accepts.
std::optional<WebpInfo> get_webp_info(std::span<const uint8_t> data);

/// Decode a still WebP image to RGB24 with libwebp.
///
/// The alpha channel, if any, is dropped.
///
/// @param data The whole file.
/// @param storage Optional storage for the output. It must hold at least
/// `height * width * 3` bytes.
/// @return Buffer of shape `{height, width, 3}`, `uint8`.
/// @throws std::runtime_error When `data` is not a still WebP image, or when
/// libwebp fails to decode it.
/// @throws spdl::core::StorageTooSmallError When `storage` is too small.
core::CPUBufferPtr decode_webp_rgb24(
    std::span<const uint8_t> data,
    std::shared_ptr<core::CPUStorage> storage = nullptr);

} // namespace spdl::webp
