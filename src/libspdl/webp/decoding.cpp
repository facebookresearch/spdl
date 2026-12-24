/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/webp/decoding.h"

#include "libspdl/core/detail/logging.h"
#include "libspdl/core/detail/tracing.h"

#include <webp/decode.h>

namespace spdl::webp {

std::optional<WebpInfo> get_webp_info(std::span<const uint8_t> data) {
  WebPBitstreamFeatures f;
  if (WebPGetFeatures(data.data(), data.size(), &f) != VP8_STATUS_OK) {
    return std::nullopt;
  }
  // `format`: 0 for mixed (animated) images, 1 for lossy, 2 for lossless.
  return WebpInfo{
      .width = f.width,
      .height = f.height,
      .has_alpha = f.has_alpha != 0,
      .has_animation = f.has_animation != 0,
      .lossless = f.format == 2};
}

core::CPUBufferPtr decode_webp_rgb24(
    std::span<const uint8_t> data,
    std::shared_ptr<core::CPUStorage> storage) {
  TRACE_EVENT("decoding", "decode_webp_rgb24");
  const auto info = get_webp_info(data);
  if (!info) {
    SPDL_FAIL("The data is not a WebP image.");
  }
  if (info->has_animation) {
    SPDL_FAIL("Animated WebP images are not supported.");
  }
  const auto height = static_cast<size_t>(info->height);
  const auto width = static_cast<size_t>(info->width);
  auto buffer = core::cpu_buffer(
      {height, width, 3}, core::ElemClass::UInt, 1, std::move(storage));
  const size_t stride = width * 3;
  if (!WebPDecodeRGBInto(
          data.data(),
          data.size(),
          static_cast<uint8_t*>(buffer->data()),
          stride * height,
          static_cast<int>(stride))) {
    SPDL_FAIL("Failed to decode the WebP image.");
  }
  return buffer;
}

} // namespace spdl::webp
