/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <string>

namespace spdl::rocm::detail {

// Decode capability of one codec, as the amdgpu kernel driver reports it
// (`AMDGPU_INFO_VIDEO_CAPS`).
struct CodecCaps {
  bool valid = false;
  uint32_t max_width = 0;
  uint32_t max_height = 0;
};

// Indices of `DeviceInfo::caps` (the kernel's `AMDGPU_INFO_VIDEO_CAPS` order).
enum class KernelCodec { MPEG2, MPEG4, VC1, H264, HEVC, JPEG, VP9, AV1 };

struct DeviceInfo {
  std::string render_node;
  // The number of video decode engines of the device (or of its partition),
  // `amdgpu_query_hw_ip_count(AMDGPU_HW_IP_VCN_DEC)`.
  uint32_t num_decode_engines = 0;
  // Whether the kernel driver reported `caps`. Older drivers do not.
  bool caps_reported = false;
  CodecCaps caps[8];
};

// Finds the DRM render node of a HIP device and queries it.
DeviceInfo query_device(int device_index);

} // namespace spdl::rocm::detail
