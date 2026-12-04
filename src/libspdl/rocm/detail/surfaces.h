/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "libspdl/rocm/detail/event.h"
#include "libspdl/rocm/detail/va.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace spdl::rocm::detail {

// What a set of surfaces is allocated for. The codec only selects the VA
// context, so sets are shared across codecs.
struct SurfaceKey {
  bool high_bit_depth = false; // P010 instead of NV12
  int width = 0;
  int height = 0;

  bool operator==(const SurfaceKey&) const = default;
};

// One decode surface, exported as DRM PRIME and imported into HIP once.
struct Surface {
  VASurfaceID id = VA_INVALID_ID;
  std::vector<hipExternalMemory_t> imports;
  std::vector<void*> mapped;
  // Luma and interleaved chroma planes.
  uint8_t* plane[2] = {};
  uint32_t pitch[2] = {};
  // Recorded after the copy that reads the surface. The surface is not
  // decoded into again before it completes.
  std::unique_ptr<Event> copied;
  bool copy_pending = false;
};

// A fixed number of surfaces of one size and format, owned by one VA display
// (one lane). Created on a lane thread; destroyed on the release thread.
class SurfaceSet {
  VADisplay display_;
  int device_index_;

  void release();

 public:
  const SurfaceKey key;
  std::vector<Surface> surfaces;
  std::vector<VASurfaceID> ids;
  size_t bytes = 0;
  // Set by the owning lane.
  uint64_t last_used = 0;
  bool in_use = false;

  SurfaceSet(
      VADisplay display,
      int device_index,
      SurfaceKey key,
      int count,
      bool linear_modifier);
  SurfaceSet(const SurfaceSet&) = delete;
  SurfaceSet& operator=(const SurfaceSet&) = delete;
  SurfaceSet(SurfaceSet&&) = delete;
  SurfaceSet& operator=(SurfaceSet&&) = delete;
  // Frees the HIP imports (`hipFree`, `hipDestroyExternalMemory`) and the VA
  // surfaces. Slow while the GPU is busy, so it runs off the decode threads.
  ~SurfaceSet();

  // Blocks until the last copy out of surface `index` completes.
  void wait_copied(size_t index);
};

using SurfaceSetPtr = std::unique_ptr<SurfaceSet>;

} // namespace spdl::rocm::detail
