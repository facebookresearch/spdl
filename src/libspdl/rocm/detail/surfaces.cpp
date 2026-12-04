/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/surfaces.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"

#include <unistd.h>

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace spdl::rocm::detail {
namespace {

size_t import_surface(VADisplay display, Surface& s) {
  VADRMPRIMESurfaceDescriptor desc{};
  check_va(
      va().ExportSurfaceHandle(
          display,
          s.id,
          VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
          VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_SEPARATE_LAYERS,
          &desc),
      "vaExportSurfaceHandle");
  struct CloseFds {
    VADRMPRIMESurfaceDescriptor& d;
    explicit CloseFds(VADRMPRIMESurfaceDescriptor& desc_) : d{desc_} {}
    CloseFds(const CloseFds&) = delete;
    CloseFds& operator=(const CloseFds&) = delete;
    CloseFds(CloseFds&&) = delete;
    CloseFds& operator=(CloseFds&&) = delete;
    ~CloseFds() {
      const auto n = std::min<uint32_t>(d.num_objects, std::size(d.objects));
      for (uint32_t i = 0; i < n; ++i) {
        ::close(d.objects[i].fd);
      }
    }
  } close_fds{desc};
  if (desc.num_layers < 2 || desc.num_objects < 1 || desc.num_objects > 4) {
    throw std::runtime_error(
        core::detail::format(
            "Unexpected surface layout: {} layers, {} objects.",
            desc.num_layers,
            desc.num_objects));
  }
  size_t size = 0;
  for (uint32_t i = 0; i < desc.num_objects; ++i) {
    size += desc.objects[i].size;
    hipExternalMemoryHandleDesc h{};
    h.type = hipExternalMemoryHandleTypeOpaqueFd;
    h.handle.fd = desc.objects[i].fd;
    h.size = desc.objects[i].size;
    hipExternalMemory_t mem = nullptr;
    check_hip(hipImportExternalMemory(&mem, &h), "hipImportExternalMemory");
    s.imports.push_back(mem);
    hipExternalMemoryBufferDesc b{};
    b.size = desc.objects[i].size;
    void* ptr = nullptr;
    check_hip(
        hipExternalMemoryGetMappedBuffer(&ptr, mem, &b),
        "hipExternalMemoryGetMappedBuffer");
    s.mapped.push_back(ptr);
  }
  for (int p = 0; p < 2; ++p) {
    const auto& layer = desc.layers[p];
    if (layer.object_index[0] >= desc.num_objects) {
      throw std::runtime_error("Unexpected surface layer object index.");
    }
    s.plane[p] = static_cast<uint8_t*>(s.mapped[layer.object_index[0]]) +
        layer.offset[0];
    s.pitch[p] = layer.pitch[0];
  }
  return size;
}

} // namespace

SurfaceSet::SurfaceSet(
    VADisplay display,
    int device_index,
    SurfaceKey key_,
    int count,
    bool linear_modifier)
    : display_{display}, device_index_{device_index}, key{key_} {
  ids.resize(static_cast<size_t>(count), VA_INVALID_ID);
  std::vector<VASurfaceAttrib> attribs;
  VASurfaceAttrib fmt{};
  fmt.type = VASurfaceAttribPixelFormat;
  fmt.flags = VA_SURFACE_ATTRIB_SETTABLE;
  fmt.value.type = VAGenericValueTypeInteger;
  fmt.value.value.i = static_cast<int32_t>(
      key.high_bit_depth ? VA_FOURCC_P010 : VA_FOURCC_NV12);
  attribs.push_back(fmt);
  uint64_t linear = 0;
  VADRMFormatModifierList modifiers{1, &linear};
  if (linear_modifier) {
    VASurfaceAttrib mod{};
    mod.type = VASurfaceAttribDRMFormatModifiers;
    mod.flags = VA_SURFACE_ATTRIB_SETTABLE;
    mod.value.type = VAGenericValueTypePointer;
    mod.value.value.p = &modifiers;
    attribs.push_back(mod);
  }
  check_va(
      va().CreateSurfaces(
          display_,
          key.high_bit_depth ? VA_RT_FORMAT_YUV420_10 : VA_RT_FORMAT_YUV420,
          static_cast<unsigned>(key.width),
          static_cast<unsigned>(key.height),
          ids.data(),
          static_cast<unsigned>(ids.size()),
          attribs.data(),
          static_cast<unsigned>(attribs.size())),
      "vaCreateSurfaces");
  surfaces.resize(ids.size());
  try {
    for (size_t i = 0; i < ids.size(); ++i) {
      surfaces[i].id = ids[i];
      bytes += import_surface(display_, surfaces[i]);
      surfaces[i].copied = std::make_unique<Event>();
    }
  } catch (...) {
    release();
    throw;
  }
}

SurfaceSet::~SurfaceSet() {
  release();
}

void SurfaceSet::release() {
  if (hipSetDevice(device_index_) != hipSuccess) {
    SPDL_LOG(ERROR) << "hipSetDevice failed while releasing decode surfaces.";
  }
  for (auto& s : surfaces) {
    if (s.copied && s.copy_pending) {
      (void)hipEventSynchronize(s.copied->get());
    }
    for (void* p : s.mapped) {
      if (auto st = hipFree(p); st != hipSuccess) {
        SPDL_LOG(ERROR) << "hipFree failed: " << hipGetErrorString(st);
      }
    }
    for (auto m : s.imports) {
      if (auto st = hipDestroyExternalMemory(m); st != hipSuccess) {
        SPDL_LOG(ERROR) << "hipDestroyExternalMemory failed: "
                        << hipGetErrorString(st);
      }
    }
    s.mapped.clear();
    s.imports.clear();
    s.copied.reset();
  }
  surfaces.clear();
  if (!ids.empty() && ids[0] != VA_INVALID_ID) {
    if (auto st = va().DestroySurfaces(
            display_, ids.data(), static_cast<int>(ids.size()));
        st != VA_STATUS_SUCCESS) {
      SPDL_LOG(ERROR) << "vaDestroySurfaces failed: " << va().ErrorStr(st);
    }
  }
  ids.clear();
}

void SurfaceSet::wait_copied(size_t index) {
  auto& s = surfaces[index];
  if (s.copy_pending) {
    s.copied->synchronize();
    s.copy_pending = false;
  }
}

} // namespace spdl::rocm::detail
