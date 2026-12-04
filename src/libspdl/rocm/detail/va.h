/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// VA-API (libva, libva-drm), loaded at run time: the copy found may be
// renamed (TheRock's `librocm_sysdeps_va.so.2`), so it is not linked. The
// types and signatures are libva's (`va/va.h`, `va/va_drmcommon.h`).

#include <va/va.h>
#include <va/va_drmcommon.h>

#include <string>
#include <vector>

namespace spdl::rocm::detail {

struct VaApi {
  // libva-drm's `vaGetDisplayDRM` (`va/va_drm.h`, whose path differs between
  // libva's source tree and its installation).
  VADisplay (*GetDisplayDRM)(int) = nullptr;
  decltype(&::vaInitialize) Initialize = nullptr;
  decltype(&::vaTerminate) Terminate = nullptr;
  decltype(&::vaSetErrorCallback) SetErrorCallback = nullptr;
  decltype(&::vaSetInfoCallback) SetInfoCallback = nullptr;
  decltype(&::vaErrorStr) ErrorStr = nullptr;
  decltype(&::vaMaxNumProfiles) MaxNumProfiles = nullptr;
  decltype(&::vaQueryConfigProfiles) QueryConfigProfiles = nullptr;
  decltype(&::vaGetConfigAttributes) GetConfigAttributes = nullptr;
  decltype(&::vaCreateConfig) CreateConfig = nullptr;
  decltype(&::vaDestroyConfig) DestroyConfig = nullptr;
  decltype(&::vaQuerySurfaceAttributes) QuerySurfaceAttributes = nullptr;
  decltype(&::vaCreateSurfaces) CreateSurfaces = nullptr;
  decltype(&::vaDestroySurfaces) DestroySurfaces = nullptr;
  decltype(&::vaCreateContext) CreateContext = nullptr;
  decltype(&::vaDestroyContext) DestroyContext = nullptr;
  decltype(&::vaCreateBuffer) CreateBuffer = nullptr;
  decltype(&::vaDestroyBuffer) DestroyBuffer = nullptr;
  decltype(&::vaBeginPicture) BeginPicture = nullptr;
  decltype(&::vaRenderPicture) RenderPicture = nullptr;
  decltype(&::vaEndPicture) EndPicture = nullptr;
  decltype(&::vaSyncSurface) SyncSurface = nullptr;
  decltype(&::vaExportSurfaceHandle) ExportSurfaceHandle = nullptr;
  decltype(&::vaSetDriverName) SetDriverName = nullptr;

  // The driver to select with `SetDriverName` on each display, before
  // `Initialize` (TheRock's renamed radeonsi driver), or null for libva's
  // own choice.
  const char* driver_name = nullptr;
};

// Directories searched for libva and libva-drm before the system's library
// path. A directory may hold the standard libraries (`libva.so.2`,
// `libva-drm.so.2`) or the renamed copies that ROCm's Python packages ship
// (`librocm_sysdeps_va.so.2`, `librocm_sysdeps_va-drm.so.2`).
void set_va_search_dirs(std::vector<std::string> dirs);

// Loads libva and libva-drm on first use (thread-safe), and throws if they
// are not installed.
const VaApi& va();

// Throws `std::runtime_error` with the VA error string if `status` is not
// `VA_STATUS_SUCCESS`.
void check_va(VAStatus status, const char* what);

} // namespace spdl::rocm::detail
