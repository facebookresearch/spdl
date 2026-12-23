/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/cuda/detail/runtime_library.h"

#include "libspdl/core/detail/format.h"

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <system_error>

namespace spdl::cuda::detail {
namespace {
namespace fs = std::filesystem;

// The CUDA major version that libspdl_cuda is built with.
constexpr int kCudaMajor = CUDART_VERSION / 1000;

std::string soname(const std::string& file) {
  return core::detail::format("{}.so.{}", file, kCudaMajor);
}

std::string pip_package(const RuntimeLibrary& library) {
  if (kCudaMajor >= 13) {
    return core::detail::format("{}=={}.*", library.pip_package, kCudaMajor);
  }
  return core::detail::format("{}-cu{}", library.pip_package, kCudaMajor);
}

fs::path dir_of(const void* address) {
  Dl_info info{};
  if (::dladdr(address, &info) && info.dli_fname) {
    return fs::path{info.dli_fname}.parent_path();
  }
  return {};
}

// The places of the library in NVIDIA's pip packages, which are not in the
// search path of the dynamic linker.
// - CUDA 12: `nvidia/<package>/lib` (e.g. `nvidia/nvjpeg/lib` of
//   `nvidia-nvjpeg-cu12`), next to `nvidia/cuda_runtime/lib`.
// - CUDA 13: `nvidia/cu13/lib` (e.g. `nvidia-nvjpeg`), with the CUDA runtime.
// They are looked up next to the loaded CUDA runtime, and in the parent
// directories of libspdl_cuda (`site-packages`).
std::vector<fs::path> pip_candidates(const RuntimeLibrary& library) {
  const auto name = soname(library.file);
  const auto cu = core::detail::format("cu{}", kCudaMajor);
  std::vector<fs::path> candidates;
  if (const auto dir =
          dir_of(reinterpret_cast<const void*>(&::cudaRuntimeGetVersion));
      !dir.empty()) {
    candidates.push_back(dir / name);
    candidates.push_back(
        dir.parent_path().parent_path() / library.pip_dir_cu12 / "lib" / name);
  }
  for (auto dir = dir_of(reinterpret_cast<const void*>(&open_runtime_library));
       !dir.empty() && dir != dir.parent_path();
       dir = dir.parent_path()) {
    candidates.push_back(dir / "nvidia" / cu / "lib" / name);
    candidates.push_back(dir / "nvidia" / library.pip_dir_cu12 / "lib" / name);
  }
  return candidates;
}

// CUDA Toolkit installations that may not be in the search path of the
// dynamic linker.
std::vector<fs::path> toolkit_candidates(const RuntimeLibrary& library) {
  const auto name = soname(library.file);
  std::vector<fs::path> candidates;
  for (const char* var : {"CUDA_HOME", "CUDA_PATH"}) {
    if (const char* dir = std::getenv(var); dir && *dir) {
      candidates.push_back(fs::path{dir} / "lib64" / name);
    }
  }
  candidates.push_back(fs::path{"/usr/local/cuda/lib64"} / name);
  return candidates;
}

// Open the library at `path` (a path, or a name for the dynamic linker). Its
// dependencies are opened first from the same place.
void* open_path(
    const RuntimeLibrary& library,
    const fs::path& path,
    std::string& errors) {
  for (const auto& dep : library.dependencies) {
    const auto dep_path = path.has_parent_path()
        ? path.parent_path() / soname(dep)
        : fs::path{soname(dep)};
    // If it does not load, the error of the library tells why.
    ::dlopen(dep_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  if (void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
    return h;
  }
  const char* e = ::dlerror();
  errors += core::detail::format(
      "\n  {}: {}", path.string(), e ? e : "unknown error");
  return nullptr;
}

void* open_existing(
    const RuntimeLibrary& library,
    const std::vector<fs::path>& paths,
    std::string& errors) {
  for (const auto& path : paths) {
    // A candidate that cannot be checked (e.g. EACCES) is skipped.
    std::error_code ec;
    if (!fs::exists(path, ec)) {
      continue;
    }
    if (void* h = open_path(library, path, errors)) {
      return h;
    }
  }
  return nullptr;
}

void* search(const RuntimeLibrary& library, std::string& errors) {
  const auto name = soname(library.file);
  if (const char* env = std::getenv(library.env_var.c_str()); env && *env) {
    fs::path path{env};
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
      path /= name;
    }
    return open_path(library, path, errors);
  }
  if (void* h = ::dlopen(name.c_str(), RTLD_NOW | RTLD_NOLOAD)) {
    return h;
  }
  if (void* h = open_existing(library, pip_candidates(library), errors)) {
    return h;
  }
  if (void* h = open_path(library, name, errors)) {
    return h;
  }
  return open_existing(library, toolkit_candidates(library), errors);
}
} // namespace

void* open_runtime_library(const RuntimeLibrary& library) {
  std::string errors;
  if (void* h = search(library, errors)) {
    return h;
  }
  throw std::runtime_error(
      core::detail::format(
          "{} ({}) not found; install the CUDA toolkit or {}, or set {}.{}",
          library.name,
          soname(library.file),
          pip_package(library),
          library.env_var,
          errors));
}

void* get_symbol(
    void* handle,
    const RuntimeLibrary& library,
    const char* name) {
  void* fn = ::dlsym(handle, name);
  if (!fn) {
    throw std::runtime_error(
        core::detail::format(
            "The loaded {} ({}) does not provide `{}`.",
            library.name,
            soname(library.file),
            name));
  }
  return fn;
}

std::string get_library_path(const void* function) {
  Dl_info info{};
  if (::dladdr(function, &info) && info.dli_fname) {
    return info.dli_fname;
  }
  return {};
}

} // namespace spdl::cuda::detail
