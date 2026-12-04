/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/rocdec.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/rocm/detail/hip.h"
#include "libspdl/rocm/utils.h"

#include <dlfcn.h>
#include <link.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace spdl::rocm::rocdec {
namespace {

constexpr const char* kName = "librocdecode.so.1";

struct Api {
  std::string path;
  decltype(&::rocDecCreateVideoParser) create = nullptr;
  decltype(&::rocDecParseVideoData) parse = nullptr;
  decltype(&::rocDecDestroyVideoParser) destroy = nullptr;
};

std::mutex& search_dirs_mutex() {
  static std::mutex m;
  return m;
}

std::vector<std::string>& search_dirs() {
  static std::vector<std::string> dirs;
  return dirs;
}

std::vector<std::string> split_paths(const char* paths) {
  std::vector<std::string> out;
  if (!paths) {
    return out;
  }
  const std::string_view v{paths};
  for (size_t pos = 0; pos <= v.size();) {
    const auto end = std::min(v.find(':', pos), v.size());
    if (end > pos) {
      out.emplace_back(v.substr(pos, end - pos));
    }
    pos = end + 1;
  }
  return out;
}

// The directories of loaded ROCm system libraries (`librocm_sysdeps_*`, e.g.
// the VA-API runtime), and the `lib` directory above them (TheRock's layout:
// `lib/rocm_sysdeps/lib`).
std::vector<std::string> sysdeps_dirs() {
  std::vector<std::string> dirs;
  ::dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* data) -> int {
        const std::filesystem::path p{info->dlpi_name ? info->dlpi_name : ""};
        if (p.filename().string().starts_with("librocm_sysdeps_")) {
          auto& out = *static_cast<std::vector<std::string>*>(data);
          for (const auto& d :
               {p.parent_path(), p.parent_path().parent_path().parent_path()}) {
            if (std::find(out.begin(), out.end(), d.string()) == out.end()) {
              out.push_back(d.string());
            }
          }
        }
        return 0;
      },
      &dirs);
  return dirs;
}

// An already loaded copy, then the copies in the search directories (e.g. the
// TheRock package of the build), next to ROCm's system libraries, in
// LD_LIBRARY_PATH and next to the HIP runtime, then the dynamic linker's
// search. The first one that loads is
// used: a copy may not load because a library it links is missing (e.g. ROCm's
// own build links libva.so.2). The library needs the HIP runtime by soname,
// which is loaded first, so that it binds to the same one.
void* open_library(std::string& error) {
  if (void* h = ::dlopen(kName, RTLD_NOW | RTLD_NOLOAD)) {
    return h;
  }
  std::vector<std::string> candidates;
  {
    std::lock_guard lock{search_dirs_mutex()};
    for (const auto& dir : search_dirs()) {
      candidates.push_back((std::filesystem::path{dir} / kName).string());
    }
  }
  for (const auto& dir : sysdeps_dirs()) {
    candidates.push_back((std::filesystem::path{dir} / kName).string());
  }
  for (const auto& dir : split_paths(std::getenv("LD_LIBRARY_PATH"))) {
    candidates.push_back((std::filesystem::path{dir} / kName).string());
  }
  if (const auto& hip_path = detail::hip_runtime_path(); !hip_path.empty()) {
    candidates.push_back(
        (std::filesystem::path{hip_path}.parent_path() / kName).string());
  }
  candidates.emplace_back(kName);
  for (const auto& c : candidates) {
    // A candidate that cannot be checked (e.g. EACCES) is skipped.
    std::error_code ec;
    if (c != kName && !std::filesystem::exists(c, ec)) {
      continue;
    }
    if (void* h = ::dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL)) {
      return h;
    }
    const char* e = ::dlerror();
    error += core::detail::format("\n  {}: {}", c, e ? e : "unknown error");
  }
  return nullptr;
}

template <typename F>
void bind(void* handle, F& fn, const char* name) {
  fn = reinterpret_cast<F>(::dlsym(handle, name));
  if (!fn) {
    throw std::runtime_error(
        core::detail::format("{} does not provide `{}`.", kName, name));
  }
}

Api load() {
  std::string error;
  void* h = open_library(error);
  if (!h) {
    throw std::runtime_error(
        core::detail::format(
            "Failed to load rocDecode ({}).{} AMD GPU video decoding uses "
            "rocDecode's bitstream parser.",
            kName,
            error));
  }
  Api api;
  bind(h, api.create, "rocDecCreateVideoParser");
  bind(h, api.parse, "rocDecParseVideoData");
  bind(h, api.destroy, "rocDecDestroyVideoParser");
  Dl_info info{};
  if (::dladdr(reinterpret_cast<void*>(api.create), &info) && info.dli_fname) {
    api.path = info.dli_fname;
  }
  return api;
}

const Api& api() {
  static const Api a = load();
  return a;
}

} // namespace

rocDecStatus rocDecCreateVideoParser(
    RocdecVideoParser* parser_handle,
    RocdecParserParams* params) {
  return api().create(parser_handle, params);
}

rocDecStatus rocDecParseVideoData(
    RocdecVideoParser parser_handle,
    RocdecSourceDataPacket* packet) {
  return api().parse(parser_handle, packet);
}

rocDecStatus rocDecDestroyVideoParser(RocdecVideoParser parser_handle) {
  return api().destroy(parser_handle);
}

void set_search_dirs(std::vector<std::string> dirs) {
  std::lock_guard lock{search_dirs_mutex()};
  search_dirs() = std::move(dirs);
}

const std::string& library_path() {
  return api().path;
}

} // namespace spdl::rocm::rocdec

namespace spdl::rocm {
void set_rocdecode_search_dirs(std::vector<std::string> dirs) {
  rocdec::set_search_dirs(std::move(dirs));
}
} // namespace spdl::rocm
