/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/va.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/rocm/detail/hip.h"

#include <dlfcn.h>
#include <elf.h>
#include <glob.h>
#include <link.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace spdl::rocm::detail {
namespace {

// Whether `path` exists. A path that cannot be checked (e.g. a directory the
// process may not read) counts as missing, so that the next location is tried.
bool path_exists(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::exists(path, ec);
}

std::mutex& search_dirs_mutex() {
  static std::mutex m;
  return m;
}

std::vector<std::string>& search_dirs() {
  static std::vector<std::string> dirs;
  return dirs;
}

// (libva, libva-drm) file names.
// TheRock's renamed copies first: they come with an LLVM-free driver.
constexpr std::pair<const char*, const char*> kNames[] = {
    {"librocm_sysdeps_va.so.2", "librocm_sysdeps_va-drm.so.2"},
    {"libva.so.2", "libva-drm.so.2"}};
constexpr auto kRocmNames = kNames[0];

// TheRock's renamed radeonsi VA-API driver, next to its libva, which looks
// for drivers in its own directory (`$ORIGIN`) by default.
constexpr const char* kBundledDriver = "librocm_sysdeps_gallium";

// The directory of the bundled driver that libva is pointed at, or empty.
std::string& bundled_driver_dir() {
  static std::string dir;
  return dir;
}

// Unless the user chose a driver, use the bundled one. It is selected with
// `vaSetDriverName` on each display, not through the environment, which
// other threads may be reading.
void use_bundled_driver(const std::string& dir) {
  const auto path = std::filesystem::path{dir} /
      (std::string{kBundledDriver} + "_drv_video.so");
  // An empty variable is not a choice (libva ignores it as well).
  auto is_set = [](const char* name) {
    const char* v = std::getenv(name);
    return v && *v;
  };
  if (path_exists(path) && !is_set("LIBVA_DRIVER_NAME") &&
      !is_set("LIBVA_DRIVERS_PATH")) {
    bundled_driver_dir() = dir;
  }
}

// Both libraries or neither: a libva without its libva-drm is unloaded, so
// that a fallback does not leave two libva in the global scope. On failure,
// the reason is stored in `error` if given, and logged with `warn` (for files
// known to exist).
std::pair<void*, void*> open_pair(
    const char* va_name,
    const char* drm_name,
    bool warn = false,
    std::string* error = nullptr) {
  auto fail = [&](const char* name) -> std::pair<void*, void*> {
    const char* err = ::dlerror();
    const std::string reason =
        core::detail::format("{}: {}", name, err ? err : "unknown error");
    if (warn) {
      SPDL_LOG(WARNING) << "Failed to load " << reason;
    }
    if (error) {
      *error = reason;
    }
    return {nullptr, nullptr};
  };
  void* va = ::dlopen(va_name, RTLD_NOW | RTLD_GLOBAL);
  if (!va) {
    return fail(va_name);
  }
  void* drm = ::dlopen(drm_name, RTLD_NOW | RTLD_GLOBAL);
  if (!drm) {
    auto ret = fail(drm_name);
    ::dlclose(va);
    return ret;
  }
  return {va, drm};
}

// libva and libva-drm from the first search directory that has both.
// The directories of loaded ROCm system libraries (`librocm_sysdeps_*`, e.g.
// the libdrm that the HIP runtime uses), where ROCm also ships its libva.
std::vector<std::string> loaded_sysdeps_dirs() {
  std::vector<std::string> dirs;
  ::dl_iterate_phdr(
      [](struct dl_phdr_info* info, size_t, void* data) {
        const std::filesystem::path path{
            info->dlpi_name ? info->dlpi_name : ""};
        if (path.filename().string().starts_with("librocm_sysdeps_")) {
          auto& out = *static_cast<std::vector<std::string>*>(data);
          auto dir = path.parent_path().string();
          if (std::find(out.begin(), out.end(), dir) == out.end()) {
            out.push_back(std::move(dir));
          }
        }
        return 0;
      },
      &dirs);
  return dirs;
}

// libva and libva-drm from the first search directory that has both.
std::pair<void*, void*> open_in_search_dirs() {
  std::vector<std::string> dirs;
  {
    std::lock_guard lock{search_dirs_mutex()};
    dirs = search_dirs();
  }
  {
    auto loaded = loaded_sysdeps_dirs();
    dirs.insert(
        dirs.end(),
        std::make_move_iterator(loaded.begin()),
        std::make_move_iterator(loaded.end()));
  }
  // TheRock's layout: `lib/rocm_sysdeps/lib` next to the HIP runtime.
  try {
    if (const auto& hip_path = hip_runtime_path(); !hip_path.empty()) {
      dirs.push_back((std::filesystem::path{hip_path}.parent_path() /
                      "rocm_sysdeps" / "lib")
                         .string());
    }
  } catch (const std::exception& e) {
    SPDL_VLOG(1) << "The HIP runtime's directory is not searched for libva: "
                 << e.what();
  }
  for (const auto& dir : dirs) {
    for (const auto& [va_name, drm_name] : kNames) {
      const auto va_path = std::filesystem::path{dir} / va_name;
      const auto drm_path = std::filesystem::path{dir} / drm_name;
      if (!path_exists(va_path) || !path_exists(drm_path)) {
        continue;
      }
      if (auto pair =
              open_pair(va_path.c_str(), drm_path.c_str(), /*warn=*/true);
          pair.first) {
        // Only TheRock's libva looks for its renamed driver next to itself.
        if (va_name == kRocmNames.first) {
          use_bundled_driver(dir);
        }
        return pair;
      }
    }
  }
  return {nullptr, nullptr};
}

// ROCm's renamed libva found by the dynamic linker (e.g. on
// LD_LIBRARY_PATH).
std::pair<void*, void*> open_rocm_sysdeps() {
  const auto& [va_name, drm_name] = kRocmNames;
  auto pair = open_pair(va_name, drm_name);
  if (!pair.first) {
    return pair;
  }
  Dl_info info{};
  if (void* sym = ::dlsym(pair.first, "vaInitialize");
      sym && ::dladdr(sym, &info) && info.dli_fname) {
    use_bundled_driver(
        std::filesystem::path{info.dli_fname}.parent_path().string());
  }
  return pair;
}

std::pair<void*, void*> open_system() {
  std::string err;
  auto pair = open_pair("libva.so.2", "libva-drm.so.2", false, &err);
  if (!pair.first) {
    throw std::runtime_error(
        core::detail::format(
            "Failed to load libva.so.2 and libva-drm.so.2 ({}). AMD GPU video "
            "decoding needs libva and Mesa's VA-API driver (e.g. the "
            "`libva-amdgpu` and `mesa-amdgpu-va-drivers` packages).",
            err));
  }
  return pair;
}

template <typename F>
void bind(void* handle, F& fn, const char* name) {
  fn = reinterpret_cast<F>(::dlsym(handle, name));
  if (!fn) {
    throw std::runtime_error(
        core::detail::format("libva does not provide `{}`.", name));
  }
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

// The VA-API driver libva will load: LIBVA_DRIVER_NAME (default radeonsi) in
// LIBVA_DRIVERS_PATH, else in libva's default directories: its own directory
// for TheRock's libva (`$ORIGIN`), `dri/` next to libva or the common system
// paths otherwise (or the bundled driver).
std::optional<std::filesystem::path> find_driver(void* va) {
  if (const auto& dir = bundled_driver_dir(); !dir.empty()) {
    return std::filesystem::path{dir} /
        (std::string{kBundledDriver} + "_drv_video.so");
  }
  const char* name_env = std::getenv("LIBVA_DRIVER_NAME");
  const std::string file =
      std::string{name_env && *name_env ? name_env : "radeonsi"} +
      "_drv_video.so";
  auto dirs = split_paths(std::getenv("LIBVA_DRIVERS_PATH"));
  if (dirs.empty()) {
    Dl_info info{};
    if (void* sym = ::dlsym(va, "vaInitialize");
        sym && ::dladdr(sym, &info) && info.dli_fname) {
      const std::filesystem::path libva{info.dli_fname};
      if (libva.filename().string().starts_with(kRocmNames.first)) {
        return path_exists(libva.parent_path() / file)
            ? std::optional{libva.parent_path() / file}
            : std::nullopt;
      }
      dirs.push_back((libva.parent_path() / "dri").string());
    }
    for (const char* d :
         {"/usr/lib64/dri",
          "/usr/lib/x86_64-linux-gnu/dri",
          "/usr/lib/aarch64-linux-gnu/dri",
          "/usr/lib/dri"}) {
      dirs.emplace_back(d);
    }
  }
  for (const auto& dir : dirs) {
    auto path = std::filesystem::path{dir} / file;
    if (path_exists(path)) {
      return path;
    }
  }
  return std::nullopt;
}

// DT_NEEDED and DT_RUNPATH (or DT_RPATH) of a 64-bit ELF shared object.
struct ElfDeps {
  std::vector<std::string> needed;
  std::vector<std::string> runpath;
  // Whether `runpath` is DT_RPATH (searched before LD_LIBRARY_PATH) rather
  // than DT_RUNPATH (searched after it).
  bool is_rpath = false;
};

std::optional<ElfDeps> read_elf_deps(const std::filesystem::path& path) {
  std::ifstream f{path, std::ios::binary};
  auto read = [&](void* dst, size_t size, uint64_t offset) {
    f.seekg(static_cast<std::streamoff>(offset));
    return bool(
        f.read(static_cast<char*>(dst), static_cast<std::streamsize>(size)));
  };
  Elf64_Ehdr eh{};
  if (!read(&eh, sizeof(eh), 0) ||
      std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
      eh.e_ident[EI_CLASS] != ELFCLASS64) {
    return std::nullopt;
  }
  std::vector<Elf64_Phdr> ph(eh.e_phnum);
  if (!read(ph.data(), ph.size() * sizeof(Elf64_Phdr), eh.e_phoff)) {
    return std::nullopt;
  }
  auto to_offset = [&](uint64_t vaddr) -> std::optional<uint64_t> {
    for (const auto& p : ph) {
      if (p.p_type == PT_LOAD && p.p_vaddr <= vaddr &&
          vaddr < p.p_vaddr + p.p_filesz) {
        return vaddr - p.p_vaddr + p.p_offset;
      }
    }
    return std::nullopt;
  };
  for (const auto& p : ph) {
    if (p.p_type != PT_DYNAMIC) {
      continue;
    }
    std::vector<Elf64_Dyn> dyn(p.p_filesz / sizeof(Elf64_Dyn));
    if (!read(dyn.data(), dyn.size() * sizeof(Elf64_Dyn), p.p_offset)) {
      return std::nullopt;
    }
    uint64_t strtab = 0, strsz = 0;
    std::vector<uint64_t> needed, runpath, rpath;
    for (const auto& d : dyn) {
      switch (d.d_tag) {
        case DT_STRTAB:
          strtab = d.d_un.d_ptr;
          break;
        case DT_STRSZ:
          strsz = d.d_un.d_val;
          break;
        case DT_NEEDED:
          needed.push_back(d.d_un.d_val);
          break;
        case DT_RUNPATH:
          runpath.push_back(d.d_un.d_val);
          break;
        case DT_RPATH:
          rpath.push_back(d.d_un.d_val);
          break;
        default:
          break;
      }
    }
    const auto off = to_offset(strtab);
    if (!off || strsz == 0) {
      return std::nullopt;
    }
    std::string strs(strsz, '\0');
    if (!read(strs.data(), strsz, *off)) {
      return std::nullopt;
    }
    auto str = [&](uint64_t i) {
      return i < strs.size() ? std::string{strs.c_str() + i} : std::string{};
    };
    ElfDeps deps;
    deps.needed.reserve(needed.size());
    for (auto i : needed) {
      deps.needed.push_back(str(i));
    }
    deps.is_rpath = runpath.empty() && !rpath.empty();
    for (auto i : runpath.empty() ? rpath : runpath) {
      for (auto& d : split_paths(str(i).c_str())) {
        deps.runpath.push_back(std::move(d));
      }
    }
    return deps;
  }
  return std::nullopt;
}

// Expands `$ORIGIN` in a DT_RUNPATH entry of the object at `path`.
std::string expand_origin(std::string dir, const std::filesystem::path& path) {
  const auto origin = path.parent_path().string();
  for (const std::string_view token : {"${ORIGIN}", "$ORIGIN"}) {
    for (auto pos = dir.find(token); pos != std::string::npos;
         pos = dir.find(token, pos + origin.size())) {
      dir.replace(pos, token.size(), origin);
    }
  }
  return dir;
}

// Reads the directories of an ld.so.conf file into `dirs`, following its
// `include` lines (glob patterns, relative to the file's directory).
void read_ld_so_conf(
    const std::filesystem::path& file,
    std::vector<std::string>& dirs,
    int depth = 0) {
  std::ifstream in{file};
  for (std::string line; depth < 8 && std::getline(in, line);) {
    line = line.substr(0, line.find('#'));
    const auto begin = line.find_first_not_of(" \t");
    if (begin == std::string::npos) {
      continue;
    }
    line = line.substr(begin, line.find_last_not_of(" \t") - begin + 1);
    if (!line.starts_with("include") || line.size() == 7 ||
        (line[7] != ' ' && line[7] != '\t')) {
      dirs.push_back(line);
      continue;
    }
    auto pattern = line.substr(line.find_first_not_of(" \t", 7));
    if (!pattern.starts_with("/")) {
      pattern = (file.parent_path() / pattern).string();
    }
    glob_t matches{};
    if (::glob(pattern.c_str(), 0, nullptr, &matches) == 0) {
      for (size_t i = 0; i < matches.gl_pathc; ++i) {
        read_ld_so_conf(matches.gl_pathv[i], dirs, depth + 1);
      }
    }
    ::globfree(&matches);
  }
}

// The directories of /etc/ld.so.conf, which the dynamic linker searches
// through its cache (e.g. vendor packages under /opt).
const std::vector<std::string>& ld_so_conf_dirs() {
  static const std::vector<std::string> dirs = [] {
    std::vector<std::string> out;
    read_ld_so_conf("/etc/ld.so.conf", out);
    return out;
  }();
  return dirs;
}

// Where the dynamic linker would find the dependency `name` of the object at
// `path`, in its order: DT_RPATH, LD_LIBRARY_PATH, DT_RUNPATH, the
// directories of ld.so.conf, then the default system paths.
std::optional<std::filesystem::path> resolve_dependency(
    const std::string& name,
    const std::filesystem::path& path,
    const ElfDeps& deps) {
  std::vector<std::string> dirs;
  auto add_runpath = [&] {
    for (const auto& d : deps.runpath) {
      dirs.push_back(expand_origin(d, path));
    }
  };
  if (deps.is_rpath) {
    add_runpath();
  }
  {
    auto ld_paths = split_paths(std::getenv("LD_LIBRARY_PATH"));
    dirs.insert(
        dirs.end(),
        std::make_move_iterator(ld_paths.begin()),
        std::make_move_iterator(ld_paths.end()));
  }
  if (!deps.is_rpath) {
    add_runpath();
  }
  dirs.insert(dirs.end(), ld_so_conf_dirs().begin(), ld_so_conf_dirs().end());
  for (const char* d :
       {"/lib64",
        "/usr/lib64",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu",
        "/lib/aarch64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/lib",
        "/usr/lib"}) {
    dirs.emplace_back(d);
  }
  for (const auto& dir : dirs) {
    auto candidate = std::filesystem::path{dir} / name;
    if (path_exists(candidate)) {
      return candidate;
    }
  }
  return std::nullopt;
}

// The first `libLLVM*` the object at `path` links, directly or through other
// libraries (e.g. Mesa's `libgallium-<version>.so`). The libraries that could
// not be located are added to `unresolved`.
std::optional<std::string> find_llvm_dependency(
    const std::filesystem::path& path,
    std::vector<std::string>& unresolved) {
  constexpr size_t kMaxObjects = 256;
  std::vector<std::filesystem::path> pending{path};
  std::vector<std::string> seen;
  while (!pending.empty() && seen.size() < kMaxObjects) {
    const auto current = pending.back();
    pending.pop_back();
    const auto deps = read_elf_deps(current);
    if (!deps) {
      continue;
    }
    for (const auto& name : deps->needed) {
      if (name.starts_with("libLLVM")) {
        return name;
      }
      if (std::find(seen.begin(), seen.end(), name) != seen.end()) {
        continue;
      }
      seen.push_back(name);
      if (auto dep = resolve_dependency(name, current, *deps)) {
        pending.push_back(std::move(*dep));
      } else {
        unresolved.push_back(name);
      }
    }
  }
  return std::nullopt;
}

// Whether the dependency `soname` is the object already loaded that defines
// `llvm_symbol`. The dynamic linker matches an already loaded object by its
// soname, so the driver then shares that LLVM.
bool is_loaded_llvm(const std::string& soname, void* llvm_symbol) {
  void* handle = ::dlopen(soname.c_str(), RTLD_LAZY | RTLD_NOLOAD);
  if (!handle) {
    return false;
  }
  const bool same = ::dlsym(handle, "LLVMContextCreate") == llvm_symbol;
  ::dlclose(handle);
  return same;
}

// Mesa's VA-API driver may link its own LLVM. If another LLVM is already in
// the process's global scope (e.g. one linked into the Python executable),
// the driver's LLVM binds to its symbols and the process crashes in
// `vaInitialize`. Fail with an explanation instead.
void check_driver_llvm(void* va) {
  void* sym = ::dlsym(RTLD_DEFAULT, "LLVMContextCreate");
  Dl_info info{};
  if (!sym || !::dladdr(sym, &info) || !info.dli_fname) {
    return; // No LLVM loaded yet.
  }
  const auto loaded = std::filesystem::path{info.dli_fname}.filename().string();
  const auto driver = find_driver(va);
  if (!driver) {
    SPDL_LOG(WARNING)
        << "The VA-API driver was not found, so whether it links an "
           "LLVM other than the loaded "
        << loaded << " is not checked.";
    return;
  }
  std::vector<std::string> unresolved;
  const auto llvm = find_llvm_dependency(*driver, unresolved);
  if (!llvm && !unresolved.empty()) {
    SPDL_LOG(WARNING) << "Whether the VA-API driver " << driver->string()
                      << " links an LLVM other than the loaded " << loaded
                      << " is not fully checked: "
                      << core::detail::join(unresolved, ", ")
                      << " were not found.";
  }
  if (llvm && !is_loaded_llvm(*llvm, sym)) {
    throw std::runtime_error(
        core::detail::format(
            "The VA-API driver {} links {}, but another LLVM is already "
            "loaded in this process; using both crashes. Use a VA-API "
            "driver that does not link LLVM, such as the one in ROCm's "
            "Python packages (rocm-sdk-core), or a process without the "
            "other LLVM.",
            driver->string(),
            *llvm));
  }
}

VaApi load() {
  auto [va, drm] = open_in_search_dirs();
  if (!va) {
    std::tie(va, drm) = open_rocm_sysdeps();
  }
  if (!va) {
    std::tie(va, drm) = open_system();
  }
  // A failure unloads libva, so that a later attempt (e.g. with other search
  // directories) does not leave two libva in the global scope.
  try {
    check_driver_llvm(va);
    VaApi api{};
    bind(drm, api.GetDisplayDRM, "vaGetDisplayDRM");
    bind(va, api.Initialize, "vaInitialize");
    bind(va, api.Terminate, "vaTerminate");
    bind(va, api.SetErrorCallback, "vaSetErrorCallback");
    bind(va, api.SetInfoCallback, "vaSetInfoCallback");
    bind(va, api.ErrorStr, "vaErrorStr");
    bind(va, api.MaxNumProfiles, "vaMaxNumProfiles");
    bind(va, api.QueryConfigProfiles, "vaQueryConfigProfiles");
    bind(va, api.GetConfigAttributes, "vaGetConfigAttributes");
    bind(va, api.CreateConfig, "vaCreateConfig");
    bind(va, api.DestroyConfig, "vaDestroyConfig");
    bind(va, api.QuerySurfaceAttributes, "vaQuerySurfaceAttributes");
    bind(va, api.CreateSurfaces, "vaCreateSurfaces");
    bind(va, api.DestroySurfaces, "vaDestroySurfaces");
    bind(va, api.CreateContext, "vaCreateContext");
    bind(va, api.DestroyContext, "vaDestroyContext");
    bind(va, api.CreateBuffer, "vaCreateBuffer");
    bind(va, api.DestroyBuffer, "vaDestroyBuffer");
    bind(va, api.BeginPicture, "vaBeginPicture");
    bind(va, api.RenderPicture, "vaRenderPicture");
    bind(va, api.EndPicture, "vaEndPicture");
    bind(va, api.SyncSurface, "vaSyncSurface");
    bind(va, api.ExportSurfaceHandle, "vaExportSurfaceHandle");
    if (!bundled_driver_dir().empty()) {
      bind(va, api.SetDriverName, "vaSetDriverName");
      api.driver_name = kBundledDriver;
    }
    return api;
  } catch (...) {
    bundled_driver_dir().clear();
    ::dlclose(drm);
    ::dlclose(va);
    throw;
  }
}

} // namespace

void set_va_search_dirs(std::vector<std::string> dirs) {
  std::lock_guard lock{search_dirs_mutex()};
  search_dirs() = std::move(dirs);
}

const VaApi& va() {
  static const VaApi api = load();
  return api;
}

void check_va(VAStatus status, const char* what) {
  if (status != VA_STATUS_SUCCESS) {
    throw std::runtime_error(
        core::detail::format(
            "{} failed: {} ({})", what, va().ErrorStr(status), status));
  }
}

} // namespace spdl::rocm::detail
