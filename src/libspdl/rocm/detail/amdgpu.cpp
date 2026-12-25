/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/rocm/detail/amdgpu.h"

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"
#include "libspdl/rocm/detail/hip.h"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace spdl::rocm::detail {
namespace {

namespace fs = std::filesystem;

// DRM_IOCTL_AMDGPU_INFO (Linux `include/uapi/drm/amdgpu_drm.h`).
struct AmdgpuInfoRequest {
  uint64_t return_pointer;
  uint32_t return_size;
  uint32_t query;
  uint32_t args[4];
};
static_assert(sizeof(AmdgpuInfoRequest) == 32);

constexpr unsigned long kAmdgpuInfoIoctl =
    _IOW('d', 0x40 + 0x05, AmdgpuInfoRequest);
constexpr uint32_t kInfoHwIpCount = 0x03;
constexpr uint32_t kInfoVideoCaps = 0x21;
constexpr uint32_t kHwIpVcnDec = 6;
// VCN 4 and later decode on unified rings, counted as VCN_ENC.
constexpr uint32_t kHwIpVcnEnc = 7;
constexpr uint32_t kVideoCapsDecode = 0;

struct AmdgpuCodecInfo {
  uint32_t valid;
  uint32_t max_width;
  uint32_t max_height;
  uint32_t max_pixels_per_frame;
  uint32_t max_level;
  uint32_t pad;
};

bool amdgpu_info(
    int fd,
    uint32_t query,
    void* out,
    uint32_t size,
    uint32_t arg) {
  AmdgpuInfoRequest req{};
  req.return_pointer = reinterpret_cast<uint64_t>(out);
  req.return_size = size;
  req.query = query;
  req.args[0] = arg;
  return ::ioctl(fd, kAmdgpuInfoIoctl, &req) == 0;
}

std::string read_line(const fs::path& path) {
  std::ifstream f{path};
  std::string line;
  std::getline(f, line);
  return line;
}

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

struct RenderNode {
  int id;
  std::string unique_id;
  std::string pci_bus_id;
  std::string partition;
};

std::vector<RenderNode> list_render_nodes() {
  std::vector<RenderNode> nodes;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator{"/sys/class/drm", ec}) {
    const auto name = e.path().filename().string();
    if (!name.starts_with("renderD")) {
      continue;
    }
    const auto dev = e.path() / "device";
    nodes.push_back(
        {std::atoi(name.c_str() + 7),
         lower(read_line(dev / "unique_id")),
         lower(fs::canonical(dev, ec).filename().string()),
         lower(read_line(dev / "current_compute_partition"))});
  }
  std::sort(nodes.begin(), nodes.end(), [](const auto& a, const auto& b) {
    return a.id < b.id;
  });
  return nodes;
}

int num_partitions(const std::string& mode) {
  static const std::map<std::string, int> kModes = {
      {"spx", 1}, {"dpx", 2}, {"tpx", 3}, {"qpx", 4}, {"cpx", 8}};
  auto it = kModes.find(mode);
  return it == kModes.end() ? 1 : it->second;
}

// The physical index of a HIP device, or nullopt if it cannot be derived.
// `ROCR_VISIBLE_DEVICES` selects and orders physical devices; HIP's
// `HIP_VISIBLE_DEVICES` (or `CUDA_VISIBLE_DEVICES`) then indexes into those.
// Entries given as UUIDs cannot be mapped to indices here.
std::optional<int> physical_index(int device_index) {
  auto parse = [](const char* env) -> std::optional<std::vector<int>> {
    if (!env) {
      return std::vector<int>{};
    }
    std::vector<int> ret;
    std::stringstream ss{env};
    for (std::string tok; std::getline(ss, tok, ',');) {
      if (tok.empty() ||
          !std::all_of(tok.begin(), tok.end(), [](unsigned char c) {
            return std::isdigit(c);
          })) {
        return std::nullopt;
      }
      ret.push_back(std::atoi(tok.c_str()));
    }
    return ret;
  };
  const char* hip_env = std::getenv("HIP_VISIBLE_DEVICES");
  const auto rocr = parse(std::getenv("ROCR_VISIBLE_DEVICES"));
  const auto hip =
      parse(hip_env ? hip_env : std::getenv("CUDA_VISIBLE_DEVICES"));
  if (!rocr || !hip) {
    return std::nullopt;
  }
  if (device_index < 0) {
    return std::nullopt;
  }
  int index = device_index;
  if (!hip->empty()) {
    if (index >= static_cast<int>(hip->size())) {
      return std::nullopt;
    }
    index = (*hip)[index];
  }
  if (!rocr->empty()) {
    if (index >= static_cast<int>(rocr->size())) {
      return std::nullopt;
    }
    index = (*rocr)[index];
  }
  return index;
}

// The render node minors of the GPU nodes of the kernel's KFD topology, in
// node order, which is the order of ROCr's physical devices. Each partition
// of a GPU (DPX, CPX, ...) is a node of its own.
std::vector<int> kfd_render_minors() {
  std::vector<std::pair<int, int>> nodes;
  std::error_code ec;
  for (const auto& e :
       fs::directory_iterator{"/sys/class/kfd/kfd/topology/nodes", ec}) {
    std::ifstream f{e.path() / "properties"};
    int64_t simd_count = 0;
    int64_t minor = -1;
    std::string key;
    int64_t value = 0;
    while (f >> key >> value) {
      if (key == "simd_count") {
        simd_count = value;
      } else if (key == "drm_render_minor") {
        minor = value;
      }
    }
    // CPU nodes have no SIMDs.
    if (simd_count > 0 && minor >= 0) {
      nodes.emplace_back(
          std::atoi(e.path().filename().c_str()), static_cast<int>(minor));
    }
  }
  std::sort(nodes.begin(), nodes.end());
  std::vector<int> minors;
  minors.reserve(nodes.size());
  for (const auto& [node, minor] : nodes) {
    minors.push_back(minor);
  }
  return minors;
}

// The partition of its GPU that a HIP device is, when its physical index is
// not known: the number of HIP devices before it on the same GPU (HIP numbers
// the partitions of a GPU consecutively). This assumes that the GPU's earlier
// partitions are visible.
int partition_offset(int device_index, int partitions) {
  if (partitions <= 1) {
    return 0;
  }
  hipUUID uuid{};
  if (hipDeviceGetUuid(&uuid, device_index) != hipSuccess) {
    return 0;
  }
  int offset = 0;
  for (int i = 0; i < device_index; ++i) {
    hipUUID other{};
    if (hipDeviceGetUuid(&other, i) == hipSuccess &&
        std::memcmp(other.bytes, uuid.bytes, sizeof(uuid.bytes)) == 0) {
      ++offset;
    }
  }
  return offset % partitions;
}

// A partition of a GPU (DPX, CPX, ...) has its own render node; partitions of
// one GPU share the GPU's unique ID and are numbered consecutively.
std::string find_render_node(int device_index) {
  hipUUID uuid{};
  std::string unique_id;
  if (hipDeviceGetUuid(&uuid, device_index) == hipSuccess) {
    unique_id = lower(std::string(uuid.bytes, sizeof(uuid.bytes)));
  }
  char bus[64] = {};
  std::string pci;
  if (hipDeviceGetPCIBusId(bus, sizeof(bus), device_index) == hipSuccess) {
    pci = lower(bus);
  }
  const auto nodes = list_render_nodes();
  // The render node of the device's KFD node, if it belongs to the device's
  // GPU.
  if (const auto physical = physical_index(device_index)) {
    if (const auto minors = kfd_render_minors();
        *physical >= 0 && *physical < static_cast<int>(minors.size())) {
      const int id = minors[static_cast<size_t>(*physical)];
      for (const auto& n : nodes) {
        if (n.id == id && (unique_id.empty() || n.unique_id == unique_id)) {
          return core::detail::format("/dev/dri/renderD{}", id);
        }
      }
    }
  }
  for (const auto& n : nodes) {
    if (!unique_id.empty() && n.unique_id == unique_id) {
      const int offset =
          partition_offset(device_index, num_partitions(n.partition));
      return core::detail::format("/dev/dri/renderD{}", n.id + offset);
    }
  }
  for (const auto& n : nodes) {
    if (!pci.empty() && n.pci_bus_id == pci) {
      return core::detail::format("/dev/dri/renderD{}", n.id);
    }
  }
  throw std::runtime_error(
      core::detail::format(
          "Failed to find the DRM render node of HIP device {} (UUID: {}, PCI: {}).",
          device_index,
          unique_id,
          pci));
}

} // namespace

DeviceInfo query_device(int device_index) {
  if (device_index < 0) {
    throw std::invalid_argument(
        core::detail::format(
            "The device index must be non-negative: {}", device_index));
  }
  DeviceInfo info;
  info.render_node = find_render_node(device_index);
  const int fd = ::open(info.render_node.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error(
        core::detail::format(
            "Failed to open {}: {}",
            info.render_node,
            std::generic_category().message(errno)));
  }
  info.num_decode_engines = 0;
  for (const uint32_t ip : {kHwIpVcnDec, kHwIpVcnEnc}) {
    if (info.num_decode_engines == 0 &&
        !amdgpu_info(
            fd,
            kInfoHwIpCount,
            &info.num_decode_engines,
            sizeof(info.num_decode_engines),
            ip)) {
      info.num_decode_engines = 0;
    }
  }
  if (info.num_decode_engines == 0) {
    SPDL_LOG(WARNING)
        << "Failed to query the number of video decode engines of "
        << info.render_node << ". Assuming 1.";
    info.num_decode_engines = 1;
  }
  AmdgpuCodecInfo caps[8] = {};
  if (amdgpu_info(fd, kInfoVideoCaps, caps, sizeof(caps), kVideoCapsDecode)) {
    info.caps_reported = true;
    for (int i = 0; i < 8; ++i) {
      info.caps[i] = {
          caps[i].valid != 0, caps[i].max_width, caps[i].max_height};
    }
  } else {
    SPDL_LOG(WARNING) << "Failed to query the video decode capabilities of "
                      << info.render_node << ".";
  }
  ::close(fd);
  return info;
}

} // namespace spdl::rocm::detail
