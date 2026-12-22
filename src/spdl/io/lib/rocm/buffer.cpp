/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_rocm_extensions.h"

#include <libspdl/rocm/buffer.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <tuple>

namespace nb = nanobind;

namespace spdl::rocm {
namespace {

// DLPack's device type of AMD GPUs.
constexpr int kDLROCM = 10;

// DLPack: `None` means the legacy default stream; -1 means no
// synchronization.
void wait_for(const ROCmBuffer& self, const nb::object& stream) {
  int64_t s = 0;
  if (!stream.is_none()) {
    s = nb::cast<int64_t>(stream);
  }
  if (s != -1) {
    nb::gil_scoped_release g;
    self.wait_on(static_cast<uintptr_t>(s));
  }
}

// A DLPack capsule of the frames that keeps the storage alive.
nb::object to_capsule(const ROCmBuffer& self) {
  auto* keep = new std::shared_ptr<ROCmStorage>(self.storage);
  nb::capsule owner(keep, [](void* p) noexcept {
    delete static_cast<std::shared_ptr<ROCmStorage>*>(p);
  });
  const auto dtype =
      self.depth == 2 ? nb::dtype<uint16_t>() : nb::dtype<uint8_t>();
  nb::ndarray<> arr(
      self.data(),
      self.shape.size(),
      self.shape.data(),
      owner,
      nullptr,
      dtype,
      kDLROCM,
      self.device_index);
  // Without a framework tag, nanobind converts the array to a capsule.
  return nb::cast(arr);
}

nb::dict cuda_array_interface(const ROCmBuffer& self) {
  {
    nb::gil_scoped_release g;
    self.synchronize();
  }
  nb::dict ret;
  ret["version"] = 3;
  ret["shape"] = nb::tuple(nb::cast(self.shape));
  ret["typestr"] = self.depth == 2 ? "<u2" : "|u1";
  ret["data"] = std::tuple<uintptr_t, bool>{
      reinterpret_cast<uintptr_t>(self.data()), false};
  ret["strides"] = nb::none();
  ret["stream"] = nb::none();
  return ret;
}

} // namespace

void register_buffers(nb::module_& m) {
  nb::class_<ROCmBuffer>(
      m,
      "ROCmBuffer",
      R"(Decoded frames on an AMD GPU.

The frames are NV12 (``uint8``), or P016 (``uint16``, 10-bit samples in the
high bits) for 10-bit video, shaped ``[num_frames, height * 3 // 2, width]``.

It implements the DLPack protocol, so it can be passed to
``torch.from_dlpack``. The consumer's stream waits (on the device) until the
frames are written.)")
      .def_prop_ro(
          "device_index",
          [](const ROCmBuffer& self) { return self.device_index; },
          "The device index.")
      .def_prop_ro(
          "shape",
          [](const ROCmBuffer& self) { return self.shape; },
          "The shape.")
      .def_prop_ro(
          "metadata",
          [](const ROCmBuffer& self) { return self.metadata; },
          nb::for_getter(
              nb::sig(
                  "def metadata(self, /) -> "
                  "spdl.io.lib._spdl_core.FramesMetadata | None")),
          R"(Metadata of the frames (:py:class:`FramesMetadata`), or ``None``
if the producer provides none. Buffers from :py:class:`RocmVideoDecoders` carry the
presentation timestamp of each frame.

.. versionadded:: 0.10.0
)")
      .def(
          "__dlpack__",
          [](const ROCmBuffer& self, const nb::kwargs& kwargs) {
            // Other keywords (`max_version`, `dl_device`, `copy`) need no
            // action: the capsule is the legacy (unversioned) DLTensor of
            // the frames, on their device, without a copy.
            wait_for(
                self,
                kwargs.contains("stream") ? kwargs["stream"] : nb::none());
            return to_capsule(self);
          },
          "Export the frames as a DLPack capsule, after making ``stream`` "
          "wait until they are written.")
      .def(
          "__dlpack_device__",
          [](const ROCmBuffer& self) {
            return std::make_tuple(kDLROCM, self.device_index);
          },
          "The DLPack device (``kDLROCM``, device index).")
      .def_prop_ro(
          "__cuda_array_interface__",
          &cuda_array_interface,
          "CUDA array interface (v3). Accessing it blocks until the frames "
          "are written.")
      .def(
          "synchronize",
          &ROCmBuffer::synchronize,
          nb::call_guard<nb::gil_scoped_release>(),
          "Block until the frames are written.");
}
} // namespace spdl::rocm
