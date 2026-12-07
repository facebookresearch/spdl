/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Python binding of the `metadata` attribute of the GPU buffers (`CUDABuffer`,
// `ROCmBuffer`).

#include <libspdl/core/frames_metadata.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

namespace spdl::async_decoders {

/// The getter of the `metadata` attribute of a buffer type with a
/// `core::FramesMetadataPtr metadata` member, and its signature:
///
///   .def_prop_ro("metadata", metadata_getter<Buffer>(), metadata_signature(),
///                doc)
template <typename Buffer>
auto metadata_getter() {
  return [](const Buffer& self) { return self.metadata; };
}

inline auto metadata_signature() {
  return nanobind::for_getter(
      nanobind::sig(
          "def metadata(self, /) -> "
          "spdl.io.lib._spdl_core.FramesMetadata | None"));
}

} // namespace spdl::async_decoders
