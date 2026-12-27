/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "register_spdl_core_extensions.h"

#include <nanobind/nanobind.h>

namespace {
// Exposes libspdl_core: the types shared by libspdl_ffmpeg and the hardware
// decoders, and the logging and tracing utilities. It does not depend on
// FFmpeg, so it is built once.
NB_MODULE(_spdl_core, m) {
  spdl::core::ext::register_types(m);
  spdl::core::ext::register_logging(m);
  spdl::core::ext::register_tracing(m);
  spdl::core::ext::register_buffers(m);
  spdl::core::ext::register_storage(m);
  spdl::core::ext::register_codecs(m);
  spdl::core::ext::register_packets(m);
  spdl::core::ext::register_futures(m);
  spdl::core::ext::register_build_info(m);
  spdl::core::ext::register_writers(m);
  spdl::core::ext::register_png(m);
  spdl::core::ext::register_downscale(m);
}
} // namespace
