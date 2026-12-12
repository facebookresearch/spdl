/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/cuda/nvdec/decoders.h>

#include <memory>

namespace spdl::cuda {

/// The `CudaDecoders` of a device that SPDL's functions taking a CUDA config
/// per call share, created on first use with the default options, on the
/// per-thread default stream. Their outputs are intermediate: they come from
/// the device's stream-ordered memory pool, and callers copy them into
/// buffers of their own config before releasing them.
std::shared_ptr<CudaDecoders> shared_cuda_decoders(int device_index);

} // namespace spdl::cuda
