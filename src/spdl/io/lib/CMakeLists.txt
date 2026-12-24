# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

add_library(spdl_fused_external INTERFACE)
target_include_directories(spdl_fused_external INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../.."
)

add_subdirectory(buffer)
add_subdirectory(procfs)
add_subdirectory(core)
add_subdirectory(ffmpeg)
add_subdirectory(cuda)
if (SPDL_USE_NVJPEG)
add_subdirectory(nvjpeg)
endif()
if (SPDL_USE_ROCM)
add_subdirectory(rocm)
endif()
if (SPDL_USE_WEBP)
add_subdirectory(webp)
endif()
add_subdirectory(archive)
add_subdirectory(wav)
