# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set(SPDL_COMMON_DEFS)
if (SPDL_USE_TRACING)
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_TRACING)
endif ()
if (SPDL_USE_CUDA)
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_CUDA)
endif ()
if (SPDL_USE_NVCODEC)
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_NVCODEC)
endif ()
if (SPDL_USE_NVJPEG)
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_NVJPEG)
endif ()
if (SPDL_USE_NPPI)
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_NPPI)
endif ()
if (SPDL_USE_ROCM)
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_ROCM)
endif ()

# Logging (core/detail/logging.h) uses glog when the glog::glog target exists,
# and a minimal stderr logger otherwise. SPDL_GLOG_DEPS is what the targets
# that log link.
if (TARGET glog::glog)
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_GLOG)
  set(SPDL_GLOG_DEPS glog::glog CACHE INTERNAL "")
else ()
  set(SPDL_GLOG_DEPS "" CACHE INTERNAL "")
endif ()

if (MSVC)
   # Temporary.
   # TODO: Set the visibility of public functions.
   set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

   add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif(MSVC)


add_subdirectory(core)
add_subdirectory(ffmpeg)
if (SPDL_USE_CUDA)
add_subdirectory(cuda)
endif()
if (SPDL_USE_ROCM)
add_subdirectory(rocm)
endif()

if (SPDL_BUILD_TESTS)
  add_subdirectory(tests)
endif()
