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

# String formatting (core/detail/format.h) uses std::format when the standard
# library provides it, and {fmt} otherwise. Check that the header selects
# std::format and that it can also format floating-point numbers, which is
# unavailable with macOS deployment targets older than 13.3; otherwise force
# {fmt}. SPDL_FMT_DEPS is what the targets that format strings link.
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES "${PROJECT_SOURCE_DIR}")
check_cxx_source_compiles([=[
#include "libspdl/core/detail/format.h"
#if !SPDL_FORMAT_USE_STD
#error "std::format is unavailable."
#endif
int main() {
  return std::format("{} {}", 1, 0.5).empty() ? 1 : 0;
}
]=] SPDL_HAS_STD_FORMAT)
unset(CMAKE_REQUIRED_INCLUDES)
if (SPDL_HAS_STD_FORMAT)
  set(SPDL_FMT_DEPS "" CACHE INTERNAL "")
else ()
  if (NOT TARGET fmt::fmt)
    message(FATAL_ERROR "std::format is unavailable, so {fmt} (fmt::fmt) is required.")
  endif ()
  list(APPEND SPDL_COMMON_DEFS SPDL_USE_FMT)
  set(SPDL_FMT_DEPS fmt::fmt CACHE INTERNAL "")
endif ()

if (MSVC)
   # Temporary.
   # TODO: Set the visibility of public functions.
   set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

   # fmt >= 11 statically asserts that MSVC compiles with /utf-8 when its Unicode
   # support is enabled (the assert keys off the _MSVC_EXECUTION_CHARACTER_SET
   # macro). For pure C++ targets, /utf-8 sets that macro and satisfies it.
   #
   # For .cu files this cannot be fixed with a flag: nvcc parses the headers in a
   # separate device pass (the EDG frontend) that impersonates MSVC but never
   # sees -Xcompiler flags and never defines _MSVC_EXECUTION_CHARACTER_SET, so
   # the assert fires regardless. Disable fmt's Unicode support for CUDA instead.
   add_compile_options(
     $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
     $<$<COMPILE_LANGUAGE:CUDA>:-DFMT_UNICODE=0>
     )

endif(MSVC)


add_subdirectory(core)
add_subdirectory(ffmpeg)
if (SPDL_USE_CUDA)
add_subdirectory(cuda)
endif()

if (SPDL_BUILD_TESTS)
  add_subdirectory(tests)
endif()
