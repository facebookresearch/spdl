# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

message(STATUS "########################################")
message(STATUS "# Configuring libspdl (webp)")
message(STATUS "########################################")

# libspdl_webp: WebP decoding and encoding with libwebp. It is a separate
# library, so that libwebp is loaded only when a WebP image is decoded or
# encoded. It does not depend on FFmpeg, so it is built once.
if (SPDL_BUILD_PYTHON_BINDING)
  if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
  elseif (UNIX)
    set(CMAKE_INSTALL_RPATH $ORIGIN)
  endif ()
endif()

set(deps spdl_libwebp)
if(SPDL_USE_TRACING)
  list(APPEND deps perfetto)
endif()

set(name spdl_webp)
message(STATUS "Building ${name}")
add_library("${name}" SHARED decoding.cpp encoding.cpp)
target_link_libraries("${name}" PUBLIC spdl_core PRIVATE "${deps}")
target_compile_options("${name}" PRIVATE "${SPDL_CXX_CPU_COMPILE_FLAGS}")

# The static libwebp would export its symbols (`WebP*`) from this library.
# Another copy of libwebp in the process (for example, the one of Pillow or
# OpenCV) could then bind to SPDL's copy, or SPDL's calls to the other copy.
# So the library exports only SPDL's API (a version script), and binds its own
# references to its own definitions (`-Bsymbolic`). Check with
# `nm -D --defined-only`: only `spdl::` symbols are exported.
if (UNIX AND NOT APPLE)
  target_link_options("${name}" PRIVATE
    "LINKER:--exclude-libs,ALL"
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/spdl_webp.map"
    "LINKER:-Bsymbolic")
elseif (APPLE)
  target_link_options("${name}" PRIVATE
    "LINKER:-unexported_symbol,_WebP*"
    "LINKER:-unexported_symbol,_VP8*"
    "LINKER:-unexported_symbol,_SharpYuv*")
endif()

install(
  TARGETS "${name}"
  EXPORT "${name}Targets"
  LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  )
