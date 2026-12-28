# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

message(STATUS "########################################")
message(STATUS "# Configuring libspdl (core)")
message(STATUS "########################################")

# This adds the library directory to search path
if (SPDL_BUILD_PYTHON_BINDING)
  if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
  elseif (UNIX)
    set(CMAKE_INSTALL_RPATH $ORIGIN)
  endif ()
endif()

# libspdl_core: the FFmpeg-independent types and utilities, shared by
# libspdl_ffmpeg and the hardware decoders. Built once.
set(defs)
set(deps)
set(srcs
  detail/container_ops.cpp
  detail/deflate.cpp
  detail/logging.cpp
  detail/thread_pool.cpp
  detail/yuv_to_rgb.cpp
  buffer.cpp
  codec.cpp
  color.cpp
  downscale.cpp
  future.cpp
  logging.cpp
  packets.cpp
  png_encoding.cpp
  rational_utils.cpp
  sample_plan.cpp
  storage.cpp
  tracing.cpp
  writer.cpp
  )

# libdeflate for the PNG decoder, the PNG encoder and `_archive`: one static
# copy, used through `detail/deflate.h`.
list(APPEND deps libdeflate::libdeflate_static)

if (WIN32)
  # Sockets signal completions to event loops (`CompletionQueue`).
  list(APPEND deps ws2_32)
endif()

if(SPDL_USE_TRACING)
  list(APPEND deps perfetto)
  list(APPEND srcs detail/tracing.cpp)
endif()

# install(
#   DIRECTORY libspdl
#   DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
#   FILES_MATCHING
#   PATTERN "*.h"
#   PATTERN "detail" EXCLUDE)

set(name spdl_core)
message(STATUS "Building ${name}")
add_library("${name}" SHARED "${srcs}")
target_compile_definitions("${name}" PUBLIC "${SPDL_COMMON_DEFS}")
target_compile_definitions("${name}" PRIVATE "${defs}")
target_link_libraries("${name}" PRIVATE "${deps}")
target_include_directories(
  "${name}"
  PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_options("${name}" PRIVATE "${SPDL_CXX_CPU_COMPILE_FLAGS}")
# Do not export the symbols of the deflate decompressor. (On Windows, only
# the objects of the library itself are exported.)
if (APPLE)
  target_link_options("${name}" PRIVATE "LINKER:-unexported_symbol,_libdeflate_*")
elseif (UNIX)
  target_link_options(
    "${name}" PRIVATE
    "LINKER:--exclude-libs,$<TARGET_LINKER_FILE_NAME:libdeflate::libdeflate_static>")
endif()

install(
  TARGETS "${name}"
  EXPORT "${name}Targets"
  LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  )
