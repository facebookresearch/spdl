# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

message(STATUS "########################################")
message(STATUS "# Configuring libspdl (cuda)")
message(STATUS "########################################")

# This adds the library directory to search path
if (SPDL_BUILD_PYTHON_BINDING)
  if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
  elseif (UNIX)
    set(CMAKE_INSTALL_RPATH $ORIGIN)
  endif ()
endif()

set(deps
  CUDA::cudart
  CUDA::cuda_driver
)
set(srcs
  buffer.cpp
  storage.cpp
  transfer.cpp
  color_conversion.cpp
  utils.cpp
  detail/color_conversion.cu
  detail/event.cpp
  detail/utils.cpp
)

if (SPDL_USE_NVCODEC)
  list(APPEND srcs
    nvdec/batcher.cpp
    nvdec/decoders.cpp
    nvdec/detail/codec.cpp
    nvdec/detail/create_info.cpp
    nvdec/detail/decoder_pool.cpp
    nvdec/detail/job.cpp
    nvdec/detail/lane.cpp
    nvdec/detail/stream.cpp
    nvdec/detail/wrapper.cpp
    nvdec/detail/write_frame.cpp
    nvdec/shared.cpp
    )
  list(APPEND deps nvcuvid-stub)
endif()

if (SPDL_USE_NVJPEG)
  list(APPEND srcs
    nvjpeg/decoders.cpp
    nvjpeg/decoding.cpp
    nvjpeg/detail/api.cpp
    nvjpeg/detail/utils.cpp
  )
  if (SPDL_USE_NPPI)
    list(APPEND srcs
      npp/detail/api.cpp
      npp/detail/resize.cpp
      npp/detail/utils.cpp
    )
  endif()

  if (SPDL_LINK_STATIC_NVJPEG)
    list(APPEND deps CUDA::nvjpeg_static)
    if (SPDL_USE_NPPI)
      list(APPEND deps CUDA::nppig_static)
    endif()
  elseif (UNIX)
    # nvJPEG and NPP are loaded when they are used for the first time, so
    # that libspdl_cuda loads without them.
    set(load_nvjpeg_at_runtime ON)
    list(APPEND srcs detail/runtime_library.cpp)
    list(APPEND deps ${CMAKE_DL_LIBS})
  else()
    list(APPEND deps CUDA::nvjpeg)
    if (SPDL_USE_NPPI)
      list(APPEND deps CUDA::nppig)
    endif()
  endif()
endif()

if(SPDL_USE_TRACING)
  list(APPEND deps perfetto)
endif()

# libspdl_cuda uses only libspdl_core, so it is built once regardless of the
# FFmpeg versions.
set(name spdl_cuda)
message(STATUS "Building ${name}")
add_library("${name}" SHARED "${srcs}")
target_compile_definitions("${name}" PUBLIC "${SPDL_COMMON_DEFS}")
target_compile_definitions("${name}" PRIVATE "CUDA_API_PER_THREAD_DEFAULT_STREAM")
if (load_nvjpeg_at_runtime)
  target_compile_definitions("${name}" PRIVATE "SPDL_NVJPEG_DLOPEN")
endif()
target_link_libraries("${name}" PUBLIC spdl_core "${deps}")
target_include_directories(
  "${name}"
  PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

install(
  TARGETS "${name}"
  EXPORT "${name}Targets"
  LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  )
