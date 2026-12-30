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
    nvdec/caps.cpp
    nvdec/decoders.cpp
    nvdec/detail/admission.cpp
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
  list(APPEND srcs detail/resize.cu)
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

###############################################################################
# libspdl_nvjpeg: JPEG decoding with nvJPEG.
#
# It is a separate library, so that libspdl_cuda loads without nvJPEG.
###############################################################################
if (SPDL_USE_NVJPEG)
  set(nvjpeg_srcs
    nvjpeg/caps.cpp
    nvjpeg/decoders.cpp
    nvjpeg/decoding.cpp
    nvjpeg/detail/utils.cpp
  )
  set(nvjpeg_deps)
  # On Windows, the libraries with CUDA code link the CUDA runtime statically
  # (the default of `CUDA_RUNTIME_LIBRARY`). This library has no CUDA code, so
  # without this, it links `cudart64_<major>.dll`, which the wheel does not
  # include. It is before `CUDA::cudart` (of `spdl_cuda`) in the link command.
  if (WIN32)
    list(APPEND nvjpeg_deps CUDA::cudart_static)
  endif()

  if (SPDL_LINK_STATIC_NVJPEG)
    list(APPEND nvjpeg_deps CUDA::nvjpeg_static)
  else()
    list(APPEND nvjpeg_deps CUDA::nvjpeg)
  endif()

  if(SPDL_USE_TRACING)
    list(APPEND nvjpeg_deps perfetto)
  endif()

  set(name spdl_nvjpeg)
  message(STATUS "Building ${name}")
  add_library("${name}" SHARED "${nvjpeg_srcs}")
  target_compile_definitions("${name}" PRIVATE "CUDA_API_PER_THREAD_DEFAULT_STREAM")
  target_link_libraries("${name}" PUBLIC spdl_cuda PRIVATE "${nvjpeg_deps}")

  # The static library of nvJPEG does not hide its symbols (about
  # 1,400 internal and API symbols have default visibility). Another library
  # in the process, such as one that bundles its own libnvjpeg, can define the
  # same symbols. So when it is linked statically, this library:
  # - does not export its symbols (`--exclude-libs`, and a version script
  #   that exports only SPDL's API), so that other libraries do not bind to
  #   SPDL's copy, and
  # - binds its own references to its own definitions (`-Bsymbolic`), so that
  #   another copy that is loaded with global visibility does not replace
  #   SPDL's copy in SPDL's calls.
  # Check with `nm -D --defined-only`: only `spdl::` symbols are exported.
  if (SPDL_LINK_STATIC_NVJPEG AND UNIX AND NOT APPLE)
    target_link_options("${name}" PRIVATE
      "LINKER:--exclude-libs,libnvjpeg_static.a:libculibos.a"
      "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/nvjpeg/spdl_nvjpeg.map"
      "LINKER:-Bsymbolic")
  endif()

  # The library is installed in `site-packages/spdl/io/lib`. NVIDIA's pip
  # packages install nvJPEG and the CUDA runtime in
  # `site-packages/nvidia/cu<major>/lib` (CUDA 13), and nvJPEG in
  # `site-packages/nvidia/nvjpeg/lib` (CUDA 12). These directories are not in
  # the search path of the dynamic linker. When nvJPEG is linked statically,
  # only the directory of the CUDA runtime is necessary.
  if (SPDL_BUILD_PYTHON_BINDING AND UNIX AND NOT APPLE)
    set(site_packages "$ORIGIN/../../..")
    set(rpath "$ORIGIN")
    if (CUDAToolkit_VERSION_MAJOR GREATER_EQUAL 13)
      list(APPEND rpath "${site_packages}/nvidia/cu${CUDAToolkit_VERSION_MAJOR}/lib")
    elseif (NOT SPDL_LINK_STATIC_NVJPEG)
      list(APPEND rpath "${site_packages}/nvidia/nvjpeg/lib")
    endif()
    set_target_properties("${name}" PROPERTIES INSTALL_RPATH "${rpath}")
  endif()

  install(
    TARGETS "${name}"
    EXPORT "${name}Targets"
    LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
    RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
    )
endif()
