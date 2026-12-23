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
# libspdl_nvjpeg: JPEG decoding with nvJPEG (and resizing with NPP).
#
# It is a separate library, so that libspdl_cuda loads without nvJPEG.
###############################################################################
if (SPDL_USE_NVJPEG)
  set(nvjpeg_srcs
    nvjpeg/decoders.cpp
    nvjpeg/decoding.cpp
    nvjpeg/detail/utils.cpp
  )
  set(nvjpeg_deps)
  if (SPDL_USE_NPPI)
    list(APPEND nvjpeg_srcs
      npp/detail/resize.cpp
      npp/detail/utils.cpp
    )
  endif()

  if (SPDL_LINK_STATIC_NVJPEG)
    list(APPEND nvjpeg_deps CUDA::nvjpeg_static)
    if (SPDL_USE_NPPI)
      list(APPEND nvjpeg_deps CUDA::nppig_static)
    endif()
  else()
    list(APPEND nvjpeg_deps CUDA::nvjpeg)
    if (SPDL_USE_NPPI)
      list(APPEND nvjpeg_deps CUDA::nppig)
    endif()
  endif()

  if(SPDL_USE_TRACING)
    list(APPEND nvjpeg_deps perfetto)
  endif()

  set(name spdl_nvjpeg)
  message(STATUS "Building ${name}")
  add_library("${name}" SHARED "${nvjpeg_srcs}")
  target_compile_definitions("${name}" PRIVATE "CUDA_API_PER_THREAD_DEFAULT_STREAM")
  target_link_libraries("${name}" PUBLIC spdl_cuda PRIVATE "${nvjpeg_deps}")

  # The static libraries of nvJPEG and NPP do not hide their symbols (about
  # 1,400 internal and API symbols have default visibility). Another library
  # in the process, such as one that bundles its own libnvjpeg, can define the
  # same symbols. So when they are linked statically, this library:
  # - does not export their symbols (`--exclude-libs`, and a version script
  #   that exports only SPDL's API), so that other libraries do not bind to
  #   SPDL's copy, and
  # - binds its own references to its own definitions (`-Bsymbolic`), so that
  #   another copy that is loaded with global visibility does not replace
  #   SPDL's copy in SPDL's calls.
  # Check with `nm -D --defined-only`: only `spdl::` symbols are exported.
  if (SPDL_LINK_STATIC_NVJPEG AND UNIX AND NOT APPLE)
    target_link_options("${name}" PRIVATE
      "LINKER:--exclude-libs,libnvjpeg_static.a:libculibos.a:libnppig_static.a:libnppc_static.a"
      "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/nvjpeg/spdl_nvjpeg.map"
      "LINKER:-Bsymbolic")
  endif()

  # The library is installed in `site-packages/spdl/io/lib`. NVIDIA's pip
  # packages install nvJPEG and NPP in `site-packages/nvidia/cu<major>/lib`
  # (CUDA 13), or `site-packages/nvidia/{nvjpeg,npp}/lib` (CUDA 12). They are
  # not in the search path of the dynamic linker.
  if (SPDL_BUILD_PYTHON_BINDING AND UNIX AND NOT APPLE)
    set(site_packages "$ORIGIN/../../..")
    if (CUDAToolkit_VERSION_MAJOR GREATER_EQUAL 13)
      set(pip_dirs "${site_packages}/nvidia/cu${CUDAToolkit_VERSION_MAJOR}/lib")
    else()
      set(pip_dirs "${site_packages}/nvidia/nvjpeg/lib;${site_packages}/nvidia/npp/lib")
    endif()
    set_target_properties("${name}" PROPERTIES INSTALL_RPATH "$ORIGIN;${pip_dirs}")
  endif()

  install(
    TARGETS "${name}"
    EXPORT "${name}Targets"
    LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
    RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
    )
endif()
