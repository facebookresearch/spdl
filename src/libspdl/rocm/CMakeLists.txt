# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

message(STATUS "########################################")
message(STATUS "# Configuring libspdl (rocm)")
message(STATUS "########################################")

# This adds the library directory to search path
if (SPDL_BUILD_PYTHON_BINDING)
  if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
  elseif (UNIX)
    set(CMAKE_INSTALL_RPATH $ORIGIN)
  endif ()
endif()

# The HIP SDK: from ROCm, or TheRock's `rocm-sdk-devel` Python package
# (`-DCMAKE_PREFIX_PATH=$(rocm-sdk path --cmake)`).
# The kernels are compiled for SPDL_ROCM_ARCHS (or CMAKE_HIP_ARCHITECTURES).
if (DEFINED SPDL_ROCM_ARCHS AND NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES "${SPDL_ROCM_ARCHS}")
endif()
enable_language(HIP)
find_package(hip REQUIRED)

# rocDecode's headers, for its bitstream parser. The library is loaded at run
# time.
find_path(ROCDECODE_INCLUDE_DIR rocdecode/rocparser.h
  HINTS "${ROCM_PATH}" "$ENV{ROCM_PATH}"
  PATH_SUFFIXES include
  REQUIRED)

set(srcs
  buffer.cpp
  caps.cpp
  decoders.cpp
  utils.cpp
  detail/amdgpu.cpp
  detail/event.cpp
  detail/hip.cpp
  detail/lane.cpp
  detail/pool.cpp
  detail/rocdec.cpp
  detail/surfaces.cpp
  detail/va.cpp
)
set(hip_srcs
  detail/color_conversion.hip
)

# libspdl_rocm links the HIP runtime by soname, so it uses the one the process
# loaded (e.g. PyTorch's). libva is loaded at run time, as is rocDecode.
set(name spdl_rocm)
message(STATUS "Building ${name}")
add_library("${name}" SHARED ${srcs} ${hip_srcs})
target_compile_definitions("${name}" PUBLIC "${SPDL_COMMON_DEFS}")
target_link_libraries(
  "${name}"
  PUBLIC spdl_core
  PRIVATE hip::host libva_headers ${CMAKE_DL_LIBS})
target_include_directories(
  "${name}"
  PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE
  "${ROCDECODE_INCLUDE_DIR}")
set_source_files_properties(
  ${srcs} PROPERTIES COMPILE_OPTIONS "${SPDL_CXX_CPU_COMPILE_FLAGS}")
# The HIP linker (clang) adds the build machine's ROCm and LLVM library
# directories to RUNPATH. Keep only $ORIGIN, so that the HIP runtime is found
# by soname.
target_link_options(
  "${name}" PRIVATE "$<$<LINK_LANGUAGE:HIP>:-fno-rtlib-add-rpath>")

install(
  TARGETS "${name}"
  EXPORT "${name}Targets"
  LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  )
