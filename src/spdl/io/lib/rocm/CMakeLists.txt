# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# This adds the library directory to search path
if (APPLE)
  set(CMAKE_INSTALL_RPATH "@loader_path")
elseif (UNIX)
  set(CMAKE_INSTALL_RPATH $ORIGIN)
endif ()

message(STATUS "########################################")
message(STATUS "# Configuring SPDL Python binding (rocm)")
message(STATUS "########################################")

set(src
  register.cpp
  buffer.cpp
  decoders.cpp
  types.cpp
  utils.cpp
)

set(nb_options
  STABLE_ABI
  NB_STATIC
  LTO
  NB_SUPPRESS_WARNINGS
  NOMINSIZE
  )

if (NOT SPDL_IS_GIL_ENABLED)
  list(APPEND nb_options FREE_THREADED)
endif()

# The extension uses no FFmpeg; it is built for one ROCm major version (that
# of libspdl_rocm).
set(name _spdl_rocm)
message(STATUS "Building ${name}")

nanobind_add_module(${name} ${nb_options} ${src})
target_compile_definitions(${name} PRIVATE "-DSPDL_ROCM_EXT_NAME=${name}")
target_link_libraries(${name} PRIVATE glog::glog spdl_core spdl_rocm spdl_fused_external)
target_include_directories(${name} PRIVATE "${Python_INCLUDE_DIR}")
target_compile_options("${name}" PRIVATE "${SPDL_CXX_CPU_COMPILE_FLAGS}")

install(
  TARGETS ${name}
  LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
)
