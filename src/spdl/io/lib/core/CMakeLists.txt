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
message(STATUS "# Configuring SPDL Python binding (core)")
message(STATUS "########################################")

set(src
  register.cpp
  buffer.cpp
  build.cpp
  codec.cpp
  downscale.cpp
  future.cpp
  logging.cpp
  packets.cpp
  png.cpp
  storage.cpp
  tracing.cpp
  types.cpp
  writer.cpp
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

set(name _spdl_core)
nanobind_add_module(${name} ${nb_options} ${src})
target_link_libraries(${name} PRIVATE spdl_core spdl_fused_external)
target_include_directories(${name} PRIVATE "${Python_INCLUDE_DIR}")
target_compile_options(${name} PRIVATE "${SPDL_CXX_CPU_COMPILE_FLAGS}")

install(
  TARGETS ${name}
  LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
)
