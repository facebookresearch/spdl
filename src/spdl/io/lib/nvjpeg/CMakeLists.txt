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
message(STATUS "# Configuring SPDL Python binding (nvjpeg)")
message(STATUS "########################################")

set(src
  register.cpp
  decoding_nvjpeg.cpp
)

if (NOT SPDL_IS_GIL_ENABLED)
  set(ft FREE_THREADED)
endif()

# The extension does not use FFmpeg, so it is built once.
set(name _spdl_nvjpeg)
message(STATUS "Building ${name}")

nanobind_add_module(${name} NOMINSIZE ${ft} ${src})
target_compile_definitions(${name} PRIVATE "-DSPDL_NVJPEG_EXT_NAME=${name}")
target_link_libraries(${name} PRIVATE spdl_nvjpeg)
target_include_directories(${name} PRIVATE "${Python_INCLUDE_DIR}")
target_compile_options("${name}" PRIVATE "${SPDL_CXX_CPU_COMPILE_FLAGS}")

install(
  TARGETS ${name}
  LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
  RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
)
