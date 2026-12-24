# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

message(STATUS "########################################")
message(STATUS "# Configuring libspdl (ffmpeg)")
message(STATUS "########################################")

# This adds the library directory to search path
if (SPDL_BUILD_PYTHON_BINDING)
  if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
  elseif (UNIX)
    set(CMAKE_INSTALL_RPATH $ORIGIN)
  endif ()
endif()

# libspdl_ffmpeg: the functionalities implemented with FFmpeg. Built once per
# FFmpeg version.
set(defs)
set(deps)
set(srcs
  detail/codec_context_release.cpp
  detail/containers.cpp
  detail/conversion.cpp
  detail/ctx_utils.cpp
  detail/bsf.cpp
  detail/encoder.cpp
  detail/decoder.cpp
  detail/direct_conversion.cpp
  detail/demuxer.cpp
  detail/muxer.cpp
  detail/payload_source.cpp
  detail/png_decoder.cpp
  detail/png_filters.cpp
  detail/png_stream_info.cpp
  detail/stream_info.cpp
  detail/vorbis_stream_info.cpp
  detail/webp_stream_info.cpp
  detail/filter_graph.cpp
  detail/mjpeg_decoder_cache.cpp
  detail/flac_packet.cpp
  detail/wrappers.cpp
  adaptor/adaptor.cpp
  adaptor/bytes.cpp
  encoder.cpp
  bsf.cpp
  chunk_decoder.cpp
  frames.cpp
  filter_graph.cpp
  decoder.cpp
  demuxing.cpp
  muxer.cpp
  packet_utils.cpp
  utils.cpp
  )

if(SPDL_USE_TRACING)
  list(APPEND deps perfetto)
endif()

if (SPDL_DEBUG_REFCOUNT)
  list(APPEND defs SPDL_DEBUG_REFCOUNT)
endif()

function(add_libspdl ffmpeg_version)
  set(name "spdl_ffmpeg${ffmpeg_version}")
  message(STATUS "Building ${name}")
  add_library("${name}" SHARED "${srcs}")
  target_compile_definitions("${name}" PUBLIC "${SPDL_COMMON_DEFS}")
  target_compile_definitions("${name}" PRIVATE "${defs}")
  target_link_libraries("${name}" PUBLIC spdl_core)
  target_link_libraries("${name}" PRIVATE "${deps}" "ffmpeg${ffmpeg_version}")
  target_include_directories(
    "${name}"
    PUBLIC
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
  target_compile_options("${name}" PRIVATE "${SPDL_CXX_CPU_COMPILE_FLAGS}")

  install(
    TARGETS "${name}"
    EXPORT "${name}Targets"
    LIBRARY DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
    RUNTIME DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib"
    )

endfunction()

set(ffmpeg_versions 9 8 7 6 5 4)
if (SPDL_USE_FFMPEG_VERSION IN_LIST ffmpeg_versions)
  add_libspdl("${SPDL_USE_FFMPEG_VERSION}")
else()
  add_libspdl(9)
  add_libspdl(8)
  add_libspdl(7)
  add_libspdl(6)
  add_libspdl(5)
  add_libspdl(4)
endif()
