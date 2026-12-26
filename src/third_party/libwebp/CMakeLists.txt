message(STATUS "########################################")
message(STATUS "# Configuring libwebp")
message(STATUS "########################################")

# `spdl_libwebp`: the libwebp decoder and encoder that libspdl_webp links.
add_library(spdl_libwebp INTERFACE)

if (SPDL_USE_SYSTEM_LIBWEBP)
  # The libwebp of the environment (for example, conda-forge `libwebp`).
  find_package(WebP CONFIG REQUIRED)
  target_link_libraries(spdl_libwebp INTERFACE WebP::webp)
  return()
endif()

# The decoder and the encoder (`libwebp`, which links `libsharpyuv`), static,
# position independent, with hidden symbols. libspdl_webp exports only SPDL's
# symbols (see its CMakeLists.txt).
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(WEBP_LINK_STATIC ON)
set(WEBP_BUILD_ANIM_UTILS OFF)
set(WEBP_BUILD_CWEBP OFF)
set(WEBP_BUILD_DWEBP OFF)
set(WEBP_BUILD_GIF2WEBP OFF)
set(WEBP_BUILD_IMG2WEBP OFF)
set(WEBP_BUILD_VWEBP OFF)
set(WEBP_BUILD_WEBPINFO OFF)
set(WEBP_BUILD_LIBWEBPMUX OFF)
set(WEBP_BUILD_WEBPMUX OFF)
set(WEBP_BUILD_EXTRAS OFF)
set(WEBP_BUILD_FUZZTEST OFF)

FetchContent_Declare(
  libwebp
  URL https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz
  URL_HASH SHA256=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
  DOWNLOAD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../cache"
  )
# Only the targets that libspdl_webp links are built.
FetchContent_GetProperties(libwebp)
if(NOT libwebp_POPULATED)
  FetchContent_Populate(libwebp)
  add_subdirectory("${libwebp_SOURCE_DIR}" "${libwebp_BINARY_DIR}" EXCLUDE_FROM_ALL)
endif()

target_link_libraries(spdl_libwebp INTERFACE webp)
target_include_directories(spdl_libwebp INTERFACE "${libwebp_SOURCE_DIR}/src")

# The license of libwebp ships with the binaries that contain it.
if (SPDL_BUILD_PYTHON_BINDING)
  install(
    FILES "${libwebp_SOURCE_DIR}/COPYING" "${libwebp_SOURCE_DIR}/PATENTS"
    DESTINATION "${SPDL_PYTHON_BINDING_INSTALL_PREFIX}/lib/third_party/libwebp"
    )
endif()
