cmake_minimum_required(VERSION 3.20)

project(parseq.cpp
    VERSION 1.0.2
    LANGUAGES CXX
)

set(CMAKE_CXX_COMPILER g++-14)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ARTIFACT LAYOUT ====================
# Everything distributable goes to <build>/dist:
#   dist/include/  public headers
#   dist/lib/      libparseq.so* and libonnxruntime*.so*
#   dist/data/     models
set(PARSEQ_DIST_DIR "${CMAKE_CURRENT_BINARY_DIR}/dist")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PARSEQ_DIST_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PARSEQ_DIST_DIR}/lib")

# Public headers are staged to <build>/dist/include, mirroring src/ layout
file(GLOB_RECURSE PUBLIC_HEADERS CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
)

foreach(header IN LISTS PUBLIC_HEADERS)
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/${header}"
        "${PARSEQ_DIST_DIR}/include/${header}"
        COPYONLY
    )
endforeach()

# Models live in data/ in the source tree and are copied to <build>/dist/data;
# libparseq.so locates them relative to itself (<libdir>/../data/parseq_onnx).
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/data"
    DESTINATION "${PARSEQ_DIST_DIR}"
)

# License, third-party notices and README are shipped in <build>/dist
foreach(doc LICENSE THIRD_PARTY_NOTICES.md README.md)
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/${doc}"
        "${PARSEQ_DIST_DIR}/${doc}"
        COPYONLY
    )
endforeach()

# CMake package config so consumers can use find_package(parseq)
include(CMakePackageConfigHelpers)

set(PARSEQ_CMAKE_PACKAGE_DIR "${PARSEQ_DIST_DIR}/lib/cmake/parseq")
file(MAKE_DIRECTORY "${PARSEQ_CMAKE_PACKAGE_DIR}")

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/parseqConfig.cmake.in"
    "${PARSEQ_CMAKE_PACKAGE_DIR}/parseqConfig.cmake"
    INSTALL_DESTINATION lib/cmake/parseq
)

write_basic_package_version_file(
    "${PARSEQ_CMAKE_PACKAGE_DIR}/parseqConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

# LIBRARIES ====================

# EXTERNAL: stb_image
add_library(stb_image INTERFACE)
target_include_directories(stb_image
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/libs/stb_image
)

# EXTERNAL: onnx runtime
set(ONNXRUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime-linux-x64-1.32.0")
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_DIR}/include"
)

# Stage the ONNX Runtime shared libraries next to libparseq.so, preserving
# symlinks and SONAME chain (libonnxruntime.so -> .so.1 -> .so.1.32.0).
file(GLOB ONNXRUNTIME_STAGE_ENTRIES LIST_DIRECTORIES false
    "${ONNXRUNTIME_DIR}/lib/libonnxruntime*.so*"
)
file(MAKE_DIRECTORY "${PARSEQ_DIST_DIR}/lib")
foreach(entry IN LISTS ONNXRUNTIME_STAGE_ENTRIES)
    get_filename_component(name "${entry}" NAME)
    set(dest "${PARSEQ_DIST_DIR}/lib/${name}")
    if(IS_SYMLINK "${entry}")
        file(READ_SYMLINK "${entry}" link_target)
        file(REMOVE "${dest}")
        file(CREATE_LINK "${link_target}" "${dest}" SYMBOLIC)
    else()
        configure_file("${entry}" "${dest}" COPYONLY)
    endif()
endforeach()

# LOCAL: parseq (includes the image sources; links stb_image)
add_library(parseq SHARED
    src/parseq.cpp
    src/image/image.cpp
)

set_target_properties(parseq PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    # $ORIGIN only: libonnxruntime.so is staged next to libparseq.so in dist/lib,
    # so no absolute build-tree rpath is needed and the library stays relocatable.
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN"
)

target_link_libraries(parseq
    PRIVATE
        stb_image
        onnxruntime
        ${CMAKE_DL_LIBS}
)

target_include_directories(parseq
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_features(parseq
    PUBLIC
        cxx_std_20
)

# ALIASES (for consumers using add_subdirectory / FetchContent)
add_library(parseq::parseq ALIAS parseq)
