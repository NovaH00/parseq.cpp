cmake_minimum_required(VERSION 3.20)

project(parseq.cpp
    VERSION 0.0.1
    LANGUAGES CXX
)

set(CMAKE_CXX_COMPILER g++-14)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ARTIFACT LAYOUT ====================
# Static libraries go to <build>/libs
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/libs")

# Public headers are staged to <build>/include, mirroring src/ layout
file(GLOB_RECURSE PUBLIC_HEADERS CONFIGURE_DEPENDS
    RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
)

foreach(header IN LISTS PUBLIC_HEADERS)
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/src/${header}"
        "${CMAKE_CURRENT_BINARY_DIR}/include/${header}"
        COPYONLY
    )
endforeach()

if(CMAKE_EXPORT_COMPILE_COMMANDS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    file(RELATIVE_PATH COMPILE_COMMANDS_REL
        "${CMAKE_SOURCE_DIR}"
        "${CMAKE_BINARY_DIR}/compile_commands.json"
    )

    file(CREATE_LINK
        "${COMPILE_COMMANDS_REL}"
        "${CMAKE_SOURCE_DIR}/compile_commands.json"
        SYMBOLIC
    )
endif()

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

# LOCAL: image
add_library(image
    src/image/image.cpp
)

target_link_libraries(image
    PRIVATE
        stb_image
)

target_include_directories(image
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# LOCAL: parseq
add_library(parseq
    src/parseq.cpp
)

target_link_libraries(parseq
    PRIVATE
        image
        onnxruntime
)

target_include_directories(parseq
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_definitions(parseq
    PRIVATE
        MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data/parseq_onnx"
)

target_compile_features(parseq
    PUBLIC
        cxx_std_20
)

# ALIASES (for consumers using add_subdirectory / FetchContent)
add_library(parseq::parseq ALIAS parseq)
add_library(image::image ALIAS image)
