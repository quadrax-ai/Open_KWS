cmake_minimum_required(VERSION 3.14)
project(open_kws_c C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Pass -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-aarch64-1.20.1
set(ONNXRUNTIME_DIR "" CACHE PATH "Path to extracted ONNX Runtime release directory")
if(NOT ONNXRUNTIME_DIR)
    message(FATAL_ERROR "Please set -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-<arch>-<ver>")
endif()

add_library(open_kws_core STATIC open_kws_c.c)
target_include_directories(open_kws_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(open_kws_core PUBLIC m)

add_executable(open_kws_cli main.c)
target_include_directories(open_kws_cli PRIVATE ${ONNXRUNTIME_DIR}/include)
target_link_directories(open_kws_cli PRIVATE ${ONNXRUNTIME_DIR}/lib)
target_link_libraries(open_kws_cli PRIVATE open_kws_core onnxruntime m)

set_target_properties(open_kws_cli PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_DIR}/lib"
    INSTALL_RPATH "$ORIGIN/../lib"
)
