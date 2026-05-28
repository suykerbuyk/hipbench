cmake_minimum_required(VERSION 3.24)

project(hipbench LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ROCM_PATH "/opt/rocm" CACHE PATH "Path to the ROCm installation")
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

find_library(AMDHIP64_LIBRARY NAMES amdhip64 HINTS "${ROCM_PATH}/lib" REQUIRED)
set(HIPCC_EXECUTABLE "${ROCM_PATH}/bin/hipcc" CACHE FILEPATH "Path to hipcc")

set(VECTOR_ADD_HIP_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/vector_add_kernels.hip.o")
add_custom_command(
  OUTPUT "${VECTOR_ADD_HIP_OBJECT}"
  COMMAND "${HIPCC_EXECUTABLE}" -O3 -std=c++17 -I${CMAKE_CURRENT_SOURCE_DIR}/include -c
          "${CMAKE_CURRENT_SOURCE_DIR}/hip/vector_add_kernels.hip.cpp"
          -o "${VECTOR_ADD_HIP_OBJECT}"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/hip/vector_add_kernels.hip.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/kernels/vector_add.hpp"
  VERBATIM
)
set_source_files_properties("${VECTOR_ADD_HIP_OBJECT}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)

add_executable(hipbench
  src/main.cpp
  src/device.cpp
  src/output.cpp
  src/timing.cpp
  src/verify.cpp
  src/kernels/vector_add.cpp
  "${VECTOR_ADD_HIP_OBJECT}"
)

target_include_directories(hipbench
  PRIVATE
    include
    "${ROCM_PATH}/include"
)

target_compile_definitions(hipbench PRIVATE __HIP_PLATFORM_AMD__ __HIP_PLATFORM_HCC__)
target_link_libraries(hipbench PRIVATE "${AMDHIP64_LIBRARY}")

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(hipbench PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_test(
  NAME hipbench_vectoradd_verify
  COMMAND hipbench vectoradd --size 1024 --block-size 128 --warmup 1 --iters 3 --verify
)
