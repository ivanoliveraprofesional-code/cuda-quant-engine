cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_ARCHITECTURES 86) 
project(CudaQuantEngine LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")
endif()

include_directories(include)
include_directories(${CUDAToolkit_INCLUDE_DIRS})

set(SOURCES
    src/main.cpp
    src/kernel.cu
)

add_executable(QuantEngine ${SOURCES})
target_link_libraries(QuantEngine PRIVATE CUDA::curand CUDA::cudart)