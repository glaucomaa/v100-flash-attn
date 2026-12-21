cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "Volta SM_70" FORCE)
project(v100_flash_attn LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

add_library(v100_flash_attn SHARED
    csrc/v100_flash_attn_fwd_api.cu
    csrc/v100_flash_attn_bwd_api.cu
    csrc/v100_flash_attn_c_api.cu
)

target_include_directories(v100_flash_attn PUBLIC csrc)
target_compile_options(v100_flash_attn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Wno-deprecated-gpu-targets -Xptxas=-v,-warn-spills>
)
target_link_libraries(v100_flash_attn PRIVATE CUDA::cudart)
