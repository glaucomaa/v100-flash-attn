cmake_minimum_required(VERSION 3.18)
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "Volta SM_70" FORCE)
project(v100_flash_attn LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

option(V100_FA_BUILD_BWD "Build backward pass kernels" ON)
option(V100_FA_BUILD_D256 "Build D > 128 (160/192/256) forward kernels" ON)
option(V100_FA_BUILD_MLA "Build DeepSeek MLA prefill/decode kernels" ON)

set(V100_FA_SOURCES
    csrc/v100_flash_attn_fwd_api.cu
    csrc/fwd_d64.cu
    csrc/fwd_d128.cu
    csrc/decode_fp16.cu
    csrc/decode_quant.cu
    csrc/v100_flash_attn_c_api.cu
)
if(V100_FA_BUILD_D256)
    list(APPEND V100_FA_SOURCES csrc/fwd_d256.cu)
endif()
if(V100_FA_BUILD_MLA)
    list(APPEND V100_FA_SOURCES csrc/mla.cu)
endif()
if(V100_FA_BUILD_BWD)
    list(APPEND V100_FA_SOURCES
        csrc/v100_flash_attn_bwd_api.cu
        csrc/bwd_d64.cu
        csrc/bwd_d128.cu
    )
    if(V100_FA_BUILD_D256)
        list(APPEND V100_FA_SOURCES csrc/bwd_d256.cu)
    endif()
endif()

add_library(v100_flash_attn SHARED ${V100_FA_SOURCES})

target_compile_definitions(v100_flash_attn PRIVATE
    V100_FA_BUILD_BWD=$<IF:$<BOOL:${V100_FA_BUILD_BWD}>,1,0>
    V100_FA_BUILD_D256=$<IF:$<BOOL:${V100_FA_BUILD_D256}>,1,0>
    V100_FA_BUILD_MLA=$<IF:$<BOOL:${V100_FA_BUILD_MLA}>,1,0>
)

target_include_directories(v100_flash_attn PUBLIC csrc)
target_compile_options(v100_flash_attn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Wno-deprecated-gpu-targets -Xptxas=-v,-warn-spills>
)
target_link_libraries(v100_flash_attn PRIVATE CUDA::cudart)
