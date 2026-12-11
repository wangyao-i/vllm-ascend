# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)

set(BSA_KERNEL_ROOT "" CACHE PATH "CANN BlockSparseAttention op_kernel source directory")
if(NOT EXISTS "${BSA_KERNEL_ROOT}/arch92/kernel_utils.hpp")
    message(FATAL_ERROR "Set BSA_KERNEL_ROOT to the CANN BlockSparseAttention op_kernel directory with arch92 sources.")
endif()

find_package(ASC REQUIRED)
project(qwen38_a6_gbsa LANGUAGES ASC CXX)
add_library(gbsa_arch92 SHARED gbsa_arch92.asc gbsa_metadata.asc)
target_include_directories(gbsa_arch92 PRIVATE "${BSA_KERNEL_ROOT}")
target_compile_options(gbsa_arch92 PRIVATE $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-9201>)
