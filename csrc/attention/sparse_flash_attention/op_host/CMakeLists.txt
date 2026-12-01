# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Ascend960DT builds the in-tree arch35 implementation. Ascend960PR uses the SDK.
if("ascend960dt" IN_LIST ASCEND_COMPUTE_UNIT OR "ascend960pr" IN_LIST ASCEND_COMPUTE_UNIT)
    list(LENGTH ASCEND_COMPUTE_UNIT sfa_unit_count)
    if(sfa_unit_count GREATER 1)
        message(FATAL_ERROR "Build Ascend960 targets in separate custom-OPP packages.")
    endif()
    if("ascend960pr" IN_LIST ASCEND_COMPUTE_UNIT)
        return()
    endif()
endif()

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    set(sparse_flash_attention_depends attention/common CACHE INTERNAL "Dependencies for sparse_flash_attention")
    target_sources(op_host_aclnnInner PRIVATE
        sparse_flash_attention_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME SparseFlashAttention
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE sparse_flash_attention ACLNNTYPE aclnn_inner)
endif()
