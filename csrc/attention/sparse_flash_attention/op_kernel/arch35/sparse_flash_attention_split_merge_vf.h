/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "../sparse_flash_attention_decode_policy.h"

namespace BaseApi {
template <uint32_t Parts>
__simd_vf__ inline void ComputeBalancedMergeWeights(__ubuf__ float* stats)
{
    constexpr uint32_t heads = SFABalancedDecode::HEADS;
    MicroAPI::RegTensor<float> maxima[Parts];
    MicroAPI::RegTensor<float> sums[Parts];
    MicroAPI::RegTensor<float> globalMax;
    MicroAPI::RegTensor<float> denominator;
    MicroAPI::MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
#pragma unroll
    for (uint32_t part = 0; part < Parts; ++part) {
        MicroAPI::LoadAlign(maxima[part], stats + (2 * part) * heads);
        MicroAPI::LoadAlign(sums[part], stats + (2 * part + 1) * heads);
    }
    MicroAPI::Max(globalMax, maxima[0], maxima[1], all);
#pragma unroll
    for (uint32_t part = 2; part < Parts; ++part) {
        MicroAPI::Max(globalMax, globalMax, maxima[part], all);
    }
#pragma unroll
    for (uint32_t part = 0; part < Parts; ++part) {
        MicroAPI::Sub(maxima[part], maxima[part], globalMax, all);
        MicroAPI::Exp(maxima[part], maxima[part], all);
        MicroAPI::Mul(sums[part], sums[part], maxima[part], all);
    }
    MicroAPI::Add(denominator, sums[0], sums[1], all);
#pragma unroll
    for (uint32_t part = 2; part < Parts; ++part) {
        MicroAPI::Add(denominator, denominator, sums[part], all);
    }
#pragma unroll
    for (uint32_t part = 0; part < Parts; ++part) {
        MicroAPI::Div(sums[part], sums[part], denominator, all);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(stats + part * heads, sums[part], all);
    }
}

__simd_vf__ inline void ComputeTwoPartMergeWeights(__ubuf__ float* stats)
{
    MicroAPI::RegTensor<float> max0;
    MicroAPI::RegTensor<float> max1;
    MicroAPI::RegTensor<float> sum0;
    MicroAPI::RegTensor<float> sum1;
    MicroAPI::RegTensor<float> globalMax;
    MicroAPI::RegTensor<float> denominator;
    MicroAPI::MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

    MicroAPI::LoadAlign(max0, stats);
    MicroAPI::LoadAlign(sum0, stats + SFABalancedDecode::HEADS);
    MicroAPI::LoadAlign(max1, stats + 2 * SFABalancedDecode::HEADS);
    MicroAPI::LoadAlign(sum1, stats + 3 * SFABalancedDecode::HEADS);
    MicroAPI::Max(globalMax, max0, max1, all);
    MicroAPI::Sub(max0, max0, globalMax, all);
    MicroAPI::Sub(max1, max1, globalMax, all);
    MicroAPI::Exp(max0, max0, all);
    MicroAPI::Exp(max1, max1, all);
    MicroAPI::Mul(sum0, sum0, max0, all);
    MicroAPI::Mul(sum1, sum1, max1, all);
    MicroAPI::Add(denominator, sum0, sum1, all);
    MicroAPI::Div(sum0, sum0, denominator, all);
    MicroAPI::Div(sum1, sum1, denominator, all);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(stats, sum0, all);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(stats + SFABalancedDecode::HEADS, sum1, all);
}

__simd_vf__ inline void MergeTwoPartRows(__ubuf__ float* left, __ubuf__ float* right,
                                          __ubuf__ float* weight0, __ubuf__ float* weight1, uint16_t rows)
{
    constexpr uint16_t registerElements = 64;
    MicroAPI::RegTensor<float> leftValue;
    MicroAPI::RegTensor<float> rightValue;
    MicroAPI::RegTensor<float> leftWeight;
    MicroAPI::RegTensor<float> rightWeight;
    MicroAPI::MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    for (uint16_t row = 0; row < rows; ++row) {
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(leftWeight, weight0 + row);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(rightWeight, weight1 + row);
        for (uint16_t col = 0; col < SFABalancedDecode::HEAD_DIM; col += registerElements) {
            uint32_t offset = row * SFABalancedDecode::HEAD_DIM + col;
            MicroAPI::LoadAlign(leftValue, left + offset);
            MicroAPI::LoadAlign(rightValue, right + offset);
            MicroAPI::Mul(leftValue, leftValue, leftWeight, all);
            MicroAPI::Mul(rightValue, rightValue, rightWeight, all);
            MicroAPI::Add(leftValue, leftValue, rightValue, all);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(left + offset, leftValue, all);
        }
    }
}

__simd_vf__ inline void AccumulateBalancedRows(__ubuf__ float* output, __ubuf__ float* peer,
                                              __ubuf__ float* peerWeights)
{
    constexpr uint16_t registerElements = 64;
    MicroAPI::RegTensor<float> current;
    MicroAPI::RegTensor<float> other;
    MicroAPI::RegTensor<float> weight;
    MicroAPI::MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    for (uint16_t row = 0; row < SFABalancedDecode::HEADS; ++row) {
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(weight, peerWeights + row);
        for (uint16_t col = 0; col < SFABalancedDecode::HEAD_DIM; col += registerElements) {
            const uint32_t offset = row * SFABalancedDecode::HEAD_DIM + col;
            MicroAPI::LoadAlign(current, output + offset);
            MicroAPI::LoadAlign(other, peer + offset);
            MicroAPI::Mul(other, other, weight, all);
            MicroAPI::Add(current, current, other, all);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(output + offset, current, all);
        }
    }
}

} // namespace BaseApi
