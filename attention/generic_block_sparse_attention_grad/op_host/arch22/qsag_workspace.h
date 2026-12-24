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

#include <initializer_list>

#include "../qsag_validation.h"

namespace qsag {
struct Arch22Workspace {
    uint64_t selectedKOffset = 0;
    uint64_t selectedVOffset = 0;
    uint64_t diOffset = 0;
    uint64_t dqOffset = 0;
    uint64_t dkOffset = 0;
    uint64_t dvOffset = 0;
    uint64_t mm4Offset = 0;
    uint64_t mm5Offset = 0;
    uint64_t filteredIndicesOffset = 0;
    uint64_t filteredCountsOffset = 0;
    uint64_t qPadOffset = 0;
    uint64_t dOPadOffset = 0;
    uint64_t scoreGmOffset = 0;
    uint64_t gradGmOffset = 0;
    uint64_t probabilityGmOffset = 0;
    uint64_t dsProbabilityGmOffset = 0;
    uint64_t bytes = 0;
};

inline bool PlanArch22Workspace(const ShapeInfo& shape, uint64_t queryTokens, uint64_t kvTokens, uint64_t cubeCores,
                                uint64_t kvTile, uint64_t groupCapacity, Arch22Workspace& workspace,
                                uint64_t kvWriters = 1)
{
    constexpr uint64_t ALIGNMENT = 256;
    constexpr uint64_t SLOTS = 2;
    constexpr uint64_t HALF_BYTES = 2;
    const uint64_t qkAligned = (shape.d + 15) / 16 * 16;
    const uint64_t valueAligned = (shape.dv + 15) / 16 * 16;
    const uint64_t probabilityPlanes = IsMla(shape.d, shape.dv) ? 2 : 1;
    Arch22Workspace plan;
    auto reserve = [&](uint64_t& offset, std::initializer_list<uint64_t> dimensions) {
        uint64_t bytes = 1;
        for (auto dimension : dimensions) {
            if (!Product(bytes, dimension, bytes))
                return false;
        }
        constexpr uint64_t MAX_BYTES = std::numeric_limits<int64_t>::max();
        if (bytes > MAX_BYTES - (ALIGNMENT - 1))
            return false;
        const uint64_t alignedBytes = (bytes + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
        if (plan.bytes > MAX_BYTES - alignedBytes)
            return false;
        offset = plan.bytes;
        plan.bytes += alignedBytes;
        return true;
    };
    // The Di packet contains eight floats per query row and is padded to 256 elements.
    uint64_t diElements = 0;
    if (!Product(queryTokens, shape.nq, diElements) || !Product(diElements, 8, diElements) ||
        diElements > INT64_MAX - (ALIGNMENT - 1))
        return false;
    diElements = (diElements + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    // MM4 stages dK, while MM5 stages dV. Both use the same slot order as selected K/V.
    if (!reserve(plan.selectedKOffset, {cubeCores, SLOTS, kvTile, qkAligned, HALF_BYTES}) ||
        !reserve(plan.selectedVOffset, {cubeCores, SLOTS, kvTile, valueAligned, HALF_BYTES}) ||
        !reserve(plan.diOffset, {diElements, sizeof(float)}) ||
        !reserve(plan.dqOffset, {queryTokens, shape.nq, qkAligned, sizeof(float)}) ||
        !reserve(plan.dkOffset, {kvWriters, kvTokens, shape.nk, qkAligned, sizeof(float)}) ||
        !reserve(plan.dvOffset, {kvWriters, kvTokens, shape.nk, valueAligned, sizeof(float)}) ||
        !reserve(plan.mm4Offset, {cubeCores, SLOTS, kvTile, qkAligned, sizeof(float)}) ||
        !reserve(plan.mm5Offset, {cubeCores, SLOTS, kvTile, valueAligned, sizeof(float)}) ||
        !reserve(plan.filteredIndicesOffset, {shape.batch, shape.nk, shape.qcap, shape.topk, sizeof(int32_t)}) ||
        !reserve(plan.filteredCountsOffset, {shape.batch, shape.nk, shape.qcap, sizeof(int32_t)}) ||
        !reserve(plan.qPadOffset, {shape.d != qkAligned ? queryTokens : 0, shape.nq, qkAligned, HALF_BYTES}) ||
        !reserve(plan.dOPadOffset, {shape.dv != valueAligned ? queryTokens : 0, shape.nq, valueAligned, HALF_BYTES}) ||
        !reserve(plan.scoreGmOffset, {cubeCores, SLOTS, groupCapacity, kvTile, sizeof(float)}) ||
        !reserve(plan.gradGmOffset, {cubeCores, SLOTS, groupCapacity, kvTile, sizeof(float)}) ||
        !reserve(plan.probabilityGmOffset, {cubeCores, SLOTS, probabilityPlanes, groupCapacity, kvTile, HALF_BYTES}) ||
        !reserve(plan.dsProbabilityGmOffset, {cubeCores, SLOTS, probabilityPlanes, groupCapacity, kvTile, HALF_BYTES}))
        return false;
    workspace = plan;
    return true;
}
} // namespace qsag
