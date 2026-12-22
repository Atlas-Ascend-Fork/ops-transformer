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

#include <cstdint>
#include <register/tilingdata_base.h>

namespace optiling {
BEGIN_TILING_DATA_DEF(ChunkKdaFwdTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, seqNum);
TILING_DATA_FIELD_DEF(uint32_t, qHeadNum);
TILING_DATA_FIELD_DEF(uint32_t, vHeadNum);
TILING_DATA_FIELD_DEF(uint32_t, seqlen);
TILING_DATA_FIELD_DEF(uint32_t, validKDim);
TILING_DATA_FIELD_DEF(uint32_t, validVDim);
TILING_DATA_FIELD_DEF(uint32_t, chunkSize);
TILING_DATA_FIELD_DEF(uint32_t, totalChunks);
TILING_DATA_FIELD_DEF(uint32_t, inputRank);
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, ubSize);
TILING_DATA_FIELD_DEF(uint32_t, l1Size);
TILING_DATA_FIELD_DEF(uint32_t, l0ASize);
TILING_DATA_FIELD_DEF(uint32_t, l0BSize);
TILING_DATA_FIELD_DEF(uint32_t, l0CSize);
TILING_DATA_FIELD_DEF(float, scale);
TILING_DATA_FIELD_DEF(float, lowerBound);
TILING_DATA_FIELD_DEF(bool, hasInitialState);
TILING_DATA_FIELD_DEF(bool, isVarLen);
TILING_DATA_FIELD_DEF(bool, safeGate);
TILING_DATA_FIELD_DEF(bool, inputSequenceMajor);
TILING_DATA_FIELD_DEF(bool, useGateInKernel);
TILING_DATA_FIELD_DEF(bool, hasALog);
TILING_DATA_FIELD_DEF(bool, hasDtBias);
TILING_DATA_FIELD_DEF(bool, storeFinalState);
TILING_DATA_FIELD_DEF(bool, storeGk);
TILING_DATA_FIELD_DEF(bool, storeW);
TILING_DATA_FIELD_DEF(bool, storeU);
TILING_DATA_FIELD_DEF(bool, storeQG);
TILING_DATA_FIELD_DEF(bool, storeKg);
TILING_DATA_FIELD_DEF(bool, storeVNew);
TILING_DATA_FIELD_DEF(bool, storeH);
TILING_DATA_FIELD_DEF(int64_t, gkStorageOffset);
TILING_DATA_FIELD_DEF(int64_t, wStorageOffset);
TILING_DATA_FIELD_DEF(int64_t, uStorageOffset);
TILING_DATA_FIELD_DEF(int64_t, qgStorageOffset);
TILING_DATA_FIELD_DEF(int64_t, kgStorageOffset);
TILING_DATA_FIELD_DEF(int64_t, vNewStorageOffset);
TILING_DATA_FIELD_DEF(int64_t, hStorageOffset);
TILING_DATA_FIELD_DEF(int64_t, qgScaledOffset);
TILING_DATA_FIELD_DEF(int64_t, prepareScratchOffset);
TILING_DATA_FIELD_DEF(int64_t, fwdHProductOffset);
TILING_DATA_FIELD_DEF(int64_t, fwdHUpdateOffset);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ChunkKdaFwd, ChunkKdaFwdTilingData)
struct ChunkKdaFwdCompileInfo {};
} // namespace optiling
