/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file na3d_varlen_tiling_data.h
 * \brief Na3dVarlen TilingData（host / kernel 共用的 POD 布局）
 *
 * Tiling data structure for Na3dVarlen kernel.
 *
 * This header is shared between the host-side tiling implementation and the
 * device-side kernel. It must NOT include kernel_operator.h or any other
 * AscendC device-only header.
 *
 * The host writes this struct through a byte-identical POD copy
 * (``Na3dVarlenTilingData`` declared here, included by the tiling .cpp) into
 * ``GetRawTilingData()``; the kernel reads it by pointer-casting ``tiling_gm``.
 * The macro-declared class in the tiling .cpp only exists to tell the runtime
 * how many bytes to reserve, so its field order/type must mirror this struct.
 */

#ifndef NA3D_VARLEN_TILING_DATA_H
#define NA3D_VARLEN_TILING_DATA_H

#include <cstdint>

// Bound on the number of packed samples the host tiling will encode into
// TilingData (4 int32 arrays of this length). Sample counts above this are
// rejected by the tiling (non-zero status -> binding-layer RuntimeError,
// fail-loud; there is no silent fallback).
constexpr int32_t NA3D_VARLEN_MAX_SAMPLES = 64;

// Head-dim / neighbor caps shared with the non-packed na3d kernel.
//
// Neighbor cap: the tiling validates each per-axis kernel value and their
// product against this bound.  1024 covers a causal (4, 4, 4) window, which
// resolves to (5, 9, 9) = 405 neighbors, and a symmetric (5, 5, 5) window on a
// [6, 40, 40] stage-0 grid, which resolves to (6, 11, 11) = 726 neighbors.
// The previous 512 rejected that benchmark case on the host (561002 ->
// binding-layer RuntimeError, fail-loud; no silent fallback).
constexpr int32_t NA3D_VARLEN_MAX_DIM = 256;
constexpr int32_t NA3D_VARLEN_MAX_NEIGHBORS = 1024;

// The kernel launches as MIX_AIC_1_2 (fused cube+vector path only).
// One AscendC::tiling::TCubeTiling is 200 bytes = 50 int32 words.
constexpr int32_t NA3D_VARLEN_CUBE_TILING_WORDS = 50;

struct Na3dVarlenTilingData {
    // ---- tiling fields (order is part of the ABI with the device POD) ----
    int32_t numSamples;
    int32_t numTokens;
    int32_t numHeads;
    int32_t headDim;
    int32_t kernelT;
    int32_t kernelH;
    int32_t kernelW;
    int32_t causalT;
    int32_t causalH;
    int32_t causalW;
    int32_t sampleT[NA3D_VARLEN_MAX_SAMPLES];
    int32_t sampleH[NA3D_VARLEN_MAX_SAMPLES];
    int32_t sampleW[NA3D_VARLEN_MAX_SAMPLES];
    int32_t sampleStart[NA3D_VARLEN_MAX_SAMPLES];
    float scale;

    // ---- fused CV path fields (appended; mirror the device header) ----
    int32_t cvNumGroups;
    int32_t cvChunk;
    int32_t cvKpad;
    int32_t cvReqBatch;
    int32_t cvT1[NA3D_VARLEN_CUBE_TILING_WORDS];
    int32_t cvT2[NA3D_VARLEN_CUBE_TILING_WORDS];

    // ---- union-window CV fields (mirror the device header) ----
    // cvG selects the union-window path (cvG > 1) versus the per-row path
    // (cvG <= 1). The union-window path replaces the per-row neighbour window
    // by one union box per G consecutive w tokens, so one matmul request
    // serves heads * G rows with M = G.
    int32_t cvG;            // w-group size (tokens per union window)
    int32_t cvN;            // mm1/mm2 N = align16(ctMax * chMax * cw)
    int32_t cvN64;          // mask/compare element count = align64(cvN)
    int32_t cvCw;           // union w extent = G + kwEffMax - 1
    int32_t cvCtMax;        // union t extent = min(kernelT, max sample T)
    int32_t cvChMax;        // union h extent = min(kernelH, max sample H)
    int32_t cvMaskRowBytes; // bit-mask row stride = align32(cvN64 / 8) bytes
    int32_t cvReserved;     // reserved (keeps the appended block even)
};

// Compile-time lock on the host/device byte contract. The device kernel reads
// tiling_gm by pointer-casting this struct; a field reorder / type change on
// either side would silently mis-decode the tiling. `op_kernel/na3d_varlen.h`
// carries the mirror-image asserts.
static_assert(sizeof(Na3dVarlenTilingData) == 1516,
              "Na3dVarlenTilingData size changed: host/device tiling contract broken");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, numHeads) == 8, "numHeads offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, headDim) == 12, "headDim offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, kernelT) == 16, "kernelT offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, causalT) == 28, "causalT offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, sampleT) == 40, "sampleT offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, sampleH) == 296, "sampleH offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, sampleW) == 552, "sampleW offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, sampleStart) == 808, "sampleStart offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, scale) == 1064, "scale offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, cvT1) == 1084, "cvT1 offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, cvT2) == 1284, "cvT2 offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, cvG) == 1484, "cvG offset changed");
static_assert(__builtin_offsetof(Na3dVarlenTilingData, cvMaskRowBytes) == 1508, "cvMaskRowBytes offset changed");

#endif // NA3D_VARLEN_TILING_DATA_H
