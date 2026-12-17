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
 * \file na3d_varlen_tiling.cpp
 * \brief Na3dVarlen tiling：填写 TilingData 并设置 blockDim（算子形态见下方说明）
 *
 * C++ tiling implementation for Na3dVarlen (packed variable-length 3D
 * Neighborhood Attention forward).
 *
 * Fills TilingData based on the packed token count, the per-sample grid
 * extents (attribute ``sample_shapes``) and the shared window / causal / scale
 * attributes, then sets blockDim (number of AI cores) for the Ascend C kernel.
 *
 * Field order must match the device-side ``struct Na3dVarlenTilingData`` in
 * ``op_kernel/na3d_varlen_tiling_data.h`` (which the kernel header
 * includes), because the kernel reads ``tiling_gm`` by pointer cast.
 *
 * The per-sample extents are *not* rejected when ``k`` exceeds them: the
 * kernel degrades each axis to the effective kernel
 * ``k_eff = min(k_axis, L_axis)`` (full-sample window). See the module note in
 * ``op_kernel/na3d_varlen.cpp``.
 */

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "tiling/tiling_api.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../op_kernel/na3d_varlen_tiling_data.h"

namespace optiling {

// 校验失败统一出口：记一条错误日志并返回失败状态（不直写 stderr）。
#define NA3D_VARLEN_HOST_FAIL(tag) \
    do { \
        OP_LOGE("Na3dVarlen", "tiling rejected: %s (line %d)", (tag), __LINE__); \
        return ge::GRAPH_FAILED; \
    } while (0)

// Tiling data definition for the TBE toolchain registration. The macro class
// only informs the runtime of the tiling struct size; the actual bytes are
// written through the byte-identical POD ``Na3dVarlenTilingData`` (shared header).
BEGIN_TILING_DATA_DEF(Na3dVarlenTilingDataDef)
TILING_DATA_FIELD_DEF(int32_t, numSamples);
TILING_DATA_FIELD_DEF(int32_t, numTokens);
TILING_DATA_FIELD_DEF(int32_t, numHeads);
TILING_DATA_FIELD_DEF(int32_t, headDim);
TILING_DATA_FIELD_DEF(int32_t, kernelT);
TILING_DATA_FIELD_DEF(int32_t, kernelH);
TILING_DATA_FIELD_DEF(int32_t, kernelW);
TILING_DATA_FIELD_DEF(int32_t, causalT);
TILING_DATA_FIELD_DEF(int32_t, causalH);
TILING_DATA_FIELD_DEF(int32_t, causalW);
TILING_DATA_FIELD_DEF_ARR(int32_t, NA3D_VARLEN_MAX_SAMPLES, sampleT);
TILING_DATA_FIELD_DEF_ARR(int32_t, NA3D_VARLEN_MAX_SAMPLES, sampleH);
TILING_DATA_FIELD_DEF_ARR(int32_t, NA3D_VARLEN_MAX_SAMPLES, sampleW);
TILING_DATA_FIELD_DEF_ARR(int32_t, NA3D_VARLEN_MAX_SAMPLES, sampleStart);
TILING_DATA_FIELD_DEF(float, scale);
// Fused CV path fields (appended; mirror the device-side struct).
TILING_DATA_FIELD_DEF(int32_t, cvNumGroups);
TILING_DATA_FIELD_DEF(int32_t, cvChunk);
TILING_DATA_FIELD_DEF(int32_t, cvKpad);
TILING_DATA_FIELD_DEF(int32_t, cvReqBatch);
TILING_DATA_FIELD_DEF_ARR(int32_t, NA3D_VARLEN_CUBE_TILING_WORDS, cvT1);
TILING_DATA_FIELD_DEF_ARR(int32_t, NA3D_VARLEN_CUBE_TILING_WORDS, cvT2);
// union-window-window fields (appended; mirror the POD struct).
TILING_DATA_FIELD_DEF(int32_t, cvG);
TILING_DATA_FIELD_DEF(int32_t, cvN);
TILING_DATA_FIELD_DEF(int32_t, cvN64);
TILING_DATA_FIELD_DEF(int32_t, cvCw);
TILING_DATA_FIELD_DEF(int32_t, cvCtMax);
TILING_DATA_FIELD_DEF(int32_t, cvChMax);
TILING_DATA_FIELD_DEF(int32_t, cvMaskRowBytes);
TILING_DATA_FIELD_DEF(int32_t, cvReserved);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(Na3dVarlen, Na3dVarlenTilingDataDef)

} // namespace optiling

namespace {

using namespace gert;

// Must stay in sync with the device-side limits in
// op_kernel/na3d_varlen_tiling_data.h.
constexpr int32_t kMaxSamples = NA3D_VARLEN_MAX_SAMPLES;
constexpr int32_t kMaxHeadDim = NA3D_VARLEN_MAX_DIM;
constexpr int32_t kMaxNeighbors = NA3D_VARLEN_MAX_NEIGHBORS;
// Must stay in sync with op_kernel/na3d_varlen.cpp: element capacity of
// one vectorized compare piece (kCmpCapElems) and the per-request row cap
// (kMaxReqRows) that sizes the q-staging scratch.
constexpr int32_t kCvCmpCapElems = 960;
// Union-window path compare cap: the gate/ack pieces are `kCvCmpCapElems`-sized
// in the per-row path, but the union-window path pays one vector call per piece
// (most of those calls are gate/ack verification), so the pieces are 4x larger
// there. The kernel reads this from TilingData::cvReserved (a reserved slot kept
// for exactly this purpose) and the union-window UB gate below sizes redBuf2
// from it.
constexpr int32_t kUnionWindowCmpCapElems = 3840;
constexpr int32_t kCvMaxReqRows = 32;
// Upper bound on the core count. The kernel walks work items with a strided
// int32 loop, so the host rejects any shape whose totalWork + kMaxBlockDim
// exceeds INT32_MAX.
constexpr int32_t kMaxBlockDim = 24;

// Fused CV path workspace geometry, byte offsets relative to the KFC reserved
// base (the kernel receives GetUserWorkspace(...) = base + 16MB as its
// workspace). Mirrors the non-packed na3d layout; the device side recomputes
// the same geometry from the tiling fields. Every slice is sized by one chunk
// (cvChunk rows), not by the per-group row count: the kernel row walk reuses
// the same chunk-sized slots with chunk-relative addressing.
//   [16MB)                     KFC reserved system region
//   S     G * chunk * kpad * 4                  (fp32 scores)
//   P     G * chunk * kpad * elemSize           (post-vector activations)
//   OUTB  G * chunk * Dim  * elemSize           (mm2 C buffer)
//   KT    G * chunk * kpad * Dim * elemSize     (gathered K tiles)
//   VT    G * chunk * kpad * Dim * elemSize     (gathered V tiles)

// KFC（cube 侧 matmul client）占用的系统保留区，位于用户区之前。
constexpr size_t kKfcReservedBytes = 16UL * 1024UL * 1024UL;

ge::graphStatus TilingFuncNa3dVarlen(TilingContext* context)
{
    // 1. Validate the packed token / head / dim shape. All three inputs must
    //    share the same [N_total, Heads, Dim] shape; extents are read as int64
    //    and validated before any narrowing (an extent like 2^32+4 must not
    //    alias to 4 and pass every later check).
    const auto* qShape = context->GetInputShape(0);
    if (qShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& qDims = qShape->GetStorageShape();
    if (qDims.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t N64 = qDims.GetDim(0);
    const int64_t Heads64 = qDims.GetDim(1);
    const int64_t Dim64 = qDims.GetDim(2);
    for (int32_t i = 1; i <= 2; ++i) {
        const auto* s = context->GetInputShape(i);
        if (s == nullptr || s->GetStorageShape() != qDims) {
            return ge::GRAPH_FAILED;
        }
    }
    if (N64 <= 0 || Heads64 <= 0 || Dim64 <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (N64 > INT32_MAX || Heads64 > INT32_MAX || Dim64 > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    if (Dim64 > kMaxHeadDim) {
        return ge::GRAPH_FAILED;
    }

    // 2. Attributes: 0 sample_shapes, 1 kernel_size, 2 is_causal, 3 scale.
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // sample_shapes: flattened 3*S int64 entries, S in [1, kMaxSamples].
    const auto* shapesAttr = attrs->GetListInt(0);
    if (shapesAttr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t shapesSize = static_cast<int64_t>(shapesAttr->GetSize());
    if (shapesSize <= 0 || (shapesSize % 3) != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t S64 = shapesSize / 3;
    if (S64 < 1 || S64 > kMaxSamples) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* shapesData = shapesAttr->GetData();

    // Per-sample grids plus the packed token count must agree exactly; each
    // per-sample product is short-circuited so no int64 intermediate overflows.
    int64_t tokenSum = 0;
    for (int64_t s = 0; s < S64; ++s) {
        const int64_t t = shapesData[s * 3 + 0];
        const int64_t h = shapesData[s * 3 + 1];
        const int64_t w = shapesData[s * 3 + 2];
        if (t <= 0 || h <= 0 || w <= 0) {
            return ge::GRAPH_FAILED;
        }
        if (t > INT32_MAX || h > INT32_MAX || w > INT32_MAX) {
            return ge::GRAPH_FAILED;
        }
        const int64_t th = t * h;
        if (th > INT32_MAX) {
            return ge::GRAPH_FAILED;
        }
        const int64_t thw = th * w;
        if (thw > INT32_MAX) {
            return ge::GRAPH_FAILED;
        }
        tokenSum += thw;
        if (tokenSum > INT32_MAX) {
            return ge::GRAPH_FAILED;
        }
    }
    if (tokenSum != N64) {
        return ge::GRAPH_FAILED;
    }

    // kernel_size (attr 1): raw int64 checked before narrowing; the effective
    // per-sample kernel is min(k, L) at runtime so k > per-sample extent is
    // legal, but the shared product must stay within the kernel's fixed
    // neighbor arrays.
    int64_t kt64 = 3, kh64 = 3, kw64 = 3;
    const auto* ks = attrs->GetListInt(1);
    if (ks != nullptr) {
        if (ks->GetSize() != 3) {
            return ge::GRAPH_FAILED;
        }
        kt64 = ks->GetData()[0];
        kh64 = ks->GetData()[1];
        kw64 = ks->GetData()[2];
    }
    if (kt64 < 1 || kh64 < 1 || kw64 < 1) {
        return ge::GRAPH_FAILED;
    }
    if (kt64 > kMaxNeighbors || kh64 > kMaxNeighbors || kw64 > kMaxNeighbors || kt64 * kh64 * kw64 > kMaxNeighbors) {
        return ge::GRAPH_FAILED;
    }

    // is_causal (attr 2).
    int32_t causalT = 0, causalH = 0, causalW = 0;
    const auto* causal = attrs->GetAttrPointer<gert::TypedContinuousVector<bool>>(2);
    if (causal != nullptr) {
        if (causal->GetSize() != 3) {
            return ge::GRAPH_FAILED;
        }
        causalT = causal->GetData()[0] ? 1 : 0;
        causalH = causal->GetData()[1] ? 1 : 0;
        causalW = causal->GetData()[2] ? 1 : 0;
    }

    // scale (attr 3)：未设置或 <= 0 时使用默认值 Dim ** -0.5，只有正值被采纳。
    // 负值按未设置处理：否则会把注意力分数的排序反转，而调用方通常以为自己在
    // "用默认缩放"。
    float scale = 1.0f / std::sqrt(static_cast<float>(Dim64));
    const auto* s = attrs->GetFloat(3);
    if (s != nullptr && *s > 0.0f) {
        scale = *s;
    }

    // 3. int32 overflow guards: the kernel addresses GM with int32 offsets.
    const int64_t nh64 = N64 * Heads64;
    if (nh64 > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numel64 = nh64 * Dim64;
    if (numel64 > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    const int64_t totalWork64 = nh64;
    if (totalWork64 + kMaxBlockDim > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }

    // 3b. Fused CV path configuration. Shapes rejected by the safety gates
    // below (head-slice alignment, output-store shape class, UB budget) are
    // rejected with a hard failure.
    const auto envInt = [](const char* name, int32_t dflt) -> int32_t {
        const char* v = std::getenv(name);
        return (v != nullptr) ? static_cast<int32_t>(std::atol(v)) : dflt;
    };

    // CV path is the only path now (scalar path removed).
    const int32_t union_window_cap = envInt("NA3D_VARLEN_CV_CAP", kUnionWindowCmpCapElems);
    int32_t cvNumGroups = 2;
    int32_t cvChunk = 64;
    int32_t cvKpad = 0;
    int32_t cvReqBatch = 0;
    // union-window-window fields: cvG > 1 selects the union-window path; 0 keeps
    // the per-row CV path.
    int32_t cvG = 0;
    int32_t cvN = 0;
    int32_t cvN64 = 0;
    int32_t cvCw = 0;
    int32_t cvCtMax = 0;
    int32_t cvChMax = 0;
    int32_t cvMaskRowBytes = 0;
    // Query block shape: the group is a Qh x Qw block of query tokens, so
    // cvG = Qh*Qw (= matmul M) and the block shape travels in cvReserved
    // bits 20-23 (Qh) / 24-27 (Qw) to keep the 1520B ABI untouched.
    int32_t cvQh = 1;
    int32_t cvQw = 1;
    int32_t cvSChunk16 = 0;    // softmax rows per chunk: 16 when UB admits it
    int32_t cvStageDepth2 = 0; // explicit two-block gather pipeline admission
    int32_t cvValCache = 0;    // mask value-row cache tier (bit 28)
    int32_t cvUbSplit = 0;     // split q / copy-out staging tier (bit 29)
    int32_t cvHeadSplit = 0;   // the two AIVs of a block split the heads (bit 30)
    int elemBytes = 4;
    // The per-row and union-window paths have independent UB budgets; defer the
    // per-row rejection so the union-window path can still admit wide-window
    // shapes.
    bool per_row_feasible = true; // tracks per-row path UB feasibility
    AscendC::tiling::TCubeTiling tc1{};
    AscendC::tiling::TCubeTiling tc2{};
    {
        const auto* desc = context->GetInputDesc(0);
        if (desc == nullptr) {
            NA3D_VARLEN_HOST_FAIL("cv-desc");
        }
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        matmul_tiling::DataType mmDt;
        switch (desc->GetDataType()) {
            case ge::DT_FLOAT16:
                mmDt = matmul_tiling::DataType::DT_FLOAT16;
                elemBytes = 2;
                break;
            case ge::DT_BF16:
                mmDt = matmul_tiling::DataType::DT_BFLOAT16;
                elemBytes = 2;
                break;
            case ge::DT_FLOAT:
                mmDt = matmul_tiling::DataType::DT_FLOAT;
                elemBytes = 4;
                break;
            default:
                NA3D_VARLEN_HOST_FAIL("cv-dtype");
        }

        // One head slice is one (row, slot) element of the K/V tiles, and the
        // gather moves it with strided DMA legs that step through the UB side
        // in 32B datablocks. headDim * elemBytes must therefore fill a whole
        // number of datablocks; narrower heads (e.g. headDim=1) would make
        // the slot offsets sub-datablock and corrupt the tile layout.
        if ((Dim64 * static_cast<int64_t>(elemBytes)) % 32 != 0) {
            NA3D_VARLEN_HOST_FAIL("cv: headDim * elemBytes is not a 32B multiple");
        }

        // Output-store safety gate. On this platform the host can later read
        // output rows stale unless every copy-out pass stores exactly one
        // 512B cache line and no two groups ever write the same line
        // (measured: concurrent multi-group stores to one line corrupted
        // rows; single-group runs that serialize all stores were always
        // exact). The kernel enforces both rules via the token-block row
        // assignment (na3dcvv::CvRowOf) plus the per-line copy-out passes
        // (kCoBatch rows per pass, and that batch divides Heads). Three
        // admitted shape classes (see cvShapeOk below): the 512B token class
        // (heads=4, 128B rows -> exactly one line per token), the 2048B
        // coarse class, and the 4096B decoder-stage2 class; other token
        // widths are rejected by this gate.
        // The 2048B token class (heads=8, 256B rows, four lines per token)
        // re-joined the CV path once the cross-slice cache-line corruption was
        // fixed with guard bands between the workspace slices (root cause and
        // forensics in the operator README); the coarse stress now passes with
        // zero bad rows.
        // The 4096B class (heads=16, 256B rows, eight lines per token) is the
        // widest class the CV path admits. Its grids resolve to union-window
        // rungs; the per-row CV path is not trusted for H16 (small non-causal
        // grids that fall off the rung ladder return a NaN sentinel), so the
        // partial ladder below tries G=4/G=2 before falling back to per-row
        // CV. The copy-out still stores one 512B line per pass and groups are
        // token-aligned, so the same "one pass per line, no two groups share a
        // line" invariant holds. Validated on 910B2C against the fp32
        // attention-core reference (bf16 I/O, matched_ratio 1.0,
        // max_abs <= 3.125e-2). The bf16 torch reference is a lower-precision
        // comparator and is not used as this class's gate.
        const int64_t rowBytes = Dim64 * static_cast<int64_t>(elemBytes);
        // The copy-out stores one 512B line per pass and batches by
        // (Heads / rowBytes) rows, so a token is covered by whole passes only
        // when the row count per 512B line divides the head count. The
        // admitted classes keep that invariant: H4/D64 (4 rows/line, 4|4),
        // H8/D128 and H16/D128 (2 rows/line, 2|8 and 2|16).
        const bool cvShapeOk = (Heads64 == 4 && rowBytes == 128) || (Heads64 == 8 && rowBytes == 256) ||
                               (Heads64 == 16 && rowBytes == 256);
        if (!cvShapeOk) {
            NA3D_VARLEN_HOST_FAIL("cv: shape class outside admitted CV classes (H4/D64, H8/D128, H16/D128)");
        }

        // The CV path parallelises by posting one matmul request stream per
        // group, so default to one group per cube core (bounded by the same
        // 24 the kernel's diagnostic pool and block dim support).
        int32_t defaultGroups = static_cast<int32_t>(ascendcPlatform.GetCoreNumAic());
        if (defaultGroups < 1) {
            defaultGroups = 1;
        }
        if (defaultGroups > 24) {
            defaultGroups = 24;
        }
        cvNumGroups = envInt("NA3D_VARLEN_CV_GROUPS", defaultGroups);
        // Chunk 4 (one token per group per iteration) is the measured-correct
        // default: on this platform multi-chunk output bursts leave rows that
        // the host later reads stale (see the copy-out comment in the kernel),
        // and a small chunk keeps that window short. The default was later
        // raised to 16: a larger chunk halves the per-request fixed KFC round
        // trips, which wins once the staging room allows it. Larger chunks
        // stay available as an env override.
        cvChunk = envInt("NA3D_VARLEN_CV_CHUNK", 32);
        cvKpad = envInt("NA3D_VARLEN_CV_KPAD", 0);
        cvReqBatch = envInt("NA3D_VARLEN_CV_REQBATCH", 0);
        if (cvNumGroups < 1 || cvNumGroups > 24) {
            NA3D_VARLEN_HOST_FAIL("cv-groups");
        }
        if (cvChunk < 1 || cvChunk > 4096) {
            NA3D_VARLEN_HOST_FAIL("cv-chunk");
        }
        // The copy-out stores whole tokens (Heads rows) as one block, so the
        // chunk must be a multiple of Heads (see na3dcvv::CvRowOf in the
        // kernel); round down to keep the block structure aligned.
        if (Heads64 > 1 && cvChunk % static_cast<int32_t>(Heads64) != 0) {
            const int32_t heads32 = static_cast<int32_t>(Heads64);
            cvChunk = (cvChunk / heads32) * heads32;
            if (cvChunk < heads32) {
                // Raise to Heads without escaping the validated 1..4096
                // bound. The CV-admitted shapes have Heads=4, 8, or 16, so
                // the multiple-of-Heads structure is preserved whenever the
                // CV path actually runs (this raise is also what lifts the
                // coarse class chunk from the default 4 up to 8).
                cvChunk = std::min(heads32, 4096);
            }
        }
        if (cvReqBatch < 0 || cvReqBatch > 4096) {
            NA3D_VARLEN_HOST_FAIL("cv-reqbatch");
        }
        // The kernel stages at most kCvMaxReqRows rows per request (UB budget
        // for the K/V tile queues), so a larger hint would be clamped there
        // anyway; clamp it here as well so the tiling matches the kernel.
        if (cvReqBatch > kCvMaxReqRows) {
            cvReqBatch = kCvMaxReqRows;
        }
        // Every row's neighbour slot count is bounded by kt*kh*kw (the
        // effective kernel only shrinks a window); pad it to the cube N
        // alignment. kpad is the N of mm1 and the K of mm2.
        const int64_t neighbors = kt64 * kh64 * kw64;
        if (cvKpad == 0) {
            cvKpad = static_cast<int32_t>(((neighbors + 15) / 16) * 16);
        }
        if (cvKpad < neighbors) {
            NA3D_VARLEN_HOST_FAIL("cv-kpad");
        }
        // UB feasibility of the K/V staging (mirrors the ubCap computation in
        // op_kernel/na3d_varlen.cpp): one request row costs
        // kpad * Dim * elemBytes in each of the two staging queues, the
        // outQue block costs max(stageRows * kpad, Dim) * elemBytes (the
        // kernel's actual outQue also holds the output-ack read-back pass,
        // kCoBatch * Dim <= 256 elements = 512B, covered by the UB headroom)
        // and this gate counts its worst-case 8 rows (the kernel stages at
        // most 8), plus the softmax scratch (2 * kpad + 256) * 4B. The old
        // hard cap of
        // 256 came from the fixed 8-row staging budget with fp16 Dim=64; it
        // rejected the production window (5, 9, 9) -> kpad 416 even
        // though 416 fits (one staged row: ~2 x 53KB). Shapes that genuinely
        // do not fit are rejected (
        // is the CV path's equivalent fallback) instead of failing the whole
        // call.
        {
            const uint64_t stageRowBytes =
                static_cast<uint64_t>(cvKpad) * static_cast<uint64_t>(Dim64) * static_cast<uint64_t>(elemBytes);
            // v2/v3 fixed UB scratch (mirrors the kernel's redBuf / qStageBuf
            // sizing): the vectorized compare scratch (2 * kCvCmpCapElems fp32
            // + a 64-float reduce output + a 1024-float reduce work tail), the
            // softmax scratch ((2*kpad + 1024 + kCvMaxReqRows) fp32; the
            // trailing kCvMaxReqRows floats hold the per-row maxes of the
            // per-row softmax) and the q-staging block
            // (2 * kCvMaxReqRows * Dim elements). kCvCmpCapElems is a UB-budget
            // knob (1024 keeps stage1 inside the budget).
            const uint64_t cmpBytes = (2ULL * kCvCmpCapElems + 64ULL + 1024ULL) * 4ULL;
            const uint64_t softmaxBytes =
                (2ULL * static_cast<uint64_t>(cvKpad) + 1024ULL + static_cast<uint64_t>(kCvMaxReqRows)) * 4ULL;
            const uint64_t qStageBytes =
                2ULL * kCvMaxReqRows * static_cast<uint64_t>(Dim64) * static_cast<uint64_t>(elemBytes);
            // The outQue block is sized by one staged sub-batch row (not the
            // fixed request cap) and is a separate allocation; the two K/V
            // queues plus this side scratch are the per-row path UB footprint.
            // Mirrors the kernel: the outQue block stages a whole request of P
            // rows (n <= min(cvChunk, kCvMaxReqRows)), not a single row.
            uint64_t pReqRows = static_cast<uint64_t>(cvChunk);
            if (pReqRows > static_cast<uint64_t>(kCvMaxReqRows)) {
                pReqRows = static_cast<uint64_t>(kCvMaxReqRows);
            }
            if (cvReqBatch > 0 && static_cast<uint64_t>(cvReqBatch) < pReqRows) {
                pReqRows = static_cast<uint64_t>(cvReqBatch);
            }
            const uint64_t outQueBytes = pReqRows * static_cast<uint64_t>(cvKpad) * static_cast<uint64_t>(elemBytes);
            const uint64_t cvSideBytes =
                outQueBytes + (cmpBytes > softmaxBytes ? cmpBytes : softmaxBytes) + qStageBytes;
            const uint64_t cvRowCost = 2ULL * stageRowBytes;
            if (cvRowCost + cvSideBytes > 160ULL * 1024ULL) {
                per_row_feasible = false;
            }
        }

        // Adjacent groups' S slices share 512B cache lines at their
        // boundaries (group g's S tail abuts group g+1's S head). The gates
        // and sentinels protecting the slices assume every group's S region
        // spans a whole number of cache lines; the measured shapes satisfy
        // this (fine: 4 x 416 x 4B = 13 lines; coarse: chunk=8 with a
        // 16-aligned kpad gives 32 x kpad B, always a multiple of 512).
        // Shapes that do not are rejected.
        const int64_t sPerGroupBytes = (int64_t)cvChunk * (int64_t)cvKpad * 4;
        if ((sPerGroupBytes % 512) != 0) {
            per_row_feasible = false;
        }

        // ---- union-window-window configuration ----
        // One matmul request per G consecutive w tokens of one (sample, t, h)
        // row unit: the union box of the G per-token windows is
        //   t' in [0, ct)  with ct = min(kt_eff, ...) window of t
        //   h' in [0, ch)  with ch = the h window of h
        //   w' in [0, cw)  with cw = G + kw_eff - 1
        // and N = align16(ctMax * chMax * cw) slots laid out (t', h', w').
        // The G ladder groups G consecutive w tokens of one (t, h) row.
        // Whole groups are preferred; when no ladder entry divides every
        // sample W, a bounded partial-group tail is allowed (the device masks
        // missing query rows and copies out only valid tokens). Shapes that
        // admit neither per-row nor union-window are rejected.
        {
            // Candidate rungs, largest first, as (Qh, Qw) query-block shapes.
            // Qh>1 blocks Qh consecutive h rows into one request (the halo cost
            // per query drops from kh_eff to (Qh+kh_eff-1)/Qh); Qw blocks the w
            // axis. M = Qh*Qw stays the matmul M. NA3D_VARLEN_CV_G > 1 pins a
            // single 1-D rung (1 keeps the per-row path);
            // NA3D_VARLEN_CV_QH / NA3D_VARLEN_CV_QW override the block shape of
            // the scanned rung (diagnostic only: the delivered default must be
            // the rung table).
            // Rung ladder: (Qh, Qw) query blocks. M = Qh*Qw, so the ladder is
            // 32 -> 16 -> 16 -> 10 -> 8 -> 5 -> 2 rows; the top rung blocks 4 h
            // rows per query, the fallbacks keep the historical 1-D rungs for
            // samples whose H is not a multiple of Qh.
            // The square (4,4) rung sits after the two w-8 rungs: for a batch
            // whose W is a multiple of 4 but not of 8 (the stage-1 W=60 family)
            // it is the cheapest admissible block, because the union box
            // ctMax*(Qh+kh-1)*(Qw+kw-1) is minimised at Qh ~ Qw for a fixed
            // M = Qh*Qw and its align16 N (720 -> N64 768) is cheaper per query
            // than the (2,5) fallback (N 650 -> N64 704 at M=10: 70.4 slots per
            // query vs 48.0).
            // The (2,4) rung (M=8) sits after (2,5) and closes the hole that
            // used to drop the stage-2 W=52 / H=30 family to the (1,2) rung
            // (M=2): W=52 is a multiple of 4 but not of 8 and H=30 is even but
            // not a multiple of 4, so every rung above it is inadmissible and
            // the family ran at M=2. M=2 is the worst possible M here because
            // the fixpipe C-store is priced per 16x16 fractal: a 2-row block
            // still writes the full 16-row fractal band, so most of the S
            // traffic is padding. On a store-bound grid the same binary with
            // the block shape pinned to M=4 ran nearly twice as fast as M=2,
            // because Qh=2 also halves the h halo and the N per query.
            // Two entries were added once the UB-split tier (cvReserved
            // bit 29) freed the two head-scaled blocks (q staging, copy-out
            // staging: heads*M*dim each, which is what had pinned M at 8):
            //   (3,4) M=12 - exact for W%4==0 / H%3==0 shapes. It sits after
            //                (2,5) and before (2,4) so no shape that already had
            //                a measured rung above it changes tier; the
            //                stage-2 W%4 / H%3 family takes this rung and drops
            //                well below the M=8 fallback.
            //   (2,8) M=16 - the largest block whose M still fits one 16-row
            //                fixpipe fractal; reachable through the existing
            //                ladder positions, kept for shapes it newly fits.
            // Block count for large head-split stage-2 calls (use site: next to cvHeadSplit).
            // Every AIV of that rung holds a 3.75 MiB K/V operand tile while its group is in
            // flight; with all 24 blocks that is ~180 MiB of the 192 MiB L2, so the cube's read of
            // what the AIV has just written mostly misses L2 (profiling shows the AIC read miss
            // rate roughly halving once the block count is capped). Capping blocks pays off on
            // large packed calls and costs some latency on small ones, hence the token gate below.
            constexpr int64_t kBlockCapMinTokens = 40000;
            constexpr int32_t kBlockCapCount = 16;
            // In-flight K/V operand bytes (K and V tiles of every AIV) above which L2 starts
            // to thrash for the heads==8 rungs; see the use site below.
            constexpr int64_t kL2FootprintBytes = 130LL * 1024 * 1024;
            constexpr int32_t kL2BlockCapCount = 20;
            const int32_t kRungQh[8] = {4, 2, 4, 2, 2, 1, 1, 3};
            const int32_t kRungQw[8] = {8, 8, 4, 5, 4, 5, 2, 4};
            const int32_t gEnv = envInt("NA3D_VARLEN_CV_G", 0);
            const int32_t qhEnv = envInt("NA3D_VARLEN_CV_QH", 0);
            const int32_t qwEnv = envInt("NA3D_VARLEN_CV_QW", 0);
            int64_t maxT = 0, maxH = 0, maxW = 0;
            for (int64_t si = 0; si < S64; ++si) {
                maxT = std::max(maxT, shapesData[si * 3 + 0]);
                maxH = std::max(maxH, shapesData[si * 3 + 1]);
                maxW = std::max(maxW, shapesData[si * 3 + 2]);
            }
            const int32_t ctMax = static_cast<int32_t>(std::min<int64_t>(kt64, maxT));
            const int32_t chMax = static_cast<int32_t>(std::min<int64_t>(kh64, maxH));
            const int32_t kwEffMax = static_cast<int32_t>(std::min<int64_t>(kw64, maxW));
            if (gEnv != 1) {
                const int32_t nRungs = 8;
                // Exact-rung batches first select the largest UB-admissible
                // exact rung; if none fits they retry the partial ladder
                // below. Batches without an exact rung start on the partial
                // ladder at G=5 and descend; the tail-ratio gate below bounds
                // the fraction of masked query rows so a mixed-W batch cannot
                // spend most of its work computing padding.
                bool hasExactRung = false;
                for (int32_t ri = 0; ri < nRungs; ++ri) {
                    bool allDiv = true;
                    for (int64_t si = 0; si < S64; ++si) {
                        if (shapesData[si * 3 + 2] % kRungQw[ri] != 0 || shapesData[si * 3 + 1] % kRungQh[ri] != 0) {
                            allDiv = false;
                            break;
                        }
                    }
                    if (allDiv) {
                        hasExactRung = true;
                        break;
                    }
                }
                const bool hasRemainder = !hasExactRung;
                // Partial-group path: start at G=5. Measured on mixed-W
                // stage-1, G=5 is the fastest stable rung (clearly ahead of
                // G=2); G=8 is rejected by the union-window UB gate for that shape.
                // After G=8, fall back to G=4 then G=2. Without those, an odd
                // non-causal W (G=5 is skipped for non-causal shapes) whose
                // G=8 union box overruns UB drops to the per-row CV path,
                // which is corrupted on small H16 grids (NaN sentinel). The
                // smaller union rungs keep such shapes on the validated
                // union-window kernel; shapes that no rung admits still fall
                // through to CV / fail-loud as before.
                // Exact-ladder order: unchanged for the six historical rungs,
                // with the new (2,4) M=8 rung inserted after (2,5) so no
                // shape that has an admissible rung above it changes tier.
                const int32_t kExactOrder[8] = {0, 1, 2, 3, 7, 4, 5, 6};
                // Partial-ladder order: byte-for-byte the previous behaviour
                // for mixed-W batches (which is what this ladder is tuned for);
                // the new (2,4) rung is only tried after every historical
                // partial rung, so those shapes keep their measured tiers.
                const int32_t kPartialOrder[8] = {3, 2, 1, 0, 5, 6, 7, 4};
                // T==1 小批量（stage2 的 anchor/image 单帧批）优先 M=8 的 (2,4) 档。
                // 实测（kernel 1x9x9，heads16 dim128）该档在单帧小批上明显更快，
                // 批越小收益越大（大 M 的 halo 摊薄摊不开）。
                // 含 t=5 的包（ctMax>1）保持原台阶：(2,4) 在那类上反而更慢，说明长 t
                // 下大 M 换来的 halo 摊薄仍然值。totalTokens<=25000 只覆盖实测区间，
                // 更大的 T==1 批不改变既有选择（避免未测外推）。
                const int32_t kExactOrderT1[8] = {0, 4, 1, 2, 3, 7, 5, 6};
                const int32_t kPartialOrderT1[8] = {4, 3, 2, 1, 0, 5, 6, 7};
                int64_t t1SmallTokens = 0;
                for (int64_t si = 0; si < S64; ++si) {
                    t1SmallTokens += shapesData[si * 3 + 0] * shapesData[si * 3 + 1] * shapesData[si * 3 + 2];
                }
                const bool t1Small = (ctMax == 1) && (t1SmallTokens <= 25000);
                // ctMax==2（stage1 的 T==1 图像，grid_t=2）实测 (2,8) M=16 最快且正确，
                // 但 W 常有 4 列尾巴，必须允许 partial 才能选中它。
                const bool t2Coarse = (ctMax == 2);
                const int32_t kExactOrderT2[8] = {1, 0, 3, 7, 4, 5, 6, 2};
                const int32_t kPartialOrderT2[8] = {1, 3, 0, 7, 4, 5, 6, 2};
                // stage2（Heads=16, dim=128）在 exact 轮里让 (4,4) 排在 (2,8) 之前：
                // 两档 M 都是 16，但 (4,4) 每 query 的窗口行数更少，gather 与 MMAD/S
                // 同向减少。实测 stage-2 打包场景该顺序更快且精度 PASS；stage1（Heads=8）
                // 方向相反，所以只对 Heads==16 生效。T==1 小批量（(2,4) 优先）与
                // ctMax==2 的顺序不变；H 不被 4 整除的包会被 hDiv 门自然挡回 (2,8)，
                // 无需特判，partial 顺序本来就是 (4,4) 在前。
                // env NA3D_VARLEN_RUNG_H16（默认 1）用于 A/B 与回滚。
                // stage-1 (Heads=8) video clips (ctMax>2) 的档位偏好按网格高度分界：
                // 矮网格走 (2,5)-first，高网格走 (4,4)-first，(2,8) 在这类网格上从未胜出；
                // 中间高度两档差距很小。判据用高度而不是宽度：同一形状把 W/H 互换后档次
                // 相同、逻辑流量相同，耗时却差很多，根因是布局带来的 L2 命中差异，不是
                // mm tiling。anchor(t=2)/image(t=1) 三种档位都是默认最好，所以规则只对
                // ctMax>2 生效。已知例外：极高的 T 下 (4,4) 反而更慢。
                // env NA3D_VARLEN_RUNG_S1 / NA3D_VARLEN_RUNG_S1H（默认 1）用于回滚。
                static const bool rungS1 = (envInt("NA3D_VARLEN_RUNG_S1", 1) != 0);
                static const bool rungS1H = (envInt("NA3D_VARLEN_RUNG_S1H", 1) != 0);
                const bool s1Clip = rungS1 && (Heads64 == 8) && (ctMax > 2) && !t1Small && !t2Coarse;
                const bool s1Narrow = s1Clip && (rungS1H ? (maxH >= 140) : (maxW <= 88));
                const int32_t kExactOrderS1N[8] = {2, 1, 3, 0, 7, 4, 5, 6};
                const int32_t kPartialOrderS1N[8] = {2, 3, 1, 0, 5, 6, 7, 4};
                const int32_t kExactOrderS1[8] = {3, 1, 2, 0, 7, 4, 5, 6};
                const int32_t kPartialOrderS1[8] = {3, 2, 1, 0, 5, 6, 7, 4};
                static const bool rungH16 = (envInt("NA3D_VARLEN_RUNG_H16", 1) != 0);
                const int32_t kExactOrderH16[8] = {0, 2, 1, 3, 7, 4, 5, 6};
                const bool h16Pref = rungH16 && (Heads64 == 16) && !t1Small && !t2Coarse;
                const int32_t* exactOrder =
                    t1Small ?
                        kExactOrderT1 :
                        (t2Coarse ? kExactOrderT2 :
                                    (h16Pref ? kExactOrderH16 :
                                               (s1Narrow ? kExactOrderS1N : (s1Clip ? kExactOrderS1 : kExactOrder))));
                const int32_t* partialOrder =
                    t1Small ? kPartialOrderT1 :
                              (t2Coarse ? kPartialOrderT2 :
                                          (s1Narrow ? kPartialOrderS1N : (s1Clip ? kPartialOrderS1 : kPartialOrder)));
                // Exact-rung batches try the exact ladder first. If no exact
                // rung fits, retry the partial ladder with the tail-ratio gate
                // so the batch stays on the validated union-window kernel
                // instead of failing the call. Stage2 H16 W=25/35 is the
                // motivating shape: the only exact rung G=5 needs 206336 B
                // (> 176 KiB) and G=4 overruns by 416 B, while G=2 partial
                // fits at 154688 B. Partial tail groups are already exercised
                // by mixed-W batches (the device masks the missing rows).
                const int32_t nPasses = hasExactRung ? 2 : 1;
                for (int32_t pass = 0; pass < nPasses; ++pass) {
                    const bool partialPass =
                        hasRemainder || (pass == 1) || t1Small ||
                        t2Coarse; // T==1 小批量直接从 partial 台阶起（(2,4) 的 W 尾巴由 1/8 门限守住）
                    const int32_t* rungOrder = partialPass ? partialOrder : exactOrder;
                    for (int32_t oi = 0; oi < nRungs; ++oi) {
                        const int32_t ri = rungOrder[oi];
                        // ctMax==2 时不选 (4,4)：**性能偏好，不是精度约束**。
                        // 历史：它曾是精度规避（该组合输出每个 4 宽块最后一列恒 0，matched 0.975）；
                        // 真因是 UB 预算口径少算了 stageDepth2 的第二块 t' buffer，已修正
                        // （`tBlockEff = tBlock * (depth2 ? 2 : 1)`，valCache/depth2 联合准入改用 192 KiB 物理上限）。
                        // 修正后强制 (4,4)+ctMax==2 复测 matched=1.000000，精度已无问题。
                        // 现在保留此跳过是因为 (4,4) 在该组合 UB 更高（160,640 vs 142,848），
                        // 会挤掉 stageDepth2/valCache，实测比 (2,8) 慢两成。
                        if (ri == 2 && ctMax == 2) {
                            continue;
                        }
                        // Query block shape of this rung: (Qh, Qw) with M = Qh*Qw. The
                        // env knobs are diagnostics only (they let one build exercise
                        // several rungs without touching the table).
                        int32_t qh = kRungQh[ri];
                        int32_t qw = kRungQw[ri];
                        if (qhEnv > 0) {
                            qh = qhEnv;
                        }
                        if (qwEnv > 0) {
                            qw = qwEnv;
                        }
                        if (qwEnv <= 0 && gEnv > 1) {
                            // Legacy single-knob pin: keep Qh=1 and put the whole group
                            // on the w axis.
                            qh = 1;
                            qw = gEnv;
                        }
                        const int32_t gLadder = qh * qw;
                        // G=5 has a measured correctness defect on the fully
                        // non-causal coarse shape (stage-1, Heads=8, Dim=128): whole
                        // token rows are written as NaN after large prior benchmark
                        // cases, while G=4 and G=2 are exact and stable on the same
                        // sequence. Skip G=5 there until the kernel race is closed;
                        // causal batches keep G=5 (including mixed-W stage-0/1).
                        if (causalT == 0 && causalH == 0 && causalW == 0 && gLadder == 5) {
                            continue;
                        }
                        // An h block of Qh rows needs every sample H divisible by Qh
                        // (no h remainder is ever materialised: the walk covers
                        // T*ceil(H/Qh) blocks and a short block would leave query rows
                        // outside the sample).
                        bool hDiv = true;
                        for (int64_t si = 0; si < S64; ++si) {
                            if (shapesData[si * 3 + 1] % qh != 0) {
                                hDiv = false;
                                break;
                            }
                        }
                        if (!hDiv) {
                            continue;
                        }
                        int64_t fullTokens = 0;
                        int64_t tailTokens = 0;
                        for (int64_t si = 0; si < S64; ++si) {
                            const int64_t w = shapesData[si * 3 + 2];
                            const int64_t rem = w % qw;
                            const int64_t rows = shapesData[si * 3 + 0] * shapesData[si * 3 + 1];
                            tailTokens += rem * rows;
                            fullTokens += (w - rem) * rows;
                        }
                        // Exact rungs skipped in the first pass (tail != 0) are
                        // retried by the partial pass; a fully exact rung that was
                        // already rejected in the exact pass is not retried.
                        if (pass == 1 && tailTokens == 0) {
                            continue;
                        }
                        // The split tier also makes the (2,8) M=16 block admissible
                        // for shapes that used to be rejected by UB, but it is only
                        // reached through the ladders above (exact pass requires W%8==0,
                        // the partial ladder only runs when no exact rung fits), so no
                        // measured tier moves on its own; the (3,4) M=12 entry serves
                        // the W%4 / H%3 shapes and beats both (2,8) (which loses
                        // stageDepth2) and the (2,4) M=8 fallback.
                        // 允许 (4,4)（ri==2）在**整除轮**带 w 尾块。
                        // 依据：h%4==0 且 w=30 时，若强制 (4,4) 则 nb/query 明显下降，
                        // 实测打包场景收益两成以上（多次取中位），精度 matched=1.000000。
                        // 尾块规模仍受下面 1/8 门限与 UB 门禁约束。
                        // env NA3D_VARLEN_RUNG_COST（默认 0）用于 A/B 与回滚。
                        static const bool rungCostA = (envInt("NA3D_VARLEN_RUNG_COST", 1) != 0);
                        // head-split (NA3D_VARLEN_HEAD_SPLIT, default on; bit 30 of
                        // cvReserved): for stage-2 (Heads=16) multi-frame shapes the
                        // (Qh,Qw)=(4,8) rung is admitted with every head-scaled UB term
                        // halved, because on the device the two AIVs of a block then
                        // compute the same query groups with 8 heads each. T==1 image
                        // packs keep the small-M preference, so they are excluded.
                        // NA3D_VARLEN_HEAD_SPLIT_QW selects which Qw of the (4,·) rung
                        // gets the split accounting (8 = the shipped configuration; 4 is
                        // the mechanism check at unchanged tiling).
                        static const bool headSplitEnv = (envInt("NA3D_VARLEN_HEAD_SPLIT", 1) != 0);
                        const int32_t headSplitQw = envInt("NA3D_VARLEN_HEAD_SPLIT_QW", 8);
                        const bool headSplitRung = headSplitEnv && (Heads64 == 16) && (ctMax > 1) && !t1Small &&
                                                   !t2Coarse && (qh == 4) && (qw == headSplitQw) &&
                                                   ((Heads64 % 2) == 0);
                        // the head-split (4,8) may also take a w tail in the exact
                        // pass (same 1/8 gate), so W=108 packs (tail 4/108 = 3.7%) get
                        // the rung instead of staying on (4,4). Rolling back is
                        // NA3D_VARLEN_HEAD_SPLIT=0 (headSplitRung false restores the
                        // previous behaviour for these shapes).
                        // Under the stage-1 clip rule (2,5) (ri == 3) may also take a w tail in the
                        // exact pass (same 1/8 gate). Without this, W = 104 / 216 clips skip (2,5) there
                        // and land on the exact (2,8), which measured slower on every tested grid.
                        const bool s1Tail25 = rungS1H && s1Clip && (ri == 3);
                        const bool tailOkInExact =
                            rungCostA && (ri == 2 || headSplitRung || s1Tail25) && (tailTokens * 8LL <= fullTokens);
                        if (tailTokens != 0 && !partialPass && !tailOkInExact) {
                            continue;
                        }
                        // Partial batches require at least 8 fused tokens per masked
                        // tail token, bounding both wasted matmul work and UB
                        // footprint.
                        if (tailTokens * 8LL > fullTokens) {
                            continue;
                        }
                        const int64_t cw64 = static_cast<int64_t>(qw) + kwEffMax - 1;
                        // Union h extent: the Qh query rows of a block plus the halo,
                        // (Qh + kh_eff - 1). Qh = 1 gives the historical chMax = kh_eff.
                        const int64_t chBlk64 = static_cast<int64_t>(qh) + chMax - 1;
                        const int64_t nRaw = static_cast<int64_t>(ctMax) * chBlk64 * cw64;
                        const int64_t n64 = ((nRaw + 15) / 16) * 16;
                        // UB feasibility (mirrors the kernel's union-window budget): one
                        // t'-block staging buffer (chMax * cw * Dim * elemBytes) plus
                        // the side scratch (S chunk, P chunk, q staging, coordinate
                        // vectors, mask rows, the -3.4e38 constant, the reduce work
                        // tail, the OUTB copy-out staging and the sentinel stamp).
                        // The host budget must match the actual InitBuffer sizes;
                        // prefer a 16-row chunk (halves per-chunk gate/store/ack
                        // fixed costs) and fall back to 8 rows when it would exceed
                        // the UB budget.
                        // headSplitRung is decided above (before the tail gate); here it
                        // only selects the head count the UB terms are scaled with.
                        const uint64_t headsUb =
                            headSplitRung ? (static_cast<uint64_t>(Heads64) / 2) : static_cast<uint64_t>(Heads64);
                        const uint64_t tBlockBytes = static_cast<uint64_t>(chBlk64) * static_cast<uint64_t>(cw64) *
                                                     static_cast<uint64_t>(Dim64) * static_cast<uint64_t>(elemBytes);
                        const uint64_t qBytes = 1ULL * headsUb * static_cast<uint64_t>(gLadder) *
                                                static_cast<uint64_t>(Dim64) * static_cast<uint64_t>(elemBytes);
                        // UB-spend tier: the same two blocks when the q staging is
                        // halved (two head segments) and the copy-out staging drops to
                        // one qh row. The device reads cvReserved bit 29 and allocates
                        // exactly these sizes (na3d_varlen.cpp `ubSplit`).
                        const uint64_t qBytesHalf = 1ULL * (headsUb / 2) * static_cast<uint64_t>(gLadder) *
                                                    static_cast<uint64_t>(Dim64) * static_cast<uint64_t>(elemBytes);
                        // 1. Scope: stage-2 (heads >= 16) only. The two split blocks are
                        //    only worth their extra completion wait when they are the
                        //    difference between an admissible and an inadmissible rung,
                        //    and keeping stage-1 on the unsplit allocation keeps every
                        //    stage-1 tier byte-identical (the split tier would otherwise
                        //    promote the stage-1 size tiers from (2,8) M=16 to (4,8) M=32).
                        const bool canUbSplit = (Heads64 >= 16) && ((Heads64 % 2) == 0) && (gLadder >= 2);
                        const uint64_t coordBytes = 3ULL * static_cast<uint64_t>(n64) * 4ULL;
                        const uint64_t maskRowB = static_cast<uint64_t>(((n64 + 7) / 8 + 31) / 32 * 32);
                        // maskBuf carries the (3 scratch t'/h'/w' rows + one bit row per
                        // query row of the group) bit region plus the mask *value* rows.
                        // The device materializes the value rows inside the softmax
                        // chunk loop into slot `r % G`, so only min(kSChunk, G) slots are
                        // live next to one zero row. This term therefore follows the
                        // chunk size instead of the query count (that growth was the UB
                        // wall that pinned M at 8).
                        const uint64_t maskValRowBytes = (((n64 + 63) / 64) * 64) * 4ULL;
                        // Same expression as the device's na3dcvv::UwMaskBufBytes: the
                        // fp32 value rows come first in UB (nothing that scales with
                        // N64 ever moves when Qh/Qw grow), then the bit rows
                        // (2 + Qh + Qw scratch/compose rows + one composed row per
                        // query) and the SelectRow descriptor tail.
                        const auto maskBytesWith = [&](uint64_t rowsPerChunk) -> uint64_t {
                            const uint64_t m64 = static_cast<uint64_t>(gLadder);
                            const uint64_t bitRows = 2ULL + static_cast<uint64_t>(qh) + static_cast<uint64_t>(qw) + m64;
                            // The device materializes one value row at a time, so this
                            // term no longer follows the chunk size.
                            (void)rowsPerChunk;
                            const uint64_t valRows = 1ULL;
                            return (valRows + 1ULL) * maskValRowBytes + bitRows * maskRowB + 512ULL;
                        };
                        const uint64_t negBytes = static_cast<uint64_t>(n64) * 4ULL;
                        const uint64_t outbBytes = headsUb * static_cast<uint64_t>(gLadder) *
                                                   static_cast<uint64_t>(Dim64) * static_cast<uint64_t>(elemBytes);
                        const uint64_t outbBytesQh = static_cast<uint64_t>(qw) * headsUb *
                                                     static_cast<uint64_t>(Dim64) * static_cast<uint64_t>(elemBytes);
                        // redBytesActual mirrors the kernel's current redBuf2: only
                        // the softmax reduce tail is allocated (the compare scratch
                        // was retired), so the freed UB is spent on a larger softmax
                        // chunk without touching GM memory. Every footprint check in
                        // this block -- rung gate, split tier and runtime chunk tier
                        // -- uses this single value.
                        const uint64_t redBytesActual = (64ULL + static_cast<uint64_t>(((n64 + 63) / 64) * 64)) * 4ULL;
                        const auto sideBytesWith = [&](uint64_t rowsPerChunk, uint64_t redBytes,
                                                       bool split) -> uint64_t {
                            const uint64_t sChunkBytes = rowsPerChunk * static_cast<uint64_t>(n64) * 4ULL;
                            const uint64_t pChunkBytes =
                                rowsPerChunk * static_cast<uint64_t>(n64) * static_cast<uint64_t>(elemBytes);
                            return sChunkBytes + pChunkBytes + (split ? qBytesHalf : qBytes) + coordBytes +
                                   maskBytesWith(rowsPerChunk) + negBytes + (split ? outbBytesQh : outbBytes) +
                                   redBytes + 512ULL;
                        };
                        const auto sideBytes = [&](uint64_t rowsPerChunk, bool split) -> uint64_t {
                            // The rung gate and the admission-time chunk tier both use
                            // the *actual* reduce tail, so a rung whose real footprint
                            // fits is not rejected by the retired compare scratch.
                            return sideBytesWith(rowsPerChunk, redBytesActual, split);
                        };
                        const uint64_t kUnionWindowUbBudgetBytes = 176ULL * 1024UL;
                        // Split tier admission: taken only when the rung does not fit
                        // with the whole-head q staging / whole-block copy-out staging but
                        // does fit with them split. The kSChunk=8 footprint is the
                        // smallest one, so it decides feasibility at every chunk tier.
                        // Rungs that already fit stay byte-identical to their previous
                        // allocation (the delivered tiers do not move).
                        const bool ubSplit = canUbSplit &&
                                             (tBlockBytes + sideBytes(8ULL, false) > kUnionWindowUbBudgetBytes) &&
                                             (tBlockBytes + sideBytes(8ULL, true) <= kUnionWindowUbBudgetBytes);
                        // Admission chunk tier: the largest single-t' S/P chunk that
                        // fits the 176 KiB policy cap. It only decides how many rows
                        // the rung gate (``side_ub`` below) is charged for, so the
                        // selected G rung and the GM workspace stay where they were.
                        int32_t kSChunkAdmission = 16;
                        if (tBlockBytes + sideBytes(16ULL, ubSplit) > kUnionWindowUbBudgetBytes) {
                            kSChunkAdmission = 8;
                        }
                        // The runtime softmax chunk may be upgraded to 16 (or 8) rows
                        // with a double-buffered t' buffer (stageDepth2) while the
                        // actual UB footprint still fits the same 176 KiB cap;
                        // otherwise it stays on the admission tier above.
                        // There is deliberately no "upgrade 8 -> 16 with a single t'
                        // buffer" branch: an admission tier of 8 already means 16 rows
                        // do not fit with one t' buffer, so such a test can never hit.
                        int32_t kSChunk = kSChunkAdmission;
                        bool stageDepth2 = false;
                        if (2ULL * tBlockBytes + sideBytesWith(16ULL, redBytesActual, ubSplit) <=
                            kUnionWindowUbBudgetBytes) {
                            stageDepth2 = true;
                            kSChunk = 16;
                        } else if (2ULL * tBlockBytes + sideBytesWith(8ULL, redBytesActual, ubSplit) <=
                                   kUnionWindowUbBudgetBytes) {
                            stageDepth2 = true;
                            kSChunk = 8;
                        }
                        // The rung gate is charged with the admission chunk tier's
                        // footprint on the actual redBuf2, so a rung whose true
                        // allocation fits does not get rejected by the retired scratch.
                        const uint64_t side_ub =
                            sideBytesWith(static_cast<uint64_t>(kSChunkAdmission), redBytesActual, ubSplit);
                        const int64_t sRegionBytes = static_cast<int64_t>(headsUb) * static_cast<int64_t>(gLadder) *
                                                     (((n64 + 63) / 64) * 64) * 4;
                        // UB budget: the formula above mirrors the kernel's exact
                        // union-window InitBuffer set. The physical UB is 192KB; the old 160KB
                        // policy cap rejected stage0 once redBuf2 grew for the 3840
                        // compare pieces (183584 B), and a gate rejection demotes the
                        // shape silently - v3 lost 84x to exactly that on a 256B
                        // overrun. The 176KB cap keeps the measured union-window margin from the
                        // earlier 184KB policy while the 8-row S/P chunks reclaim the
                        // same wide-window admissions (window5 stage0 G=5 fits at
                        // 160896B and stage1 at 168192B).
                        bool union_window_ok = (nRaw > 0) && (nRaw <= 65536) &&
                                               (tBlockBytes + side_ub <= kUnionWindowUbBudgetBytes) &&
                                               ((sRegionBytes % 512) == 0);
                        if (!union_window_ok) {
                        } else {
                            cvG = gLadder;
                            cvQh = qh;
                            cvQw = qw;
                            cvN = static_cast<int32_t>(n64);
                            cvN64 = static_cast<int32_t>(((n64 + 63) / 64) * 64);
                            cvCw = static_cast<int32_t>(cw64);
                            cvCtMax = ctMax;
                            cvChMax = static_cast<int32_t>(chBlk64);
                            cvMaskRowBytes = static_cast<int32_t>((((n64 + 63) / 64) * 64 / 8 + 31) / 32 * 32);
                            cvSChunk16 = (kSChunk == 16) ? 1 : 0;
                            cvStageDepth2 = stageDepth2 ? 1 : 0;
                            // Value-row cache tier: min(kSChunk, M) live mask value rows
                            // let the softmax walk build one SelectRow set per query set
                            // instead of one sequence per softmax row. Only the *extra*
                            // bytes are gated here; the rung admission above is
                            // unchanged, so the selected G / workspace do not move.
                            const uint64_t valCacheExtra =
                                (kSChunk > 1) ? (uint64_t)(kSChunk - 1) * maskValRowBytes : 0ULL;
                            // 设备在 stageDepth2 下真的按 2 块分配 t' buffer；valCache 又让
                            // maskBuf 从 1 行涨到 kSChunk 行。二者叠加时若只用 1 块 + 176KiB 判断，
                            // 会放过物理上装不下的组合（实测 197504 B > 192KiB），UB 溢出踩到
                            // copy-out staging(coBuf)，表现为每个 token 只写进约 60% 的元素。
                            // 规则：rung/admission 仍用 176KiB 保守预算；valCache 与 depth2 的
                            // 联合判定用 192KiB 物理上限；超了先关 depth2（保 valCache），仍超则关 valCache。
                            // 物理上限取 188KiB（192,512 B），不再用 192KiB。依据（实测）：
                            //   * stage0（dim=64）「2 块 t' + side + valCache」= 188,928 B：仍在物理上限内，
                            //     长期正确且更快，因此保留（退回 176KiB 会白丢这份 valCache，stage0 明显变慢）。
                            //   * stage1（dim=128）同组合标称 195,840 B，设备真实占用 197,504 B（超 192KiB 上限 896 B，
                            //     压在 copy-out staging 上 → 每 token 只写约 60% 元素），195,840 > 192,512 因此拒绝，
                            //     落回「关 depth2、保 valCache」（172,544 B）。
                            const uint64_t kUbPhysicalBytes = 188ULL * 1024ULL;
                            // The cache gate must use the chunk tier that will actually
                            // run: gating on the admission tier dropped valCache whenever
                            // admission=16 fell back to a runtime chunk of 8.
                            const uint64_t sideActual =
                                sideBytesWith(static_cast<uint64_t>(kSChunk), redBytesActual, ubSplit);
                            uint64_t tBlockEff = tBlockBytes * (stageDepth2 ? 2ULL : 1ULL);
                            bool valCacheOk = (kSChunk > 1) && (cvG % kSChunk == 0) &&
                                              ((tBlockEff + sideActual + valCacheExtra) <= kUbPhysicalBytes);
                            // 物理上限装不下时先关 depth2（保 valCache）
                            if (!valCacheOk && stageDepth2 && (kSChunk > 1) && (cvG % kSChunk == 0) &&
                                ((tBlockBytes + sideActual + valCacheExtra) <= kUbPhysicalBytes)) {
                                stageDepth2 = false;
                                cvStageDepth2 = 0; // 该位在 ~1019 行已赋值，这里必须改写
                                tBlockEff = tBlockBytes;
                                valCacheOk = true;
                            }
                            cvValCache = valCacheOk ? 1 : 0;
                            cvUbSplit = ubSplit ? 1 : 0;
                            cvHeadSplit = headSplitRung ? 1 : 0;
                            // Large head-split stage-2 calls use fewer blocks (see kBlockCapMinTokens).
                            // NA3D_VARLEN_S2_BLOCKS=24 restores 24 blocks; an explicit
                            // NA3D_VARLEN_CV_GROUPS always wins.
                            if (cvHeadSplit != 0 && N64 >= kBlockCapMinTokens &&
                                std::getenv("NA3D_VARLEN_CV_GROUPS") == nullptr) {
                                int32_t blockCap = envInt("NA3D_VARLEN_S2_BLOCKS", kBlockCapCount);
                                if (blockCap < 1 || blockCap > defaultGroups) {
                                    blockCap = defaultGroups;
                                }
                                cvNumGroups = blockCap;
                            }
                            // stage-1 clips whose in-flight K/V tiles crowd the L2 cache. Each AIV
                            // holds heads x N x dim x 2 B per operand (K and V) while a group is in
                            // flight, so tall stage-1 grids can push the working set past the L2 and
                            // the AIV read miss rate jumps. Capping the block count shrinks the
                            // in-flight bytes and recovers most of the loss. Same token gate as above.
                            // NA3D_VARLEN_S1_BLOCKS=24 restores 24 blocks; an explicit
                            // NA3D_VARLEN_CV_GROUPS always wins.
                            if (cvHeadSplit == 0 && (Heads64 == 8) && (ctMax > 2) && N64 >= kBlockCapMinTokens &&
                                (2LL * static_cast<int64_t>(defaultGroups) * static_cast<int64_t>(headsUb) *
                                 static_cast<int64_t>(n64) * Dim64 * static_cast<int64_t>(elemBytes) * 2LL) >
                                    kL2FootprintBytes &&
                                std::getenv("NA3D_VARLEN_CV_GROUPS") == nullptr) {
                                int32_t l2BlockCap = envInt("NA3D_VARLEN_S1_BLOCKS", kL2BlockCapCount);
                                if (l2BlockCap < 1 || l2BlockCap > defaultGroups) {
                                    l2BlockCap = defaultGroups;
                                }
                                cvNumGroups = l2BlockCap;
                            }
                            if (cvHeadSplit) {
                                // The raw shape behind the head-split decision. The
                                // headsplit / cfg / geom lines above only carry the rung
                                // (G, N, cw, ctMax, ...), and different grids share it
                                // (a 44x80 stage-2 pack and a 44x108 one can both land
                                // on G=32 / N=960), so without this line the log cannot
                                // say *which* [n, s, kt, kh, kw, heads] hit head-split.
                                // One line per tiling computation, i.e. per shape per
                                // process: the framework caches the tiling of a repeated
                                // shape (verified on board 12-09), so this is not a call
                                // count and must not be read as one.
                            }
                            // Block shape + chunk tier on their own line so the cfg
                            // format above stays exactly what the harness parses.
                            if (cvUbSplit) {
                                // Only emitted for the split tier, so every other shape's
                                // [na3d_varlen_tiling] output stays byte-identical.
                            }
                            break;
                        }
                    }
                    if (cvG > 1) {
                        break;
                    }
                    if (pass == 0) {
                    }
                }
            }
        }

        if (cvG <= 1 && !per_row_feasible) {
            NA3D_VARLEN_HOST_FAIL("cv: shape exceeds UB budget (neither per-row nor union-window path fits)");
        }

        if (cvG > 1) {
            // ---- union-window-window tilings: M = G, N = cvN, K = Dim, batch = heads ----
            // with head-split each AIV posts batch = heads/2 requests.
            const int32_t heads32 = static_cast<int32_t>(cvHeadSplit ? (Heads64 / 2) : Heads64);
            const int32_t g32 = cvG;
            const int32_t n32 = cvN;
            const int32_t dim32 = static_cast<int32_t>(Dim64);
            matmul_tiling::BatchMatmulTiling t1(ascendcPlatform);
            t1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
            t1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, true);
            // S is stored as fp16 on this path (kernel `C1H_TYPE`), so the C
            // width here is fp16 too. A launch runs exactly one of the two paths,
            // so cvT1 always matches the C width of the instance that runs: the
            // per-row path (else branch below) keeps DT_FLOAT.
            t1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                        matmul_tiling::DataType::DT_FLOAT16);
            t1.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                           matmul_tiling::DataType::DT_FLOAT);
            t1.SetShape(g32, n32, dim32);
            t1.SetOrgShape(g32, n32, dim32);
            t1.SetBatchNum(heads32);
            t1.SetBatchInfoForNormal(heads32, heads32, g32, n32, dim32);
            t1.SetBias(false);
            t1.SetBufferSpace(-1, -1, -1);
            if (t1.GetTiling(tc1) == -1) {
                NA3D_VARLEN_HOST_FAIL("union-window mm1 tiling");
            }
            if (tc1.ALayoutInfoB <= 0) {
                tc1.ALayoutInfoB = heads32;
            }
            if (tc1.BLayoutInfoB <= 0) {
                tc1.BLayoutInfoB = heads32;
            }
            if (tc1.BatchNum <= 0) {
                tc1.BatchNum = heads32;
            }

            matmul_tiling::BatchMatmulTiling t2(ascendcPlatform);
            t2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
            t2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
            t2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt);
            t2.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                           matmul_tiling::DataType::DT_FLOAT);
            t2.SetShape(g32, dim32, n32);
            t2.SetOrgShape(g32, dim32, n32);
            t2.SetBatchNum(heads32);
            t2.SetBatchInfoForNormal(heads32, heads32, g32, dim32, n32);
            t2.SetBias(false);
            t2.SetBufferSpace(-1, -1, -1);
            if (t2.GetTiling(tc2) == -1) {
                NA3D_VARLEN_HOST_FAIL("union-window mm2 tiling");
            }
            if (tc2.ALayoutInfoB <= 0) {
                tc2.ALayoutInfoB = heads32;
            }
            if (tc2.BLayoutInfoB <= 0) {
                tc2.BLayoutInfoB = heads32;
            }
            if (tc2.BatchNum <= 0) {
                tc2.BatchNum = heads32;
            }
        } else {
            const int64_t rows64 = totalWork64; // one row per (token, head)
            const int64_t sRows64 = (rows64 + cvNumGroups - 1) / cvNumGroups;
            if (sRows64 > INT32_MAX) {
                NA3D_VARLEN_HOST_FAIL("cv-srows");
            }
            int32_t batchRef = static_cast<int32_t>(std::min<int64_t>(cvChunk, sRows64));
            if (batchRef < 1) {
                batchRef = 1;
            }

            // ---- mm1: s[n, kpad] = q[n, Dim] @ k^T (k tiles [kpad, Dim]) ----
            matmul_tiling::BatchMatmulTiling t1(ascendcPlatform);
            t1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
            t1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, true);
            t1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
            t1.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                           matmul_tiling::DataType::DT_FLOAT);
            t1.SetShape(1, static_cast<int32_t>(cvKpad), static_cast<int32_t>(Dim64));
            t1.SetOrgShape(1, static_cast<int32_t>(cvKpad), static_cast<int32_t>(Dim64));
            t1.SetBatchNum(batchRef);
            t1.SetBatchInfoForNormal(batchRef, batchRef, 1, static_cast<int32_t>(cvKpad), static_cast<int32_t>(Dim64));
            t1.SetBias(false);
            t1.SetBufferSpace(-1, -1, -1);
            if (t1.GetTiling(tc1) == -1) {
                NA3D_VARLEN_HOST_FAIL("mm1 tiling");
            }
            if (tc1.ALayoutInfoB <= 0) {
                tc1.ALayoutInfoB = batchRef;
            }
            if (tc1.BLayoutInfoB <= 0) {
                tc1.BLayoutInfoB = batchRef;
            }
            if (tc1.BatchNum <= 0) {
                tc1.BatchNum = batchRef;
            }

            // ---- mm2: out[n, Dim] = p[n, kpad] @ v tiles [kpad, Dim] ----
            matmul_tiling::BatchMatmulTiling t2(ascendcPlatform);
            t2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
            t2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
            t2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt);
            t2.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                           matmul_tiling::DataType::DT_FLOAT);
            t2.SetShape(1, static_cast<int32_t>(Dim64), static_cast<int32_t>(cvKpad));
            t2.SetOrgShape(1, static_cast<int32_t>(Dim64), static_cast<int32_t>(cvKpad));
            t2.SetBatchNum(batchRef);
            t2.SetBatchInfoForNormal(batchRef, batchRef, 1, static_cast<int32_t>(Dim64), static_cast<int32_t>(cvKpad));
            t2.SetBias(false);
            t2.SetBufferSpace(-1, -1, -1);
            if (t2.GetTiling(tc2) == -1) {
                NA3D_VARLEN_HOST_FAIL("mm2 tiling");
            }
            if (tc2.ALayoutInfoB <= 0) {
                tc2.ALayoutInfoB = batchRef;
            }
            if (tc2.BLayoutInfoB <= 0) {
                tc2.BLayoutInfoB = batchRef;
            }
            if (tc2.BatchNum <= 0) {
                tc2.BatchNum = batchRef;
            }
        }
    }

    // 4. Write tiling data through the shared POD struct.
    auto* rawTd = context->GetRawTilingData();
    if (rawTd == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (rawTd->GetCapacity() < sizeof(Na3dVarlenTilingData)) {
        return ge::GRAPH_FAILED;
    }
    Na3dVarlenTilingData td{};
    // Runtime compare cap: the union-window path uses the large pieces, every other
    // path keeps the compile-time default (0 -> the kernel's kCmpCapElems).
    // cvReserved: low 16 bits = the union-window compare cap, bit 16 = the
    // cross-group pipeline enable (NA3D_VARLEN_CV_PIPE=0 keeps the serial
    // schedule), bit 17 = paranoid double-read ack mode
    // (NA3D_VARLEN_CV_ACK2=1 restores the two-consecutive-clean-read
    // verification of q staging / P stores), bit 18 = 16-row softmax chunk,
    // bit 19 = two-block gather pipeline, bits 20-23 = Qh, bits 24-27 = Qw
    // (the query block shape; cvG carries M = Qh*Qw).
    td.cvReserved = (cvG > 1) ?
                        (union_window_cap | (envInt("NA3D_VARLEN_CV_PIPE", 1) ? 0x10000 : 0) |
                         (envInt("NA3D_VARLEN_CV_ACK2", 0) ? 0x20000 : 0) | (cvSChunk16 ? 0x40000 : 0) |
                         (cvStageDepth2 ? 0x80000 : 0) | (cvValCache ? 0x10000000 : 0) | (cvUbSplit ? 0x20000000 : 0) |
                         (cvHeadSplit ? 0x40000000 : 0) | ((cvQh & 0xF) << 20) | ((cvQw & 0xF) << 24)) :
                        0;
    // Diagnostic mode knob. Production stays at 0 (byte-identical to before).
    // NA3D_VARLEN_CV_DBG=12 only enables the P1 prologue-shape record written to
    // the reserved DUMP region (one 64B slot per AIV); it changes no data path.
    // Other non-zero values keep their historic (unsupported) dump semantics, so
    // do not reuse them here.
    td.numSamples = static_cast<int32_t>(S64);
    td.numTokens = static_cast<int32_t>(N64);
    td.numHeads = static_cast<int32_t>(Heads64);
    td.headDim = static_cast<int32_t>(Dim64);
    td.kernelT = static_cast<int32_t>(kt64);
    td.kernelH = static_cast<int32_t>(kh64);
    td.kernelW = static_cast<int32_t>(kw64);
    td.causalT = causalT;
    td.causalH = causalH;
    td.causalW = causalW;
    int64_t runningStart = 0;
    for (int64_t si = 0; si < S64; ++si) {
        const int32_t t = static_cast<int32_t>(shapesData[si * 3 + 0]);
        const int32_t h = static_cast<int32_t>(shapesData[si * 3 + 1]);
        const int32_t w = static_cast<int32_t>(shapesData[si * 3 + 2]);
        td.sampleT[si] = t;
        td.sampleH[si] = h;
        td.sampleW[si] = w;
        td.sampleStart[si] = static_cast<int32_t>(runningStart);
        runningStart += static_cast<int64_t>(t) * h * w;
    }
    td.scale = scale;
    td.cvNumGroups = cvNumGroups;
    td.cvChunk = cvChunk;
    td.cvKpad = cvKpad;
    td.cvReqBatch = cvReqBatch;
    td.cvG = cvG;
    td.cvN = cvN;
    td.cvN64 = cvN64;
    td.cvCw = cvCw;
    td.cvCtMax = cvCtMax;
    td.cvChMax = cvChMax;
    td.cvMaskRowBytes = cvMaskRowBytes;
    static_assert(sizeof(AscendC::tiling::TCubeTiling) <= sizeof(int32_t) * NA3D_VARLEN_CUBE_TILING_WORDS,
                  "TCubeTiling no longer fits the tiling words reserved per matmul");
    std::memcpy(td.cvT1, &tc1, sizeof(AscendC::tiling::TCubeTiling));
    std::memcpy(td.cvT2, &tc2, sizeof(AscendC::tiling::TCubeTiling));
    std::memcpy(rawTd->GetData(), &td, sizeof(Na3dVarlenTilingData));
    rawTd->SetDataSize(sizeof(Na3dVarlenTilingData));

    // 5. Block dim: one group per AIC (the fused CV path).
    context->SetBlockDim(static_cast<uint32_t>(cvNumGroups));

    // 6. Workspace. The kernel is compiled as KERNEL_TASK_TYPE_MIX_AIC_1_2 and
    // the CANN compiler injects matmul::clearWorkspace into the MIX entry stub
    // before any user code (-> ClearWorkspaceImpl in kfc_comm.h), so a
    // zero-size registration would run that injected code against a null
    // pointer (MTE DDR out-of-range / host 507057). The workspace therefore
    // reserves the KFC base + debug regions plus the per-group S/P/OUTB/tile
    // buffers.
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        if (cvG > 1) {
            // union-window-window layout: every slice is one *group* (heads x G x
            // N region for S/P, heads x N x D for the K/V tiles) and each AIV
            // owns its own copy (row-disjoint sharing keeps the two AIVs of a
            // block independent). The head-major K/V scratch stays shared; it
            // is written redundantly per AIV (each AIV transposes the samples
            // it gathers from) so no cross-core barrier is needed.
            const size_t groups = static_cast<size_t>(cvNumGroups) * 2UL;
            // every per-AIV region below scales with the heads one AIV
            // computes (heads/2 under head-split); the shared head-major K/V
            // scratch (tvElems5) still spans all heads.
            const size_t headsSz = static_cast<size_t>(cvHeadSplit ? (Heads64 / 2) : Heads64);
            const size_t gSz = static_cast<size_t>(cvG);
            const size_t nSz = static_cast<size_t>(cvN);
            const size_t cwSz = static_cast<size_t>(cvCw);
            const size_t dimSz = static_cast<size_t>(Dim64);
            const size_t ctSz = static_cast<size_t>(cvCtMax);
            const size_t chSz = static_cast<size_t>(cvChMax);
            // S is fp16 on this path; must mirror the device's
            // `sPer5 = heads*G*N*sizeof(half)`.
            const size_t sPer = headsSz * gSz * nSz * 2UL;
            const size_t pPer = headsSz * gSz * nSz * static_cast<size_t>(elemBytes);
            const size_t oPer = headsSz * gSz * dimSz * static_cast<size_t>(elemBytes);
            const size_t qPer = headsSz * gSz * dimSz * static_cast<size_t>(elemBytes);
            const size_t tPer = headsSz * nSz * dimSz * static_cast<size_t>(elemBytes);
            // K tile x1, V tile x1: the CP2 double-buffered V slot was never
            // selected by the device, so only one slot per group is needed.
            const size_t tvElems5 = static_cast<size_t>(totalWork64) * dimSz;
            const size_t wsGuard = 65536UL;
            const size_t kSyncBytes = 65536UL;
            ws[0] = kKfcReservedBytes + wsGuard + groups * sPer + wsGuard + groups * pPer + wsGuard + groups * oPer +
                    wsGuard + groups * tPer + groups * tPer + groups * qPer + wsGuard +
                    tvElems5 * static_cast<size_t>(elemBytes) + wsGuard + tvElems5 * static_cast<size_t>(elemBytes) +
                    kSyncBytes;
            (void)ctSz;
            (void)chSz;
            (void)cwSz;
        } else {
            // Chunk-sized workspace slots: the kernel's row walk reuses one
            // chunk of slots on every outer iteration (all CV GM addresses
            // are chunk-relative), so every slice is sized by cvChunk and not
            // by the per-group row count. Sizing by sRows makes the tile
            // region grow linearly with the packed token count, which is
            // prohibitive for large batches, while chunk-sized slots keep the
            // total at groups * chunk * kpad * Dim * elemBytes * 2.
            const size_t kpadSz = static_cast<size_t>(cvKpad);
            const size_t dimSz = static_cast<size_t>(Dim64);
            const size_t perGroupRows = static_cast<size_t>(cvChunk);
            // MIX_AIC_1_2 runs two AIVs per block, and every AIV
            // owns its own chunk-sized S/P/O/tile/q slices (row-disjoint
            // sharing is what keeps the two AIVs independent). The transposed
            // K/V scratch stays shared: both AIVs read it and the split
            // transpose writes disjoint halves.
            const size_t groups = static_cast<size_t>(cvNumGroups) * 2UL;
            const size_t sBytes = groups * perGroupRows * kpadSz * 4UL;
            const size_t pBytes = groups * perGroupRows * kpadSz * static_cast<size_t>(elemBytes);
            const size_t oBytes = groups * perGroupRows * dimSz * static_cast<size_t>(elemBytes);
            // Dedicated q-staging region (mm1's A operand), carved after the
            // debug regions in the kernel layout: it must not be shared with
            // the OUTB region that the fixpipe writes.
            const size_t qBytes = groups * perGroupRows * dimSz * static_cast<size_t>(elemBytes);
            const size_t tileBytes = groups * perGroupRows * kpadSz * dimSz * static_cast<size_t>(elemBytes) * 2UL;
            // Per-row head-major K/V scratch for the contiguous gather (the kernel
            // transposes each group's own samples into it in the prologue).
            const size_t tvBytes = static_cast<size_t>(totalWork64) * dimSz * static_cast<size_t>(elemBytes);
            // Guard bands mirror the kernel layout (see the kWsGuard note in
            // the kernel): one after the KFC base and one after each of
            // S, P and O, i.e. four in total (KFC|S, S|P, P|O, O|tile).
            const size_t wsGuard = 65536UL;
            // The trailing 4096 bytes are the per-block two-AIV barrier
            // flags (see the kernel's syncGm).
            const size_t kSyncBytes = 65536UL;
            ws[0] = kKfcReservedBytes + wsGuard + sBytes + wsGuard + pBytes + wsGuard + oBytes + wsGuard + tileBytes +
                    qBytes + wsGuard + tvBytes + wsGuard + tvBytes + kSyncBytes;
        }
    }

    return ge::GRAPH_SUCCESS; // success
}

} // anonymous namespace

IMPL_OP_OPTILING(Na3dVarlen).Tiling(TilingFuncNa3dVarlen);
