/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flash_attn_grad_tiling_workspace.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>
#include "log/log.h"

namespace optiling {
namespace {
constexpr size_t FP32_SIZE = 4;
constexpr size_t FAG_WS_ALIGN_ROWS = 128;
// Kernel pointers and scalar offsets use signed int64 arithmetic.
constexpr size_t MAX_WORKSPACE_SIZE = static_cast<size_t>(std::numeric_limits<int64_t>::max());

// arch92 workspace与ascendc保持一致
constexpr size_t ALIGN128 = 128;
constexpr size_t ALIGN256 = 256;
constexpr size_t GM_ALIGN = 512;
constexpr size_t BIT_NUMS = 8;
constexpr size_t WORKSPACE_BUFFER = 20 * 1024 * 1024;

size_t AlignUp(size_t value, size_t align)
{
    if (align == 0) {
        return value;
    }
    const size_t rem = value % align;
    return rem == 0 ? value : value + (align - rem);
}

bool CheckedAdd(size_t a, size_t b, size_t& result)
{
    if (a > MAX_WORKSPACE_SIZE || b > MAX_WORKSPACE_SIZE - a) {
        return false;
    }
    result = a + b;
    return true;
}

bool CheckedMul(size_t a, size_t b, size_t& result)
{
    if (a != 0 && b > MAX_WORKSPACE_SIZE / a) {
        return false;
    }
    result = a * b;
    return true;
}

size_t CeilDiv(size_t value, size_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

bool NzRows(const FagParsedInfo& info, int64_t totalTokens, int64_t maxSeq, size_t& rows)
{
    size_t tiles = 0;
    if (info.isTnd) {
        // Batch b starts at floor(cu[b]/128)+b. The per-head capacity is
        // ceil(T/128)+max(B-1,0), avoiding a B*maxSeq allocation or a host
        // readback of cu_seqlens. seqused never changes this physical layout.
        const size_t batchGaps = info.b > 0 ? static_cast<size_t>(info.b - 1) : 0;
        if (!CheckedAdd(CeilDiv(static_cast<size_t>(totalTokens), FAG_WS_ALIGN_ROWS), batchGaps, tiles)) {
            return false;
        }
    } else if (!CheckedMul(static_cast<size_t>(info.b), CeilDiv(static_cast<size_t>(maxSeq), FAG_WS_ALIGN_ROWS),
                           tiles)) {
        return false;
    }
    return CheckedMul(tiles, FAG_WS_ALIGN_ROWS, rows);
}

bool AppendSegment(size_t rows, size_t heads, size_t width, size_t& cursor, FagWorkspaceSegment& segment)
{
    size_t elems = 0;
    segment.offset = cursor;
    return CheckedMul(rows, heads, elems) && CheckedMul(elems, width, elems) &&
           CheckedMul(elems, FP32_SIZE, segment.size) && CheckedAdd(cursor, segment.size, cursor);
}

// last batch aligned (bn - 1) * seq + AlignUp(seq, align)
bool EnvelopeRows(size_t bn, size_t seq, size_t align, size_t& rows)
{
    if (bn == 0) {
        rows = 0;
        return true;
    }
    size_t head = 0;
    if (!CheckedMul(bn - 1, seq, head)) {
        return false;
    }
    return CheckedAdd(head, AlignUp(seq, align), rows);
}

// arch92 workspace 分区，必须与fag_kernel.py的make_ptr切分对齐
// [libapi] dq(B*S1*N1*D) dk(B*S2*N2*D) dv(B*S2*N2*Dv) sfmg
bool BuildArch92WorkspacePlan(const FagParsedInfo& info, const FagKernelPlan& kernel, const FagSchedulePlan& schedule,
                              FagWorkspacePlan& plan)
{
    plan.libapiSize = info.libapiWorkspaceSize;
    const size_t b = static_cast<size_t>(info.b);
    const size_t s1 = static_cast<size_t>(info.s1);
    const size_t s2 = static_cast<size_t>(info.s2);
    const size_t n1 = static_cast<size_t>(info.n1);
    const size_t n2 = static_cast<size_t>(info.n2);
    const size_t d = static_cast<size_t>(info.d);
    const size_t dv = static_cast<size_t>(info.dv);

    size_t bn1 = 0;
    size_t bn2 = 0;
    if (!CheckedMul(b, n1, bn1) || !CheckedMul(b, n2, bn2)) {
        return false;
    }

    const bool bn2PerCore = kernel.tmpl == TMPL_BN2 && info.layout == LAYOUT_NOT_TND && kernel.bn2NeedZero == 0 &&
                            info.maskMode == MASK_MODE_NO_MASK;
    // dq/dk/dv 的行数包络，TND直接把物理token数T*N向上对齐
    size_t dqRows = 0;
    size_t dkRows = 0;
    if (bn2PerCore) {
        if (!CheckedMul(static_cast<size_t>(schedule.blockDim), AlignUp(s1, ALIGN256), dqRows) ||
            !CheckedMul(static_cast<size_t>(schedule.blockDim), AlignUp(s2, ALIGN128), dkRows)) {
            return false;
        }
    } else if (info.isTnd) {
        if (!CheckedMul(b, n1, dqRows) || !CheckedMul(dqRows, s1, dqRows) || !CheckedMul(b, n2, dkRows) ||
            !CheckedMul(dkRows, s2, dkRows)) {
            return false;
        }
        dqRows = AlignUp(dqRows, ALIGN256);
        dkRows = AlignUp(dkRows, ALIGN128);
    } else {
        if (!EnvelopeRows(bn1, s1, ALIGN256, dqRows) || !EnvelopeRows(bn2, s2, ALIGN128, dkRows)) {
            return false;
        }
    }
    const size_t dvRows = dkRows;

    size_t dqElems = 0;
    size_t dkElems = 0;
    size_t dvElems = 0;
    if (!CheckedMul(dqRows, d, dqElems) || !CheckedMul(dkRows, d, dkElems) || !CheckedMul(dvRows, dv, dvElems)) {
        return false;
    }

    size_t cursor = plan.libapiSize;
    plan.dq.offset = cursor;
    if (!CheckedMul(dqElems, FP32_SIZE, plan.dq.size) || !CheckedAdd(cursor, plan.dq.size, cursor)) {
        return false;
    }
    cursor = AlignUp(cursor, GM_ALIGN);

    plan.dk.offset = cursor;
    if (!CheckedMul(dkElems, FP32_SIZE, plan.dk.size) || !CheckedAdd(cursor, plan.dk.size, cursor)) {
        return false;
    }
    cursor = AlignUp(cursor, GM_ALIGN);

    plan.dv.offset = cursor;
    if (!CheckedMul(dvElems, FP32_SIZE, plan.dv.size) || !CheckedAdd(cursor, plan.dv.size, cursor)) {
        return false;
    }
    cursor = AlignUp(cursor, GM_ALIGN);

    // dsink
    size_t dsinkElems = 0;
    if (!CheckedMul(static_cast<size_t>(info.aivNum), static_cast<size_t>(info.n1), dsinkElems) ||
        !CheckedMul(dsinkElems, FP32_SIZE, plan.dsink.size) || !CheckedAdd(cursor, plan.dsink.size, cursor)) {
        return false;
    }
    plan.dsink.offset = cursor - plan.dsink.size;
    cursor = AlignUp(cursor, GM_ALIGN);

    // SFMG
    size_t sfmgRows = 0;
    if (!EnvelopeRows(bn1, s1, ALIGN128, sfmgRows)) {
        return false;
    }
    size_t sfmgElems = 0;
    if (!CheckedMul(sfmgRows, BIT_NUMS, sfmgElems)) {
        return false;
    }
    plan.sfmg.offset = cursor;
    if (!CheckedMul(sfmgElems, FP32_SIZE, plan.sfmg.size) || !CheckedAdd(cursor, plan.sfmg.size, cursor)) {
        return false;
    }
    cursor = AlignUp(cursor, GM_ALIGN);

    // K/V 预拷贝删除，支持任意行数 S尾列由muls_sel清零，不再为非8对齐S2预留pad副本
    plan.kpad.offset = cursor;
    plan.kpad.size = 0;
    plan.vpad.offset = cursor;
    plan.vpad.size = 0;

    // 尾部128行保护垫
    size_t alignRowElems = 0;
    if (!CheckedMul(FAG_WS_ALIGN_ROWS, std::max(d, dv), alignRowElems) ||
        !CheckedMul(alignRowElems, FP32_SIZE, alignRowElems) || !CheckedAdd(cursor, alignRowElems, cursor)) {
        return false;
    }

    return CheckedAdd(cursor, WORKSPACE_BUFFER, plan.totalSize);
}
} // namespace

// ND: physical T*N*D fp32. NZ: each (batch, head, S128 tile) is independently
// stored as [cols/8, 128, 8] fp32, where the kernel's cols is ceil16(D).
// The host reserves the template-width upper bound (dAlign=dvAlign=128);
// the kernel computes its own contiguous segment offsets at cols<=128.
// These host segment offsets are not part of the kernel tiling ABI.
// Tail tiles retain all 128 rows. For TND,
// tileIndex=(cu[b]/128+b)*N + head*ceil(physicalSeq/128)+sTile;
// fixed layouts use ((b*N+head)*ceil(S/128)+sTile). External outputs stay ND.
// Q uses N1 heads; K/V use N2, so GQA query groups still accumulate into the
// same KV tile. Preclear covers physical storage, including seqused tails.
// Post scales dQ/dK and casts all three gradients; dV is not scaled.
// The trailing 128-row pad and dsink slots use the same offsets in the kernel.
bool BuildWorkspacePlan(const FagParsedInfo& info, const FagKernelPlan& kernel, const FagSchedulePlan& schedule,
                        FagWorkspacePlan& plan)
{
    plan = FagWorkspacePlan{};
    if (info.b < 0 || info.s1 < 0 || info.s2 < 0 || info.t1 < 0 || info.t2 < 0 || info.n1 < 0 || info.n2 < 0 ||
        info.d < 0 || info.dv < 0) {
        return false;
    }
    // arch92 workspace 布局
    if (info.isArch92) {
        return BuildArch92WorkspacePlan(info, kernel, schedule, plan);
    }
    size_t qRows = static_cast<size_t>(info.t1);
    size_t kvRows = static_cast<size_t>(info.t2);
    size_t d = static_cast<size_t>(info.d);
    size_t dv = static_cast<size_t>(info.dv);
    if (kernel.nzOut != 0) {
        if (!NzRows(info, info.t1, info.s1, qRows) || !NzRows(info, info.t2, info.s2, kvRows)) {
            return false;
        }
        // Preserve the mainline template-width reservation. The actual kernel
        // packs all segments at ceil16(D)<=128, so this remains a safe upper
        // bound, including the trailing pad; no host offset is sent to it.
        d = static_cast<size_t>(kernel.dAlign);
        dv = static_cast<size_t>(kernel.dvAlign);
    }

    // The fixed-layout BN2S2 loop writes complete dK/dV columns directly.
    // TND still reserves all segments, including its GS fallback.
    if (kernel.tmpl == TMPL_BN2S2 && !info.isTnd) {
        kvRows = 0;
    }
    plan.libapiSize = info.libapiWorkspaceSize;
    size_t cursor = plan.libapiSize;
    if (!AppendSegment(qRows, static_cast<size_t>(info.n1), d, cursor, plan.dq) ||
        !AppendSegment(kvRows, static_cast<size_t>(info.n2), d, cursor, plan.dk) ||
        !AppendSegment(kvRows, static_cast<size_t>(info.n2), dv, cursor, plan.dv)) {
        return false;
    }

    size_t alignRowBytes = 0;
    if (!CheckedMul(FAG_WS_ALIGN_ROWS * FP32_SIZE, std::max(d, dv), alignRowBytes) ||
        !CheckedAdd(cursor, alignRowBytes, cursor)) {
        return false;
    }

    // Match bn2_dense_sink_partials() and the mask/drop bits in EncodeTilingKey.
    // Each fixed, single-tile head owns two FP32 values per batch. Keep the
    // payload contiguous and place the following segment on the next GM boundary.
    const bool denseSink = kernel.tmpl == TMPL_BN2 && kernel.isBn2MultiBlk == 0 && kernel.bn2NeedZero == 0 &&
                           !info.isTnd && info.hasSinks && !info.hasAttenMask && !(info.keepProb < 1.0F);
    if (denseSink) {
        if (!CheckedAdd(plan.libapiSize, AlignUp(cursor - plan.libapiSize, GM_ALIGN), cursor) ||
            !AppendSegment(static_cast<size_t>(info.b), static_cast<size_t>(info.n1), 2, cursor, plan.dsink) ||
            !CheckedAdd(cursor, GM_ALIGN - plan.dsink.size % GM_ALIGN, cursor)) {
            return false;
        }
    } else if (!AppendSegment(static_cast<size_t>(info.aivNum), static_cast<size_t>(info.n1), 1, cursor, plan.dsink)) {
        return false;
    }

    // sfmg 前移缓存：[N1*T1] fp32，token 主序。kernel 的 addptr 切分与这里
    // 对齐（dsink 段之后）。无条件预留：非前移档位不读，dq 段的 1/D，
    // 避免 host/kernel 判据漂移导致越界。
    if (!AppendSegment(static_cast<size_t>(info.n1), static_cast<size_t>(info.t1), 1, cursor, plan.sfmg)) {
        return false;
    }

    plan.totalSize = cursor;
    return true;
}

// Diagnose only a failed plan. Do not charge alignment, scratch space or the platform prefix to the inputs.
void ReportWorkspacePlanError(const char* opName, const FagParsedInfo& info, const FagKernelPlan& kernel)
{
    const std::string dims =
        "B=" + std::to_string(info.b) + ", S1=" + std::to_string(info.s1) + ", S2=" + std::to_string(info.s2) +
        ", T1=" + std::to_string(info.t1) + ", T2=" + std::to_string(info.t2) + ", N1=" + std::to_string(info.n1) +
        ", N2=" + std::to_string(info.n2) + ", D=" + std::to_string(info.d) + ", Dv=" + std::to_string(info.dv);
    if (info.b < 0 || info.s1 < 0 || info.s2 < 0 || info.n1 < 0 || info.n2 < 0 || info.d < 0 || info.dv < 0 ||
        (info.isTnd && (info.t1 < 0 || info.t2 < 0))) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(opName, "q, k, v", dims, "All input dimensions must be non-negative");
        return;
    }

    // Lower bound in bytes, using the same checked arithmetic as the planner.
    const std::string limit = std::to_string(MAX_WORKSPACE_SIZE);
    size_t qRows = static_cast<size_t>(info.t1);
    size_t kvRows = static_cast<size_t>(info.t2);
    if ((info.isArch92 || !info.isTnd) &&
        (!CheckedMul(info.b, info.s1, qRows) || !CheckedMul(info.b, info.s2, kvRows))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "q, k",
                                                 "Reduce B*S1 and B*S2 to at most " + limit + ". " + dims);
        return;
    }
    size_t bytes = 0;
    FagWorkspaceSegment segment{};
    if (!AppendSegment(qRows, info.n1, info.d, bytes, segment)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "q",
                                                 "Reduce q dimensions. dQ requires " + std::to_string(qRows) + " * " +
                                                     std::to_string(info.n1) + " * " + std::to_string(info.d) + " * " +
                                                     std::to_string(FP32_SIZE) + " bytes, exceeding " + limit);
        return;
    }
    if ((info.isArch92 || info.isTnd || kernel.tmpl != TMPL_BN2S2) &&
        (!AppendSegment(kvRows, info.n2, info.d, bytes, segment) ||
         !AppendSegment(kvRows, info.n2, info.dv, bytes, segment))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            opName, "q, k, v", "Reduce dimensions. FP32 dQ, dK and dV together exceed " + limit + " bytes. " + dims);
        return;
    }

    const std::string reason =
        "BuildWorkspacePlan returned false before tiling key generation. Check workspace alignment and platform "
        "overhead. Limit=" +
        limit + ", unpadded gradient bytes=" + std::to_string(bytes) +
        ", libapiWorkspaceSize=" + std::to_string(info.libapiWorkspaceSize) + ", AIV=" + std::to_string(info.aivNum) +
        ", template=" + std::to_string(kernel.tmpl) + ", layout=" + info.layoutQ + ", " + dims;
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{opName, reason.c_str()}));
}

} // namespace optiling
