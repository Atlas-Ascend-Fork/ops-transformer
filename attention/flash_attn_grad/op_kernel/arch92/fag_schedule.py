# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 metadata interval traversal and 64-row stripe addressing on C and V."""

import pypto_pro.language as pl
from fag_common import CUBE_BASEM, CUBE_BASEN, VECTOR_BASEM


# 文件功能：主要是获取global index
# 注意点：保持host有效块数和kernel侧一致
def padded_sequence_length(used_tensor, batch, has_used, physical_length):
    length = physical_length
    if has_used == 1:
        length = pl.astype(pl.getval(used_tensor, batch), pl.DT_INT64)
    return length


def _is_block_valid_seqused_dense(constInfo, index, used_q_tensor, used_kv_tensor):
    """Physical padded grid pruned by per-batch effective prefixes."""
    safeIndex = pl.max(index, 0)
    batch = pl.min(safeIndex // pl.max(constInfo.n2GS1oS2o, 1), constInfo.bSize - 1)
    spatial = safeIndex % pl.max(constInfo.s1oS2o, 1)
    s2o = spatial // pl.max(constInfo.s1Outer, 1)
    s1o = spatial % pl.max(constInfo.s1Outer, 1)
    sq = padded_sequence_length(
        used_q_tensor, batch, constInfo.sequsedQOptional, constInfo.s1Size
    )
    sk = padded_sequence_length(
        used_kv_tensor, batch, constInfo.sequsedKvOptional, constInfo.s2Size
    )
    qLeft = s1o * CUBE_BASEM
    kLeft = s2o * CUBE_BASEN
    qRight = pl.min(qLeft + CUBE_BASEM, sq)
    kRight = pl.min(kLeft + CUBE_BASEN, sk)
    valid = pl.min(pl.max(index + 1, 0), 1)
    valid = valid * pl.min(pl.max(constInfo.bSize * constInfo.n2GS1oS2o - index, 0), 1)
    valid = valid * pl.min(pl.max(sq - qLeft, 0), 1) * pl.min(pl.max(sk - kLeft, 0), 1)
    if mask_mode == 3:
        valid = valid * pl.min(pl.max(qRight + sk - sq - kLeft, 0), 1)
    if mask_mode == 4:
        maxDelta = constInfo.s1Size - constInfo.s2Size
        pre = constInfo.s1Token - maxDelta + sq - sk
        following = constInfo.s2Token + maxDelta - sq + sk
        valid = valid * pl.min(pl.max(qRight + following - kLeft, 0), 1)
        valid = valid * pl.min(pl.max(kRight + pre - qLeft, 0), 1)
    return valid


def is_block_valid_i(
    constInfo,
    index,
    cu_q_tensor,
    cu_kv_tensor,
    used_q_tensor,
    used_kv_tensor,
    batch_cursor,
):
    """块级 IsValid。mask_mode 是 tilingkey，只编一侧公式。

    3：CheckIsValidBlock（s2Left < s2EndLen）。
    4：band 区间相交。不要用 sparseType 抢因果分支。

    比较做成 0/1 算术：此函数会内联进 skip_invalid 的 while，运行期
    if/return 会在 while 里多出一个 IfStmt Yield，和 idx 的 loop-carried
    拼成 1 vs 2（0902 `Loop-carried write-back`）。
    """
    if layout == 1 and constInfo.tndVariable == 1:
        return _is_block_valid_tnd_dense(
            constInfo, index, cu_q_tensor, cu_kv_tensor, used_q_tensor, used_kv_tensor
        )
    if constInfo.sequsedQOptional + constInfo.sequsedKvOptional > 0:
        return _is_block_valid_seqused_dense(
            constInfo, index, used_q_tensor, used_kv_tensor
        )
    if mask_mode == 0:
        return 1
    gDimTail = index % constInfo.s1oS2o
    s2o = gDimTail // constInfo.s1Outer
    s1o = gDimTail % constInfo.s1Outer
    s2Left = s2o * CUBE_BASEN
    if mask_mode == 3:
        s2Ignored = constInfo.s1Size - CUBE_BASEM * (s1o + 1)
        s2EndLen = pl.min(pl.max(constInfo.s2Size - s2Ignored, 0), constInfo.s2Size)
        return pl.min(pl.max(s2EndLen - s2Left, 0), 1)
    s2Right = pl.min((s2o + 1) * CUBE_BASEN, constInfo.s2Size)
    s2SparseLeft = pl.max(CUBE_BASEM * s1o - constInfo.s1Token, 0)
    s2SparseLeft = s2SparseLeft // 64 * 64
    rowEnd = pl.min(CUBE_BASEM * (s1o + 1), constInfo.s1Size)
    s2SparseRight = (rowEnd + constInfo.s2Token + 63) // 64 * 64
    s2SparseRight = pl.min(s2SparseRight, constInfo.s2Size)
    a = pl.min(pl.max(s2SparseRight - s2Left, 0), 1)
    b = pl.min(pl.max(s2Right - s2SparseLeft, 0), 1)
    return a * b


def skip_invalid(
    constInfo,
    idx,
    blockEnd,
    cu_q_tensor,
    cu_kv_tensor,
    used_q_tensor,
    used_kv_tensor,
    batch_cursor,
):
    """线性支：while 无效则 idx++，越界 -1。变长 TND 用 packed 块几何解码。"""
    if idx >= blockEnd:
        return pl.astype(-1, pl.DT_INT64)
    checkIdx = idx
    if (
        mask_mode == 0
        and not (layout == 1 and constInfo.tndVariable == 1)
        and constInfo.sequsedQOptional + constInfo.sequsedKvOptional == 0
    ):
        return pl.astype(idx, pl.DT_INT64)
    v = is_block_valid_i(
        constInfo,
        checkIdx,
        cu_q_tensor,
        cu_kv_tensor,
        used_q_tensor,
        used_kv_tensor,
        batch_cursor,
    )
    over = pl.min(pl.max(idx + 1 - blockEnd, 0), 1)
    v = pl.min(v + over, 1)
    while v == 0:
        idx = idx + 1
        checkIdx = idx
        cur = is_block_valid_i(
            constInfo,
            checkIdx,
            cu_q_tensor,
            cu_kv_tensor,
            used_q_tensor,
            used_kv_tensor,
            batch_cursor,
        )
        over = pl.min(pl.max(idx + 1 - blockEnd, 0), 1)
        v = pl.min(cur + over, 1)
    if idx >= blockEnd:
        return pl.astype(-1, pl.DT_INT64)
    return pl.astype(idx, pl.DT_INT64)


def init_tnd_batch_cursor():
    return pl.struct(
        "FagTndBatchCursor",
        ready=pl.astype(0, pl.DT_INT64),
        batch=pl.astype(0, pl.DT_INT64),
        begin=pl.astype(0, pl.DT_INT64),
        end=pl.astype(0, pl.DT_INT64),
        sq=pl.astype(0, pl.DT_INT64),
        sk=pl.astype(0, pl.DT_INT64),
        m=pl.astype(0, pl.DT_INT64),
        n=pl.astype(0, pl.DT_INT64),
        qBase=pl.astype(0, pl.DT_INT64),
        kvBase=pl.astype(0, pl.DT_INT64),
    )


def load_tnd_batch_cursor(ci, cursor, cuq, cuk):
    cursor.qBase = pl.astype(pl.getval(cuq, cursor.batch), pl.DT_INT64)
    cursor.kvBase = pl.astype(pl.getval(cuk, cursor.batch), pl.DT_INT64)
    sq = pl.astype(pl.getval(cuq, cursor.batch + 1), pl.DT_INT64) - cursor.qBase
    sk = pl.astype(pl.getval(cuk, cursor.batch + 1), pl.DT_INT64) - cursor.kvBase
    cursor.sq = pl.max(sq, 0)
    cursor.sk = pl.max(sk, 0)
    cursor.m = (cursor.sq + CUBE_BASEM - 1) // CUBE_BASEM
    cursor.n = (cursor.sk + CUBE_BASEN - 1) // CUBE_BASEN
    cursor.end = cursor.begin + ci.n2Size * ci.gSize * cursor.m * cursor.n
    cursor.ready = pl.astype(1, pl.DT_INT64)


def locate_tnd_batch(ci, index, cursor, cuq, cuk):
    if cursor.ready == 0:
        load_tnd_batch_cursor(ci, cursor, cuq, cuk)
    while index < cursor.begin and cursor.batch > 0:
        previousEnd = cursor.begin
        cursor.batch = cursor.batch - 1
        load_tnd_batch_cursor(ci, cursor, cuq, cuk)
        count = cursor.end - cursor.begin
        cursor.begin = previousEnd - count
        cursor.end = previousEnd
    while index >= cursor.end and cursor.batch + 1 < ci.bSize:
        cursor.begin = cursor.end
        cursor.batch = cursor.batch + 1
        load_tnd_batch_cursor(ci, cursor, cuq, cuk)


def _is_block_valid_tnd(constInfo, index, cu_q_tensor, cu_kv_tensor, batch_cursor):
    """Variable-TND validity; aligns with AICPU DoFagTndSplit BEGIN/END."""
    if mask_mode == 0:
        return 1
    n2 = constInfo.n2Size
    g = constInfo.gSize
    locate_tnd_batch(constInfo, index, batch_cursor, cu_q_tensor, cu_kv_tensor)
    sq = batch_cursor.sq
    sk = batch_cursor.sk
    m = batch_cursor.m
    n = batch_cursor.n
    delta = index - batch_cursor.begin
    inGrid = pl.min(pl.max(n2 * g * m * n - delta, 0), 1)
    inGrid = inGrid * pl.min(pl.max(delta + 1, 0), 1)
    mn = pl.max(m * n, 1)
    gmn = g * mn
    bTail = delta % gmn
    gTail = bTail % mn
    s2o = gTail // pl.max(m, 1)
    s1o = gTail % pl.max(m, 1)
    if mask_mode == 3:
        s2EndLen = pl.min(pl.max(sk - sq + CUBE_BASEM * (s1o + 1), 0), sk)
        return inGrid * pl.min(pl.max(s2EndLen - CUBE_BASEN * s2o, 0), 1)
    maxD = constInfo.s1Size - constInfo.s2Size
    calcS1 = constInfo.s1Token - maxD + sq - sk
    calcS2 = constInfo.s2Token + maxD - sq + sk
    colL = CUBE_BASEN * s2o
    colOk = pl.min(pl.max(sk - colL, 0), 1)
    colR = pl.min(colL + CUBE_BASEN, sk)
    leftIP = pl.max(colL - calcS2, 0)
    overLeft = pl.min(pl.max(leftIP - sq, 0), 1)
    begin = (1 - overLeft) * (leftIP // CUBE_BASEM) + overLeft * m
    end = (pl.min(sq, pl.max(colR + calcS1, 0)) + CUBE_BASEM - 1) // CUBE_BASEM
    ge = pl.min(pl.max(s1o - begin + 1, 0), 1)
    lt = pl.min(pl.max(end - s1o, 0), 1)
    return inGrid * colOk * ge * lt


def tnd_sequence_length(cu_tensor, used_tensor, batch, has_used):
    begin = pl.astype(pl.getval(cu_tensor, batch), pl.DT_INT64)
    end = pl.astype(pl.getval(cu_tensor, batch + 1), pl.DT_INT64)
    length = pl.max(end - begin, 0)
    if has_used == 1:
        length = pl.astype(pl.getval(used_tensor, batch), pl.DT_INT64)
    return length


def _is_block_valid_tnd_dense(
    constInfo, index, cu_q_tensor, cu_kv_tensor, used_q_tensor, used_kv_tensor
):
    """Dense N1 task grid with per-batch real lengths; prunes empty blocks."""
    gDimTail = index % constInfo.s1oS2o
    s2o = gDimTail // constInfo.s1Outer
    s1o = gDimTail % constInfo.s1Outer
    bo = index // constInfo.n2GS1oS2o
    sq = tnd_sequence_length(cu_q_tensor, used_q_tensor, bo, constInfo.sequsedQOptional)
    sk = tnd_sequence_length(
        cu_kv_tensor, used_kv_tensor, bo, constInfo.sequsedKvOptional
    )
    s1Left = s1o * CUBE_BASEM
    s2Left = s2o * CUBE_BASEN
    rowOk = pl.min(pl.max(sq - s1Left, 0), 1)
    if mask_mode == 0:
        return rowOk * pl.min(pl.max(sk - s2Left, 0), 1)
    if mask_mode == 3:
        s2EndLen = pl.min(pl.max(sk - sq + CUBE_BASEM * (s1o + 1), 0), sk)
        return rowOk * pl.min(pl.max(s2EndLen - s2Left, 0), 1)
    m = (sq + CUBE_BASEM - 1) // CUBE_BASEM
    maxD = constInfo.s1Size - constInfo.s2Size
    calcS1 = constInfo.s1Token - maxD + sq - sk
    calcS2 = constInfo.s2Token + maxD - sq + sk
    colL = s2Left
    colOk = pl.min(pl.max(sk - colL, 0), 1)
    colR = pl.min(colL + CUBE_BASEN, sk)
    leftIP = pl.max(colL - calcS2, 0)
    overLeft = pl.min(pl.max(leftIP - sq, 0), 1)
    begin = (1 - overLeft) * (leftIP // CUBE_BASEM) + overLeft * m
    end = (pl.min(sq, pl.max(colR + calcS1, 0)) + CUBE_BASEM - 1) // CUBE_BASEM
    ge = pl.min(pl.max(s1o - begin + 1, 0), 1)
    lt = pl.min(pl.max(end - s1o, 0), 1)
    return rowOk * colOk * ge * lt


def _set_run_info_tnd_varlen(
    constInfo,
    runInfo,
    taskId,
    index,
    subIdx,
    localIdx,
    cu_q_tensor,
    cu_kv_tensor,
    batch_cursor,
):
    locate_tnd_batch(constInfo, index, batch_cursor, cu_q_tensor, cu_kv_tensor)
    w = batch_cursor.batch
    delta = index - batch_cursor.begin
    m = batch_cursor.m
    n = batch_cursor.n
    mn = m * n
    gmn = constInfo.gSize * mn
    runInfo.boIdx = w
    runInfo.n2oIdx = delta // gmn
    bTail = delta % gmn
    runInfo.goIdx = bTail // mn
    gTail = bTail % mn
    runInfo.s2oIdx = gTail // m
    runInfo.s1oIdx = gTail % m
    s1Real = pl.max(
        pl.min(CUBE_BASEM, batch_cursor.sq - runInfo.s1oIdx * CUBE_BASEM), 0
    )
    s2Real = pl.max(
        pl.min(CUBE_BASEN, batch_cursor.sk - runInfo.s2oIdx * CUBE_BASEN), 0
    )
    runInfo.s1RealSize = s1Real
    runInfo.s2RealSize = s2Real
    runInfo.s2RealSizeP8 = (s2Real + 7) // 8 * 8
    runInfo.halfS1RealSize = pl.max(
        pl.min(s1Real - subIdx * VECTOR_BASEM, VECTOR_BASEM), 0
    )
    runInfo.queryOffset = batch_cursor.qBase + runInfo.s1oIdx * CUBE_BASEM
    runInfo.keyOffset = batch_cursor.kvBase + runInfo.s2oIdx * CUBE_BASEN
    runInfo.keyOffsetLocal = runInfo.s2oIdx * CUBE_BASEN
    headQ = runInfo.n2oIdx * constInfo.gSize + runInfo.goIdx
    runInfo.idx0Q = 0
    runInfo.idx2Q = headQ
    runInfo.idx0KV = 0
    runInfo.idx2KV = runInfo.n2oIdx
    runInfo.tokenBaseQ = batch_cursor.qBase
    runInfo.tokenBaseKV = batch_cursor.kvBase
    runInfo.batchS1Len = batch_cursor.sq
    runInfo.batchS2Len = batch_cursor.sk
    rowBase = runInfo.queryOffset + subIdx * VECTOR_BASEM
    batchEndQ = runInfo.tokenBaseQ + runInfo.batchS1Len
    batchLoadBase = pl.max(
        pl.min(rowBase, batchEndQ - VECTOR_BASEM), runInfo.tokenBaseQ
    )
    tensorCapQ = pl.max(constInfo.t1Size - VECTOR_BASEM, 0)
    runInfo.loadBase = pl.min(batchLoadBase, tensorCapQ)
    runInfo.rowShift = rowBase - runInfo.loadBase
    runInfo.loadKV = 1
    runInfo.dkvAcc = 0
    runInfo.flushDkv = 1
    runInfo.directDkv = constInfo.directDkv
    runInfo.gIdx = index
    runInfo.dqFirst = 1
    runInfo.dqLast = 1


def apply_l0c_s2_tnd(runInfos, curInfo, taskId):
    if taskId == 0:
        curInfo.loadKV = 1
        curInfo.dkvAcc = 0
        curInfo.flushDkv = 1
        return
    prevR = runInfos[(taskId + 1) % 2]
    if (
        prevR.s2oIdx == curInfo.s2oIdx
        and prevR.boIdx == curInfo.boIdx
        and prevR.n2oIdx == curInfo.n2oIdx
    ):
        curInfo.loadKV = 0
        curInfo.dkvAcc = 1
        prevR.flushDkv = 0
    else:
        curInfo.loadKV = 1
        curInfo.dkvAcc = 0
        prevR.flushDkv = 1
    curInfo.flushDkv = 1


def set_run_info(
    constInfo,
    runInfo,
    taskId,
    index,
    subIdx,
    localIdx,
    cu_q_tensor,
    cu_kv_tensor,
    used_q_tensor,
    used_kv_tensor,
    batch_cursor,
):
    if layout == 1 and constInfo.tndVariable == 1:
        bDimTail = index % constInfo.n2GS1oS2o
        n2DimTail = bDimTail % constInfo.gS1oS2o
        gDimTail = index % constInfo.s1oS2o
        runInfo.boIdx = index // constInfo.n2GS1oS2o
        runInfo.n2oIdx = bDimTail // constInfo.gS1oS2o
        runInfo.goIdx = n2DimTail // constInfo.s1oS2o
        runInfo.s2oIdx = gDimTail // constInfo.s1Outer
        runInfo.s1oIdx = gDimTail % constInfo.s1Outer
        sq = tnd_sequence_length(
            cu_q_tensor, used_q_tensor, runInfo.boIdx, constInfo.sequsedQOptional
        )
        sk = tnd_sequence_length(
            cu_kv_tensor, used_kv_tensor, runInfo.boIdx, constInfo.sequsedKvOptional
        )
        runInfo.batchS1Len = sq
        runInfo.batchS2Len = sk
        s1Real = pl.max(
            pl.min(CUBE_BASEM, runInfo.batchS1Len - runInfo.s1oIdx * CUBE_BASEM), 0
        )
        s2Real = pl.max(
            pl.min(CUBE_BASEN, runInfo.batchS2Len - runInfo.s2oIdx * CUBE_BASEN), 0
        )
        runInfo.s1RealSize = s1Real
        runInfo.s2RealSize = s2Real
        runInfo.s2RealSizeP8 = (s2Real + 7) // 8 * 8
        runInfo.halfS1RealSize = pl.max(
            pl.min(s1Real - subIdx * VECTOR_BASEM, VECTOR_BASEM), 0
        )
        runInfo.tokenBaseQ = pl.astype(
            pl.getval(cu_q_tensor, runInfo.boIdx), pl.DT_INT64
        )
        runInfo.tokenBaseKV = pl.astype(
            pl.getval(cu_kv_tensor, runInfo.boIdx), pl.DT_INT64
        )
        runInfo.queryOffset = runInfo.tokenBaseQ + runInfo.s1oIdx * CUBE_BASEM
        runInfo.keyOffset = runInfo.tokenBaseKV + runInfo.s2oIdx * CUBE_BASEN
        runInfo.queryOffsetLocal = runInfo.s1oIdx * CUBE_BASEM
        runInfo.keyOffsetLocal = runInfo.s2oIdx * CUBE_BASEN
        headQ = runInfo.n2oIdx * constInfo.gSize + runInfo.goIdx
        runInfo.idx0Q = 0
        runInfo.idx2Q = headQ
        runInfo.idx0KV = 0
        runInfo.idx2KV = runInfo.n2oIdx
        rowBase = runInfo.queryOffset + subIdx * VECTOR_BASEM
        batchEndQ = runInfo.tokenBaseQ + runInfo.batchS1Len
        batchLoadBase = pl.max(
            pl.min(rowBase, batchEndQ - VECTOR_BASEM), runInfo.tokenBaseQ
        )
        tensorCapQ = pl.max(constInfo.t1Size - VECTOR_BASEM, 0)
        runInfo.loadBase = pl.min(batchLoadBase, tensorCapQ)
        runInfo.rowShift = rowBase - runInfo.loadBase
        runInfo.loadKV = 1
        runInfo.dkvAcc = 0
        runInfo.flushDkv = 1
        runInfo.gIdx = index
        runInfo.dqFirst = 1
        runInfo.dqLast = 1
        return
    bDimTail = index % constInfo.n2GS1oS2o
    n2DimTail = bDimTail % constInfo.gS1oS2o
    gDimTail = index % constInfo.s1oS2o
    runInfo.boIdx = index // constInfo.n2GS1oS2o
    runInfo.n2oIdx = bDimTail // constInfo.gS1oS2o
    runInfo.goIdx = n2DimTail // constInfo.s1oS2o
    runInfo.s2oIdx = gDimTail // constInfo.s1Outer
    runInfo.s1oIdx = gDimTail % constInfo.s1Outer
    sq = padded_sequence_length(
        used_q_tensor, runInfo.boIdx, constInfo.sequsedQOptional, constInfo.s1Size
    )
    sk = padded_sequence_length(
        used_kv_tensor, runInfo.boIdx, constInfo.sequsedKvOptional, constInfo.s2Size
    )
    runInfo.batchS1Len = sq
    runInfo.batchS2Len = sk
    s1Real = pl.min(CUBE_BASEM, sq - runInfo.s1oIdx * CUBE_BASEM)
    s2Real = pl.min(CUBE_BASEN, sk - runInfo.s2oIdx * CUBE_BASEN)
    runInfo.s1RealSize = s1Real
    runInfo.s2RealSize = s2Real
    # NZ C0 tail must be a multiple of 8; matmul N/K extents use this value.
    runInfo.s2RealSizeP8 = (s2Real + 7) // 8 * 8
    runInfo.halfS1RealSize = pl.max(
        pl.min(s1Real - subIdx * VECTOR_BASEM, VECTOR_BASEM), 0
    )
    runInfo.queryOffset = runInfo.s1oIdx * CUBE_BASEM
    runInfo.keyOffset = runInfo.s2oIdx * CUBE_BASEN
    runInfo.queryOffsetLocal = runInfo.queryOffset
    runInfo.keyOffsetLocal = runInfo.keyOffset
    headQ = runInfo.n2oIdx * constInfo.gSize + runInfo.goIdx
    runInfo.idx0Q = runInfo.boIdx * constInfo.coefB0Q + headQ * constInfo.coefN0
    runInfo.idx2Q = headQ * constInfo.coefN2
    runInfo.idx0KV = (
        runInfo.boIdx * constInfo.coefB0KV + runInfo.n2oIdx * constInfo.coefN0
    )
    runInfo.idx2KV = runInfo.n2oIdx * constInfo.coefN2
    rowBase = runInfo.queryOffset + subIdx * VECTOR_BASEM
    runInfo.loadBase = pl.max(pl.min(rowBase, constInfo.s1Size - VECTOR_BASEM), 0)
    runInfo.rowShift = rowBase - runInfo.loadBase
    runInfo.tokenBaseQ = 0
    runInfo.tokenBaseKV = 0
    runInfo.loadKV = 1
    runInfo.dkvAcc = 0
    runInfo.flushDkv = 1
    runInfo.directDkv = constInfo.directDkv
    runInfo.gIdx = index
    runInfo.dqFirst = 1
    runInfo.dqLast = 1


def set_stripe_info(constInfo, runInfo, stripe):
    """Per-stripe Vector addresses; queryOffset remains the 256-row task origin."""
    rowBase = runInfo.queryOffset + stripe * VECTOR_BASEM
    runInfo.halfS1RealSize = pl.min(
        runInfo.s1RealSize - stripe * VECTOR_BASEM, VECTOR_BASEM
    )
    if layout == 1 and constInfo.tndVariable == 1:
        batchEndQ = runInfo.tokenBaseQ + runInfo.batchS1Len
        batchLoadBase = pl.max(
            pl.min(rowBase, batchEndQ - VECTOR_BASEM), runInfo.tokenBaseQ
        )
        tensorCapQ = pl.max(constInfo.t1Size - VECTOR_BASEM, 0)
        runInfo.loadBase = pl.min(batchLoadBase, tensorCapQ)
    else:
        runInfo.loadBase = pl.max(pl.min(rowBase, constInfo.s1Size - VECTOR_BASEM), 0)
    runInfo.rowShift = rowBase - runInfo.loadBase


# Offsets match flash_attn_metadata/op_kernel_aicpu/arch92/
# flash_attn_grad_metadata_split_arch92.h. Entries are int32 elements, not bytes.
# ==================================================================
#  AICPU metadata 布局 —— 与 flash_attn_grad_metadata_split_arch92.h 对齐
# ==================================================================
# 修改metadata参数时，同步适配这里 118-123
META_VIEW_LEN = 1048576
META_HEAD_FAG_START_INDEX = 7
META_FAG_BLOCK_STARTS_OFFSET = 8
META_FAG_BLOCK_ENDS_OFFSET = 88
META_DQ_STARTS = 256
META_DQ_ENDS = 336
META_DKV_STARTS = 416
META_DKV_ENDS = 496
