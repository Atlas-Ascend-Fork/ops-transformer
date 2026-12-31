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


def set_bn2_dq_first(constInfo, runInfo):
    if constInfo.bn2DqFirstWrite == 1:
        runInfo.dqFirst = pl.min(pl.max(1 - runInfo.s2oIdx, 0), 1)
    else:
        runInfo.dqFirst = 1


def set_bn2_dkv_first(constInfo, runInfo):
    if constInfo.bn2DkvFirstWrite == 1:
        runInfo.dkvFirst = pl.min(pl.max(1 - runInfo.s1oIdx, 0), 1)
    else:
        runInfo.dkvFirst = 1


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
            constInfo,
            index,
            cu_q_tensor,
            cu_kv_tensor,
            used_q_tensor,
            used_kv_tensor,
            batch_cursor,
        )
    if constInfo.sequsedQOptional + constInfo.sequsedKvOptional > 0:
        return _is_block_valid_seqused_dense(
            constInfo, index, used_q_tensor, used_kv_tensor
        )
    if mask_mode == 0:
        return 1
    if layout == 1 and deter == 0 and mask_mode in (0, 3, 4):
        # TND 等长档 mask3/4 的逐点裁剪也按新序 walk 解码（见 set_run_info；
        # mask 0 已提前返回，此处实际是 3/4）。
        # 模恒等式: s1Outer | gS1o | gS1oS2o | n2GS1oS2o，故
        # s1o = index % s1Outer、s2o = (index % gS1oS2o) // gS1o，
        # 本处只需 (s2o, s1o)，共 2 mod + 1 mult + 1 div。
        gS1o = constInfo.gSize * constInfo.s1Outer
        s1o = index % constInfo.s1Outer
        s2o = (index % constInfo.gS1oS2o) // gS1o
    else:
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
    if layout == 1 and constInfo.tndVariable == 1 and mask_mode in (0, 3, 4):
        # TND 变长 0/3/4: 列界跳转支。逐索引公式 walk 在 mask3/4 下每索引
        # ~0.9us 标量链，换成按列一次列界 + 无效段解析跳转，
        # O(dense) -> O(valid + columns)。
        return _skip_invalid_tnd_coljump(
            constInfo,
            idx,
            blockEnd,
            cu_q_tensor,
            cu_kv_tensor,
            used_q_tensor,
            used_kv_tensor,
            batch_cursor,
        )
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


def _skip_invalid_tnd_coljump(
    constInfo,
    idx,
    blockEnd,
    cu_q_tensor,
    cu_kv_tensor,
    used_q_tensor,
    used_kv_tensor,
    batch_cursor,
):
    """列界跳转支: TND 变长 mask 0/3/4。

    同一列 (bo, s2o) 内有效 s1o 是连续区间 [lo, hi)——三模式公式都按列
    单调 (mask0: 行界, mask3: s2EndLen 随 s1o 单调增, mask4: band 的
    begin/end 本就是列界)。列界在 cursor 上缓存, 无效索引解析跳转:
    s1o < lo 跳到 lo, s1o >= hi 跳到下一列首。本树块序为旧序
    (b,n2,g,s2o,s1o)，解码同 _is_block_valid_tnd_dense；列界缓存键
    (bo,s2o) 不含 n2/g——有效性只依赖 (bo,s2o,s1o)，跨 n2/g 仍命中。
    """
    index = idx
    v = pl.astype(0, pl.DT_INT64)
    while v == 0:
        if deter == 0:
            # 新序 (b,n2,s2o,g,s1o): 列尾跳转落到同列下一个 g 子段首，跳转
            # 步长算术与旧序一致; 列界缓存键 (bo,s2o) 不含 n2/g，跨 g 仍命中。
            # 解码同 is_block_valid_i 用模恒等式（此处不需要 go）。
            gS1o = constInfo.gSize * constInfo.s1Outer
            s1o = index % constInfo.s1Outer
            s2o = (index % constInfo.gS1oS2o) // gS1o
        else:
            gDimTail = index % constInfo.s1oS2o
            s2o = gDimTail // constInfo.s1Outer
            s1o = gDimTail % constInfo.s1Outer
        bo = index // constInfo.n2GS1oS2o
        if bo != batch_cursor.dBo:
            batch_cursor.dBo = bo
            batch_cursor.dSq = tnd_sequence_length(
                cu_q_tensor, used_q_tensor, bo, constInfo.sequsedQOptional
            )
            batch_cursor.dSk = tnd_sequence_length(
                cu_kv_tensor, used_kv_tensor, bo, constInfo.sequsedKvOptional
            )
            if constInfo.sequsedQOptional == 0 and constInfo.sequsedKvOptional == 0:
                batch_cursor.batch = bo
                load_tnd_batch_cursor(
                    constInfo, batch_cursor, cu_q_tensor, cu_kv_tensor
                )
        sq = batch_cursor.dSq
        sk = batch_cursor.dSk
        colL = s2o * CUBE_BASEN
        if bo != batch_cursor.colBo or s2o != batch_cursor.colS2o:
            batch_cursor.colBo = bo
            batch_cursor.colS2o = s2o
            m = (sq + CUBE_BASEM - 1) // CUBE_BASEM
            colOk = pl.min(pl.max(sk - colL, 0), 1)
            lo = pl.astype(0, pl.DT_INT64)
            hi = pl.astype(0, pl.DT_INT64)
            if mask_mode == 0:
                # 旧: rowOk(s1o<m) * colOk -> 整列 [0,m) 或空
                lo = pl.astype(0, pl.DT_INT64)
                hi = m * colOk
            if mask_mode == 3:
                # 旧: s2EndLen = clamp(sk-sq+256*(s1o+1), 0, sk) > colL, 对 s1o
                # 单调 -> lo = floor((colL+sq-sk)/256) 钳 0; hi = m
                raw = colL + sq - sk
                qPos = pl.max(raw, 0) // CUBE_BASEM
                qNeg = (pl.max(-raw, 0) + CUBE_BASEM - 1) // CUBE_BASEM
                lo = pl.max(qPos - qNeg, 0) * colOk
                hi = m * colOk
            if mask_mode == 4:
                # 旧 band 公式逐点给出的就是列界, 原样转录
                maxD = constInfo.s1Size - constInfo.s2Size
                calcS1 = constInfo.s1Token - maxD + sq - sk
                calcS2 = constInfo.s2Token + maxD - sq + sk
                colR = pl.min(colL + CUBE_BASEN, sk)
                leftIP = pl.max(colL - calcS2, 0)
                overLeft = pl.min(pl.max(leftIP - sq, 0), 1)
                begin = (1 - overLeft) * (leftIP // CUBE_BASEM) + overLeft * m
                end = (
                    pl.min(sq, pl.max(colR + calcS1, 0)) + CUBE_BASEM - 1
                ) // CUBE_BASEM
                lo = begin * colOk
                hi = pl.min(end, m) * colOk
            batch_cursor.colLo = lo
            batch_cursor.colHi = hi
        lo = batch_cursor.colLo
        hi = batch_cursor.colHi
        belowLo = pl.min(pl.max(lo - s1o, 0), 1)
        aboveHi = pl.min(pl.max(s1o - hi + 1, 0), 1)
        valid = pl.max(1 - belowLo - aboveHi, 0)
        jumpUp = (lo - s1o) * belowLo
        jumpNext = (constInfo.s1Outer - s1o) * aboveHi
        nextIndex = index + jumpUp + jumpNext
        # W30 scan-jump: empty batch -> next batch; column past kv -> next n2.
        if deter == 0:
            colOkW = pl.min(pl.max(sk - colL, 0), 1)
            colDead = 1 - colOkW
            emptyBatch = 1 - pl.min(pl.max(sq, 0), 1) * pl.min(pl.max(sk, 0), 1)
            n2Tail = index % constInfo.gS1oS2o
            n2JumpIndex = index + (constInfo.gS1oS2o - n2Tail)
            batchTail = index % constInfo.n2GS1oS2o
            batchJumpIndex = index + (constInfo.n2GS1oS2o - batchTail)
            index = nextIndex * (1 - colDead) + n2JumpIndex * colDead
            index = index * (1 - emptyBatch) + batchJumpIndex * emptyBatch
            oor = pl.min(pl.max(index - blockEnd + 1, 0), 1)
            v = pl.min(valid * (1 - colDead) * (1 - emptyBatch) + oor, 1)
        else:
            index = nextIndex
            oor = pl.min(pl.max(index - blockEnd + 1, 0), 1)
            v = pl.min(valid + oor, 1)
    if index >= blockEnd:
        return pl.astype(-1, pl.DT_INT64)
    return pl.astype(index, pl.DT_INT64)


def kv_block_same(constInfo, ia, ib):
    """C++ isS2IdxNoChange 口径:两个块是否同 (bo, n2o, s2o)。

    dK/dV 按 KV head 共享、与 g 无关,续积/flush 判据不含 g 维。块网格为
    b -> n2 -> g -> s2o -> s1o;mask 剪枝会把 (g=k 尾, s2o) 与 (g=k+1 头, s2o)
    变成相邻有效块,此时必须判为可续积(否则 GQA+mask 下每 g 提前 flush 一次)。
    g==1 或与稠密相邻块相同时,结果与旧的 index//s1Outer 商判据一致。
    """
    aTail = ia % constInfo.n2GS1oS2o
    bTail = ib % constInfo.n2GS1oS2o
    aBo = ia // constInfo.n2GS1oS2o
    bBo = ib // constInfo.n2GS1oS2o
    aN2 = aTail // constInfo.gS1oS2o
    bN2 = bTail // constInfo.gS1oS2o
    aS2 = (ia % constInfo.s1oS2o) // constInfo.s1Outer
    bS2 = (ib % constInfo.s1oS2o) // constInfo.s1Outer
    return (aBo == bBo) * (aN2 == bN2) * (aS2 == bS2)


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
        dBo=pl.astype(-1, pl.DT_INT64),
        dSq=pl.astype(0, pl.DT_INT64),
        dSk=pl.astype(0, pl.DT_INT64),
        colBo=pl.astype(-1, pl.DT_INT64),
        colS2o=pl.astype(-1, pl.DT_INT64),
        colLo=pl.astype(0, pl.DT_INT64),
        colHi=pl.astype(0, pl.DT_INT64),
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
    constInfo,
    index,
    cu_q_tensor,
    cu_kv_tensor,
    used_q_tensor,
    used_kv_tensor,
    batch_cursor,
):
    """Dense N1 task grid with per-batch real lengths; prunes empty blocks.

    cu reads are memoized per batch: the dense grid is batch-major, so the
    (sq, sk) pair reloads only at batch boundaries instead of per index.
    无 seqused 时顺带经 load_tnd_batch_cursor 维护 cursor 的
    qBase/kvBase/ready，set_run_info 的复用支因此命中。
    """
    gDimTail = index % constInfo.s1oS2o
    s2o = gDimTail // constInfo.s1Outer
    s1o = gDimTail % constInfo.s1Outer
    bo = index // constInfo.n2GS1oS2o
    if bo != batch_cursor.dBo:
        batch_cursor.dBo = bo
        batch_cursor.dSq = tnd_sequence_length(
            cu_q_tensor, used_q_tensor, bo, constInfo.sequsedQOptional
        )
        batch_cursor.dSk = tnd_sequence_length(
            cu_kv_tensor, used_kv_tensor, bo, constInfo.sequsedKvOptional
        )
        if constInfo.sequsedQOptional == 0 and constInfo.sequsedKvOptional == 0:
            # 无 seqused 时顺带维护 cursor 的 qBase/kvBase/ready，
            # set_run_info 的复用支因此命中（省每 task ~4 次 GM 读）。
            batch_cursor.batch = bo
            load_tnd_batch_cursor(constInfo, batch_cursor, cu_q_tensor, cu_kv_tensor)
    sq = batch_cursor.dSq
    sk = batch_cursor.dSk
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
    set_bn2_dq_first(constInfo, runInfo)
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
    set_bn2_dq_first(constInfo, runInfo)
    if template == 1:
        set_bn2_dkv_first(constInfo, runInfo)
    runInfo.dqLast = 1


def apply_l0c_s2_tnd(runInfos, curInfo, taskId, kvRes):
    if taskId == 0:
        curInfo.loadKV = 1
        curInfo.dkvAcc = 0
        curInfo.flushDkv = 1
        return
    # 3 槽:cur=槽 (taskId+1)%3,prev=槽 taskId%3。
    # 同列判定只影响 dK/dV 累加(dkvAcc/flushDkv); K 常驻仅额外门控 loadKV。
    prevR = runInfos[taskId % 3]
    if (
        prevR.s2oIdx == curInfo.s2oIdx
        and prevR.boIdx == curInfo.boIdx
        and prevR.n2oIdx == curInfo.n2oIdx
    ):
        curInfo.dkvAcc = 1
        prevR.flushDkv = 0
        curInfo.loadKV = 0 if kvRes else 1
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
        runInfo.boIdx = index // constInfo.n2GS1oS2o
        runInfo.n2oIdx = bDimTail // constInfo.gS1oS2o
        if deter == 0 and mask_mode in (0, 3, 4):
            # GQA 列链重排: walk 为 (b,n2,s2o,g,s1o)，同一 (b,n2,s2o) 列的全部
            # g 头连续——K/V 每链装一次(kvRes)、dK/dV 在 L0C 跨 g 累加、链尾
            # 一次 flush(GQA 恒 atomicAdd;MHA gSize==1 时新序退化为旧序)。
            # 门控镜像 BuildTnd: mask 0/3/4 走 DoTndBalancedSplit 新序
            # (AICPU InitParams 拒绝其余 mask，python 旁路 _build 旧序)；
            # deter 档核上闭式 walk 保持旧序。
            if constInfo.gSize == 1:
                # MHA: g 维退化，go 恒 0，免 gS1o 链（省 1 mult + 1 div + 2 mod）。
                runInfo.s2oIdx = n2DimTail // constInfo.s1Outer
                runInfo.goIdx = 0
                runInfo.s1oIdx = n2DimTail % constInfo.s1Outer
            elif constInfo.s1Outer == 1 and constInfo.s2Outer == 1:
                # 单块列（3706 类）: s2o/s1o 恒 0，go 即列内尾值，免整条解码链。
                runInfo.s2oIdx = 0
                runInfo.goIdx = n2DimTail
                runInfo.s1oIdx = 0
            else:
                gS1o = constInfo.gSize * constInfo.s1Outer
                s2DimTail = n2DimTail % gS1o
                runInfo.s2oIdx = n2DimTail // gS1o
                runInfo.goIdx = s2DimTail // constInfo.s1Outer
                runInfo.s1oIdx = s2DimTail % constInfo.s1Outer
        else:
            gDimTail = index % constInfo.s1oS2o
            runInfo.goIdx = n2DimTail // constInfo.s1oS2o
            runInfo.s2oIdx = gDimTail // constInfo.s1Outer
            runInfo.s1oIdx = gDimTail % constInfo.s1Outer
        # 游走刚解析过的 cursor 已持有本批 sq/sk/qBase/kvBase（无 seqused 时），
        # 复用省每 task ~4 次 GM 标量读；seqused 在场（cursor 只缓存 cu 口径）
        # 或 cursor 未到本批时回退直读。
        if (
            constInfo.sequsedQOptional == 0
            and constInfo.sequsedKvOptional == 0
            and batch_cursor.ready == 1
            and batch_cursor.batch == runInfo.boIdx
        ):
            sq = pl.max(batch_cursor.sq, 0)
            sk = pl.max(batch_cursor.sk, 0)
            tokenBaseQ = batch_cursor.qBase
            tokenBaseKV = batch_cursor.kvBase
        else:
            sq = tnd_sequence_length(
                cu_q_tensor, used_q_tensor, runInfo.boIdx, constInfo.sequsedQOptional
            )
            sk = tnd_sequence_length(
                cu_kv_tensor,
                used_kv_tensor,
                runInfo.boIdx,
                constInfo.sequsedKvOptional,
            )
            tokenBaseQ = pl.astype(pl.getval(cu_q_tensor, runInfo.boIdx), pl.DT_INT64)
            tokenBaseKV = pl.astype(pl.getval(cu_kv_tensor, runInfo.boIdx), pl.DT_INT64)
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
        runInfo.tokenBaseQ = tokenBaseQ
        runInfo.tokenBaseKV = tokenBaseKV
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
        runInfo.dqFirst = 0
        runInfo.dqLast = 0
        if constInfo.bn2DqFirstWrite == 1:
            # BN2 multi dense: only S2Outer==0 overwrites dQ, later ones AtomicAdd.
            runInfo.dqFirst = pl.min(pl.max(1 - runInfo.s2oIdx, 0), 1)
        if template == 1:
            set_bn2_dkv_first(constInfo, runInfo)
        return
    bDimTail = index % constInfo.n2GS1oS2o
    n2DimTail = bDimTail % constInfo.gS1oS2o
    runInfo.boIdx = index // constInfo.n2GS1oS2o
    runInfo.n2oIdx = bDimTail // constInfo.gS1oS2o
    if layout == 1 and deter == 0 and mask_mode in (0, 3, 4):
        # TND 等长档(含 BSND 视图)与变长档同一新序 walk，门控同变长分支
        # (镜像 BuildTnd: mask 0/3/4 新序，BSND/旁路 mask1/2 保持旧序)。
        if constInfo.gSize == 1:
            # MHA: g 维退化，go 恒 0，免 gS1o 链（省 1 mult + 1 div + 2 mod）。
            runInfo.s2oIdx = n2DimTail // constInfo.s1Outer
            runInfo.goIdx = 0
            runInfo.s1oIdx = n2DimTail % constInfo.s1Outer
        elif constInfo.s1Outer == 1 and constInfo.s2Outer == 1:
            # 单块列（3706 类）: s2o/s1o 恒 0，go 即列内尾值，免整条解码链。
            runInfo.s2oIdx = 0
            runInfo.goIdx = n2DimTail
            runInfo.s1oIdx = 0
        else:
            gS1o = constInfo.gSize * constInfo.s1Outer
            s2DimTail = n2DimTail % gS1o
            runInfo.s2oIdx = n2DimTail // gS1o
            runInfo.goIdx = s2DimTail // constInfo.s1Outer
            runInfo.s1oIdx = s2DimTail % constInfo.s1Outer
    else:
        gDimTail = index % constInfo.s1oS2o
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
    # Sole-writer plain-store flags (TND): a dQ row is owned by one task
    # iff the batch has a single s2 tile; a dK/dV row iff a single s1 tile.
    runInfo.dqFirst = 0
    if runInfo.s2oIdx == 0 and runInfo.batchS2Len <= CUBE_BASEN:
        runInfo.dqFirst = 1
    runInfo.dqLast = 0
    if runInfo.s1oIdx == 0 and runInfo.batchS1Len <= CUBE_BASEM:
        runInfo.dqLast = 1
    if constInfo.bn2DqFirstWrite == 1:
        # BN2 multi dense: only S2Outer==0 overwrites dQ, later ones AtomicAdd.
        runInfo.dqFirst = pl.min(pl.max(1 - runInfo.s2oIdx, 0), 1)
    if template == 1:
        set_bn2_dkv_first(constInfo, runInfo)


def set_run_info_vec(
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
    """Vector-only task descriptor: skips cube-side flags/offsets and stripe-address fields."""
    if layout == 1 and constInfo.tndVariable == 1:
        bDimTail = index % constInfo.n2GS1oS2o
        n2DimTail = bDimTail % constInfo.gS1oS2o
        runInfo.boIdx = index // constInfo.n2GS1oS2o
        runInfo.n2oIdx = bDimTail // constInfo.gS1oS2o
        if deter == 0 and mask_mode in (0, 3, 4):
            # 新序(b n2 s2o g s1o)与Cube侧set_run_info及AICPU DoTndBalancedSplit的切分序一致
            if constInfo.gSize == 1:
                runInfo.s2oIdx = n2DimTail // constInfo.s1Outer
                runInfo.goIdx = 0
                runInfo.s1oIdx = n2DimTail % constInfo.s1Outer
            elif constInfo.s1Outer == 1 and constInfo.s2Outer == 1:
                runInfo.s2oIdx = 0
                runInfo.goIdx = n2DimTail
                runInfo.s1oIdx = 0
            else:
                gS1o = constInfo.gSize * constInfo.s1Outer
                s2DimTail = n2DimTail % gS1o
                runInfo.s2oIdx = n2DimTail // gS1o
                runInfo.goIdx = s2DimTail // constInfo.s1Outer
                runInfo.s1oIdx = s2DimTail % constInfo.s1Outer
        else:
            gDimTail = index % constInfo.s1oS2o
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
        return
    bDimTail = index % constInfo.n2GS1oS2o
    n2DimTail = bDimTail % constInfo.gS1oS2o
    runInfo.boIdx = index // constInfo.n2GS1oS2o
    runInfo.n2oIdx = bDimTail // constInfo.gS1oS2o
    if layout == 1 and deter == 0 and mask_mode in (0, 3, 4):
        # TND 等长档(含 BSND 视图)与变长档同一新序 walk，门控同变长分支
        # (镜像 BuildTnd: mask 0/3/4 新序，BSND/旁路 mask1/2 保持旧序)。
        if constInfo.gSize == 1:
            runInfo.s2oIdx = n2DimTail // constInfo.s1Outer
            runInfo.goIdx = 0
            runInfo.s1oIdx = n2DimTail % constInfo.s1Outer
        elif constInfo.s1Outer == 1 and constInfo.s2Outer == 1:
            runInfo.s2oIdx = 0
            runInfo.goIdx = n2DimTail
            runInfo.s1oIdx = 0
        else:
            gS1o = constInfo.gSize * constInfo.s1Outer
            s2DimTail = n2DimTail % gS1o
            runInfo.s2oIdx = n2DimTail // gS1o
            runInfo.goIdx = s2DimTail // constInfo.s1Outer
            runInfo.s1oIdx = s2DimTail % constInfo.s1Outer
    else:
        gDimTail = index % constInfo.s1oS2o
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
    runInfo.tokenBaseQ = 0
    runInfo.tokenBaseKV = 0
    if constInfo.bn2DqFirstWrite == 1:
        runInfo.dqFirst = pl.min(pl.max(1 - runInfo.s2oIdx, 0), 1)
    else:
        runInfo.dqFirst = 1


def set_stripe_half(constInfo, runInfo, stripe):
    runInfo.halfS1RealSize = pl.min(
        runInfo.s1RealSize - stripe * VECTOR_BASEM, VECTOR_BASEM
    )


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


# ==================================================================
#  Legacy arch92 TND column swizzle (old q19/q21 implementation)
# ==================================================================


def init_tnd_swz_cursor(coreIdx):
    return pl.struct(
        "FagTndSwzCursor",
        rank=coreIdx,
        b=pl.astype(0, pl.DT_INT64),
        n2=pl.astype(0, pl.DT_INT64),
        s2o=pl.astype(0, pl.DT_INT64),
        lo=pl.astype(0, pl.DT_INT64),
        hi=pl.astype(0, pl.DT_INT64),
        it=pl.astype(0, pl.DT_INT64),
        ntiles=pl.astype(0, pl.DT_INT64),
    )


def _swz_prefix(meta, fagOff, idx):
    # prefix entries are nonnegative; slot B stores -total (abs recovers total)
    v = pl.astype(pl.getval(meta, fagOff + META_TND_PREFIX + idx), pl.DT_INT64)
    return pl.max(v, -v)


def tnd_col_range(constInfo, sq, sk, s2o):
    m = (sq + CUBE_BASEM - 1) // CUBE_BASEM
    colL = s2o * CUBE_BASEN
    colOk = pl.min(pl.max(sk - colL, 0), 1)
    if mask_mode == 0:
        lo = pl.astype(0, pl.DT_INT64)
        hi = m * colOk
    elif mask_mode == 3:
        raw = colL + sq - sk
        qPos = pl.max(raw, 0) // CUBE_BASEM
        qNeg = (pl.max(-raw, 0) + CUBE_BASEM - 1) // CUBE_BASEM
        lo = pl.max(qPos - qNeg, 0) * colOk
        hi = m * colOk
    else:
        maxD = constInfo.s1Size - constInfo.s2Size
        calcS1 = constInfo.s1Token - maxD + sq - sk
        calcS2 = constInfo.s2Token + maxD - sq + sk
        colR = pl.min(colL + CUBE_BASEN, sk)
        leftIP = pl.max(colL - calcS2, 0)
        overLeft = pl.min(pl.max(leftIP - sq, 0), 1)
        begin = (1 - overLeft) * (leftIP // CUBE_BASEM) + overLeft * m
        end = (pl.min(sq, pl.max(colR + calcS1, 0)) + CUBE_BASEM - 1) // CUBE_BASEM
        lo = begin * colOk
        hi = pl.min(end, m) * colOk
    return lo, hi


def tnd_swz_next(
    constInfo,
    meta,
    fagOff,
    coreNum,
    totalCols,
    swzCur,
    cuQ,
    cuKv,
    usedQ,
    usedKv,
):
    """A6-style cyclic column schedule: rank = core + round*coreNum.

    Each physical column (b,n2,s2o) emits valid s1o tiles with g innermost.
    Metadata's TND_STARTS prefix array maps column rank -> batch.
    """
    B = constInfo.bSize
    gSafe = pl.max(constInfo.gSize, 1)
    n2Safe = pl.max(constInfo.n2Size, 1)
    while swzCur.it >= swzCur.ntiles and swzCur.rank < totalCols:
        rank = swzCur.rank
        swzCur.rank = rank + coreNum
        loB = pl.astype(0, pl.DT_INT64)
        hiB = B
        while loB < hiB:
            mid = (loB + hiB) // 2
            pMid = _swz_prefix(meta, fagOff, mid + 1)
            if pMid <= rank:
                loB = mid + 1
            else:
                hiB = mid
        b = loB
        pb = _swz_prefix(meta, fagOff, b)
        pb1 = _swz_prefix(meta, fagOff, b + 1)
        validS2 = pl.max((pb1 - pb) // n2Safe, 1)
        local = rank - pb
        n2 = local // validS2
        ordinal = local - n2 * validS2
        if mask_mode == 0:
            shift = pl.astype(0, pl.DT_INT64)
        else:
            shift = (b * 3 + n2 * 7) % validS2
        targetOrd = (ordinal + shift) % validS2
        sq = tnd_sequence_length(cuQ, usedQ, b, constInfo.sequsedQOptional)
        sk = tnd_sequence_length(cuKv, usedKv, b, constInfo.sequsedKvOptional)
        if mask_mode == 4:
            s2o = pl.astype(0, pl.DT_INT64)
            rem = targetOrd
            found = pl.astype(0, pl.DT_INT64)
            s2Out = (sk + CUBE_BASEN - 1) // CUBE_BASEN
            while s2o < s2Out and found == 0:
                clo, chi = tnd_col_range(constInfo, sq, sk, s2o)
                has = pl.min(pl.max(chi - clo, 0), 1)
                hit = has * pl.min(pl.max(1 - rem, 0), 1)
                found = hit
                rem = rem - has * (1 - hit)
                s2o = s2o + (1 - hit)
            s2o = pl.min(s2o, pl.max(s2Out - 1, 0))
        else:
            s2o = targetOrd
        clo, chi = tnd_col_range(constInfo, sq, sk, s2o)
        swzCur.b = b
        swzCur.n2 = n2
        swzCur.s2o = s2o
        swzCur.lo = clo
        swzCur.hi = chi
        swzCur.it = pl.astype(0, pl.DT_INT64)
        swzCur.ntiles = pl.max(chi - clo, 0) * gSafe
    index = pl.astype(-1, pl.DT_INT64)
    if swzCur.it < swzCur.ntiles:
        it = swzCur.it
        gi = it % gSafe
        s1o = swzCur.lo + it // gSafe
        index = (
            swzCur.b * constInfo.n2GS1oS2o
            + swzCur.n2 * constInfo.gS1oS2o
            + swzCur.s2o * (constInfo.gSize * constInfo.s1Outer)
            + gi * constInfo.s1Outer
            + s1o
        )
        swzCur.it = it + 1
    return pl.astype(index, pl.DT_INT64)


# ==================================================================
#  BN2GS1S2 swizzle scheduling (ported from AscendC arch92)
# ==================================================================
SWZ_MIN_S1 = 16384
SWZ_BASE_BLOCKS = 8
SWZ_M_SIZE = 32768
SWZ_N_SIZE = 32768
SWZ_CONT_BLOCKS = 16
SWZ_MAX_CONT_BLOCKS = 8


def _swz_fdiv(x, y):
    """Floor division for y > 0 (C++ FloorDivSigned semantics)."""
    pos = pl.max(x, 0) // y
    neg = -((pl.max(-x, 0) + y - 1) // y)
    return pos * pl.min(pl.max(x + 1, 0), 1) + neg * pl.min(pl.max(-x, 0), 1)


def _swz_cdiv(x, y):
    return -_swz_fdiv(-x, y)


def _swz_isqrt(n):
    out = 0
    if n > 0:
        x = n
        y = (x + 1) // 2
        while y < x:
            x = y
            y = (x + n // x) // 2
        out = x
    return out


def _swz_arith_prefix(count, first, diff):
    total = 0
    if count > 0:
        total = count * (2 * first + (count - 1) * diff) // 2
    return total


def _swz_solve_offset(compactIdx, first, diff, length):
    if length <= 1:
        return 0
    lo = 0
    hi = length
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _swz_arith_prefix(mid, first, diff) <= compactIdx:
            lo = mid
        else:
            hi = mid
    return pl.min(lo, length - 1)


def init_nontnd_swizzle_cursor():
    return pl.struct(
        "FagNonTndSwizzleCursor",
        lastLoop=pl.astype(-1, pl.DT_INT64),
        lastIndex=pl.astype(-1, pl.DT_INT64),
        valid=pl.astype(0, pl.DT_INT64),
        round=pl.astype(0, pl.DT_INT64),
        innerTile=pl.astype(0, pl.DT_INT64),
        causalColumnPairRank=pl.astype(0, pl.DT_INT64),
        causalColumnRowPhase=pl.astype(0, pl.DT_INT64),
        causalSecondColumn=pl.astype(0, pl.DT_INT64),
    )


def init_tnd_swizzle_cursor():
    return pl.struct(
        "FagTndSwizzleCursor",
        lastLoop=pl.astype(-1, pl.DT_INT64),
        lastIndex=pl.astype(-1, pl.DT_INT64),
        valid=pl.astype(0, pl.DT_INT64),
        bIdx=pl.astype(0, pl.DT_INT64),
        n2Idx=pl.astype(0, pl.DT_INT64),
        s2Idx=pl.astype(0, pl.DT_INT64),
        sq=pl.astype(0, pl.DT_INT64),
        sk=pl.astype(0, pl.DT_INT64),
        m=pl.astype(0, pl.DT_INT64),
        n=pl.astype(0, pl.DT_INT64),
        beginS1=pl.astype(0, pl.DT_INT64),
        endS1=pl.astype(0, pl.DT_INT64),
        globalTaskRank=pl.astype(0, pl.DT_INT64),
        innerTileIdx=pl.astype(0, pl.DT_INT64),
        validLo=pl.astype(0, pl.DT_INT64),
        validHi=pl.astype(0, pl.DT_INT64),
    )


def _swz_legacy_group(constInfo, sched, loopIdx):
    maxCont = SWZ_MAX_CONT_BLOCKS
    if constInfo.s1Size >= SWZ_MIN_S1:
        maxCont = (constInfo.s1Size // SWZ_MIN_S1) * SWZ_BASE_BLOCKS
    isDenseMask = (mask_mode == 0) or (constInfo.sparseType == 0)
    if (
        isDenseMask and constInfo.s1Size > SWZ_M_SIZE and constInfo.s2Size > SWZ_N_SIZE
    ) or (
        (not isDenseMask)
        and constInfo.sparseType == 1
        and constInfo.s1Size > SWZ_M_SIZE
    ):
        maxCont = SWZ_CONT_BLOCKS
    cont = pl.min(pl.max(sched.maxValidBBLen, 1), maxCont)
    groupIdx = loopIdx // cont
    innerIdx = loopIdx % cont
    globalIdx = constInfo.coreNum * cont * groupIdx + sched.cBlockIdx * cont + innerIdx
    totalPerBatch = pl.max(constInfo.totalPerBatchNum, 1)
    bIdx = globalIdx // totalPerBatch
    heads = constInfo.bSize * constInfo.n2Size * constInfo.gSize
    out = pl.astype(-1, pl.DT_INT64)
    if bIdx < heads:
        gDimTail = globalIdx % totalPerBatch
        m = constInfo.s1Outer
        n = constInfo.s2Outer
        s2Idx = 0
        s1Idx = 0
        if isDenseMask:
            s2Idx = gDimTail // m
            s1Idx = gDimTail % m
        elif constInfo.sparseType == 1:
            if mask_mode == 3 and constInfo.s1Size < constInfo.s2Size:
                rectEnd = (
                    CUBE_BASEM - 1 + constInfo.s2Size - constInfo.s1Size
                ) // CUBE_BASEN
                if rectEnd < 0:
                    rectEnd = -1
                rectEndClamp = pl.min(rectEnd, n - 1)
                rectBlocks = (rectEndClamp + 1) * m
                if rectEndClamp >= 0 and gDimTail < rectBlocks:
                    s2Idx = gDimTail // m
                    s1Idx = gDimTail % m
                else:
                    gRem = gDimTail - rectBlocks
                    triStart = rectEndClamp + 1
                    s0 = (
                        triStart * CUBE_BASEN
                        - constInfo.s2Size
                        + constInfo.s1Size
                        + CUBE_BASEM
                    ) // CUBE_BASEM - 1
                    s0 = pl.max(s0, 0)
                    pairNum = (n - triStart) // 2
                    c = 2 * (m - s0)
                    disc = (c + 1) * (c + 1) - 4 * gRem
                    q = _swz_fdiv((c + 1) - _swz_isqrt(pl.max(disc, 0)), 2)
                    q = pl.min(pl.max(q, 0), pairNum)
                    corr = 0
                    while corr < 3:
                        prefix = q * (c - q + 1)
                        if q > 0 and prefix > gRem:
                            q = q - 1
                        elif q < pairNum and (q + 1) * (c - q) <= gRem:
                            q = q + 1
                        else:
                            corr = 3
                        corr = corr + 1
                    local = gRem - q * (c - q + 1)
                    colH = m - s0 - q
                    if local < colH:
                        s2Idx = triStart + 2 * q
                        s1Idx = s0 + q + local
                    else:
                        s2Idx = triStart + 2 * q + 1
                        s1Idx = s0 + q + (local - colH)
            else:
                q = _swz_fdiv(
                    (2 * m + 1)
                    - _swz_isqrt(pl.max((2 * m + 1) * (2 * m + 1) - 4 * gDimTail, 0)),
                    2,
                )
                pairNum = n // 2
                q = pl.min(pl.max(q, 0), pairNum)
                while 2 * (q + 1) <= (n - 2) and (q + 1) * (2 * m - q) <= gDimTail:
                    q = q + 1
                while q > 0 and q * (2 * m + 1 - q) > gDimTail:
                    q = q - 1
                off = gDimTail - q * (2 * m + 1 - q)
                colH = pl.max(m - q, 1)
                parity = off // colH
                s2Idx = 2 * q + parity
                s1Idx = q + off % colH
        elif constInfo.sparseType == 2:
            validS2Outer = _swz_cdiv(constInfo.s1Size + constInfo.s2Token, CUBE_BASEN)
            validS2Outer = pl.min(pl.max(validS2Outer, 0), n)
            hasS2Tail = 1 if (constInfo.s2Size % CUBE_BASEN) != 0 else 0
            regularS2Outer = n - hasS2Tail
            regularValid = pl.min(validS2Outer, regularS2Outer)
            bandIdx = gDimTail
            decoded = 0
            parity = 0
            while parity < 2 and decoded == 0:
                parityColNum = 0
                if parity == 0:
                    parityColNum = (regularValid + 1) // 2
                else:
                    parityColNum = regularValid // 2
                if parityColNum > 0:
                    a = _swz_fdiv(parity * CUBE_BASEN - constInfo.s2Token, CUBE_BASEM)
                    b = _swz_cdiv(
                        (parity + 1) * CUBE_BASEN + constInfo.s1Token, CUBE_BASEM
                    )
                    width = b - a
                    if width > 0:
                        shape = 0
                        while shape < 3 and decoded == 0:
                            segBegin = 0
                            segEnd = -1
                            firstH = 0
                            diff = 0
                            if shape == 0:
                                segBegin = 1 - b
                                if width <= constInfo.s1Outer:
                                    segEnd = -a - 1
                                else:
                                    segEnd = constInfo.s1Outer - b - 1
                                firstH = pl.max(segBegin, 0) + b
                                diff = 1
                            elif shape == 1:
                                if width <= constInfo.s1Outer:
                                    segBegin = -a
                                    segEnd = constInfo.s1Outer - b
                                    firstH = width
                                else:
                                    segBegin = constInfo.s1Outer - b
                                    segEnd = -a
                                    firstH = constInfo.s1Outer
                                diff = 0
                            else:
                                if width <= constInfo.s1Outer:
                                    segBegin = constInfo.s1Outer - b + 1
                                else:
                                    segBegin = 1 - a
                                segEnd = constInfo.s1Outer - a - 1
                                firstH = constInfo.s1Outer - pl.max(segBegin, 0) - a
                                diff = -1
                            segBegin = pl.max(segBegin, 0)
                            segEnd = pl.min(segEnd, parityColNum - 1)
                            segCount = 0
                            if segEnd >= segBegin:
                                segCount = segEnd - segBegin + 1
                            segBlocks = 0
                            if segCount > 0 and firstH > 0:
                                segBlocks = _swz_arith_prefix(segCount, firstH, diff)
                            if bandIdx >= segBlocks:
                                bandIdx = bandIdx - segBlocks
                            else:
                                localK = _swz_solve_offset(
                                    bandIdx, firstH, diff, segCount
                                )
                                k = segBegin + localK
                                off = bandIdx - _swz_arith_prefix(localK, firstH, diff)
                                beginRow = pl.min(pl.max(k + a, 0), constInfo.s1Outer)
                                s1Idx = beginRow + off
                                s2Idx = 2 * k + parity
                                decoded = 1
                            shape = shape + 1
                parity = parity + 1
            if decoded == 0 and hasS2Tail == 1 and n - 1 < validS2Outer:
                tailS2Idx = n - 1
                tailBegin = pl.min(
                    pl.max(
                        _swz_fdiv(
                            tailS2Idx * CUBE_BASEN - constInfo.s2Token,
                            CUBE_BASEM,
                        ),
                        0,
                    ),
                    constInfo.s1Outer,
                )
                tailAlign64 = _swz_cdiv(constInfo.s2Size, 64) * 64
                tailEnd = pl.min(
                    pl.max(
                        _swz_cdiv(tailAlign64 + constInfo.s1Token, CUBE_BASEM),
                        0,
                    ),
                    constInfo.s1Outer,
                )
                tailHeight = tailEnd - tailBegin
                if bandIdx < tailHeight:
                    s1Idx = tailBegin + bandIdx
                    s2Idx = tailS2Idx
                    decoded = 1
            if decoded == 0:
                out = pl.astype(-1, pl.DT_INT64)
            else:
                out = (
                    bIdx * constInfo.s1Outer * constInfo.s2Outer
                    + s2Idx * constInfo.s1Outer
                    + s1Idx
                )
        else:
            out = (
                bIdx * constInfo.s1Outer * constInfo.s2Outer
                + s2Idx * constInfo.s1Outer
                + s1Idx
            )
        if constInfo.sparseType != 2:
            out = (
                bIdx * constInfo.s1Outer * constInfo.s2Outer
                + s2Idx * constInfo.s1Outer
                + s1Idx
            )
    return out


def _swz_nontnd_column_next(constInfo, sched, cur):
    active = pl.max(sched.swzActiveCore, 1)
    cBlock = sched.cBlockIdx
    rank = cur.round * active + cBlock
    n = constInfo.s2Outer
    heads = constInfo.bSize * constInfo.n2Size
    denseMode = (
        1
        if (
            (mask_mode == 0 or constInfo.sparseType == 0)
            and constInfo.s1Size >= SWZ_M_SIZE
        )
        else 0
    )
    pairColumns = (n + 1) // 2
    pairTasks = heads * pairColumns if denseMode == 0 else heads * n
    idx = pl.astype(-1, pl.DT_INT64)
    valid = 1
    if cBlock >= sched.swzActiveCore or rank >= pairTasks:
        valid = 0
    if valid == 1:
        if denseMode == 1:
            s2Idx = rank % n
            head = rank // n
            beginS1 = 0
        else:
            # 同 head 内配对 (j, n-1-j)，对齐 metadata 的 causal 均衡分核。
            head = rank // pairColumns
            s2Idx = rank % pairColumns
            beginS1 = s2Idx * CUBE_BASEN // CUBE_BASEM
        groups = constInfo.gSize
        firstTileNum = (constInfo.s1Outer - beginS1) * groups
        tileNum = firstTileNum
        innerTile = cur.innerTile
        if denseMode == 0:
            secondColumn = n - 1 - s2Idx
            if secondColumn != s2Idx:
                secondBegin = secondColumn * CUBE_BASEN // CUBE_BASEM
                tileNum = tileNum + (constInfo.s1Outer - secondBegin) * groups
                if innerTile >= firstTileNum:
                    s2Idx = secondColumn
                    beginS1 = secondBegin
                    innerTile = innerTile - firstTileNum
        if firstTileNum > 0 and groups > 0:
            bo = head // constInfo.n2Size
            n2o = head % constInfo.n2Size
            go = innerTile % groups
            s1o = beginS1 + innerTile // groups
            idx = (
                ((bo * constInfo.n2Size + n2o) * constInfo.gSize + go) * n + s2Idx
            ) * constInfo.s1Outer + s1o
            cur.innerTile = cur.innerTile + 1
            if cur.innerTile == tileNum:
                cur.innerTile = 0
                cur.round = cur.round + 1
    return idx


def _swz_column_swizzle(constInfo, sched, cur, loopIdx):
    m = constInfo.s1Outer
    n = constInfo.s2Outer
    coreNum = constInfo.coreNum
    flatBatchCount = constInfo.bSize * constInfo.n2Size * constInfo.gSize
    cBlock = sched.cBlockIdx
    denseOn = (
        (mask_mode == 0 or constInfo.sparseType == 0)
        and constInfo.s1Size >= SWZ_M_SIZE
        and constInfo.s2Size >= SWZ_N_SIZE
    )
    flatBatchIdx = 0
    s1Idx = 0
    s2Idx = 0
    idx = pl.astype(-1, pl.DT_INT64)
    ok = 1
    if denseOn:
        flatColumn = (loopIdx // m) * coreNum + cBlock
        if flatColumn >= flatBatchCount * n:
            ok = 0
        else:
            flatBatchIdx = flatColumn // n
            s2Idx = flatColumn % n
            s1Idx = (s2Idx + loopIdx % m) % m
    elif n % 2 == 0:
        virtualHeight = m + 1
        pairColumnCount = (flatBatchCount // 2) * n
        ownedPairColumns = 0
        if pairColumnCount > cBlock:
            ownedPairColumns = (pairColumnCount - 1 - cBlock) // coreNum + 1
        pairedTaskCount = ownedPairColumns * virtualHeight
        if loopIdx < pairedTaskCount:
            virtualColumn = (loopIdx // virtualHeight) * coreNum + cBlock
            column = virtualColumn % n
            row = (column + loopIdx % virtualHeight) % virtualHeight
            firstHeight = m - column // 2
            if d_align == 192 and constInfo.dSize == 192 and constInfo.dvSize == 128:
                phase = loopIdx % virtualHeight
                if phase < firstHeight:
                    row = (column + phase) % firstHeight
                else:
                    row = firstHeight + (column + phase - firstHeight) % (
                        virtualHeight - firstHeight
                    )
            flatBatchIdx = (virtualColumn // n) * 2
            if row < firstHeight:
                s2Idx = column
                s1Idx = column // 2 + row
            else:
                flatBatchIdx = flatBatchIdx + 1
                s2Idx = n - 1 - column
                s1Idx = s2Idx // 2 + row - firstHeight
        else:
            if flatBatchCount % 2 == 0:
                ok = 0
            else:
                ownerStart = pairColumnCount % coreNum
                residue = (cBlock - ownerStart + coreNum) % coreNum
                if residue >= n:
                    ok = 0
                else:
                    columnCount = (n - 1 - residue) // coreNum + 1
                    task = loopIdx - pairedTaskCount
                    left = 0
                    right = columnCount + 1
                    while left + 1 < right:
                        middle = (left + right) // 2
                        oddCount = 0
                        if coreNum % 2 == 0:
                            oddCount = middle * (residue % 2)
                        else:
                            oddCount = middle // 2 + (middle % 2) * (residue % 2)
                        rowSum = (
                            middle * residue
                            + coreNum * middle * (middle - 1) // 2
                            - oddCount
                        ) // 2
                        prefix = middle * m - rowSum
                        if prefix <= task:
                            left = middle
                        else:
                            right = middle
                    if left == columnCount:
                        ok = 0
                    else:
                        oddCount = 0
                        if coreNum % 2 == 0:
                            oddCount = left * (residue % 2)
                        else:
                            oddCount = left // 2 + (left % 2) * (residue % 2)
                        rowSum = (
                            left * residue + coreNum * left * (left - 1) // 2 - oddCount
                        ) // 2
                        prefix = left * m - rowSum
                        s2Idx = residue + left * coreNum
                        s1Idx = s2Idx // 2 + task - prefix
                        flatBatchIdx = flatBatchCount - 1
    else:
        pairsPerBatch = (n + 1) // 2
        if loopIdx == 0:
            cur.causalColumnPairRank = cBlock
            cur.causalColumnRowPhase = 0
            cur.causalSecondColumn = 0
        if cur.causalColumnPairRank >= flatBatchCount * pairsPerBatch:
            ok = 0
        else:
            flatBatchIdx = cur.causalColumnPairRank // pairsPerBatch
            lowColumn = cur.causalColumnPairRank % pairsPerBatch
            highColumn = n - 1 - lowColumn
            s2Idx = lowColumn
            if cur.causalSecondColumn != 0:
                s2Idx = highColumn
            firstRow = s2Idx * CUBE_BASEN // CUBE_BASEM
            columnHeight = pl.max(m - firstRow, 1)
            s1Idx = firstRow + (s2Idx + cur.causalColumnRowPhase) % columnHeight
            cur.causalColumnRowPhase = cur.causalColumnRowPhase + 1
            if cur.causalColumnRowPhase == columnHeight:
                cur.causalColumnRowPhase = 0
                if cur.causalSecondColumn == 0 and lowColumn != highColumn:
                    cur.causalSecondColumn = 1
                else:
                    cur.causalSecondColumn = 0
                    cur.causalColumnPairRank = cur.causalColumnPairRank + coreNum
    if ok == 1:
        n2G = constInfo.n2Size * constInfo.gSize
        bo = flatBatchIdx // n2G
        batchTail = flatBatchIdx % n2G
        n2o = batchTail // constInfo.gSize
        go = batchTail % constInfo.gSize
        idx = (
            ((bo * constInfo.n2Size + n2o) * constInfo.gSize + go) * n + s2Idx
        ) * m + s1Idx
    return idx


def swizzle_lookup_nontnd(constInfo, sched, cur, loopIdx):
    if loopIdx == cur.lastLoop:
        return cur.lastIndex
    if loopIdx == 0:
        cur.round = 0
        cur.innerTile = 0
        cur.valid = 1
        cur.causalColumnPairRank = 0
        cur.causalColumnRowPhase = 0
        cur.causalSecondColumn = 0
    denseOn = (
        (mask_mode == 0 or constInfo.sparseType == 0)
        and constInfo.s1Size >= SWZ_M_SIZE
        and constInfo.s2Size >= SWZ_N_SIZE
    )
    casualOn = (
        mask_mode != 0
        and constInfo.sparseType == 1
        and constInfo.s1Size >= SWZ_M_SIZE
        and constInfo.s1Size == constInfo.s2Size
    )
    useCols = 0
    if denseOn or casualOn:
        expected = constInfo.bSize * constInfo.n2Size * constInfo.s2Outer
        if (
            sched.swzTaskNum == expected
            and expected > 0
            and sched.swzActiveCore > 0
            and sched.swzActiveCore <= constInfo.coreNum
        ):
            if (denseOn and sched.swzMode == 0) or (casualOn and sched.swzMode == 2):
                useCols = 1
    idx = pl.astype(-1, pl.DT_INT64)
    if useCols == 1:
        idx = _swz_nontnd_column_next(constInfo, sched, cur)
    elif denseOn or casualOn:
        idx = _swz_column_swizzle(constInfo, sched, cur, loopIdx)
    else:
        idx = _swz_legacy_group(constInfo, sched, loopIdx)
    cur.lastLoop = loopIdx
    cur.lastIndex = idx
    return idx


def _swz_tnd_load_batch(constInfo, cur, b, cuQ, cuKv):
    cur.bIdx = b
    qBase = pl.astype(pl.getval(cuQ, b), pl.DT_INT64)
    qEnd = pl.astype(pl.getval(cuQ, b + 1), pl.DT_INT64)
    kBase = pl.astype(pl.getval(cuKv, b), pl.DT_INT64)
    kEnd = pl.astype(pl.getval(cuKv, b + 1), pl.DT_INT64)
    cur.sq = pl.max(qEnd - qBase, 0)
    cur.sk = pl.max(kEnd - kBase, 0)
    cur.m = (cur.sq + CUBE_BASEM - 1) // CUBE_BASEM
    cur.n = (cur.sk + CUBE_BASEN - 1) // CUBE_BASEN
    cur.validLo = pl.astype(0, pl.DT_INT64)
    cur.validHi = pl.astype(0, pl.DT_INT64)
    if cur.sq > 0 and cur.sk > 0:
        if mask_mode == 0 or constInfo.sparseType == 0:
            cur.validLo = pl.astype(0, pl.DT_INT64)
            cur.validHi = cur.n
        else:
            # 有效 s2 列在 mask 3/4 下连续；扫描一次本 batch 缓存区间，
            # 避免按 rank 逐列重复解码。
            found = pl.astype(0, pl.DT_INT64)
            lo = pl.astype(0, pl.DT_INT64)
            hi = pl.astype(0, pl.DT_INT64)
            col = pl.astype(0, pl.DT_INT64)
            while col < cur.n:
                _swz_tnd_col_range(constInfo, cur, col)
                if cur.endS1 > cur.beginS1:
                    if found == 0:
                        lo = col
                        found = 1
                    hi = col + 1
                col = col + 1
            cur.validLo = lo
            cur.validHi = hi


def _swz_tnd_col_range(constInfo, cur, s2o):
    begin = 0
    end = 0
    sq = cur.sq
    sk = cur.sk
    if sq > 0 and sk > 0:
        colL = s2o * CUBE_BASEN
        if sk > colL:
            if mask_mode == 0 or constInfo.sparseType == 0:
                begin = 0
                end = cur.m
            else:
                winInf = pl.astype(2147483647, pl.DT_INT64)
                calcS1 = winInf
                calcS2 = winInf
                if mask_mode == 3:
                    calcS1 = winInf + sq - sk
                    calcS2 = 0 - sq + sk
                elif mask_mode == 4:
                    leftRaw = constInfo.winLeft
                    rightRaw = constInfo.winRight
                    if leftRaw < 0:
                        leftRaw = winInf
                    if rightRaw < 0:
                        rightRaw = winInf
                    calcS1 = leftRaw + sq - sk
                    calcS2 = rightRaw - sq + sk
                colR = pl.min(colL + CUBE_BASEN, sk)
                left = pl.max(colL - calcS2, 0)
                if left > sq:
                    begin = cur.m
                else:
                    begin = left // CUBE_BASEM
                right = pl.min(sq, pl.max(colR + calcS1, 0))
                end = (right + CUBE_BASEM - 1) // CUBE_BASEM
                begin = pl.min(pl.max(begin, 0), cur.m)
                end = pl.min(pl.max(end, begin), cur.m)
    cur.beginS1 = begin
    cur.endS1 = end


def _swz_tnd_move_next(constInfo, cur, cuQ, cuKv):
    searching = cur.valid
    while searching == 1:
        cur.s2Idx = cur.s2Idx + 1
        if cur.s2Idx >= cur.n:
            cur.s2Idx = 0
            cur.n2Idx = cur.n2Idx + 1
            if cur.n2Idx >= constInfo.n2Size:
                cur.n2Idx = 0
                cur.bIdx = cur.bIdx + 1
                if cur.bIdx >= constInfo.bSize:
                    cur.valid = 0
                    searching = 0
                else:
                    _swz_tnd_load_batch(constInfo, cur, cur.bIdx, cuQ, cuKv)
        if searching == 1:
            _swz_tnd_col_range(constInfo, cur, cur.s2Idx)
            if cur.endS1 > cur.beginS1:
                searching = 0


def _swz_tnd_locate_task(constInfo, sched, cur, rank, cuQ, cuKv):
    active = pl.max(sched.swzActiveCore, 1)
    total = sched.swzTaskNum
    cur.valid = 0
    if rank >= 0 and rank < total:
        rem = rank
        b = 0
        found = 0
        while b < constInfo.bSize and found == 0:
            _swz_tnd_load_batch(constInfo, cur, b, cuQ, cuKv)
            count = cur.validHi - cur.validLo
            perBatch = constInfo.n2Size * count
            if count > 0 and rem < perBatch:
                n2 = rem // count
                ord = rem % count
                cur.n2Idx = n2
                cur.s2Idx = cur.validLo + ord
                _swz_tnd_col_range(constInfo, cur, cur.s2Idx)
                cur.bIdx = b
                cur.globalTaskRank = rank
                cur.innerTileIdx = 0
                cur.valid = 1
                found = 1
            else:
                rem = rem - perBatch
                b = b + 1


def _swz_tnd_advance(constInfo, cur, cuQ, cuKv, steps):
    """前进 steps 个有效 (b,n2,s2o) 列；批内按算术跳转，跨批 O(B)。"""
    remaining = pl.astype(steps, pl.DT_INT64)
    while remaining > 0 and cur.valid == 1:
        perN2 = cur.validHi - cur.validLo
        if perN2 <= 0:
            cur.valid = 0
            remaining = pl.astype(0, pl.DT_INT64)
        else:
            local = cur.n2Idx * perN2 + (cur.s2Idx - cur.validLo)
            batchCols = constInfo.n2Size * perN2
            after = batchCols - 1 - local
            if remaining <= after:
                nl = local + remaining
                cur.n2Idx = nl // perN2
                cur.s2Idx = cur.validLo + (nl % perN2)
                _swz_tnd_col_range(constInfo, cur, cur.s2Idx)
                remaining = pl.astype(0, pl.DT_INT64)
            else:
                remaining = remaining - after - 1
                cur.bIdx = cur.bIdx + 1
                found = 0
                while cur.bIdx < constInfo.bSize and found == 0:
                    _swz_tnd_load_batch(constInfo, cur, cur.bIdx, cuQ, cuKv)
                    if cur.validHi > cur.validLo:
                        found = 1
                    else:
                        cur.bIdx = cur.bIdx + 1
                if found == 0:
                    cur.valid = 0
                    remaining = pl.astype(0, pl.DT_INT64)
                else:
                    cur.n2Idx = pl.astype(0, pl.DT_INT64)
                    cur.s2Idx = cur.validLo
                    _swz_tnd_col_range(constInfo, cur, cur.s2Idx)


def _swz_tnd_emit_index(constInfo, cur):
    g = constInfo.gSize
    tileNum = (cur.endS1 - cur.beginS1) * g
    idx = pl.astype(-1, pl.DT_INT64)
    if cur.innerTileIdx >= 0 and cur.innerTileIdx < tileNum and g > 0:
        localS1 = cur.innerTileIdx // g
        go = cur.innerTileIdx % g
        s1o = cur.beginS1 + localS1
        idx = (
            ((cur.bIdx * constInfo.n2Size + cur.n2Idx) * constInfo.s2Outer + cur.s2Idx)
            * g
            + go
        ) * constInfo.s1Outer + s1o
    return idx


def _swz_tnd_rank_for_round(constInfo, sched, round):
    active = sched.swzActiveCore
    total = sched.swzTaskNum
    mode = sched.swzMode
    rank = pl.astype(-1, pl.DT_INT64)
    if round >= 0 and active > 0 and total > 0 and (mode == 0 or mode == 1):
        base = round * active
        if base < total:
            remain = total - base
            waveWidth = pl.min(remain, active)
            coreIdx = sched.cBlockIdx
            if coreIdx < waveWidth:
                if mode == 0 or (round % 2) == 0:
                    rank = base + coreIdx
                else:
                    rank = base + waveWidth - 1 - coreIdx
    return rank


def swizzle_lookup_tnd(constInfo, sched, cur, loopIdx, cuQ, cuKv):
    if loopIdx == cur.lastLoop:
        return cur.lastIndex
    idx = pl.astype(-1, pl.DT_INT64)
    if loopIdx == 0:
        cur.valid = 0
        cur.lastLoop = -1
        cur.lastIndex = -1
        rank = _swz_tnd_rank_for_round(constInfo, sched, 0)
        if rank >= 0:
            _swz_tnd_locate_task(constInfo, sched, cur, rank, cuQ, cuKv)
        if cur.valid == 1:
            idx = _swz_tnd_emit_index(constInfo, cur)
    else:
        if cur.valid == 1:
            g = constInfo.gSize
            tileNum = (cur.endS1 - cur.beginS1) * g
            if cur.innerTileIdx + 1 < tileNum:
                cur.innerTileIdx = cur.innerTileIdx + 1
                idx = _swz_tnd_emit_index(constInfo, cur)
            else:
                active = pl.max(sched.swzActiveCore, 1)
                curRound = cur.globalTaskRank // active
                nextRank = _swz_tnd_rank_for_round(constInfo, sched, curRound + 1)
                if nextRank < 0:
                    cur.valid = 0
                else:
                    delta = nextRank - cur.globalTaskRank
                    _swz_tnd_advance(constInfo, cur, cuQ, cuKv, delta)
                    if cur.valid == 1:
                        cur.globalTaskRank = nextRank
                        cur.innerTileIdx = 0
                        idx = _swz_tnd_emit_index(constInfo, cur)
    cur.lastLoop = loopIdx
    cur.lastIndex = idx
    return idx


def swizzle_enabled(constInfo, sched):
    """Compile-time candidate + runtime metadata proof (arch35-style)."""
    enabled = 0
    if swizzle == 1:
        if layout == 0:
            enabled = 1
        else:
            if (
                sched.swzEligible == 1
                and sched.swzTaskNum > 0
                and sched.swzActiveCore > 0
                and sched.swzActiveCore <= constInfo.coreNum
                and sched.swzWorking > sched.normalL2Bytes
                and constInfo.sequsedQOptional + constInfo.sequsedKvOptional == 0
            ):
                enabled = 1
    return enabled


def swizzle_lookup(constInfo, sched, curN, curT, loopIdx):
    idx = pl.astype(-1, pl.DT_INT64)
    if layout == 0:
        idx = swizzle_lookup_nontnd(constInfo, sched, curN, loopIdx)
    else:
        idx = swizzle_lookup_tnd(constInfo, sched, curT, loopIdx, sched.cuQ, sched.cuKv)
    return idx


# Offsets match flash_attn_metadata/op_kernel_aicpu/arch92/
# flash_attn_grad_metadata_split_arch92.h. Entries are int32 elements, not bytes.
# ==================================================================
#  AICPU metadata 布局 —— 与 flash_attn_grad_metadata_split_arch92.h 对齐
# ==================================================================
# 修改metadata参数时，同步适配这里 118-123
META_VIEW_LEN = 1048576
META_HEAD_FAG_START_INDEX = 7
META_FAG_FACTOR = 2
# Legacy TND column-swizzle prefix lives in TND_STARTS (168..168+B).
META_TND_PREFIX = 168
META_TND_SWZ_MAX_B = 79
META_SWZ_TASK_NUM = 580
META_SWZ_ACTIVE_CORES = 581
META_SWZ_MODE = 582
META_SWZ_ELIGIBLE = 583
META_SWZ_WORK_LO = 584
META_SWZ_WORK_HI = 585
META_FAG_BLOCK_STARTS_OFFSET = 8
META_FAG_BLOCK_ENDS_OFFSET = 88
META_DQ_STARTS = 256
META_DQ_ENDS = 336
META_DKV_STARTS = 416
META_DKV_ENDS = 496

META_S1MAX_REAL = 576
META_S2MAX_REAL = 577
META_S2_ALIGNED = 578

META_S1S2_NONEMPTY = 579
