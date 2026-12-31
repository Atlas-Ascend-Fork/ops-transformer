# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""VF 微内核。

本文件只放 ``@pl.vector_function`` 的**纯寄存器级**实现，一律「进 UB
地址、出 UB 地址」，不碰 GM、不碰 L1、不读 runInfo；搬运与编排在上层的
:mod:`fag_block_vec`。

VF 可以按 dtype / 列宽分档写多份（如 128 与 192 两档 softmaxGradFront），
调用方只需在一处选档。
"""

import pypto_pro.language as pl

# --- generated imports (fag_fiximports.py) ---
from fag_common import (
    NZP_BLOCK_STRIDE,
    NZP_REPEAT_STRIDE,
    VECTOR_BASEN,
    VF_LANES,
    VF_LANES_F16,
)
# --- end generated imports ---

# `vf` 由 parser 按语法识别(_call_parser.py: attrs[0] == "vf")，无需 import

# ---- V1: softmaxGradFront  sfmg = rowsum(dy * y) ----
# AscendC-aligned full-D variants: y/dy are loaded once per row block, the VF
# folds 128-column chunks in registers, and only one ReduceSum is written.
# Chunk widths are runtime values (actual Dv), while the number of chunks is
# fixed by the dv_align tiling key.


@pl.vector_function
def softmax_grad_front_row_full_1(
    sfmg_ub,
    y_ub,
    dy_ub,
    srcM: pl.DT_INT64,
    rowShift: pl.DT_INT64,
    rowStride: pl.DT_INT64,
    width: pl.DT_INT64,
):
    """Full-D sfmg for Dv<=128: one 128-lane load per row, one ReduceSum."""
    pregFullExe = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pregFullExeB16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    pregEven = vf.update_mask((width + 1) // 2, dtype=pl.DT_FP32)
    pregOdd = vf.update_mask(width // 2, dtype=pl.DT_FP32)
    aregSfmg = vf.unalign_reg_for_store()
    for m in pl.range(0, srcM):
        base = (m + rowShift) * rowStride
        vregYHalf = vf.load_align(y_ub, base)
        vregDyHalf = vf.load_align(dy_ub, base)
        vregY = vf.astype(
            vregYHalf, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        vregY1 = vf.astype(
            vregYHalf, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE
        )
        vregDy = vf.astype(
            vregDyHalf, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        vregDy1 = vf.astype(
            vregDyHalf, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE
        )
        vregMul = vf.mul(vregDy, vregY, pregEven)
        vregMul2 = vf.mul(vregDy1, vregY1, pregOdd)
        # AscendC adds even/odd element-wise, then does one ReduceSum.
        vregSum = vf.add(vregMul, vregMul2, pregFullExe)
        vregRed = vf.reduce_sum(vregSum, pregFullExe)
        vf.store_unalign(sfmg_ub, vregRed, aregSfmg, 1, post_update=True)
    vf.store_unalign_post(sfmg_ub, aregSfmg, 0, post_update=True)


@pl.vector_function
def softmax_grad_front_row_full_2(
    sfmg_ub,
    y_ub,
    dy_ub,
    srcM: pl.DT_INT64,
    rowShift: pl.DT_INT64,
    rowStride: pl.DT_INT64,
    width0: pl.DT_INT64,
    width1: pl.DT_INT64,
):
    """Full-D sfmg for 128 < Dv <= 256: two 128-column chunks, register add."""
    pregFullExe = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pregFullExeB16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    pregEven0 = vf.update_mask((width0 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd0 = vf.update_mask(width0 // 2, dtype=pl.DT_FP32)
    pregEven1 = vf.update_mask((width1 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd1 = vf.update_mask(width1 // 2, dtype=pl.DT_FP32)
    aregSfmg = vf.unalign_reg_for_store()
    for m in pl.range(0, srcM):
        base = (m + rowShift) * rowStride

        vregYHalf0 = vf.load_align(y_ub, base)
        vregDyHalf0 = vf.load_align(dy_ub, base)
        vregY0 = vf.astype(
            vregYHalf0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        vregY1 = vf.astype(
            vregYHalf0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE
        )
        vregDy0 = vf.astype(
            vregDyHalf0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        vregDy1 = vf.astype(
            vregDyHalf0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE
        )
        vregMul0 = vf.mul(vregDy0, vregY0, pregEven0)
        vregMul20 = vf.mul(vregDy1, vregY1, pregOdd0)
        vregAcc0 = vf.add(vregMul0, vregMul20, pregFullExe)

        vregYHalf1 = vf.load_align(y_ub, base + 128)
        vregDyHalf1 = vf.load_align(dy_ub, base + 128)
        vregY2 = vf.astype(
            vregYHalf1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        vregY3 = vf.astype(
            vregYHalf1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE
        )
        vregDy2 = vf.astype(
            vregDyHalf1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        vregDy3 = vf.astype(
            vregDyHalf1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE
        )
        vregMul1 = vf.mul(vregDy2, vregY2, pregEven1)
        vregMul21 = vf.mul(vregDy3, vregY3, pregOdd1)
        vregAcc1 = vf.add(vregMul1, vregMul21, pregFullExe)

        vregAcc = vf.add(vregAcc0, vregAcc1, pregFullExe)
        vregRed = vf.reduce_sum(vregAcc, pregFullExe)
        vf.store_unalign(sfmg_ub, vregRed, aregSfmg, 1, post_update=True)
    vf.store_unalign_post(sfmg_ub, aregSfmg, 0, post_update=True)


@pl.vector_function
def softmax_grad_front_row_full_3(
    sfmg_ub,
    y_ub,
    dy_ub,
    srcM: pl.DT_INT64,
    rowShift: pl.DT_INT64,
    rowStride: pl.DT_INT64,
    dvSize: pl.DT_INT64,
):
    """Full-D sfmg for 256 < Dv <= 384, three 128-column chunks."""
    pregFullExe = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pregFullExeB16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    w0 = pl.min(pl.max(dvSize, 0), 128)
    w1 = pl.min(pl.max(dvSize - 128, 0), 128)
    w2 = pl.min(pl.max(dvSize - 256, 0), 128)
    pregEven0 = vf.update_mask((w0 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd0 = vf.update_mask(w0 // 2, dtype=pl.DT_FP32)
    pregEven1 = vf.update_mask((w1 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd1 = vf.update_mask(w1 // 2, dtype=pl.DT_FP32)
    pregEven2 = vf.update_mask((w2 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd2 = vf.update_mask(w2 // 2, dtype=pl.DT_FP32)
    aregSfmg = vf.unalign_reg_for_store()
    for m in pl.range(0, srcM):
        base = (m + rowShift) * rowStride
        yh0 = vf.load_align(y_ub, base)
        dh0 = vf.load_align(dy_ub, base)
        y0e = vf.astype(
            yh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y0o = vf.astype(yh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d0e = vf.astype(
            dh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d0o = vf.astype(dh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c0 = vf.add(
            vf.mul(d0e, y0e, pregEven0),
            vf.mul(d0o, y0o, pregOdd0),
            pregFullExe,
        )

        yh1 = vf.load_align(y_ub, base + 128)
        dh1 = vf.load_align(dy_ub, base + 128)
        y1e = vf.astype(
            yh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y1o = vf.astype(yh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d1e = vf.astype(
            dh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d1o = vf.astype(dh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c1 = vf.add(
            vf.mul(d1e, y1e, pregEven1),
            vf.mul(d1o, y1o, pregOdd1),
            pregFullExe,
        )

        yh2 = vf.load_align(y_ub, base + 256)
        dh2 = vf.load_align(dy_ub, base + 256)
        y2e = vf.astype(
            yh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y2o = vf.astype(yh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d2e = vf.astype(
            dh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d2o = vf.astype(dh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c2 = vf.add(
            vf.mul(d2e, y2e, pregEven2),
            vf.mul(d2o, y2o, pregOdd2),
            pregFullExe,
        )
        vregAcc = vf.add(c0, vf.add(c1, c2, pregFullExe), pregFullExe)
        vregRed = vf.reduce_sum(vregAcc, pregFullExe)
        vf.store_unalign(sfmg_ub, vregRed, aregSfmg, 1, post_update=True)
    vf.store_unalign_post(sfmg_ub, aregSfmg, 0, post_update=True)


@pl.vector_function
def softmax_grad_front_row_full_6(
    sfmg_ub,
    y_ub,
    dy_ub,
    srcM: pl.DT_INT64,
    rowShift: pl.DT_INT64,
    rowStride: pl.DT_INT64,
    dvSize: pl.DT_INT64,
):
    """Full-D sfmg for 256 < Dv <= 768, six 128-column chunks.

    Mirrors AscendC's D=768 add tree:
        (c0+c5) + ((c1+c2) + (c4+c3))
    then one ReduceSum.
    """
    pregFullExe = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pregFullExeB16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    w0 = pl.min(pl.max(dvSize, 0), 128)
    w1 = pl.min(pl.max(dvSize - 128, 0), 128)
    w2 = pl.min(pl.max(dvSize - 256, 0), 128)
    w3 = pl.min(pl.max(dvSize - 384, 0), 128)
    w4 = pl.min(pl.max(dvSize - 512, 0), 128)
    w5 = pl.min(pl.max(dvSize - 640, 0), 128)
    pregEven0 = vf.update_mask((w0 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd0 = vf.update_mask(w0 // 2, dtype=pl.DT_FP32)
    pregEven1 = vf.update_mask((w1 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd1 = vf.update_mask(w1 // 2, dtype=pl.DT_FP32)
    pregEven2 = vf.update_mask((w2 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd2 = vf.update_mask(w2 // 2, dtype=pl.DT_FP32)
    pregEven3 = vf.update_mask((w3 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd3 = vf.update_mask(w3 // 2, dtype=pl.DT_FP32)
    pregEven4 = vf.update_mask((w4 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd4 = vf.update_mask(w4 // 2, dtype=pl.DT_FP32)
    pregEven5 = vf.update_mask((w5 + 1) // 2, dtype=pl.DT_FP32)
    pregOdd5 = vf.update_mask(w5 // 2, dtype=pl.DT_FP32)
    aregSfmg = vf.unalign_reg_for_store()

    for m in pl.range(0, srcM):
        base = (m + rowShift) * rowStride

        yh0 = vf.load_align(y_ub, base)
        dh0 = vf.load_align(dy_ub, base)
        y0e = vf.astype(
            yh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y0o = vf.astype(yh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d0e = vf.astype(
            dh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d0o = vf.astype(dh0, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c0 = vf.add(
            vf.mul(d0e, y0e, pregEven0),
            vf.mul(d0o, y0o, pregOdd0),
            pregFullExe,
        )

        yh1 = vf.load_align(y_ub, base + 128)
        dh1 = vf.load_align(dy_ub, base + 128)
        y1e = vf.astype(
            yh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y1o = vf.astype(yh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d1e = vf.astype(
            dh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d1o = vf.astype(dh1, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c1 = vf.add(
            vf.mul(d1e, y1e, pregEven1),
            vf.mul(d1o, y1o, pregOdd1),
            pregFullExe,
        )

        yh2 = vf.load_align(y_ub, base + 256)
        dh2 = vf.load_align(dy_ub, base + 256)
        y2e = vf.astype(
            yh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y2o = vf.astype(yh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d2e = vf.astype(
            dh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d2o = vf.astype(dh2, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c2 = vf.add(
            vf.mul(d2e, y2e, pregEven2),
            vf.mul(d2o, y2o, pregOdd2),
            pregFullExe,
        )

        yh3 = vf.load_align(y_ub, base + 384)
        dh3 = vf.load_align(dy_ub, base + 384)
        y3e = vf.astype(
            yh3, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y3o = vf.astype(yh3, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d3e = vf.astype(
            dh3, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d3o = vf.astype(dh3, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c3 = vf.add(
            vf.mul(d3e, y3e, pregEven3),
            vf.mul(d3o, y3o, pregOdd3),
            pregFullExe,
        )

        yh4 = vf.load_align(y_ub, base + 512)
        dh4 = vf.load_align(dy_ub, base + 512)
        y4e = vf.astype(
            yh4, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y4o = vf.astype(yh4, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d4e = vf.astype(
            dh4, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d4o = vf.astype(dh4, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c4 = vf.add(
            vf.mul(d4e, y4e, pregEven4),
            vf.mul(d4o, y4o, pregOdd4),
            pregFullExe,
        )

        yh5 = vf.load_align(y_ub, base + 640)
        dh5 = vf.load_align(dy_ub, base + 640)
        y5e = vf.astype(
            yh5, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        y5o = vf.astype(yh5, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        d5e = vf.astype(
            dh5, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO
        )
        d5o = vf.astype(dh5, pregFullExeB16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        c5 = vf.add(
            vf.mul(d5e, y5e, pregEven5),
            vf.mul(d5o, y5o, pregOdd5),
            pregFullExe,
        )

        add_temp = vf.add(c0, c5, pregFullExe)
        add12 = vf.add(c1, c2, pregFullExe)
        add43 = vf.add(c4, c3, pregFullExe)
        add_mid = vf.add(add12, add43, pregFullExe)
        vregAcc = vf.add(add_temp, add_mid, pregFullExe)
        vregRed = vf.reduce_sum(vregAcc, pregFullExe)
        vf.store_unalign(sfmg_ub, vregRed, aregSfmg, 1, post_update=True)
    vf.store_unalign_post(sfmg_ub, aregSfmg, 0, post_update=True)


# ---- V3: dS = (dP - sfmg) * P，随后 cast + ND2NZ ----


@pl.vector_function
def broadcast_sub_mul_cast_vf(
    nzp_ub,
    mm1_ub,
    mm2_ub,
    sfmg_ub,
    scale: pl.DT_FP32,
    srcM: pl.DT_INT64,
    srcN: pl.DT_INT64,
):
    """dS = (dP - broadcast(sfmg)) * P，并 cast 成 16-bit。

    sfmg 按行 BRC_B32 广播，128 列拆成两个 64 lane 寄存器；
    两个 fp32 寄存器 cast 后交错写回一个 16-bit 行。
    此处不乘 scale（scale 在 dQ/dK 后处理施加）。
    """
    pregFullExe = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pregFullExeB16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    pregEven = vf.update_mask((srcN + 1) // 2, dtype=pl.DT_FP32)
    pregOdd = vf.update_mask(srcN // 2, dtype=pl.DT_FP32)
    vregZero = vf.full(0.0, pregFullExe, dtype=pl.DT_FP32)
    for m in pl.range(0, srcM):
        vregSfmg = vf.load_align(sfmg_ub, m, dist=pl.LoadDist.BRC_B32)
        # 用 DINTLV_B32 一次载入 128 个 fp32 并拆成 even/odd，
        # 使后续 Even/Odd cast + Or 的合并顺序正确；
        # sub/mul 为逐元素运算，只要 dP/P 拆分方式一致即可
        vregDpEven, vregDpOdd = vf.load_align(
            mm1_ub, m * VECTOR_BASEN, dist=pl.LoadDist.DINTLV_B32
        )
        vregPEven, vregPOdd = vf.load_align(
            mm2_ub, m * VECTOR_BASEN, dist=pl.LoadDist.DINTLV_B32
        )
        vregSub0 = vf.sub(vregDpEven, vregSfmg, pregFullExe)
        vregDs0 = vf.mul(vregSub0, vregPEven, pregFullExe)
        vregSub1 = vf.sub(vregDpOdd, vregSfmg, pregFullExe)
        vregDs1 = vf.mul(vregSub1, vregPOdd, pregFullExe)
        # 这里不乘 scale：scale 必须在矩阵乘之后、fp32 结果上施加
        # (post 阶段 muls_cast_dqkv)。虽然 scale*(dS@K)==(scale*dS)@K
        # 数学等价，但先乘会让 16-bit 舍入发生在不同量级上，训练中误差会累积。
        # fp32 -> 16-bit：Even/Odd 分别 cast 进 b16 寄存器的两个半区再 Or 合并。
        vregCastEven = vf.astype(
            vregDs0, pregFullExeB16, dtype=input_dtype, layout=pl.CastLayout.ZERO
        )
        vregCastOdd = vf.astype(
            vregDs1, pregFullExeB16, dtype=input_dtype, layout=pl.CastLayout.ONE
        )
        vregCastRes = vf.or_(vregCastEven, vregCastOdd, pregFullExeB16)
        # DataBlock 拷贝模式(vsstb)：一条 store 同时完成 ND->NZ 重排，
        # 省掉独立的 pl.move —— 后者跑在 vector 计算流水上。
        # block_stride=65 带 +1 把相邻分形列错开到不同 bank。
        vf.store_align(
            nzp_ub,
            vregCastRes,
            pregFullExeB16,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=NZP_BLOCK_STRIDE,
            repeat_stride=NZP_REPEAT_STRIDE,
            post_update=True,
        )


# ---- V4: P cast + ND2NZ ----


@pl.vector_function
def cast_p_vf(nzp_ub, mm2_ub, srcM: pl.DT_INT64):
    """P: fp32 -> 16-bit，并按 DataBlock 模式写成 NZ。"""
    pregFullExeB16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    nPairs = (srcM + 1) // 2
    for p in pl.range(0, nPairs):
        m0 = p * 2
        e0, o0 = vf.load_align(mm2_ub, m0 * VECTOR_BASEN, dist=pl.LoadDist.DINTLV_B32)
        r0 = vf.astype(e0, pregFullExeB16, dtype=input_dtype, layout=pl.CastLayout.ZERO)
        r0 = vf.astype(
            o0,
            pregFullExeB16,
            dtype=input_dtype,
            layout=pl.CastLayout.ONE,
            mode=pl.MergeMode.MERGING,
            dst=r0,
        )
        vf.store_align(
            nzp_ub,
            r0,
            pregFullExeB16,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=NZP_BLOCK_STRIDE,
            repeat_stride=NZP_REPEAT_STRIDE,
            post_update=True,
        )
        m1 = m0 + 1
        e1, o1 = vf.load_align(mm2_ub, m1 * VECTOR_BASEN, dist=pl.LoadDist.DINTLV_B32)
        r1 = vf.astype(e1, pregFullExeB16, dtype=input_dtype, layout=pl.CastLayout.ZERO)
        r1 = vf.astype(
            o1,
            pregFullExeB16,
            dtype=input_dtype,
            layout=pl.CastLayout.ONE,
            mode=pl.MergeMode.MERGING,
            dst=r1,
        )
        vf.store_align(
            nzp_ub,
            r1,
            pregFullExeB16,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=NZP_BLOCK_STRIDE,
            repeat_stride=NZP_REPEAT_STRIDE,
            post_update=True,
        )


# ---- pre: 清零 ----


@pl.vector_function
def fill_zero_vf(dst_ub, nvecs: pl.DT_INT64):
    """把 UB tile 的前 nvecs 个 vreg(每个 VF_LANES 个 fp32)填 0。

    1D tile 连续排布。调用方传 ceil(nElems / VF_LANES)。
    """
    pregFullExe = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vregZero = vf.full(0.0, pregFullExe, dtype=pl.DT_FP32)
    for i in pl.range(0, nvecs):
        vf.store_align(dst_ub + i * VF_LANES, vregZero, pregFullExe)


# ---- post / V5 / V6: fp32 -> muls(scale) -> 16-bit ----


@pl.vector_function
def muls_cast_vf(dst_ub, src_ub, scale: pl.DT_FP32, nsegs: pl.DT_INT64):
    """fp32 -> muls(scale) -> 16-bit，按 128 个元素一段扁平遍历整块 tile。

    Muls/Cast 直接吃整块元素，完全不看行宽。Vec tile 是紧凑 RowMajor，行距就等于
    声明宽度 PHYS_W，整块在 UB 里连续，可以当一维数组遍历。

    按行走的老写法在 D≤64 时很吃亏：一次 DINTLV_B32 能覆盖 128 个 fp32，
    但一行只有 64 个，even/odd 掩码各只开一半 lane，VF 利用率 50%。扁平后
    三条掩码恒为全满，既省掉每次调用的 plt_b32/plt_b16 标量配置，vmuls 也
    跑在满 lane 上。

    掩码全满会连 padding 列一起算(D=47 时每行多算 17 列的残值)，但那些列
    被 store 的 valid_shape 挡在 UB 里，出不到 GM。调用方保证
    rows*PHYS_W % 128 == 0，故段边界不会越出 tile。
    """
    pregFull32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pregFull16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=input_dtype)
    for m in pl.range(0, nsegs):
        vregEven, vregOdd = vf.load_align(
            src_ub, m * VECTOR_BASEN, dist=pl.LoadDist.DINTLV_B32
        )
        vregEven = vf.muls(vregEven, scale, pregFull32)
        vregOdd = vf.muls(vregOdd, scale, pregFull32)
        vregRes = vf.astype(
            vregEven, pregFull16, dtype=input_dtype, layout=pl.CastLayout.ZERO
        )
        vregRes = vf.astype(
            vregOdd,
            pregFull16,
            dtype=input_dtype,
            layout=pl.CastLayout.ONE,
            mode=pl.MergeMode.MERGING,
            dst=vregRes,
        )
        vf.store_align(dst_ub + m * VECTOR_BASEN, vregRes, pregFull16)


@pl.vector_function
def dsink_partial_vf(
    sink_part_ub,
    p_ub,
    ds_ub,
    sfmg_ub,
    lse_ub,
    sink: pl.DT_FP32,
    srcM: pl.DT_INT64,
    loopTimes: pl.DT_INT64,
    tailCols: pl.DT_INT64,
):
    """Partial dsink: -sum_m exp(sink-lse) * sum_n P*dP.

    process_vec2 overwrites mm1 with dS, so recover P*dP from dS + P*sfmg:
    dP = dS/P + sfmg, hence P*dP = dS + P*sfmg (P==0 terms are zero).
    """
    pregFullExe = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pregOne = vf.update_mask(1, dtype=pl.DT_FP32)
    pregTail = vf.update_mask(tailCols, dtype=pl.DT_FP32)
    vregSink = vf.full(sink, dtype=pl.DT_FP32)
    vregAcc = vf.full(0.0, dtype=pl.DT_FP32)
    for m in pl.range(0, srcM):
        vregLse = vf.load_align(lse_ub, m, dist=pl.LoadDist.BRC_B32)
        vregSfmg = vf.load_align(sfmg_ub, m, dist=pl.LoadDist.BRC_B32)
        vregExp = vf.exp_sub(vregSink, vregLse, pregFullExe)
        vregRowP = vf.full(0.0, dtype=pl.DT_FP32)
        vregRowDs = vf.full(0.0, dtype=pl.DT_FP32)
        for n in pl.range(0, loopTimes):
            off = m * VECTOR_BASEN + n * VF_LANES
            vregP = vf.load_align(p_ub, off)
            vregDs = vf.load_align(ds_ub, off)
            vregRedP = vf.reduce_sum(vregP, pregFullExe)
            vregRedDs = vf.reduce_sum(vregDs, pregFullExe)
            vregRowP = vf.add(vregRowP, vregRedP, pregOne)
            vregRowDs = vf.add(vregRowDs, vregRedDs, pregOne)
        offTail = m * VECTOR_BASEN + loopTimes * VF_LANES
        vregP = vf.load_align(p_ub, offTail)
        vregDs = vf.load_align(ds_ub, offTail)
        vregRedP = vf.reduce_sum(vregP, pregTail)
        vregRedDs = vf.reduce_sum(vregDs, pregTail)
        vregRowP = vf.add(vregRowP, vregRedP, pregOne)
        vregRowDs = vf.add(vregRowDs, vregRedDs, pregOne)
        vregMul = vf.mul(vregSfmg, vregRowP, pregFullExe)
        vregSum = vf.add(vregRowDs, vregMul, pregFullExe)
        vregSum = vf.mul(vregSum, vregExp, pregFullExe)
        vregNeg = vf.muls(vregSum, -1.0, pregFullExe)
        vregAcc = vf.add(vregAcc, vregNeg, pregOne)
    vf.store_align(sink_part_ub, vregAcc, pregOne)


@pl.vector_function
def dsink_reduce_add_vf(acc_ub, row_ub, nsegs: pl.DT_INT64):
    """acc += row for the AIV0 ordered dsink reduction."""
    pregFull = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    for i in pl.range(0, nsegs):
        vregAcc = vf.load_align(acc_ub, i * VF_LANES)
        vregRow = vf.load_align(row_ub, i * VF_LANES)
        vregSum = vf.add(vregAcc, vregRow, pregFull)
        vf.store_align(acc_ub + i * VF_LANES, vregSum, pregFull)


@pl.vector_function
def dsink_acc_add_vf(acc_ub, part_ub, headQ: pl.DT_INT64):
    """In-order accumulate the lane-0 task partial into private acc[headQ].

    Single AIV, program order: replaces the UB AtomicAdd, whose completion
    order is not guaranteed on 960DT (1-ulp dsink drift across runs).
    headQ is not a multiple of 4 lanes, so element-granularity access
    (BRC_B32 broadcast load / FIRST_ELEMENT_B32 store) is required: a NORM
    (16B-aligned) load/store at that offset faults the core (507015).
    """
    pregLane0 = vf.update_mask(1, dtype=pl.DT_FP32)
    vregPart = vf.load_align(part_ub, 0, dist=pl.LoadDist.BRC_B32)
    vregAcc = vf.load_align(acc_ub, headQ, dist=pl.LoadDist.BRC_B32)
    vregSum = vf.add(vregAcc, vregPart, pregLane0)
    vf.store_align(
        acc_ub, vregSum, pregLane0, headQ, dist=pl.StoreDist.FIRST_ELEMENT_B32
    )


@pl.vector_function
def dsink_flush_seg_vf(seg_ub, acc_ub, off: pl.DT_INT64):
    """Copy acc lanes [off, off+VF_LANES) to seg lanes [0, VF_LANES).

    The flush stores every 64-lane segment from a UB base-0 buffer:
    pl.store with a narrow validshape transfers from lane 0, so storing
    the wide acc directly misplaces its tail chunk (case_439 N79:
    heads>=64 held the head 0..14 values, dsink rel=0.67).
    """
    pregFull = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    vregSeg = vf.load_align(acc_ub, off)
    vf.store_align(seg_ub, vregSeg, pregFull)
