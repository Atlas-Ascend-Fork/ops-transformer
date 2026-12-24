#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
compressor_grad_kernel — Compressor 反向传播 NPU Kernel（ARCH92 统一入口）。

TilingKey:  Coff, Layout, DataType, EnableApe       — 编译期常量
TilingData: batch_size, token_size, seq_size,       — 运行时参数
            cmp_ratio, hidden_size, head_dim（另有 23 个 host 派生的分核/workspace 字段）

三阶段流水线:
  Phase 1: Vec Scatter  — 每压缩块计算 d_kv, d_score, APE 累加；cast 后 insert L1 + x 搬运
  Phase 2: Cube Matmul  — d_kv @ wkv + d_score @ wgate → d_x partial；
                          d_kv @ x + d_score @ x → d_wkv / d_wgate partial
  Phase 3: Vec Reduce   — 跨核归约 d_x / d_wkv / d_wgate / d_ape（跨轮累加）
"""

from dataclasses import dataclass
import torch
import torch_npu
import pypto_pro.language as pl
from pypto_pro.runtime.tilingkey import TilingKeyField as tilingkey_field


# ================================================================
#  Compile-time constants
# ================================================================
FLOAT_REG_ELEMENTS = 64  # FP32 VF register holds 64 elements
D_BASE_SIZE = 128
H_L1_BASE_SIZE = 256  # mm1/mm2 hidden 维 L1 分块
BIT16_REG_ELEMENTS = 128  # FP16/BF16 VF 寄存器元素数
BASE_SIZE = 128  # L0/L1 通用基础维度
H_BASE_SIZE = 128  # hidden 维子块
M_BASE_SIZE = 128
# Phase 3 dx 归约批量行数上限：2D tile [DX_B_ROWS, M*D/DX_B_ROWS] fp32 = 64kb
# hidden ≤ DX_B_COLS 时走批量路径，否则走逐行操作
DX_B_ROWS = 4
DX_B_COLS = M_BASE_SIZE * D_BASE_SIZE // DX_B_ROWS

# ================================================================
#  UB / L1 地址常量（tile_group 声明）
# ================================================================
UB_DC_F16_ADDR = 0x00000  # dc_f16 / temp
UB_DC_F32_ADDR = 0x04000  # dc_f32
UB_KV_APE_ADDR = 0x0C000  # kv / ape_local / reduce_acc / p3_cast
UB_SM_DSB_ADDR = 0x1C000  # softmax / dsb_cast / moveX0 / reduce_ld0
UB_DSB_NZ_ADDR = 0x24000  # dsb_nz / dsb_nz_md_prev
UB_DSB_NZ_MD_CUR_ADDR = 0x28000  # dsb_nz_md_cur
UB_DKV_ADDR = 0x2C000  # dkv / dkv_cast / moveX1 / reduce_ld1
UB_DKV_NZ_ADDR = 0x34000  # dkv_nz / dkv_nz_md_prev
UB_DKV_NZ_MD_CUR_ADDR = 0x38000  # dkv_nz_md_cur
# coff=2 & cmpRatio=4：mini 附加块 tiles——置于 kv/ape 区域尾部
# （scatter 后 kv 已死 / ape 累加仅用 0x0C000-0x0C800），与 kv/ape 共享 mutex [2]；
# 生存期 = mini-pass → 本 chunk cast 尾部搬移，chunk 串行复用无跨 chunk 残留依赖
UB_MINI_DC_F16_ADDR = 0x0D000  # mini dc_f16 [1,64]
UB_MINI_DC_F32_ADDR = 0x0D200  # mini dc_f32 [1,64]
UB_MINI_KV_ADDR = 0x0D400  # mini kv [8,64] fp32
UB_MINI_SM_ADDR = 0x0DC00  # mini softmax/dsb [8,64] fp32
UB_MINI_DKV_ADDR = 0x0E400  # mini dkv [8,64] fp32
UB_MINI_DKV_CAST_ADDR = 0x0EC00  # mini dkv cast [8,64] bf16（md 视图 [4,128]）
UB_MINI_DSB_CAST_ADDR = 0x0F000  # mini dsb cast [8,64] bf16（md 视图 [4,128]）
L1_KV0_ADDR = 0x00000  # L1Kv0 (NZ/ZN)
L1_KV1_ADDR = 0x10000  # L1Kv1 (NZ/ZN)
L1_SB0_ADDR = 0x20000  # L1Score0 (NZ/ZN)
L1_SB1_ADDR = 0x30000  # L1Score1 (NZ/ZN)
L1_W_ADDR = 0x40000  # l1_w_db


# ================================================================
#  TilingKey
# ================================================================


class CompressorGradTilingKey:
    Coff = tilingkey_field(bits=2, values=[1, 2])
    Layout = tilingkey_field(bits=1, values=[0, 1])
    DataType = tilingkey_field(bits=2, values=[0, 1])
    EnableApe = tilingkey_field(bits=1, values=[0, 1])

    def is_valid(self, key):
        coff, layout, dtype, enable_ape = key
        return (
            coff in (1, 2)
            and layout in (0, 1)
            and dtype in (0, 1)
            and enable_ape in (0, 1)
        )


# ================================================================
#  TilingData
# ================================================================
@dataclass
class CompressorGradTiling:
    batch_size: int = 1
    token_size: int = 0
    seq_size: int = 0
    cmp_ratio: int = 4
    hidden_size: int = 512
    head_dim: int = 128
    # ── 以下为 host 计算的派生配置（kernel 运行期不变，单一来源）──
    cube_core_num: int = 0  # Cube 核数 = launch block_dim（替代 pl.get_block_num()）
    core_num: int = 0  # CV_RATIO=1 -> Vec 核数 = aivNum_ = cubeCoreNum
    total_head_dim: int = 0  # Coff * headDim
    cmp_row_cnt: int = 0  # Coff * cmpRatio
    cmp_size: int = 0  # Coff * cmpRatio * headDim
    cmp_kv_batch_stride: int = 0  # ceil_div(seqSize, cmpRatio)
    cmp_kv_rows: int = 0  # dCmpKv/kv/sm 行数（= host outputRows）
    x_rows: int = 0  # x/dX 行数
    group_size: int = 1  # headDim // D_BASE_SIZE
    group_num: int = 0  # cubeCoreNum // groupSize
    group_deal_sc_num: int = 0  # cubeMBaseSize // cmpRatio
    deal_sc_num: int = 0  # M_BASE_SIZE // cmpRatio
    total_sc_num_per_round: int = 0  # groupNum * groupDealScNum
    db_row_cnt: int = 0  # groupNum * groupRowStride（xArrangeGm 每 db 区域行数）
    group_row_stride: int = (
        0  # 每 group 实际行数 = groupDealScNum*cmpRatio + (Coff-1)*cmpRatio
    )
    # ── 编译期派生（TilingKey 折叠值，host 同步传入；TileType 静态 shape 仍用内联算术）──
    coff_coef: int = 0  # 2 // Coff
    cube_m_base_size: int = 0  # M_BASE_SIZE * coffCoef
    d_deal_size: int = 0  # D_BASE_SIZE // Coff
    m_deal_size: int = 0  # M_BASE_SIZE * Coff
    # ── workspace 分区大小（FP32 元素数，dbRatio=2 双缓冲）──
    dape_ws_size: int = 0  # dbRatio * groupNum * cmpSize * coffCoef
    d_x_ws_size: int = 0  # dbRatio * cubeCoreNum * (M_BASE_SIZE*2) * hiddenSize
    d_w_weight_ws_size: int = (
        0  # groupNum * totalHeadDim * hiddenSize（单缓冲，无 dbRatio）
    )
    x_ws_size: int = 0  # dbRatio * groupNum * groupRowStride * hiddenSize
    d_x_cache_ws_size: int = 0  # dbRatio * cmpRatio * hiddenSize


def _ceil_div(dividend, divisor):
    return 0 if divisor == 0 else ((dividend) + (divisor) - 1) // (divisor)


def _align(num, rnd):
    return 0 if (rnd) == 0 else (((num) + (rnd) - 1) // (rnd) * (rnd))


def _trunc(num, rnd):
    return 0 if (rnd) == 0 else ((num) // (rnd) * (rnd))


# ================================================================
#  VF: 反向 scatter — d_kv = dC * softmax, d_score = softmax * (dsw - col_sum)
# ================================================================


@pl.vector_function
def _vf_scatter_backward(
    d_cmp_kv_tile,  # dC: (n_blocks, D) FP32 (pre-cast outside VF)
    kv_tile,  # kv_2d: (n_blocks*N, D) fp32 — kv（保持不动，供 (kv-w)）
    softmax_score_tile,  # softmax: (n_blocks*N, D) fp32 — sm → dsb 输出
    temp_tile,  # temp: (n_blocks*N, D) fp32 — dkv output
    sc_num: pl.DT_INT64,
    cmp_row_cnt: pl.DT_INT64,  # cmpRatio * coff
    d_deal_size: pl.DT_INT64,
):
    d_kv_tile = temp_tile
    d_score_tile = softmax_score_tile

    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)

    halves = d_deal_size // FLOAT_REG_ELEMENTS
    cmp_size = cmp_row_cnt * d_deal_size

    for d_idx in pl.range(0, halves):
        d_offset = d_idx * FLOAT_REG_ELEMENTS

        for sc_idx in pl.range(0, sc_num):
            sc_offset = sc_idx * cmp_size
            d_cmp_kv_offset = sc_idx * d_deal_size + d_offset

            vreg_d_cmp_kv = vf.load_align(d_cmp_kv_tile, d_cmp_kv_offset)

            # ── 第一轮：d_kv = dC*sm；w = Kahan(Σ sm*kv) ──
            # 相消重构：d_score = sm*dC*(kv - w)（col = dC*w 代数恒等），把
            # (dC*kv − col) 的大幅相消拆成 O(1)×O(1) 的 (kv − w)。
            vreg_w = vf.full(0.0, dtype=pl.DT_FP32)
            vreg_wcomp = vf.full(0.0, dtype=pl.DT_FP32)
            for t_idx in pl.range(0, cmp_row_cnt):
                offset = sc_offset + t_idx * d_deal_size + d_offset
                vreg_softmax_score = vf.load_align(softmax_score_tile, offset)
                vreg_kv = vf.load_align(kv_tile, offset)
                vreg_d_kv = vf.mul(vreg_d_cmp_kv, vreg_softmax_score, mask)
                vf.store_align(d_kv_tile + offset, vreg_d_kv, mask)
                # Dekker 双乘积 (sm, kv) → (p_hi, p_lo)（12bit split，纯 fp32）
                vreg_t = vf.muls(vreg_softmax_score, 4097.0, mask)
                vreg_u = vf.sub(vreg_t, vreg_softmax_score, mask)
                vreg_sm_hi = vf.sub(vreg_t, vreg_u, mask)
                vreg_sm_lo = vf.sub(vreg_softmax_score, vreg_sm_hi, mask)
                vreg_t = vf.muls(vreg_kv, 4097.0, mask)
                vreg_u = vf.sub(vreg_t, vreg_kv, mask)
                vreg_kv_hi = vf.sub(vreg_t, vreg_u, mask)
                vreg_kv_lo = vf.sub(vreg_kv, vreg_kv_hi, mask)
                vreg_p_hi = vf.mul(vreg_softmax_score, vreg_kv, mask)
                vreg_p1 = vf.mul(vreg_sm_hi, vreg_kv_hi, mask)
                vreg_p2 = vf.mul(vreg_sm_lo, vreg_kv_hi, mask)
                vreg_p3 = vf.mul(vreg_sm_hi, vreg_kv_lo, mask)
                vreg_p4 = vf.mul(vreg_sm_lo, vreg_kv_lo, mask)
                vreg_tmp = vf.sub(vreg_p_hi, vreg_p1, mask)
                vreg_tmp = vf.sub(vreg_tmp, vreg_p2, mask)
                vreg_tmp = vf.sub(vreg_tmp, vreg_p3, mask)
                vreg_p_lo = vf.sub(vreg_p4, vreg_tmp, mask)
                # 单链 Kahan：w = Σ(sm*kv)，乘积残差 p_lo 注入补偿项
                vreg_y = vf.sub(vreg_p_hi, vreg_wcomp, mask)
                vreg_t = vf.add(vreg_w, vreg_y, mask)
                vreg_c = vf.sub(vreg_t, vreg_w, mask)
                vreg_c = vf.sub(vreg_c, vreg_y, mask)
                vreg_w = vf.move(vreg_t, mask)
                vreg_wcomp = vf.sub(vreg_c, vreg_p_lo, mask)

            vf.mem_bar(mode=pl.MemBarMode.VST_VLD)
            # ── 第二轮：d_score = sm * (dC*s + dC*e)，(kv-w) → Knuth TwoSum 精确对 (s,e) ──
            for t_idx in pl.range(0, cmp_row_cnt):
                offset = sc_offset + t_idx * d_deal_size + d_offset
                vreg_softmax_score = vf.load_align(softmax_score_tile, offset)
                vreg_kv = vf.load_align(kv_tile, offset)
                # TwoSum 精确分解 kv − (w - wcomp) = s + e + wcomp
                vreg_s = vf.sub(vreg_kv, vreg_w, mask)  # s = fl(kv − w)
                vreg_z = vf.sub(vreg_s, vreg_kv, mask)  # z = fl(s − kv)
                vreg_a = vf.sub(vreg_s, vreg_z, mask)  # a = fl(s − z)
                vreg_b = vf.sub(vreg_kv, vreg_a, mask)  # b = fl(kv − a)
                vreg_c = vf.add(vreg_w, vreg_z, mask)  # c = fl(w + z)
                vreg_e = vf.sub(vreg_b, vreg_c, mask)  # e = fl(b − c) 补偿项
                vreg_e = vf.add(vreg_e, vreg_wcomp, mask)  # 并入 w 补偿残差
                # d_score = sm * (dC*s + dC*e)（两项乘积分别舍入，保留低半）
                vreg_p1 = vf.mul(vreg_d_cmp_kv, vreg_s, mask)
                vreg_p2 = vf.mul(vreg_d_cmp_kv, vreg_e, mask)
                vreg_ds = vf.add(vreg_p1, vreg_p2, mask)
                vreg_d_score = vf.mul(vreg_softmax_score, vreg_ds, mask)
                vf.store_align(d_score_tile + offset, vreg_d_score, mask)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
#  VF: 清零 tile
# ================================================================
@pl.vector_function
def _vf_tile_zero(
    tile,
    n_rows: pl.DT_INT64,
    n_cols: pl.DT_INT64,
):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    halves = n_cols // FLOAT_REG_ELEMENTS
    row_stride = n_cols
    zero_reg = vf.full(0.0, dtype=pl.DT_FP32)
    for half in pl.range(0, halves):
        half_off = half * FLOAT_REG_ELEMENTS
        for m in pl.range(0, n_rows):
            vf.store_align(tile + m * row_stride + half_off, zero_reg, mask)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
#  VF: 清零 tile (FP16)
# ================================================================
@pl.vector_function
def _vf_tile_zero_f16(
    tile,
    n_rows: pl.DT_INT64,
    n_cols: pl.DT_INT64,
):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    halves = n_cols // BIT16_REG_ELEMENTS
    row_stride = n_cols
    zero_reg = vf.full(0.0, dtype=pl.DT_FP16)
    for half in pl.range(0, halves):
        half_off = half * BIT16_REG_ELEMENTS
        for m in pl.range(0, n_rows):
            vf.store_align(tile + m * row_stride + half_off, zero_reg, mask)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
#  VF: 清零 tile (BF16)
# ================================================================
@pl.vector_function
def _vf_tile_zero_bf16(
    tile,
    n_rows: pl.DT_INT64,
    n_cols: pl.DT_INT64,
):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_BF16)
    halves = n_cols // BIT16_REG_ELEMENTS
    row_stride = n_cols
    zero_reg = vf.full(0.0, dtype=pl.DT_BF16)
    for half in pl.range(0, halves):
        half_off = half * BIT16_REG_ELEMENTS
        for m in pl.range(0, n_rows):
            vf.store_align(tile + m * row_stride + half_off, zero_reg, mask)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
#  VF: 掩码清零 — 将非有效 token 对应的 d_kv/d_score 行置零
# ================================================================
@pl.vector_function
def _vf_mask_cache_fill(
    d_score_tile,
    dkv_tile,
    row: pl.DT_INT64,
    d_deal_size: pl.DT_INT64,
    d_stride: pl.DT_INT64,
):
    if row > 0:
        mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        halves = d_deal_size // FLOAT_REG_ELEMENTS
        vreg_zero = vf.full(0.0, dtype=pl.DT_FP32)
        for h_idx in pl.range(0, halves):
            d_offset = h_idx * FLOAT_REG_ELEMENTS
            for r_idx in pl.range(0, row):
                vf.store_align(
                    d_score_tile + r_idx * d_stride + d_offset, vreg_zero, mask
                )
                vf.store_align(dkv_tile + r_idx * d_stride + d_offset, vreg_zero, mask)
        vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
#  VF: 跨 block 归约 — dApe[m,:] += Σ_k d_score[k,m,:]（per-round 调用）
# ================================================================
@pl.vector_function
def _vf_reduce_dscore_to_ape(
    d_score_tile,
    ape_tile,
    n_blocks: pl.DT_INT64,
    n_rows_per_block: pl.DT_INT64,
    d_deal_size: pl.DT_INT64,
    d_stride: pl.DT_INT64,
):
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    halves = d_deal_size // FLOAT_REG_ELEMENTS
    row_stride = d_stride
    block_stride = n_rows_per_block * row_stride
    ape_row_stride = d_stride
    for half in pl.range(0, halves):
        half_off = half * FLOAT_REG_ELEMENTS
        for m in pl.range(0, n_rows_per_block):
            ape_off = m * ape_row_stride + half_off
            # 累加起点 = ape_tile 当前值（round0 已清零 / round>0 已 load ws 旧值）
            ape_reg = vf.load_align(ape_tile + ape_off, 0)
            # Kahan 补偿累加：跨 block 的 d_score → ape 顺序累加在长序列/相消场景下
            # 舍入噪声被放大（d_ape 是纯 vec 求和，无 matmul 洗噪），需带补偿项
            ape_comp = vf.full(0.0, dtype=pl.DT_FP32)
            for k in pl.range(0, n_blocks):
                block_off = k * block_stride
                row_off = block_off + m * row_stride + half_off
                vreg_d_score = vf.load_align(d_score_tile + row_off, 0)
                # Kahan 补偿累加（s 累加和，c 补偿项）
                vreg_y = vf.sub(vreg_d_score, ape_comp, mask)  # y = x − c
                vreg_t = vf.add(ape_reg, vreg_y, mask)  # t = s + y
                vreg_c = vf.sub(vreg_t, ape_reg, mask)  # c = (t − s) − y
                vreg_c = vf.sub(vreg_c, vreg_y, mask)  # c = c − y
                ape_reg = vf.move(vreg_t, mask)  # s = t
                ape_comp = vf.move(vreg_c, mask)  # c 更新
            vf.store_align(ape_tile + ape_off, ape_reg, mask)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
#  VF: Kahan 补偿累加 — acc_tile += ld_tile（comp_tile 跨行保持补偿项）
# ================================================================
@pl.vector_function
def _vf_kahan_accumulate(
    acc_tile,
    ld_tile,
    comp_tile,
    n: pl.DT_INT64,
):
    """逐元素 Kahan：y = x - c; t = s + y; c = (t - s) - y; s = t。
    用于 Phase 3 跨核/跨轮 partial 的 fp32 顺序累加——长序列、多项相消场景下
    消除累加舍入（误差从 O(N·eps·相消倍数) 降至仅剩每项 fp32 存储舍入）。"""
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    halves = n // FLOAT_REG_ELEMENTS
    for half in pl.range(0, halves):
        off = half * FLOAT_REG_ELEMENTS
        vreg_ld = vf.load_align(ld_tile, off)
        vreg_acc = vf.load_align(acc_tile, off)
        vreg_comp = vf.load_align(comp_tile, off)
        vreg_y = vf.sub(vreg_ld, vreg_comp, mask)
        vreg_t = vf.add(vreg_acc, vreg_y, mask)
        vreg_c = vf.sub(vreg_t, vreg_acc, mask)
        vreg_c = vf.sub(vreg_c, vreg_y, mask)
        vf.store_align(acc_tile + off, vreg_t, mask)
        vf.store_align(comp_tile + off, vreg_c, mask)
    vf.mem_bar(mode=pl.MemBarMode.VST_VLD)


# ================================================================
#  Helper: get start position / seq used / seq length
# ================================================================
def _get_start_pos(b_idx, start_pos, ctx):
    result = 0
    if start_pos is not None:
        result = 0 + pl.getval(
            pl.make_tensor(start_pos, [ctx.batch_size], [1], dtype=pl.DT_INT32), b_idx
        )
    return result


def _get_seq_length(b_idx, cu_seqlens, ctx):
    result = ctx.seq_size
    if ctx.layout == 1:  # TH (1=TH)
        result = (
            0
            + pl.getval(
                pl.make_tensor(
                    cu_seqlens, [ctx.batch_size + 1], [1], dtype=pl.DT_INT32
                ),
                b_idx + 1,
            )
            - pl.getval(
                pl.make_tensor(
                    cu_seqlens, [ctx.batch_size + 1], [1], dtype=pl.DT_INT32
                ),
                b_idx,
            )
        )
    return result


def _get_seq_used(b_idx, seq_used, cu_seqlens, ctx):
    if seq_used is not None:
        result = 0 + pl.getval(
            pl.make_tensor(seq_used, [ctx.batch_size], [1], dtype=pl.DT_INT32), b_idx
        )
    else:
        result = _get_seq_length(b_idx, cu_seqlens, ctx)
    return result


# ================================================================
#  Helper: 将 (b, s) 映射为全局 token 索引 tIdx，BSH/TH 统一
# ================================================================
def _get_token_idx(b_idx, s_idx, cu_seqlens, ctx):
    result = b_idx * ctx.seq_size + s_idx
    if ctx.layout == 1:
        result = (
            0
            + pl.getval(
                pl.make_tensor(
                    cu_seqlens, [ctx.batch_size + 1], [1], dtype=pl.DT_INT32
                ),
                b_idx,
            )
            + s_idx
        )
    return result


# ================================================================
#  Helper: 计算 (bStart,sStart) 到 (bEnd,sEnd) 之间的行数，sEnd 左闭右开
# ================================================================
def _get_row_count(b_start, s_start, b_end, s_end, cu_seqlens, ctx):
    result = _get_token_idx(b_end, s_end, cu_seqlens, ctx) - _get_token_idx(
        b_start, s_start, cu_seqlens, ctx
    )
    return result


# ================================================================
#  Helper: 计算位置 (bIdx, sIdx) 之前的压缩块总数
# ================================================================
def _get_cmp_block_count(b_idx, s_idx, start_pos, seq_used, cu_seqlens, ctx):
    """位置 (bIdx, sIdx) 之前的压缩块总数（按对齐位置计数）。

    语义与 blkInBatch 的 _ceil_div(cmpLimit-startPos, cmpRatio) 等价：
    startPos%cmpRatio!=0 时首块（部分块）计 1 块，末尾不足一块不计。
    修改时须与 _skip_blocks/_process_scatter/_arrange_x 的 blkInBatch 保持一致。
    """
    result = 0
    for bb in pl.range(0, b_idx):
        b_start_pos = _get_start_pos(bb, start_pos, ctx)
        b_seq_length = _get_seq_used(bb, seq_used, cu_seqlens, ctx)
        cmp_end = (b_start_pos + b_seq_length) // ctx.cmp_ratio
        if cmp_end > b_start_pos // ctx.cmp_ratio:
            result += cmp_end - (b_start_pos // ctx.cmp_ratio)
    b_start_pos = _get_start_pos(b_idx, start_pos, ctx)
    last_s = (
        _trunc(
            _get_seq_used(b_idx, seq_used, cu_seqlens, ctx) + b_start_pos, ctx.cmp_ratio
        )
        - b_start_pos
    )
    result += (
        min(last_s, s_idx) + b_start_pos
    ) // ctx.cmp_ratio - b_start_pos // ctx.cmp_ratio
    return result


# ================================================================
#  Helper: 将全局 token 索引 tIdx 反向映射为 (bIdx, sIdx)
# ================================================================
def _get_pos_from_token_idx(t_idx, cu_seqlens, ctx):
    # TH（layout==1）时 tiling 的 seq_size 恒为 0，
    # 无条件 // 与 % 会除零；仅在 TND 分支做整除/取模，TH 用 cu_seqlens 反查。
    result_b = 0
    result_s = 0
    if ctx.layout == 1:
        cu_tensor = pl.make_tensor(
            cu_seqlens, [ctx.batch_size + 1], [1], dtype=pl.DT_INT32
        )
        result_b = 0
        while result_b < ctx.batch_size:
            if t_idx < pl.getval(cu_tensor, result_b + 1):
                result_s = t_idx - pl.getval(cu_tensor, result_b)
                break
            result_b += 1
    else:
        result_b = t_idx // ctx.seq_size
        result_s = t_idx % ctx.seq_size
    return result_b, result_s


# ================================================================
#  Helper: advance block traversal（scatter/x 搬运与 dX reduce 共用）
# ================================================================
def _skip_blocks(block_count, b_idx, sc_idx, start_pos, seq_used, cu_seqlens, ctx):
    skipped = 0
    while skipped < block_count:
        b_start_pos = _get_start_pos(b_idx, start_pos, ctx)
        sq_val = _get_seq_used(b_idx, seq_used, cu_seqlens, ctx)
        cmp_limit = (b_start_pos + sq_val) // ctx.cmp_ratio * ctx.cmp_ratio
        # startPos%cmpRatio!=0 时首块为部分块但仍计 1 块 → 向上取整（_ceil_div）
        blk_in_batch = _ceil_div(cmp_limit - b_start_pos, ctx.cmp_ratio)
        remaining = blk_in_batch - sc_idx
        if remaining > 0:
            taken = min(block_count - skipped, remaining)
            skipped += taken
            sc_idx += taken
        if sc_idx >= blk_in_batch:
            sc_idx = 0
            b_idx += 1
        if b_idx >= ctx.batch_size:
            break
    return b_idx, sc_idx


# ================================================================
#  Unified Compressor Grad Kernel
# ================================================================


# ================================================================
#  Phase 2 matmul sub-functions（从 kernel 提取，coff=1/2 统一）
# ================================================================
def _mm1_nl0_block(
    matmul_ctx,
    n_tile_rows,
    d_coff_idx,
    dx_row_off,
    h,
    w_idx,
    n_l0,
    cv_l0b,
    cv_l0c,
    w_l1,
    l0a,
    d_x_result_gm,
):
    """mm1 nL0 内层：L0B/L0C 轮转 + matmul（w_idx=0 首次写，w_idx=1 累加）+ store dX partial"""
    l0b = cv_l0b.next()
    l0c = cv_l0c.next()
    pl.set_validshape(l0b, [D_BASE_SIZE, H_BASE_SIZE])
    pl.set_validshape(l0c, [n_tile_rows, H_BASE_SIZE])
    pl.move(l0b, w_l1, offset=[0, n_l0])
    if w_idx == 0:
        # 尾轮 nTileRows=0(coff=1 subVecIdx=1)时跳过 0 行 matmul(aMatrixRow 下限 1)
        if n_tile_rows > 0:
            pl.matmul(l0c, l0a, l0b)
    else:
        if n_tile_rows > 0:
            pl.matmul_acc(l0c, l0c, l0a, l0b)
        # 每核独立覆盖写，消除原子加的并发顺序不确定引入的不确定性问题
        pl.store(d_x_result_gm, l0c, [d_coff_idx, dx_row_off, h + n_l0])


def _mm1_sub_tile(
    m1s_matmul_ctx,
    m1s_h,
    m1s_w_idx,
    m1s_sub_vec_idx,
    m1s_db_idx,
    m1s_cv_l0a,
    m1s_cv_l0b,
    m1s_cv_l0c,
    m1s_l1_w_db,
    m1s_l1_kv0,
    m1s_l1_kv1,
    m1s_l1_sb0,
    m1s_l1_sb1,
    m1s_wkv_t,
    m1s_wgate_t,
    m1s_d_x_result_gm,
    m1s_n_start,
    m1s_dx_row_base,
):
    """mm1 单个 (wIdx, subVecIdx) 块：L0A 搬移 + w 权重加载 + nL0 内层 matmul"""
    n_tile_rows = (
        m1s_matmul_ctx.n_tile_rows0
        if m1s_sub_vec_idx == 0
        else m1s_matmul_ctx.n_tile_rows1
    )
    # coff=1 M 轴子槽行距 = dealScNum*cmpRatio（cr|128 时 = D_BASE_SIZE）
    m_off = (
        m1s_sub_vec_idx * m1s_matmul_ctx.deal_sc_num * m1s_matmul_ctx.cmp_ratio
        if Coff == 1
        else 0
    )
    d_coff_idx = 0 if Coff == 1 else m1s_sub_vec_idx
    l0a = m1s_cv_l0a.next()
    pl.set_validshape(l0a, [n_tile_rows, D_BASE_SIZE])
    w_l1 = (
        m1s_l1_w_db.next()
        if (m1s_sub_vec_idx == 0 or Coff == 2)
        else m1s_l1_w_db.current()
    )
    src_l1 = (
        (m1s_l1_kv0 if m1s_sub_vec_idx == 0 else m1s_l1_kv1)
        if m1s_w_idx == 0
        else (m1s_l1_sb0 if m1s_sub_vec_idx == 0 else m1s_l1_sb1)
    )
    pl.set_validshape(src_l1, [n_tile_rows, D_BASE_SIZE])
    pl.move(l0a, src_l1)
    pl.set_validshape(w_l1, [D_BASE_SIZE, H_L1_BASE_SIZE])
    if m1s_sub_vec_idx == 0 or Coff == 2:
        w_row_off = 0 if Coff == 1 else m1s_sub_vec_idx * m1s_matmul_ctx.head_dim
        if m1s_w_idx == 0:
            pl.load(w_l1, m1s_wkv_t, [m1s_n_start + w_row_off, m1s_h])
        else:
            pl.load(w_l1, m1s_wgate_t, [m1s_n_start + w_row_off, m1s_h])
    for n_l0 in pl.range(0, H_L1_BASE_SIZE, H_BASE_SIZE):
        _mm1_nl0_block(
            m1s_matmul_ctx,
            n_tile_rows,
            d_coff_idx,
            m1s_dx_row_base + m_off,
            m1s_h,
            m1s_w_idx,
            n_l0,
            m1s_cv_l0b,
            m1s_cv_l0c,
            w_l1,
            l0a,
            m1s_d_x_result_gm,
        )


def _mm1_merged_phase(
    mph_matmul_ctx,
    mph_sub_vec_idx,
    mph_w_idx,
    mph_first,
    mph_lc0,
    mph_lc1,
    mph_cv_l0a,
    mph_cv_l0b,
    mph_l1_w_db,
    mph_l1_kv0,
    mph_l1_kv1,
    mph_l1_sb0,
    mph_l1_sb1,
    mph_wkv_t,
    mph_wgate_t,
    mph_n_start,
    mph_h,
):
    """单 (sv,wIdx) 相位——l0a 装载 + wkv/wgate L1 加载 + l0b 双块
    + matmul/matmul_acc（首相位覆盖写，其余原地累加）进同一对 l0c"""
    n_tile_rows = mph_matmul_ctx.n_tile_rows0
    w_l1 = mph_l1_w_db.next()
    src_l1 = (
        (mph_l1_kv0 if mph_sub_vec_idx == 0 else mph_l1_kv1)
        if mph_w_idx == 0
        else (mph_l1_sb0 if mph_sub_vec_idx == 0 else mph_l1_sb1)
    )
    # KHS（coff=1 & cr=2 & headDim=512）：sv 即 K 半区序号，wkv/wgate 行偏移 =
    # k*D_BASE（本核 K 范围 [nStart, nStart+2*D_BASE) 内的半区）；C4 语义不变
    w_row_off = (
        mph_sub_vec_idx * D_BASE_SIZE
        if (
            Coff == 1
            and mph_matmul_ctx.cmp_ratio == 2
            and mph_matmul_ctx.head_dim == 512
        )
        else mph_sub_vec_idx * mph_matmul_ctx.head_dim
    )
    l0a = mph_cv_l0a.next()
    pl.set_validshape(l0a, [n_tile_rows, D_BASE_SIZE])
    pl.set_validshape(src_l1, [n_tile_rows, D_BASE_SIZE])
    pl.move(l0a, src_l1)
    pl.set_validshape(w_l1, [D_BASE_SIZE, H_L1_BASE_SIZE])
    if mph_w_idx == 0:
        pl.load(w_l1, mph_wkv_t, [mph_n_start + w_row_off, mph_h])
    else:
        pl.load(w_l1, mph_wgate_t, [mph_n_start + w_row_off, mph_h])
    lb0 = mph_cv_l0b.next()
    lb1 = mph_cv_l0b.next()
    pl.set_validshape(lb0, [D_BASE_SIZE, H_BASE_SIZE])
    pl.set_validshape(lb1, [D_BASE_SIZE, H_BASE_SIZE])
    pl.move(lb0, w_l1, offset=[0, 0])
    pl.move(lb1, w_l1, offset=[0, H_BASE_SIZE])
    if mph_first:
        pl.matmul(mph_lc0, l0a, lb0)
        pl.matmul(mph_lc1, l0a, lb1)
    else:
        pl.matmul_acc(mph_lc0, mph_lc0, l0a, lb0)
        pl.matmul_acc(mph_lc1, mph_lc1, l0a, lb1)


def _mm1_sub_tile_merged(
    m1sm_matmul_ctx,
    m1sm_h,
    m1sm_cv_l0a,
    m1sm_cv_l0b,
    m1sm_cv_l0c,
    m1sm_l1_w_db,
    m1sm_l1_kv0,
    m1sm_l1_kv1,
    m1sm_l1_sb0,
    m1sm_l1_sb1,
    m1sm_wkv_t,
    m1sm_wgate_t,
    m1sm_d_x_result_gm,
    m1sm_n_start,
    m1sm_dx_row_base,
):
    """coff=2 & cmpRatio=4 单 h 块——prev/cur 双通道 × wkv/wgate
    4 相位连 acc 进同一对 l0c，末尾一次覆盖写 plane 0（完整 dX）。

    l0c 每 h 块 next()×2，4 缓冲组按 h 奇偶轮换 {#0,#1}/{#2,#3} 保持跨 h 流水重叠；
    sv0/sv1 结果合入同一次 store，同地址写写对与原子加 RMW 全部消除（det 非确定
    根治），store 次数较原始 4→2。"""
    n_tile_rows = m1sm_matmul_ctx.n_tile_rows0
    lc0 = m1sm_cv_l0c.next()
    lc1 = m1sm_cv_l0c.next()
    pl.set_validshape(lc0, [n_tile_rows, H_BASE_SIZE])
    pl.set_validshape(lc1, [n_tile_rows, H_BASE_SIZE])
    _mm1_merged_phase(
        m1sm_matmul_ctx,
        0,
        0,
        True,
        lc0,
        lc1,
        m1sm_cv_l0a,
        m1sm_cv_l0b,
        m1sm_l1_w_db,
        m1sm_l1_kv0,
        m1sm_l1_kv1,
        m1sm_l1_sb0,
        m1sm_l1_sb1,
        m1sm_wkv_t,
        m1sm_wgate_t,
        m1sm_n_start,
        m1sm_h,
    )
    _mm1_merged_phase(
        m1sm_matmul_ctx,
        1,
        0,
        False,
        lc0,
        lc1,
        m1sm_cv_l0a,
        m1sm_cv_l0b,
        m1sm_l1_w_db,
        m1sm_l1_kv0,
        m1sm_l1_kv1,
        m1sm_l1_sb0,
        m1sm_l1_sb1,
        m1sm_wkv_t,
        m1sm_wgate_t,
        m1sm_n_start,
        m1sm_h,
    )
    _mm1_merged_phase(
        m1sm_matmul_ctx,
        0,
        1,
        False,
        lc0,
        lc1,
        m1sm_cv_l0a,
        m1sm_cv_l0b,
        m1sm_l1_w_db,
        m1sm_l1_kv0,
        m1sm_l1_kv1,
        m1sm_l1_sb0,
        m1sm_l1_sb1,
        m1sm_wkv_t,
        m1sm_wgate_t,
        m1sm_n_start,
        m1sm_h,
    )
    _mm1_merged_phase(
        m1sm_matmul_ctx,
        1,
        1,
        False,
        lc0,
        lc1,
        m1sm_cv_l0a,
        m1sm_cv_l0b,
        m1sm_l1_w_db,
        m1sm_l1_kv0,
        m1sm_l1_kv1,
        m1sm_l1_sb0,
        m1sm_l1_sb1,
        m1sm_wkv_t,
        m1sm_wgate_t,
        m1sm_n_start,
        m1sm_h,
    )
    pl.store(m1sm_d_x_result_gm, lc0, [0, m1sm_dx_row_base, m1sm_h])
    pl.store(m1sm_d_x_result_gm, lc1, [0, m1sm_dx_row_base, m1sm_h + H_BASE_SIZE])


def _compute_dx_partial(
    dx_matmul_ctx,
    dx_db_idx,
    dx_cv_l0a,
    dx_cv_l0b,
    dx_cv_l0c,
    dx_l1_w_db,
    dx_l1_kv0,
    dx_l1_kv1,
    dx_l1_sb0,
    dx_l1_sb1,
    dx_wkv_t,
    dx_wgate_t,
    dx_d_x_result_gm,
):
    """Matmul #1: dkv@wkv + dsb@wgate → dX partial（h×wIdx×subVecIdx 三重循环骨架）"""
    cube_core_idx = pl.get_block_idx()
    group_size = dx_matmul_ctx.group_size
    group_num = dx_matmul_ctx.group_num
    group_idx = cube_core_idx // group_size
    intra_group_idx = cube_core_idx % group_size
    # KHS（coff=1 & cr=2 & headDim=512）：组内按 K 半区切（每核 K 范围 2*D_BASE）
    n_start = (
        intra_group_idx * D_BASE_SIZE * 2
        if (
            Coff == 1 and dx_matmul_ctx.cmp_ratio == 2 and dx_matmul_ctx.head_dim == 512
        )
        else intra_group_idx * D_BASE_SIZE
    )
    dx_row_base = (
        dx_db_idx * dx_matmul_ctx.cube_core_num + cube_core_idx
    ) * dx_matmul_ctx.cube_m_base_size
    # h-split: 本核 hidden 列分片 [h_lo, h_hi)（组内 K 覆盖不变，仅列收窄；
    # dX ws 槽位仍按核，列分片写）
    h_split = dx_matmul_ctx.h_split
    if h_split > 1:
        dx_h_part = group_idx % h_split
        dx_h_slice = dx_matmul_ctx.hidden_size // h_split
        dx_h_lo = dx_h_part * dx_h_slice
        dx_h_hi = dx_h_lo + dx_h_slice
    else:
        dx_h_lo = 0
        dx_h_hi = dx_matmul_ctx.hidden_size
    # coff=2 & cmpRatio=4 走 4 相位连 acc 单 store 路径
    # （plane0 直接落完整 dX；phase-3 只读 plane 0，next-block/dXCache 分支失活）
    # KHS: coff=1 & cr=2 & headDim=512 同走 merged——sv=K 半区，4 相位
    # （kv/sb × k0/k1）连 acc 落 K 合并 partial（组内 plane 数 4→2）
    dx_merged = (Coff == 2 and dx_matmul_ctx.cmp_ratio == 4) or (
        Coff == 1 and dx_matmul_ctx.cmp_ratio == 2 and dx_matmul_ctx.head_dim == 512
    )
    for h in pl.range(dx_h_lo, dx_h_hi, H_L1_BASE_SIZE):
        if dx_merged:
            _mm1_sub_tile_merged(
                dx_matmul_ctx,
                h,
                dx_cv_l0a,
                dx_cv_l0b,
                dx_cv_l0c,
                dx_l1_w_db,
                dx_l1_kv0,
                dx_l1_kv1,
                dx_l1_sb0,
                dx_l1_sb1,
                dx_wkv_t,
                dx_wgate_t,
                dx_d_x_result_gm,
                n_start,
                dx_row_base,
            )
        else:
            for w_idx in pl.range(0, 2):
                for sub_vec_idx in pl.range(0, 2):
                    _mm1_sub_tile(
                        dx_matmul_ctx,
                        h,
                        w_idx,
                        sub_vec_idx,
                        dx_db_idx,
                        dx_cv_l0a,
                        dx_cv_l0b,
                        dx_cv_l0c,
                        dx_l1_w_db,
                        dx_l1_kv0,
                        dx_l1_kv1,
                        dx_l1_sb0,
                        dx_l1_sb1,
                        dx_wkv_t,
                        dx_wgate_t,
                        dx_d_x_result_gm,
                        n_start,
                        dx_row_base,
                    )


def _mm2_store(
    round_idx,
    w_idx,
    row_off,
    col_off,
    l0c,
    d_wkv_result_gm,
    d_w_gate_result_gm,
):
    """mm2 单个 (wIdx) 结果写回：round 0覆盖写 / round 1+ 原子加（跨轮累加）"""
    if w_idx == 0:
        if round_idx == 0:
            pl.store(d_wkv_result_gm, l0c, [row_off, col_off])
        else:
            pl.store(
                d_wkv_result_gm, l0c, [row_off, col_off], atomic=pl.AtomicType.AtomicAdd
            )
    else:
        if round_idx == 0:
            pl.store(d_w_gate_result_gm, l0c, [row_off, col_off])
        else:
            pl.store(
                d_w_gate_result_gm,
                l0c,
                [row_off, col_off],
                atomic=pl.AtomicType.AtomicAdd,
            )


def _mm2_l0a_load(
    m2l_matmul_ctx,
    m2l_sub_vec_idx,
    m2l_w_idx,
    m2l_n_tile_rows,
    m2l_m_start,
    m2l_h,
    m2l_l0a,
    m2l_w_l1,
    m2l_l1_kv0_t,
    m2l_l1_kv1_t,
    m2l_l1_sb0_t,
    m2l_l1_sb1_t,
    m2l_x_arrange_gm,
):
    """mm2 nL0==0 时：L0A 搬移（dkv/dsb 半区）+ x 权重加载到 L1W（w_idx==0 时）"""
    src_l1 = (
        (m2l_l1_kv0_t if m2l_sub_vec_idx == 0 else m2l_l1_kv1_t)
        if m2l_w_idx == 0
        else (m2l_l1_sb0_t if m2l_sub_vec_idx == 0 else m2l_l1_sb1_t)
    )
    pl.set_validshape(src_l1, [D_BASE_SIZE, m2l_n_tile_rows])
    pl.move(m2l_l0a, src_l1)
    if m2l_w_idx == 0:
        x_off = (
            m2l_m_start
            + m2l_sub_vec_idx * m2l_matmul_ctx.deal_sc_num * m2l_matmul_ctx.cmp_ratio
            if Coff == 1
            else m2l_m_start
        )
        # sv0 的 L1 已是移位 prev（= block v+1 的 prev 通道），
        # x 行 = block v 自身槽位行 [mStart, mStart+dts*cr)，不再回退 cr（头部行）
        if Coff == 2 and m2l_sub_vec_idx == 0 and m2l_matmul_ctx.cmp_ratio != 4:
            x_off = x_off - m2l_matmul_ctx.cmp_ratio
        pl.set_validshape(m2l_w_l1, [m2l_n_tile_rows, H_L1_BASE_SIZE])
        # x 单平面（组内成员 0 在 Phase 1 写入）
        pl.load(m2l_w_l1, m2l_x_arrange_gm, [0, x_off, m2l_h])


def _mm2_core(
    m2c_matmul_ctx,
    m2c_round_idx,
    m2c_sub_vec_idx,
    m2c_w_idx,
    m2c_n_l0,
    m2c_h,
    m2c_dw_row_base,
    m2c_m_start,
    m2c_cv_l0a,
    m2c_cv_l0b,
    m2c_cv_l0c,
    m2c_l1_w_db,
    m2c_l1_kv0_t,
    m2c_l1_kv1_t,
    m2c_l1_sb0_t,
    m2c_l1_sb1_t,
    m2c_x_arrange_gm,
    m2c_d_wkv_result_gm,
    m2c_d_w_gate_result_gm,
):
    """mm2 单个 (wIdx) 核心：L0A/L0B/L0C 轮转 + matmul + 结果写回"""
    n_tile_rows = (
        m2c_matmul_ctx.n_tile_rows0
        if m2c_sub_vec_idx == 0
        else m2c_matmul_ctx.n_tile_rows1
    )
    l0a = m2c_cv_l0a.next()
    pl.set_validshape(l0a, [D_BASE_SIZE, n_tile_rows])
    w_l1 = (
        m2c_l1_w_db.next()
        if (m2c_n_l0 == 0 and m2c_w_idx == 0)
        else m2c_l1_w_db.current()
    )
    if m2c_n_l0 == 0:
        _mm2_l0a_load(
            m2c_matmul_ctx,
            m2c_sub_vec_idx,
            m2c_w_idx,
            n_tile_rows,
            m2c_m_start,
            m2c_h,
            l0a,
            w_l1,
            m2c_l1_kv0_t,
            m2c_l1_kv1_t,
            m2c_l1_sb0_t,
            m2c_l1_sb1_t,
            m2c_x_arrange_gm,
        )
    l0b = m2c_cv_l0b.next() if m2c_w_idx == 0 else m2c_cv_l0b.current()
    l0c = m2c_cv_l0c.next()
    pl.set_validshape(l0b, [n_tile_rows, H_BASE_SIZE])
    pl.set_validshape(l0c, [D_BASE_SIZE, H_BASE_SIZE])
    pl.move(l0b, w_l1, offset=[0, m2c_n_l0])
    if Coff == 1 and m2c_sub_vec_idx == 1:
        if n_tile_rows > 0:
            pl.matmul_acc(l0c, l0c, l0a, l0b)
    else:
        pl.matmul(l0c, l0a, l0b)
    if m2c_sub_vec_idx == 1 or Coff == 2:
        dw_row_off = 0 if Coff == 1 else m2c_sub_vec_idx * m2c_matmul_ctx.head_dim
        _mm2_store(
            m2c_round_idx,
            m2c_w_idx,
            m2c_dw_row_base + dw_row_off,
            m2c_h + m2c_n_l0,
            l0c,
            m2c_d_wkv_result_gm,
            m2c_d_w_gate_result_gm,
        )


def _mm2_core_khs_pair(
    m2k_matmul_ctx,
    m2k_round_idx,
    m2k_k_half,
    m2k_w_idx,
    m2k_n_l0,
    m2k_h,
    m2k_dw_row_base,
    m2k_m_start_a,
    m2k_m_start_b,
    m2k_n_rows_a,
    m2k_n_rows_b,
    m2k_w_l1_a,
    m2k_w_l1_b,
    m2k_cv_l0a,
    m2k_cv_l0b,
    m2k_cv_l0c,
    m2k_l1_kv0_a,
    m2k_l1_kv1_a,
    m2k_l1_sb0_a,
    m2k_l1_sb1_a,
    m2k_l1_kv0_b,
    m2k_l1_kv1_b,
    m2k_l1_sb0_b,
    m2k_l1_sb1_b,
    m2k_d_wkv_result_gm,
    m2k_d_w_gate_result_gm,
):
    """KHS-P mm2 核心块：配对窗口 (wA, wB) 双累加单写回

    单 (kHalf, wIdx, nL0) 调用：l0a 两槽分别驻留 wA/wB 的 dkv/dsb 半区
    tile（仅 nL0==0 装载；每 (k,w) 4 次 next 恰好 2 槽轮转对齐，nL0=128
    复用同槽）；l0b 先后搬 wA/wB 的 x 列块，matmul(wA) 覆盖写 +
    matmul_acc(wB) 原地累加进同一 l0c，单次 store——dW ws 写流量减半。
    store 轮门 = 激活序 r//2（首激活覆盖写，后续原子加）。
    nB==0（wB 缺席：组工作止于偶轮 / 末窗收尾）时 wB 装载/搬移/累加跳过。
    """
    l0a_a = m2k_cv_l0a.next()
    l0a_b = m2k_cv_l0a.next()
    pl.set_validshape(l0a_a, [D_BASE_SIZE, m2k_n_rows_a])
    pl.set_validshape(l0a_b, [D_BASE_SIZE, m2k_n_rows_b])
    if m2k_n_l0 == 0:
        src_l1_a = (
            (m2k_l1_kv0_a if m2k_k_half == 0 else m2k_l1_kv1_a)
            if m2k_w_idx == 0
            else (m2k_l1_sb0_a if m2k_k_half == 0 else m2k_l1_sb1_a)
        )
        src_l1_b = (
            (m2k_l1_kv0_b if m2k_k_half == 0 else m2k_l1_kv1_b)
            if m2k_w_idx == 0
            else (m2k_l1_sb0_b if m2k_k_half == 0 else m2k_l1_sb1_b)
        )
        pl.set_validshape(src_l1_a, [D_BASE_SIZE, m2k_n_rows_a])
        pl.move(l0a_a, src_l1_a)
        if m2k_n_rows_b > 0:
            pl.set_validshape(src_l1_b, [D_BASE_SIZE, m2k_n_rows_b])
            pl.move(l0a_b, src_l1_b)
    l0b = m2k_cv_l0b.next()
    l0c = m2k_cv_l0c.next()
    pl.set_validshape(l0b, [m2k_n_rows_a, H_BASE_SIZE])
    pl.set_validshape(l0c, [D_BASE_SIZE, H_BASE_SIZE])
    pl.move(l0b, m2k_w_l1_a, offset=[0, m2k_n_l0])
    pl.matmul(l0c, l0a_a, l0b)
    if m2k_n_rows_b > 0:
        pl.set_validshape(l0b, [m2k_n_rows_b, H_BASE_SIZE])
        pl.move(l0b, m2k_w_l1_b, offset=[0, m2k_n_l0])
        pl.matmul_acc(l0c, l0c, l0a_b, l0b)
    _mm2_store(
        m2k_round_idx // 2,
        m2k_w_idx,
        m2k_dw_row_base + m2k_k_half * D_BASE_SIZE,
        m2k_h + m2k_n_l0,
        l0c,
        m2k_d_wkv_result_gm,
        m2k_d_w_gate_result_gm,
    )


def _mm2_sub_block(
    m2b_matmul_ctx,
    m2b_round_idx,
    m2b_sub_vec_idx,
    m2b_n_l0,
    m2b_h,
    m2b_dw_row_base,
    m2b_m_start,
    m2b_cv_l0a,
    m2b_cv_l0b,
    m2b_cv_l0c,
    m2b_l1_w_db,
    m2b_l1_kv0_t,
    m2b_l1_kv1_t,
    m2b_l1_sb0_t,
    m2b_l1_sb1_t,
    m2b_x_arrange_gm,
    m2b_d_wkv_result_gm,
    m2b_d_w_gate_result_gm,
):
    """mm2 nL0 块：wIdx（wkv/wgate）遍历"""
    for w_idx in pl.range(0, 2):
        _mm2_core(
            m2b_matmul_ctx,
            m2b_round_idx,
            m2b_sub_vec_idx,
            w_idx,
            m2b_n_l0,
            m2b_h,
            m2b_dw_row_base,
            m2b_m_start,
            m2b_cv_l0a,
            m2b_cv_l0b,
            m2b_cv_l0c,
            m2b_l1_w_db,
            m2b_l1_kv0_t,
            m2b_l1_kv1_t,
            m2b_l1_sb0_t,
            m2b_l1_sb1_t,
            m2b_x_arrange_gm,
            m2b_d_wkv_result_gm,
            m2b_d_w_gate_result_gm,
        )


def _mm2_sub_vec(
    m2v_matmul_ctx,
    m2v_round_idx,
    m2v_sub_vec_idx,
    m2v_h,
    m2v_dw_row_base,
    m2v_m_start,
    m2v_cv_l0a,
    m2v_cv_l0b,
    m2v_cv_l0c,
    m2v_l1_w_db,
    m2v_l1_kv0_t,
    m2v_l1_kv1_t,
    m2v_l1_sb0_t,
    m2v_l1_sb1_t,
    m2v_x_arrange_gm,
    m2v_d_wkv_result_gm,
    m2v_d_w_gate_result_gm,
):
    """mm2 subVecIdx 块：nL0 遍历"""
    for n_l0 in pl.range(0, H_L1_BASE_SIZE, H_BASE_SIZE):
        _mm2_sub_block(
            m2v_matmul_ctx,
            m2v_round_idx,
            m2v_sub_vec_idx,
            n_l0,
            m2v_h,
            m2v_dw_row_base,
            m2v_m_start,
            m2v_cv_l0a,
            m2v_cv_l0b,
            m2v_cv_l0c,
            m2v_l1_w_db,
            m2v_l1_kv0_t,
            m2v_l1_kv1_t,
            m2v_l1_sb0_t,
            m2v_l1_sb1_t,
            m2v_x_arrange_gm,
            m2v_d_wkv_result_gm,
            m2v_d_w_gate_result_gm,
        )


def _compute_dw_partial(
    dw_matmul_ctx,
    dw_round_idx,
    dw_db_idx,
    dw_cv_l0a,
    dw_cv_l0b,
    dw_cv_l0c,
    dw_l1_w_db,
    dw_l1_kv0_t,
    dw_l1_kv1_t,
    dw_l1_sb0_t,
    dw_l1_sb1_t,
    dw_x_arrange_gm,
    dw_d_wkv_result_gm,
    dw_d_w_gate_result_gm,
):
    """Matmul #2: dkv@x + dsb@x → dWkv/dWgate partial（h×subVecIdx 循环骨架）

    末轮归约方案：round 0 覆盖写初始化固定槽，round 1+ 原子加（跨轮累加），
    ws 单缓冲（无 dbIdx），末轮由 Phase 3 一次跨核归约。
    """
    cube_core_idx = pl.get_block_idx()
    group_size = dw_matmul_ctx.group_size
    group_num = dw_matmul_ctx.group_num
    group_idx = cube_core_idx // group_size
    intra_group_idx = cube_core_idx % group_size
    total_head_dim = dw_matmul_ctx.total_head_dim
    h_split = dw_matmul_ctx.h_split
    # h-split: dW ws 槽位 = 窗口号（team 内 H 个 group 列分片共写同槽，列不相交
    # 无冲突；槽位号与原始 group t 同构，reduce 侧零改动）；x 读 = lead 区域
    if h_split > 1:
        dw_window_idx = group_idx // h_split
        dw_lead_group_idx = dw_window_idx * h_split
        dw_h_part = group_idx % h_split
        dw_h_slice = dw_matmul_ctx.hidden_size // h_split
        dw_h_lo = dw_h_part * dw_h_slice
        dw_h_hi = dw_h_lo + dw_h_slice
    else:
        dw_window_idx = group_idx
        dw_lead_group_idx = group_idx
        dw_h_lo = 0
        dw_h_hi = dw_matmul_ctx.hidden_size
    # KHS（coff=1 & cr=2 & headDim=512）走 _compute_dw_partial_khs_pair，
    # 本函数仅保留原始 sv 路径
    dw_row_base = dw_window_idx * total_head_dim + intra_group_idx * D_BASE_SIZE
    db_row_cnt = dw_matmul_ctx.db_row_cnt
    # group 区域步长用实际值 groupRowStride（与 _arrange_x 写方逐字节对齐）
    m_start = (
        dw_db_idx * db_row_cnt
        + dw_lead_group_idx * dw_matmul_ctx.group_row_stride
        + (Coff - 1) * dw_matmul_ctx.cmp_ratio
    )
    for h in pl.range(dw_h_lo, dw_h_hi, H_L1_BASE_SIZE):
        for sub_vec_idx in pl.range(0, 2):
            _mm2_sub_vec(
                dw_matmul_ctx,
                dw_round_idx,
                sub_vec_idx,
                h,
                dw_row_base,
                m_start,
                dw_cv_l0a,
                dw_cv_l0b,
                dw_cv_l0c,
                dw_l1_w_db,
                dw_l1_kv0_t,
                dw_l1_kv1_t,
                dw_l1_sb0_t,
                dw_l1_sb1_t,
                dw_x_arrange_gm,
                dw_d_wkv_result_gm,
                dw_d_w_gate_result_gm,
            )


def _compute_dw_partial_khs_pair(
    dw_matmul_ctx,
    dw_round_idx,
    dw_round_cnt,
    dw_n_tile_rows_prev,
    dw_cv_l0a,
    dw_cv_l0b,
    dw_cv_l0c,
    dw_l1_w_db,
    dw_l1_kv0_a,
    dw_l1_kv1_a,
    dw_l1_sb0_a,
    dw_l1_sb1_a,
    dw_l1_kv0_b,
    dw_l1_kv1_b,
    dw_l1_sb0_b,
    dw_l1_sb1_b,
    dw_x_arrange_gm,
    dw_d_wkv_result_gm,
    dw_d_w_gate_result_gm,
):
    """KHS-P mm2：配对窗口 (wA=偶窗, wB=奇窗) 合并累加，dW 写回减半

    激活规则（与主循环 khs_pair/khs_tail 门一致）：奇数轮 r 配对
    (r-1, r)；round_cnt 奇数时末窗（偶号）在 r=round_cnt-1 单独收尾
    （wB 置 0 退化）。wA 恒偶号窗 → x 恒读 db 平面 0；wB 恒奇号窗 →
    平面 1。zn tile 组每次激活恰双 next（vec 侧按轮写 slot=round%2，
    偶数轮 mm2 不激活不推进 → 激活时游标恒指 slot0=wA 轮）。
    nA==0（本组无工作）整体跳过；nB==0 时 wB 侧全部跳过。
    """
    cube_core_idx = pl.get_block_idx()
    group_size = dw_matmul_ctx.group_size
    group_idx = cube_core_idx // group_size
    intra_group_idx = cube_core_idx % group_size
    total_head_dim = dw_matmul_ctx.total_head_dim
    h_split = dw_matmul_ctx.h_split
    if h_split > 1:
        dw_window_idx = group_idx // h_split
        dw_lead_group_idx = dw_window_idx * h_split
        dw_h_part = group_idx % h_split
        dw_h_slice = dw_matmul_ctx.hidden_size // h_split
        dw_h_lo = dw_h_part * dw_h_slice
        dw_h_hi = dw_h_lo + dw_h_slice
    else:
        dw_window_idx = group_idx
        dw_lead_group_idx = group_idx
        dw_h_lo = 0
        dw_h_hi = dw_matmul_ctx.hidden_size
    # KHS：本核 K 范围 [intra*2*D_BASE, +2*D_BASE)
    dw_row_base = dw_window_idx * total_head_dim + intra_group_idx * (D_BASE_SIZE * 2)
    is_pair = dw_round_idx % 2 == 1
    n_rows_a = dw_n_tile_rows_prev if is_pair else dw_matmul_ctx.n_tile_rows0
    n_rows_b = dw_matmul_ctx.n_tile_rows0 if is_pair else 0
    if n_rows_a > 0:
        m_base = (
            dw_lead_group_idx * dw_matmul_ctx.group_row_stride
            + (Coff - 1) * dw_matmul_ctx.cmp_ratio
        )
        m_start_a = m_base
        m_start_b = dw_matmul_ctx.db_row_cnt + m_base
        for h in pl.range(dw_h_lo, dw_h_hi, H_L1_BASE_SIZE):
            w_l1_a = dw_l1_w_db.next()
            w_l1_b = dw_l1_w_db.next()
            # x 单平面（组内成员 0 在 Phase 1 写入）；k 半区共读同一行窗
            pl.set_validshape(w_l1_a, [n_rows_a, H_L1_BASE_SIZE])
            pl.load(w_l1_a, dw_x_arrange_gm, [0, m_start_a, h])
            if n_rows_b > 0:
                pl.set_validshape(w_l1_b, [n_rows_b, H_L1_BASE_SIZE])
                pl.load(w_l1_b, dw_x_arrange_gm, [0, m_start_b, h])
            for k_half in pl.range(0, 2):
                for w_idx in pl.range(0, 2):
                    for n_l0 in pl.range(0, H_L1_BASE_SIZE, H_BASE_SIZE):
                        _mm2_core_khs_pair(
                            dw_matmul_ctx,
                            dw_round_idx,
                            k_half,
                            w_idx,
                            n_l0,
                            h,
                            dw_row_base,
                            m_start_a,
                            m_start_b,
                            n_rows_a,
                            n_rows_b,
                            w_l1_a,
                            w_l1_b,
                            dw_cv_l0a,
                            dw_cv_l0b,
                            dw_cv_l0c,
                            dw_l1_kv0_a,
                            dw_l1_kv1_a,
                            dw_l1_sb0_a,
                            dw_l1_sb1_a,
                            dw_l1_kv0_b,
                            dw_l1_kv1_b,
                            dw_l1_sb0_b,
                            dw_l1_sb1_b,
                            dw_d_wkv_result_gm,
                            dw_d_w_gate_result_gm,
                        )


# ================================================================
#  Phase 3 reduce sub-functions（从 kernel 提取）
# ================================================================
def _reduce_ape(
    vec_ctx,
    core_idx,
    group_idx,
    db_idx,
    round_blocks,
    reduce_acc,
    reduce_comp,
    reduce_ld_group,
    tensor_d_ape_flat,
    tensor_d_ape_ws_flat,
):
    """Phase 3: dApe 跨核归约（每核处理 rgStart..rgEnd 的 chunk，累加器从零开始）"""
    core_num = vec_ctx.core_num
    group_num = vec_ctx.group_num
    flat_row_base = db_idx * group_num * (2 // Coff)
    rg_chunk_num = vec_ctx.cmp_size // D_BASE_SIZE
    rg_per_core = rg_chunk_num // core_num
    rg_remain = rg_chunk_num % core_num
    rg_start = core_idx * rg_per_core + (
        core_idx if core_idx < rg_remain else rg_remain
    )
    rg_end = rg_start + rg_per_core + (1 if core_idx < rg_remain else 0)
    rg_start = rg_start * D_BASE_SIZE
    rg_end = rg_end * D_BASE_SIZE
    # validRows：实际写入 tensorApe 的行数（只读被写过的行，与 workspace 初始内容无关）
    # coff=1：每轮每个 vec 子核处理 dealScNum 块，写行号 = groupIdx*2+sub，
    #   写 iff groupIdx*gds + sub*ds < roundBlocks ⟺ 行号 < roundBlocks/ds，
    #   即写行数 = min(ceil(roundBlocks/ds), 2*groupNum)；
    #   原 ceil(roundBlocks/gds)*2 在 roundBlocks 非 ds 整数倍时高估（读入未写
    #   槽位→垃圾）；min(roundBlocks, 2*groupNum) 仅 ds==1 时正确
    # coff=2：每 group 仅 1 行（coffCoef=1），ceil(roundBlocks/gds) 精确
    if Coff == 1:
        valid_rows = min(
            (round_blocks + vec_ctx.deal_sc_num - 1) // vec_ctx.deal_sc_num,
            group_num * 2,
        )
    else:
        valid_rows = (
            round_blocks + vec_ctx.group_deal_sc_num - 1
        ) // vec_ctx.group_deal_sc_num
    # 空区间核（rg_chunk_num < core_num 时 rg_start==rg_end）仍会执行
    # validshape=0 的向量操作并在越界列 load/store（真机零长操作无副作用，
    # ESL 严格断言）——整体跳过
    if rg_start < rg_end:
        pl.set_validshape(reduce_acc, [1, rg_end - rg_start])
        pl.set_validshape(reduce_comp, [1, rg_end - rg_start])
        # 末轮一次性归约：累加器从零开始（输出 tensor 不保证清零，不能读入做 RMW）
        # 跨核/跨轮 partial 的顺序累加在长序列（多项相消 ~1e4）下会放大累加舍入，
        # 超过两方 golden 的块化归约精度 → 用 Kahan 补偿累加消除累加舍入
        _vf_tile_zero(reduce_acc, 1, (rg_end - rg_start))
        _vf_tile_zero(reduce_comp, 1, (rg_end - rg_start))
        for r in pl.range(0, valid_rows):
            reduce_ld = reduce_ld_group.next()
            pl.set_validshape(reduce_ld, [1, rg_end - rg_start])
            pl.load(reduce_ld, tensor_d_ape_ws_flat, [flat_row_base + r, rg_start])
            _vf_kahan_accumulate(reduce_acc, reduce_ld, reduce_comp, rg_end - rg_start)
        pl.store(tensor_d_ape_flat, reduce_acc, [0, rg_start])


def _reduce_d_weight(
    vec_ctx,
    core_idx,
    group_idx,
    db_idx,
    round_blocks,
    reduce_acc,
    reduce_ld_group,
    p3_cast,
    tensor_dw_kv_flat,
    tensor_dw_kv_ws_flat,
    tensor_dw_gate_flat,
    tensor_dw_gate_ws_flat,
):
    """Phase 3: dWkv/dWgate 跨核归约（每核处理 rgStart..rgEnd 的 chunk，累加器从零开始）"""
    core_num = vec_ctx.core_num
    group_num = vec_ctx.group_num
    total_head_dim = vec_ctx.total_head_dim
    flat_row_base = db_idx * group_num
    rg_chunk_num = (total_head_dim * vec_ctx.hidden_size) // D_BASE_SIZE
    rg_per_core = rg_chunk_num // core_num
    rg_remain = rg_chunk_num % core_num
    rg_start = core_idx * rg_per_core + (
        core_idx if core_idx < rg_remain else rg_remain
    )
    rg_end = rg_start + rg_per_core + (1 if core_idx < rg_remain else 0)
    rg_start = rg_start * D_BASE_SIZE
    rg_end = rg_end * D_BASE_SIZE
    valid_rows = (
        round_blocks + vec_ctx.group_deal_sc_num - 1
    ) // vec_ctx.group_deal_sc_num
    for cur_rg_start in pl.range(rg_start, rg_end, (BASE_SIZE * BASE_SIZE)):
        cur_rg_num = min(BASE_SIZE * BASE_SIZE, rg_end - cur_rg_start)
        pl.set_validshape(reduce_acc, [1, cur_rg_num])
        # dWkv：末轮一次性归约，累加器从零开始（输出 tensor 不保证清零，不能读入做 RMW）
        _vf_tile_zero(reduce_acc, 1, cur_rg_num)
        for r in pl.range(0, valid_rows):
            reduce_ld = reduce_ld_group.next()
            pl.set_validshape(reduce_ld, [1, cur_rg_num])
            pl.load(reduce_ld, tensor_dw_kv_ws_flat, [flat_row_base + r, cur_rg_start])
            pl.add(reduce_acc, reduce_acc, reduce_ld)
        pl.set_validshape(p3_cast, [1, cur_rg_num])
        pl.cast(p3_cast, reduce_acc, mode=pl.RoundMode.CAST_ROUND)
        pl.store(tensor_dw_kv_flat, p3_cast, [0, cur_rg_start])
        # dWgate：同上，从零开始
        _vf_tile_zero(reduce_acc, 1, cur_rg_num)
        for r in pl.range(0, valid_rows):
            reduce_ld = reduce_ld_group.next()
            pl.set_validshape(reduce_ld, [1, cur_rg_num])
            pl.load(
                reduce_ld, tensor_dw_gate_ws_flat, [flat_row_base + r, cur_rg_start]
            )
            pl.add(reduce_acc, reduce_acc, reduce_ld)
        pl.set_validshape(p3_cast, [1, cur_rg_num])
        pl.cast(p3_cast, reduce_acc, mode=pl.RoundMode.CAST_ROUND)
        pl.store(tensor_dw_gate_flat, p3_cast, [0, cur_rg_start])


# ================================================================
#  无压缩块：四输出显式刷 0（totalValid=0 / compressedCnt=0）
# ================================================================
def _zero_outputs(
    zo_core_idx,
    zo_core_num,
    zo_x_rows,
    zo_hidden_size,
    zo_total_head_dim,
    zo_cmp_size,
    zo_d_x,
    zo_d_wkv,
    zo_d_wgate,
    zo_d_ape,
    zo_io_d_type,
    zo_reduce_acc,
    zo_zero_cast,
):
    """无压缩块时对四个输出 GM 显式刷 0，不依赖归约路径的隐式行为。

    各核按 D_BASE_SIZE 块/行分片（与 _reduce_ape/_reduce_d_weight/_reduce_dx
    的分核模式一致）；零 tile 仅初始化一次，循环复用 store 到 GM。
    """
    d_x_out_gm = pl.make_tensor(
        zo_d_x, [zo_x_rows, zo_hidden_size], [zo_hidden_size, 1], dtype=zo_io_d_type
    )
    tensor_dw_kv_flat = pl.make_tensor(
        zo_d_wkv,
        [1, zo_total_head_dim * zo_hidden_size],
        [zo_total_head_dim * zo_hidden_size, 1],
        dtype=zo_io_d_type,
    )
    tensor_dw_gate_flat = pl.make_tensor(
        zo_d_wgate,
        [1, zo_total_head_dim * zo_hidden_size],
        [zo_total_head_dim * zo_hidden_size, 1],
        dtype=zo_io_d_type,
    )
    # ── 零 tile 初始化（一次）：清满 tile 物理空间（BASE_SIZE*BASE_SIZE=16384 元素），
    #    保证后续 d_w/d_ape 任意 cur_w_num/cur_rg_num（≤16384）的 store 读到的都是零 ──
    pl.set_validshape(zo_zero_cast, [1, BASE_SIZE * BASE_SIZE])
    if DataType == 0:  # BF16
        _vf_tile_zero_bf16(zo_zero_cast, 1, BASE_SIZE * BASE_SIZE)
    else:  # FP16
        _vf_tile_zero_f16(zo_zero_cast, 1, BASE_SIZE * BASE_SIZE)
    pl.set_validshape(zo_reduce_acc, [1, BASE_SIZE * BASE_SIZE])
    _vf_tile_zero(zo_reduce_acc, 1, BASE_SIZE * BASE_SIZE)  # FP32 全零（d_ape 用）

    # ── d_x [xRows, hiddenSize]：按行分片（_reduce_dx 同款）──
    rows_per_core = zo_x_rows // zo_core_num
    rows_remain = zo_x_rows % zo_core_num
    r_s = zo_core_idx * rows_per_core + (
        zo_core_idx if zo_core_idx < rows_remain else rows_remain
    )
    r_e = r_s + rows_per_core + (1 if zo_core_idx < rows_remain else 0)
    # 按行 store 前重置 validshape 为[1, zo_hidden_size]：
    # 重置前 validshape = [1, BASE_SIZE * BASE_SIZE] = [1, 16384]
    # 当 zo_hidden_size < 16384 时触发越界写 GM
    pl.set_validshape(zo_zero_cast, [1, zo_hidden_size])
    for r in pl.range(r_s, r_e):
        pl.store(d_x_out_gm, zo_zero_cast, [r, 0])

    # ── d_wkv / d_wgate [totalHeadDim * hiddenSize]：按 D_BASE_SIZE 块分片 ──
    #    （与 _reduce_d_weight 同款：扁平 view + 块分片）
    dw_chunk_num = (zo_total_head_dim * zo_hidden_size) // D_BASE_SIZE
    dw_per_core = dw_chunk_num // zo_core_num
    dw_remain = dw_chunk_num % zo_core_num
    w_s = zo_core_idx * dw_per_core + (
        zo_core_idx if zo_core_idx < dw_remain else dw_remain
    )
    w_e = w_s + dw_per_core + (1 if zo_core_idx < dw_remain else 0)
    w_s = w_s * D_BASE_SIZE
    w_e = w_e * D_BASE_SIZE
    for cur_w_start in pl.range(w_s, w_e, BASE_SIZE * BASE_SIZE):
        cur_w_num = min(BASE_SIZE * BASE_SIZE, w_e - cur_w_start)
        pl.set_validshape(zo_zero_cast, [1, cur_w_num])
        pl.store(tensor_dw_kv_flat, zo_zero_cast, [0, cur_w_start])
        pl.store(tensor_dw_gate_flat, zo_zero_cast, [0, cur_w_start])

    # ── d_ape [1, cmpSize] FP32：按 D_BASE_SIZE 块分片（_reduce_ape 同款）──
    if EnableApe:
        tensor_d_ape_flat = pl.make_tensor(
            zo_d_ape, [1, zo_cmp_size], [zo_cmp_size, 1], dtype=pl.DT_FP32
        )
        rg_chunk_num = zo_cmp_size // D_BASE_SIZE
        rg_per_core = rg_chunk_num // zo_core_num
        rg_remain = rg_chunk_num % zo_core_num
        rg_start = zo_core_idx * rg_per_core + (
            zo_core_idx if zo_core_idx < rg_remain else rg_remain
        )
        rg_end = rg_start + rg_per_core + (1 if zo_core_idx < rg_remain else 0)
        rg_start = rg_start * D_BASE_SIZE
        rg_end = rg_end * D_BASE_SIZE
        for cur_rg_start in pl.range(rg_start, rg_end, BASE_SIZE * BASE_SIZE):
            cur_rg_num = min(BASE_SIZE * BASE_SIZE, rg_end - cur_rg_start)
            pl.set_validshape(zo_reduce_acc, [1, cur_rg_num])
            pl.store(tensor_d_ape_flat, zo_reduce_acc, [0, cur_rg_start])


def _cast_to_l1_channel(
    vec_ctx,
    n_tile_rows,
    deal_tc_size,
    tile_cast,
    tile_nz,
    tile_cast_md,
    tile_nz_md_prev,
    tile_nz_md_cur,
    src_tile,
    temp_tile_group,
    tile_mini_md,
):
    """单通路（dkv/dsb 对称共用）：FP32→FP16 cast + ND→NZ + prev/cur 拆分（coff=1/2 统一）

    coff=2 & cmpRatio=4: prev 通道改为移位提取——md rows [cr, dts*cr)
    （= 各块 v 的 prev(v+1)）+ mini 附加块尾 cr 行，在 temp 内拼接为完整
    [dts*cr, d_deal] 后走原 ND→NZ + insert 路径（nz/L1 侧零改动）；cur 通道不变。"""
    d_deal_size = vec_ctx.d_deal_size
    cmp_ratio = vec_ctx.cmp_ratio
    pl.set_validshape(tile_cast, [n_tile_rows, d_deal_size])
    pl.set_validshape(src_tile, [n_tile_rows, d_deal_size])
    pl.cast(tile_cast, src_tile, mode=pl.RoundMode.CAST_ROUND)
    if Coff == 1:
        pl.set_validshape(tile_nz, [n_tile_rows, d_deal_size])
        pl.move(tile_nz, tile_cast)
    else:
        if cmp_ratio == 4:
            # ── merged prev：主段（移位 cr 行）+ mini 尾段，单 temp 拼接 ──
            main_rows = deal_tc_size * cmp_ratio - cmp_ratio
            temp_tile = temp_tile_group.next()
            if main_rows > 0:
                pl.set_validshape(tile_cast_md, [main_rows, d_deal_size])
                pl.set_validshape(temp_tile, [main_rows, d_deal_size])
                pl.move(temp_tile, tile_cast_md, offset=[cmp_ratio, 0])
            pl.set_validshape(temp_tile, [deal_tc_size * cmp_ratio, d_deal_size])
            temp_tail = temp_tile[main_rows:, :]
            pl.set_validshape(temp_tail, [cmp_ratio, d_deal_size])
            pl.set_validshape(tile_mini_md, [cmp_ratio, d_deal_size])
            pl.move(temp_tail, tile_mini_md)
            pl.set_validshape(temp_tile, [deal_tc_size * cmp_ratio, d_deal_size])
            pl.set_validshape(tile_nz_md_prev, [deal_tc_size * cmp_ratio, d_deal_size])
            pl.move(tile_nz_md_prev, temp_tile)
        else:
            temp_tile = temp_tile_group.next()
            pl.set_validshape(tile_cast_md, [deal_tc_size * cmp_ratio, d_deal_size])
            pl.set_validshape(tile_nz_md_prev, [deal_tc_size * cmp_ratio, d_deal_size])
            pl.set_validshape(temp_tile, [deal_tc_size * cmp_ratio, d_deal_size])
            pl.move(temp_tile, tile_cast_md, offset=[0, 0])
            pl.move(tile_nz_md_prev, temp_tile)
        temp_tile = temp_tile_group.next()
        pl.set_validshape(
            tile_cast_md[:, d_deal_size:], [deal_tc_size * cmp_ratio, d_deal_size]
        )
        pl.set_validshape(tile_nz_md_cur, [deal_tc_size * cmp_ratio, d_deal_size])
        pl.set_validshape(temp_tile, [deal_tc_size * cmp_ratio, d_deal_size])
        pl.move(temp_tile, tile_cast_md, offset=[0, d_deal_size])
        pl.move(tile_nz_md_cur, temp_tile)


def _cast_dkv_dsb_to_l1(
    cdt_vec_ctx,
    cdt_n_tile_rows,
    cdt_deal_tc_size,
    cdt_chunk_idx,
    cdt_tile_temp,
    cdt_tile_dkv_cast,
    cdt_tile_dkv_cast_md,
    cdt_tile_dkv_nz,
    cdt_tile_dkv_nz_md_prev,
    cdt_tile_dkv_nz_md_cur,
    cdt_tile_dsb_cast,
    cdt_tile_dsb_cast_md,
    cdt_tile_dsb_nz,
    cdt_tile_softmax,
    cdt_tile_dsb_nz_md_prev,
    cdt_tile_dsb_nz_md_cur,
    cdt_temp_tile_group,
    cdt_tile_mini_dkv_md,
    cdt_tile_mini_dsb_md,
    cdt_l1_kv0,
    cdt_l1_kv1,
    cdt_l1_sb0,
    cdt_l1_sb1,
):
    """Phase 1: dkv/dsb cast + ND→NZ + insert L1（coff=1/2 统一；句柄由主循环按轮提升传入）"""
    d_deal_size = cdt_vec_ctx.d_deal_size
    cmp_ratio = cdt_vec_ctx.cmp_ratio
    # dkv 通路
    _cast_to_l1_channel(
        cdt_vec_ctx,
        cdt_n_tile_rows,
        cdt_deal_tc_size,
        cdt_tile_dkv_cast,
        cdt_tile_dkv_nz,
        cdt_tile_dkv_cast_md,
        cdt_tile_dkv_nz_md_prev,
        cdt_tile_dkv_nz_md_cur,
        cdt_tile_temp,
        cdt_temp_tile_group,
        cdt_tile_mini_dkv_md,
    )
    # dsb 通路
    _cast_to_l1_channel(
        cdt_vec_ctx,
        cdt_n_tile_rows,
        cdt_deal_tc_size,
        cdt_tile_dsb_cast,
        cdt_tile_dsb_nz,
        cdt_tile_dsb_cast_md,
        cdt_tile_dsb_nz_md_prev,
        cdt_tile_dsb_nz_md_cur,
        cdt_tile_softmax,
        cdt_temp_tile_group,
        cdt_tile_mini_dsb_md,
    )
    # insert L1：next() 已在主循环按轮提升（每通道每轮 1 次，槽位 = round%2 与 cube
    # 锁步），两 chunk 复用同轮句柄——coff=1 各用一对通道；coff=2 同通道分列写入
    if Coff == 1:
        l1_kv = cdt_l1_kv0 if cdt_chunk_idx == 0 else cdt_l1_kv1
        l1_sb = cdt_l1_sb0 if cdt_chunk_idx == 0 else cdt_l1_sb1
        pl.set_validshape(l1_kv, [cdt_n_tile_rows, d_deal_size])
        pl.set_validshape(l1_sb, [cdt_n_tile_rows, d_deal_size])
        pl.insert(l1_kv, cdt_tile_dkv_nz, [0, 0])
        pl.insert(l1_sb, cdt_tile_dsb_nz, [0, 0])
    else:
        col_offset = 0 if cdt_chunk_idx == 0 else d_deal_size
        pl.set_validshape(cdt_l1_kv0, [cdt_deal_tc_size * cmp_ratio, D_BASE_SIZE])
        pl.set_validshape(cdt_l1_kv1, [cdt_deal_tc_size * cmp_ratio, D_BASE_SIZE])
        pl.set_validshape(cdt_l1_sb0, [cdt_deal_tc_size * cmp_ratio, D_BASE_SIZE])
        pl.set_validshape(cdt_l1_sb1, [cdt_deal_tc_size * cmp_ratio, D_BASE_SIZE])
        pl.insert(cdt_l1_kv0, cdt_tile_dkv_nz_md_prev, [0, col_offset])
        pl.insert(cdt_l1_kv1, cdt_tile_dkv_nz_md_cur, [0, col_offset])
        pl.insert(cdt_l1_sb0, cdt_tile_dsb_nz_md_prev, [0, col_offset])
        pl.insert(cdt_l1_sb1, cdt_tile_dsb_nz_md_cur, [0, col_offset])


def _reduce_dx_ws_offset(
    db_idx,
    cube_core_num,
    cube_m_base_size,
    group_size,
    group_deal_sc_num,
    cmp_ratio,
    p3l_sc_idx,
    prev_sc_idx,
    sc_inner_idx,
    h_split,
):
    """dX partial workspace 槽位偏移（相对块号 → group/块内序号映射）
    h-split: 窗口 w 的 team 占核 [w*H*gs, (w+1)*H*gs)，槽位基址按 team 起点；
    team 内第 p 个 group 的第 r 核 = 偏移 (p*gs+r)*m（调用方按 p 分列读取）"""
    rel_sc = p3l_sc_idx - prev_sc_idx
    return (
        db_idx * cube_core_num * cube_m_base_size
        + (rel_sc // group_deal_sc_num) * (h_split * group_size) * cube_m_base_size
        + (rel_sc % group_deal_sc_num) * cmp_ratio
        + sc_inner_idx
    )


def _reduce_dx_setup(
    rdsu_vec_ctx,
    rdsu_core_idx,
    rdsu_round_idx,
    rdsu_b_idx_start,
    rdsu_sc_idx_start,
    rdsu_b_idx_end,
    rdsu_sc_idx_end,
    rdsu_start_pos,
    rdsu_seq_used,
    rdsu_cu_seqlens,
    rdsu_seq_ctx,
):
    """行分片与轮节点计算：返回 7 元组（myRowS/myRowE/startTidx/roundEndScIdx/bStart/sStart/prevScIdx）"""
    core_num = rdsu_vec_ctx.core_num
    round_cnt = rdsu_vec_ctx.round_cnt
    cmp_ratio = rdsu_vec_ctx.cmp_ratio
    batch_size = rdsu_vec_ctx.batch_size
    # start 节点局部副本（避免别名修改传入的 scIdxStart）
    start_sc_idx = rdsu_sc_idx_start
    prev_sc_idx = 0
    # plane0 行 v 已含 prev(v+1)+cur(v) 完整 dX——首块（v=0）
    # 的 prev 产品由上一轮窗口 mini 计入，无需领先块回读（cache 分支自然失效）
    if Coff == 2 and start_sc_idx != 0 and rdsu_vec_ctx.cmp_ratio != 4:
        start_sc_idx -= 1
        prev_sc_idx += 1
    b_start = rdsu_b_idx_start
    b_end = rdsu_b_idx_end - 1 if rdsu_sc_idx_end == 0 else rdsu_b_idx_end
    s_start = (
        0
        if start_sc_idx == 0
        else start_sc_idx * cmp_ratio
        - (_get_start_pos(b_start, rdsu_start_pos, rdsu_seq_ctx) % cmp_ratio)
    )
    s_end = (
        _get_seq_length(b_end, rdsu_cu_seqlens, rdsu_seq_ctx)
        if rdsu_sc_idx_end == 0
        else rdsu_sc_idx_end * cmp_ratio
        - (_get_start_pos(b_end, rdsu_start_pos, rdsu_seq_ctx) % cmp_ratio)
    )
    if rdsu_round_idx == round_cnt - 1:
        b_end = batch_size - 1
        s_end = _get_seq_length(b_end, rdsu_cu_seqlens, rdsu_seq_ctx)
    total_rows = _get_row_count(
        b_start, s_start, b_end, s_end, rdsu_cu_seqlens, rdsu_seq_ctx
    )
    rows_per_core = total_rows // core_num
    rows_remain = total_rows % core_num
    my_row_s = rdsu_core_idx * rows_per_core + (
        rdsu_core_idx if rdsu_core_idx < rows_remain else rows_remain
    )
    my_row_e = my_row_s + rows_per_core + (1 if rdsu_core_idx < rows_remain else 0)
    round_end_sc_idx = (
        _get_cmp_block_count(
            b_end, s_end, rdsu_start_pos, rdsu_seq_used, rdsu_cu_seqlens, rdsu_seq_ctx
        )
        - _get_cmp_block_count(
            b_start,
            s_start,
            rdsu_start_pos,
            rdsu_seq_used,
            rdsu_cu_seqlens,
            rdsu_seq_ctx,
        )
        - 1
    )
    start_tidx = _get_token_idx(b_start, s_start, rdsu_cu_seqlens, rdsu_seq_ctx)
    return (
        my_row_s,
        my_row_e,
        start_tidx,
        round_end_sc_idx,
        b_start,
        s_start,
        prev_sc_idx,
    )


def _reduce_dx_row(
    rdr_vec_ctx,
    rdr_db_idx,
    rdr_prev_sc_idx,
    rdr_p3l_sc_idx,
    rdr_round_end_sc_idx,
    rdr_batch_end_sc_idx,
    rdr_sc_inner_idx,
    rdr_p_idx,
    rdr_slice_w,
    rdr_reduce_acc,
    rdr_reduce_ld_group,
    rdr_d_x_cache_gm,
    rdr_d_x_result_gm,
):
    """单行压缩区累加：跨轮 cache 起算或 result 槽位起算 + 组间累加 + coff=2 下一块累加
    h-split: 按 p 分片（宽 slice_w、列偏移 p*slice_w），team 内第 p 个 group 的
    group_size 个核槽位求和；跨轮 cache 分支仅 H=1 可达（round_cnt>=2 不启用 h-split）"""
    cube_core_num = rdr_vec_ctx.cube_core_num
    group_size = rdr_vec_ctx.group_size
    cube_m_base_size = rdr_vec_ctx.cube_m_base_size
    cmp_ratio = rdr_vec_ctx.cmp_ratio
    group_deal_sc_num = rdr_vec_ctx.group_deal_sc_num
    h_split = rdr_vec_ctx.h_split
    col_off = rdr_p_idx * rdr_slice_w
    if rdr_p3l_sc_idx < rdr_prev_sc_idx:
        ws_offset = rdr_db_idx * cube_core_num * cube_m_base_size + rdr_sc_inner_idx
        pl.set_validshape(rdr_reduce_acc, [1, rdr_slice_w])
        pl.load(
            rdr_reduce_acc,
            rdr_d_x_cache_gm,
            [rdr_db_idx * cmp_ratio + rdr_sc_inner_idx, col_off],
        )
        for r in pl.range(0, group_size):
            reduce_ld = rdr_reduce_ld_group.next()
            pl.set_validshape(reduce_ld, [1, rdr_slice_w])
            pl.load(
                reduce_ld,
                rdr_d_x_result_gm,
                [0, ws_offset + r * cube_m_base_size, col_off],
            )
            pl.add(rdr_reduce_acc, rdr_reduce_acc, reduce_ld)
    else:
        ws_offset = _reduce_dx_ws_offset(
            rdr_db_idx,
            cube_core_num,
            cube_m_base_size,
            group_size,
            group_deal_sc_num,
            cmp_ratio,
            rdr_p3l_sc_idx,
            rdr_prev_sc_idx,
            rdr_sc_inner_idx,
            h_split,
        )
        team_off = ws_offset + rdr_p_idx * group_size * cube_m_base_size
        # plane 0 已含完整 dX（mm1 4 相位连 acc 单次覆盖写）
        rdr_plane = 0 if (Coff == 2 and cmp_ratio == 4) else Coff - 1
        pl.set_validshape(rdr_reduce_acc, [1, rdr_slice_w])
        pl.load(rdr_reduce_acc, rdr_d_x_result_gm, [rdr_plane, team_off, col_off])
        if group_size > 1:
            for r in pl.range(1, group_size):
                reduce_ld = rdr_reduce_ld_group.next()
                pl.set_validshape(reduce_ld, [1, rdr_slice_w])
                pl.load(
                    reduce_ld,
                    rdr_d_x_result_gm,
                    [rdr_plane, team_off + r * cube_m_base_size, col_off],
                )
                pl.add(rdr_reduce_acc, rdr_reduce_acc, reduce_ld)
        if (
            Coff == 2
            and rdr_vec_ctx.cmp_ratio != 4
            and rdr_p3l_sc_idx != rdr_round_end_sc_idx
            and rdr_p3l_sc_idx != rdr_batch_end_sc_idx
        ):
            pl.set_validshape(rdr_reduce_acc, [1, rdr_slice_w])
            next_ws_offset = _reduce_dx_ws_offset(
                rdr_db_idx,
                cube_core_num,
                cube_m_base_size,
                group_size,
                group_deal_sc_num,
                cmp_ratio,
                rdr_p3l_sc_idx + 1,
                rdr_prev_sc_idx,
                rdr_sc_inner_idx,
                h_split,
            )
            next_team_off = next_ws_offset + rdr_p_idx * group_size * cube_m_base_size
            for r in pl.range(0, group_size):
                reduce_ld = rdr_reduce_ld_group.next()
                pl.set_validshape(reduce_ld, [1, rdr_slice_w])
                pl.load(
                    reduce_ld,
                    rdr_d_x_result_gm,
                    [0, next_team_off + r * cube_m_base_size, col_off],
                )
                pl.add(rdr_reduce_acc, rdr_reduce_acc, reduce_ld)


def _reduce_dx_store(
    rdst_vec_ctx,
    rdst_db_idx,
    rdst_p3l_sc_idx,
    rdst_round_end_sc_idx,
    rdst_batch_end_sc_idx,
    rdst_sc_inner_idx,
    rdst_t_idx,
    rdst_p_idx,
    rdst_slice_w,
    rdst_reduce_acc,
    rdst_p3_cast,
    rdst_d_x_cache_gm,
    rdst_d_x_out_gm,
):
    """行结果写回：coff=2 轮末块存 dXCache（下轮跨轮累加），否则 cast+store d_x
    h-split: 按 p 列分片写（dXCache 分支仅 H=1 可达，H>1 时 round_cnt==1 无跨轮）"""
    cmp_ratio = rdst_vec_ctx.cmp_ratio
    db_ratio = rdst_vec_ctx.db_ratio
    # 轮末块 prev 产品已由本窗口 mini 计入 plane 0——完整 dX
    # 直接写 d_x，无跨轮 dXCache 缓存/回读
    if (
        Coff == 2
        and rdst_vec_ctx.cmp_ratio != 4
        and rdst_p3l_sc_idx == rdst_round_end_sc_idx
        and rdst_p3l_sc_idx != rdst_batch_end_sc_idx
    ):
        pl.store(
            rdst_d_x_cache_gm,
            rdst_reduce_acc,
            [
                (rdst_db_idx + 1) % db_ratio * cmp_ratio + rdst_sc_inner_idx,
                rdst_p_idx * rdst_slice_w,
            ],
        )
    else:
        pl.set_validshape(rdst_p3_cast, [1, rdst_slice_w])
        pl.cast(rdst_p3_cast, rdst_reduce_acc, mode=pl.RoundMode.CAST_ROUND)
        pl.store(rdst_d_x_out_gm, rdst_p3_cast, [rdst_t_idx, rdst_p_idx * rdst_slice_w])


def _reduce_dx_row_batched(
    rdr_vec_ctx,
    rdr_db_idx,
    rdr_prev_sc_idx,
    rdr_p3l_sc_idx,
    rdr_round_end_sc_idx,
    rdr_batch_end_sc_idx,
    rdr_sc_inner_idx,
    rdr_run_len,
    rdr_p_idx,
    rdr_slice_w,
    rdr_reduce_acc2d,
    rdr_reduce_ld2d_group,
    rdr_d_x_cache_gm,
    rdr_d_x_result_gm,
):
    """批量行压缩区累加(同块内连续run_len行)
    h-split: 按 p 分片（宽 slice_w、列偏移 p*slice_w）；跨轮 cache 分支仅
    H=1 可达（round_cnt>=2 不启用 h-split）"""
    cube_core_num = rdr_vec_ctx.cube_core_num
    group_size = rdr_vec_ctx.group_size
    cube_m_base_size = rdr_vec_ctx.cube_m_base_size
    cmp_ratio = rdr_vec_ctx.cmp_ratio
    group_deal_sc_num = rdr_vec_ctx.group_deal_sc_num
    h_split = rdr_vec_ctx.h_split
    col_off = rdr_p_idx * rdr_slice_w
    if rdr_p3l_sc_idx < rdr_prev_sc_idx:
        ws_offset = rdr_db_idx * cube_core_num * cube_m_base_size + rdr_sc_inner_idx
        pl.set_validshape(rdr_reduce_acc2d, [rdr_run_len, rdr_slice_w])
        pl.load(
            rdr_reduce_acc2d,
            rdr_d_x_cache_gm,
            [rdr_db_idx * cmp_ratio + rdr_sc_inner_idx, col_off],
        )
        for r in pl.range(0, group_size):
            reduce_ld2d = rdr_reduce_ld2d_group.next()
            pl.set_validshape(reduce_ld2d, [rdr_run_len, rdr_slice_w])
            pl.load(
                reduce_ld2d,
                rdr_d_x_result_gm,
                [0, ws_offset + r * cube_m_base_size, col_off],
            )
            pl.add(rdr_reduce_acc2d, rdr_reduce_acc2d, reduce_ld2d)
    else:
        ws_offset = _reduce_dx_ws_offset(
            rdr_db_idx,
            cube_core_num,
            cube_m_base_size,
            group_size,
            group_deal_sc_num,
            cmp_ratio,
            rdr_p3l_sc_idx,
            rdr_prev_sc_idx,
            rdr_sc_inner_idx,
            h_split,
        )
        team_off = ws_offset + rdr_p_idx * group_size * cube_m_base_size
        # plane 0 已含完整 dX（mm1 4 相位连 acc 单次覆盖写）
        rdr_plane = 0 if (Coff == 2 and cmp_ratio == 4) else Coff - 1
        pl.set_validshape(rdr_reduce_acc2d, [rdr_run_len, rdr_slice_w])
        pl.load(rdr_reduce_acc2d, rdr_d_x_result_gm, [rdr_plane, team_off, col_off])
        if group_size > 1:
            for r in pl.range(1, group_size):
                reduce_ld2d = rdr_reduce_ld2d_group.next()
                pl.set_validshape(reduce_ld2d, [rdr_run_len, rdr_slice_w])
                pl.load(
                    reduce_ld2d,
                    rdr_d_x_result_gm,
                    [rdr_plane, team_off + r * cube_m_base_size, col_off],
                )
                pl.add(rdr_reduce_acc2d, rdr_reduce_acc2d, reduce_ld2d)

        if (
            Coff == 2
            and rdr_vec_ctx.cmp_ratio != 4
            and rdr_p3l_sc_idx != rdr_round_end_sc_idx
            and rdr_p3l_sc_idx != rdr_batch_end_sc_idx
        ):
            pl.set_validshape(rdr_reduce_acc2d, [rdr_run_len, rdr_slice_w])
            next_ws_offset = _reduce_dx_ws_offset(
                rdr_db_idx,
                cube_core_num,
                cube_m_base_size,
                group_size,
                group_deal_sc_num,
                cmp_ratio,
                rdr_p3l_sc_idx + 1,
                rdr_prev_sc_idx,
                rdr_sc_inner_idx,
                h_split,
            )
            next_team_off = next_ws_offset + rdr_p_idx * group_size * cube_m_base_size
            for r in pl.range(0, group_size):
                reduce_ld2d = rdr_reduce_ld2d_group.next()
                pl.set_validshape(reduce_ld2d, [rdr_run_len, rdr_slice_w])
                pl.load(
                    reduce_ld2d,
                    rdr_d_x_result_gm,
                    [0, next_team_off + r * cube_m_base_size, col_off],
                )
                pl.add(rdr_reduce_acc2d, rdr_reduce_acc2d, reduce_ld2d)


def _reduce_dx_store_batched(
    rdst_vec_ctx,
    rdst_db_idx,
    rdst_p3l_sc_idx,
    rdst_round_end_sc_idx,
    rdst_batch_end_sc_idx,
    rdst_sc_inner_idx,
    rdst_t_idx,
    rdst_run_len,
    rdst_p_idx,
    rdst_slice_w,
    rdst_reduce_acc2d,
    rdst_cast2d,
    rdst_d_x_cache_gm,
    rdst_d_x_out_gm,
):
    """批量行结果写回：coff=2 轮末块存 dXCache，否则 cast+store d_x（整 run 2D 写）
    h-split: 按 p 列分片写（dXCache 分支仅 H=1 可达，H>1 时 round_cnt==1 无跨轮）"""
    cmp_ratio = rdst_vec_ctx.cmp_ratio
    db_ratio = rdst_vec_ctx.db_ratio
    # 轮末块 prev 产品已由本窗口 mini 计入 plane 0——完整 dX
    # 直接写 d_x，无跨轮 dXCache 缓存/回读
    if (
        Coff == 2
        and rdst_vec_ctx.cmp_ratio != 4
        and rdst_p3l_sc_idx == rdst_round_end_sc_idx
        and rdst_p3l_sc_idx != rdst_batch_end_sc_idx
    ):
        pl.store(
            rdst_d_x_cache_gm,
            rdst_reduce_acc2d,
            [
                (rdst_db_idx + 1) % db_ratio * cmp_ratio + rdst_sc_inner_idx,
                rdst_p_idx * rdst_slice_w,
            ],
        )
    else:
        pl.set_validshape(rdst_cast2d, [rdst_run_len, rdst_slice_w])
        pl.cast(rdst_cast2d, rdst_reduce_acc2d, mode=pl.RoundMode.CAST_ROUND)
        pl.store(rdst_d_x_out_gm, rdst_cast2d, [rdst_t_idx, rdst_p_idx * rdst_slice_w])


def _reduce_dx_zero_row(p3_cast, hidden_size, d_x_out_gm, t_idx):
    """非压缩区行：输出显式刷 0（不依赖归约路径隐式行为）"""
    pl.set_validshape(p3_cast, [1, hidden_size])
    if DataType == 0:
        _vf_tile_zero_bf16(p3_cast, 1, hidden_size)
    else:
        _vf_tile_zero_f16(p3_cast, 1, hidden_size)
    pl.store(d_x_out_gm, p3_cast, [t_idx, 0])


def _reduce_dx_advance_batch(
    rdab_vec_ctx,
    rdab_b,
    rdab_local_s,
    rdab_p3l_sc_idx,
    rdab_cmp_limit,
    rdab_b_start,
    rdab_s_start,
    rdab_batch_size,
    rdab_start_pos,
    rdab_seq_used,
    rdab_cu_seqlens,
    rdab_seq_ctx,
):
    """跨 batch 转移：前序批有压缩块（cmpLimit>0）→ 块索引 +1；0 块 → 不变。
    返回 8 元组（b/localS/p3lScIdx/bStartPos/bSeqUsed/bSeqLength/cmpLimit/batchEndScIdx）；
    b 越界（==batchSize）时返回哨兵值，由调用方 break。⚠️ local_s 必须重置 0。"""
    cmp_ratio = rdab_vec_ctx.cmp_ratio
    if rdab_cmp_limit > 0:
        rdab_p3l_sc_idx += 1
    rdab_local_s = 0
    rdab_b += 1
    b_start_pos = 0
    b_seq_used = 0
    b_seq_length = 0
    rdab_cmp_limit = 0
    batch_end_sc_idx = 0
    while rdab_b < rdab_batch_size:
        b_start_pos = _get_start_pos(rdab_b, rdab_start_pos, rdab_seq_ctx)
        b_seq_used = _get_seq_used(rdab_b, rdab_seq_used, rdab_cu_seqlens, rdab_seq_ctx)
        b_seq_length = _get_seq_length(rdab_b, rdab_cu_seqlens, rdab_seq_ctx)
        rdab_cmp_limit = (
            b_start_pos + b_seq_used
        ) // cmp_ratio * cmp_ratio - b_start_pos
        batch_end_sc_idx = (
            _get_cmp_block_count(
                rdab_b,
                b_seq_used,
                rdab_start_pos,
                rdab_seq_used,
                rdab_cu_seqlens,
                rdab_seq_ctx,
            )
            - _get_cmp_block_count(
                rdab_b_start,
                rdab_s_start,
                rdab_start_pos,
                rdab_seq_used,
                rdab_cu_seqlens,
                rdab_seq_ctx,
            )
            - 1
        )
        if b_seq_length != 0:
            break
        # 空 batch（seq_len==0）不占行、无压缩块：块索引不推进，直接跳到下一批
        rdab_b += 1
    return (
        rdab_b,
        rdab_local_s,
        rdab_p3l_sc_idx,
        b_start_pos,
        b_seq_used,
        b_seq_length,
        rdab_cmp_limit,
        batch_end_sc_idx,
    )


def _reduce_dx_scan(
    rds_vec_ctx,
    rds_start_tidx,
    rds_my_row_s,
    rds_b_start,
    rds_s_start,
    rds_start_pos,
    rds_seq_used,
    rds_cu_seqlens,
    rds_seq_ctx,
):
    """行起点状态扫描：返回 10 元组（b/localS/tIdx/bStartPos/bSeqUsed/bSeqLength/cmpLimit/p3lScIdx/batchEndScIdx/scInnerIdx）"""
    cmp_ratio = rds_vec_ctx.cmp_ratio
    b, local_s = _get_pos_from_token_idx(
        rds_start_tidx + rds_my_row_s, rds_cu_seqlens, rds_seq_ctx
    )
    t_idx = rds_start_tidx + rds_my_row_s
    b_start_pos = _get_start_pos(b, rds_start_pos, rds_seq_ctx)
    b_seq_used = _get_seq_used(b, rds_seq_used, rds_cu_seqlens, rds_seq_ctx)
    b_seq_length = _get_seq_length(b, rds_cu_seqlens, rds_seq_ctx)
    cmp_limit = (b_start_pos + b_seq_used) // cmp_ratio * cmp_ratio - b_start_pos
    p3l_sc_idx = _get_cmp_block_count(
        b, local_s, rds_start_pos, rds_seq_used, rds_cu_seqlens, rds_seq_ctx
    ) - _get_cmp_block_count(
        rds_b_start,
        rds_s_start,
        rds_start_pos,
        rds_seq_used,
        rds_cu_seqlens,
        rds_seq_ctx,
    )
    if local_s >= cmp_limit and cmp_limit > 0:
        p3l_sc_idx -= 1
    batch_end_sc_idx = (
        _get_cmp_block_count(
            b, b_seq_used, rds_start_pos, rds_seq_used, rds_cu_seqlens, rds_seq_ctx
        )
        - _get_cmp_block_count(
            rds_b_start,
            rds_s_start,
            rds_start_pos,
            rds_seq_used,
            rds_cu_seqlens,
            rds_seq_ctx,
        )
        - 1
    )
    sc_inner_idx = (local_s + b_start_pos) % cmp_ratio
    return (
        b,
        local_s,
        t_idx,
        b_start_pos,
        b_seq_used,
        b_seq_length,
        cmp_limit,
        p3l_sc_idx,
        batch_end_sc_idx,
        sc_inner_idx,
    )


def _reduce_dx(
    rdx_vec_ctx,
    rdx_core_idx,
    rdx_db_idx,
    rdx_round_idx,
    rdx_b_idx_start,
    rdx_sc_idx_start,
    rdx_b_idx_end,
    rdx_sc_idx_end,
    rdx_reduce_acc,
    rdx_reduce_ld_group,
    rdx_p3_cast,
    rdx_reduce_acc2d,
    rdx_reduce_ld2d_group,
    rdx_cast2d,
    rdx_d_x_cache_gm,
    rdx_d_x_result_gm,
    rdx_d_x_out_gm,
    rdx_start_pos,
    rdx_seq_used,
    rdx_cu_seqlens,
    rdx_seq_ctx,
):
    """Phase 3: dX 跨核归约（token 行遍历 + coff=2 dXCache 缓存逻辑）。
    压缩区行按同块连续 run 批量处理（2D tile）；hidden 超 DX_B_COLS 回退逐行。"""
    hidden_size = rdx_vec_ctx.hidden_size
    cmp_ratio = rdx_vec_ctx.cmp_ratio
    batch_size = rdx_vec_ctx.batch_size
    (
        my_row_s,
        my_row_e,
        start_tidx,
        round_end_sc_idx,
        b_start,
        s_start,
        prev_sc_idx,
    ) = _reduce_dx_setup(
        rdx_vec_ctx,
        rdx_core_idx,
        rdx_round_idx,
        rdx_b_idx_start,
        rdx_sc_idx_start,
        rdx_b_idx_end,
        rdx_sc_idx_end,
        rdx_start_pos,
        rdx_seq_used,
        rdx_cu_seqlens,
        rdx_seq_ctx,
    )
    if my_row_s < my_row_e:
        (
            b,
            local_s,
            t_idx,
            b_start_pos,
            b_seq_used,
            b_seq_length,
            cmp_limit,
            p3l_sc_idx,
            batch_end_sc_idx,
            sc_inner_idx,
        ) = _reduce_dx_scan(
            rdx_vec_ctx,
            start_tidx,
            my_row_s,
            b_start,
            s_start,
            rdx_start_pos,
            rdx_seq_used,
            rdx_cu_seqlens,
            rdx_seq_ctx,
        )
        batched = hidden_size // rdx_vec_ctx.h_split <= DX_B_COLS
        rdx_slice_w = hidden_size // rdx_vec_ctx.h_split
        rdx_h_split = rdx_vec_ctx.h_split
        row_left = my_row_e - my_row_s
        while row_left > 0:
            in_compress = local_s < cmp_limit
            if in_compress:
                # ── 批量 run 检测：同块内连续行（同分支/同轮末/批末条件，均为块级）。
                # 上限：块内剩余行 / tile 行容量 / 行数配额 / 压缩区尾 / batch 尾。
                run_len = cmp_ratio - sc_inner_idx
                if run_len > DX_B_ROWS:
                    run_len = DX_B_ROWS
                if run_len > row_left:
                    run_len = row_left
                if run_len > cmp_limit - local_s:
                    run_len = cmp_limit - local_s
                if run_len > b_seq_length - local_s:
                    run_len = b_seq_length - local_s
                if batched:
                    for p_idx in pl.range(0, rdx_h_split):
                        _reduce_dx_row_batched(
                            rdx_vec_ctx,
                            rdx_db_idx,
                            prev_sc_idx,
                            p3l_sc_idx,
                            round_end_sc_idx,
                            batch_end_sc_idx,
                            sc_inner_idx,
                            run_len,
                            p_idx,
                            rdx_slice_w,
                            rdx_reduce_acc2d,
                            rdx_reduce_ld2d_group,
                            rdx_d_x_cache_gm,
                            rdx_d_x_result_gm,
                        )
                        _reduce_dx_store_batched(
                            rdx_vec_ctx,
                            rdx_db_idx,
                            p3l_sc_idx,
                            round_end_sc_idx,
                            batch_end_sc_idx,
                            sc_inner_idx,
                            t_idx,
                            run_len,
                            p_idx,
                            rdx_slice_w,
                            rdx_reduce_acc2d,
                            rdx_cast2d,
                            rdx_d_x_cache_gm,
                            rdx_d_x_out_gm,
                        )
                else:
                    # hidden 分片超 2D tile 列上限（>DX_B_COLS）：保持逐行路径（单行步进）
                    run_len = 1
                    for p_idx in pl.range(0, rdx_h_split):
                        _reduce_dx_row(
                            rdx_vec_ctx,
                            rdx_db_idx,
                            prev_sc_idx,
                            p3l_sc_idx,
                            round_end_sc_idx,
                            batch_end_sc_idx,
                            sc_inner_idx,
                            p_idx,
                            rdx_slice_w,
                            rdx_reduce_acc,
                            rdx_reduce_ld_group,
                            rdx_d_x_cache_gm,
                            rdx_d_x_result_gm,
                        )
                        _reduce_dx_store(
                            rdx_vec_ctx,
                            rdx_db_idx,
                            p3l_sc_idx,
                            round_end_sc_idx,
                            batch_end_sc_idx,
                            sc_inner_idx,
                            t_idx,
                            p_idx,
                            rdx_slice_w,
                            rdx_reduce_acc,
                            rdx_p3_cast,
                            rdx_d_x_cache_gm,
                            rdx_d_x_out_gm,
                        )
                step = run_len
            else:
                if p3l_sc_idx < prev_sc_idx:
                    # 已由前序轮处理的行：消耗一次迭代、状态不动（与逐行版 for+continue 语义一致）
                    row_left -= 1
                    continue
                _reduce_dx_zero_row(rdx_p3_cast, hidden_size, rdx_d_x_out_gm, t_idx)
                step = 1
            t_idx += step
            local_s += step
            row_left -= step
            if local_s >= b_seq_length:
                # ── 跨 batch 转移：压缩块索引全局连续，新批首块是前序批末块的后继。
                # 前序批有压缩块（cmpLimit>0，此刻 cmpLimit 仍是前序批的值）→ +1；
                # 前序批 0 块 → 索引不变（块索引跨批不连续，不能无条件 +1）。
                (
                    b,
                    local_s,
                    p3l_sc_idx,
                    b_start_pos,
                    b_seq_used,
                    b_seq_length,
                    cmp_limit,
                    batch_end_sc_idx,
                ) = _reduce_dx_advance_batch(
                    rdx_vec_ctx,
                    b,
                    local_s,
                    p3l_sc_idx,
                    cmp_limit,
                    b_start,
                    s_start,
                    batch_size,
                    rdx_start_pos,
                    rdx_seq_used,
                    rdx_cu_seqlens,
                    rdx_seq_ctx,
                )
                if b >= batch_size:
                    break
            else:
                # ── 批内块边界（localS 为 cr 倍数，进入下一块）→ +1
                # else 分支 localS≥1；(localS+bStartPos)%cmpRatio==0 即块边界；
                # localS<cmpLimit 保证仍在压缩区内（尾区不增量）。
                if (local_s < cmp_limit) and ((local_s + b_start_pos) % cmp_ratio == 0):
                    p3l_sc_idx += 1
            sc_inner_idx = (local_s + b_start_pos) % cmp_ratio


def _process_mask_fill(
    sm_tile, dkv_tile, b_start_pos, sc_idx, cmp_ratio, d_deal_size, taken
):
    """scatter 后按 coff/batch 首块规则掩码清零非有效 cache 行（coff=1/2 统一）"""
    if Coff == 1:
        cache_fill_rows = b_start_pos % cmp_ratio if sc_idx == 0 else 0
        _vf_mask_cache_fill(
            sm_tile, dkv_tile, cache_fill_rows, d_deal_size, D_BASE_SIZE
        )
    else:
        if sc_idx == 0:
            cache_fill_rows = (
                b_start_pos % cmp_ratio + cmp_ratio if taken >= 2 else cmp_ratio
            )
        elif sc_idx == 1:
            cache_fill_rows = b_start_pos % cmp_ratio
        else:
            cache_fill_rows = 0
        _vf_mask_cache_fill(
            sm_tile, dkv_tile, cache_fill_rows, d_deal_size, D_BASE_SIZE
        )
        cache_fill_rows = b_start_pos % cmp_ratio if sc_idx == 0 else 0
        _vf_mask_cache_fill(
            sm_tile[1:, :], dkv_tile[1:, :], cache_fill_rows, d_deal_size, D_BASE_SIZE
        )


def _process_scatter_slice(
    pss_vec_ctx,
    pss_round_idx,
    pss_total_sc_num_per_round,
    pss_pre_deal_tc_size,
    pss_processed,
    pss_b_idx,
    pss_sc_idx,
    pss_taken,
    pss_n_start,
    pss_b_start_pos,
    pss_tile_dc_f16,
    pss_tile_dc_f32,
    pss_tile_kv,
    pss_tile_softmax,
    pss_tile_temp,
    pss_d_cmp_kv_gm,
    pss_kv_gm,
    pss_softmax_score_gm,
):
    """单个 taken 块：load dc/kv/sm → cast → VF 反向 → mask cache fill"""
    cmp_ratio = pss_vec_ctx.cmp_ratio
    cmp_row_cnt = pss_vec_ctx.cmp_row_cnt
    d_deal_size = pss_vec_ctx.d_deal_size
    if Layout == 1:
        global_blk_idx = (
            pss_round_idx * pss_total_sc_num_per_round
            + pss_pre_deal_tc_size
            + pss_processed
        )
    else:
        global_blk_idx = pss_b_idx * pss_vec_ctx.cmp_kv_batch_stride + pss_sc_idx
    n_tile_rows = pss_taken * cmp_row_cnt
    dc_tile = pss_tile_dc_f16[pss_processed:, :]
    dc_f32 = pss_tile_dc_f32[pss_processed:, :]
    kv_tile = pss_tile_kv[pss_processed * cmp_row_cnt :, :]
    sm_tile = pss_tile_softmax[pss_processed * cmp_row_cnt :, :]
    dkv_tile = pss_tile_temp[pss_processed * cmp_row_cnt :, :]
    pl.set_validshape(dc_tile, [pss_taken, d_deal_size])
    pl.set_validshape(kv_tile, [n_tile_rows, d_deal_size])
    pl.set_validshape(sm_tile, [n_tile_rows, d_deal_size])
    pl.load(dc_tile, pss_d_cmp_kv_gm, [global_blk_idx, pss_n_start])
    pl.load(kv_tile, pss_kv_gm, [global_blk_idx, 0, pss_n_start])
    pl.load(sm_tile, pss_softmax_score_gm, [global_blk_idx, 0, pss_n_start])
    pl.set_validshape(dc_f32, [pss_taken, d_deal_size])
    pl.cast(dc_f32, dc_tile, mode=pl.RoundMode.CAST_ROUND)
    _vf_scatter_backward(
        dc_f32,
        kv_tile,
        sm_tile,
        dkv_tile,
        pss_taken,
        cmp_row_cnt,
        d_deal_size,
    )
    _process_mask_fill(
        sm_tile,
        dkv_tile,
        pss_b_start_pos,
        pss_sc_idx,
        cmp_ratio,
        d_deal_size,
        pss_taken,
    )


def _process_scatter(
    psc_vec_ctx,
    psc_round_idx,
    psc_total_sc_num_per_round,
    psc_pre_deal_tc_size,
    psc_deal_tc_size,
    psc_b_idx,
    psc_sc_idx,
    psc_tile_dc_f16,
    psc_tile_dc_f32,
    psc_tile_kv,
    psc_tile_softmax,
    psc_tile_temp,
    psc_d_cmp_kv_gm,
    psc_kv_gm,
    psc_softmax_score_gm,
    psc_n_start,
    psc_start_pos,
    psc_seq_used,
    psc_cu_seqlens,
    psc_seq_ctx,
):
    """Phase 1: scatter（按 batch 边界推进块索引，逐 taken 块 load/cast/VF）"""
    cmp_ratio = psc_vec_ctx.cmp_ratio
    d_deal_size = psc_vec_ctx.d_deal_size
    batch_size = psc_vec_ctx.batch_size
    processed = 0
    while processed < psc_deal_tc_size:
        b_start_pos = _get_start_pos(psc_b_idx, psc_start_pos, psc_seq_ctx)
        sq_val = _get_seq_used(psc_b_idx, psc_seq_used, psc_cu_seqlens, psc_seq_ctx)
        cmp_limit = (b_start_pos + sq_val) // cmp_ratio * cmp_ratio
        # startPos%cmpRatio!=0 时首块为部分块但仍计 1 块 → 向上取整（_ceil_div）
        blk_in_batch = _ceil_div(cmp_limit - b_start_pos, cmp_ratio)
        remaining = blk_in_batch - psc_sc_idx
        if remaining > 0:
            taken = min(psc_deal_tc_size - processed, remaining)
            _process_scatter_slice(
                psc_vec_ctx,
                psc_round_idx,
                psc_total_sc_num_per_round,
                psc_pre_deal_tc_size,
                processed,
                psc_b_idx,
                psc_sc_idx,
                taken,
                psc_n_start,
                b_start_pos,
                psc_tile_dc_f16,
                psc_tile_dc_f32,
                psc_tile_kv,
                psc_tile_softmax,
                psc_tile_temp,
                psc_d_cmp_kv_gm,
                psc_kv_gm,
                psc_softmax_score_gm,
            )
            processed += taken
            psc_sc_idx += taken
        psc_b_idx, psc_sc_idx, ended = _advance_block_boundary(
            psc_b_idx, psc_sc_idx, blk_in_batch, batch_size
        )
        if ended:
            break


def _advance_block_boundary(b_idx, sc_idx, blk_in_batch, batch_size):
    """块遍历记账推进：批内 sc 耗尽则换批；越界返回 ended 哨兵供调用方 break。
    返回 (b_idx, sc_idx, ended)。"""
    if sc_idx >= blk_in_batch:
        sc_idx = 0
        b_idx += 1
    ended = b_idx >= batch_size
    return (b_idx, sc_idx, ended)


def _arrange_x_zero_fill(
    move_x_tiles, x_arrange_gm, intra_group_idx, rows, dst_row, hidden_size
):
    """xArrangeGm 指定区域显式清零（防 mm2 读到未初始化 workspace 的 NaN 位模式）"""
    for hi in pl.range(0, hidden_size, D_BASE_SIZE * 2):
        mx_tile = move_x_tiles.next()
        pl.set_validshape(mx_tile, [rows, D_BASE_SIZE * 2])
        if DataType == 0:
            _vf_tile_zero_bf16(mx_tile, rows, D_BASE_SIZE * 2)
        else:
            _vf_tile_zero_f16(mx_tile, rows, D_BASE_SIZE * 2)
        pl.store(x_arrange_gm, mx_tile, [intra_group_idx, dst_row, hi])


def _arrange_x_copy_zone(
    move_x_tiles, src_gm, dst_gm, intra_group_idx, rows, src_row, dst_row, hidden_size
):
    """xArrangeGm 区域拷贝（load src_gm → store dst_gm，源可为 x_gm 或 xArrangeGm）"""
    for hi in pl.range(0, hidden_size, D_BASE_SIZE * 2):
        mx_tile = move_x_tiles.next()
        pl.set_validshape(mx_tile, [rows, D_BASE_SIZE * 2])
        pl.load(mx_tile, src_gm, [src_row, hi])
        pl.store(dst_gm, mx_tile, [intra_group_idx, dst_row, hi])


def _arrange_x_copy_zone_self(
    move_x_tiles, src_gm, dst_gm, intra_group_idx, rows, src_row, dst_row, hidden_size
):
    """xArrangeGm 区域拷贝（load src_gm → store dst_gm，源可为 x_gm 或 xArrangeGm）"""
    for hi in pl.range(0, hidden_size, D_BASE_SIZE * 2):
        mx_tile = move_x_tiles.next()
        pl.set_validshape(mx_tile, [rows, D_BASE_SIZE * 2])
        pl.load(mx_tile, src_gm, [intra_group_idx, src_row, hi])
        pl.store(dst_gm, mx_tile, [intra_group_idx, dst_row, hi])


def _arrange_x_prev_head(
    vec_ctx,
    intra_group_idx,
    db_idx,
    group_idx,
    src_idx,
    move_x_tiles,
    x_gm,
    x_arrange_gm,
):
    """coff=2 prev 头部补写：前 cr-srcIdx 行清零（cache 历史），后 srcIdx 行拷贝上一块 cur"""
    cmp_ratio = vec_ctx.cmp_ratio
    hidden_size = vec_ctx.hidden_size
    head_dst = db_idx * vec_ctx.db_row_cnt + group_idx * vec_ctx.group_row_stride
    head_zero = cmp_ratio - src_idx if src_idx < cmp_ratio else 0
    if head_zero > 0:
        _arrange_x_zero_fill(
            move_x_tiles,
            x_arrange_gm,
            intra_group_idx,
            head_zero,
            head_dst,
            hidden_size,
        )
    head_src = max(src_idx - cmp_ratio, 0)
    head_rows = cmp_ratio - head_zero
    if head_rows > 0:
        _arrange_x_copy_zone(
            move_x_tiles,
            x_gm,
            x_arrange_gm,
            intra_group_idx,
            head_rows,
            head_src,
            head_dst + head_zero,
            hidden_size,
        )


def _arrange_x_batch_slice(
    axbs_vec_ctx,
    axbs_intra_group_idx,
    axbs_db_idx,
    axbs_group_idx,
    axbs_db_row_cnt,
    axbs_b_idx,
    axbs_sc_idx,
    axbs_sub_slot,
    axbs_processed,
    axbs_taken,
    axbs_move_x_tiles,
    axbs_x_gm,
    axbs_x_arrange_gm,
    axbs_start_pos,
    axbs_seq_used,
    axbs_cu_seqlens,
    axbs_seq_ctx,
):
    """单个 taken 块：槽位计算 + 首块部分块清零 + coff=2 prev 头部 + 主拷贝"""
    cmp_ratio = axbs_vec_ctx.cmp_ratio
    hidden_size = axbs_vec_ctx.hidden_size
    b_start_pos = _get_start_pos(axbs_b_idx, axbs_start_pos, axbs_seq_ctx)
    # 块槽位相对化：group 区域步长用实际值 groupRowStride（= gs*cr + coff=2 头部 cr），
    # 与 mm2 mStart 逐字节对齐；槽位 = subSlot(coff=1 子核偏移) + processed(块序)
    dst_idx = (
        axbs_db_idx * axbs_db_row_cnt
        + axbs_group_idx * axbs_vec_ctx.group_row_stride
        + (axbs_sub_slot + axbs_processed) * cmp_ratio
        + (Coff - 1) * cmp_ratio
    )
    mxs_idx = (
        0 if axbs_sc_idx == 0 else axbs_sc_idx * cmp_ratio - (b_start_pos % cmp_ratio)
    )
    src_idx = _get_token_idx(axbs_b_idx, mxs_idx, axbs_cu_seqlens, axbs_seq_ctx)
    mx_rows = axbs_taken * cmp_ratio
    if mxs_idx == 0:
        mx_rows -= b_start_pos % cmp_ratio
        dst_idx += b_start_pos % cmp_ratio
    if mxs_idx == 0 and b_start_pos % cmp_ratio > 0:
        # 首块部分块：cur 区域前 bStartPos%cr 行 = cache 历史（对应 dkv 已被
        # scatter mask 为 0，matmul 贡献恒 0），显式清零——防 mm2 读到未初始化
        # workspace（FP32 随机位按 FP16 视图解释 → NaN/Inf → 0×NaN 传染
        # d_wkv/d_wgate）
        zero_rows = b_start_pos % cmp_ratio
        cur_base = dst_idx - zero_rows
        _arrange_x_zero_fill(
            axbs_move_x_tiles,
            axbs_x_arrange_gm,
            axbs_intra_group_idx,
            zero_rows,
            cur_base,
            hidden_size,
        )
    if (
        Coff == 2
        and axbs_vec_ctx.cmp_ratio != 4
        and axbs_processed == 0
        and axbs_group_idx > 0
    ):
        _arrange_x_prev_head(
            axbs_vec_ctx,
            axbs_intra_group_idx,
            axbs_db_idx,
            axbs_group_idx,
            src_idx,
            axbs_move_x_tiles,
            axbs_x_gm,
            axbs_x_arrange_gm,
        )
    _arrange_x_copy_zone(
        axbs_move_x_tiles,
        axbs_x_gm,
        axbs_x_arrange_gm,
        axbs_intra_group_idx,
        mx_rows,
        src_idx,
        dst_idx,
        hidden_size,
    )


def _arrange_x(
    ax_vec_ctx,
    ax_intra_group_idx,
    ax_db_idx,
    ax_group_idx,
    ax_db_row_cnt,
    ax_deal_tc_size,
    ax_b_idx,
    ax_sc_idx,
    ax_sub_slot,
    ax_move_x_tiles,
    ax_x_gm,
    ax_x_arrange_gm,
    ax_start_pos,
    ax_seq_used,
    ax_cu_seqlens,
    ax_seq_ctx,
):
    """Phase 1: x 搬运（cache copy + 块排列 + coff=2 头部补写）"""
    cmp_ratio = ax_vec_ctx.cmp_ratio
    hidden_size = ax_vec_ctx.hidden_size
    batch_size = ax_vec_ctx.batch_size
    db_ratio = ax_vec_ctx.db_ratio
    # cache copy（coff=2, group 0 跨 db 头部）：源 = 上一 db 区域最后一个块的 cr 行。
    # 紧凑布局下区域排满，末块起点恰好 = dbRowCnt − cmpRatio。
    # 头部 cr 行不再被读取（mm2 sv0 改读 [mStart, +dts*cr) 槽位行），
    # 三处头部补写整体跳过
    if Coff == 2 and ax_vec_ctx.cmp_ratio != 4 and ax_group_idx == 0 and ax_sc_idx != 0:
        first_src_idx = (
            ((ax_db_idx + db_ratio - 1) % db_ratio) * ax_db_row_cnt
            + ax_db_row_cnt
            - cmp_ratio
        )
        first_dst_idx = ax_db_idx * ax_db_row_cnt
        _arrange_x_copy_zone_self(
            ax_move_x_tiles,
            ax_x_arrange_gm,
            ax_x_arrange_gm,
            ax_intra_group_idx,
            cmp_ratio,
            first_src_idx,
            first_dst_idx,
            hidden_size,
        )
    elif (
        Coff == 2 and ax_vec_ctx.cmp_ratio != 4 and ax_group_idx == 0 and ax_sc_idx == 0
    ):
        # 轮首/批次首块：prev 头部无有效数据（对应 dkv prev 半区已被 scatter mask
        # 为 0，matmul 贡献恒 0），显式清零——防止 mm2 读到未初始化 workspace
        # （FP32 随机位模式按 FP16 视图解释 → NaN/Inf → 0×NaN 传染 d_wkv/d_wgate）
        _arrange_x_zero_fill(
            ax_move_x_tiles,
            ax_x_arrange_gm,
            ax_intra_group_idx,
            cmp_ratio,
            ax_db_idx * ax_db_row_cnt,
            hidden_size,
        )
    processed = 0
    while processed < ax_deal_tc_size:
        b_start_pos = _get_start_pos(ax_b_idx, ax_start_pos, ax_seq_ctx)
        b_seq_used = _get_seq_used(ax_b_idx, ax_seq_used, ax_cu_seqlens, ax_seq_ctx)
        cmp_limit = (b_start_pos + b_seq_used) // cmp_ratio * cmp_ratio
        # startPos%cmpRatio!=0 时首块为部分块但仍计 1 块 → 向上取整（_ceil_div）
        blk_in_batch = _ceil_div(cmp_limit - b_start_pos, cmp_ratio)
        remaining = blk_in_batch - ax_sc_idx
        if remaining > 0:
            taken = min(ax_deal_tc_size - processed, remaining)
            _arrange_x_batch_slice(
                ax_vec_ctx,
                ax_intra_group_idx,
                ax_db_idx,
                ax_group_idx,
                ax_db_row_cnt,
                ax_b_idx,
                ax_sc_idx,
                ax_sub_slot,
                processed,
                taken,
                ax_move_x_tiles,
                ax_x_gm,
                ax_x_arrange_gm,
                ax_start_pos,
                ax_seq_used,
                ax_cu_seqlens,
                ax_seq_ctx,
            )
            processed += taken
            ax_sc_idx += taken
        ax_b_idx, ax_sc_idx, ended = _advance_block_boundary(
            ax_b_idx, ax_sc_idx, blk_in_batch, batch_size
        )
        if ended:
            break


def _accumulate_ape(
    aa_vec_ctx,
    aa_round_idx,
    aa_chunk_idx,
    aa_group_idx,
    aa_n_start,
    aa_tile_ape_local,
    aa_tile_softmax,
    aa_tensor_ape,
    aa_deal_tc_size,
    aa_cmp_row_cnt,
    aa_d_deal_size,
    aa_coff_coef,
):
    """APE 局部累加 + 写 workspace（round0 清零 / round>0 读旧值，VF 内累加，一次 MTE3）"""
    local_slot = aa_group_idx * aa_coff_coef * aa_cmp_row_cnt
    if Coff == 1 and aa_chunk_idx == 1:
        local_slot += aa_cmp_row_cnt
    pl.set_validshape(aa_tile_ape_local, [aa_cmp_row_cnt, aa_d_deal_size])
    if aa_round_idx == 0:
        _vf_tile_zero(aa_tile_ape_local, aa_cmp_row_cnt, aa_d_deal_size)
    else:
        pl.load(aa_tile_ape_local, aa_tensor_ape, [local_slot, aa_n_start])
    _vf_reduce_dscore_to_ape(
        aa_tile_softmax,
        aa_tile_ape_local,
        aa_deal_tc_size,
        aa_cmp_row_cnt,
        aa_d_deal_size,
        aa_d_deal_size,
    )
    pl.store(aa_tensor_ape, aa_tile_ape_local, [local_slot, aa_n_start])


def _mini_scatter(
    ms_vec_ctx,
    ms_round_idx,
    ms_total_sc_num_per_round,
    ms_pre_deal_tc_size,
    ms_deal_tc_size,
    ms_extra_b_idx,
    ms_extra_sc_idx,
    ms_n_start,
    ms_tile_mini_dc_f16,
    ms_tile_mini_dc_f32,
    ms_tile_mini_kv,
    ms_tile_mini_sm,
    ms_tile_mini_dkv,
    ms_tile_mini_dkv_cast,
    ms_tile_mini_dkv_cast_md,
    ms_tile_mini_dsb_cast,
    ms_tile_mini_dsb_cast_md,
    ms_d_cmp_kv_gm,
    ms_kv_gm,
    ms_softmax_score_gm,
    ms_start_pos,
    ms_seq_used,
    ms_cu_seqlens,
    ms_seq_ctx,
):
    """mini 附加块 scatter——窗口后继块的 prev 通道预计算（全核各算各的 L1 尾块）

    merged 模式下 plane0[v] = prev(block v+1) 产品，v=dts-1 需要窗口外后继块的
    prev 通道（dkv/dsb）；此处对该块单独跑一遍 load→cast→VF→mask→cast，产出
    [cr, d_deal] io 的 md 视图供 _cast_dkv_dsb_to_l1 移位提取尾段拼接。
    掩码语义与主通路 _process_mask_fill 完全一致（taken=1：sc==0 → prev 全掩、
    sc==1 → bStart%cr 行、sc≥2 → 无）；块不存在（遍历耗尽）时 md 视图清零
    （对应产品恒 0）。tiles 位于 kv/ape 区域尾部（scatter 后该区域已死，
    mutex [2] 程序序保证与下一 chunk 的 kv 覆写不冲突）。"""
    cmp_ratio = ms_vec_ctx.cmp_ratio
    cmp_row_cnt = ms_vec_ctx.cmp_row_cnt
    d_deal_size = ms_vec_ctx.d_deal_size
    batch_size = ms_vec_ctx.batch_size
    if ms_extra_b_idx < batch_size:
        # 全局块索引（与 _process_scatter_slice 同一枚举：Layout==1 按轮-major
        # 走序；pre+dts 耗尽本轮时恰为 (round+1)*T 起点即下轮首块）
        if Layout == 1:
            global_blk_idx = (
                ms_round_idx * ms_total_sc_num_per_round
                + ms_pre_deal_tc_size
                + ms_deal_tc_size
            )
        else:
            global_blk_idx = (
                ms_extra_b_idx * ms_vec_ctx.cmp_kv_batch_stride + ms_extra_sc_idx
            )
        b_start_pos = _get_start_pos(ms_extra_b_idx, ms_start_pos, ms_seq_ctx)
        pl.set_validshape(ms_tile_mini_dc_f16, [1, d_deal_size])
        pl.set_validshape(ms_tile_mini_dc_f32, [1, d_deal_size])
        pl.set_validshape(ms_tile_mini_kv, [cmp_row_cnt, d_deal_size])
        pl.set_validshape(ms_tile_mini_sm, [cmp_row_cnt, d_deal_size])
        pl.set_validshape(ms_tile_mini_dkv, [cmp_row_cnt, d_deal_size])
        pl.load(ms_tile_mini_dc_f16, ms_d_cmp_kv_gm, [global_blk_idx, ms_n_start])
        pl.load(ms_tile_mini_kv, ms_kv_gm, [global_blk_idx, 0, ms_n_start])
        pl.load(ms_tile_mini_sm, ms_softmax_score_gm, [global_blk_idx, 0, ms_n_start])
        pl.cast(ms_tile_mini_dc_f32, ms_tile_mini_dc_f16, mode=pl.RoundMode.CAST_ROUND)
        _vf_scatter_backward(
            ms_tile_mini_dc_f32,
            ms_tile_mini_kv,
            ms_tile_mini_sm,
            ms_tile_mini_dkv,
            1,
            cmp_row_cnt,
            d_deal_size,
        )
        _process_mask_fill(
            ms_tile_mini_sm,
            ms_tile_mini_dkv,
            b_start_pos,
            ms_extra_sc_idx,
            cmp_ratio,
            d_deal_size,
            1,
        )
        pl.set_validshape(ms_tile_mini_dkv_cast, [cmp_row_cnt, d_deal_size])
        pl.cast(ms_tile_mini_dkv_cast, ms_tile_mini_dkv, mode=pl.RoundMode.CAST_ROUND)
        pl.set_validshape(ms_tile_mini_dsb_cast, [cmp_row_cnt, d_deal_size])
        pl.cast(ms_tile_mini_dsb_cast, ms_tile_mini_sm, mode=pl.RoundMode.CAST_ROUND)
    else:
        # 后继块不存在：md 视图整体清零（[cr, 2*d_deal] 覆盖 cast 1KB 区域——
        # [8,64] 紧凑 tile 列宽 64 无法直接用 128-lane 清零，走 md 视图）
        if DataType == 0:
            _vf_tile_zero_bf16(ms_tile_mini_dkv_cast_md, cmp_ratio, 2 * d_deal_size)
            _vf_tile_zero_bf16(ms_tile_mini_dsb_cast_md, cmp_ratio, 2 * d_deal_size)
        else:
            _vf_tile_zero_f16(ms_tile_mini_dkv_cast_md, cmp_ratio, 2 * d_deal_size)
            _vf_tile_zero_f16(ms_tile_mini_dsb_cast_md, cmp_ratio, 2 * d_deal_size)


# ================================================================
#  Phase 1/2/3 循环骨架函数（从 kernel 主函数 round 循环提取）
# ================================================================
def _phase1_scatter(
    p1s_vec_ctx,
    p1s_round_idx,
    p1s_pre_deal_tc_size,
    p1s_deal_tc_size,
    p1s_b_idx,
    p1s_sc_idx,
    p1s_chunk_idx,
    p1s_group_idx,
    p1s_h_split,
    p1s_n_start,
    p1s_db_idx,
    p1s_cmp_ratio,
    p1s_cmp_row_cnt,
    p1s_d_deal_size,
    p1s_coff_coef,
    p1s_db_row_cnt,
    p1s_deal_sc_num,
    p1s_total_sc_num_per_round,
    p1s_tile_dc_f16,
    p1s_tile_dc_f32,
    p1s_tile_kv,
    p1s_tile_softmax,
    p1s_tile_temp,
    p1s_d_cmp_kv,
    p1s_kv,
    p1s_softmax_score,
    p1s_x,
    p1s_io_d_type,
    p1s_cmp_kv_rows,
    p1s_head_dim,
    p1s_cmp_size,
    p1s_token_size,
    p1s_work_space_ptr,
    p1s_group_num,
    p1s_intra_group_idx,
    p1s_tile_ape_local,
    p1s_tile_dkv_cast,
    p1s_tile_dkv_cast_md,
    p1s_tile_dkv_nz,
    p1s_tile_dkv_nz_md_prev,
    p1s_tile_dkv_nz_md_cur,
    p1s_tile_dsb_cast,
    p1s_tile_dsb_cast_md,
    p1s_tile_dsb_nz,
    p1s_tile_dsb_nz_md_prev,
    p1s_tile_dsb_nz_md_cur,
    p1s_temp_tile_group,
    p1s_extra_b_idx,
    p1s_extra_sc_idx,
    p1s_tile_mini_dc_f16,
    p1s_tile_mini_dc_f32,
    p1s_tile_mini_kv,
    p1s_tile_mini_sm,
    p1s_tile_mini_dkv,
    p1s_tile_mini_dkv_cast,
    p1s_tile_mini_dkv_cast_md,
    p1s_tile_mini_dsb_cast,
    p1s_tile_mini_dsb_cast_md,
    p1s_l1_kv0,
    p1s_l1_kv1,
    p1s_l1_sb0,
    p1s_l1_sb1,
    p1s_move_x_tile_group,
    p1s_x_arrange_gm,
    p1s_start_pos,
    p1s_seq_used,
    p1s_cu_seqlens,
    p1s_seq_ctx,
):
    """Phase 1: scatter + APE 累加 + cast L1 + x 搬运（vec 侧，before → after 窗口）"""
    hidden_size = p1s_vec_ctx.hidden_size
    d_cmp_kv_gm = pl.make_tensor(
        p1s_d_cmp_kv,
        [p1s_cmp_kv_rows, p1s_head_dim],
        [p1s_head_dim, 1],
        dtype=p1s_io_d_type,
    )
    kv_gm = pl.make_tensor(
        p1s_kv,
        [p1s_cmp_kv_rows, p1s_cmp_row_cnt, p1s_head_dim],
        [p1s_cmp_size, p1s_head_dim, 1],
        dtype=pl.DT_FP32,
    )
    softmax_score_gm = pl.make_tensor(
        p1s_softmax_score,
        [p1s_cmp_kv_rows, p1s_cmp_row_cnt, p1s_head_dim],
        [p1s_cmp_size, p1s_head_dim, 1],
        dtype=pl.DT_FP32,
    )
    x_gm = pl.make_tensor(
        p1s_x, [p1s_token_size, hidden_size], [hidden_size, 1], dtype=p1s_io_d_type
    )
    tensor_ape = pl.make_tensor(
        p1s_work_space_ptr,
        [p1s_group_num * p1s_coff_coef * p1s_cmp_row_cnt, p1s_head_dim],
        [p1s_head_dim, 1],
        dtype=pl.DT_FP32,
    )
    # scatter：before → after 窗口内逐 taken 块处理（b_idx/sc_idx 传值局部推进）
    _process_scatter(
        p1s_vec_ctx,
        p1s_round_idx,
        p1s_total_sc_num_per_round,
        p1s_pre_deal_tc_size,
        p1s_deal_tc_size,
        p1s_b_idx,
        p1s_sc_idx,
        p1s_tile_dc_f16,
        p1s_tile_dc_f32,
        p1s_tile_kv,
        p1s_tile_softmax,
        p1s_tile_temp,
        d_cmp_kv_gm,
        kv_gm,
        softmax_score_gm,
        p1s_n_start,
        p1s_start_pos,
        p1s_seq_used,
        p1s_cu_seqlens,
        p1s_seq_ctx,
    )

    n_tile_rows = p1s_deal_tc_size * p1s_cmp_row_cnt

    # KHS（coff=1 & cr=2 & headDim=512）：chunk = K 半区（同块集），仅 chunk 0
    # 累加 ape / 写 x 单平面（chunk 1 为同块的 K 右半，重复即双计）
    khs = Coff == 1 and p1s_vec_ctx.cmp_ratio == 2 and p1s_head_dim == 512

    # ── h-split 身份派生：lead group（g%H==0）写 ape/xArrange 单份拷贝 ──
    #    ape 槽位 = 窗口号（与原始 group t 槽位同构，reduce 侧零改动）；
    #    x 区域 = lead group 区域（team 内其余 group 的 mm2 改读 lead 区域）
    if p1s_h_split > 1:
        p1s_is_team_lead = p1s_group_idx % p1s_h_split == 0
        p1s_ape_slot_group = p1s_group_idx // p1s_h_split
        p1s_ax_region_group = (p1s_group_idx // p1s_h_split) * p1s_h_split
    else:
        p1s_is_team_lead = True
        p1s_ape_slot_group = p1s_group_idx
        p1s_ax_region_group = p1s_group_idx

    # APE: local_ape 累加 + 写 workspace（round0 清零 / round>0 读旧值，VF 内累加，一次 MTE3）
    # h-split: 仅 lead group 累加（非 lead 跳过，避免窗口 ape 被 H 倍重复计入）
    # KHS: 仅 chunk 0 累加（chunk 1 = 同块集 K 右半）
    if EnableApe and p1s_is_team_lead and not (khs and p1s_chunk_idx == 1):
        _accumulate_ape(
            p1s_vec_ctx,
            p1s_round_idx,
            p1s_chunk_idx,
            p1s_ape_slot_group,
            p1s_n_start,
            p1s_tile_ape_local,
            p1s_tile_softmax,
            tensor_ape,
            p1s_deal_tc_size,
            p1s_cmp_row_cnt,
            p1s_d_deal_size,
            p1s_coff_coef,
        )
    # ── mini 附加块 scatter（coff=2 & cmpRatio=4；全核无条件——
    #    各核 L1 尾段自用；ape 为 lead-gated 与此无关）──
    if Coff == 2 and p1s_cmp_ratio == 4:
        _mini_scatter(
            p1s_vec_ctx,
            p1s_round_idx,
            p1s_total_sc_num_per_round,
            p1s_pre_deal_tc_size,
            p1s_deal_tc_size,
            p1s_extra_b_idx,
            p1s_extra_sc_idx,
            p1s_n_start,
            p1s_tile_mini_dc_f16,
            p1s_tile_mini_dc_f32,
            p1s_tile_mini_kv,
            p1s_tile_mini_sm,
            p1s_tile_mini_dkv,
            p1s_tile_mini_dkv_cast,
            p1s_tile_mini_dkv_cast_md,
            p1s_tile_mini_dsb_cast,
            p1s_tile_mini_dsb_cast_md,
            d_cmp_kv_gm,
            kv_gm,
            softmax_score_gm,
            p1s_start_pos,
            p1s_seq_used,
            p1s_cu_seqlens,
            p1s_seq_ctx,
        )
    # ── Cast dkv/dsb FP32→BF16/FP16 + ND→NZ + insert L1（子函数；L1 句柄由主循环
    #    按轮 next() 提升后传入，两 chunk 复用同轮句柄）──
    _cast_dkv_dsb_to_l1(
        p1s_vec_ctx,
        n_tile_rows,
        p1s_deal_tc_size,
        p1s_chunk_idx,
        p1s_tile_temp,
        p1s_tile_dkv_cast,
        p1s_tile_dkv_cast_md,
        p1s_tile_dkv_nz,
        p1s_tile_dkv_nz_md_prev,
        p1s_tile_dkv_nz_md_cur,
        p1s_tile_dsb_cast,
        p1s_tile_dsb_cast_md,
        p1s_tile_dsb_nz,
        p1s_tile_softmax,
        p1s_tile_dsb_nz_md_prev,
        p1s_tile_dsb_nz_md_cur,
        p1s_temp_tile_group,
        p1s_tile_mini_dkv_cast_md,
        p1s_tile_mini_dsb_cast_md,
        p1s_l1_kv0,
        p1s_l1_kv1,
        p1s_l1_sb0,
        p1s_l1_sb1,
    )

    # 搬运x（chunkSlot: coff=1 的 M 轴 chunk 槽位偏移；coff=2 恒 0——与 a5 subSlot 等值）
    # 仅组内成员 0 写单平面（各成员窗口数据相同，写方/读方冗余消除）；
    # 跨块可见性由 C1(r) FFTS 全核汇合传递保证
    # h-split: 仅 lead group 的成员 0 写（写 lead 区域；team 其余 group 的
    # mm2 经重映射读 lead 区域，避免 H 倍 x-ws 写流量）
    chunk_slot = p1s_chunk_idx * p1s_deal_sc_num if (Coff == 1 and not khs) else 0
    if (
        ((Coff == 1 and not khs) or p1s_chunk_idx == 0)
        and p1s_intra_group_idx == 0
        and p1s_is_team_lead
    ):
        _arrange_x(
            p1s_vec_ctx,
            p1s_intra_group_idx,
            p1s_db_idx,
            p1s_ax_region_group,
            p1s_db_row_cnt,
            p1s_deal_tc_size,
            p1s_b_idx,
            p1s_sc_idx,
            chunk_slot,
            p1s_move_x_tile_group,
            x_gm,
            p1s_x_arrange_gm,
            p1s_start_pos,
            p1s_seq_used,
            p1s_cu_seqlens,
            p1s_seq_ctx,
        )


def _phase2_matmul(
    p2m_round_idx,
    p2m_round_cnt,
    p2m_db_idx,
    p2m_deal_tc_size,
    p2m_prev_deal_tc_size,
    p2m_hidden_size,
    p2m_head_dim,
    p2m_deal_sc_num,
    p2m_cube_m_base_size,
    p2m_cmp_ratio,
    p2m_cube_core_num,
    p2m_group_size,
    p2m_group_num,
    p2m_h_split,
    p2m_total_head_dim,
    p2m_db_row_cnt,
    p2m_group_row_stride,
    p2m_intra_group_idx,
    p2m_cv_l0a,
    p2m_cv_l0b,
    p2m_cv_l0c,
    p2m_l1_w_db,
    p2m_l1_kv0_tile_group_nz,
    p2m_l1_kv1_tile_group_nz,
    p2m_l1_score0_tile_group_nz,
    p2m_l1_score1_tile_group_nz,
    p2m_l1_kv0_tile_group_zn,
    p2m_l1_kv1_tile_group_zn,
    p2m_l1_score0_tile_group_zn,
    p2m_l1_score1_tile_group_zn,
    p2m_wkv,
    p2m_wgate,
    p2m_io_d_type,
    p2m_d_x_result_gm,
    p2m_x_arrange_gm,
    p2m_d_wkv_result_gm,
    p2m_d_w_gate_result_gm,
):
    """Phase 2: dkv@wkv + dsb@wgate → dX partial；dkv@x + dsb@x → dW partial"""
    wkv_t = pl.make_tensor(
        p2m_wkv,
        [p2m_total_head_dim, p2m_hidden_size],
        [p2m_hidden_size, 1],
        dtype=p2m_io_d_type,
    )
    wgate_t = pl.make_tensor(
        p2m_wgate,
        [p2m_total_head_dim, p2m_hidden_size],
        [p2m_hidden_size, 1],
        dtype=p2m_io_d_type,
    )
    # ── L1 通道句柄：nz（mm1 消费）仅在本轮有工作时推进（与 vec 侧
    #    scatter 的推进条件 pre<roundBlocks 锁步）；配对-only 调用
    #    （本轮无 dx 工作）取 current() 不推进游标 ──
    l1_kv0 = (
        p2m_l1_kv0_tile_group_nz.next()
        if p2m_deal_tc_size > 0
        else p2m_l1_kv0_tile_group_nz.current()
    )
    l1_kv1 = (
        p2m_l1_kv1_tile_group_nz.next()
        if p2m_deal_tc_size > 0
        else p2m_l1_kv1_tile_group_nz.current()
    )
    l1_sb0 = (
        p2m_l1_score0_tile_group_nz.next()
        if p2m_deal_tc_size > 0
        else p2m_l1_score0_tile_group_nz.current()
    )
    l1_sb1 = (
        p2m_l1_score1_tile_group_nz.next()
        if p2m_deal_tc_size > 0
        else p2m_l1_score1_tile_group_nz.current()
    )

    n_tile_rows0 = (
        min(p2m_deal_tc_size, p2m_deal_sc_num) * p2m_cmp_ratio
        if Coff == 1
        else p2m_deal_tc_size * p2m_cmp_ratio
    )
    n_tile_rows1 = (
        max(p2m_deal_tc_size - p2m_deal_sc_num, 0) * p2m_cmp_ratio
        if Coff == 1
        else p2m_deal_tc_size * p2m_cmp_ratio
    )

    matmul_ctx = pl.struct(
        "MatmulCtx",
        hidden_size=p2m_hidden_size,
        n_tile_rows0=n_tile_rows0,
        n_tile_rows1=n_tile_rows1,
        head_dim=p2m_head_dim,
        deal_sc_num=p2m_deal_sc_num,
        cube_m_base_size=p2m_cube_m_base_size,
        cmp_ratio=p2m_cmp_ratio,
        cube_core_num=p2m_cube_core_num,
        group_size=p2m_group_size,
        group_num=p2m_group_num,
        h_split=p2m_h_split,
        total_head_dim=p2m_total_head_dim,
        db_row_cnt=p2m_db_row_cnt,
        group_row_stride=p2m_group_row_stride,
        intra_group_idx=p2m_intra_group_idx,
    )

    # ── Matmul #1/#2：提取子函数（coff=1/2 统一）──
    # KHS-P：mm2 仅激活轮跑（奇数轮配对 (r-1,r)；roundCnt 奇数时末轮收尾），
    # 激活时 zn 组恰双 next（偶数轮不激活不推进 → 游标恒指 slot0=偶号窗）
    khs_path = Coff == 1 and p2m_cmp_ratio == 2 and p2m_head_dim == 512
    khs_active = khs_path and (
        (p2m_round_idx % 2 == 1 and p2m_prev_deal_tc_size > 0)
        or (p2m_round_idx == p2m_round_cnt - 1 and p2m_round_cnt % 2 == 1)
    )
    if p2m_deal_tc_size > 0:
        _compute_dx_partial(
            matmul_ctx,
            p2m_db_idx,
            p2m_cv_l0a,
            p2m_cv_l0b,
            p2m_cv_l0c,
            p2m_l1_w_db,
            l1_kv0,
            l1_kv1,
            l1_sb0,
            l1_sb1,
            wkv_t,
            wgate_t,
            p2m_d_x_result_gm,
        )
    if khs_path:
        if khs_active:
            l1_kv0_t_a = p2m_l1_kv0_tile_group_zn.next()
            l1_kv0_t_b = p2m_l1_kv0_tile_group_zn.next()
            l1_kv1_t_a = p2m_l1_kv1_tile_group_zn.next()
            l1_kv1_t_b = p2m_l1_kv1_tile_group_zn.next()
            l1_sb0_t_a = p2m_l1_score0_tile_group_zn.next()
            l1_sb0_t_b = p2m_l1_score0_tile_group_zn.next()
            l1_sb1_t_a = p2m_l1_score1_tile_group_zn.next()
            l1_sb1_t_b = p2m_l1_score1_tile_group_zn.next()
            n_tile_rows_prev = (
                min(p2m_deal_sc_num, p2m_prev_deal_tc_size) * p2m_cmp_ratio
                if Coff == 1
                else p2m_prev_deal_tc_size * p2m_cmp_ratio
            )
            _compute_dw_partial_khs_pair(
                matmul_ctx,
                p2m_round_idx,
                p2m_round_cnt,
                n_tile_rows_prev,
                p2m_cv_l0a,
                p2m_cv_l0b,
                p2m_cv_l0c,
                p2m_l1_w_db,
                l1_kv0_t_a,
                l1_kv1_t_a,
                l1_sb0_t_a,
                l1_sb1_t_a,
                l1_kv0_t_b,
                l1_kv1_t_b,
                l1_sb0_t_b,
                l1_sb1_t_b,
                p2m_x_arrange_gm,
                p2m_d_wkv_result_gm,
                p2m_d_w_gate_result_gm,
            )
    else:
        l1_kv0_t = p2m_l1_kv0_tile_group_zn.next()
        l1_kv1_t = p2m_l1_kv1_tile_group_zn.next()
        l1_sb0_t = p2m_l1_score0_tile_group_zn.next()
        l1_sb1_t = p2m_l1_score1_tile_group_zn.next()
        _compute_dw_partial(
            matmul_ctx,
            p2m_round_idx,
            p2m_db_idx,
            p2m_cv_l0a,
            p2m_cv_l0b,
            p2m_cv_l0c,
            p2m_l1_w_db,
            l1_kv0_t,
            l1_kv1_t,
            l1_sb0_t,
            l1_sb1_t,
            p2m_x_arrange_gm,
            p2m_d_wkv_result_gm,
            p2m_d_w_gate_result_gm,
        )


def _phase3_reduce(
    p3r_vec_ctx,
    p3r_core_idx,
    p3r_group_idx,
    p3r_round_idx,
    p3r_round_cnt,
    p3r_max_round_blocks,
    p3r_prev_db_idx,
    p3r_prev_b_idx_start,
    p3r_prev_sc_idx_start,
    p3r_prev_b_idx_end,
    p3r_prev_sc_idx_end,
    p3r_reduce_acc,
    p3r_reduce_comp,
    p3r_reduce_load_tile_group,
    p3r_p3_cast,
    p3r_reduce_acc2d,
    p3r_reduce_ld2d_group,
    p3r_cast2d,
    p3r_d_x_cache_gm,
    p3r_d_x_result_gm,
    p3r_d_x,
    p3r_d_wkv,
    p3r_d_wgate,
    p3r_d_ape,
    p3r_io_d_type,
    p3r_x_rows,
    p3r_total_head_dim,
    p3r_hidden_size,
    p3r_cmp_size,
    p3r_d_weight_work_space_size,
    p3r_work_space_ptr,
    p3r_d_w_kv_work_space_ptr,
    p3r_d_w_gate_work_space_ptr,
    p3r_start_pos,
    p3r_seq_used,
    p3r_cu_seqlens,
    p3r_seq_ctx,
):
    """Phase 3: dX reduce（上一轮 start/end 节点）+ 末轮 dApe/dW 一次性跨核归约"""
    d_x_out_gm = pl.make_tensor(
        p3r_d_x,
        [p3r_x_rows, p3r_hidden_size],
        [p3r_hidden_size, 1],
        dtype=p3r_io_d_type,
    )
    tensor_dw_kv_ws_flat = pl.make_tensor(
        p3r_d_w_kv_work_space_ptr,
        [
            p3r_d_weight_work_space_size // (p3r_total_head_dim * p3r_hidden_size),
            p3r_total_head_dim * p3r_hidden_size,
        ],
        [p3r_total_head_dim * p3r_hidden_size, 1],
        dtype=pl.DT_FP32,
    )
    tensor_dw_gate_ws_flat = pl.make_tensor(
        p3r_d_w_gate_work_space_ptr,
        [
            p3r_d_weight_work_space_size // (p3r_total_head_dim * p3r_hidden_size),
            p3r_total_head_dim * p3r_hidden_size,
        ],
        [p3r_total_head_dim * p3r_hidden_size, 1],
        dtype=pl.DT_FP32,
    )
    # dW 输出为 FP16/BF16（与 op 注册一致），归约在 FP32 完成、写回前 cast
    tensor_dw_kv_flat = pl.make_tensor(
        p3r_d_wkv,
        [1, p3r_total_head_dim * p3r_hidden_size],
        [p3r_total_head_dim * p3r_hidden_size, 1],
        dtype=p3r_io_d_type,
    )
    tensor_dw_gate_flat = pl.make_tensor(
        p3r_d_wgate,
        [1, p3r_total_head_dim * p3r_hidden_size],
        [p3r_total_head_dim * p3r_hidden_size, 1],
        dtype=p3r_io_d_type,
    )
    _reduce_dx(
        p3r_vec_ctx,
        p3r_core_idx,
        p3r_prev_db_idx,
        p3r_round_idx - 1,
        p3r_prev_b_idx_start,
        p3r_prev_sc_idx_start,
        p3r_prev_b_idx_end,
        p3r_prev_sc_idx_end,
        p3r_reduce_acc,
        p3r_reduce_load_tile_group,
        p3r_p3_cast,
        p3r_reduce_acc2d,
        p3r_reduce_ld2d_group,
        p3r_cast2d,
        p3r_d_x_cache_gm,
        p3r_d_x_result_gm,
        d_x_out_gm,
        p3r_start_pos,
        p3r_seq_used,
        p3r_cu_seqlens,
        p3r_seq_ctx,
    )

    # ── 末轮：dApe 跨核归约 + dW 写回（dW 组间/轮间累加已由 mm2 原子加完成）──
    if p3r_round_idx == p3r_round_cnt:
        if EnableApe:
            tensor_d_ape_flat = pl.make_tensor(
                p3r_d_ape, [1, p3r_cmp_size], [p3r_cmp_size, 1], dtype=pl.DT_FP32
            )
            tensor_d_ape_ws_flat = pl.make_tensor(
                p3r_work_space_ptr,
                [p3r_vec_ctx.group_num * p3r_vec_ctx.coff_coef, p3r_cmp_size],
                [p3r_cmp_size, 1],
                dtype=pl.DT_FP32,
            )
            _reduce_ape(
                p3r_vec_ctx,
                p3r_core_idx,
                p3r_group_idx,
                0,
                p3r_max_round_blocks,
                p3r_reduce_acc,
                p3r_reduce_comp,
                p3r_reduce_load_tile_group,
                tensor_d_ape_flat,
                tensor_d_ape_ws_flat,
            )
        _reduce_d_weight(
            p3r_vec_ctx,
            p3r_core_idx,
            p3r_group_idx,
            0,
            p3r_max_round_blocks,
            p3r_reduce_acc,
            p3r_reduce_load_tile_group,
            p3r_p3_cast,
            tensor_dw_kv_flat,
            tensor_dw_kv_ws_flat,
            tensor_dw_gate_flat,
            tensor_dw_gate_ws_flat,
        )


def _init_scalars(seq_ctx, batch_size, cmp_ratio, start_pos, seq_used, cu_seqlens):
    """Init: compressed_cnt（依赖 startPos/seqUsed 数据内容）"""

    # ── Compressed rows / block counts ──
    # compressedCnt 依赖 startPos/seqUsed 数据内容（op_host tiling 阶段读不到），kernel 内算

    compressed_cnt = 0
    for b_idx in pl.range(0, batch_size):
        b_start_pos = _get_start_pos(b_idx, start_pos, seq_ctx)
        b_seq_used = _get_seq_used(b_idx, seq_used, cu_seqlens, seq_ctx)
        compress_seq_idx = _trunc(b_start_pos + b_seq_used, cmp_ratio)
        if compress_seq_idx > b_start_pos:
            # startPos%cmpRatio!=0 时首块为部分块但仍计 1 块 → 向上取整（_ceil_div）
            compressed_cnt = compressed_cnt + _ceil_div(
                compress_seq_idx - b_start_pos, cmp_ratio
            )
    return compressed_cnt


def _init_l1_tile_groups(io_d_type):
    """Init: L1A CV 通道 4 组 [128,128] 双缓冲 tile_group（Mat 内存，vec/cube 共享）"""
    # ── L1A CV 通道: 4 个独立 tile_group [128,128], double-buffer ──
    l1_nz_tile_type = pl.TileType(
        shape=[M_BASE_SIZE, D_BASE_SIZE],
        dtype=io_d_type,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.NZ,
        compact=1,
    )
    l1_zn_tile_type = pl.TileType(
        shape=[M_BASE_SIZE, D_BASE_SIZE],
        dtype=io_d_type,
        target_memory=pl.MemorySpace.Mat,
        layout=pl.ZN,
        compact=1,
    )

    l1_kv0_tile_group_nz = pl.make_tile_group(
        type=l1_nz_tile_type, addrs=L1_KV0_ADDR, mutex_ids=[10, 11]
    )  # 128*128*2 = 0x8000（双缓冲 2 槽 = 0x10000）
    l1_kv1_tile_group_nz = pl.make_tile_group(
        type=l1_nz_tile_type, addrs=L1_KV1_ADDR, mutex_ids=[12, 13]
    )
    l1_score0_tile_group_nz = pl.make_tile_group(
        type=l1_nz_tile_type, addrs=L1_SB0_ADDR, mutex_ids=[14, 15]
    )
    l1_score1_tile_group_nz = pl.make_tile_group(
        type=l1_nz_tile_type, addrs=L1_SB1_ADDR, mutex_ids=[16, 17]
    )

    l1_kv0_tile_group_zn = pl.make_tile_group(
        type=l1_zn_tile_type, addrs=L1_KV0_ADDR, mutex_ids=[10, 11]
    )
    l1_kv1_tile_group_zn = pl.make_tile_group(
        type=l1_zn_tile_type, addrs=L1_KV1_ADDR, mutex_ids=[12, 13]
    )
    l1_score0_tile_group_zn = pl.make_tile_group(
        type=l1_zn_tile_type, addrs=L1_SB0_ADDR, mutex_ids=[14, 15]
    )
    l1_score1_tile_group_zn = pl.make_tile_group(
        type=l1_zn_tile_type, addrs=L1_SB1_ADDR, mutex_ids=[16, 17]
    )
    return (
        l1_kv0_tile_group_nz,
        l1_kv1_tile_group_nz,
        l1_score0_tile_group_nz,
        l1_score1_tile_group_nz,
        l1_kv0_tile_group_zn,
        l1_kv1_tile_group_zn,
        l1_score0_tile_group_zn,
        l1_score1_tile_group_zn,
    )


def _init_vec_tile_groups(ivg_io_d_type, ivg_group_size, ivg_d_deal_size):
    """Init: UB tile/tile_group 声明 + vec 身份值"""
    #  Vec tile declarations (once)
    # ════════════════════════════════════════════════════════════

    core_idx = pl.get_block_idx()

    # ── UB tile type declarations ──
    # TileType 静态 shape 需编译期立即量 → 用内联算术（值恒等于 tiling.dDealSize/mDealSize）
    d_cmp_kv_tile_type = pl.TileType(
        shape=[M_BASE_SIZE * Coff // 2, D_BASE_SIZE // Coff],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )

    d_cmp_kv_fp32_tile_type = pl.TileType(
        shape=[M_BASE_SIZE * Coff // 2, D_BASE_SIZE // Coff],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        pad=pl.TilePad.zero,
    )

    normal_tile_type = pl.TileType(
        shape=[M_BASE_SIZE * Coff, D_BASE_SIZE // Coff],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        pad=pl.TilePad.zero,
        compact=1,
    )

    cast_tile_type = pl.TileType(
        shape=[M_BASE_SIZE * Coff, D_BASE_SIZE // Coff],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        compact=1,
    )

    cast_md_tile_type = pl.TileType(
        shape=[M_BASE_SIZE, D_BASE_SIZE],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        compact=1,
    )

    nz_tile_type = pl.TileType(
        shape=[M_BASE_SIZE * Coff, D_BASE_SIZE // Coff],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        layout=pl.NZ,
        compact=1,
    )

    nz_md_tile_type = pl.TileType(
        shape=[M_BASE_SIZE // 2 * Coff, D_BASE_SIZE // Coff],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        layout=pl.NZ,
        compact=1,
    )

    move_x_tile_type = pl.TileType(
        shape=[M_BASE_SIZE, D_BASE_SIZE * 2],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        pad=pl.TilePad.zero,
    )

    flat_tile_type = pl.TileType(
        shape=[1, M_BASE_SIZE * D_BASE_SIZE],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        pad=pl.TilePad.zero,
    )

    flat_cast_tile_type = pl.TileType(
        shape=[1, M_BASE_SIZE * D_BASE_SIZE],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )

    temp_tile_type = pl.TileType(
        shape=[M_BASE_SIZE, D_BASE_SIZE // 2],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        compact=1,
    )

    # Phase 3 dX 批量归约 2D tile：[DX_B_ROWS, 16384/DX_B_ROWS] fp32 = 64KB（acc/ld），
    # cast 为 io dtype（bf16/fp16）= 32KB
    dx_acc2d_tile_type = pl.TileType(
        shape=[DX_B_ROWS, M_BASE_SIZE * D_BASE_SIZE // DX_B_ROWS],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        pad=pl.TilePad.zero,
    )

    dx_ld2d_tile_type = pl.TileType(
        shape=[DX_B_ROWS, M_BASE_SIZE * D_BASE_SIZE // DX_B_ROWS],
        dtype=pl.DT_FP32,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
        pad=pl.TilePad.zero,
    )

    dx_cast2d_tile_type = pl.TileType(
        shape=[DX_B_ROWS, M_BASE_SIZE * D_BASE_SIZE // DX_B_ROWS],
        dtype=ivg_io_d_type,
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )

    # ── UB tile_group allocation (auto_mutex for shared addresses) ──
    #          | group             | addr      | size（coff=2 上限）| mutex |
    #          | dc_f16            | 0x00000   | 16384  | [0]   |
    #          | dc_f32            | 0x04000   | 32768  | [1]   |
    #          | kv / dsw          | 0x0C000   | 65536  | [2]   |
    #          | softmax          | 0x1C000   | 65536  | [3]   |
    #          | dkv (temp)       | 0x2C000   | 65536  | [4]   |
    #          | dsb_cast         | 0x1C000   | 32768  | [3]   |
    #          | dsb_nz           | 0x24000   | 32768  | [5]   |
    #          | dkv_cast         | 0x2C000   | 32768  | [4]   |
    #          | dkv_nz           | 0x34000   | 32768  | [6]   |
    #          | mini             | 0x0D000-0x0F400（kv/ape 尾部，访问量裁剪，[2]）|
    d_cmp_kv_tile_group = pl.make_tile_group(
        type=d_cmp_kv_tile_type, addrs=[UB_DC_F16_ADDR], mutex_ids=[0]
    )
    d_cmp_kv_fp32_tile_group = pl.make_tile_group(
        type=d_cmp_kv_fp32_tile_type, addrs=[UB_DC_F32_ADDR], mutex_ids=[1]
    )  # 16kB = 0x4000

    kv_tile_group = pl.make_tile_group(
        type=normal_tile_type, addrs=[UB_KV_APE_ADDR], mutex_ids=[2]
    )  # 32kB = 0x8000
    softmax_score_tile_group = pl.make_tile_group(
        type=normal_tile_type, addrs=[UB_SM_DSB_ADDR], mutex_ids=[3]
    )  # 64kb = 0x10000
    d_kv_tile_group = pl.make_tile_group(
        type=normal_tile_type, addrs=[UB_DKV_ADDR], mutex_ids=[4]
    )

    d_score_cast_tile_group = pl.make_tile_group(
        type=cast_tile_type, addrs=[UB_SM_DSB_ADDR], mutex_ids=[3]
    )
    d_kv_cast_tile_group = pl.make_tile_group(
        type=cast_tile_type, addrs=[UB_DKV_ADDR], mutex_ids=[4]
    )

    ape_tile_group = pl.make_tile_group(
        type=normal_tile_type, addrs=[UB_KV_APE_ADDR], mutex_ids=[2]
    )

    d_score_cast_md_tile_group = pl.make_tile_group(
        type=cast_md_tile_type, addrs=[UB_SM_DSB_ADDR], mutex_ids=[3]
    )
    d_kv_cast_md_tile_group = pl.make_tile_group(
        type=cast_md_tile_type, addrs=[UB_DKV_ADDR], mutex_ids=[4]
    )

    d_score_nz_tile_group = pl.make_tile_group(
        type=nz_tile_type, addrs=[UB_DSB_NZ_ADDR], mutex_ids=[3]
    )
    d_kv_nz_tile_group = pl.make_tile_group(
        type=nz_tile_type, addrs=[UB_DKV_NZ_ADDR], mutex_ids=[4]
    )

    d_score_nz_md_prev_tile_group = pl.make_tile_group(
        type=nz_md_tile_type, addrs=[UB_DSB_NZ_ADDR], mutex_ids=[3]
    )
    d_kv_nz_md_prev_tile_group = pl.make_tile_group(
        type=nz_md_tile_type, addrs=[UB_DKV_NZ_ADDR], mutex_ids=[4]
    )
    d_score_nz_md_cur_tile_group = pl.make_tile_group(
        type=nz_md_tile_type, addrs=[UB_DSB_NZ_MD_CUR_ADDR], mutex_ids=[3]
    )
    d_kv_nz_md_cur_tile_group = pl.make_tile_group(
        type=nz_md_tile_type, addrs=[UB_DKV_NZ_MD_CUR_ADDR], mutex_ids=[4]
    )

    temp_tile_group = pl.make_tile_group(
        type=temp_tile_type, addrs=UB_DC_F16_ADDR, mutex_ids=[0, 1]
    )  # 16kB = 0x4000

    # ── mini 附加块 tile_group（kv/ape 区域尾部，mutex [2] 共享；
    #    静态 type 复用主通路，validshape 裁剪至 [1,64]/[8,64]/[4,64] 实际访问量）──
    mini_dc_f16_tile_group = pl.make_tile_group(
        type=d_cmp_kv_tile_type, addrs=[UB_MINI_DC_F16_ADDR], mutex_ids=[2]
    )
    mini_dc_f32_tile_group = pl.make_tile_group(
        type=d_cmp_kv_fp32_tile_type, addrs=[UB_MINI_DC_F32_ADDR], mutex_ids=[2]
    )
    mini_kv_tile_group = pl.make_tile_group(
        type=normal_tile_type, addrs=[UB_MINI_KV_ADDR], mutex_ids=[2]
    )
    mini_sm_tile_group = pl.make_tile_group(
        type=normal_tile_type, addrs=[UB_MINI_SM_ADDR], mutex_ids=[2]
    )
    mini_dkv_tile_group = pl.make_tile_group(
        type=normal_tile_type, addrs=[UB_MINI_DKV_ADDR], mutex_ids=[2]
    )
    mini_dkv_cast_tile_group = pl.make_tile_group(
        type=cast_tile_type, addrs=[UB_MINI_DKV_CAST_ADDR], mutex_ids=[2]
    )
    mini_dkv_cast_md_tile_group = pl.make_tile_group(
        type=cast_md_tile_type, addrs=[UB_MINI_DKV_CAST_ADDR], mutex_ids=[2]
    )
    mini_dsb_cast_tile_group = pl.make_tile_group(
        type=cast_tile_type, addrs=[UB_MINI_DSB_CAST_ADDR], mutex_ids=[2]
    )
    mini_dsb_cast_md_tile_group = pl.make_tile_group(
        type=cast_md_tile_type, addrs=[UB_MINI_DSB_CAST_ADDR], mutex_ids=[2]
    )

    move_x_tile_group = pl.make_tile_group(
        type=move_x_tile_type, addrs=[UB_SM_DSB_ADDR, UB_DKV_ADDR], mutex_ids=[3, 4]
    )

    # Phase 3 reduce: 复用 0x0C000/0x1C000/0x2C000 三个 64KB 区域
    reduce_acc_tile_group = pl.make_tile_group(
        type=flat_tile_type, addrs=[UB_KV_APE_ADDR], mutex_ids=[2]
    )
    # reduce Kahan 补偿项（Phase 3 归约累加器；复用 Phase 1 后已释放的 DC_F16 区域）
    reduce_comp_tile_group = pl.make_tile_group(
        type=flat_tile_type, addrs=[UB_DC_F16_ADDR], mutex_ids=[0]
    )
    reduce_load_tile_group = pl.make_tile_group(
        type=flat_tile_type, addrs=[UB_SM_DSB_ADDR, UB_DKV_ADDR], mutex_ids=[3, 4]
    )

    # Phase 3 dX reduce: acc/ld 复用 reduce_acc/reduce_ld_group，仅新增 cast
    reduce_result_tile_group = pl.make_tile_group(
        type=flat_cast_tile_type, addrs=[UB_KV_APE_ADDR], mutex_ids=[2]
    )

    # Phase 3 dX 批量归约：acc/ld 复用三个 64KB 区域（与 reduce 同 phase 串行），
    # cast 复用 DC_F32 32KB 区域（dx 归约先于 dApe/dW，mutex 串行保护）
    dx_acc2d_tile_group = pl.make_tile_group(
        type=dx_acc2d_tile_type, addrs=[UB_KV_APE_ADDR], mutex_ids=[2]
    )
    dx_ld2d_tile_group = pl.make_tile_group(
        type=dx_ld2d_tile_type, addrs=[UB_SM_DSB_ADDR, UB_DKV_ADDR], mutex_ids=[3, 4]
    )
    dx_cast2d_tile_group = pl.make_tile_group(
        type=dx_cast2d_tile_type, addrs=[UB_DC_F32_ADDR], mutex_ids=[1]
    )

    tile_dc_f16 = d_cmp_kv_tile_group.next()
    tile_dc_f32 = d_cmp_kv_fp32_tile_group.next()
    tile_kv = kv_tile_group.next()
    tile_softmax = softmax_score_tile_group.next()
    tile_dsb_cast = d_score_cast_tile_group.next()
    tile_dsb_cast_md = d_score_cast_md_tile_group.next()
    tile_temp = d_kv_tile_group.next()
    tile_dkv_cast = d_kv_cast_tile_group.next()
    tile_dkv_cast_md = d_kv_cast_md_tile_group.next()
    tile_ape_local = ape_tile_group.next()
    tile_dkv_nz = d_kv_nz_tile_group.next()
    tile_dsb_nz = d_score_nz_tile_group.next()

    tile_dkv_nz_md_prev = d_kv_nz_md_prev_tile_group.next()
    tile_dsb_nz_md_prev = d_score_nz_md_prev_tile_group.next()
    tile_dkv_nz_md_cur = d_kv_nz_md_cur_tile_group.next()
    tile_dsb_nz_md_cur = d_score_nz_md_cur_tile_group.next()

    # mini 附加块 tiles（单缓冲，主循环按 chunk 传入 _phase1_scatter）
    tile_mini_dc_f16 = mini_dc_f16_tile_group.next()
    tile_mini_dc_f32 = mini_dc_f32_tile_group.next()
    tile_mini_kv = mini_kv_tile_group.next()
    tile_mini_sm = mini_sm_tile_group.next()
    tile_mini_dkv = mini_dkv_tile_group.next()
    tile_mini_dkv_cast = mini_dkv_cast_tile_group.next()
    tile_mini_dkv_cast_md = mini_dkv_cast_md_tile_group.next()
    tile_mini_dsb_cast = mini_dsb_cast_tile_group.next()
    tile_mini_dsb_cast_md = mini_dsb_cast_md_tile_group.next()

    reduce_acc = reduce_acc_tile_group.next()
    reduce_comp = reduce_comp_tile_group.next()

    p3_cast = reduce_result_tile_group.next()

    dx_acc2d = dx_acc2d_tile_group.next()
    dx_cast2d = dx_cast2d_tile_group.next()

    # ── D group division ──
    # 9201: CV_RATIO=1，block_idx 即 cube 核号（a5 为 CV_RATIO=2：core_idx 为 vec
    #     逻辑核号 0..2*cubeCoreNum-1，需 cube_core_idx = core_idx // 2 映射）
    cube_core_idx = core_idx
    group_idx = cube_core_idx // ivg_group_size
    intra_group_idx = cube_core_idx % ivg_group_size

    # n 轴基址（chunk 项由主循环按 chunk 补充：(chunk % Coff) * d_deal_size）
    n_start_base = intra_group_idx * D_BASE_SIZE
    return (
        core_idx,
        cube_core_idx,
        group_idx,
        intra_group_idx,
        n_start_base,
        tile_dc_f16,
        tile_dc_f32,
        tile_kv,
        tile_softmax,
        tile_dsb_cast,
        tile_dsb_cast_md,
        tile_temp,
        tile_dkv_cast,
        tile_dkv_cast_md,
        tile_ape_local,
        tile_dkv_nz,
        tile_dsb_nz,
        tile_dkv_nz_md_prev,
        tile_dsb_nz_md_prev,
        tile_dkv_nz_md_cur,
        tile_dsb_nz_md_cur,
        reduce_acc,
        reduce_comp,
        p3_cast,
        dx_acc2d,
        dx_cast2d,
        move_x_tile_group,
        reduce_load_tile_group,
        reduce_acc_tile_group,
        reduce_comp_tile_group,
        reduce_result_tile_group,
        dx_ld2d_tile_group,
        temp_tile_group,
        tile_mini_dc_f16,
        tile_mini_dc_f32,
        tile_mini_kv,
        tile_mini_sm,
        tile_mini_dkv,
        tile_mini_dkv_cast,
        tile_mini_dkv_cast_md,
        tile_mini_dsb_cast,
        tile_mini_dsb_cast_md,
    )


def _init_cube_tile_groups(io_d_type, group_size):
    """Init: L1W/L0 tile_group + cube 身份值（wkv/wgate 视图在 _phase2_matmul 内创建）"""
    #  Cube tile declarations (once)
    # ═════════════════════════════════════════════════════════════════════════

    cube_core_idx = pl.get_block_idx()
    group_idx = cube_core_idx // group_size
    intra_group_idx = cube_core_idx % group_size

    n_start = intra_group_idx * D_BASE_SIZE

    # L1A CV 数据: 复用主函数体 tile_group, 通过 .next() db

    # L1W: wkv/wgate chunk 加载（[128,256]×2B×2 槽双缓冲 = 0x40000-0x5FFFF，128KB）
    l1_w_db = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_SIZE, H_L1_BASE_SIZE],
            dtype=io_d_type,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=1,
        ),
        addrs=L1_W_ADDR,
        mutex_ids=[20, 21],
    )

    # L0 tiles
    cv_l0a = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_SIZE, BASE_SIZE],
            dtype=io_d_type,
            target_memory=pl.MemorySpace.Left,
            layout=pl.NZ,
            compact=1,
        ),
        addrs=[0x00000, 0x08000],
        mutex_ids=[18, 19],
    )
    cv_l0b = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_SIZE, H_BASE_SIZE],
            dtype=io_d_type,
            target_memory=pl.MemorySpace.Right,
            layout=pl.ZN,
            compact=1,
        ),
        addrs=[0x00000, 0x08000],
        mutex_ids=[22, 23],
    )
    cv_l0c = pl.make_tile_group(
        type=pl.TileType(
            shape=[BASE_SIZE, H_BASE_SIZE],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            layout=pl.NZ,
            fractal=1024,
            compact=1,
        ),
        addrs=0x00000,
        mutex_ids=[24, 25, 26, 27],
    )

    # ═════════════════════════════════════════════════════════════════════════
    return (cube_core_idx, group_idx, intra_group_idx, l1_w_db, cv_l0a, cv_l0b, cv_l0c)


@pl.jit(tiling_key=CompressorGradTilingKey, auto_mutex=True, arch="9201")
def compressor_grad(
    # ── 输入（前向参数） ──
    x: pl.Ptr[pl.DT_UINT8],  # (T, hiddenSize)
    wkv: pl.Ptr[pl.DT_UINT8],  # (C, hiddenSize)
    wgate: pl.Ptr[pl.DT_UINT8],  # (C, hiddenSize)
    # ── 输入（前向中间变量 / 上游梯度） ──
    d_cmp_kv: pl.Ptr[pl.DT_UINT8],  # (cmpKvRows, headDim)
    softmax_score: pl.Ptr[pl.DT_UINT8],  # (cmpKvRows, cmpRowCnt, headDim) FP32
    kv: pl.Ptr[pl.DT_UINT8],  # (cmpKvRows, cmpRowCnt, headDim) FP32
    # ── 位置 / 序列参数 ──
    cu_seqlens: pl.Ptr[pl.DT_UINT8],
    seq_used: pl.Ptr[pl.DT_UINT8],
    start_pos: pl.Ptr[pl.DT_UINT8],
    # ── 输出（最终梯度） ──
    d_x: pl.Ptr[pl.DT_UINT8],  # (T, hiddenSize) FP16/BF16 输出
    d_wkv: pl.Ptr[pl.DT_UINT8],  # (C, hiddenSize) FP16/BF16 输出
    d_wgate: pl.Ptr[pl.DT_UINT8],  # (C, hiddenSize) FP16/BF16 输出
    d_ape: pl.Ptr[pl.DT_UINT8],  # (cmpRatio, coff*D) FP32 输出
    # ── 工作空间 ──
    workspace: pl.Ptr[
        pl.DT_UINT8
    ],  # 各 phase 中间结果（分区布局见 op_host CalcWorkSpace）
    # ── Tiling ──
    tiling: CompressorGradTiling,
):
    io_d_type = pl.DT_BF16 if DataType == 0 else pl.DT_FP16
    db_ratio = 2  # workspace 双缓冲
    group_row_stride = tiling.group_row_stride

    # ═══ Init：标量派生 / round 参数 ═══
    # struct 是存储引用，须在调用者作用域分配后传入 helper（不随元组返回）
    seq_ctx = pl.struct(
        "SeqCtx",
        batch_size=tiling.batch_size,
        cmp_ratio=tiling.cmp_ratio,
        layout=Layout,
        seq_size=tiling.seq_size,
    )
    compressed_cnt = _init_scalars(
        seq_ctx,
        tiling.batch_size,
        tiling.cmp_ratio,
        start_pos,
        seq_used,
        cu_seqlens,
    )
    # 共享 round 参数（Phase 1 + Phase 2 都需要）
    round_cnt = _ceil_div(compressed_cnt, tiling.total_sc_num_per_round)
    # 单轮实际块数上限 = 首轮块数（各轮最大值）：归约侧有效行数依据
    # （不满轮时空闲 group 的 ws 区域未写，归约只读写过数据的行）
    max_round_blocks = min(tiling.total_sc_num_per_round, compressed_cnt)
    # ── h-split（hidden 维拆分）：仅 round_cnt==1 且存在空闲 group 时启用。
    #    team t = groups [t*H, (t+1)*H)（连续 H*groupSize 核）处理窗口 t
    #    （blocks [t*gds, (t+1)*gds)），group g 只算 hidden 列
    #    [(g%H)*hidden/H, (g%H+1)*hidden/H)。窗口/槽位映射与原始 group t
    #    同构（ape 行 / dW 槽 = 窗口号），跨轮累加路径（round_cnt>=2）不启用，
    #    dXCache 读写均不触发；各 ws 写区域按 (p, intra, sv, h) 列/行不相交，
    #    无原子冲突，求和顺序与 H=1 逐列一致 → 位级确定性保持 ──
    h_split = 1
    if round_cnt == 1:
        w_active = _ceil_div(compressed_cnt, tiling.group_deal_sc_num)
        if w_active < tiling.group_num:
            h_steps = tiling.hidden_size // H_L1_BASE_SIZE
            h_cap = tiling.group_num // w_active
            h_cand = h_cap if h_cap < h_steps else h_steps
            while h_cand > 1:
                if tiling.group_num % h_cand == 0 and h_steps % h_cand == 0:
                    break
                h_cand -= 1
            h_split = h_cand
    # ── Vec 子函数共享 ctx（int64 稳定值，派生配置经 tiling 传入）──
    vec_ctx = pl.struct(
        "VecCtx",
        hidden_size=tiling.hidden_size,
        batch_size=tiling.batch_size,
        cmp_ratio=tiling.cmp_ratio,
        head_dim=tiling.head_dim,
        cmp_row_cnt=tiling.cmp_row_cnt,
        cmp_size=tiling.cmp_size,
        d_deal_size=tiling.d_deal_size,
        m_deal_size=tiling.m_deal_size,
        db_ratio=db_ratio,
        coff_coef=tiling.coff_coef,
        cube_m_base_size=tiling.cube_m_base_size,
        group_deal_sc_num=tiling.group_deal_sc_num,
        deal_sc_num=tiling.deal_sc_num,
        cmp_kv_batch_stride=tiling.cmp_kv_batch_stride,
        cube_core_num=tiling.cube_core_num,
        core_num=tiling.core_num,
        group_size=tiling.group_size,
        group_num=tiling.group_num,
        total_head_dim=tiling.total_head_dim,
        db_row_cnt=tiling.db_row_cnt,
        group_row_stride=group_row_stride,
        round_cnt=round_cnt,
        h_split=h_split,
    )

    # ── Workspace 分块: APE 区域 + dX 区域──
    ape_work_space_size = tiling.dape_ws_size
    d_x_work_space_size = tiling.d_x_ws_size
    d_weight_work_space_size = tiling.d_w_weight_ws_size
    x_work_space_size = tiling.x_ws_size
    d_x_cache_work_space_size = tiling.d_x_cache_ws_size

    work_space_ptr = pl.make_ptr(workspace, dtype=pl.DT_FP32)
    d_x_work_space_ptr = pl.addptr(work_space_ptr, ape_work_space_size)
    d_w_kv_work_space_ptr = pl.addptr(d_x_work_space_ptr, d_x_work_space_size)
    d_w_gate_work_space_ptr = pl.addptr(d_w_kv_work_space_ptr, d_weight_work_space_size)
    x_work_space_ptr = pl.addptr(d_w_gate_work_space_ptr, d_weight_work_space_size)
    d_x_cache_ptr = pl.addptr(x_work_space_ptr, x_work_space_size)

    # ── dX output + workspace views（跨 phase 共享，Phase 1/3 其余视图在函数内创建）──
    d_x_result_gm = pl.make_tensor(
        d_x_work_space_ptr,
        [Coff, d_x_work_space_size // tiling.hidden_size // Coff, tiling.hidden_size],
        [d_x_work_space_size // Coff, tiling.hidden_size, 1],
        dtype=pl.DT_FP32,
    )
    d_wkv_result_gm = pl.make_tensor(
        d_w_kv_work_space_ptr,
        [d_weight_work_space_size // tiling.hidden_size, tiling.hidden_size],
        [tiling.hidden_size, 1],
        dtype=pl.DT_FP32,
    )
    d_w_gate_result_gm = pl.make_tensor(
        d_w_gate_work_space_ptr,
        [d_weight_work_space_size // tiling.hidden_size, tiling.hidden_size],
        [tiling.hidden_size, 1],
        dtype=pl.DT_FP32,
    )
    x_arrange_gm = pl.make_tensor(
        x_work_space_ptr,
        [
            1,
            x_work_space_size // tiling.hidden_size,
            tiling.hidden_size,
        ],
        [x_work_space_size, tiling.hidden_size, 1],
        dtype=io_d_type,
    )
    d_x_cache_gm = pl.make_tensor(
        d_x_cache_ptr,
        [d_x_cache_work_space_size // tiling.hidden_size, tiling.hidden_size],
        [tiling.hidden_size, 1],
        dtype=pl.DT_FP32,
    )

    # ── L1A CV 通道（vec insert / cube 读共享）──
    (
        l1_kv0_tile_group_nz,
        l1_kv1_tile_group_nz,
        l1_score0_tile_group_nz,
        l1_score1_tile_group_nz,
        l1_kv0_tile_group_zn,
        l1_kv1_tile_group_zn,
        l1_score0_tile_group_zn,
        l1_score1_tile_group_zn,
    ) = _init_l1_tile_groups(io_d_type)

    # ── Per-round shared state (persists across rounds) ──
    b_idx, sc_idx = 0, 0
    prev_db_idx, prev_b_idx_start, prev_sc_idx_start = 0, 0, 0
    prev_b_idx_end, prev_sc_idx_end = 0, 0
    cur_db_idx, cur_b_idx_start, cur_sc_idx_start = 0, 0, 0
    cur_b_idx_end, cur_sc_idx_end = 0, 0

    # ════════════════════════════════════════════════════════════
    #  Vec tile declarations (once)
    # ════════════════════════════════════════════════════════════
    with pl.section_vector():
        (
            core_idx,
            cube_core_idx,
            group_idx,
            intra_group_idx,
            n_start_base,
            tile_dc_f16,
            tile_dc_f32,
            tile_kv,
            tile_softmax,
            tile_dsb_cast,
            tile_dsb_cast_md,
            tile_temp,
            tile_dkv_cast,
            tile_dkv_cast_md,
            tile_ape_local,
            tile_dkv_nz,
            tile_dsb_nz,
            tile_dkv_nz_md_prev,
            tile_dsb_nz_md_prev,
            tile_dkv_nz_md_cur,
            tile_dsb_nz_md_cur,
            reduce_acc,
            reduce_comp,
            p3_cast,
            dx_acc2d,
            dx_cast2d,
            move_x_tile_group,
            reduce_load_tile_group,
            reduce_acc_tile_group,
            reduce_comp_tile_group,
            reduce_result_tile_group,
            dx_ld2d_tile_group,
            temp_tile_group,
            tile_mini_dc_f16,
            tile_mini_dc_f32,
            tile_mini_kv,
            tile_mini_sm,
            tile_mini_dkv,
            tile_mini_dkv_cast,
            tile_mini_dkv_cast_md,
            tile_mini_dsb_cast,
            tile_mini_dsb_cast_md,
        ) = _init_vec_tile_groups(io_d_type, tiling.group_size, tiling.d_deal_size)

    # ════════════════════════════════════════════════════════════
    #  Cube tile declarations (once)
    # ════════════════════════════════════════════════════════════
    with pl.section_cube():
        (cube_core_idx, group_idx, intra_group_idx, l1_w_db, cv_l0a, cv_l0b, cv_l0c) = (
            _init_cube_tile_groups(io_d_type, tiling.group_size)
        )
        # wkv/wgate 视图在 _phase2_matmul 内创建（tensor 下沉）

    #  无压缩块（totalValid=0 / compressedCnt=0）特判：放所有 section 外部，
    #  主函数支持多个 return——vec 侧四输出刷 0 后返回，cube 侧无代码直接返回，
    #  均不进 round 循环（d_ape/d_wkv/d_wgate 归约在 validRows=0 时虽隐式写 0，
    #  d_x 的 _reduce_dx 用回绕节点不可依赖——统一在此显式处理）
    # ═════════════════════════════════════════════════════════════════════════
    if compressed_cnt == 0:
        with pl.section_vector():
            _zero_outputs(
                core_idx,
                vec_ctx.core_num,
                tiling.x_rows,
                tiling.hidden_size,
                tiling.total_head_dim,
                tiling.cmp_size,
                d_x,
                d_wkv,
                d_wgate,
                d_ape,
                io_d_type,
                reduce_acc,
                p3_cast,
            )
        return
    # ════════════════════════════════════════════════════════════
    #  Phase 1+3: Vec Scatter & Reduce (per-round compute)
    # ════════════════════════════════════════════════════════════
    """Round 循环：Phase1+3（vec）与 Phase2（cube）交替，节点规划/快照/跨核同步在主循环"""
    prev_db_idx, prev_b_idx_start, prev_sc_idx_start = 0, 0, 0
    prev_b_idx_end, prev_sc_idx_end = 0, 0
    cur_db_idx, cur_b_idx_start, cur_sc_idx_start = 0, 0, 0
    cur_b_idx_end, cur_sc_idx_end = 0, 0
    # KHS-P：上轮本组 deal 块数（携带；mm2 奇数轮配对 (r-1,r) 需要前轮
    # 行数；组工作前缀单调 → prevDeal==0 ⟹ 本轮及以后均无工作）
    prev_deal_tc_size = 0
    for round_idx in pl.range(0, round_cnt + 1):
        round_blocks = min(
            tiling.total_sc_num_per_round,
            compressed_cnt - round_idx * tiling.total_sc_num_per_round,
        )
        db_idx = round_idx % 2

        with pl.section_vector():
            if round_idx < round_cnt:
                # KHS-P 竞态修复（偶数轮 r>=2）：V1(r) 提前到本轮 scatter 之前。
                # 奇数轮 r-1 的 mm2(r-1) 配对同时读 db 双平面与 zn 双槽（A 侧 =
                # 偶号窗 r-1 的平面 0/槽 0），而偶数轮 scatter(r) 恰写平面 0/
                # 槽 0；原 gating（V2(r-1)↔C1(r-1)）仅保证 cube 进入 r-1 轮，
                # mm2(r-1) 可能仍在读 → 覆写竞态（golden 表现：dW 后段 h 列
                # 带状全错、PctRlt≈39%）。V1(r)↔C2(r-1)（mm2 完成）前置后偶轮
                # scatter 串行于 mm2 之后；奇轮 scatter 保持原序（仍与 mm1 的
                # mm 阶段重叠，流水损失仅偶轮）。屏障实例序（0,1,2,…）不变，
                # 仅 scatter 工作相对 V1 的位置移动，配对关系不受影响。
                v1_early = (
                    Coff == 1
                    and tiling.cmp_ratio == 2
                    and tiling.head_dim == 512
                    and round_idx >= 2
                    and round_idx % 2 == 0
                )
                if v1_early:
                    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
                # ── 9201 窗口规划：每核独占一个 group 的整窗，两个 chunk 顺序处理 ──
                #    coff=1: chunk0/1 = 窗口 M 前后半（a5 由 core 奇偶两条车道并行分担）
                #    coff=2: chunk0/1 = 同窗口 D 左右半（a5 由同 cube 核两条车道分担）
                #    h-split>1: 窗口重映射到 team（group_idx//H），同 team 的 H 个
                #    group 冗余 scatter 同一窗口（各自 L1/列分片消费），列由 mm 侧分
                if h_split > 1:
                    pre_deal_tc_size = (group_idx // h_split) * tiling.group_deal_sc_num
                else:
                    pre_deal_tc_size = group_idx * tiling.group_deal_sc_num
                group_deal_tc_size = min(
                    tiling.group_deal_sc_num,
                    max(0, round_blocks - pre_deal_tc_size),
                )

                # ── 块遍历节点规划（所有核 cursor 每轮推进 round_blocks 保持同步：
                #    before = group 窗口起点；after = group 整窗终点（coff=1 时
                #    是 chunk1 的终点而非起点；chunk1 起点 = chunk0 终点 mid 节点）──
                b_idx_start, sc_idx_start = b_idx, sc_idx
                b_idx_before, sc_idx_before = _skip_blocks(
                    pre_deal_tc_size,
                    b_idx_start,
                    sc_idx_start,
                    start_pos,
                    seq_used,
                    cu_seqlens,
                    seq_ctx,
                )
                b_idx_after, sc_idx_after = _skip_blocks(
                    group_deal_tc_size,
                    b_idx_before,
                    sc_idx_before,
                    start_pos,
                    seq_used,
                    cu_seqlens,
                    seq_ctx,
                )
                b_idx_end, sc_idx_end = _skip_blocks(
                    max(0, round_blocks - pre_deal_tc_size - group_deal_tc_size),
                    b_idx_after,
                    sc_idx_after,
                    start_pos,
                    seq_used,
                    cu_seqlens,
                    seq_ctx,
                )

                if pre_deal_tc_size < round_blocks:
                    # ── L1 通道句柄按轮提升：每通道每轮恰好 1 次 next()（槽位 =
                    #    round%2，与 cube _phase2_matmul 消费侧锁步）；两 chunk
                    #    复用同轮句柄，避免游标漂移 ──
                    l1_kv0 = l1_kv0_tile_group_nz.next()
                    l1_kv1 = l1_kv1_tile_group_nz.next()
                    l1_sb0 = l1_score0_tile_group_nz.next()
                    l1_sb1 = l1_score1_tile_group_nz.next()

                    # ── chunk 0：coff=1 M 前半 / coff=2 D 左半;
                    #    KHS（coff=1 & cr=2 & headDim=512）= K 左半区 ──
                    chunk0_deal = (
                        min(tiling.deal_sc_num, group_deal_tc_size)
                        if Coff == 1
                        else group_deal_tc_size
                    )
                    chunk0_n_start = (
                        n_start_base * 2
                        if (
                            Coff == 1
                            and tiling.cmp_ratio == 2
                            and tiling.head_dim == 512
                        )
                        else n_start_base
                    )
                    _phase1_scatter(
                        vec_ctx,
                        round_idx,
                        pre_deal_tc_size,
                        chunk0_deal,
                        b_idx_before,
                        sc_idx_before,
                        0,
                        group_idx,
                        h_split,
                        chunk0_n_start,
                        db_idx,
                        tiling.cmp_ratio,
                        tiling.cmp_row_cnt,
                        tiling.d_deal_size,
                        tiling.coff_coef,
                        tiling.db_row_cnt,
                        tiling.deal_sc_num,
                        tiling.total_sc_num_per_round,
                        tile_dc_f16,
                        tile_dc_f32,
                        tile_kv,
                        tile_softmax,
                        tile_temp,
                        d_cmp_kv,
                        kv,
                        softmax_score,
                        x,
                        io_d_type,
                        tiling.cmp_kv_rows,
                        tiling.head_dim,
                        tiling.cmp_size,
                        tiling.token_size,
                        work_space_ptr,
                        tiling.group_num,
                        intra_group_idx,
                        tile_ape_local,
                        tile_dkv_cast,
                        tile_dkv_cast_md,
                        tile_dkv_nz,
                        tile_dkv_nz_md_prev,
                        tile_dkv_nz_md_cur,
                        tile_dsb_cast,
                        tile_dsb_cast_md,
                        tile_dsb_nz,
                        tile_dsb_nz_md_prev,
                        tile_dsb_nz_md_cur,
                        temp_tile_group,
                        b_idx_after,
                        sc_idx_after,
                        tile_mini_dc_f16,
                        tile_mini_dc_f32,
                        tile_mini_kv,
                        tile_mini_sm,
                        tile_mini_dkv,
                        tile_mini_dkv_cast,
                        tile_mini_dkv_cast_md,
                        tile_mini_dsb_cast,
                        tile_mini_dsb_cast_md,
                        l1_kv0,
                        l1_kv1,
                        l1_sb0,
                        l1_sb1,
                        move_x_tile_group,
                        x_arrange_gm,
                        start_pos,
                        seq_used,
                        cu_seqlens,
                        seq_ctx,
                    )

                    # ── chunk 1：coff=1 M 后半（窗口 [pre+ds, pre+groupDeal)，
                    #    起点 = mid 节点（chunk0 实际终点 before+min(ds,groupDeal)；
                    #    after 是 group 整窗终点 = chunk1 终点，不可作起点）/
                    #    coff=2 D 右半（同 M 窗口，起点 = before，列偏移分半）；
                    #    KHS（coff=1 & cr=2 & headDim=512）= 同块集 K 右半区
                    #    （起点 = before，列偏移 = d_deal_size）──
                    if Coff == 1:
                        if tiling.cmp_ratio == 2 and tiling.head_dim == 512:
                            chunk1_pre = pre_deal_tc_size
                            chunk1_deal = min(tiling.deal_sc_num, group_deal_tc_size)
                            chunk1_b_idx, chunk1_sc_idx = b_idx_before, sc_idx_before
                            chunk1_n_start = n_start_base * 2 + tiling.d_deal_size
                        else:
                            chunk1_pre = pre_deal_tc_size + tiling.deal_sc_num
                            chunk1_deal = max(
                                0, group_deal_tc_size - tiling.deal_sc_num
                            )
                            b_idx_mid, sc_idx_mid = _skip_blocks(
                                min(tiling.deal_sc_num, group_deal_tc_size),
                                b_idx_before,
                                sc_idx_before,
                                start_pos,
                                seq_used,
                                cu_seqlens,
                                seq_ctx,
                            )
                            chunk1_b_idx, chunk1_sc_idx = b_idx_mid, sc_idx_mid
                            chunk1_n_start = n_start_base
                    else:
                        chunk1_pre = pre_deal_tc_size
                        chunk1_deal = group_deal_tc_size
                        chunk1_b_idx, chunk1_sc_idx = b_idx_before, sc_idx_before
                        chunk1_n_start = n_start_base + tiling.d_deal_size
                    if chunk1_deal > 0:
                        _phase1_scatter(
                            vec_ctx,
                            round_idx,
                            chunk1_pre,
                            chunk1_deal,
                            chunk1_b_idx,
                            chunk1_sc_idx,
                            1,
                            group_idx,
                            h_split,
                            chunk1_n_start,
                            db_idx,
                            tiling.cmp_ratio,
                            tiling.cmp_row_cnt,
                            tiling.d_deal_size,
                            tiling.coff_coef,
                            tiling.db_row_cnt,
                            tiling.deal_sc_num,
                            tiling.total_sc_num_per_round,
                            tile_dc_f16,
                            tile_dc_f32,
                            tile_kv,
                            tile_softmax,
                            tile_temp,
                            d_cmp_kv,
                            kv,
                            softmax_score,
                            x,
                            io_d_type,
                            tiling.cmp_kv_rows,
                            tiling.head_dim,
                            tiling.cmp_size,
                            tiling.token_size,
                            work_space_ptr,
                            tiling.group_num,
                            intra_group_idx,
                            tile_ape_local,
                            tile_dkv_cast,
                            tile_dkv_cast_md,
                            tile_dkv_nz,
                            tile_dkv_nz_md_prev,
                            tile_dkv_nz_md_cur,
                            tile_dsb_cast,
                            tile_dsb_cast_md,
                            tile_dsb_nz,
                            tile_dsb_nz_md_prev,
                            tile_dsb_nz_md_cur,
                            temp_tile_group,
                            b_idx_after,
                            sc_idx_after,
                            tile_mini_dc_f16,
                            tile_mini_dc_f32,
                            tile_mini_kv,
                            tile_mini_sm,
                            tile_mini_dkv,
                            tile_mini_dkv_cast,
                            tile_mini_dkv_cast_md,
                            tile_mini_dsb_cast,
                            tile_mini_dsb_cast_md,
                            l1_kv0,
                            l1_kv1,
                            l1_sb0,
                            l1_sb1,
                            move_x_tile_group,
                            x_arrange_gm,
                            start_pos,
                            seq_used,
                            cu_seqlens,
                            seq_ctx,
                        )

                # ── CV 通路: 本轮 v1 完成即发信号（供 cube c1(i) 消费）──
                b_idx, sc_idx = b_idx_end, sc_idx_end
                # （KHS-P 偶数轮 r>=2 已提前到本轮 scatter 之前调用，此处跳过防重复）
                if round_idx == 0:
                    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
                elif not v1_early:
                    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

                # ── 本轮快照存入 cur（V2(i-1) 结束后才轮换为 prev，避免被本轮 V2 读到）──
                cur_db_idx, cur_b_idx_start, cur_sc_idx_start = (
                    db_idx,
                    b_idx_start,
                    sc_idx_start,
                )
                cur_b_idx_end, cur_sc_idx_end = b_idx_end, sc_idx_end
                if round_idx == 0:
                    prev_db_idx, prev_b_idx_start, prev_sc_idx_start = (
                        cur_db_idx,
                        cur_b_idx_start,
                        cur_sc_idx_start,
                    )
                    prev_b_idx_end, prev_sc_idx_end = cur_b_idx_end, cur_sc_idx_end

            if round_idx > 0:
                if round_idx < round_cnt:
                    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
                else:
                    pl.system.sync_all(core_type=pl.SyncCoreType.MIX)

                _phase3_reduce(
                    vec_ctx,
                    core_idx,
                    group_idx,
                    round_idx,
                    round_cnt,
                    max_round_blocks,
                    prev_db_idx,
                    prev_b_idx_start,
                    prev_sc_idx_start,
                    prev_b_idx_end,
                    prev_sc_idx_end,
                    reduce_acc,
                    reduce_comp,
                    reduce_load_tile_group,
                    p3_cast,
                    dx_acc2d,
                    dx_ld2d_tile_group,
                    dx_cast2d,
                    d_x_cache_gm,
                    d_x_result_gm,
                    d_x,
                    d_wkv,
                    d_wgate,
                    d_ape,
                    io_d_type,
                    tiling.x_rows,
                    tiling.total_head_dim,
                    tiling.hidden_size,
                    tiling.cmp_size,
                    d_weight_work_space_size,
                    work_space_ptr,
                    d_w_kv_work_space_ptr,
                    d_w_gate_work_space_ptr,
                    start_pos,
                    seq_used,
                    cu_seqlens,
                    seq_ctx,
                )

                # ── V2 结束后轮换：本轮快照 cur → prev（供下一轮 V2(i) 使用）──
                (
                    prev_db_idx,
                    prev_b_idx_start,
                    prev_sc_idx_start,
                    prev_b_idx_end,
                    prev_sc_idx_end,
                ) = (
                    cur_db_idx,
                    cur_b_idx_start,
                    cur_sc_idx_start,
                    cur_b_idx_end,
                    cur_sc_idx_end,
                )

        # ════════════════════════════════════════════════════════════
        #  Phase 2: Cube Matmul — dkv@wkv + dsb@wgate → d_x_partial
        # ════════════════════════════════════════════════════════════
        with pl.section_cube():
            if round_idx < round_cnt:
                if h_split > 1:
                    pre_deal_tc_size = (group_idx // h_split) * tiling.group_deal_sc_num
                else:
                    pre_deal_tc_size = group_idx * tiling.group_deal_sc_num
                deal_tc_size = min(
                    tiling.group_deal_sc_num, max(0, round_blocks - pre_deal_tc_size)
                )
                pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
                # KHS-P mm2 激活门：奇数轮且上轮有工作（配对 (r-1,r)；组工作
                # 止于偶轮时本轮虽无 dx 工作也须激活收尾 wA），或 roundCnt 奇数
                # 的末轮（偶号末窗单独跑）。激活判定与 _phase2_matmul 内部一致。
                khs_pair = (
                    Coff == 1
                    and tiling.cmp_ratio == 2
                    and tiling.head_dim == 512
                    and round_idx % 2 == 1
                    and prev_deal_tc_size > 0
                )
                khs_tail = (
                    Coff == 1
                    and tiling.cmp_ratio == 2
                    and tiling.head_dim == 512
                    and round_idx == round_cnt - 1
                    and round_cnt % 2 == 1
                )
                if pre_deal_tc_size < round_blocks or khs_pair or khs_tail:
                    _phase2_matmul(
                        round_idx,
                        round_cnt,
                        db_idx,
                        deal_tc_size,
                        prev_deal_tc_size,
                        tiling.hidden_size,
                        tiling.head_dim,
                        tiling.deal_sc_num,
                        tiling.cube_m_base_size,
                        tiling.cmp_ratio,
                        tiling.cube_core_num,
                        tiling.group_size,
                        tiling.group_num,
                        h_split,
                        tiling.total_head_dim,
                        tiling.db_row_cnt,
                        group_row_stride,
                        intra_group_idx,
                        cv_l0a,
                        cv_l0b,
                        cv_l0c,
                        l1_w_db,
                        l1_kv0_tile_group_nz,
                        l1_kv1_tile_group_nz,
                        l1_score0_tile_group_nz,
                        l1_score1_tile_group_nz,
                        l1_kv0_tile_group_zn,
                        l1_kv1_tile_group_zn,
                        l1_score0_tile_group_zn,
                        l1_score1_tile_group_zn,
                        wkv,
                        wgate,
                        io_d_type,
                        d_x_result_gm,
                        x_arrange_gm,
                        d_wkv_result_gm,
                        d_w_gate_result_gm,
                    )

                prev_deal_tc_size = deal_tc_size
                pl.system.sync_all(core_type=pl.SyncCoreType.MIX)
