# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 tile declarations: 256x128 tasks, 64x128 three-slot results."""

import pypto_pro.language as pl
import fag_mem as mem
from fag_common import *


def make_mm1_res():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[VECTOR_BASEM, VECTOR_BASEN],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=[mem.UB_MM1_0, mem.UB_MM1_1, mem.UB_MM1_2],
        mutex_ids=mem.MTX_MM1_RES,
    )


def make_mm2_res():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[VECTOR_BASEM, VECTOR_BASEN],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=[mem.UB_MM2_0, mem.UB_MM2_1, mem.UB_MM2_2],
        mutex_ids=mem.MTX_MM2_RES,
    )


def make_ds_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, CUBE_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=1,
        ),
        addrs=[
            mem.L1_DS_ADDR_D192DV128
            if (d_align == 192 and dv_align == 128)
            else mem.L1_DS_ADDR[d_align]
        ],
        mutex_ids=mem.MTX_L1_DS,
    )


def make_p_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, CUBE_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=1,
        ),
        addrs=[
            mem.L1_P_ADDR_D192DV128
            if (d_align == 192 and dv_align == 128)
            else mem.L1_P_ADDR[d_align]
        ],
        mutex_ids=mem.MTX_L1_P,
    )


def make_ds_t_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEN, CUBE_BASEM],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            compact=1,
        ),
        addrs=[
            mem.L1_DS_ADDR_D192DV128
            if (d_align == 192 and dv_align == 128)
            else mem.L1_DS_ADDR[d_align]
        ],
        mutex_ids=mem.MTX_L1_DS_T,
    )


def make_p_t_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEN, CUBE_BASEM],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            compact=1,
        ),
        addrs=[
            mem.L1_P_ADDR_D192DV128
            if (d_align == 192 and dv_align == 128)
            else mem.L1_P_ADDR[d_align]
        ],
        mutex_ids=mem.MTX_L1_P_T,
    )


def make_q_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, D_PHYS_W[d_align]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            compact=1,
        ),
        addrs=mem.L1_Q_ADDRS_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_Q_ADDRS[d_align],
        mutex_ids=mem.L1_Q_MUTEX_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_Q_MUTEX[d_align],
    )


def make_k_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[D_PHYS_W[d_align], CUBE_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            compact=1,
        ),
        addrs=mem.L1_K_ADDRS_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_K_ADDRS[d_align],
        mutex_ids=mem.MTX_L1_K_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.MTX_L1_K[d_align],
    )


def make_k_nd_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEN, D_PHYS_W[d_align]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=1,
        ),
        addrs=mem.L1_KND_ADDRS_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_KND_ADDRS[d_align],
        mutex_ids=mem.MTX_L1_K_ND_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.MTX_L1_K_ND[d_align],
    )


def make_v_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[D_PHYS_W[d_align], CUBE_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.ZN,
            compact=1,
        ),
        addrs=[
            mem.L1_V_ADDR_D192DV128
            if (d_align == 192 and dv_align == 128)
            else mem.L1_V_ADDR[d_align]
        ],
        mutex_ids=mem.MTX_L1_V_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.MTX_L1_V[d_align],
    )


def make_do_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, D_PHYS_W[d_align]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            compact=1,
        ),
        addrs=mem.L1_DO_ADDRS_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_DO_ADDRS[d_align],
        mutex_ids=mem.L1_DO_MUTEX_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_DO_MUTEX[d_align],
    )


def make_l0a():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, mem.ACC_COLS[d_align]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Left,
            compact=1,
        ),
        addrs=mem.L0AB_ADDRS[d_align],
        mutex_ids=mem.MTX_L0A[d_align],
    )


def make_l0b():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[mem.ACC_COLS[d_align], CUBE_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Right,
            compact=1,
        ),
        addrs=mem.L0AB_ADDRS[d_align],
        mutex_ids=mem.MTX_L0B[d_align],
    )


def make_l0c_acc():
    addrs, depth = _l0c_ring()
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, mem.ACC_COLS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=addrs,
        mutex_ids=mem.L0C_ACC_D192DV128_AT0_MTX
        if (d_align == 192 and dv_align == 128)
        else None,  # unitFlag/phase owns L0C
        depth=depth,
    )


def make_y_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[mem.FRONT_ROWS[v1w], mem.PRE_STRIDE[v1w]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=mem.UB_Y_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_Y,
    )


def make_dy_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[mem.FRONT_ROWS[v1w], mem.PRE_STRIDE[v1w]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=mem.UB_DY_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_DY,
    )


def make_ds_out_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[NZP_ROWS, VECTOR_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=2,
        ),
        addrs=mem.UB_DS_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_DS,
    )


def make_p_out_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[NZP_ROWS, VECTOR_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=2,
        ),
        addrs=mem.UB_P_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_P,
    )


def make_ds_copy_ub(v1w):
    # Fixed NZ+1 source pitch; valid rows may be smaller than 64.
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[NZP_ROWS, VECTOR_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=0,
        ),
        addrs=mem.UB_DS_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_DS,
    )


def make_p_copy_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[NZP_ROWS, VECTOR_BASEN],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.NZ,
            valid_shape=[-1, -1],
            compact=0,
        ),
        addrs=mem.UB_P_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_P,
    )


def make_sfmg_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[VECTOR_BASEM, 1],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.DN,
        ),
        addrs=mem.UB_SFMG_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_SFMG,
    )


def make_front_sfmg_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[mem.FRONT_SFMG_ROWS[v1w], 1],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.DN,
        ),
        addrs=mem.UB_FRONT_SFMG[v1w],
        mutex_ids=mem.MTX_UB_FRONT_SFMG,
    )


def make_lse_ub(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[VECTOR_BASEM, 1],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.DN,
        ),
        addrs=mem.UB_LSE_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_LSE,
    )


def make_mask_view(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[VECTOR_BASEM, VECTOR_BASEN],
            dtype=pl.DT_UINT8,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.UB_DS_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_DS,
    )


def make_mask_pre_view(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[VECTOR_BASEM, VECTOR_BASEN],
            dtype=pl.DT_UINT8,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.UB_P_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_P,
    )


def make_pre_zero_buffer_f32():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, mem.PRE_CHUNK_ELEMS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[mem.UB_PRE_ZERO],
        mutex_ids=mem.MTX_UB_ZERO,
    )


def make_post_f32_buffer():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, mem.POST_ELEMS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.POST_F32_ADDRS[d_align],
        mutex_ids=mem.MTX_UB_POST_F32,
    )


def make_post_f16_buffer():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, mem.POST_ELEMS[d_align]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.POST_F16_ADDRS[d_align],
        mutex_ids=mem.MTX_UB_POST_F16,
    )


def make_pipe_post_f32_buffer():
    """BN2主循环流水post的fp32 tile [64, 128]"""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.PIPE_POST_F32_ADDRS[d_align],
        mutex_ids=[mem.MTX_UB_POST_F32[0]],
    )


def make_pipe_post_f16_buffer():
    """BN2主循环流水post的16-bit tile [64, 128]"""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.PIPE_POST_F16_ADDRS[d_align],
        mutex_ids=[mem.MTX_UB_POST_F16[0]],
    )


def make_l0c_dk():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, mem.ACC_COLS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=mem.L0C_DK_D192DV128_ADDRS
        if (d_align == 192 and dv_align == 128)
        else mem.L0C_DK_ADDRS[d_align],
        mutex_ids=mem.L0C_DK_D192DV128_MUTEX
        if (d_align == 192 and dv_align == 128)
        else None,  # unitFlag/phase owns L0C
        depth=1
        if (d_align == 192 and dv_align == 128)
        else len(mem.L0C_DK_ADDRS[d_align]),
    )


def make_l0c_dv():
    # 单出口（内联函数的早退 return 会让调用点结果退化为 NoneType）；
    # addrs/depth 走 if/elif/else 局部（普通 list/int 局部合法），mutex 三档
    # 只能以 kwarg 嵌套三元式表达——None 仅可作直传字面量，不能当局部。
    if d_align == 192 and dv_align == 128:
        addrs = mem.L0C_DV_D192DV128_ADDRS
        depth = 1
    elif (
        L0C_DVRES_EQ_ENABLE and d_align == dv_align and d_align > 128 and d_align <= 256
    ):
        # 仅 dV 驻留档：专属段跨任务续积，显式 mutex 串行 FIX。
        addrs = [mem.L0C_DV_DVRES_ADDRS[d_align]]
        depth = 1
    else:
        addrs = mem.L0C_DV_ADDRS[d_align]
        depth = len(mem.L0C_DV_ADDRS[d_align])
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, mem.ACC_COLS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=addrs,
        mutex_ids=mem.L0C_DV_D192DV128_MUTEX
        if (d_align == 192 and dv_align == 128)
        else (
            mem.L0C_DV_DVRES_MUTEX[d_align]
            if (
                L0C_DVRES_EQ_ENABLE
                and d_align == dv_align
                and d_align > 128
                and d_align <= 256
            )
            else None
        ),  # unitFlag/phase owns L0C (default tiers)
        depth=depth,
    )


def make_l0c_qk():
    addrs, depth = _l0c_ring()
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=addrs,
        mutex_ids=mem.L0C_ACC_D192DV128_QK_MTX
        if (d_align == 192 and dv_align == 128)
        else None,  # unitFlag/phase owns L0C
        depth=depth,
    )


def make_l0c_dxv():
    addrs, depth = _l0c_ring(True)
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=addrs,
        mutex_ids=mem.L0C_ACC_D192DV128_DXV_MTX
        if (d_align == 192 and dv_align == 128)
        else None,  # unitFlag/phase owns L0C
        depth=depth,
    )


# ---- Q/dY 128-row partial aliases (NZ pitch, compact=0) ----
# physical [256, D] preserves the 256-row pitch; valid [128, D] writes one
# half. High-half origin = 128 NZ rows = 128*16*2 = 4096 bytes.
def make_q_lo_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, D_PHYS_W[d_align]],
            valid_shape=[-1, -1],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=0,
        ),
        addrs=mem.L1_Q_ADDRS_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_Q_ADDRS[d_align],
        mutex_ids=mem.L1_Q_MUTEX_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_Q_MUTEX[d_align],
    )


def make_q_hi_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, D_PHYS_W[d_align]],
            valid_shape=[-1, -1],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=0,
        ),
        addrs=[
            a + 4096
            for a in (
                mem.L1_Q_ADDRS_D192DV128
                if (d_align == 192 and dv_align == 128)
                else mem.L1_Q_ADDRS[d_align]
            )
        ],
        mutex_ids=mem.L1_Q_MUTEX_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_Q_MUTEX[d_align],
    )


def make_do_lo_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, D_PHYS_W[d_align]],
            valid_shape=[-1, -1],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=0,
        ),
        addrs=mem.L1_DO_ADDRS_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_DO_ADDRS[d_align],
        mutex_ids=mem.L1_DO_MUTEX_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_DO_MUTEX[d_align],
    )


def make_do_hi_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, D_PHYS_W[d_align]],
            valid_shape=[-1, -1],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=0,
        ),
        addrs=[
            a + 4096
            for a in (
                mem.L1_DO_ADDRS_D192DV128
                if (d_align == 192 and dv_align == 128)
                else mem.L1_DO_ADDRS[d_align]
            )
        ],
        mutex_ids=mem.L1_DO_MUTEX_D192DV128
        if (d_align == 192 and dv_align == 128)
        else mem.L1_DO_MUTEX[d_align],
    )


def make_sink_part_ub(v1w):
    """dsink single-task partial sum: [1, VECTOR_BASEN] fp32 alias of the P slot."""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, VECTOR_BASEN],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.SINK_PART_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_SINK_PART,
    )


def make_sink_acc_ub(v1w):
    """dsink per-AIV private fp32 accumulator row [1, 2*VECTOR_BASEN].

    Persistent across tasks; flushed to the slots row once at loop end.
    256 lanes cover n1Size<=256 (per-AIV element RMW at headQ offsets
    beyond 128 lanes would fault the 128-lane UB).
    """
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, 2 * VECTOR_BASEN],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[mem.UB_SINK_ACC_ADDR],
        mutex_ids=mem.MTX_UB_SINK_ACC,
    )


def make_sink_row_post_ub(v1w):
    """AIV row temporary for the dsink reduction; reuses the post fp16 slot."""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, VECTOR_BASEN],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.SINK_ROW_POST_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_SINK_ROW_POST,
    )


def make_sink_red_post_ub(v1w):
    """AIV0 accumulator for the dsink reduction; reuses the post fp32 slot."""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, VECTOR_BASEN],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.SINK_RED_POST_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_SINK_RED_POST,
    )


# ---- Q/dY 64-row stripe aliases (768 档专用) ----
# 768 档 L1 只驻留一个 256 列窗，MM12 的每个 stripe 都要按窗重装自己那 64 行，
# 所以 A 侧改用 64 行独立 NZ 节距（对齐老 arch92 !IS_TSCM_FULL_LOAD 下
# CopyGmToL1 的 dstStride = mSize）。与 make_q_l1 / make_do_l1 同址同 mutex：
# MM12 用 64 行视图、MM4/MM5 用 256 行视图，两者被 mutex 串行化，不会同时有效。
def make_q_stripe_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[2 * VECTOR_BASEM, D_PHYS_W[d_align]],
            valid_shape=[-1, -1],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=0,
        ),
        addrs=mem.L1_Q_ADDRS[d_align],
        mutex_ids=mem.L1_Q_MUTEX[d_align],
    )


def make_do_stripe_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[2 * VECTOR_BASEM, D_PHYS_W[d_align]],
            valid_shape=[-1, -1],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            layout=pl.NZ,
            compact=0,
        ),
        addrs=mem.L1_DO_ADDRS[d_align],
        mutex_ids=mem.L1_DO_MUTEX[d_align],
    )


def make_l0a_narrow():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 64],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Left,
            compact=1,
        ),
        addrs=mem.L0AB_ADDRS[d_align],
        mutex_ids=mem.MTX_L0A[d_align],
    )


def make_l0a_mm12_d192dv128():
    """D192/Dv128：MM12 专用 A 环，4x[64,128] 窄槽。

    原 2x32KB 环上每 stripe 3 次 next() 必然折返等 MMAD 释放，堵塞
    in-order mte2 队列。窄槽 next() 复用距离 4 次搬运，覆盖 MMAD 往返。
    其余档位不引用，声明会被剪掉。
    """
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Left,
            compact=1,
        ),
        addrs=mem.L0A_NARROW_ADDRS_D192DV128,
        mutex_ids=mem.L0A_NARROW_MUTEX_D192DV128,
    )


def make_l0a_wide_d192dv128():
    """D192/Dv128：MM3/4/5 专用宽 A 环，2x[128,128] 跨窄槽对视图。

    物理上横跨窄槽 (0,1)/(2,3)，mutex 持窄槽 id 对，与 MM12 的窄槽
    锁交叉互斥。其余档位不引用，声明会被剪掉。
    """
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Left,
            compact=1,
        ),
        addrs=mem.L0A_WIDE_ADDRS_D192DV128,
        mutex_ids=mem.L0A_WIDE_MUTEX_D192DV128,
    )


def make_ub_dq_stage_d192dv128():
    """D192/Dv128：dQ N128 两跳中转槽，[128,128] fp32 单槽。

    fix(L0C→槽) 快速释放 acc 槽；槽→GM atomicAdd 走全空闲的 cube MTE3
    管，GM 原子往返不再持 acc 链。其余档位不引用，声明会被剪掉。
    """
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=[mem.UB_DQ_STAGE_ADDR_D192DV128],
        mutex_ids=[mem.UB_DQ_STAGE_MUTEX_D192DV128],
    )


def make_l0b_tall():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Right,
            compact=1,
        ),
        addrs=mem.L0AB_ADDRS[d_align],
        mutex_ids=mem.MTX_L0B[d_align],
    )


def make_l0b_short():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 64],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Right,
            compact=1,
        ),
        addrs=mem.L0AB_ADDRS[d_align],
        mutex_ids=mem.MTX_L0B[d_align],
    )


def _l0c_ring(dxv=False):
    """按档选 L0C 共享环的槽位表 (addrs, depth)。

    D192/Dv128 双驻留档：单槽 96K acc 段（depth 1）。
    (192,192)/(256,256) 仅 dV 驻留档：2×64K 环（dK/dQ/MM12 瞬态共用）。
    其余档：默认 4 槽环（均 unitFlag/phase 管 L0C 时序，不挂 mutex）。
    mutex 不进返回元组（trace 元组禁 None/空表）：调用方按档以 kwarg 三元式
    直传（None 作直传 kwarg 合法，Part A make_l0c_dk 同款）。
    ``dxv`` 取 +32K 的 MM1 输出别名段（与 acc 槽同址同 mutex 族）。
    """
    if d_align == 192 and dv_align == 128:
        addrs = (
            [mem.L0C_ACC_D192DV128_ADDRS[0] + 32768]
            if dxv
            else list(mem.L0C_ACC_D192DV128_ADDRS)
        )
    elif (
        L0C_DVRES_EQ_ENABLE and d_align == dv_align and d_align > 128 and d_align <= 256
    ):
        addrs = (
            mem.L0C_DXV_DVRES_ADDRS[d_align]
            if dxv
            else mem.L0C_ACC_DVRES_ADDRS[d_align]
        )
    else:
        addrs = mem.L0C_DXV_ADDRS[d_align] if dxv else mem.L0C_ACC_ADDRS[d_align]
    return addrs, len(addrs)


def make_l0c_acc_n64():
    """D192/Dv128：acc 段的 N64 视图（+64K），与 chunk0 共享 mutex。"""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 64],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=[mem.L0C_ACC_D192DV128_N64_ADDR],
        mutex_ids=mem.L0C_ACC_D192DV128_N64_MTX,
    )


def make_l0c_dk_n64():
    """D192/Dv128：常驻 dK 的 N64 视图（+64K），与 chunk0 共享 mutex。"""
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 64],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=[mem.L0C_DK_D192DV128_N64_ADDR],
        mutex_ids=mem.L0C_DK_D192DV128_MUTEX,
    )


def make_l0c_dv_tail():
    """(192,192)/(256,256) 仅 dV 驻留档：dV 专属段的 Ntail 紧凑视图（+64K）。

    尾块物理宽度按档取 64/128（D192/D256），运行期 validshape 再按 dvSize
    钳制（arch35 _resident_n_pair 口径）；与 chunk0 共享同一 mutex。
    """
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128 if d_align == 256 else 64],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=[mem.L0C_DV_DVRES_TAIL_ADDR[d_align]],
        mutex_ids=mem.L0C_DV_DVRES_MUTEX[d_align],
        depth=1,
    )


def make_l0c_dv_full():
    """(192,192)/(256,256) 仅 dV 驻留档：dV 段整宽视图（N128+Ntail 连续）。

    仅供 flush 单次整宽 FIX（满块 M==128 时；尾块回退两段视图）。dQ/dK 的
    整宽合并实测无收益已回退，勿再引入（见 mm_dsk_body/mm4_resident 注释）。
    """
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 256 if d_align == 256 else 192],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=[mem.L0C_DV_DVRES_FULL_ADDR[d_align]],
        mutex_ids=mem.L0C_DV_DVRES_MUTEX[d_align],
        depth=1,
    )


def make_drop_bits(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, 256],
            dtype=pl.DT_UINT32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=mem.UB_DROP_BITS_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_DROP,
        depth=1,
    )


def make_drop_idx(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 8],
            dtype=pl.DT_UINT32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=mem.UB_DROP_IDX_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_DROP,
        depth=1,
    )


def make_drop_high(v1w):
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 8],
            dtype=pl.DT_UINT32,
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=mem.UB_DROP_HIGH_ADDRS[v1w],
        mutex_ids=mem.MTX_UB_DROP,
        depth=1,
    )


def make_split_c0_f32():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.SPLIT_C0_F32_ADDRS,
        mutex_ids=mem.MTX_UB_POST_F32,
    )


def make_split_c1_f32():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 64],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.SPLIT_C1_F32_ADDRS,
        mutex_ids=mem.MTX_UB_POST_F32,
    )


def make_split_c0_f16():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 128],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.SPLIT_C0_F16_ADDRS,
        mutex_ids=mem.MTX_UB_POST_F16,
    )


def make_split_c1_f16():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, 64],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=mem.SPLIT_C1_F16_ADDRS,
        mutex_ids=mem.MTX_UB_POST_F16,
    )
