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
        addrs=[mem.L1_DS_ADDR[d_align]],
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
        addrs=[mem.L1_P_ADDR[d_align]],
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
        addrs=[mem.L1_DS_ADDR[d_align]],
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
        addrs=[mem.L1_P_ADDR[d_align]],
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
        addrs=mem.L1_Q_ADDRS[d_align],
        mutex_ids=mem.L1_Q_MUTEX[d_align],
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
        addrs=mem.L1_K_ADDRS[d_align],
        mutex_ids=mem.MTX_L1_K[d_align],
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
        addrs=mem.L1_KND_ADDRS[d_align],
        mutex_ids=mem.MTX_L1_K_ND[d_align],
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
        addrs=[mem.L1_V_ADDR[d_align]],
        mutex_ids=mem.MTX_L1_V[d_align],
    )


def make_do_l1():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[CUBE_BASEM, D_PHYS_W[d_align]],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Mat,
            compact=1,
        ),
        addrs=mem.L1_DO_ADDRS[d_align],
        mutex_ids=mem.L1_DO_MUTEX[d_align],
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
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, mem.ACC_COLS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=mem.L0C_ACC_ADDRS[d_align],
        mutex_ids=None,  # unitFlag/phase owns L0C
        depth=len(mem.L0C_ACC_ADDRS[d_align]),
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


def make_pre_copy_buffer_f16():
    """16-bit alias of the pre-zero UB region, used to stage K/V pad copies.

    Same bytes as make_pre_zero_buffer_f32 (PRE_CHUNK_ELEMS * 4), so it shares the
    mutex: the compiler serializes the zero stores and the copy loads.
    """
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[1, mem.PRE_CHUNK_ELEMS[d_align] * 2],
            dtype=input_dtype,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        ),
        addrs=[mem.UB_PRE_ZERO],
        mutex_ids=mem.MTX_UB_ZERO,
    )


def make_pre_copy_buffer_2d():
    """2-D view of the same pre-copy UB region for BNSD bulk K/V padding.

    ``shape=[rows, d_align]`` with ``rows*d_align <= PRE_CHUNK_ELEMS*2`` so it covers
    exactly the same bytes as make_pre_copy_buffer_f16; it shares the zero
    mutex. Used to copy a whole (b,n) stripe in one strided load/store instead
    of one tiny copy per (token, head) row.
    """
    rows = mem.PRE_CHUNK_ELEMS[d_align] * 2 // d_align
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[rows, d_align],
            dtype=input_dtype,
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


def make_l0c_dk():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, mem.ACC_COLS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=mem.L0C_DK_ADDRS[d_align],
        mutex_ids=None,  # unitFlag/phase owns L0C
        depth=len(mem.L0C_DK_ADDRS[d_align]),
    )


def make_l0c_dv():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[128, mem.ACC_COLS[d_align]],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=mem.L0C_DV_ADDRS[d_align],
        mutex_ids=None,  # unitFlag/phase owns L0C
        depth=len(mem.L0C_DV_ADDRS[d_align]),
    )


def make_l0c_qk():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=mem.L0C_ACC_ADDRS[d_align],
        mutex_ids=None,  # unitFlag/phase owns L0C
        depth=len(mem.L0C_ACC_ADDRS[d_align]),
    )


def make_l0c_dxv():
    return pl.make_tile_group(
        type=pl.TileType(
            shape=[64, 128],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Acc,
            compact=1,
        ),
        addrs=mem.L0C_DXV_ADDRS[d_align],
        mutex_ids=None,  # unitFlag/phase owns L0C
        depth=len(mem.L0C_DXV_ADDRS[d_align]),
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
        addrs=mem.L1_Q_ADDRS[d_align],
        mutex_ids=mem.L1_Q_MUTEX[d_align],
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
        addrs=[a + 4096 for a in mem.L1_Q_ADDRS[d_align]],
        mutex_ids=mem.L1_Q_MUTEX[d_align],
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
        addrs=mem.L1_DO_ADDRS[d_align],
        mutex_ids=mem.L1_DO_MUTEX[d_align],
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
        addrs=[a + 4096 for a in mem.L1_DO_ADDRS[d_align]],
        mutex_ids=mem.L1_DO_MUTEX[d_align],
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
