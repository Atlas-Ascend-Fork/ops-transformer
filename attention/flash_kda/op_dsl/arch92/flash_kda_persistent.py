# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A6 (arch92) true on-chip fused persistent forward kernel.

Each 1:1 AIC/AIV pair owns complete sequence/head chains, keeps the FP32
recurrent state resident in UB across all chunks, and passes all Stage 1 ->
Stage 2 operands (q_decayed, k_restored, k_beta, v_beta, mqk, -T, state, w,
v_new) directly through on-chip L1/L0C without GM roundtrips or GroupSync.
"""

from typing import Optional, Tuple

import torch
from cannbotdsl import PIPE, MemLoc, Tensor, dtypes
from cannbotdsl.aot import export
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops import scalar as scalar_ops
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    mask_xor,
    update_mask,
    vcast,
    vdups,
    vexp,
    vexp_sub,
    vload,
    vload_broadcast,
    vload_unpack,
    vmadd,
    vmem_bar,
    vmul,
    vmuls,
    vpack,
    vreinterpret,
    vreinterpret_lanes,
    vstore,
    vstore_pack,
)
from cannbotdsl.ops.reg import vselect as vselect_raw
from cannbotdsl.ops.scalar import data_barrier
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    vec_sync_all,
    vec_sync_intra_arrive,
    vec_sync_intra_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

from . import flash_kda as fwd
from . import flash_kda_staged as staged
from .flash_kda_metadata import (
    CHUNK_TASK_BATCH,
    CHUNK_TASK_LENGTH,
    CHUNK_TASK_NEXT,
    CHUNK_TASK_STORAGE_BATCH,
    CHUNK_TASK_TOKEN_START,
    CHUNK_TASK_VALUE_HEAD,
    HEADER_WORDS,
    TEMPLATE_PERSISTENT,
)
from .flash_kda_validation import CHUNK_SIZE, SUPPORTED_HEAD_DIM


PERSISTENT_DV_BASE = SUPPORTED_HEAD_DIM
PERSISTENT_CHUNK_GROUP = 4

_L0B_HALF_BYTES = CHUNK_SIZE * SUPPORTED_HEAD_DIM * 2
_PER_D_TILE_BYTES = staged.NEUMANN_BLOCK_SIZE * SUPPORTED_HEAD_DIM * 2
# Exact 32B-aligned byte strides of padded NZ staging views in ub_staging:
#   state_nz (128,128): 32,992 B; ub_nz/alt/third (64,128): 16,608 B each;
#   sum = 82,816 B <= 324 * 128 * 2 (82,944 B);
#   ub_score_0 (176,128): 45,280 B + ub_score_1 (112,128): 28,896 B = 74,176 B.
_STATE_NZ_BYTES = (
    7 * (8 * staged.NZ_TILE_ELEMENTS + staged.NZ_TILE) + 8 * staged.NZ_TILE_ELEMENTS
) * 2
_CHUNK_NZ_BYTES = (
    7 * (4 * staged.NZ_TILE_ELEMENTS + staged.NZ_TILE) + 4 * staged.NZ_TILE_ELEMENTS
) * 2
_SCORE_TILES_0 = 11
_SCORE_TILES_1 = 7
_SCORE_ROWS_0 = _SCORE_TILES_0 * staged.NEUMANN_BLOCK_SIZE
_SCORE_ROWS_1 = _SCORE_TILES_1 * staged.NEUMANN_BLOCK_SIZE
_SCORE_0_NZ_BYTES = (
    7 * (_SCORE_TILES_0 * staged.NZ_TILE_ELEMENTS + staged.NZ_TILE)
    + _SCORE_TILES_0 * staged.NZ_TILE_ELEMENTS
) * 2
_UB_STAGING_ROWS = 324
_PERSISTENT_MTE3_TO_V_EVENT_0 = 6
_PERSISTENT_MTE3_TO_V_EVENT_1 = 4
_PERSISTENT_MTE3_TO_V_EVENT_2 = 5
_PERSISTENT_MTE3_TO_MTE2_EVENT_ID = 4
_PERSISTENT_V_TO_MTE2_EVENT_ID = 7


def _vec_drain_v_to_mte2():
    vec_sync_notify(PIPE.V, PIPE.MTE2, _PERSISTENT_V_TO_MTE2_EVENT_ID)
    vec_sync_wait(PIPE.V, PIPE.MTE2, _PERSISTENT_V_TO_MTE2_EVENT_ID)


def _vec_drain_v_to_mte3():
    vec_sync_notify(PIPE.V, PIPE.MTE3, staged.QK_V_TO_MTE3_EVENT_ID)
    vec_sync_wait(PIPE.V, PIPE.MTE3, staged.QK_V_TO_MTE3_EVENT_ID)


class PersistentCube(staged.StageOneMatmul):
    """On-chip fused A6 Cube unit: scores + Neumann inverse + recurrence.

    Memory budget (exact):
      - L0A: 56 KB <= 64 KB  (l0a_db 32 + per_d_left_k/q 8 + raw_l0a_db 16)
      - L0B: 56 KB <= 64 KB  (l0b_state 32 + per_d_l0b_db 8 + raw_l0b_db 16)
      - L0C: 192 KB <= 256 KB (raw_main/aux 32 + w_prod 32 + w 32 + o 32 + state 64)
      - Cube-private L1: 88 KB (Neumann 56 + w_l1 16 + u_l1 16)
    """

    def __init__(self):
        self.split_fixpipe = False
        # Neumann inverse private L1 scratch (56 KB) + Vec->Cube -T handoff (8 KB).
        self.tile_power_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.packed_inv64_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.tile_inv_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.scratch_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.neumann_power_handoff_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.packed_identity_l1 = RingBuffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.zero_l1 = Buffer(
            MemLoc.L1, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE))
        )
        self.resident_inv_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        # Cube-private L1 for -w and v_new (32 KB, zero cross-core sync_id).
        self.w_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.u_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()

        # L0A (56 KB / 64 KB).
        self.l0a_db = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=2,
        )
        self.per_d_left_k_l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((staged.NEUMANN_BLOCK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.per_d_left_q_l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((staged.NEUMANN_BLOCK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.raw_l0a_db = RingBuffer(
            MemLoc.L0A, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2
        )

        # L0B (56 KB / 64 KB): l0b_state (32 KB) also hosts non-overlapping
        # (64, 128) bf16 halves for k_beta/v_beta and k_restored/v_new.
        self.l0b_state = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.l0b_half0 = from_tensor(
            self.l0b_state,
            offset=0,
            data_format="zn",
            layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        self.l0b_half1 = from_tensor(
            self.l0b_state,
            offset=_L0B_HALF_BYTES,
            data_format="zn",
            layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
        )
        # Non-overlapping (16, 128) bf16 views inside l0b_state (24 KB / 32 KB, idle
        # during the score phase) so shared-reference preloads all 6 right tiles
        # once before the 20-matmul loop. Keep default nz layout (matching per_d_l0b_db).
        self.l0b_score_cache = tuple(
            from_tensor(
                self.l0b_state,
                offset=slot * _PER_D_TILE_BYTES,
                layout=make_layout((staged.NEUMANN_BLOCK_SIZE, SUPPORTED_HEAD_DIM)),
            )
            for slot in range(6)
        )
        self.per_d_l0b_db = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((staged.NEUMANN_BLOCK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=2,
        )
        self.raw_l0b_db = RingBuffer(
            MemLoc.L0B, dtypes.float16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=2
        )

        # L0C (192 KB / 256 KB).
        self.raw_l0c_main = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.raw_l0c_aux = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.l0c_w_product = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.l0c_w = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.l0c_o = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()
        self.l0c_state = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)),
            depth=1,
        ).next_write()

    @jit
    def compute_u_pre_and_w(
        self,
        l1_v_beta,
        l1_k_beta,
        gm_w,
        gm_u,
        head,
        chunk,
        rows,
        save_qg,
    ):
        """Compute u_pre = inv @ v_beta first, then w = inv @ k_beta (-w to w_l1).

        Computing u_pre first matches Vector's publish order (l1_v_beta before
        l1_k_beta) so Cube starts immediately once v_beta lands in L1.
        """
        l0a_resident = self._load_resident_inv_to_l0a()
        self._patch_resident_inv_tail(l0a_resident)
        inv_l0a = from_tensor(
            l0a_resident, offset=0, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
        )
        mem_copy(self.l0b_half0, l1_v_beta)
        matmul(self.l0c_w, inv_l0a, self.l0b_half0, init=True)
        if save_qg != 0:
            gm_u_chunk = tile_slice(
                gm_u[0, head, None, None],
                (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                (chunk, 0),
            )
            mem_copy(
                staged._valid_rows_view(gm_u_chunk, rows, SUPPORTED_HEAD_DIM),
                self.l0c_w[:rows, :SUPPORTED_HEAD_DIM],
                options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )
        mem_copy(self.l0b_half1, l1_k_beta)
        matmul(self.l0c_w_product, inv_l0a, self.l0b_half1, init=True)
        # Keep public saved w positive; publish -w to L1 for u_pre + (-w) @ h.
        mem_copy(
            self.w_l1,
            self.l0c_w_product.convert(dtype=dtypes.bfloat16, scale=-1.0),
        )
        if save_qg != 0:
            gm_w_chunk = tile_slice(
                gm_w[0, head, None, None],
                (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                (chunk, 0),
            )
            mem_copy(
                staged._valid_rows_view(gm_w_chunk, rows, SUPPORTED_HEAD_DIM),
                self.l0c_w_product[:rows, :SUPPORTED_HEAD_DIM],
                options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )

    @jit
    def compute_scores_from_l1(
        self, l1_score_0, l1_score_1, ub_kkt, ub_mqk, shared_references: bool
    ):
        """Compute KKT and QKT from two-half L1 score handoffs (44 KB + 28 KB).

        Consumes l1_score_0 (cb=0,1) immediately to run rb=0,1 (6 MMs) while
        Vector packs l1_score_1 (cb=2,3). In shared-reference mode, emits ub_kkt
        7 QKT MMs early with cached L0B tiles; in per-block mode, emits ub_kkt
        4 QKT MMs early using double-buffered per_d_l0b_db(depth=2).
        """
        blk = staged.NEUMANN_BLOCK_SIZE
        d = SUPPORTED_HEAD_DIM
        h0 = l1_score_0.next_read()
        if const_expr(shared_references):
            for slot in range_constexpr(4):
                mem_copy(
                    self.l0b_score_cache[slot],
                    tile_slice(h0, (blk, d), (4 + slot, 0)),
                )
            # rb = 0, 1 run immediately while Vector packs Half 1 (cb = 2, 3).
            for rb in range_constexpr(2):
                mem_copy(
                    self.per_d_left_k_l0a,
                    tile_slice(h0, (blk, d), (2 * rb, 0)),
                )
                mem_copy(
                    self.per_d_left_q_l0a,
                    tile_slice(h0, (blk, d), (2 * rb + 1, 0)),
                )
                for cb in range_constexpr(rb + 1):
                    self.mm_per_d_kkt(rb, cb, self.l0b_score_cache[cb])
                    self.mm_per_d_mqk(rb, cb, self.l0b_score_cache[cb])

            h1 = l1_score_1.next_read()
            mem_copy(self.l0b_score_cache[4], tile_slice(h1, (blk, d), (4, 0)))
            mem_copy(self.l0b_score_cache[5], tile_slice(h1, (blk, d), (5, 0)))
            left_slots = (self.per_d_left_k_l0a, self.per_d_left_q_l0a)
            for kind in range_constexpr(2):
                dest = self.raw_l0c_main if kind == 0 else self.raw_l0c_aux
                mem_copy(left_slots[0], tile_slice(h1, (blk, d), (kind, 0)))
                mem_copy(left_slots[1], tile_slice(h1, (blk, d), (2 + kind, 0)))
                for rb_rel in range_constexpr(2):
                    rb = 2 + rb_rel
                    left = left_slots[rb_rel]
                    for cb in range_constexpr(rb + 1):
                        matmul(
                            self._per_d_l0c_tile(dest, rb, cb),
                            left,
                            self.l0b_score_cache[2 + cb],
                            init=True,
                        )
                if const_expr(kind == 0):
                    self.finish_per_d_kkt(ub_kkt)
                else:
                    self.finish_per_d_mqk(ub_mqk)
        else:
            # rb = 0, 1 run immediately on Half 0 while Vector packs Half 1.
            for rb in range_constexpr(2):
                mem_copy(
                    self.per_d_left_k_l0a,
                    tile_slice(h0, (blk, d), (2 * rb, 0)),
                )
                mem_copy(
                    self.per_d_left_q_l0a,
                    tile_slice(h0, (blk, d), (2 * rb + 1, 0)),
                )
                r_base = 4 if rb == 0 else 5
                for cb in range_constexpr(rb + 1):
                    right = self.per_d_l0b_db.next_write()
                    mem_copy(right, tile_slice(h0, (blk, d), (r_base + cb, 0)))
                    self.mm_per_d_kkt(rb, cb, right)
                    self.mm_per_d_mqk(rb, cb, right)

            h1 = l1_score_1.next_read()
            # rb = 2: r(2,0)=h0[7], r(2,1)=h0[8], r(2,2)=h1[4].
            mem_copy(self.per_d_left_k_l0a, tile_slice(h1, (blk, d), (0, 0)))
            mem_copy(self.per_d_left_q_l0a, tile_slice(h1, (blk, d), (1, 0)))
            for cb in range_constexpr(3):
                right = self.per_d_l0b_db.next_write()
                if const_expr(cb < 2):
                    mem_copy(right, tile_slice(h0, (blk, d), (7 + cb, 0)))
                else:
                    mem_copy(right, tile_slice(h1, (blk, d), (4, 0)))
                self.mm_per_d_kkt(2, cb, right)
                self.mm_per_d_mqk(2, cb, right)

            # rb = 3: KKT-first via double-buffered per_d_l0b_db(depth=2) to emit
            # ub_kkt 4 QKT MMs early without single-buffer L0B aliasing stalls.
            mem_copy(self.per_d_left_k_l0a, tile_slice(h1, (blk, d), (2, 0)))
            mem_copy(self.per_d_left_q_l0a, tile_slice(h1, (blk, d), (3, 0)))
            for cb in range_constexpr(4):
                right = self.per_d_l0b_db.next_write()
                if const_expr(cb < 2):
                    mem_copy(right, tile_slice(h0, (blk, d), (9 + cb, 0)))
                else:
                    mem_copy(right, tile_slice(h1, (blk, d), (5 + cb - 2, 0)))
                self.mm_per_d_kkt(3, cb, right)
            self.finish_per_d_kkt(ub_kkt)
            for cb in range_constexpr(4):
                right = self.per_d_l0b_db.next_write()
                if const_expr(cb < 2):
                    mem_copy(right, tile_slice(h0, (blk, d), (9 + cb, 0)))
                else:
                    mem_copy(right, tile_slice(h1, (blk, d), (5 + cb - 2, 0)))
                self.mm_per_d_mqk(3, cb, right)
            self.finish_per_d_mqk(ub_mqk)

    @jit
    def compute_w_state_and_q_state(
        self,
        state_l1,
        l1_q_decayed,
        gm_v_new,
        head,
        chunk,
        rows,
        save_qg,
    ):
        """Accumulate v_new = u_pre + (-w) @ h in-place (VALUE_FORM=0) and q @ h.

        Load state_slot into L0B once and reuse it across both (-w)@h and q@h.
        """
        state_slot = state_l1.next_read()
        mem_copy(self.l0b_state, state_slot)
        w_l0a = self.l0a_db.next_write()
        mem_copy(w_l0a, self.w_l1)
        matmul(self.l0c_w, w_l0a, self.l0b_state, init=False)
        q_l0a = self.l0a_db.next_write()
        mem_copy(q_l0a, l1_q_decayed)
        matmul(self.l0c_o, q_l0a, self.l0b_state, init=True)
        mem_copy(self.u_l1, self.l0c_w)
        if save_qg != 0:
            gm_v_new_chunk = tile_slice(
                gm_v_new[0, head, None, None],
                (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
                (chunk, 0),
            )
            mem_copy(
                staged._valid_rows_view(gm_v_new_chunk, rows, SUPPORTED_HEAD_DIM),
                self.l0c_w[:rows, :SUPPORTED_HEAD_DIM],
                options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )

    @jit
    def compute_state_delta_and_output(
        self,
        l1_k_restored,
        mqk_l1,
        tmp_delta_ub,
        gm_o_chunk,
        rows,
    ):
        """Compute state_delta = v_new^T @ k_restored (emit early) and O += mqk @ v_new."""
        u_tile = from_tensor(
            self.u_l1, offset=0, layout=make_layout((CHUNK_SIZE, SUPPORTED_HEAD_DIM))
        )
        u_l0a = from_tensor(
            self.l0a_db.next_write(),
            offset=0,
            data_format="nz",
            layout=make_layout((SUPPORTED_HEAD_DIM, CHUNK_SIZE)),
        ).permute(1, 0)
        mem_copy(u_l0a, u_tile)
        mem_copy(self.l0b_half0, l1_k_restored)
        staged._matmul_transposed_a(self.l0c_state, u_l0a, self.l0b_half0, init=True)
        # Publish state_delta to Vector before mqk@v_new so state decay/update
        # overlaps with the final output matmul and GM store.
        mem_copy(tmp_delta_ub, self.l0c_state)

        mqk_l0a = from_tensor(
            self.l0a_db.next_write(),
            offset=0,
            layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
        )
        mem_copy(mqk_l0a, mqk_l1)
        mem_copy(self.l0b_half1, u_tile)
        matmul(self.l0c_o, mqk_l0a, self.l0b_half1, init=False)
        mem_copy(
            gm_o_chunk,
            self.l0c_o[0:CHUNK_SIZE, 0:SUPPORTED_HEAD_DIM][:rows, :SUPPORTED_HEAD_DIM],
            options=copy_options(l2_cache_ctl=staged._L2_CACHE_DISABLE),
        )


class PersistentVector(staged.StageOneVector):
    """On-chip fused A6 Vector unit: resident FP32 state + two-half L1 score handoff.

    UB budget (exact): ~351.8 KB <= 376 KB (24.2 KB headroom; ub_score_0/1 overlay
    contiguous ub_staging = state_nz + ub_nz + ub_nz_alt + ub_nz_third).
    Cross-core RingBuffers owned here + cube.neumann_power_handoff_l1
    (each cross-core RingBuffer consumes `depth` automatic sync_ids on A6):
      l1_score_0(1) + l1_score_1(1) + l1_per_d(1) + ub_kkt(1) + ub_mqk(1)
      + neumann_power_handoff_l1(1) + l1_k_beta(1) + l1_v_beta(1)
      + l1_q_decayed(1) + l1_k_restored(1) + mqk_l1(1) + state_l1(1)
      + tmp_delta(1) = 13 automatic sync_ids (+ 2 manual stage barriers = 15 / 16).
    """

    def __init__(self, *, scale_value):
        self.scale_value = scale_value
        d = SUPPORTED_HEAD_DIM

        # Persistent FP32 state & Cube->Vec state_delta (128 KB UB).
        self.ub_state_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((d, d)))
        self.tmp_delta = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((d, d)), depth=1
        ).next_write()

        # Core Q/K/Gate/Score UB buffers (128 KB UB).
        self.ub_q = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, d)))
        self.ub_k = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, d)))
        self.ub_cs = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, d)))
        self.ub_kkt = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.ub_mqk = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        # ub_cast (16 KB) is shared across disjoint phases: gate input ->
        # per_d/safe diagonal scratch (4 x 4 KB) -> mqk/kg/gm_h half-0.
        self.ub_cast = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, d)))
        self.ub_g_raw = self.ub_cast
        self.ub_per_d_nd = from_tensor(
            self.ub_cast,
            offset=0,
            layout=make_layout((staged.NEUMANN_BLOCK_SIZE, d)),
        )
        self.ub_safe_left_k = from_tensor(
            self.ub_cast,
            offset=_PER_D_TILE_BYTES,
            layout=make_layout((staged.NEUMANN_BLOCK_SIZE, d)),
        )
        self.ub_safe_left_q = from_tensor(
            self.ub_cast,
            offset=2 * _PER_D_TILE_BYTES,
            layout=make_layout((staged.NEUMANN_BLOCK_SIZE, d)),
        )
        self.ub_safe_right_k = from_tensor(
            self.ub_cast,
            offset=3 * _PER_D_TILE_BYTES,
            layout=make_layout((staged.NEUMANN_BLOCK_SIZE, d)),
        )
        self.ub_mqk_bf16 = from_tensor(
            self.ub_cast,
            offset=0,
            layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
        )
        # ub_scratch (16 KB) holds prefetched V -> v_beta, then qg during recurrent pass.
        self.ub_scratch = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, d))
        )

        # Single contiguous 81.0 KB UB staging pool (zero extra UB vs 4 separate
        # buffers): hosts non-overlapping state_nz + ub_nz + ub_nz_alt + ub_nz_third
        # during recurrence/state phases (with ub_nz_v aliasing idle state_nz for
        # zero-stall v_beta MTE3), overlaid by non-overlapping ub_score_0 (44.2 KB)
        # + ub_score_1 (28.2 KB) during two-half score packing.
        self.ub_staging = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((_UB_STAGING_ROWS, d)),
            depth=1,
        ).next_write()
        self.state_nz = from_tensor(
            self.ub_staging,
            offset=0,
            layout=make_layout((d, d)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((d, d)),
        )
        self.ub_nz_v = from_tensor(
            self.ub_staging,
            offset=0,
            layout=make_layout((CHUNK_SIZE, d)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((CHUNK_SIZE, d)),
        )
        self.ub_nz = from_tensor(
            self.ub_staging,
            offset=_STATE_NZ_BYTES,
            layout=make_layout((CHUNK_SIZE, d)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((CHUNK_SIZE, d)),
        )
        self.ub_nz_alt = from_tensor(
            self.ub_staging,
            offset=_STATE_NZ_BYTES + _CHUNK_NZ_BYTES,
            layout=make_layout((CHUNK_SIZE, d)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((CHUNK_SIZE, d)),
        )
        self.ub_nz_third = from_tensor(
            self.ub_staging,
            offset=_STATE_NZ_BYTES + 2 * _CHUNK_NZ_BYTES,
            layout=make_layout((CHUNK_SIZE, d)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((CHUNK_SIZE, d)),
        )
        self.ub_score_0 = from_tensor(
            self.ub_staging,
            offset=0,
            layout=make_layout((_SCORE_ROWS_0, d)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((_SCORE_ROWS_0, d)),
        )
        self.ub_score_1 = from_tensor(
            self.ub_staging,
            offset=_SCORE_0_NZ_BYTES,
            layout=make_layout((_SCORE_ROWS_1, d)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((_SCORE_ROWS_1, d)),
        )
        # First 4 N1 planes of ub_nz have the exact padded NZ layout of (64, 64).
        self.ub_mqk_nz = from_tensor(
            self.ub_nz,
            offset=0,
            layout=make_layout((CHUNK_SIZE, CHUNK_SIZE)),
            data_format="nz",
            physical_layout=staged._padded_nz_layout((CHUNK_SIZE, CHUNK_SIZE)),
        )
        # Async gm_h half-1 ND view and fallback ub_decay share ub_nz_third.
        self.ub_h_nd_alt = from_tensor(
            self.ub_nz_third,
            offset=0,
            layout=make_layout((CHUNK_SIZE, d)),
            data_format="nd",
        )
        self.ub_decay = from_tensor(
            self.ub_nz_third,
            offset=0,
            dtype=dtypes.float32,
            layout=make_layout((staged.NEUMANN_BLOCK_SIZE, d)),
            data_format="nd",
        )
        self.ub_kkt_nz = RingBuffer(
            MemLoc.UB,
            dtypes.float16,
            make_layout((CHUNK_SIZE, CHUNK_SIZE)),
            depth=1,
            data_format="nz",
            physical_layout=staged._padded_nz_layout((CHUNK_SIZE, CHUNK_SIZE)),
        ).next_write()
        self.ub_per_d_nz = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((staged.NEUMANN_BLOCK_SIZE, d)),
            depth=1,
            data_format="nz",
            physical_layout=staged._padded_nz_layout((staged.NEUMANN_BLOCK_SIZE, d)),
        ).next_write()

        # Small per-chunk/head scalar & row buffers (~2.5 KB UB).
        self.ub_q_partials = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, CHUNK_SIZE))
        )
        self.ub_k_partials = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, CHUNK_SIZE))
        )
        self.ub_mqk_diag = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, CHUNK_SIZE))
        )
        self.ub_dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, d)))
        self.ub_alpha = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1
        ).next_write()
        self.ub_beta_raw = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, 1)), depth=1
        ).next_write()
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((CHUNK_SIZE, 1)))
        self.ub_gamma = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, d)))
        self.ub_diag_guard = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, 8)))

        # Cross-core Vec->Cube L1 handoffs (180 KB L1; total L1 = 276 KB / 512 KB).
        # Two-half score handoffs (44 KB + 28 KB, depth=1 each -> 15 / 16 sync_ids)
        # let Cube start rb=0,1 immediately while Vector packs cb=2,3 without
        # re-reading ub_q/ub_k/ub_cs; l1_per_d stays for rare unsafe-diagonal fallback.
        self.l1_score_0 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_SCORE_ROWS_0, d)),
            depth=1,
        )
        self.l1_score_1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_SCORE_ROWS_1, d)),
            depth=1,
        )
        self.l1_per_d = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((staged.NEUMANN_BLOCK_SIZE, d)),
            depth=1,
        )
        self.l1_k_beta = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, d)), depth=1
        ).next_write()
        self.l1_v_beta = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, d)), depth=1
        ).next_write()
        self.l1_q_decayed = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, d)), depth=1
        ).next_write()
        self.l1_k_restored = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, d)), depth=1
        ).next_write()
        self.mqk_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((CHUNK_SIZE, CHUNK_SIZE)), depth=1
        ).next_write()
        self.state_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((d, d)), depth=1
        )

    @jit
    def load_head_gate_params(self, gm_A_log, gm_dt_bias, head, mode):
        """Load head-invariant A_log / dt_bias once per sequence/head task."""
        if mode != staged.GATE_MODE_PREPROCESSED:
            mem_copy(self.ub_alpha, tile_slice(gm_A_log, (1,), (head,)))
            if mode == staged.GATE_MODE_FUSED_WITH_DT_BIAS:
                mem_copy(
                    self.ub_dt_bias,
                    tile_slice(gm_dt_bias, (1, SUPPORTED_HEAD_DIM), (head, 0)),
                )
            vec_sync_notify(PIPE.MTE2, PIPE.V, staged.GATE_MTE2_TO_V_EVENT_ID)
            vec_sync_wait(PIPE.MTE2, PIPE.V, staged.GATE_MTE2_TO_V_EVENT_ID)

    @jit
    def load_gate_chunk(self, gm_g, head, chunk, rows, mode, bounded, lower_bound):
        """Load one chunk's gate values and compute prefix sum ub_cs in-place."""
        source = tile_slice(
            gm_g[0, head, None, None], (CHUNK_SIZE, SUPPORTED_HEAD_DIM), (chunk, 0)
        )
        if const_expr(staged._COMPILE_GATE_FP32):
            mem_copy(
                self.ub_cs[:rows, None],
                source[:rows, None],
                copy_options(l2_cache_ctl=staged._L2_CACHE_DISABLE),
            )
        else:
            mem_copy(
                self.ub_g_raw[:rows, None],
                source[:rows, None],
                copy_options(l2_cache_ctl=staged._L2_CACHE_DISABLE),
            )
        vec_sync_notify(PIPE.MTE2, PIPE.V, staged.GATE_MTE2_TO_V_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.V, staged.GATE_MTE2_TO_V_EVENT_ID)
        if mode == staged.GATE_MODE_PREPROCESSED:
            self._gate_values(rows, lower_bound, False, False, False)
        elif mode == staged.GATE_MODE_FUSED_WITH_DT_BIAS:
            if bounded != 0:
                self._gate_values(rows, lower_bound, True, True, True)
            else:
                self._gate_values(rows, lower_bound, True, True, False)
        elif bounded != 0:
            self._gate_values(rows, lower_bound, True, False, True)
        else:
            self._gate_values(rows, lower_bound, True, False, False)

    @jit
    def finish_qk_prep(self, valid_rows, normalize):
        """Wait for Q/K MTE2, zero-pad tail rows, and compute L2-norm scales only.

        Deferring _apply_inverse lets bounded pack_score_operands fuse L2-norm
        multiplication with score packing in a single pass over ub_q/ub_k.
        """
        vec_sync_wait(PIPE.MTE2, PIPE.V, staged.MTE2_TO_V_EVENT_ID)
        if valid_rows < CHUNK_SIZE:
            self._fill_bf16(self.ub_q, valid_rows)
            self._fill_bf16(self.ub_k, valid_rows)
        if normalize != 0:
            self._reduce_and_inverse_qk()
        else:
            self._reduce_qk_dot_only()

    @jit
    def load_initial_state_and_publish_l1(
        self, gm_state_rows, gm_h_chunk0, save_intermediate_state
    ):
        """Load initial FP32 state, publish state_l1(0), and optionally write gm_h[0] in one cast pass."""
        d = SUPPORTED_HEAD_DIM
        for half in range_constexpr(2):
            mem_copy(
                tile_slice(self.ub_state_fp32, (d, staged.D_HALF), (0, half)),
                tile_slice(gm_state_rows, (d, staged.D_HALF), (0, half)),
                options=copy_options(l2_cache_ctl=1),
            )
        vec_sync_notify(PIPE.MTE2, PIPE.V, staged.MTE2_TO_V_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.V, staged.MTE2_TO_V_EVENT_ID)
        if save_intermediate_state != 0:
            self._cast_full_state_to_nz_and_nd(True)
            _vec_drain_v_to_mte3()
            mem_copy(self.state_l1.next_write(), self.state_nz)
            vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_2)
            mem_copy(
                tile_slice(gm_h_chunk0, (CHUNK_SIZE, d), (0, 0)),
                self.ub_cast,
                options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )
            mem_copy(
                tile_slice(gm_h_chunk0, (CHUNK_SIZE, d), (1, 0)),
                self.ub_h_nd_alt,
                options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )
            # Drain chunk-0 gm_h MTE3 once in prologue so ub_cast / ub_nz_third start clean.
            vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_1)
            vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_1)
        else:
            self._cast_full_state_to_nz_and_nd(False)
            _vec_drain_v_to_mte3()
            mem_copy(self.state_l1.next_write(), self.state_nz)
            vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_2)

    def store_final_state(self, gm_state_rows):
        _vec_drain_v_to_mte3()
        dst = tile_slice(
            gm_state_rows, (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM), (0, 0)
        )
        mem_copy(
            dst,
            self.ub_state_fp32,
            options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
        )

    @jit
    def _cast_full_state_to_nz_and_nd(self, write_nd: bool):
        """Cast the (128, 128) FP32 state once using 256B full-width narrowing to NZ (+ optional ND)."""
        d = SUPPORTED_HEAD_DIM
        s_n1, s_m1, s_m0, s_n0 = self.state_nz.physical_layout.stride
        m0 = s_m1 // s_m0
        n0 = s_m0 // s_n0
        block_stride = s_n1 // n0
        with vf(mode="simd"):
            full, _ = rr.update_mask(staged.VL, elem_bits=32)
            b16_full, _ = rr.update_mask(d, elem_bits=16)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                ve, vo = rr.vload_deinterleave(self.ub_state_fp32, row * d, width="b32")
                he = rr.vcast(
                    ve, dtypes.bfloat16, mask=full, reg_layout=rr.RegLayout.ZERO
                )
                ho = rr.vcast(
                    vo, dtypes.bfloat16, mask=full, reg_layout=rr.RegLayout.ONE
                )
                h_bf16 = rr.vbitwise_or(he, ho, mask=b16_full)
                rr.vstore_strided(
                    self.state_nz,
                    row // m0 * s_m1 + row % m0 * s_m0,
                    h_bf16,
                    b16_full,
                    block_stride=block_stride,
                    repeat_stride=0,
                )
                if const_expr(write_nd):
                    rr.vstore(self.ub_cast, row * d, h_bf16, b16_full)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                full_row = CHUNK_SIZE + row
                ve, vo = rr.vload_deinterleave(
                    self.ub_state_fp32, full_row * d, width="b32"
                )
                he = rr.vcast(
                    ve, dtypes.bfloat16, mask=full, reg_layout=rr.RegLayout.ZERO
                )
                ho = rr.vcast(
                    vo, dtypes.bfloat16, mask=full, reg_layout=rr.RegLayout.ONE
                )
                h_bf16 = rr.vbitwise_or(he, ho, mask=b16_full)
                rr.vstore_strided(
                    self.state_nz,
                    full_row // m0 * s_m1 + full_row % m0 * s_m0,
                    h_bf16,
                    b16_full,
                    block_stride=block_stride,
                    repeat_stride=0,
                )
                if const_expr(write_nd):
                    rr.vstore(self.ub_h_nd_alt, row * d, h_bf16, b16_full)

    @jit
    def _pack_score_half_vf(self, half: int, apply_norm: bool, shared_references: bool):
        """Pack one half of chunk score tiles into ub_score_0 (cb=0,1) or ub_score_1 (cb=2,3)."""
        d = SUPPORTED_HEAD_DIM
        blk = staged.NEUMANN_BLOCK_SIZE
        n0 = staged.NZ_TILE
        if const_expr(half == 0):
            ub_score = self.ub_score_0
        else:
            ub_score = self.ub_score_1
        s_n1, _, _, _ = ub_score.physical_layout.stride
        block_stride = s_n1 // n0
        with vf(mode="simd"):
            full32, _ = rr.update_mask(staged.VL, elem_bits=32)
            low_mask, _ = rr.update_mask(staged.VL, elem_bits=16)
            for col in range_constexpr(0, d, staged.VL):
                col_off = (col // n0) * s_n1
                if const_expr(shared_references):
                    ref_back = vload(self.ub_cs, 3 * blk * d + col)
                    if const_expr(half == 0):
                        ref_front = vload(self.ub_cs, blk * d + col)
                    else:
                        ref_front = ref_back
                else:
                    ref_2 = vload(self.ub_cs, 2 * blk * d + col)
                    ref_3 = vload(self.ub_cs, 3 * blk * d + col)
                    if const_expr(half == 0):
                        ref_0 = vload(self.ub_cs, 0 * blk * d + col)
                        ref_1 = vload(self.ub_cs, 1 * blk * d + col)
                    else:
                        ref_0 = ref_2
                        ref_1 = ref_3
                for cb_rel in range_constexpr(2):
                    cb = cb_rel if const_expr(half == 0) else (2 + cb_rel)
                    if const_expr(shared_references):
                        left_ref = ref_front
                    elif const_expr(cb_rel == 0):
                        left_ref = ref_0
                    else:
                        left_ref = ref_1
                    for row in dsl_range(0, blk, 1, unroll=2):
                        logical_row = cb * blk + row
                        offset = logical_row * d + col
                        q_val = vcast(
                            vload_unpack(
                                self.ub_q, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full32,
                        )
                        k_val = vcast(
                            vload_unpack(
                                self.ub_k, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full32,
                        )
                        if const_expr(apply_norm):
                            q_inv = vload_broadcast(self.ub_q_partials, logical_row)
                            k_inv = vload_broadcast(self.ub_k_partials, logical_row)
                            q_bf16 = vcast(
                                vmul(q_val, q_inv, mask=full32),
                                dtypes.bfloat16,
                                mask=full32,
                            )
                            k_bf16 = vcast(
                                vmul(k_val, k_inv, mask=full32),
                                dtypes.bfloat16,
                                mask=full32,
                            )
                            vstore_pack(
                                self.ub_q,
                                offset,
                                q_bf16,
                                full32,
                                pack_mode=PackMode.B32_TO_B16,
                            )
                            vstore_pack(
                                self.ub_k,
                                offset,
                                k_bf16,
                                full32,
                                pack_mode=PackMode.B32_TO_B16,
                            )
                            q_val = vcast(q_bf16, dtypes.float32, mask=full32)
                            k_val = vcast(k_bf16, dtypes.float32, mask=full32)
                        g_val = vload(self.ub_cs, offset)
                        ld = vexp_sub(g_val, left_ref, mask=full32)
                        rr.vstore_strided(
                            ub_score,
                            (2 * cb_rel * blk + row) * n0 + col_off,
                            staged.cast_and_pack_bf16(
                                vmul(k_val, ld, mask=full32), full32
                            ),
                            low_mask,
                            block_stride=block_stride,
                            repeat_stride=0,
                        )
                        rr.vstore_strided(
                            ub_score,
                            ((2 * cb_rel + 1) * blk + row) * n0 + col_off,
                            staged.cast_and_pack_bf16(
                                vmuls(
                                    vmul(q_val, ld, mask=full32),
                                    self.scale_value,
                                    mask=full32,
                                ),
                                full32,
                            ),
                            low_mask,
                            block_stride=block_stride,
                            repeat_stride=0,
                        )
                        if const_expr(shared_references):
                            if const_expr(half == 0):
                                for rg in range_constexpr(2):
                                    r_ref = ref_front if rg == 0 else ref_back
                                    rd = vexp_sub(r_ref, g_val, mask=full32)
                                    r_tile = 4 + rg * 2 + cb_rel
                                    rr.vstore_strided(
                                        ub_score,
                                        (r_tile * blk + row) * n0 + col_off,
                                        staged.cast_and_pack_bf16(
                                            vmul(k_val, rd, mask=full32), full32
                                        ),
                                        low_mask,
                                        block_stride=block_stride,
                                        repeat_stride=0,
                                    )
                            else:
                                rd = vexp_sub(ref_back, g_val, mask=full32)
                                r_tile = 4 + cb_rel
                                rr.vstore_strided(
                                    ub_score,
                                    (r_tile * blk + row) * n0 + col_off,
                                    staged.cast_and_pack_bf16(
                                        vmul(k_val, rd, mask=full32), full32
                                    ),
                                    low_mask,
                                    block_stride=block_stride,
                                    repeat_stride=0,
                                )
                        else:
                            if const_expr(half == 0):
                                for rb in range_constexpr(4):
                                    if const_expr(rb >= cb_rel):
                                        if const_expr(rb == 0):
                                            r_ref = ref_0
                                        elif const_expr(rb == 1):
                                            r_ref = ref_1
                                        elif const_expr(rb == 2):
                                            r_ref = ref_2
                                        else:
                                            r_ref = ref_3
                                        rd = vexp_sub(r_ref, g_val, mask=full32)
                                        r_tile = 4 if rb == 0 else (3 + 2 * rb + cb_rel)
                                        rr.vstore_strided(
                                            ub_score,
                                            (r_tile * blk + row) * n0 + col_off,
                                            staged.cast_and_pack_bf16(
                                                vmul(k_val, rd, mask=full32), full32
                                            ),
                                            low_mask,
                                            block_stride=block_stride,
                                            repeat_stride=0,
                                        )
                            else:
                                for rb_rel in range_constexpr(2):
                                    if const_expr(rb_rel >= cb_rel):
                                        r_ref = ref_2 if rb_rel == 0 else ref_3
                                        rd = vexp_sub(r_ref, g_val, mask=full32)
                                        r_tile = 4 if rb_rel == 0 else (5 + cb_rel)
                                        rr.vstore_strided(
                                            ub_score,
                                            (r_tile * blk + row) * n0 + col_off,
                                            staged.cast_and_pack_bf16(
                                                vmul(k_val, rd, mask=full32), full32
                                            ),
                                            low_mask,
                                            block_stride=block_stride,
                                            repeat_stride=0,
                                        )
            if const_expr(apply_norm):
                vmem_bar("vst_vld")

    @jit
    def pack_all_scores_to_l1(
        self,
        apply_norm: bool,
        shared_references: bool,
        q_norm,
        k_norm,
        q_rstd,
        k_rstd,
        head,
        qk_head,
        heads_per_key,
        chunk,
        rows,
        save_matrices,
    ):
        """Pack score tiles in two non-overlapping halves so Cube starts rb=0,1 early.

        ub_score_0 (0..45279) and ub_score_1 (45280..74175) are disjoint inside
        ub_staging, so Half 0's 44 KB MTE3 + Cube rb=0,1 overlap 100% with
        packing Half 1. Exits with 1 pending EVENT_0 covering both halves + norm.
        """
        self._pack_score_half_vf(0, apply_norm, shared_references)
        _vec_drain_v_to_mte3()
        mem_copy(self.l1_score_0.next_write(), self.ub_score_0)
        self._pack_score_half_vf(1, apply_norm, shared_references)
        _vec_drain_v_to_mte3()
        mem_copy(self.l1_score_1.next_write(), self.ub_score_1)
        if const_expr(apply_norm):
            if save_matrices != 0 and head % heads_per_key == 0:
                self.store_norm(q_norm, k_norm, q_rstd, k_rstd, qk_head, chunk, rows)
        vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)

    @jit
    def _publish_masked_mqk_vf(self, save_nd: bool):
        # Diagonal Mqk[i, i] = scale * <q_i, k_i> has exp(0) == 1 identically.
        # Replace the diagonal lane with the FP32 value precomputed in
        # finish_qk_prep before casting Mqk to BF16.
        dst_stride = self.ub_mqk_nz.physical_layout.stride[0]
        n0 = staged.NZ_TILE
        block_stride = dst_stride // n0
        with vf(mode="simd"):
            row_mask, _ = update_mask(staged.VL, elem_bits=32)
            low_mask, _ = update_mask(staged.VL, elem_bits=16)
            zero_reg = vdups(0.0, dtypes.float32, mask=row_mask)
            for row in dsl_range(0, CHUNK_SIZE, 1, unroll=4):
                off = row * CHUNK_SIZE
                keep, _ = update_mask(row + 1, elem_bits=32)
                strict, _ = update_mask(row, elem_bits=32)
                diag_mask = mask_xor(keep, strict, exec_mask=row_mask)
                diag = vload_broadcast(self.ub_mqk_diag, row)
                mqk = vselect_raw(vload(self.ub_mqk, off), zero_reg, cond_mask=keep)
                mqk = vselect_raw(diag, mqk, cond_mask=diag_mask)
                mqk_bf16 = staged.cast_and_pack_bf16(mqk, row_mask)
                rr.vstore_strided(
                    self.ub_mqk_nz,
                    row * n0,
                    mqk_bf16,
                    low_mask,
                    block_stride=block_stride,
                    repeat_stride=0,
                )
                if const_expr(save_nd):
                    vstore(self.ub_mqk_bf16, off, mqk_bf16, low_mask)

    @jit
    def publish_masked_mqk(self, gm_Aqk, head, chunk, rows, save_matrices):
        """Mask causal MQK directly into NZ ub_mqk_nz, publish to mqk_l1, and optionally stream to gm_Aqk."""
        if save_matrices != 0:
            self._publish_masked_mqk_vf(True)
        else:
            self._publish_masked_mqk_vf(False)
        _vec_drain_v_to_mte3()
        mem_copy(self.mqk_l1, self.ub_mqk_nz)
        if save_matrices != 0:
            dst = tile_slice(
                gm_Aqk[0, head, None, None], (CHUNK_SIZE, CHUNK_SIZE), (chunk, 0)
            )
            mem_copy(
                dst[:rows, None],
                self.ub_mqk_bf16[:rows, None],
                copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )

    @jit
    def _compute_recurrent_operands_fused(self, save_qg: bool):
        """Compute NZ k_beta, q_decayed, k_restored, ub_gamma and optional qg/kg in one VF.

        Reads ub_q, ub_k and ub_cs once per (col, row) slice using contiguous
        col=0/64 halves (vload_unpack + cast_and_pack_bf16), writing into
        ub_nz (k_beta), ub_nz_alt (q_decayed) and ub_nz_third (k_restored).
        """
        d = SUPPORTED_HEAD_DIM
        last_off = (CHUNK_SIZE - 1) * d
        n0 = staged.NZ_TILE
        kb_stride = self.ub_nz.physical_layout.stride[0]
        qd_stride = self.ub_nz_alt.physical_layout.stride[0]
        kr_stride = self.ub_nz_third.physical_layout.stride[0]
        kb_block_stride = kb_stride // n0
        qd_block_stride = qd_stride // n0
        kr_block_stride = kr_stride // n0
        with vf(mode="simd"):
            full32, _ = rr.update_mask(staged.VL, elem_bits=32)
            low_mask, _ = rr.update_mask(staged.VL, elem_bits=16)
            for col in range_constexpr(0, d, staged.VL):
                col_blocks = col // n0
                kb_col_off = col_blocks * kb_stride
                qd_col_off = col_blocks * qd_stride
                kr_col_off = col_blocks * kr_stride
                cs_last = vload(self.ub_cs, last_off + col)
                vstore(self.ub_gamma, col, vexp(cs_last, mask=full32), full32)
                for row in dsl_range(0, CHUNK_SIZE, 1, unroll=2):
                    offset = row * d + col
                    cs = vload(self.ub_cs, offset)
                    exp_cs = vexp(cs, mask=full32)
                    rest_scale = vexp_sub(cs_last, cs, mask=full32)

                    q_val = vcast(
                        vload_unpack(
                            self.ub_q, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full32,
                    )
                    qg = vmul(q_val, exp_cs, mask=full32)
                    if const_expr(save_qg):
                        # ub_scratch is dead after v_beta; stage qg there so ub_q stays
                        # read-only and next-chunk issue_qk starts without MTE3 drain.
                        vstore_pack(
                            self.ub_scratch,
                            offset,
                            vcast(qg, dtypes.bfloat16, mask=full32),
                            full32,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    rr.vstore_strided(
                        self.ub_nz_alt,
                        row * n0 + qd_col_off,
                        staged.cast_and_pack_bf16(
                            vmuls(qg, self.scale_value, mask=full32), full32
                        ),
                        low_mask,
                        block_stride=qd_block_stride,
                        repeat_stride=0,
                    )

                    k_val = vcast(
                        vload_unpack(
                            self.ub_k, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full32,
                    )
                    beta = vload_broadcast(self.ub_beta, row)
                    rr.vstore_strided(
                        self.ub_nz,
                        row * n0 + kb_col_off,
                        staged.cast_and_pack_bf16(
                            vmul(vmul(k_val, exp_cs, mask=full32), beta, mask=full32),
                            full32,
                        ),
                        low_mask,
                        block_stride=kb_block_stride,
                        repeat_stride=0,
                    )
                    kr_bf16 = vcast(
                        vmul(k_val, rest_scale, mask=full32),
                        dtypes.bfloat16,
                        mask=full32,
                    )
                    if const_expr(save_qg):
                        vstore_pack(
                            self.ub_cast,
                            offset,
                            kr_bf16,
                            full32,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    kr_pack = vreinterpret(
                        vpack(
                            vreinterpret_lanes(kr_bf16, dtypes.uint32), dtypes.uint16
                        ),
                        dtypes.bfloat16,
                    )
                    rr.vstore_strided(
                        self.ub_nz_third,
                        row * n0 + kr_col_off,
                        kr_pack,
                        low_mask,
                        block_stride=kr_block_stride,
                        repeat_stride=0,
                    )
            vmem_bar("vst_vld")

    @jit
    def issue_v(self, gm_V, head, chunk, rows):
        """Asynchronously prefetch V[chunk] into ub_scratch ahead of Stage B."""
        d = SUPPORTED_HEAD_DIM
        v_tile = staged._valid_rows_view(
            tile_slice(gm_V[0, head, None, None], (CHUNK_SIZE, d), (chunk, 0)),
            rows,
            d,
        )
        mem_copy(
            self.ub_scratch[:rows, None],
            v_tile,
            copy_options(l2_cache_ctl=staged._L2_CACHE_DISABLE),
        )
        vec_sync_notify(PIPE.MTE2, PIPE.V, staged.MTE2_TO_V_V_STAGING_EVENT_ID)

    @jit
    def publish_recurrent_operands(self, gm_qg, gm_kg, head, chunk, rows, save_qg):
        """Publish v_beta via idle ub_nz_v (zero MTE3 stall), then fused k_beta/q_decayed/k_restored."""
        d = SUPPORTED_HEAD_DIM
        n0 = staged.NZ_TILE
        vb_stride = self.ub_nz_v.physical_layout.stride[0]
        vb_block_stride = vb_stride // n0
        # Mark completion of prior MTE3 transfers (mqk_l1 on ub_nz, gm_Aqk on
        # ub_cast) without stalling while v_beta runs on disjoint ub_nz_v (offset 0).
        vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)

        # 1) Consume prefetched V in ub_scratch -> v_beta directly into NZ ub_nz_v.
        vec_sync_wait(PIPE.MTE2, PIPE.V, staged.MTE2_TO_V_V_STAGING_EVENT_ID)
        if rows < CHUNK_SIZE:
            self._fill_bf16(self.ub_scratch, rows)
        with vf(mode="simd"):
            full32, _ = rr.update_mask(staged.VL, elem_bits=32)
            low_mask, _ = rr.update_mask(staged.VL, elem_bits=16)
            for col in range_constexpr(0, d, staged.VL):
                vb_col_off = (col // n0) * vb_stride
                for row in dsl_range(0, CHUNK_SIZE, 1, unroll=2):
                    offset = row * d + col
                    beta = vload_broadcast(self.ub_beta, row)
                    v_val = vcast(
                        vload_unpack(
                            self.ub_scratch, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full32,
                    )
                    rr.vstore_strided(
                        self.ub_nz_v,
                        row * n0 + vb_col_off,
                        staged.cast_and_pack_bf16(
                            vmul(v_val, beta, mask=full32), full32
                        ),
                        low_mask,
                        block_stride=vb_block_stride,
                        repeat_stride=0,
                    )
        _vec_drain_v_to_mte3()
        mem_copy(self.l1_v_beta, self.ub_nz_v)

        # 2) Drain mqk_l1 / gm_Aqk (already overlapped with v_beta VF), then run
        #    the fused recurrent VF on ub_nz / ub_nz_alt / ub_nz_third overlapped
        #    100% with the 16 KB l1_v_beta MTE3 transfer on disjoint ub_nz_v.
        vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)
        if save_qg != 0:
            self._compute_recurrent_operands_fused(True)
        else:
            self._compute_recurrent_operands_fused(False)
        _vec_drain_v_to_mte3()
        mem_copy(self.l1_k_beta, self.ub_nz)
        mem_copy(self.l1_q_decayed, self.ub_nz_alt)
        mem_copy(self.l1_k_restored, self.ub_nz_third)
        if save_qg != 0:
            qg_dst = tile_slice(gm_qg[0, head, None, None], (CHUNK_SIZE, d), (chunk, 0))
            mem_copy(
                qg_dst[:rows, None],
                self.ub_scratch[:rows, None],
                copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )
            kg_dst = tile_slice(gm_kg[0, head, None, None], (CHUNK_SIZE, d), (chunk, 0))
            mem_copy(
                kg_dst[:rows, None],
                self.ub_cast[:rows, None],
                copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )
        # Notify V (ub_nz_v/ub_nz*/ub_scratch/ub_cast) and MTE2 (ub_scratch/ub_cast).
        vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, _PERSISTENT_MTE3_TO_MTE2_EVENT_ID)

    @jit
    def scale_and_add_delta(self):
        """Update FP32 state in-place via vmadd (unroll=4)."""
        ub_state = self.ub_state_fp32
        delta = self.tmp_delta
        cols = SUPPORTED_HEAD_DIM
        vl = staged.VL
        with vf(mode="simd"):
            mask, _ = update_mask(vl, elem_bits=32)
            gamma_lo = vload(self.ub_gamma, 0)
            gamma_hi = vload(self.ub_gamma, vl)
            for row in dsl_range(0, cols, 1, unroll=4):
                base = row * cols
                state_lo = vload(ub_state, base)
                delta_lo = vload(delta, base)
                next_lo = vmadd(state_lo, gamma_lo, delta_lo, mask=mask)
                vstore(ub_state, base, next_lo, mask)
                state_hi = vload(ub_state, base + vl)
                delta_hi = vload(delta, base + vl)
                next_hi = vmadd(state_hi, gamma_hi, delta_hi, mask=mask)
                vstore(ub_state, base + vl, next_hi, mask)
            vmem_bar("vst_vld")

    @jit
    def publish_next_state(self, gm_h_next, save_intermediate_state):
        """Cast updated FP32 state once to state_l1(c+1) (+ optional async gm_h[c+1]).

        Caller updates ub_state_fp32 via scale_and_add_delta() and drains
        ub_staging MTE3 (EVENT_0) before entering.
        """
        d = SUPPORTED_HEAD_DIM
        if save_intermediate_state != 0:
            self._cast_full_state_to_nz_and_nd(True)
            _vec_drain_v_to_mte3()
            mem_copy(self.state_l1.next_write(), self.state_nz)
            vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_2)
            mem_copy(
                tile_slice(gm_h_next, (CHUNK_SIZE, d), (0, 0)),
                self.ub_cast,
                options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )
            mem_copy(
                tile_slice(gm_h_next, (CHUNK_SIZE, d), (1, 0)),
                self.ub_h_nd_alt,
                options=copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
            )
            vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_1)
        else:
            self._cast_full_state_to_nz_and_nd(False)
            _vec_drain_v_to_mte3()
            mem_copy(self.state_l1.next_write(), self.state_nz)
            vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_2)


@jit
def _prepare_chunk_frontend(
    vector,
    q,
    k,
    v,
    gate,
    beta,
    gate_cache,
    beta_act,
    diag_guard_gm,
    head,
    qk_head,
    heads_per_key,
    chunk,
    rows,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    use_beta_sigmoid_in_kernel,
    allow_neg_eigval,
    has_lower_bound,
    lower_bound,
    save_g_cumsum,
    save_matrices,
    drain_prev_recurrent_mte3: bool,
):
    """Load and preprocess one chunk's Q/K (partials only), gate, beta and async V.

    When gate has no lower bound, compute and emit diagonal safety right after
    load_gate_chunk so its GM store overlaps with beta and V prefetch.
    """
    vector.issue_qk(q, k, 0, qk_head, chunk, rows, heads_per_key)
    vector.finish_qk_prep(rows, use_qk_l2norm_in_kernel)

    # Drain previous chunk's gm_qg/gm_kg (ub_scratch/ub_cast) before MTE2 reuses them.
    if const_expr(drain_prev_recurrent_mte3 and not staged._COMPILE_GATE_FP32):
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, _PERSISTENT_MTE3_TO_MTE2_EVENT_ID)
    vector.load_gate_chunk(
        gate,
        head,
        chunk,
        rows,
        use_gate_in_kernel,
        has_lower_bound,
        lower_bound,
    )
    if save_g_cumsum != 0:
        _vec_drain_v_to_mte3()
        gate_tile = tile_slice(
            gate_cache[0, head, None, None],
            (CHUNK_SIZE, SUPPORTED_HEAD_DIM),
            (chunk, 0),
        )
        mem_copy(
            gate_tile[:rows, None],
            vector.ub_cs[:rows, None],
            copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
        )
    if use_gate_in_kernel == 0 or has_lower_bound == 0:
        vector.publish_diagonal_safety(diag_guard_gm, use_gate_in_kernel)

    vector.issue_beta(beta, 0, head, chunk, rows)
    vector.activate_beta(rows, use_beta_sigmoid_in_kernel, allow_neg_eigval)
    if save_matrices != 0 and use_beta_sigmoid_in_kernel != 0:
        _vec_drain_v_to_mte3()
        beta_tile = tile_slice(
            beta_act[0, head, None, None], (CHUNK_SIZE, 1), (chunk, 0)
        )
        mem_copy(
            beta_tile[:rows, None],
            vector.ub_beta[:rows, None],
            copy_options(l2_cache_ctl=staged._SAVED_OUTPUT_L2_CACHE_CTL),
        )

    if const_expr(drain_prev_recurrent_mte3 and staged._COMPILE_GATE_FP32):
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, _PERSISTENT_MTE3_TO_MTE2_EVENT_ID)
    vector.issue_v(v, head, chunk, rows)


@jit
def _run_score_stage(
    cube,
    vector,
    gm_qk_exchange_i32,
    q_norm,
    k_norm,
    q_rstd,
    k_rstd,
    block,
    head,
    qk_head,
    heads_per_key,
    chunk,
    rows,
    scale_value,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    allow_neg_eigval,
    has_lower_bound,
    save_matrices,
):
    """Run one chunk's score stage (two-half l1_score_0/1 fast path or safe-diagonal fallback).

    Both bounded chunks and unbounded chunks whose 4 diagonal blocks pass safety
    reuse pack_all_scores_to_l1 + compute_scores_from_l1.
    Caller drains ub_staging MTE3 (EVENT_0 and EVENT_2) beforehand; exits with
    exactly one pending EVENT_0 notify (covering score UB->L1 and optional store_norm).
    """
    bounded_fast = use_gate_in_kernel != 0 and has_lower_bound != 0
    if bounded_fast:
        # Bounded fast path: fuse L2Norm + single-pass bulk score packing (and
        # shared-reference 10->6 right reduction for bounded inference).
        use_shared_refs = (
            save_matrices == 0
            and use_gate_in_kernel == staged.GATE_MODE_FUSED_WITH_DT_BIAS
            and allow_neg_eigval == 0
            and use_qk_l2norm_in_kernel != 0
            and scale_value >= -0.125
            and scale_value <= 0.125
        )
        if use_shared_refs:
            vector.pack_all_scores_to_l1(
                True,
                True,
                q_norm,
                k_norm,
                q_rstd,
                k_rstd,
                head,
                qk_head,
                heads_per_key,
                chunk,
                rows,
                save_matrices,
            )
            cube.compute_scores_from_l1(
                vector.l1_score_0, vector.l1_score_1, vector.ub_kkt, vector.ub_mqk, True
            )
        else:
            if use_qk_l2norm_in_kernel != 0:
                vector.pack_all_scores_to_l1(
                    True,
                    False,
                    q_norm,
                    k_norm,
                    q_rstd,
                    k_rstd,
                    head,
                    qk_head,
                    heads_per_key,
                    chunk,
                    rows,
                    save_matrices,
                )
            else:
                vector.pack_all_scores_to_l1(
                    False,
                    False,
                    q_norm,
                    k_norm,
                    q_rstd,
                    k_rstd,
                    head,
                    qk_head,
                    heads_per_key,
                    chunk,
                    rows,
                    save_matrices,
                )
            cube.compute_scores_from_l1(
                vector.l1_score_0,
                vector.l1_score_1,
                vector.ub_kkt,
                vector.ub_mqk,
                False,
            )
    else:
        # Unbounded path: diagonal safety was already published in
        # _prepare_chunk_frontend; synchronize flags and reuse pack_all_scores_to_l1
        # + compute_scores_from_l1 whenever all 4 diagonal blocks are safe.
        vec_sync_all()
        data_barrier(scope="gm")
        vec_sync_intra_wait(PIPE.V, staged.STAGE_READY_SYNC_ID)
        vec_sync_intra_arrive(PIPE.V, staged.STAGE_READY_SYNC_ID)
        cube_sync_intra_wait(PIPE.FIXPIPE, staged.STAGE_READY_SYNC_ID)
        cube_sync_intra_arrive(PIPE.FIXPIPE, staged.STAGE_READY_SYNC_ID)
        cube_sync_all()
        data_barrier(scope="gm")
        diag_unsafe_0 = scalar_ops.load_bypass(gm_qk_exchange_i32.ptr((block, 1, 0, 0)))
        diag_unsafe_1 = scalar_ops.load_bypass(gm_qk_exchange_i32.ptr((block, 1, 0, 1)))
        diag_unsafe_2 = scalar_ops.load_bypass(gm_qk_exchange_i32.ptr((block, 1, 0, 2)))
        diag_unsafe_3 = scalar_ops.load_bypass(gm_qk_exchange_i32.ptr((block, 1, 0, 3)))
        cube_sync_all()
        cube_sync_intra_wait(PIPE.FIXPIPE, staged.STAGE_RELEASE_SYNC_ID)
        cube_sync_intra_arrive(PIPE.FIXPIPE, staged.STAGE_RELEASE_SYNC_ID)
        vec_sync_intra_wait(PIPE.V, staged.STAGE_RELEASE_SYNC_ID)
        vec_sync_intra_arrive(PIPE.V, staged.STAGE_RELEASE_SYNC_ID)
        vec_sync_all()
        diag_unsafe_any = diag_unsafe_0 + diag_unsafe_1 + diag_unsafe_2 + diag_unsafe_3
        if diag_unsafe_any == 0:
            if use_qk_l2norm_in_kernel != 0:
                vector.pack_all_scores_to_l1(
                    True,
                    False,
                    q_norm,
                    k_norm,
                    q_rstd,
                    k_rstd,
                    head,
                    qk_head,
                    heads_per_key,
                    chunk,
                    rows,
                    save_matrices,
                )
            else:
                vector.pack_all_scores_to_l1(
                    False,
                    False,
                    q_norm,
                    k_norm,
                    q_rstd,
                    k_rstd,
                    head,
                    qk_head,
                    heads_per_key,
                    chunk,
                    rows,
                    save_matrices,
                )
            cube.compute_scores_from_l1(
                vector.l1_score_0,
                vector.l1_score_1,
                vector.ub_kkt,
                vector.ub_mqk,
                False,
            )
        else:
            if use_qk_l2norm_in_kernel != 0:
                vector._apply_inverse()
                if save_matrices != 0 and head % heads_per_key == 0:
                    _vec_drain_v_to_mte3()
                    vector.store_norm(
                        q_norm, k_norm, q_rstd, k_rstd, qk_head, chunk, rows
                    )
            for row_block in range_constexpr(4):
                vector.build_left_k(row_block)
                cube.load_per_d_left_k(vector.l1_per_d)
                vector.build_left_q(row_block)
                cube.load_per_d_left_q(vector.l1_per_d)
                for col_block in range_constexpr(row_block):
                    vector.build_right_k(row_block, col_block)
                    right = cube.load_per_d_right_k(vector.l1_per_d)
                    cube.mm_per_d_kkt(row_block, col_block, right)
                    cube.mm_per_d_mqk(row_block, col_block, right)
                if const_expr(row_block == 0):
                    diag_unsafe = diag_unsafe_0
                elif const_expr(row_block == 1):
                    diag_unsafe = diag_unsafe_1
                elif const_expr(row_block == 2):
                    diag_unsafe = diag_unsafe_2
                else:
                    diag_unsafe = diag_unsafe_3
                if diag_unsafe == 0:
                    vector.build_right_k(row_block, row_block)
                    right = cube.load_per_d_right_k(vector.l1_per_d)
                    cube.mm_per_d_kkt(row_block, row_block, right)
                    cube.mm_per_d_mqk(row_block, row_block, right)
                else:
                    cube.mm_safe_diagonal_tile(
                        vector, vector.ub_k, vector.ub_q, vector.ub_cs, row_block
                    )
            vec_sync_notify(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)
            cube.finish_per_d_kkt(vector.ub_kkt)
            cube.finish_per_d_mqk(vector.ub_mqk)


@jit
def run_persistent_flash_kda_fwd_arch92(
    gm_K: Tensor,
    gm_V: Tensor,
    gm_Q: Tensor,
    gm_beta: Tensor,
    gm_g: Tensor,
    gm_qk_exchange: Tensor,
    gm_A_log: Tensor,
    gm_dt_bias: Tensor,
    gm_kg: Tensor,
    gm_gamma: Tensor,
    gm_q_decayed: Tensor,
    gm_u: Tensor,
    gm_saved_w: Tensor,
    gm_qg: Tensor,
    gm_g_cumsum: Tensor,
    gm_v_new: Tensor,
    gm_h: Tensor,
    gm_O: Tensor,
    gm_state_in: Tensor,
    gm_state_out: Tensor,
    gm_identity16: Tensor,
    gm_q_norm: Tensor,
    gm_k_norm: Tensor,
    gm_q_rstd: Tensor,
    gm_k_rstd: Tensor,
    gm_beta_activated: Tensor,
    gm_Aqk: Tensor,
    gm_Akk: Tensor,
    gm_metadata: Tensor,
    scale_value: float,
    lower_bound: float,
    use_qk_l2norm_in_kernel: int,
    use_gate_in_kernel: int,
    use_beta_sigmoid_in_kernel: int,
    allow_neg_eigval: int,
    has_lower_bound: int,
    state_is_compact: int,
    save_qg: int,
    save_g_cumsum: int,
    save_intermediate_state: int,
    save_matrices: int,
    save_final_state: int,
):
    """A6 on-chip fused persistent task chains (1 AIC : 1 AIV, DV=128).

    Keep the exact kernel ABI as the previous wrapper so arch92/flash_kda.py and
    AOT exports remain unchanged; gm_q_decayed and gm_gamma are unused on this
    path because all inter-stage handoffs stay resident in on-chip L1/L0C/UB.
    """
    block = get_block_idx()
    value_heads = gm_V.shape[1]
    heads_per_key = value_heads // gm_K.shape[1]

    cube = PersistentCube()
    vector = PersistentVector(scale_value=scale_value)
    identity = cube.prepare_packed64_identity_l1(gm_identity16)
    cube.zero_half_l1(cube.zero_l1)

    gm_qk_exchange_i32 = gm_qk_exchange.view(dtype=dtypes.int32)
    diag_guard_gm = tile_slice(gm_qk_exchange_i32[block, 1, None, None], (1, 8), (0, 0))

    staged._prime_stage_barriers()
    task = gm_metadata[HEADER_WORDS + block]
    while task != 0:
        batch = gm_metadata[task + CHUNK_TASK_BATCH]
        storage = gm_metadata[task + CHUNK_TASK_STORAGE_BATCH]
        start = gm_metadata[task + CHUNK_TASK_TOKEN_START]
        length = dtypes.int64(gm_metadata[task + CHUNK_TASK_LENGTH])
        head = gm_metadata[task + CHUNK_TASK_VALUE_HEAD]
        qk_head = head // heads_per_key
        stop = start + length
        chunks = (length + 63) // 64
        chunk_base = 0
        if state_is_compact != 0:
            chunk_base = start // 64 + batch
        state_batch_idx = (
            0 if state_is_compact != 0 and save_intermediate_state != 0 else batch
        )

        k = gm_K[storage, None, start:stop, None]
        v = gm_V[storage, None, start:stop, None]
        q = gm_Q[storage, None, start:stop, None]
        beta = gm_beta[storage, None, start:stop, None]
        gate = gm_g[storage, None, start:stop, None]
        kg = gm_kg[storage, None, start:stop, None]
        u = gm_u[storage, None, start:stop, None]
        w = gm_saved_w[storage, None, start:stop, None]
        qg = gm_qg[storage, None, start:stop, None]
        v_new = gm_v_new[storage, None, start:stop, None]
        out = gm_O[storage, None, start:stop, None]
        matrix_batch, matrix_start, matrix_stop = storage, start, stop
        if save_matrices == 0:
            matrix_batch, matrix_start, matrix_stop = 0, 0, 1
        mqk = gm_Aqk[
            matrix_batch : matrix_batch + 1, None, matrix_start:matrix_stop, None
        ]
        akk = gm_Akk[
            matrix_batch : matrix_batch + 1, None, matrix_start:matrix_stop, None
        ]
        q_norm = gm_q_norm[storage, None, start:stop, None]
        k_norm = gm_k_norm[storage, None, start:stop, None]
        q_rstd = gm_q_rstd[storage, None, start:stop, None]
        k_rstd = gm_k_rstd[storage, None, start:stop, None]
        beta_act = gm_beta_activated[storage, None, start:stop, None]
        gate_batch, gate_start, gate_stop = storage, start, stop
        if save_g_cumsum == 0:
            gate_batch, gate_start, gate_stop = 0, 0, 1
        gate_cache = gm_g_cumsum[
            gate_batch : gate_batch + 1, None, gate_start:gate_stop, None
        ]

        # Prologue (chunk 0): initialize resident FP32 state, publish state_l1(0)
        # (and optional gm_h[0] in one cast pass), prepare chunk 0 front-end, and
        # run chunk 0 score stage.
        init_state_chunk = chunk_base if save_intermediate_state != 0 else 0
        vector.load_initial_state_and_publish_l1(
            gm_state_in[batch, head, None, None],
            gm_h[state_batch_idx, head, init_state_chunk, None, None],
            save_intermediate_state,
        )
        vector.load_head_gate_params(gm_A_log, gm_dt_bias, head, use_gate_in_kernel)
        first_rows = CHUNK_SIZE
        if chunks == 1:
            first_rows = length
        _prepare_chunk_frontend(
            vector,
            q,
            k,
            v,
            gate,
            beta,
            gate_cache,
            beta_act,
            diag_guard_gm,
            head,
            qk_head,
            heads_per_key,
            0,
            first_rows,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            has_lower_bound,
            lower_bound,
            save_g_cumsum,
            save_matrices,
            False,
        )
        # Drain state_l1(0) <- state_nz (EVENT_2) before ub_score_0/1 reuse ub_staging.
        vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_2)
        _run_score_stage(
            cube,
            vector,
            gm_qk_exchange_i32,
            q_norm,
            k_norm,
            q_rstd,
            k_rstd,
            block,
            head,
            qk_head,
            heads_per_key,
            0,
            first_rows,
            scale_value,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            allow_neg_eigval,
            has_lower_bound,
            save_matrices,
        )

        # Cross-chunk software-pipelined steady-state loop:
        #   1) Vector publishes -T(c), mqk(c), v_beta/k_beta/q_decayed/k_restored(c).
        #   2) Cube runs Phase 1 for c (Neumann + u_pre/w + (-w)@h + q@h + delta + O),
        #      TRUE-OVERLAPPED with Vector preparing front-end(c+1) AND packing all
        #      18 score tiles of c+1 in two halves (ub_score_0 -> l1_score_0, then
        #      ub_score_1 -> l1_score_1) so Cube starts rb=0,1 early (0 stalls!).
        #   3) Vector consumes tmp_delta(c) overlapped with 28 KB l1_score_1 MTE3 and
        #      Cube compute_scores_from_l1(c+1), then casts/publishes state_l1(c+1)
        #      (+ optional async gm_h[c+1]) still overlapped with Cube scores(c+1).
        for chunk in range(chunks):
            rows = CHUNK_SIZE
            if chunk + 1 == chunks:
                rows = length - chunk * CHUNK_SIZE

            # Publish -T(c) first so Cube immediately starts the 13-matmul inverse.
            vector.apply_beta_and_publish_neumann(cube.neumann_power_handoff_l1)
            # Chunk 0 drains Prologue's ub_score_0/1 MTE3 (EVENT_0); chunks > 0
            # drain state_l1(c) <- state_nz (EVENT_2, already done before scores(c))
            # so ub_nz_v (offset 0) is free for zero-stall v_beta MTE3, plus optional
            # async gm_h[c] (EVENT_1) before reusing ub_cast / ub_nz_third.
            if chunk == 0:
                vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)
            else:
                vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_2)
                if save_intermediate_state != 0:
                    vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_1)
            vector.publish_masked_mqk(mqk, head, chunk, rows, save_matrices)
            vector.publish_recurrent_operands(qg, kg, head, chunk, rows, save_qg)

            # Cube Phase 1 for `chunk`: Neumann 64x64 inverse + on-chip recurrence.
            lower, identity_matrix, scratch = (
                cube.load_packed64_diagonal_inputs_from_l1_handoff(
                    cube.neumann_power_handoff_l1, identity
                )
            )
            square, inverse = cube.neumann_diag_power2_update(
                lower, identity_matrix, scratch
            )
            fourth, inverse = cube.neumann_diag_power4_update(square, inverse)
            inverse = cube.neumann_diag_power8_update(fourth, inverse)
            inverse = cube.compose_odd_even_lower16_to32_accum_full64(scratch, inverse)
            cube.compose_odd_even_lower32_to64_accum_full64(scratch, inverse)
            cube.store_inverse(akk, head, chunk, rows, save_matrices)

            cube.compute_u_pre_and_w(
                vector.l1_v_beta,
                vector.l1_k_beta,
                w,
                u,
                head,
                chunk,
                rows,
                save_qg,
            )
            cube.compute_w_state_and_q_state(
                vector.state_l1,
                vector.l1_q_decayed,
                v_new,
                head,
                chunk,
                rows,
                save_qg,
            )
            o_chunk = staged._o_head_chunk_tile(
                out, head, chunk, SUPPORTED_HEAD_DIM, 0, rows
            )
            cube.compute_state_delta_and_output(
                vector.l1_k_restored,
                vector.mqk_l1,
                vector.tmp_delta,
                o_chunk,
                rows,
            )

            if chunk + 1 < chunks:
                next_rows = CHUNK_SIZE
                if chunk + 2 == chunks:
                    next_rows = length - (chunk + 1) * CHUNK_SIZE
                _vec_drain_v_to_mte2()
                _prepare_chunk_frontend(
                    vector,
                    q,
                    k,
                    v,
                    gate,
                    beta,
                    gate_cache,
                    beta_act,
                    diag_guard_gm,
                    head,
                    qk_head,
                    heads_per_key,
                    chunk + 1,
                    next_rows,
                    use_qk_l2norm_in_kernel,
                    use_gate_in_kernel,
                    use_beta_sigmoid_in_kernel,
                    allow_neg_eigval,
                    has_lower_bound,
                    lower_bound,
                    save_g_cumsum,
                    save_matrices,
                    True,
                )
                # Drain chunk c's recurrent MTE3 (EVENT_0, covering ub_nz_v / ub_nz* /
                # gm_qg / gm_kg) before ub_score_0/1(c+1) writes ub_staging; both L1
                # score slots are free so Vector packs Half 0 -> Half 1 fully overlapped
                # with Cube Phase 1 of chunk c (and Cube starts rb=0,1 on Half 0 early).
                vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)
                _run_score_stage(
                    cube,
                    vector,
                    gm_qk_exchange_i32,
                    q_norm,
                    k_norm,
                    q_rstd,
                    k_rstd,
                    block,
                    head,
                    qk_head,
                    heads_per_key,
                    chunk + 1,
                    next_rows,
                    scale_value,
                    use_qk_l2norm_in_kernel,
                    use_gate_in_kernel,
                    allow_neg_eigval,
                    has_lower_bound,
                    save_matrices,
                )
                # Consume tmp_delta(c) overlapped with 28 KB l1_score_1(c+1) MTE3
                # and Cube compute_scores_from_l1(c+1), then drain EVENT_0 and emit
                # state_l1(c+1) (+ optional async gm_h[c+1]).
                vector.scale_and_add_delta()
                vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)
                next_state_chunk = (
                    chunk_base + chunk + 1 if save_intermediate_state != 0 else 0
                )
                vector.publish_next_state(
                    gm_h[state_batch_idx, head, next_state_chunk, None, None],
                    save_intermediate_state,
                )
            else:
                # Epilogue (last chunk): drain all outstanding MTE3 events before
                # applying final state update and optional final_state GM store.
                vec_sync_wait(PIPE.MTE3, PIPE.MTE2, _PERSISTENT_MTE3_TO_MTE2_EVENT_ID)
                vec_sync_wait(PIPE.MTE3, PIPE.V, _PERSISTENT_MTE3_TO_V_EVENT_0)
                vector.scale_and_add_delta()
                if save_final_state != 0:
                    vector.store_final_state(gm_state_out[batch, head, None, None])

        task = gm_metadata[task + CHUNK_TASK_NEXT]
        cube_sync_all()
        vec_sync_all()
    staged._drain_stage_barriers()


def persistent_flash_kda_fwd_arch92(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    metadata: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    *,
    scale: Optional[float] = SUPPORTED_HEAD_DIM ** (-0.5),
    output_final_state: bool = False,
    return_intermediate_states: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    lower_bound: Optional[float] = None,
    layout: str = "TND",
) -> Tuple[Optional[torch.Tensor], ...]:
    return fwd._flash_kda_fwd_arch92_impl(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
        internal_template=TEMPLATE_PERSISTENT,
    )


@export("persistent_flash_kda_fwd_arch92")
def export_persistent_flash_kda_fwd_arch92():
    """收集直接模板编译请求，不启动 Provider。"""
    try:
        for gate_fp32 in (False, True):
            fwd._get_compiled_kernel(TEMPLATE_PERSISTENT, gate_fp32=gate_fp32)
    finally:
        fwd.clear_caches()


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_flash_kda_fwd_arch92", "FRAGMENT")
_GRAPH_LIBRARY.define(
    "persistent_flash_kda_fwd_arch92(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
    "Tensor? metadata, Tensor? initial_state=None, Tensor? A_log=None, Tensor? dt_bias=None, "
    "Tensor? cu_seqlens=None, int[]? cu_seqlens_cpu=None, Tensor? seqused=None, *, "
    f"Scalar? scale={SUPPORTED_HEAD_DIM ** (-0.5)}, "
    "Scalar output_final_state=False, Scalar return_intermediate_states=False, "
    "Scalar use_qk_l2norm_in_kernel=True, Scalar use_gate_in_kernel=True, "
    "Scalar use_beta_sigmoid_in_kernel=True, Scalar allow_neg_eigval=False, "
    'Scalar disable_recompute=False, Scalar? lower_bound=None, str layout="TND") '
    "-> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, "
    "Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
)


@torch.library.impl(_GRAPH_LIBRARY, "persistent_flash_kda_fwd_arch92", "Meta")
def _persistent_flash_kda_fwd_arch92_meta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    metadata: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    *,
    scale: Optional[float] = SUPPORTED_HEAD_DIM ** (-0.5),
    output_final_state: bool = False,
    return_intermediate_states: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    lower_bound: Optional[float] = None,
    layout: str = "TND",
) -> Tuple[Optional[torch.Tensor], ...]:
    return fwd._flash_kda_fwd_arch92_meta(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
    )


@torch.library.impl(_GRAPH_LIBRARY, "persistent_flash_kda_fwd_arch92", "PrivateUse1")
def _persistent_flash_kda_fwd_arch92_privateuse1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    metadata: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    *,
    scale: Optional[float] = SUPPORTED_HEAD_DIM ** (-0.5),
    output_final_state: bool = False,
    return_intermediate_states: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    lower_bound: Optional[float] = None,
    layout: str = "TND",
) -> Tuple[Optional[torch.Tensor], ...]:
    return persistent_flash_kda_fwd_arch92(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
    )


persistent_flash_kda_fwd_arch92_op = (
    torch.ops.cannbotdsl_flash_kda_fwd_arch92.persistent_flash_kda_fwd_arch92
)


@torch._dynamo.substitute_in_graph(
    persistent_flash_kda_fwd_arch92, can_constant_fold_through=False
)
def _persistent_flash_kda_fwd_arch92_graph(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    metadata: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    *,
    scale: Optional[float] = SUPPORTED_HEAD_DIM ** (-0.5),
    output_final_state: bool = False,
    return_intermediate_states: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    lower_bound: Optional[float] = None,
    layout: str = "TND",
) -> Tuple[Optional[torch.Tensor], ...]:
    return persistent_flash_kda_fwd_arch92_op(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        lower_bound=lower_bound,
        layout=layout,
    )
