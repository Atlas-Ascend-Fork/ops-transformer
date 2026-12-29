# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDNGrad 公共状态递推层（persistent 与 staged 共用的 StageTwo 状态与 chunk 准备/收尾）。"""

from __future__ import annotations

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    RoundingMode,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
    onchip_rewind,
    range_constexpr,
)
from cannbotdsl.lang.control_flow import range as drange
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    vadds,
    varange,
    vcast,
    vdups,
    vexp,
    vgather,
    vload,
    vload_broadcast,
    vload_unpack,
    vlts,
    vmadd,
    vmem_bar,
    vmul,
    vmuls,
    vpack,
    vreinterpret,
    vreinterpret_lanes,
    vselect,
    vstore,
    vstore_pack,
    vstore_strided,
    vsub,
)
from cannbotdsl.ops.sync import (
    cube_sync_all,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from . import flash_gdn_grad as _flash_gdn_grad
    from . import flash_gdn_grad_metadata as _metadata
    from .flash_gdn_grad_check import CHUNK_SIZE
else:
    import flash_gdn_grad as _flash_gdn_grad
    import flash_gdn_grad_metadata as _metadata
    from flash_gdn_grad_check import CHUNK_SIZE


@jit
def _prepare_native_aqk(
    query,
    key,
    gamma,
    matrix,
    metadata,
    sequence_lengths,
    padded_layout,
    scale,
    reset_sync_id: Constexpr[bool] = True,
):
    """重算路径使用已写回的 g_cumsum 构建因果矩阵 Aqk。"""
    # Aqk 只保留含对角线的有效下三角，衰减和 scale 由 Vector 应用。
    part = get_subblock_id()
    q_l1 = Buffer(
        MemLoc.L1,
        dtypes.bfloat16,
        make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)),
    )
    k_l1 = Buffer(
        MemLoc.L1,
        dtypes.bfloat16,
        make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)),
    )
    left = _flash_gdn_grad._cube_ring(
        MemLoc.L0A,
        dtypes.bfloat16,
        make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)),
        depth=1,
    )
    right = _flash_gdn_grad._cube_ring(
        MemLoc.L0B,
        dtypes.bfloat16,
        make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)),
        depth=1,
    )
    product = _flash_gdn_grad._cube_ring(
        MemLoc.L0C,
        dtypes.float32,
        make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
        depth=1,
    )
    high = Buffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE)),
    )
    low = Buffer(
        MemLoc.UB,
        dtypes.bfloat16,
        make_layout((_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE)),
    )
    prefix = Buffer(
        MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.CHUNK_SIZE))
    )
    heads_per_key_head = gamma.shape[1] // query.shape[1]
    tasks = (
        metadata[_flash_gdn_grad.HEADER_BATCH]
        * metadata[_flash_gdn_grad.HEADER_VALUE_HEADS]
    )
    for task in range(get_block_idx(), tasks, get_block_num()):
        sequence, origin, _, chunks, length, head, _ = (
            _flash_gdn_grad._metadata._task_info(metadata, sequence_lengths, task)
        )
        batch = dtypes.int64(sequence)
        if not padded_layout:
            batch = dtypes.int64(0)
        q_source = query[batch, head // heads_per_key_head, None, None]
        k_source = key[batch, head // heads_per_key_head, None, None]
        g_source = gamma[batch, head, None, None]
        for chunk in range(chunks):
            live = min(
                _flash_gdn_grad.CHUNK_SIZE, length - chunk * _flash_gdn_grad.CHUNK_SIZE
            )
            row = chunk * _flash_gdn_grad.CHUNK_SIZE
            if not padded_layout:
                row = row + origin
            q_window = q_source[None, None, row : row + live, None]
            k_window = k_source[None, None, row : row + live, None]
            mem_copy(
                q_l1[:live, None],
                tile_slice(
                    q_window,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (0, 0),
                )[:live, None],
            )
            mem_copy(
                k_l1[:live, None],
                tile_slice(
                    k_window,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (0, 0),
                )[:live, None],
            )
            g_window = g_source[None, None, row : row + live, 0:1]
            g_column = tile_slice(g_window, (_flash_gdn_grad.CHUNK_SIZE, 1), (0, 0))[
                :live, None
            ]
            _flash_gdn_grad._load_zero_padded(prefix, g_column.permute((1, 0)))
            mem_copy(left.next_write(), q_l1)
            mem_copy(right.next_write(), k_l1)
            matmul(product.next_write(), left.next_read(), right.next_read(), init=True)
            mem_copy(
                high,
                from_tensor(
                    product.next_read(),
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
                    ),
                ).partition(dim=0),
            )
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                columns = vload(prefix, 0)
                for local_row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                    global_row = part * (_flash_gdn_grad.CHUNK_SIZE // 2) + local_row
                    causal, _ = update_mask(min(live, global_row + 1), elem_bits=32)
                    row_valid = vlts(
                        vdups(global_row, dtypes.int32, mask=full), live, mask=full
                    )
                    delta = vsub(
                        vload_broadcast(prefix, global_row), columns, mask=full
                    )
                    delta = vselect(delta, zero, cond_mask=causal)
                    delta = vselect(delta, zero, cond_mask=row_valid)
                    value = vmuls(
                        vmul(
                            vload(high, local_row * _flash_gdn_grad.CHUNK_SIZE),
                            vexp(delta, mask=full),
                            mask=full,
                        ),
                        scale,
                        mask=full,
                    )
                    value = vselect(value, zero, cond_mask=causal)
                    value = vselect(value, zero, cond_mask=row_valid)
                    vstore_pack(
                        low,
                        local_row * _flash_gdn_grad.CHUNK_SIZE,
                        vcast(
                            value, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                        ),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            local_rows = max(
                0,
                min(
                    _flash_gdn_grad.CHUNK_SIZE // 2,
                    live - part * (_flash_gdn_grad.CHUNK_SIZE // 2),
                ),
            )
            if local_rows > 0:
                destination = matrix[batch, head, None, None]
                start = row + part * (_flash_gdn_grad.CHUNK_SIZE // 2)
                window = destination[None, None, start : start + local_rows, None]
                mem_copy(
                    tile_slice(
                        window,
                        (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE),
                        (0, 0),
                    )[:local_rows, None],
                    low[:local_rows, None],
                )
            vec_sync_all()
    _flash_gdn_grad._sync_cube_vector_handoff(0, grid=True, reset_sync_id=reset_sync_id)


@jit
def _prepare_state_update(
    state_gradient, output_state_gradient, gate_last, live_rows, scale
):
    """更新 staged 与 persistent 共用的驻留状态梯度。"""
    # 先分别计算状态衰减项与 scale * QTerm，待 d_v_new 就绪后再合并。
    with vf(mode="simd"):
        mask = create_mask(pattern="all")
        for key in range_constexpr(0, _flash_gdn_grad.KEY_DIM, _flash_gdn_grad.D_HALF):
            decay = vexp(vload(gate_last, key), mask=mask)
            for value in drange(live_rows):
                offset = value * state_gradient.physical_layout.stride[0] + key
                state = vmul(vload(state_gradient, offset), decay, mask=mask)
                output = vmuls(vload(output_state_gradient, offset), scale, mask=mask)
                vstore(output_state_gradient, offset, output, mask)
                vstore(state_gradient, offset, state, mask)


class StageTwoPersistentState:
    """为当前逆序 chunk 更新一个 head 的 FP32 状态梯度。"""

    def __init__(self, scale, retain_state=False, state_cache=None):
        self.scale = scale
        self.state_cached = state_cache is not None
        value_shard_rows = _flash_gdn_grad.VALUE_DIM
        self.live_rows = _flash_gdn_grad.VALUE_DIM // 2
        self.cube_rows = max(_flash_gdn_grad.CUBE_TILE_ROWS, value_shard_rows)
        self.aiv_rows = self.cube_rows // 2
        # 状态按 value 分片，token 在前的 d_v_new 按 token 分片；两次矩阵乘在 Cube/FIXP 处转换归属，无需 VF 转置。
        self.value_rows = value_shard_rows
        # 状态更新阶段的首个 L1 槽。阶段 1 会在 rewind 后按同一布局接续读取。
        self.retained_dv_low = (
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((_flash_gdn_grad.CHUNK_SIZE, value_shard_rows)),
                depth=1,
            ).next_write()
            if retain_state
            else None
        )
        resources = StageTwoMatmulResources(value_shard_rows, retain_state=retain_state)
        self.retained_state_high = (
            resources.operand_l1.next_write() if retain_state else None
        )
        if retain_state:
            resources.operand_l1 = _flash_gdn_grad._FixedScratchSlot(
                self.retained_state_high
            )
        self.d_v_new_state_matmul = StageTwoPipelineMatmul(
            value_shard_rows, True, resources
        )
        self.d_v_new_state_matmul.unroll_cast = True
        self.d_state_value_matmul = StageTwoPipelineMatmul(
            value_shard_rows, False, resources
        )
        if state_cache is not None:
            fp32_storage = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((self.aiv_rows + 1, _flash_gdn_grad.KEY_DIM)),
                depth=1,
            ).next_write()
            self.state_gradient = state_cache
            self.output_state_gradient = fp32_storage[: self.aiv_rows, None]
            self.gate_last = fp32_storage[self.aiv_rows : self.aiv_rows + 1, None]
        else:
            fp32_storage = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((2 * self.aiv_rows + 1, _flash_gdn_grad.KEY_DIM)),
                depth=1,
            ).next_write()
            self.state_gradient = fp32_storage[: self.aiv_rows, None]
            self.output_state_gradient = fp32_storage[
                self.aiv_rows : 2 * self.aiv_rows, None
            ]
            self.gate_last = fp32_storage[
                2 * self.aiv_rows : 2 * self.aiv_rows + 1, None
            ]

    @jit
    def finish_state_update(self, contribution):
        # dH 前一块 = exp(g_last) * dH 当前块 + (scale * QTerm - dV_new.T @ W)。
        # 缩放结果仅在寄存器中保留，避免把两个 64×128 的中间结果写回 UB 后再加载。
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            for key in range_constexpr(
                0, _flash_gdn_grad.KEY_DIM, _flash_gdn_grad.D_HALF
            ):
                decay = vexp(vload(self.gate_last, key), mask=mask)
                for row in drange(self.live_rows):
                    offset = row * _flash_gdn_grad.KEY_DIM + key
                    state = vmul(vload(self.state_gradient, offset), decay, mask=mask)
                    output = vmuls(
                        vload(self.output_state_gradient, offset), self.scale, mask=mask
                    )
                    delta = vsub(output, vload(contribution, offset), mask=mask)
                    vstore(
                        self.state_gradient, offset, vadd(state, delta, mask=mask), mask
                    )

    @jit
    def run(
        self,
        gm_raw_key,
        gm_w,
        gm_g_cumsum,
        gm_d_v_new,
        gm_final_state_gradient,
        gm_task_metadata,
        gm_sequence_lengths,
        gm_state_gradients,
        gm_dh0,
        gm_Aqk,
        gm_output_gradient,
        gm_masked_aqk,
        gm_masked_output_gradient,
        gm_masked_key,
        gm_masked_w,
        gm_value_scratch,
        padded_layout: dtypes.int64,
        selected_task: dtypes.int64,
        selected_chunk: dtypes.int64,
    ):
        # 先保存更新前的 dH。原始 K 的衰减系数在 merge_local_product 中应用。
        vector = StageTwoVector()
        aqk_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        do_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, self.value_rows)),
            depth=1,
        )
        aqk_l0a = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        do_l0b = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((self.value_rows, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        if const_expr(self.retained_dv_low is not None):
            value_l1 = _flash_gdn_grad._FixedScratchSlot(self.retained_dv_low)
        else:
            value_l1 = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((_flash_gdn_grad.CHUNK_SIZE, self.value_rows)),
                depth=1,
            )

        # 同一 value head 的前一个逆序 chunk 已发布 FP32 dh0；同一 GQA 组的其他 value head 使用独立 dh0 矩阵。
        task = selected_task
        value_tile = get_subblock_id()
        seq_idx, compact_token_start, _, chunks, seq_len, value_head, _ = (
            _flash_gdn_grad._metadata._task_info(
                gm_task_metadata, gm_sequence_lengths, task
            )
        )
        if selected_chunk + 1 < chunks:
            # 多个 V head 轮流使用同一槽时，仍从各自的 GM 状态恢复。
            if const_expr(not self.state_cached):
                mem_copy(
                    tile_slice(
                        self.state_gradient,
                        (self.live_rows, _flash_gdn_grad.KEY_DIM),
                        (0, 0),
                    ),
                    tile_slice(
                        gm_dh0[seq_idx, value_head, None, None],
                        (self.live_rows, _flash_gdn_grad.KEY_DIM),
                        (value_tile, 0),
                    ),
                )
            else:
                if gm_w.shape[1] != gm_raw_key.shape[1]:
                    mem_copy(
                        tile_slice(
                            self.state_gradient,
                            (self.live_rows, _flash_gdn_grad.KEY_DIM),
                            (0, 0),
                        ),
                        tile_slice(
                            gm_dh0[seq_idx, value_head, None, None],
                            (self.live_rows, _flash_gdn_grad.KEY_DIM),
                            (value_tile, 0),
                        ),
                    )
        else:
            mem_copy(
                tile_slice(
                    self.state_gradient,
                    (self.live_rows, _flash_gdn_grad.KEY_DIM),
                    (0, 0),
                ),
                tile_slice(
                    gm_final_state_gradient[seq_idx, value_head, None, None],
                    (self.live_rows, _flash_gdn_grad.KEY_DIM),
                    (value_tile, 0),
                ),
            )
        storage_batch = seq_idx
        source_token_start = 0
        if not padded_layout:
            storage_batch = 0
            source_token_start = compact_token_start
        # 先用原始 K 做矩阵乘，再以 FP32 乘上门控衰减。
        key_source = gm_raw_key[
            storage_batch,
            value_head // (gm_w.shape[1] // gm_raw_key.shape[1]),
            None,
            None,
        ]
        w_source = gm_w[storage_batch, value_head, None, None]
        gate_source = gm_g_cumsum[storage_batch, value_head, None, None]
        d_v_new_destination = gm_d_v_new[0, 0, None, None]
        initial_state_gradient = gm_dh0[seq_idx, value_head, None, None]
        output_state_gradient_rows = tile_slice(
            self.output_state_gradient,
            (self.live_rows, _flash_gdn_grad.KEY_DIM),
            (0, 0),
        )
        if chunks > 0:
            chunk = selected_chunk
            valid_rows = seq_len - chunk * _flash_gdn_grad.CHUNK_SIZE
            if valid_rows > _flash_gdn_grad.CHUNK_SIZE:
                valid_rows = _flash_gdn_grad.CHUNK_SIZE
            source_row_start = source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE
            compact_row_start = get_block_idx() * _flash_gdn_grad.CHUNK_SIZE
            current_state_tile = tile_slice(
                gm_state_gradients,
                (self.live_rows, _flash_gdn_grad.KEY_DIM),
                (
                    (2 * get_block_idx() + 1)
                    * (_flash_gdn_grad.VALUE_DIM // self.live_rows)
                    + value_tile,
                    0,
                ),
            )
            if const_expr(self.retained_state_high is None):
                mem_copy(
                    current_state_tile,
                    tile_slice(
                        self.state_gradient,
                        (self.live_rows, _flash_gdn_grad.KEY_DIM),
                        (0, 0),
                    ),
                )
            matrix_batch = dtypes.int64(storage_batch)
            matrix_row = source_row_start
            matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
            output_source = gm_output_gradient[storage_batch, value_head, None, None]
            direct = 0
            if (
                valid_rows == _flash_gdn_grad.CHUNK_SIZE
                and key_source.physical_layout.stride[-1] == 1
                and w_source.physical_layout.stride[-1] == 1
                and matrix_source.physical_layout.stride[-1] == 1
                and output_source.physical_layout.stride[-1] == 1
            ):
                direct = 1
            key_tile = tile_slice(
                gm_masked_key,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                (get_block_idx(), 0),
            )
            w_tile = tile_slice(
                gm_masked_w,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                (get_block_idx(), 0),
            )
            aqk_tile = tile_slice(
                gm_masked_aqk,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                (get_block_idx(), 0),
            )
            do_tile = tile_slice(
                gm_masked_output_gradient,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                (get_block_idx(), 0),
            )
            if direct == 0:
                row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                valid = max(0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - row))
                vector.copy_window(
                    key_source,
                    source_row_start + row,
                    key_tile,
                    row,
                    valid,
                    _flash_gdn_grad.KEY_DIM,
                    False,
                )
                vector.copy_window(
                    w_source,
                    source_row_start + row,
                    w_tile,
                    row,
                    valid,
                    _flash_gdn_grad.KEY_DIM,
                    False,
                )
                vector.copy_window(
                    matrix_source,
                    matrix_row + row,
                    aqk_tile,
                    row,
                    valid,
                    _flash_gdn_grad.CHUNK_SIZE,
                    False,
                )
                vector.copy_window(
                    output_source,
                    source_row_start + row,
                    do_tile,
                    row,
                    valid,
                    _flash_gdn_grad.KEY_DIM,
                    False,
                )
                _flash_gdn_grad._sync_cube_vector_handoff(0)
            product = self.d_v_new_state_matmul
            product.begin_state_product(
                self.state_gradient, key_source, source_row_start, key_tile, direct
            )
            # 状态乘法不消费 QTerm。先下发 K @ dH.T，再搬入本轮 QTerm 与末行 gate。
            output_state_gradient_tile = tile_slice(
                gm_state_gradients,
                (self.live_rows, _flash_gdn_grad.KEY_DIM),
                (
                    (2 * get_block_idx())
                    * (_flash_gdn_grad.VALUE_DIM // self.live_rows)
                    + value_tile,
                    0,
                ),
            )
            mem_copy(output_state_gradient_rows, output_state_gradient_tile)
            if const_expr(self.state_cached and gate_source.shape[-1] == 1):
                # 同一次调入 64 个 gate，导出状态衰减的末行值和 dV_new 所需的逐 token 衰减。
                gates = self.d_v_new_state_matmul.gate_rows
                _flash_gdn_grad._load_scalar_gate(
                    gates,
                    gate_source,
                    source_row_start,
                    valid_rows,
                    _flash_gdn_grad.CHUNK_SIZE,
                    _flash_gdn_grad.KEY_DIM,
                    broadcast=False,
                )
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    last = vload_broadcast(gates, valid_rows - 1)
                    delta = vsub(last, vload(gates, 0), mask=full)
                    vstore(
                        gates, _flash_gdn_grad.CHUNK_SIZE, vexp(delta, mask=full), full
                    )
                    vstore(self.gate_last, 0, last, full)
                    vstore(self.gate_last, _flash_gdn_grad.D_HALF, last, full)
            else:
                _flash_gdn_grad._load_gate_cache(
                    self.gate_last,
                    gate_source,
                    source_row_start + valid_rows - 1,
                    1,
                    _flash_gdn_grad.KEY_DIM,
                    0,
                )
            product.capture_state_product()
            if direct == 1:
                mem_copy(
                    aqk_l1.next_write(),
                    _flash_gdn_grad._full_token_tile(
                        matrix_source, matrix_row, _flash_gdn_grad.CHUNK_SIZE
                    ),
                )
            else:
                mem_copy(aqk_l1.next_write(), aqk_tile)
            if direct == 1:
                mem_copy(
                    do_l1.next_write(),
                    _flash_gdn_grad._token_rows_tile(
                        output_source,
                        source_row_start,
                        _flash_gdn_grad.CHUNK_SIZE,
                        self.value_rows,
                        0,
                    ),
                )
            else:
                mem_copy(
                    do_l1.next_write(),
                    tile_slice(
                        do_tile, (_flash_gdn_grad.CHUNK_SIZE, self.value_rows), (0, 0)
                    ),
                )
            mem_copy(aqk_l0a.next_write(), aqk_l1.next_read().permute((1, 0)))
            mem_copy(do_l0b.next_write(), do_l1.next_read().permute((1, 0)))
            # 局部项 Aqk.T @ do 在合并状态分支前舍入为 BF16。
            matmul(
                product.result_l0c.next_write(),
                aqk_l0a.next_read(),
                do_l0b.next_read(),
                init=True,
            )
            product.merge_local_product(
                gate_source,
                source_row_start,
                valid_rows,
                self.gate_last,
                l1_only=self.state_cached,
            )
            summed = tile_slice(
                product.local_term,
                (_flash_gdn_grad.CHUNK_SIZE // 2, self.value_rows),
                (0, 0),
            )
            mem_copy(
                value_l1.next_write().partition(dim=0, part_id=get_subblock_id()),
                tile_slice(
                    product.operand_nz,
                    (_flash_gdn_grad.CHUNK_SIZE // 2, self.value_rows),
                    (0, 0),
                ),
            )
            if const_expr(not self.state_cached):
                if direct == 1:
                    mem_copy(
                        (
                            _flash_gdn_grad._token_rows_tile(
                                d_v_new_destination,
                                compact_row_start,
                                _flash_gdn_grad.CHUNK_SIZE,
                                self.value_rows,
                                0,
                            )
                        ).partition(dim=0, part_id=get_subblock_id()),
                        summed,
                    )
                else:
                    mem_copy(
                        (
                            tile_slice(
                                gm_value_scratch,
                                (_flash_gdn_grad.CHUNK_SIZE, self.value_rows),
                                (get_block_idx(), 0),
                            )
                        ).partition(dim=0, part_id=get_subblock_id()),
                        summed,
                    )
            state_product = self.d_state_value_matmul
            if direct == 1:
                mem_copy(
                    state_product.token_gm_l1.next_write(),
                    _flash_gdn_grad._full_token_tile(
                        w_source, source_row_start, _flash_gdn_grad.KEY_DIM
                    ),
                )
            else:
                mem_copy(state_product.token_gm_l1.next_write(), w_tile)
            state_product._compute(
                value_l1.next_read(), state_product.token_gm_l1.next_read()
            )
            if const_expr(not self.state_cached):
                if direct == 0:
                    _flash_gdn_grad._sync_cube_vector_handoff(1)
                    for row in range(get_subblock_id(), valid_rows, get_subblock_dim()):
                        # 通过已有 FP32 行通道复制当前 value 分片。
                        mem_copy(
                            tile_slice(
                                vector.state_row.next_write(),
                                (1, self.value_rows),
                                (0, 0),
                            ),
                            tile_slice(
                                gm_value_scratch,
                                (1, self.value_rows),
                                (get_block_idx() * _flash_gdn_grad.CHUNK_SIZE + row, 0),
                            ),
                        )
                        mem_copy(
                            tile_slice(
                                d_v_new_destination,
                                (1, self.value_rows),
                                (compact_row_start + row, 0),
                            ),
                            tile_slice(
                                vector.state_row.next_read(),
                                (1, self.value_rows),
                                (0, 0),
                            ),
                        )
                    _flash_gdn_grad._sync_cube_vector_handoff(3)
            self.finish_state_update(self.d_state_value_matmul.next_read())
        if const_expr(self.state_cached):
            if selected_chunk == 0 or gm_w.shape[1] != gm_raw_key.shape[1]:
                mem_copy(
                    tile_slice(
                        initial_state_gradient,
                        (self.live_rows, _flash_gdn_grad.KEY_DIM),
                        (value_tile, 0),
                    ),
                    tile_slice(
                        self.state_gradient,
                        (self.live_rows, _flash_gdn_grad.KEY_DIM),
                        (0, 0),
                    ),
                )
        else:
            mem_copy(
                tile_slice(
                    initial_state_gradient,
                    (self.live_rows, _flash_gdn_grad.KEY_DIM),
                    (value_tile, 0),
                ),
                tile_slice(
                    self.state_gradient,
                    (self.live_rows, _flash_gdn_grad.KEY_DIM),
                    (0, 0),
                ),
            )


class BackwardCastVector:
    """将 FP32 矩阵操作数舍入为 BF16，再参与 Cube 乘法。

    rows=1 支持标量行传输；rows=16 的批量路径摊薄 DMA 开销，保持相同转换边界。
    """

    def __init__(self, width: int, rows: int = 1):
        self.width = width
        self.rows = rows
        self.source = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((rows, width)), depth=1
        )
        low_storage = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((2 * rows, width)), depth=1
        ).next_write()
        self.destination = _flash_gdn_grad._FixedScratchSlot(low_storage[:rows, None])
        self.residual_destination = _flash_gdn_grad._FixedScratchSlot(
            low_storage[rows : 2 * rows, None]
        )

    @jit
    def run(self, gm_source, gm_destination, contiguous_rows: Constexpr[bool] = False):
        if self.rows > 1 and gm_source.shape[-2] % self.rows == 0:
            groups = gm_source.shape[-2] // self.rows
            first, end, step = get_subblock_id(), groups, get_subblock_dim()
            if const_expr(contiguous_rows):
                # 与每个 AIV 各负责一个连续行窗口的生产者保持一致。
                first = groups * get_subblock_id() // get_subblock_dim()
                end = groups * (get_subblock_id() + 1) // get_subblock_dim()
                step = 1
            for group in range(first, end, step):
                mem_copy(
                    self.source.next_write(),
                    tile_slice(gm_source, (self.rows, self.width), (group, 0)),
                )
                self._cast(self.source.next_read(), self.destination.next_write())
                mem_copy(
                    tile_slice(gm_destination, (self.rows, self.width), (group, 0)),
                    self.destination.next_read(),
                )
        else:
            for row in range(
                get_subblock_id(), gm_source.shape[-2], get_subblock_dim()
            ):
                mem_copy(
                    tile_slice(self.source.next_write(), (1, self.width), (0, 0)),
                    tile_slice(gm_source, (1, self.width), (row, 0)),
                )
                self._cast(
                    tile_slice(self.source.next_read(), (1, self.width), (0, 0)),
                    tile_slice(self.destination.next_write(), (1, self.width), (0, 0)),
                )
                mem_copy(
                    tile_slice(gm_destination, (1, self.width), (row, 0)),
                    tile_slice(self.destination.next_read(), (1, self.width), (0, 0)),
                )

    @jit
    def run_split(self, gm_source, gm_high, gm_residual):
        if self.rows > 1 and gm_source.shape[-2] % self.rows == 0:
            for group in range(
                get_subblock_id(), gm_source.shape[-2] // self.rows, get_subblock_dim()
            ):
                mem_copy(
                    self.source.next_write(),
                    tile_slice(gm_source, (self.rows, self.width), (group, 0)),
                )
                self._split(
                    self.source.next_read(),
                    self.destination.next_write(),
                    self.residual_destination.next_write(),
                )
                mem_copy(
                    tile_slice(gm_high, (self.rows, self.width), (group, 0)),
                    self.destination.next_read(),
                )
                mem_copy(
                    tile_slice(gm_residual, (self.rows, self.width), (group, 0)),
                    self.residual_destination.next_read(),
                )
        else:
            for row in range(
                get_subblock_id(), gm_source.shape[-2], get_subblock_dim()
            ):
                mem_copy(
                    tile_slice(self.source.next_write(), (1, self.width), (0, 0)),
                    tile_slice(gm_source, (1, self.width), (row, 0)),
                )
                self._split(
                    tile_slice(self.source.next_read(), (1, self.width), (0, 0)),
                    tile_slice(self.destination.next_write(), (1, self.width), (0, 0)),
                    tile_slice(
                        self.residual_destination.next_write(), (1, self.width), (0, 0)
                    ),
                )
                mem_copy(
                    tile_slice(gm_high, (1, self.width), (row, 0)),
                    tile_slice(self.destination.next_read(), (1, self.width), (0, 0)),
                )
                mem_copy(
                    tile_slice(gm_residual, (1, self.width), (row, 0)),
                    tile_slice(
                        self.residual_destination.next_read(), (1, self.width), (0, 0)
                    ),
                )

    @jit
    def _cast(self, source, destination):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(source.shape[-2]):
                for half in range(self.width // _flash_gdn_grad.D_HALF):
                    source_offset = (
                        row * source.physical_layout.stride[0]
                        + half * _flash_gdn_grad.D_HALF
                    )
                    destination_offset = (
                        row * destination.physical_layout.stride[0]
                        + half * _flash_gdn_grad.D_HALF
                    )
                    fp32 = vload(source, source_offset)
                    bf16 = vcast(fp32, dtypes.bfloat16, mask=full)
                    vstore_pack(
                        destination,
                        destination_offset,
                        bf16,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )

    @jit
    def _split(self, source, high_destination, residual_destination):
        # 高位取 BF16(source)，低位保存舍入残差。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(source.shape[-2]):
                for half in range(self.width // _flash_gdn_grad.D_HALF):
                    source_offset = (
                        row * source.physical_layout.stride[0]
                        + half * _flash_gdn_grad.D_HALF
                    )
                    high_offset = (
                        row * high_destination.physical_layout.stride[0]
                        + half * _flash_gdn_grad.D_HALF
                    )
                    residual_offset = (
                        row * residual_destination.physical_layout.stride[0]
                        + half * _flash_gdn_grad.D_HALF
                    )
                    fp32 = vload(source, source_offset)
                    high = vcast(fp32, dtypes.bfloat16, mask=full)
                    restored = vcast(high, dtypes.float32, mask=full)
                    residual = vcast(
                        vsub(fp32, restored, mask=full), dtypes.bfloat16, mask=full
                    )
                    vstore_pack(
                        high_destination,
                        high_offset,
                        high,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        residual_destination,
                        residual_offset,
                        residual,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )


class StageTwoReversePostVector:
    """Cube 结果到达所属 AIV 后立即消费。"""

    def __init__(self, project=False):
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        if project:
            self.panel = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((_flash_gdn_grad.VALUE_DIM // 2, _flash_gdn_grad.KEY_DIM)),
            )
            self.result = _flash_gdn_grad._FixedScratchSlot(
                tile_slice(self.panel, (rows, _flash_gdn_grad.KEY_DIM), (0, 0))
            )
        else:
            self.result = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((rows, _flash_gdn_grad.KEY_DIM)),
                depth=1,
            )

    @jit
    def finish_token_gradient(
        self, gm_destination, scale: dtypes.float32, keep: Constexpr[bool] = False
    ):
        result = self.result.next_read()
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range(_flash_gdn_grad.CHUNK_SIZE):
                offset = half * _flash_gdn_grad.D_HALF
                vstore(
                    result, offset, vmuls(vload(result, offset), scale, mask=full), full
                )
        if const_expr(not keep):
            mem_copy(
                tile_slice(
                    gm_destination,
                    (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.KEY_DIM),
                    (get_subblock_id(), 0),
                ),
                result,
            )


class StageTwoOutputVector:
    """对当前 AIV 所属的半块因果输出矩阵施加掩码。"""

    def __init__(self):
        self.matrix_in = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1 if _flash_gdn_grad._COMPACT_SYNC.get() else 2,
        )
        self.matrix_out = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )

    def mask_matrix(self, gm_matrix, valid_rows, subblock_idx):
        # tile_slice 偏移以 32 行 tile 为单位，不是单行。
        owned_rows = tile_slice(
            gm_matrix,
            (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE),
            (subblock_idx, 0),
        )
        self._mask_matrix(
            self.matrix_in.next_read(),
            self.matrix_out.next_write(),
            valid_rows,
            subblock_idx,
        )
        mem_copy(owned_rows, self.matrix_out.next_read())

    @jit
    def _mask_matrix(self, source, destination, valid_rows, subblock_idx):
        # d_Aqk 保留对角线，d_lower 只保留严格下三角。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                global_row = subblock_idx * (_flash_gdn_grad.CHUNK_SIZE // 2) + row
                result = zero
                row_valid = vlts(
                    vdups(global_row, dtypes.int32, mask=full), valid_rows, mask=full
                )
                row_valid_result = result
                causal, _ = update_mask(global_row + 1, elem_bits=32)
                result = vselect(
                    vload(source, row * _flash_gdn_grad.CHUNK_SIZE),
                    zero,
                    cond_mask=causal,
                )
                result = vselect(result, row_valid_result, cond_mask=row_valid)
                vstore(destination, row * _flash_gdn_grad.CHUNK_SIZE, result, full)


class StageTwoVector:
    """安全加载尾部缓存行，并发布紧凑的阶段 2 梯度。"""

    def __init__(self, double_window=False):
        # 完整流水的尾部可重叠窗口传输；通用任务和空任务继续使用原通道资源。
        self.low_window = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.KEY_DIM)),
            depth=2 if double_window else 1,
        )
        self.fp_window = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.KEY_DIM)),
            depth=1,
        )
        self.state_row = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, _flash_gdn_grad.KEY_DIM)),
            depth=1,
        )

    @jit
    def copy_window(
        self,
        gm_source,
        source_row,
        gm_destination,
        destination_row,
        valid_rows,
        width: Constexpr[int],
        fp32: Constexpr[bool],
        column_limit: dtypes.int64 = CHUNK_SIZE,
    ):
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        if const_expr(fp32):
            write = from_tensor(
                self.fp_window.next_write(), layout=make_layout((rows, width))
            )
        else:
            write = from_tensor(
                self.low_window.next_write(), layout=make_layout((rows, width))
            )
        if valid_rows > 0:
            if const_expr(gm_source.rank == 4):
                window = gm_source[
                    None, None, source_row : source_row + valid_rows, None
                ]
            else:
                window = gm_source[source_row : source_row + valid_rows, None]
            source = tile_slice(window, (rows, width), (0, 0))[:valid_rows, None]
            _flash_gdn_grad._load_zero_padded(write, source)
        else:
            with vf(mode="simd"):
                mask = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=mask)
                for lane_block in range(rows * width // _flash_gdn_grad.LANES):
                    if const_expr(fp32):
                        vstore(write, lane_block * _flash_gdn_grad.LANES, zero, mask)
                    else:
                        vstore_pack(
                            write,
                            lane_block * _flash_gdn_grad.LANES,
                            vcast(zero, dtypes.bfloat16, mask=mask),
                            mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
        if const_expr(fp32):
            read = from_tensor(
                self.fp_window.next_read(), layout=make_layout((rows, width))
            )
        else:
            read = from_tensor(
                self.low_window.next_read(), layout=make_layout((rows, width))
            )
        if const_expr(not fp32 and width == _flash_gdn_grad.CHUNK_SIZE):
            if column_limit < _flash_gdn_grad.CHUNK_SIZE:
                # 补齐的缓存列不属于公开输入，Cube 计算前必须掩蔽，避免其中无效值进入 d_chunk_state_in。
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    live, _ = update_mask(column_limit, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for row in range(rows):
                        value = vcast(
                            vload_unpack(
                                read, row * width, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                        value = vselect(value, zero, cond_mask=live)
                        vstore_pack(
                            read,
                            row * width,
                            vcast(value, dtypes.bfloat16, mask=full),
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
        mem_copy(
            tile_slice(gm_destination, (rows, width), (destination_row // rows, 0)),
            read,
        )


class StageTwoMatmul:
    """阶段 2 的八次矩阵乘复用 L0 操作数存储。"""

    def __init__(self, precise_query=False, qterm_workspace=None, query_slots=None):
        self.token_left_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)),
            depth=1,
        )
        self.token_right_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)),
            depth=1,
        )
        self.state_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM)),
            depth=1,
        )
        self.token_l0a = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)),
            depth=1,
        )
        self.token_transposed_l0a = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.token_l0b = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)),
            depth=1,
        )
        # DSL 0.8 中，转置的 L0 操作数需要显式指定逻辑轴。
        self.token_transposed_l0b = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.state_l0b = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM)),
            depth=1,
        )
        # 每个方法在下一次矩阵乘前发布结果；单槽复用也保证 Cube Buffer 编号不超过 DSL 0.8 限制。
        result_storage = _flash_gdn_grad._cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM)),
            depth=1,
        )
        self.token_result_l0c = _flash_gdn_grad._MatrixSlotView(
            result_storage, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)
        )
        self.matrix_result_l0c = _flash_gdn_grad._MatrixSlotView(
            result_storage, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
        )
        self.state_result_l0c = _flash_gdn_grad._MatrixSlotView(
            result_storage, (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM)
        )

        if precise_query:
            # compute_d_Aqk 先加载 dO，QTerm 随后复用；固定单槽保留同一 L1 资源身份。
            self.token_left_l1 = _flash_gdn_grad._FixedScratchSlot(
                self.token_left_l1.next_write()
            )
            shape = make_layout(
                (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.KEY_DIM)
            )
            nz_layout = make_layout(
                (
                    _flash_gdn_grad.KEY_DIM // 16,
                    _flash_gdn_grad.CHUNK_SIZE // 32,
                    16,
                    16,
                ),
                stride=((_flash_gdn_grad.CHUNK_SIZE // 32) * 256 + 16, 256, 16, 1),
            )
            # 三个分量同一轮写入并连续发布，共用一个 UB 缓冲区，避免增加同步编号。
            # 每个 32×128 BF16 NZ 面板含行间填充，预留 9 KiB。偏移均以字节计。
            panel_bytes = 9 * 1024
            if qterm_workspace is None:
                self.query_raw = Buffer(MemLoc.UB, dtypes.bfloat16, shape)
                self.query_gate = Buffer(MemLoc.UB, dtypes.float32, shape)
                scratch = Buffer(
                    MemLoc.UB,
                    dtypes.uint8,
                    make_layout((3 * panel_bytes,)),
                    data_format="nd",
                )
            else:
                # 预取下一块时，复用阶段 1 已经完成搬运的 8 KiB BF16 和 32 KiB FP32 槽。
                self.query_raw = qterm_workspace[0]
                scratch = qterm_workspace[1]
                self.query_gate = from_tensor(
                    scratch,
                    offset=3 * panel_bytes,
                    dtype=dtypes.float32,
                    layout=make_layout((1, 128)),
                )
            self.qterm_high_nz = from_tensor(
                scratch,
                dtype=dtypes.bfloat16,
                layout=shape,
                data_format="nz",
                physical_layout=nz_layout,
            )
            self.qterm_low_nz = from_tensor(
                scratch,
                offset=panel_bytes,
                dtype=dtypes.bfloat16,
                layout=shape,
                data_format="nz",
                physical_layout=nz_layout,
            )
            self.qterm_tail_nz = from_tensor(
                scratch,
                offset=2 * panel_bytes,
                dtype=dtypes.bfloat16,
                layout=shape,
                data_format="nz",
                physical_layout=nz_layout,
            )
            if query_slots is not None:
                # 因果计算和数据写回已经结束，用原 Q/K 的 L1 空间存下一块的高低位。
                self.qterm_query_l1 = _flash_gdn_grad._FixedScratchSlot(query_slots[0])
                self.qterm_query_low_l1 = _flash_gdn_grad._FixedScratchSlot(
                    query_slots[1]
                )
                self.qterm_query_tail_l1 = _flash_gdn_grad._FixedScratchSlot(
                    query_slots[2]
                )
            else:
                qterm_operands = RingBuffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout(
                        (3 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)
                    ),
                    depth=1,
                ).next_write()
                self.qterm_query_l1 = _flash_gdn_grad._FixedScratchSlot(
                    tile_slice(
                        qterm_operands,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (0, 0),
                    )
                )
                self.qterm_query_low_l1 = _flash_gdn_grad._FixedScratchSlot(
                    tile_slice(
                        qterm_operands,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (1, 0),
                    )
                )
                self.qterm_query_tail_l1 = _flash_gdn_grad._FixedScratchSlot(
                    tile_slice(
                        qterm_operands,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (2, 0),
                    )
                )
            self.qterm_output_l1 = self.token_left_l1
            self.qterm_l0a = self.token_transposed_l0a
            self.qterm_l0b = self.token_transposed_l0b

    def compute_d_Aqk(
        self, gm_d_output, gm_v_new, gm_result, partition: Constexpr[bool] = True
    ):
        mem_copy(self.token_left_l1.next_write(), gm_d_output)
        mem_copy(self.token_right_l1.next_write(), gm_v_new)
        mem_copy(self.token_l0a.next_write(), self.token_left_l1.next_read())
        mem_copy(self.token_l0b.next_write(), self.token_right_l1.next_read())
        matmul(
            self.matrix_result_l0c.next_write(),
            self.token_l0a.next_read(),
            self.token_l0b.next_read(),
            init=True,
        )
        if const_expr(partition):
            mem_copy(gm_result, self.matrix_result_l0c.next_read().partition(dim=0))
        else:
            mem_copy(gm_result, self.matrix_result_l0c.next_read())

    def compute_token_state(
        self,
        gm_token,
        gm_state_high,
        gm_result,
        transpose_state: bool,
        resident_token=None,
        reuse_state: Constexpr[bool] = False,
    ):
        if const_expr(resident_token is None):
            mem_copy(self.token_left_l1.next_write(), gm_token)
            mem_copy(self.token_l0a.next_write(), self.token_left_l1.next_read())
        else:
            mem_copy(self.token_l0a.next_write(), resident_token)
        if const_expr(not reuse_state):
            mem_copy(self.state_l1.next_write(), gm_state_high)
        mem_copy(
            self.state_l0b.next_write(),
            self.state_l1.next_read().permute((1, 0))
            if transpose_state
            else self.state_l1.next_read(),
        )
        matmul(
            self.token_result_l0c.next_write(),
            self.token_l0a.next_read(),
            self.state_l0b.next_read(),
            init=True,
        )
        mem_copy(gm_result, self.token_result_l0c.next_read().partition(dim=0))

    @jit
    def compute_gate_projection(
        self, resident_state, gm_output, gate_output, block, saved_h=None
    ):
        """计算 diag(H.T @ dH)，每个 AIV 只取自己负责的 64 个 key 通道。"""
        # H 和 dH 已按矩阵乘边界舍入成 BF16 并驻留在 L1，递推状态仍保持 FP32。
        # 完整乘积仅在片上短暂存在，省去为了按列归约而跨核重读整份 dH 的开销。
        d = _flash_gdn_grad.SUPPORTED_HEAD_DIM
        left = _flash_gdn_grad._cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((d, d)), depth=1
        ).next_write()
        if const_expr(saved_h is None):
            mem_copy(left, self.state_l1.next_read().permute((1, 0)))
        else:
            mem_copy(left, saved_h.permute((1, 0)))
        mem_copy(self.state_l0b.next_write(), resident_state.permute((1, 0)))
        result = self.state_result_l0c.next_write()
        matmul(result, left, self.state_l0b.next_read(), init=True)
        mem_copy(block, result.partition(dim=0))
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            index = vmuls(varange(0, dtypes.uint32), d + 1, mask=mask)
            index = vadds(index, get_subblock_id() * (d // 2), mask=mask)
            vstore(gate_output, 0, vgather(block, index, mask=mask), mask)
        if const_expr(gm_output is not None):
            mem_copy(
                tile_slice(gm_output, (1, d // 2), (0, get_subblock_id())), gate_output
            )

    def compute_token_state_split(
        self, gm_token, gm_state_high, gm_result, resident_state_high=None
    ):
        """用状态的 BF16 高位面板做乘法，结果在 FP32 L0C 中累加。"""
        result = self.token_result_l0c.next_write()
        mem_copy(self.token_left_l1.next_write(), gm_token)
        if const_expr(resident_state_high is None):
            mem_copy(self.state_l1.next_write(), gm_state_high)
        mem_copy(self.token_l0a.next_write(), self.token_left_l1.next_read())
        if const_expr(resident_state_high is not None):
            mem_copy(self.state_l0b.next_write(), resident_state_high.permute((1, 0)))
        else:
            mem_copy(
                self.state_l0b.next_write(), self.state_l1.next_read().permute((1, 0))
            )
        token_left = self.token_l0a.next_read()
        # d_kg = v_new @ dH，这里只读取 BF16 高位。
        matmul(result, token_left, self.state_l0b.next_read(), init=True)
        mem_copy(gm_result, self.token_result_l0c.next_read())

    @jit
    def compute_state_outer_precise(
        self,
        gm_token_gradient,
        query_source,
        gate_source,
        source_row_start,
        valid_rows,
        gm_result,
        full_input: Constexpr[bool] = False,
        load_output: Constexpr[bool] = False,
    ):
        """将 Q*exp(G) 逐次舍入为三项 BF16，三次矩阵乘在 FP32 中累加。"""
        # Persistent reuses dO loaded by compute_d_Aqk. Staged defers
        # that product until after the scan, so it must load dO here.
        if const_expr(load_output):
            mem_copy(self.qterm_output_l1.next_write(), gm_token_gradient)
        first_row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
        rows = max(0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - first_row))
        if const_expr(full_input):
            mem_copy(
                self.query_raw,
                _flash_gdn_grad._token_rows_tile(
                    query_source,
                    source_row_start + first_row,
                    _flash_gdn_grad.CHUNK_SIZE // 2,
                    _flash_gdn_grad.KEY_DIM,
                ),
            )
        else:
            if rows == _flash_gdn_grad.CHUNK_SIZE // 2:
                # 完整输入直接搬入；尾块才需要先清零。
                mem_copy(
                    self.query_raw,
                    _flash_gdn_grad._token_rows_tile(
                        query_source,
                        source_row_start + first_row,
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.KEY_DIM,
                    ),
                )
            elif rows > 0:
                _flash_gdn_grad._load_zero_padded(
                    self.query_raw,
                    _flash_gdn_grad._token_rows_tile(
                        query_source,
                        source_row_start + first_row,
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.KEY_DIM,
                    )[:rows, None],
                )
            else:
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    zero = vcast(
                        vdups(0.0, dtypes.float32, mask=full),
                        dtypes.bfloat16,
                        mask=full,
                    )
                    for offset in range(
                        0,
                        (_flash_gdn_grad.CHUNK_SIZE // 2) * _flash_gdn_grad.KEY_DIM,
                        _flash_gdn_grad.D_HALF,
                    ):
                        vstore_pack(
                            self.query_raw,
                            offset,
                            zero,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
        if const_expr(gate_source.shape[-1] == 1):
            _flash_gdn_grad._load_scalar_gate(
                self.query_gate,
                gate_source,
                source_row_start + first_row,
                rows,
                _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.KEY_DIM,
                broadcast=False,
            )
        else:
            _flash_gdn_grad._load_gate_cache(
                self.query_gate,
                gate_source,
                source_row_start + first_row,
                _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.KEY_DIM,
                0,
            )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            if const_expr(gate_source.shape[-1] == 1):
                # 每个token只有一个gate，直接批量算指数，无需展开128个通道后再逐行重复计算。
                active, _ = update_mask(_flash_gdn_grad.CHUNK_SIZE // 2, elem_bits=32)
                vstore(
                    self.query_gate,
                    _flash_gdn_grad.D_HALF,
                    vexp(vload(self.query_gate, 0), mask=active),
                    active,
                )
                vmem_bar("vst_vld")
            for row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                for col in range_constexpr(
                    0, _flash_gdn_grad.KEY_DIM, _flash_gdn_grad.D_HALF
                ):
                    offset = row * _flash_gdn_grad.KEY_DIM + col
                    query = vcast(
                        vload_unpack(
                            self.query_raw, offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    if const_expr(gate_source.shape[-1] == 1):
                        decay = vload_broadcast(
                            self.query_gate, _flash_gdn_grad.D_HALF + row
                        )
                    else:
                        decay = vexp(vload(self.query_gate, offset), mask=full)
                    value = vmul(query, decay, mask=full)
                    if const_expr(not full_input):
                        active, _ = update_mask(
                            _flash_gdn_grad.D_HALF * max(0, min(1, rows - row)),
                            elem_bits=32,
                        )
                        value = vselect(
                            value,
                            vdups(0.0, dtypes.float32, mask=full),
                            cond_mask=active,
                        )
                    # 两项 BF16 分解留下的残差会累积到 dh0；补上第三项后保留接近 FP32 的有效位。
                    high = vcast(
                        value, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    residual = vsub(
                        value, vcast(high, dtypes.float32, mask=full), mask=full
                    )
                    low = vcast(
                        residual, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    tail = vcast(
                        vsub(
                            residual, vcast(low, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    mask16, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                    packed_high = vreinterpret(
                        vpack(vreinterpret_lanes(high, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    packed_low = vreinterpret(
                        vpack(vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    packed_tail = vreinterpret(
                        vpack(vreinterpret_lanes(tail, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    nz_stride = self.qterm_high_nz.physical_layout.stride[0]
                    nz_offset = row * 16 + (col // 16) * nz_stride
                    vstore_strided(
                        self.qterm_high_nz,
                        nz_offset,
                        packed_high,
                        mask16,
                        block_stride=nz_stride // 16,
                        repeat_stride=0,
                    )
                    vstore_strided(
                        self.qterm_low_nz,
                        nz_offset,
                        packed_low,
                        mask16,
                        block_stride=nz_stride // 16,
                        repeat_stride=0,
                    )
                    vstore_strided(
                        self.qterm_tail_nz,
                        nz_offset,
                        packed_tail,
                        mask16,
                        block_stride=nz_stride // 16,
                        repeat_stride=0,
                    )
        mem_copy(
            self.qterm_query_l1.next_write().partition(
                dim=0, part_id=get_subblock_id()
            ),
            self.qterm_high_nz,
        )
        mem_copy(
            self.qterm_query_low_l1.next_write().partition(
                dim=0, part_id=get_subblock_id()
            ),
            self.qterm_low_nz,
        )
        mem_copy(
            self.qterm_query_tail_l1.next_write().partition(
                dim=0, part_id=get_subblock_id()
            ),
            self.qterm_tail_nz,
        )
        mem_copy(
            self.qterm_l0a.next_write(),
            self.qterm_output_l1.next_read().permute((1, 0)),
        )
        mem_copy(
            self.qterm_l0b.next_write(), self.qterm_query_l1.next_read().permute((1, 0))
        )
        result = self.state_result_l0c.next_write()
        left = self.qterm_l0a.next_read()
        matmul(result, left, self.qterm_l0b.next_read(), init=True)
        mem_copy(
            self.qterm_l0b.next_write(),
            self.qterm_query_low_l1.next_read().permute((1, 0)),
        )
        matmul(result, left, self.qterm_l0b.next_read(), init=False)
        mem_copy(
            self.qterm_l0b.next_write(),
            self.qterm_query_tail_l1.next_read().permute((1, 0)),
        )
        matmul(result, left, self.qterm_l0b.next_read(), init=False)
        mem_copy(gm_result, result)


@jit
def _stage_two_cast_packed_nz(dst, src, scratch, rows, cols):
    """将一个 FP32 操作数转换为 BF16 NZ，保持逻辑轴不变。"""
    src_stride = src.physical_layout.stride[0]
    nz_stride = dst.physical_layout.stride[0]
    if const_expr(cols == _flash_gdn_grad.NZ_BLOCK_WIDTH and src_stride == cols):
        # 单个 NZ 列块的元素顺序与 packed ND 相同，整批转换连续行，不交换任何轴。
        with vf(mode="simd"):
            for offset in range(0, rows * cols, _flash_gdn_grad.D_HALF):
                mask, _ = update_mask(
                    min(_flash_gdn_grad.D_HALF, rows * cols - offset), elem_bits=32
                )
                value = vcast(
                    vload(src, offset),
                    dtypes.bfloat16,
                    mask=mask,
                    rounding=RoundingMode.RN,
                )
                vstore_pack(dst, offset, value, mask, pack_mode=PackMode.B32_TO_B16)
    else:
        # 直接在寄存器打包BF16并按NZ块写出，省去逐行scratch写回/重读及其vst_vld屏障。
        with vf(mode="simd"):
            for row in range(rows):
                for col in range(0, cols, _flash_gdn_grad.D_HALF):
                    width = min(_flash_gdn_grad.D_HALF, cols - col)
                    mask, _ = update_mask(width, elem_bits=32)
                    value = vcast(
                        vload(src, row * src_stride + col),
                        dtypes.bfloat16,
                        mask=mask,
                        rounding=RoundingMode.RN,
                    )
                    packed = vreinterpret(
                        vpack(vreinterpret_lanes(value, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    mask16, _ = update_mask(width, elem_bits=16)
                    vstore_strided(
                        dst,
                        row * _flash_gdn_grad.NZ_BLOCK_WIDTH
                        + (col // _flash_gdn_grad.NZ_BLOCK_WIDTH) * nz_stride,
                        packed,
                        mask16,
                        block_stride=nz_stride // _flash_gdn_grad.NZ_BLOCK_WIDTH,
                        repeat_stride=0,
                    )


_ROWS_PER_VECTOR = _metadata.CHUNK_SIZE // 2


def _staged_cube_to_vector(flag_id: int):
    """Publish FIXP output to the AIVs without waiting for an AIV producer."""
    cube_sync_all()
    vec_sync_all()
    _flash_gdn_grad.cube_sync_block_arrive(PIPE.MTE3, flag_id + 8, mode=2)
    vec_sync_block_wait(PIPE.S, flag_id + 8, mode=2)
    onchip_rewind(reset_sync_id=True)


class StageTwoMatmulResources:
    """逆向矩阵乘之间共用状态发布及结果交接流程。"""

    def __init__(self, value_rows, retain_state=False):
        capacity_rows = max(value_rows, _flash_gdn_grad.CHUNK_SIZE)
        self.operand_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((capacity_rows, _flash_gdn_grad.KEY_DIM)),
            depth=1 if retain_state else 2,
        )
        self.token_gm_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)),
            depth=2,
        )
        self.result_to_vector = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((capacity_rows // 2, _flash_gdn_grad.KEY_DIM)),
            depth=1 if _flash_gdn_grad._COMPACT_SYNC.get() else 2,
        )
        self.operand_nz = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((capacity_rows // 2, _flash_gdn_grad.KEY_DIM)),
            depth=1,
            data_format="nz",
            physical_layout=make_layout(
                (
                    ((capacity_rows // 2, _flash_gdn_grad.KEY_DIM)[1] + 15) // 16,
                    ((capacity_rows // 2, _flash_gdn_grad.KEY_DIM)[0] + 15) // 16,
                    16,
                    16,
                ),
                stride=(
                    ((capacity_rows // 2, _flash_gdn_grad.KEY_DIM)[0] + 15) // 16 * 256
                    + _flash_gdn_grad.NZ_BLOCK_WIDTH,
                    256,
                    16,
                    1,
                ),
            ),
        ).next_write()
        self.row_scratch = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((_flash_gdn_grad.KEY_DIM,))
        )


class StageTwoPipelineMatmul:
    """计算 K@dH.T 或 dR.T@W，整个 UB 路径保持 dR 的 token 在前布局。"""

    def __init__(self, value_rows, value_product, resources, shared_terms=None):
        self.unroll_cast = False
        self.value_product = value_product
        self.value_rows = value_rows
        if value_product:
            # 即使 value 分片较窄，AIV 的 token 行仍使用完整寄存器。
            shape = (
                _flash_gdn_grad.CHUNK_SIZE // 2,
                max(_flash_gdn_grad.D_HALF, value_rows),
            )
            if shared_terms is not None:
                self.state_term = shared_terms[: shape[0], None]
                self.local_term = shared_terms[shape[0] : 2 * shape[0], None]
            elif _flash_gdn_grad._COMPACT_SYNC.get():
                # 两项由同一 Cube 顺序写入，在同一 VF 中相加。分区保留两份数据，共用一次交接。
                terms = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((2 * shape[0], shape[1]))
                )
                self.state_term = terms[: shape[0], None]
                self.local_term = terms[shape[0] : 2 * shape[0], None]
            else:
                self.state_term = Buffer(MemLoc.UB, dtypes.float32, make_layout(shape))
                self.local_term = Buffer(MemLoc.UB, dtypes.float32, make_layout(shape))
            self.gate_rows = Buffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.KEY_DIM)),
            )
        self.operand_shape = (
            (value_rows, _flash_gdn_grad.KEY_DIM)
            if value_product
            else (_flash_gdn_grad.CHUNK_SIZE, value_rows)
        )
        self.result_shape = (
            (_flash_gdn_grad.CHUNK_SIZE, value_rows)
            if value_product
            else (value_rows, _flash_gdn_grad.KEY_DIM)
        )
        self.operand_l1 = resources.operand_l1
        self.token_gm_l1 = resources.token_gm_l1
        self.operand_nz = resources.operand_nz
        self.row_scratch = resources.row_scratch
        self.result_to_vector = resources.result_to_vector
        self.left_l0a = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)
                if value_product
                else (value_rows, _flash_gdn_grad.CHUNK_SIZE)
            ),
            depth=1,
        )
        self.right_l0b = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout(
                self.operand_shape
                if value_product
                else (_flash_gdn_grad.KEY_DIM, _flash_gdn_grad.CHUNK_SIZE)
            ),
            depth=1,
        )
        self.result_l0c = _flash_gdn_grad._cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout(self.result_shape), depth=1
        )

    @jit
    def capture_state_product(self):
        mem_copy(
            tile_slice(
                self.state_term,
                (_flash_gdn_grad.CHUNK_SIZE // 2, self.value_rows),
                (0, 0),
            ),
            self.result_l0c.next_read().partition(dim=0),
        )

    @jit
    def merge_local_product(
        self,
        gate_source,
        source_row_start,
        valid_rows,
        gate_last,
        l1_only: Constexpr[bool] = False,
    ):
        """局部 dv 为 BF16，门控衰减和加法用 FP32 计算，最后将 dv2 舍入为 BF16。"""
        # 先将 Aqk.T @ do 舍入为 BF16，再以 FP32 加上衰减后的状态项，最后将 d_v_new 舍入为 BF16。
        mem_copy(
            tile_slice(
                self.local_term,
                (_flash_gdn_grad.CHUNK_SIZE // 2, self.value_rows),
                (0, 0),
            ),
            self.result_l0c.next_read().partition(dim=0),
        )
        first_row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
        live_rows = max(0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - first_row))
        if const_expr(gate_source.shape[-1] == 1):
            if const_expr(not l1_only):
                _flash_gdn_grad._load_scalar_gate(
                    self.gate_rows,
                    gate_source,
                    source_row_start + first_row,
                    live_rows,
                    _flash_gdn_grad.CHUNK_SIZE // 2,
                    _flash_gdn_grad.KEY_DIM,
                    broadcast=False,
                )
        else:
            if live_rows > 0:
                _flash_gdn_grad._load_zero_padded(
                    self.gate_rows,
                    gate_source[
                        source_row_start + first_row : source_row_start
                        + first_row
                        + live_rows,
                        None,
                    ],
                )
            else:
                with vf(mode="simd"):
                    mask = create_mask(pattern="all")
                    zero = vdups(0.0, dtypes.float32, mask=mask)
                    for offset in range(
                        0,
                        (_flash_gdn_grad.CHUNK_SIZE // 2) * _flash_gdn_grad.KEY_DIM,
                        _flash_gdn_grad.D_HALF,
                    ):
                        vstore(self.gate_rows, offset, zero, mask)
        with vf(mode="simd"):
            if const_expr(gate_source.shape[-1] == 1 and not l1_only):
                active, _ = update_mask(_flash_gdn_grad.CHUNK_SIZE // 2, elem_bits=32)
                delta = vsub(
                    vload_broadcast(gate_last, 0), vload(self.gate_rows, 0), mask=active
                )
                vstore(
                    self.gate_rows,
                    _flash_gdn_grad.D_HALF,
                    vexp(delta, mask=active),
                    active,
                )
                vmem_bar("vst_vld")
            for row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                for col in range_constexpr(0, self.value_rows, _flash_gdn_grad.D_HALF):
                    width = min(_flash_gdn_grad.D_HALF, self.value_rows - col)
                    mask, _ = update_mask(width, elem_bits=32)
                    active, _ = update_mask(
                        width * max(0, min(1, live_rows - row)), elem_bits=32
                    )
                    offset = row * self.local_term.physical_layout.stride[0] + col
                    local = vcast(
                        vcast(
                            vload(self.local_term, offset),
                            dtypes.bfloat16,
                            mask=mask,
                            rounding=RoundingMode.RN,
                        ),
                        dtypes.float32,
                        mask=mask,
                    )
                    if const_expr(gate_source.shape[-1] == 1):
                        if const_expr(l1_only):
                            decay = vload_broadcast(
                                self.gate_rows,
                                _flash_gdn_grad.CHUNK_SIZE + first_row + row,
                            )
                        else:
                            decay = vload_broadcast(
                                self.gate_rows, _flash_gdn_grad.D_HALF + row
                            )
                    else:
                        decay = vexp(
                            vsub(
                                vload(gate_last, 0),
                                vload_broadcast(
                                    self.gate_rows, row * _flash_gdn_grad.KEY_DIM
                                ),
                                mask=mask,
                            ),
                            mask=mask,
                        )
                    state = vmul(vload(self.state_term, offset), decay, mask=mask)
                    value = vadd(state, local, mask=mask)
                    if const_expr(l1_only):
                        # 下游只消费 BF16 NZ。先清掉无效行，再一次舍入并打包，省去 FP32 回写和二次转换。
                        zero = vdups(0.0, dtypes.float32, mask=mask)
                        low = vcast(
                            vselect(value, zero, cond_mask=active),
                            dtypes.bfloat16,
                            mask=mask,
                            rounding=RoundingMode.RN,
                        )
                        packed = vreinterpret(
                            vpack(
                                vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        stride = self.operand_nz.physical_layout.stride[0]
                        block = _flash_gdn_grad.NZ_BLOCK_WIDTH
                        mask16, _ = update_mask(width, elem_bits=16)
                        vstore_strided(
                            self.operand_nz,
                            row * block + (col // block) * stride,
                            packed,
                            mask16,
                            block_stride=stride // block,
                            repeat_stride=0,
                        )
                    else:
                        value = vcast(
                            vcast(
                                value,
                                dtypes.bfloat16,
                                mask=mask,
                                rounding=RoundingMode.RN,
                            ),
                            dtypes.float32,
                            mask=mask,
                        )
                        zero = vdups(0.0, dtypes.float32, mask=mask)
                        value = vselect(value, zero, cond_mask=active)
                        vstore(self.local_term, offset, value, mask)

        if const_expr(not l1_only):
            _stage_two_cast_packed_nz(
                self.operand_nz,
                self.local_term,
                self.row_scratch,
                _flash_gdn_grad.CHUNK_SIZE // 2,
                self.value_rows,
            )

    @jit
    def _publish_left(self, operand):
        if const_expr(self.unroll_cast):
            stride = self.operand_nz.physical_layout.stride[0]
            block = _flash_gdn_grad.NZ_BLOCK_WIDTH
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                mask16, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                for row in drange(_flash_gdn_grad.VALUE_DIM // 2):
                    for col in range_constexpr(
                        0, _flash_gdn_grad.KEY_DIM, _flash_gdn_grad.D_HALF
                    ):
                        low = vcast(
                            vload(operand, row * _flash_gdn_grad.KEY_DIM + col),
                            dtypes.bfloat16,
                            mask=full,
                            rounding=RoundingMode.RN,
                        )
                        packed = vreinterpret(
                            vpack(
                                vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            self.operand_nz,
                            row * block + (col // block) * stride,
                            packed,
                            mask16,
                            block_stride=stride // block,
                            repeat_stride=0,
                        )
        else:
            _stage_two_cast_packed_nz(
                self.operand_nz,
                operand,
                self.row_scratch,
                self.operand_shape[0] // 2,
                self.operand_shape[1],
            )
        mem_copy(
            self.operand_l1.next_write()[
                : self.operand_shape[0], : self.operand_shape[1]
            ].partition(dim=0, part_id=get_subblock_id()),
            tile_slice(
                self.operand_nz,
                (self.operand_shape[0] // 2, self.operand_shape[1]),
                (0, 0),
            ),
        )

    @jit
    def begin_state_product(
        self, state_gradient, key_source, source_row_start, key_tile, direct
    ):
        """按固定顺序各获取一次操作数，启动 dR 对状态的矩阵乘。"""
        self._publish_left(state_gradient)
        if direct == 1:
            mem_copy(
                self.token_gm_l1.next_write(),
                _flash_gdn_grad._full_token_tile(
                    key_source, source_row_start, _flash_gdn_grad.KEY_DIM
                ),
            )
        else:
            mem_copy(self.token_gm_l1.next_write(), key_tile)
        mem_copy(self.left_l0a.next_write(), self.token_gm_l1.next_read())
        mem_copy(
            self.right_l0b.next_write(),
            tile_slice(self.operand_l1.next_read(), self.operand_shape, (0, 0)),
        )
        total = self.result_l0c.next_write()
        matmul(total, self.left_l0a.next_read(), self.right_l0b.next_read(), init=True)
        return total

    @jit
    def _compute(self, operand, token):
        if const_expr(self.value_product):
            # token 在前的 d_v_new：[token_rows,Dk]@[Dv,Dk].T -> [token_rows,Dv]。
            mem_copy(self.left_l0a.next_write(), token)
            mem_copy(self.right_l0b.next_write(), operand)
        else:
            # 在 Cube 加载时转置 d_v_new，不在 Vector 转置：[token_rows,Dv].T@[token_rows,Dk]。
            mem_copy(self.left_l0a.next_write(), operand.permute((1, 0)))
            mem_copy(self.right_l0b.next_write(), token.permute((1, 0)))
        # 两个分支分别计算 K @ dH.T 和 d_v_new.T @ W。
        matmul(
            self.result_l0c.next_write(),
            self.left_l0a.next_read(),
            self.right_l0b.next_read(),
            init=True,
        )
        mem_copy(
            from_tensor(
                self.result_to_vector.next_write(),
                layout=make_layout((self.result_shape[0] // 2, self.result_shape[1])),
            ),
            from_tensor(
                self.result_l0c.next_read(), layout=make_layout(self.result_shape)
            ).partition(dim=0),
        )

    @jit
    def next_read(self):
        return from_tensor(
            self.result_to_vector.next_read(),
            layout=make_layout((self.result_shape[0] // 2, self.result_shape[1])),
        )


@jit
def _prepare_track_chunk(
    gm_Aqk,
    gm_query,
    gm_g_cumsum,
    gm_v_new,
    gm_output_gradient,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_d_v_new,
    gm_d_Aqk,
    gm_state_gradients,
    gm_masked_v_new,
    gm_masked_output_gradient,
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    caller_handoff: Constexpr[bool] = False,
):
    """递推状态更新前准备当前任务的 chunk。

    Staged reuses the QTerm slot for dH after the read. Persistent uses two slots per core.
    """
    # 保留入口状态和更新前的出口梯度，供后续计算 d_qg、d_kg、d_w。
    matmul = StageTwoMatmul(precise_query=True)
    vector = StageTwoVector()
    if const_expr(not staged):
        output_vector = StageTwoOutputVector()
    block_idx = get_block_idx()
    task = selected_task
    task = selected_task
    seq_idx, compact_token_start, _, chunks, seq_len, value_head, flat_chunk_start = (
        _flash_gdn_grad._metadata._task_info(
            gm_task_metadata, gm_sequence_lengths, task
        )
    )
    gradient_slot = block_idx
    if const_expr(staged):
        gradient_slot = flat_chunk_start + task + selected_chunk
    state_slot = gradient_slot
    if const_expr(not staged):
        state_slot = 2 * gradient_slot
    storage_batch = seq_idx
    source_token_start = 0
    if not padded_layout:
        storage_batch = 0
        source_token_start = compact_token_start
    query_source = gm_query[
        storage_batch,
        value_head // (gm_v_new.shape[1] // gm_query.shape[1]),
        None,
        None,
    ]
    gate_source = gm_g_cumsum[storage_batch, value_head, None, None]
    v_new_source = gm_v_new[storage_batch, value_head, None, None]
    output_source = gm_output_gradient[storage_batch, value_head, None, None]
    d_v_new_destination = gm_d_v_new[0, 0, None, None]
    chunk = selected_chunk
    if chunk < chunks:
        valid_rows = seq_len - chunk * _flash_gdn_grad.CHUNK_SIZE
        if valid_rows > _flash_gdn_grad.CHUNK_SIZE:
            valid_rows = _flash_gdn_grad.CHUNK_SIZE
        source_row_start = source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE
        matrix_batch = dtypes.int64(storage_batch)
        matrix_source = gm_Aqk[matrix_batch, value_head, None, None]
        # 保留索引的 GM 切片会保留 batch/head 单元素轴；最后两维始终为 token 和 feature。
        if (
            valid_rows == _flash_gdn_grad.CHUNK_SIZE
            and (query_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (query_source.physical_layout.stride[-1] == 1)
            and (v_new_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (v_new_source.physical_layout.stride[-1] == 1)
            and (output_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (output_source.physical_layout.stride[-1] == 1)
            and (matrix_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (matrix_source.physical_layout.stride[-1] == 1)
            and (d_v_new_destination.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_v_new_destination.physical_layout.stride[-1] == 1)
        ):
            # 完整 tile 不需要行掩码，Cube 直接读取带 stride 的原始 GM 视图，省去 GM→UB→暂存 GM 的往返。
            if const_expr(not staged):
                value_tile = _flash_gdn_grad._full_token_tile(
                    v_new_source, source_row_start, _flash_gdn_grad.VALUE_DIM
                )
            output_tile = _flash_gdn_grad._full_token_tile(
                output_source,
                source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.VALUE_DIM,
            )
            if const_expr(not staged):
                d_Aqk = tile_slice(
                    gm_d_Aqk,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (gradient_slot, 0),
                )
            qterm = tile_slice(
                gm_state_gradients,
                (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                (state_slot, 0),
            )
            # 直接向两个 AIV 发布 dAqk；掩码处理可与 Cube 的 QTerm 计算和下一 chunk 加载重叠。
            if const_expr(not staged):
                # 完整块的因果消费者会自行选取下三角及对角，省去重复的UB掩码往返。
                matmul.compute_d_Aqk(output_tile, value_tile, d_Aqk, False)
            matmul.compute_state_outer_precise(
                output_tile,
                query_source,
                gate_source,
                source_row_start,
                valid_rows,
                qterm,
                load_output=staged,
            )
        else:
            row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
            valid = max(0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - row))
            if const_expr(not staged):
                vector.copy_window(
                    v_new_source,
                    source_row_start + row,
                    tile_slice(
                        gm_masked_v_new,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    row,
                    valid,
                    _flash_gdn_grad.KEY_DIM,
                    False,
                )
            vector.copy_window(
                output_source,
                source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE + row,
                tile_slice(
                    gm_masked_output_gradient,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                _flash_gdn_grad.KEY_DIM,
                False,
            )
            _flash_gdn_grad._sync_cube_vector_handoff(0)
            if const_expr(not staged):
                d_Aqk = tile_slice(
                    gm_d_Aqk,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (gradient_slot, 0),
                )
            qterm = tile_slice(
                gm_state_gradients,
                (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                (state_slot, 0),
            )
            if const_expr(not staged):
                matmul.compute_d_Aqk(
                    tile_slice(
                        gm_masked_output_gradient,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    tile_slice(
                        gm_masked_v_new,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    output_vector.matrix_in.next_write(),
                )
                # 每个 AIV 处理掩码并写入自己负责的 32 行 d_Aqk。
                output_vector.mask_matrix(d_Aqk, valid_rows, get_subblock_id())
            matmul.compute_state_outer_precise(
                tile_slice(
                    gm_masked_output_gradient,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                query_source,
                gate_source,
                source_row_start,
                valid_rows,
                qterm,
                load_output=staged,
            )
        # 其他任务复用共享 Cube 存储前，等待 QTerm 操作数和结果使用结束。
        # 完整块与带掩码块需要相同的阶段边界；异步 GM 写入提交不代表完成。
        if const_expr(not caller_handoff):
            _flash_gdn_grad._sync_cube_vector_handoff(1, reset_sync_id=True)
            _flash_gdn_grad._sync_cube_vector_handoff(3)


@jit
def _finish_track_chunk(
    gm_v_new,
    gm_chunk_states,
    gm_output_gradient,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_d_v_new,
    gm_d_qg,
    gm_d_kg,
    gm_d_w,
    gm_d_gate_last,
    gm_state_gradients,
    gm_masked_v_new,
    gm_masked_output_gradient,
    gm_d_v_new_scratch,
    gm_d_v_new_low,
    gm_d_kg_scratch,
    gm_d_qg_scratch,
    gm_d_w_scratch,
    gm_state_high,
    gm_saved_state_high,
    scale: dtypes.float32,
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    caller_handoff: Constexpr[bool] = False,
    resident_state_high=None,
    resident_dv_low=None,
    carry_dw: Constexpr[bool] = False,
    gm_local_daqk=None,
):
    """使用每核两个存活状态槽完成当前 chunk。"""
    matmul = StageTwoMatmul()
    # Staged 从已发布的 dH 高位加载，与 Persistent 复用同一个 Cube 对角投影。
    state_shape = (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM)
    load_state = resident_state_high is None
    if const_expr(load_state):
        resident_state_high = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout(state_shape), depth=1
        ).next_write()
    # H 在 dQ、对角投影和 dW 间复用，dH 由投影和 dKG 共用。
    matmul.state_l1 = _flash_gdn_grad._FixedScratchSlot(matmul.state_l1.next_write())
    post_vector = None
    if const_expr(carry_dw):
        # dW 是最后一份 Cube 输出。阶段 1 复用 dH 之后的首个 UB 面板，保留 FP32 供 WY 对角修正。
        post_vector = StageTwoReversePostVector(project=True)
    vector = StageTwoVector()
    gate_output = Buffer(
        MemLoc.UB, dtypes.float32, make_layout((1, _flash_gdn_grad.D_HALF))
    )
    if const_expr(not carry_dw):
        post_vector = StageTwoReversePostVector(project=True)
    state_cast = BackwardCastVector(_flash_gdn_grad.KEY_DIM, rows=64)
    saved_state_cast = BackwardCastVector(_flash_gdn_grad.KEY_DIM, rows=16)
    d_v_new_cast = BackwardCastVector(_flash_gdn_grad.VALUE_DIM, rows=32)
    block_idx = get_block_idx()
    task = selected_task
    if const_expr(staged):
        output_vector = StageTwoOutputVector()
        d_Aqk = tile_slice(
            gm_local_daqk,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
            (block_idx, 0),
        )
    seq_idx, compact_token_start, _, chunks, seq_len, value_head, flat_chunk_start = (
        _flash_gdn_grad._metadata._task_info(
            gm_task_metadata, gm_sequence_lengths, task
        )
    )
    gradient_slot = block_idx
    if const_expr(staged):
        gradient_slot = flat_chunk_start + task + selected_chunk
    state_slot = gradient_slot
    if const_expr(not staged):
        state_slot = 2 * gradient_slot + 1
    storage_batch = seq_idx
    source_token_start = 0
    if not padded_layout:
        storage_batch = 0
        source_token_start = compact_token_start
    v_new_source = gm_v_new[storage_batch, value_head, None, None]
    output_source = gm_output_gradient[storage_batch, value_head, None, None]
    d_v_new_source = gm_d_v_new[0, 0, None, None]
    d_qg_destination = gm_d_qg[0, 0, None, None]
    d_kg_destination = gm_d_kg[0, 0, None, None]
    d_w_destination = gm_d_w[0, 0, None, None]
    d_gate_destination = gm_d_gate_last[0, 0, None, None]
    chunk = selected_chunk
    if chunk < chunks:
        valid_rows = seq_len - chunk * _flash_gdn_grad.CHUNK_SIZE
        if valid_rows > _flash_gdn_grad.CHUNK_SIZE:
            valid_rows = _flash_gdn_grad.CHUNK_SIZE
        source_row_start = source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE
        compact_row_start = gradient_slot * _flash_gdn_grad.CHUNK_SIZE
        # 保留索引的 GM 切片会保留 batch/head 单元素轴；最后两维始终为 token 和 feature。
        if (
            valid_rows == _flash_gdn_grad.CHUNK_SIZE
            and (v_new_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (v_new_source.physical_layout.stride[-1] == 1)
            and (output_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (output_source.physical_layout.stride[-1] == 1)
            and (d_v_new_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_v_new_source.physical_layout.stride[-1] == 1)
            and (d_qg_destination.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_qg_destination.physical_layout.stride[-1] == 1)
            and (d_kg_destination.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_kg_destination.physical_layout.stride[-1] == 1)
            and (d_w_destination.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_w_destination.physical_layout.stride[-1] == 1)
        ):
            # 保持 FP32 状态及高低位数值路径，仅绕过逐行暂存，把完成的梯度直接写到最终紧凑 GM tile。
            value_tile = _flash_gdn_grad._full_token_tile(
                v_new_source, source_row_start, _flash_gdn_grad.VALUE_DIM
            )
            output_tile = _flash_gdn_grad._full_token_tile(
                output_source,
                source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.VALUE_DIM,
            )
            d_value_tile = _flash_gdn_grad._full_token_tile(
                d_v_new_source, compact_row_start, _flash_gdn_grad.VALUE_DIM
            )
            d_qg_tile = _flash_gdn_grad._full_token_tile(
                d_qg_destination,
                block_idx * _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.KEY_DIM,
            )
            d_key_tile = _flash_gdn_grad._full_token_tile(
                d_kg_destination,
                block_idx * _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.KEY_DIM,
            )
            d_w_tile = _flash_gdn_grad._full_token_tile(
                d_w_destination,
                block_idx * _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.KEY_DIM,
            )
            current_state = tile_slice(
                gm_state_gradients,
                (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                (state_slot, 0),
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _flash_gdn_grad._tnd_chunk_index(
                    compact_token_start, seq_idx, chunk
                )
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            if const_expr(load_state):
                # 此处矩阵乘仅消费BF16高位，不生成无人读取的残差。
                state_cast.run(
                    current_state,
                    tile_slice(
                        gm_state_high,
                        (
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                )
            if const_expr(saved_state.dtype == dtypes.bfloat16):
                # 前向缓存已是矩阵乘要求的 BF16，直接供 Cube 读取，无需经 GM 升精度再降精度。
                saved_state_high = from_tensor(
                    saved_state,
                    layout=make_layout(
                        (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                        stride=(saved_state.physical_layout.stride[-2], 1),
                    ),
                )
            else:
                saved_state_high = tile_slice(
                    gm_saved_state_high,
                    (
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (block_idx, 0),
                )
                saved_state_cast.run(saved_state, saved_state_high)
            if const_expr(resident_dv_low is None):
                d_v_new_cast.run(
                    d_value_tile,
                    tile_slice(
                        gm_d_v_new_low,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                )
            d_gate_last = tile_slice(
                d_gate_destination, (1, _flash_gdn_grad.KEY_DIM), (gradient_slot, 0)
            )
            # 两个 L1 操作数驻留且前向状态已是 BF16 时，没有转换结果需要经 GM 发布。
            if const_expr(
                load_state
                or resident_dv_low is None
                or saved_state.dtype != dtypes.bfloat16
            ):
                _flash_gdn_grad._sync_cube_vector_handoff(0)
            if const_expr(staged):
                matmul.compute_d_Aqk(
                    output_tile, value_tile, output_vector.matrix_in.next_write()
                )
                output_vector.mask_matrix(d_Aqk, valid_rows, get_subblock_id())
            if const_expr(load_state):
                mem_copy(
                    resident_state_high,
                    tile_slice(gm_state_high, state_shape, (block_idx, 0)),
                )
            matmul.compute_token_state(
                output_tile,
                saved_state_high,
                post_vector.result.next_write(),
                True,
            )
            post_vector.finish_token_gradient(d_qg_tile, scale)
            matmul.compute_gate_projection(
                resident_state_high, d_gate_last, gate_output, post_vector.panel
            )
            matmul.compute_token_state_split(
                value_tile,
                tile_slice(
                    gm_state_high,
                    (
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (block_idx, 0),
                ),
                d_key_tile,
                resident_state_high=resident_state_high,
            )
            matmul.compute_token_state(
                tile_slice(
                    gm_d_v_new_low,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                saved_state_high,
                post_vector.result.next_write(),
                True,
                resident_token=resident_dv_low,
                reuse_state=True,
            )
            post_vector.finish_token_gradient(d_w_tile, -1.0, keep=carry_dw)
            if const_expr(not caller_handoff):
                _flash_gdn_grad._sync_cube_vector_handoff(3)
        else:
            row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
            valid = max(0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - row))
            vector.copy_window(
                v_new_source,
                source_row_start + row,
                tile_slice(
                    gm_masked_v_new,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                _flash_gdn_grad.KEY_DIM,
                False,
            )
            vector.copy_window(
                output_source,
                source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE + row,
                tile_slice(
                    gm_masked_output_gradient,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                _flash_gdn_grad.KEY_DIM,
                False,
            )
            if const_expr(resident_dv_low is None):
                vector.copy_window(
                    d_v_new_source,
                    compact_row_start + row,
                    tile_slice(
                        gm_d_v_new_scratch,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    row,
                    valid,
                    _flash_gdn_grad.KEY_DIM,
                    True,
                )
            current_state = tile_slice(
                gm_state_gradients,
                (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                (state_slot, 0),
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _flash_gdn_grad._tnd_chunk_index(
                    compact_token_start, seq_idx, chunk
                )
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            if const_expr(load_state):
                # 此处矩阵乘仅消费BF16高位，不生成无人读取的残差。
                state_cast.run(
                    current_state,
                    tile_slice(
                        gm_state_high,
                        (
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                )
            if const_expr(saved_state.dtype == dtypes.bfloat16):
                # 前向缓存已是矩阵乘要求的 BF16，直接供 Cube 读取，无需经 GM 升精度再降精度。
                saved_state_high = from_tensor(
                    saved_state,
                    layout=make_layout(
                        (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                        stride=(saved_state.physical_layout.stride[-2], 1),
                    ),
                )
            else:
                saved_state_high = tile_slice(
                    gm_saved_state_high,
                    (
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (block_idx, 0),
                )
                saved_state_cast.run(saved_state, saved_state_high)
            # copy_window 经 MTE3 写入 FP32 tile；BF16 转换通过 MTE2 重读前必须等待该写入完成，避免每核复用槽仍含前一 head 的值。
            vec_sync_all()
            if const_expr(resident_dv_low is None):
                d_v_new_cast.run(
                    tile_slice(
                        gm_d_v_new_scratch,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    tile_slice(
                        gm_d_v_new_low,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    contiguous_rows=True,
                )
            d_gate_last = tile_slice(
                d_gate_destination, (1, _flash_gdn_grad.KEY_DIM), (gradient_slot, 0)
            )
            _flash_gdn_grad._sync_cube_vector_handoff(0)
            if const_expr(staged):
                matmul.compute_d_Aqk(
                    tile_slice(
                        gm_masked_output_gradient,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    tile_slice(
                        gm_masked_v_new,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    output_vector.matrix_in.next_write(),
                )
                # 每个 AIV 处理掩码并写入自己负责的 32 行 d_Aqk。
                output_vector.mask_matrix(d_Aqk, valid_rows, get_subblock_id())
            if const_expr(load_state):
                mem_copy(
                    resident_state_high,
                    tile_slice(gm_state_high, state_shape, (block_idx, 0)),
                )
            matmul.compute_token_state(
                tile_slice(
                    gm_masked_output_gradient,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                saved_state_high,
                post_vector.result.next_write(),
                True,
            )
            post_vector.finish_token_gradient(
                tile_slice(
                    gm_d_qg_scratch,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (block_idx, 0),
                ),
                scale,
            )
            matmul.compute_gate_projection(
                resident_state_high, d_gate_last, gate_output, post_vector.panel
            )
            matmul.compute_token_state_split(
                tile_slice(
                    gm_masked_v_new,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_state_high,
                    (
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (block_idx, 0),
                ),
                tile_slice(
                    gm_d_kg_scratch,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                resident_state_high=resident_state_high,
            )
            matmul.compute_token_state(
                tile_slice(
                    gm_d_v_new_low,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                saved_state_high,
                post_vector.result.next_write(),
                True,
                resident_token=resident_dv_low,
                reuse_state=True,
            )
            post_vector.finish_token_gradient(
                tile_slice(
                    gm_d_w_scratch,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (block_idx, 0),
                ),
                -1.0,
                keep=carry_dw,
            )
            _flash_gdn_grad._sync_cube_vector_handoff(2, reset_sync_id=True)
            row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
            valid = max(0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - row))
            compact_row = block_idx * _flash_gdn_grad.CHUNK_SIZE + row
            vector.copy_window(
                tile_slice(
                    gm_d_qg_scratch,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                d_qg_destination,
                compact_row,
                valid,
                _flash_gdn_grad.KEY_DIM,
                True,
            )
            vector.copy_window(
                tile_slice(
                    gm_d_kg_scratch,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                d_kg_destination,
                compact_row,
                valid,
                _flash_gdn_grad.KEY_DIM,
                True,
            )
            if const_expr(not carry_dw):
                vector.copy_window(
                    tile_slice(
                        gm_d_w_scratch,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    row,
                    d_w_destination,
                    compact_row,
                    valid,
                    _flash_gdn_grad.KEY_DIM,
                    True,
                )
            if const_expr(not caller_handoff):
                _flash_gdn_grad._sync_cube_vector_handoff(3)


@jit
def _prepare_next_chunk_ahead(
    query, gate, value, output, daqk, qterm, workspace, row, query_slots
):
    # dAqk 和 QTerm 均不依赖递推 dH，可与当前 chunk 的 gate、Q/K 收尾重叠。
    mm = StageTwoMatmul(
        precise_query=True, qterm_workspace=workspace, query_slots=query_slots
    )
    out = _flash_gdn_grad._full_token_tile(output, row, _flash_gdn_grad.VALUE_DIM)
    mm.compute_d_Aqk(
        out,
        _flash_gdn_grad._full_token_tile(value, row, _flash_gdn_grad.VALUE_DIM),
        daqk,
        False,
    )
    mm.compute_state_outer_precise(
        out, query, gate, row, _flash_gdn_grad.CHUNK_SIZE, qterm, full_input=True
    )


@jit
def _staged_prepare_dr_low(caster, source, destination, resident):
    """阶段 1 发布的 FP32 dR 只从 GM 读取一次；保留完整块 UB 副本。"""
    mem_copy(
        resident,
        tile_slice(
            source,
            (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.VALUE_DIM),
            (get_subblock_id(), 0),
        ),
    )
    for group in range(2):
        low = caster.destination.next_write()
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(16):
                for col in range_constexpr(
                    0, _flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.D_HALF
                ):
                    value = vcast(
                        vload(
                            resident,
                            (group * 16 + row) * _flash_gdn_grad.VALUE_DIM + col,
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    vstore_pack(
                        low,
                        row * _flash_gdn_grad.VALUE_DIM + col,
                        value,
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            vmem_bar("vst_vld")
        mem_copy(
            tile_slice(
                destination,
                (16, _flash_gdn_grad.VALUE_DIM),
                (get_subblock_id() * 2 + group, 0),
            ),
            caster.destination.next_read(),
        )


@jit
def _staged_raw_daqk(
    resources, output_tile, value_tile, resident_vnew, destination, dr, do_l1=None
):
    if const_expr(do_l1 is None):
        mem_copy(resources.token_left_l1.next_write(), output_tile)
    mem_copy(resident_vnew, value_tile)
    # 窗口内 dO 已在逆扫时载入 L1，尾块也已补零。
    output = resources.token_left_l1.next_read() if do_l1 is None else do_l1
    mem_copy(resources.token_l0a.next_write(), output)
    mem_copy(resources.token_l0b.next_write(), resident_vnew)
    matmul(
        resources.matrix_result_l0c.next_write(),
        resources.token_l0a.next_read(),
        resources.token_l0b.next_read(),
        init=True,
    )
    if const_expr(dr.dtype != dtypes.bfloat16):
        mem_copy(destination, resources.matrix_result_l0c.next_read())


@jit
def _staged_dkg_saved_value(
    resources, state_high, destination, resident_vnew, row_path: dtypes.int64
):
    mem_copy(resources.state_l1.next_write(), state_high)
    mem_copy(resources.token_l0a.next_write(), resident_vnew)
    mem_copy(
        resources.state_l0b.next_write(), resources.state_l1.next_read().permute((1, 0))
    )
    matmul(
        resources.token_result_l0c.next_write(),
        resources.token_l0a.next_read(),
        resources.state_l0b.next_read(),
        init=True,
    )
    if row_path:
        mem_copy(
            from_tensor(
                destination,
                layout=make_layout((_ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM)),
            ),
            resources.token_result_l0c.next_read().partition(dim=0),
        )
    else:
        mem_copy(destination, resources.token_result_l0c.next_read().partition(dim=1))


@jit
def _staged_token_state_from_l0(resources, destination):
    matmul(
        resources.token_result_l0c.next_write(),
        resources.token_l0a.next_read(),
        resources.state_l0b.next_read(),
        init=True,
    )
    mem_copy(destination, resources.token_result_l0c.next_read().partition(dim=0))


@jit
def _upper_result(view):
    rows, width = _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM
    return from_tensor(
        view.storage.next_write(),
        offset=rows * width * _flash_gdn_grad.FP32_ELEMENT_BYTES,
        layout=make_layout((rows, width)),
        data_format="nz",
        physical_layout=make_layout((width // 16, rows // 16, 16, 16)),
    )


@jit
def _issue_early_product(tile, resources):
    matmul(
        tile,
        resources.token_l0a.next_read(),
        resources.state_l0b.next_read(),
        init=True,
    )


@jit
def _stage_inverse_operand(resources, source, row):
    size = _flash_gdn_grad.CHUNK_SIZE
    shape = (size, size)
    panel = from_tensor(
        resources.token_right_l1.next_write(),
        layout=make_layout(shape),
        data_format="nz",
        physical_layout=make_layout((size // 16, size // 16, 16, 16)),
    )
    mem_copy(panel, _flash_gdn_grad._token_rows_tile(source, row, size, size))
    left = _flash_gdn_grad._cube_ring(
        MemLoc.L0A, dtypes.bfloat16, make_layout(shape), depth=1
    )
    mem_copy(left.next_write(), panel.permute((1, 0)))


@jit
def _issue_staged_qg(resources, state, resident_h):
    mem_copy(resident_h, state)
    mem_copy(resources.state_l0b.next_write(), resident_h.permute((1, 0)))
    matmul(
        resources.token_result_l0c.next_write(),
        resources.token_l0a.next_read(),
        resources.state_l0b.next_read(),
        init=True,
    )


@jit
def _staged_qg_to_feature(
    matmul_resources,
    state,
    scale: dtypes.float32,
    resident,
    resident_h,
    row_path: dtypes.int64,
    prepared: Constexpr[bool] = False,
):
    """dQg 直接按 key-feature 分给两个 AIV，与 _StagedBaseGradientVector 的消费归属一致。"""
    if const_expr(not prepared):
        _issue_staged_qg(matmul_resources, state, resident_h)
    if row_path:
        mem_copy(
            from_tensor(
                resident,
                layout=make_layout((_ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM)),
            ),
            matmul_resources.token_result_l0c.next_read().partition(dim=0),
        )
    else:
        mem_copy(
            resident,
            matmul_resources.token_result_l0c.next_read().partition(dim=1),
        )
    with vf(mode="simd"):
        full = create_mask(pattern="all")
        for offset in range(
            0,
            _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.D_HALF,
            _flash_gdn_grad.D_HALF,
        ):
            vstore(
                resident, offset, vmuls(vload(resident, offset), scale, mask=full), full
            )
        vmem_bar("vst_vld")


@jit
def _finish_staged_track_chunk(
    gm_v_new,
    gm_chunk_states,
    gm_output_gradient,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_d_v_new,
    gm_d_Aqk,
    gm_d_qg,
    gm_d_kg,
    gm_d_w,
    gm_d_gate_last,
    gm_state_gradients,
    gm_masked_v_new,
    gm_masked_output_gradient,
    gm_d_v_new_scratch,
    gm_d_v_new_low,
    gm_d_kg_scratch,
    gm_d_qg_scratch,
    gm_d_w_scratch,
    gm_state_high,
    gm_saved_state_high,
    scale: dtypes.float32,
    padded_layout: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    resident_dr=None,
    resident_dw=None,
    resident_dqg=None,
    resident_dkg=None,
    resident_h=None,
    resident_vnew=None,
    inverse_gm=None,
    row_path: dtypes.int64 = 0,
    local_slot=None,
    do_l1=None,
):
    """使用每核两个存活状态槽完成当前 chunk。"""
    matmul = StageTwoMatmul()
    # 让 dAqk 和 dQg 在同一次交接前并存，原来的两个结果视图共享 L0C。
    if const_expr(
        gm_d_v_new.dtype == dtypes.bfloat16 and gm_chunk_states.dtype == dtypes.bfloat16
    ):
        panel = _flash_gdn_grad._cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((_flash_gdn_grad.KEY_DIM, _flash_gdn_grad.KEY_DIM)),
            depth=1,
            _slot=1,
        )
        matmul.matrix_result_l0c = _flash_gdn_grad._MatrixSlotView(
            panel, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
        )
    # 跨 head 保留 scratch 前 15 行和两个 32 行 FP32 面板。
    pair_guard = Buffer(
        MemLoc.UB, dtypes.float32, make_layout((68, _flash_gdn_grad.KEY_DIM))
    )
    vector = StageTwoVector()
    matmul.state_l1 = _flash_gdn_grad._FixedScratchSlot(matmul.state_l1.next_write())
    # dKG 使用的 dH 和 WY 保留的 H 在 L1 复用，投影直接交给下一阶段的 UB。
    gate_panel = Buffer(
        MemLoc.UB,
        dtypes.float32,
        make_layout((_flash_gdn_grad.VALUE_DIM // 2, _flash_gdn_grad.KEY_DIM)),
    )
    state_cast = BackwardCastVector(_flash_gdn_grad.KEY_DIM, rows=16)
    saved_state_cast = BackwardCastVector(_flash_gdn_grad.KEY_DIM, rows=16)
    d_v_new_cast = BackwardCastVector(_flash_gdn_grad.VALUE_DIM, rows=16)
    block_idx = get_block_idx()
    task = selected_task
    seq_idx, compact_token_start, _, chunks, seq_len, value_head, flat_chunk_start = (
        _flash_gdn_grad._metadata._task_info(
            gm_task_metadata, gm_sequence_lengths, task
        )
    )
    if const_expr(local_slot is not None):
        gradient_slot = local_slot
    elif const_expr(staged):
        gradient_slot = flat_chunk_start + task + selected_chunk
    else:
        gradient_slot = block_idx
    storage_batch = seq_idx
    source_token_start = 0
    if not padded_layout:
        storage_batch = 0
        source_token_start = compact_token_start
    v_new_source = gm_v_new[storage_batch, value_head, None, None]
    output_source = gm_output_gradient[storage_batch, value_head, None, None]
    d_v_new_source = gm_d_v_new[0, 0, None, None]
    d_qg_destination = gm_d_qg[0, 0, None, None]
    d_kg_destination = gm_d_kg[0, 0, None, None]
    d_w_destination = gm_d_w[0, 0, None, None]
    chunk = selected_chunk
    if chunk < chunks:
        valid_rows = seq_len - chunk * _flash_gdn_grad.CHUNK_SIZE
        if valid_rows > _flash_gdn_grad.CHUNK_SIZE:
            valid_rows = _flash_gdn_grad.CHUNK_SIZE
        source_row_start = source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE
        compact_row_start = gradient_slot * _flash_gdn_grad.CHUNK_SIZE
        local_row_start = block_idx * _flash_gdn_grad.CHUNK_SIZE
        inverse_src = inverse_gm[storage_batch, value_head, None, None]
        direct_gm = 0
        if (
            v_new_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE
            and v_new_source.physical_layout.stride[-1] == 1
            and (output_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (output_source.physical_layout.stride[-1] == 1)
            and (d_v_new_source.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_v_new_source.physical_layout.stride[-1] == 1)
            and (d_qg_destination.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_qg_destination.physical_layout.stride[-1] == 1)
            and (d_kg_destination.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_kg_destination.physical_layout.stride[-1] == 1)
            and (d_w_destination.shape[-2] >= _flash_gdn_grad.CHUNK_SIZE)
            and (d_w_destination.physical_layout.stride[-1] == 1)
        ):
            if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                direct_gm = 1
        if direct_gm == 1:
            value_tile = _flash_gdn_grad._full_token_tile(
                v_new_source, source_row_start, _flash_gdn_grad.VALUE_DIM
            )
            output_tile = _flash_gdn_grad._full_token_tile(
                output_source,
                source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE,
                _flash_gdn_grad.VALUE_DIM,
            )
            d_value_tile = _flash_gdn_grad._full_token_tile(
                d_v_new_source, compact_row_start, _flash_gdn_grad.VALUE_DIM
            )
            d_key_tile = _flash_gdn_grad._full_token_tile(
                d_kg_destination, local_row_start, _flash_gdn_grad.KEY_DIM
            )
            current_state = tile_slice(
                gm_state_gradients,
                (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                (gradient_slot, 0),
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _flash_gdn_grad._tnd_chunk_index(
                    compact_token_start, seq_idx, chunk
                )
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            _staged_raw_daqk(
                matmul,
                output_tile,
                value_tile,
                resident_vnew,
                tile_slice(
                    gm_d_Aqk,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (block_idx, 0),
                ),
                gm_d_v_new,
                do_l1=do_l1,
            )
            state_high_tile = tile_slice(
                gm_state_high,
                (
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                ),
                (block_idx, 0),
            )
            if const_expr(current_state.dtype == dtypes.bfloat16):
                state_high_tile = current_state
            else:
                state_cast.run(current_state, state_high_tile)
            if const_expr(saved_state.dtype == dtypes.bfloat16):
                saved_state_operand = from_tensor(
                    saved_state,
                    layout=make_layout(
                        (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                        stride=(saved_state.physical_layout.stride[-2], 1),
                    ),
                )
            else:
                saved_state_operand = tile_slice(
                    gm_saved_state_high,
                    (
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (block_idx, 0),
                )
                saved_state_cast.run(saved_state, saved_state_operand)
            if const_expr(gm_d_v_new.dtype == dtypes.bfloat16):
                dr_operand = d_value_tile
            else:
                dr_operand = tile_slice(
                    gm_d_v_new_low,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                    (block_idx, 0),
                )
                _staged_prepare_dr_low(
                    d_v_new_cast, d_value_tile, dr_operand, resident_dr
                )
            dw_tile = None
            dk_tile = None
            if const_expr(
                saved_state.dtype == dtypes.bfloat16
                and gm_d_v_new.dtype == dtypes.bfloat16
            ):
                _issue_staged_qg(matmul, saved_state_operand, resident_h)
                mem_copy(matmul.token_left_l1.next_write(), dr_operand)
            if const_expr(
                current_state.dtype == dtypes.bfloat16
                and saved_state.dtype == dtypes.bfloat16
                and gm_d_v_new.dtype == dtypes.bfloat16
            ):
                # 窗口路径直接消费 dR 和 H，省去未参与后续计算的 dW 矩阵乘及写回。
                if const_expr(local_slot is None):
                    dw_tile = _upper_result(matmul.token_result_l0c)
                    mem_copy(
                        matmul.token_l0a.next_write(), matmul.token_left_l1.next_read()
                    )
                    _issue_early_product(dw_tile, matmul)
                dk_tile = _upper_result(matmul.matrix_result_l0c)
                mem_copy(matmul.state_l1.next_write(), state_high_tile)
                mem_copy(matmul.token_l0a.next_write(), resident_vnew)
                mem_copy(
                    matmul.state_l0b.next_write(),
                    matmul.state_l1.next_read().permute((1, 0)),
                )
                _issue_early_product(dk_tile, matmul)
                # Cube 等待上一 head 的 UB 消费完成。
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=2)
                cube_sync_all()
                _flash_gdn_grad.cube_sync_block_wait(PIPE.S, 0, mode=2)
                onchip_rewind(reset_sync_id=False)
            else:
                _flash_gdn_grad._sync_cube_vector_handoff(0)
            if const_expr(gm_d_v_new.dtype == dtypes.bfloat16):
                # The preceding head must release its UB before FIXP publishes dAqk.
                mem_copy(
                    from_tensor(
                        resident_dr,
                        layout=make_layout(
                            (
                                _flash_gdn_grad.CHUNK_SIZE // 2,
                                _flash_gdn_grad.CHUNK_SIZE,
                            )
                        ),
                    ),
                    matmul.matrix_result_l0c.next_read().partition(dim=0),
                )
            _staged_qg_to_feature(
                matmul,
                saved_state_operand,
                scale,
                resident_dqg,
                resident_h,
                row_path,
                saved_state.dtype == dtypes.bfloat16
                and gm_d_v_new.dtype == dtypes.bfloat16,
            )
            # 仅旧路径在 dQg 之后继续复用 L0B 中的 H 计算 dW。
            if const_expr(
                not (
                    saved_state.dtype == dtypes.bfloat16
                    and gm_d_v_new.dtype == dtypes.bfloat16
                )
            ):
                mem_copy(matmul.token_left_l1.next_write(), dr_operand)
            if const_expr(dk_tile is not None):
                if const_expr(dw_tile is not None):
                    mem_copy(resident_dw, dw_tile.partition(dim=0))
                if row_path:
                    mem_copy(
                        from_tensor(
                            resident_dkg,
                            layout=make_layout(
                                (_ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM)
                            ),
                        ),
                        dk_tile.partition(dim=0),
                    )
                else:
                    mem_copy(resident_dkg, dk_tile.partition(dim=1))
            else:
                mem_copy(
                    matmul.token_l0a.next_write(), matmul.token_left_l1.next_read()
                )
                _staged_token_state_from_l0(matmul, resident_dw)
                _staged_dkg_saved_value(
                    matmul, state_high_tile, resident_dkg, resident_vnew, row_path
                )
            # dKg 由 Cube 发布，下一步不需要 Cube 等待 AIV 的残差写入。
            matmul.compute_gate_projection(
                matmul.state_l1.next_read(),
                None,
                gm_d_gate_last,
                gate_panel,
                saved_h=resident_h,
            )
            # 对角投影复用 L0A/L0B，必须在投影结束后再预取 WY 的两个操作数。
            if inverse_src.physical_layout.stride[-1] == 1:
                _stage_inverse_operand(matmul, inverse_src, source_row_start)
            mem_copy(
                matmul.token_transposed_l0b.next_write(),
                matmul.token_left_l1.next_read().permute((1, 0)),
            )
            _staged_cube_to_vector(3)
        else:
            row = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
            valid = max(0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - row))
            vector.copy_window(
                v_new_source,
                source_row_start + row,
                tile_slice(
                    gm_masked_v_new,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (block_idx, 0),
                ),
                row,
                valid,
                _flash_gdn_grad.KEY_DIM,
                False,
            )
            if const_expr(do_l1 is None):
                vector.copy_window(
                    output_source,
                    source_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE + row,
                    tile_slice(
                        gm_masked_output_gradient,
                        (
                            _flash_gdn_grad.CHUNK_SIZE,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (block_idx, 0),
                    ),
                    row,
                    valid,
                    _flash_gdn_grad.KEY_DIM,
                    False,
                )
            # Stage one publishes all 64 dR rows, with a zero-padded tail.
            _flash_gdn_grad._sync_cube_vector_handoff(2, reset_sync_id=True)
            value_tile = tile_slice(
                gm_masked_v_new,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                (block_idx, 0),
            )
            output_tile = tile_slice(
                gm_masked_output_gradient,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                (block_idx, 0),
            )
            d_value_tile = _flash_gdn_grad._full_token_tile(
                d_v_new_source, compact_row_start, _flash_gdn_grad.VALUE_DIM
            )
            d_key_tile = _flash_gdn_grad._full_token_tile(
                d_kg_destination, local_row_start, _flash_gdn_grad.KEY_DIM
            )
            current_state = tile_slice(
                gm_state_gradients,
                (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                (gradient_slot, 0),
            )
            state_batch = dtypes.int64(storage_batch)
            state_chunk = dtypes.int64(chunk)
            if not padded_layout:
                state_batch = 0
                state_chunk = _flash_gdn_grad._tnd_chunk_index(
                    compact_token_start, seq_idx, chunk
                )
            saved_state = gm_chunk_states[
                state_batch, value_head, state_chunk, None, None
            ]
            _staged_raw_daqk(
                matmul,
                output_tile,
                value_tile,
                resident_vnew,
                tile_slice(
                    gm_d_Aqk,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (block_idx, 0),
                ),
                gm_d_v_new,
                do_l1=do_l1,
            )
            state_high_tile = tile_slice(
                gm_state_high,
                (
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                ),
                (block_idx, 0),
            )
            if const_expr(current_state.dtype == dtypes.bfloat16):
                state_high_tile = current_state
            else:
                state_cast.run(current_state, state_high_tile)
            if const_expr(saved_state.dtype == dtypes.bfloat16):
                saved_state_operand = from_tensor(
                    saved_state,
                    layout=make_layout(
                        (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                        stride=(saved_state.physical_layout.stride[-2], 1),
                    ),
                )
            else:
                saved_state_operand = tile_slice(
                    gm_saved_state_high,
                    (
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    ),
                    (block_idx, 0),
                )
                saved_state_cast.run(saved_state, saved_state_operand)
            if const_expr(gm_d_v_new.dtype == dtypes.bfloat16):
                dr_operand = d_value_tile
            else:
                dr_operand = tile_slice(
                    gm_d_v_new_low,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM),
                    (block_idx, 0),
                )
                _staged_prepare_dr_low(
                    d_v_new_cast, d_value_tile, dr_operand, resident_dr
                )
            _flash_gdn_grad._sync_cube_vector_handoff(0)
            if const_expr(gm_d_v_new.dtype == dtypes.bfloat16):
                # The preceding head must release its UB before FIXP publishes dAqk.
                mem_copy(
                    from_tensor(
                        resident_dr,
                        layout=make_layout(
                            (
                                _flash_gdn_grad.CHUNK_SIZE // 2,
                                _flash_gdn_grad.CHUNK_SIZE,
                            )
                        ),
                    ),
                    matmul.matrix_result_l0c.next_read().partition(dim=0),
                )
            _staged_qg_to_feature(
                matmul, saved_state_operand, scale, resident_dqg, resident_h, row_path
            )
            # 仅旧路径在 dQg 之后继续复用 L0B 中的 H 计算 dW。
            mem_copy(matmul.token_left_l1.next_write(), dr_operand)
            if const_expr(local_slot is None):
                mem_copy(
                    matmul.token_l0a.next_write(), matmul.token_left_l1.next_read()
                )
                _staged_token_state_from_l0(matmul, resident_dw)
            _staged_dkg_saved_value(
                matmul, state_high_tile, resident_dkg, resident_vnew, row_path
            )
            matmul.compute_gate_projection(
                matmul.state_l1.next_read(),
                None,
                gm_d_gate_last,
                gate_panel,
                saved_h=resident_h,
            )
            if (
                valid_rows == _flash_gdn_grad.CHUNK_SIZE
                and inverse_src.physical_layout.stride[-1] == 1
            ):
                _stage_inverse_operand(matmul, inverse_src, source_row_start)
            mem_copy(
                matmul.token_transposed_l0b.next_write(),
                matmul.token_left_l1.next_read().permute((1, 0)),
            )
            _flash_gdn_grad._sync_cube_vector_handoff(3)
