# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""通用序列流水、QKV 与卷积的片上交接及跨核调度。"""

from __future__ import annotations

import cannbotdsl
from cannbotdsl import dtypes, make_layout, MemLoc, PIPE, Tensor
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import update_mask, vdups, vstore
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_intra_arrive,
    vec_sync_intra_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, make_tiler, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        BETA_TILE,
        CONV_KERNEL,
        CONV_RAW_V_TO_MTE3_EVENT,
        CORE_NUM,
        D,
        HIDDEN_SIZE,
        publish_vector_grid_to_cube,
        ReplayPool,
        S8_SEQUENCE_LENGTH,
        Schedule,
        TILE,
        TP4_HEADS,
        TP8_HEADS,
        _conv_slot,
        _INPUT_PANEL_BLOCK_SCHEDULE,
        _TILED_SCHEDULES,
    )
    from .mega_recurrent_kda_cube_common import (
        BetaProjectionStage,
        DynamicBetaStage,
        DynamicOutputStage,
        FaResident,
        LowRankDecayStage,
        OutputProjectionStage,
        projection_coordinates,
        ProjectionStage,
        SequenceProjectionStage,
        TP4HeadOutputStage,
        TP8HeadOutputStage,
        _BaseProjection256,
        _BaseProjection384,
    )
    from .mega_recurrent_kda_kernel_s4 import S4BetaProjectionStage
    from .mega_recurrent_kda_kernel_s8 import S8BetaGrid, _BETA_GRID_VARIANT
    from .mega_recurrent_kda_vector_common import (
        ConvSiluStage,
        OutputGateStage,
        prefetch_checkpoint_state,
        prefetch_recurrent_item,
        RecurrentStage,
        run_recurrent_wave,
        SequenceConvStage,
        SequenceRecurrentStage,
        TP4DynamicRecurrentStage,
        TP8DynamicRecurrentStage,
    )
else:
    from mega_recurrent_kda_common import (
        BETA_TILE,
        CONV_KERNEL,
        CONV_RAW_V_TO_MTE3_EVENT,
        CORE_NUM,
        D,
        HIDDEN_SIZE,
        publish_vector_grid_to_cube,
        ReplayPool,
        S8_SEQUENCE_LENGTH,
        Schedule,
        TILE,
        TP4_HEADS,
        TP8_HEADS,
        _conv_slot,
        _INPUT_PANEL_BLOCK_SCHEDULE,
        _TILED_SCHEDULES,
    )
    from mega_recurrent_kda_cube_common import (
        BetaProjectionStage,
        DynamicBetaStage,
        DynamicOutputStage,
        FaResident,
        LowRankDecayStage,
        OutputProjectionStage,
        projection_coordinates,
        ProjectionStage,
        SequenceProjectionStage,
        TP4HeadOutputStage,
        TP8HeadOutputStage,
        _BaseProjection256,
        _BaseProjection384,
    )
    from mega_recurrent_kda_kernel_s4 import S4BetaProjectionStage
    from mega_recurrent_kda_kernel_s8 import S8BetaGrid, _BETA_GRID_VARIANT
    from mega_recurrent_kda_vector_common import (
        ConvSiluStage,
        OutputGateStage,
        prefetch_checkpoint_state,
        prefetch_recurrent_item,
        RecurrentStage,
        run_recurrent_wave,
        SequenceConvStage,
        SequenceRecurrentStage,
        TP4DynamicRecurrentStage,
        TP8DynamicRecurrentStage,
    )


_SEQUENCE_CONV_PANEL_ROWS = 8

# QKV 投影与卷积的片上交接。
_TILE_READY = 0
_TILE_FREE = 1
# Bound the extra AIV scratch independently of batch size and the number of paired QKV columns.
_PACKED_REQUESTS = 4
_PACKED_TOKEN_ROWS = 32
MAX_PACKED_SEQUENCE = _PACKED_TOKEN_ROWS // 2


class QkvConvStage:
    def __init__(self, *, weight_heads=None, pack_requests=False):
        self.weight_heads = weight_heads
        self.pack_requests = pack_requests

    @jit
    def execute_tiled(
        self,
        projection,
        out,
        x,
        weight,
        conv,
        indices,
        accepted,
        wc,
        stride,
        length,
        blocked,
    ):
        panel = (
            _PACKED_TOKEN_ROWS
            if self.pack_requests
            else (S8_SEQUENCE_LENGTH if blocked else None)
        )
        stage = SequenceConvStage(
            direct=True,
            weight_heads=self.weight_heads,
            panel_rows=panel,
            blocked=blocked,
            history_slots=_PACKED_REQUESTS if self.pack_requests else 1,
        )
        ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((TILE, TILE)))
        if const_expr(projection.paired):
            second_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((TILE, TILE)))
        width = weight.shape[0]
        lanes = 2 if projection.paired else 1
        columns = width // TILE // lanes
        rows = x.shape[0] // TILE
        vec_sync_intra_arrive(PIPE.V, _TILE_FREE)
        for task in range(get_block_idx(), rows * columns, get_block_num()):
            row, group = projection_coordinates(task, rows, columns, projection.grouped)
            column = group * lanes
            if const_expr(projection.paired):
                acc = projection.accumulate_pair(x, weight, row, column)
            else:
                acc = projection.accumulate(x, weight, row, column)
            # One ownership transfer publishes the whole task, including both paired columns.
            cube_sync_intra_wait(PIPE.FIXPIPE, _TILE_FREE)
            mem_copy(ub, acc)
            if const_expr(projection.paired):
                mem_copy(second_ub, projection.second_acc)
            cube_sync_intra_arrive(PIPE.FIXPIPE, _TILE_READY)
            vec_sync_intra_wait(PIPE.V, _TILE_READY)
            self.consume_tile(
                ub,
                stage,
                out,
                conv,
                indices,
                accepted,
                wc,
                stride,
                length,
                width,
                row,
                column,
            )
            if const_expr(projection.paired):
                self.consume_tile(
                    second_ub,
                    stage,
                    out,
                    conv,
                    indices,
                    accepted,
                    wc,
                    stride,
                    length,
                    width,
                    row,
                    column + 1,
                )
            vec_sync_intra_arrive(PIPE.V, _TILE_FREE)
        cube_sync_intra_wait(PIPE.FIXPIPE, _TILE_FREE)

    @jit
    def consume_tile(
        self,
        ub,
        stage,
        out,
        conv,
        indices,
        accepted,
        wc,
        stride,
        length,
        width,
        row,
        column,
    ):
        stage.load_weight(wc, column)
        per_tile = TILE // length
        first = row * per_tile
        count = per_tile
        if first + count > indices.shape[0]:
            count = indices.shape[0] - first
        if const_expr(self.pack_requests):
            self.consume_groups(
                ub,
                stage,
                out,
                conv,
                indices,
                accepted,
                stride,
                length,
                width,
                first,
                count,
                column,
            )
        else:
            for local in range(count):
                batch = first + local
                start = batch * length
                base = stage.load_history(
                    conv, indices, accepted, batch, column, width, stride
                )
                if const_expr(stage.blocked):
                    stage.block_sequence(
                        out,
                        ub,
                        conv,
                        base,
                        width,
                        start,
                        length,
                        column,
                        local * length,
                    )
                else:
                    stage.store_initial_history(conv, base, width, column)
                    for pos in range(length):
                        stage.convolve_token(ub, (local * length + pos) * TILE)
                        stage.store_token(
                            out, conv, base, width, start + pos, column, pos
                        )

    @jit
    def consume_groups(
        self,
        raw,
        stage,
        out,
        conv,
        indices,
        accepted,
        stride,
        length,
        width,
        first,
        count,
        column,
    ):
        group_size = _PACKED_TOKEN_ROWS // length
        if group_size > _PACKED_REQUESTS:
            group_size = _PACKED_REQUESTS
        history_rows = CONV_KERNEL - 1
        col = column * TILE
        for local in range(0, count, group_size):
            requests = group_size
            if local + requests > count:
                requests = count - local
            first_request = first + local
            for request in range(requests):
                state_row = request * (length + history_rows)
                stage.load_history(
                    conv,
                    indices,
                    accepted,
                    first_request + request,
                    column,
                    width,
                    stride,
                    state_row,
                )
            tokens = requests * length
            stage.compute_packed_blocks(raw, local * length * TILE, length, requests)
            start = first_request * length
            mem_copy(
                out[start : start + tokens, col : col + TILE], stage.out[:tokens, None]
            )
            # Retain the last two incoming history rows and append only this request's rounded raw rows.
            for request in range(requests):
                base = dtypes.int64(indices[first_request + request]) * stride
                rows = length + history_rows - 1
                destination = conv[base : base + rows * width,].view(rows, width)
                begin = request * (length + history_rows) + 1
                mem_copy(
                    destination[None, col : col + TILE],
                    stage.state[begin : begin + rows, None],
                )


# 导出与运行均使用同一入口。S8 小批量使用单行块，其他场景按行块网格调度。
class FusedSequence(S8BetaGrid):
    def __init__(
        self,
        heads,
        lanes,
        *,
        qkv_conv,
        row_tile,
        variant,
        flat_conv,
        panel_k,
        wave,
        wave_tiles,
        packed_conv,
    ):
        self.heads = heads
        self.panel_k = panel_k
        self.wave_output = wave
        self.wave_tiles = wave_tiles
        self.lanes = lanes
        self.qkv_conv = qkv_conv
        self.row_tile = row_tile if row_tile is not None else TILE
        self.pack_requests = packed_conv
        self.sequence_grid = variant != _BETA_GRID_VARIANT
        schedule = _TILED_SCHEDULES.get(variant)
        # Packed QKV and Z use consecutive row tiles for each weight column.
        self.grouped = (schedule is not None and schedule.projection == "grouped") or (
            packed_conv
            and qkv_conv
            and variant == _INPUT_PANEL_BLOCK_SCHEDULE
            and panel_k > TILE
        )
        self.paired = schedule is not None and schedule.projection == "paired"
        self.blocked = schedule is not None and schedule.blocked_conv
        self.per_head_conv = not flat_conv
        self.beta_width = ((heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE

    @jit
    def pad_hidden(self, x, padded, worker, workers):
        row = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, HIDDEN_SIZE)))
        # Padded rows are never consumed by Conv/KDA or returned to the caller.
        for i in range(worker, padded.shape[0], workers):
            src = i if i < x.shape[0] else x.shape[0] - 1
            mem_copy(row, x[src : src + 1, None])
            mem_copy(padded[i : i + 1, None], row)

    @jit
    def prepare_grid_tail(self, x, padded, gated):
        if x.shape[0] < padded.shape[0]:
            worker = get_block_idx() * self.lanes + get_subblock_id()
            workers = get_block_num() * self.lanes
            self.pad_hidden(x, padded, worker, workers)
            # Recurrence writes only real tokens. Initialize the padded rows read by Wo.
            zero = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, D)))
            with vf(mode="simd"):
                mask, _ = update_mask(D, elem_bits=16)
                vstore(zero, 0, vdups(0.0, dtypes.bfloat16, mask=mask), mask)
            for item in range(
                worker, (padded.shape[0] - x.shape[0]) * self.heads, workers
            ):
                row = x.shape[0] + item // self.heads
                head = item % self.heads
                mem_copy(tile_slice(gated, (1, D), (row, head)), zero)

    @jit
    def project_grid_beta_rows(self, padded, wbeta, beta, task_base, row_blocks):
        # Drain the preceding complete-K projections before reusing Cube buffers.
        cube_sync_all()
        onchip_rewind(reset_sync_id=False)
        blocks = get_block_num()
        first_row = (get_block_idx() + blocks - task_base % blocks) % blocks
        # Each row tile accumulates the complete projection width.
        beta_rows = self.row_tile
        beta_projection = S4BetaProjectionStage(beta_rows, self.beta_width)
        for row in range(first_row, row_blocks, blocks):
            beta_projection.project_to_gm(
                tile_slice(padded, (beta_rows, HIDDEN_SIZE), (row, 0)),
                wbeta,
                tile_slice(beta, (beta_rows, self.beta_width), (row, 0)),
                0,
                HIDDEN_SIZE // TILE,
            )

    @jit
    def replay_group_waves(
        self,
        recurrent,
        out,
        gated,
        wo,
        convolved,
        decay,
        beta,
        z,
        gamma,
        alog,
        bias,
        checkpoint,
        indices,
        cu,
        u,
        k,
        rd,
        checkpoint_stride,
        scale,
        lower,
        eps,
        sequence,
    ):
        recurrent.recurrent.load_gate_params(alog, bias)
        recurrent.output_gate.load_gamma(gamma)
        output_stage = SequenceProjectionStage(self.row_tile)
        batches_per_tile = TILE // sequence
        tiles = gated.shape[0] // TILE
        for first in range(0, tiles, self.wave_tiles):
            first_batch = first * batches_per_tile
            last_batch = first_batch + self.wave_tiles * batches_per_tile
            if last_batch > indices.shape[0]:
                last_batch = indices.shape[0]
            recurrent.replay(
                gated,
                convolved,
                decay,
                beta,
                z,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                cu,
                u,
                k,
                rd,
                checkpoint_stride,
                scale,
                lower,
                eps,
                sequence,
                first_batch,
                last_batch,
                load_params=False,
            )
            if first > 0:
                for row in range(first - self.wave_tiles, first):
                    output_stage.project_output_row(out, gated, wo, row)
            # Publish this group's recurrent GM writes before its output projection.
            global_sync_all()
        last_first = ((tiles - 1) // self.wave_tiles) * self.wave_tiles
        for row in range(last_first, tiles):
            output_stage.project_output_row(out, gated, wo, row)

    @kernel(
        profile=cannbotdsl.ProfileSpec(
            name="mega_recurrent_kda",
            op_type="mega_recurrent_kda",
            inputs=(
                "x",
                "wqkv",
                "wa",
                "wb",
                "wbeta",
                "wz",
                "gamma",
                "wo",
                "wc",
                "checkpoint",
                "indices",
                "accepted",
                "cu",
                "alog",
                "bias",
            ),
            outputs=("out",),
            inouts=("conv", "replay_u", "replay_k", "replay_decay"),
        )
    )
    def mega_recurrent_kda(
        self,
        out,
        x,
        padded,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        wc,
        flat_wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        raw,
        fa_fp,
        fa,
        decay,
        beta,
        z,
        convolved,
        gated,
        projected,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        sequence,
        scale,
        lower,
        eps,
    ):
        onchip_rewind(reset_sync_id=True)
        if const_expr(self.sequence_grid):
            self.prepare_grid_tail(x, padded, gated)
            # Aligned inputs alias padded and need no publication fence.
            if x.shape[0] < padded.shape[0]:
                global_sync_all()
            onchip_rewind(reset_sync_id=True)
        projection = SequenceProjectionStage(
            self.row_tile,
            paired=self.paired,
            grouped=self.grouped,
            panel_k=self.panel_k,
        )
        if const_expr(self.qkv_conv):
            qkv_stage = QkvConvStage(
                weight_heads=self.heads if self.per_head_conv else None,
                pack_requests=self.pack_requests,
            )
            qkv_stage.execute_tiled(
                projection,
                convolved,
                padded,
                wqkv,
                conv,
                indices,
                accepted,
                wc if self.per_head_conv else flat_wc,
                conv_stride,
                sequence,
                self.blocked,
            )
        elif const_expr(self.sequence_grid):
            projection.project_inputs(raw, padded, wqkv, 0)
        else:
            projection.project(raw, padded, wqkv)
        if const_expr(self.sequence_grid):
            # Assign QKV, Z, Fa and Beta as consecutive row/column task ranges.
            row_blocks = padded.shape[0] // self.row_tile
            lanes = 2 if self.paired else 1
            z_base = row_blocks * (3 * self.heads * D // TILE // lanes)
            fa_base = z_base + row_blocks * (self.heads * D // TILE // lanes)
            projection.project_inputs(z, padded, wz, z_base)
            projection.project(fa, padded, wa, task_base=fa_base)
            beta_base = fa_base + row_blocks * (D // TILE)
            self.project_grid_beta_rows(padded, wbeta, beta, beta_base, row_blocks)
        else:
            # One row tile. The Z tasks follow the QKV column tiles in the same grid.
            projection.project(z, padded, wz, task_base=3 * self.heads * D // TILE)
            # Append Fa after the QKV and Z tiles on the same complete-K grid.
            projection.project(
                fa, padded, wa, task_base=(3 + 1) * self.heads * D // TILE
            )
            beta_task = (3 + 1) * self.heads * D // TILE + 1
            self.project_grid_beta(padded, wbeta, beta, beta_task)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        # Fb uses Cube storage while Conv uses AIV storage. Replay waits for both.
        projection = SequenceProjectionStage(self.row_tile)
        projection.project(decay, fa, wb)
        if const_expr(not self.qkv_conv):
            convolution = SequenceConvStage(
                vector_lanes=self.lanes,
                weight_heads=self.heads if self.per_head_conv else None,
                panel_rows=_SEQUENCE_CONV_PANEL_ROWS,
                variable_panels=self.sequence_grid,
                blocked=self.blocked,
            )
            convolution.convolve(
                convolved,
                raw,
                conv,
                indices,
                accepted,
                cu,
                wc if self.per_head_conv else flat_wc,
                conv_stride,
                sequence,
            )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        u = ReplayPool(replay_u, indices, u_stride, self.heads, record_s)
        k = ReplayPool(replay_k, indices, k_stride, self.heads, record_s)
        rd = ReplayPool(replay_decay, indices, decay_stride, self.heads, record_s)
        recurrent = SequenceRecurrentStage(self.heads, vector_lanes=self.lanes)
        if const_expr(self.wave_tiles > 1):
            self.replay_group_waves(
                recurrent,
                out,
                gated,
                wo,
                convolved,
                decay,
                beta,
                z,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                cu,
                u,
                k,
                rd,
                checkpoint_stride,
                scale,
                lower,
                eps,
                sequence,
            )
        elif const_expr(self.wave_output):
            recurrent.recurrent.load_gate_params(alog, bias)
            recurrent.output_gate.load_gamma(gamma)
            output_stage = SequenceProjectionStage(self.row_tile)
            batches_per_tile = TILE // sequence
            tiles = gated.shape[0] // TILE
            for row in range(tiles):
                first_batch = row * batches_per_tile
                last_batch = first_batch + batches_per_tile
                if last_batch > indices.shape[0]:
                    last_batch = indices.shape[0]
                recurrent.replay(
                    gated,
                    convolved,
                    decay,
                    beta,
                    z,
                    gamma,
                    alog,
                    bias,
                    checkpoint,
                    indices,
                    cu,
                    u,
                    k,
                    rd,
                    checkpoint_stride,
                    scale,
                    lower,
                    eps,
                    sequence,
                    first_batch,
                    last_batch,
                    load_params=False,
                )
                if row > 0:
                    output_stage.project_output_row(out, gated, wo, row - 1)
                # Every worker reaches this fence, including workers without a tile task.
                global_sync_all()
            output_stage.project_output_row(out, gated, wo, tiles - 1)
        else:
            recurrent.replay(
                gated,
                convolved,
                decay,
                beta,
                z,
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                cu,
                u,
                k,
                rd,
                checkpoint_stride,
                scale,
                lower,
                eps,
                sequence,
            )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            projection = SequenceProjectionStage(self.row_tile)
            projection.project(out, gated, wo, clip_rows=True)

    @host
    def run(
        self,
        out,
        x,
        padded,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        gamma,
        wo,
        wc,
        flat_wc,
        conv,
        checkpoint,
        indices,
        accepted,
        cu,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        raw,
        fa_fp,
        fa,
        decay,
        beta,
        z,
        convolved,
        gated,
        projected,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        sequence,
        scale,
        lower,
        eps,
        cores,
    ):
        self.mega_recurrent_kda[cores](
            out,
            x,
            padded,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            gamma,
            wo,
            wc,
            flat_wc,
            conv,
            checkpoint,
            indices,
            accepted,
            cu,
            alog,
            bias,
            replay_u,
            replay_k,
            replay_decay,
            raw,
            fa_fp,
            fa,
            decay,
            beta,
            z,
            convolved,
            gated,
            projected,
            conv_stride,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            sequence,
            scale,
            lower,
            eps,
        )


# 通用 TP 调度模板，保留原有投影、卷积与同步顺序。
class TPScheduleFrontendOperations:
    @jit
    def _consume_n384_panel(
        self,
        projection_stage: _BaseProjection384,
        conv_stage: ConvSiluStage,
        selected_history,
        weight_ub,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
        panel,
    ):
        """处理一个驻留的 N128 累加器，同时让 Cube 保留另外两个。"""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index < 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(
                            selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)
                        )
                        conv_stage.install_history(history_view)
                        state_view = _conv_slot(conv_state_gm, cache_index)
                        mem_copy(
                            tile_slice(
                                state_view[0:2, None], (2, TILE), (0, logical_n)
                            ),
                            tile_slice(history_view[1:3, None], (2, TILE), (0, 0)),
                        )
                        conv_stage.convolve_sequence(
                            local_batch, projection_stage.projection_fp32, weight_ub
                        )
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(
                            tile_slice(
                                state_view[2 : 2 + self.seq_len, None],
                                (self.seq_len, TILE),
                                (0, logical_n),
                            ),
                            tile_slice(
                                conv_stage.raw_bf16,
                                (self.seq_len, TILE),
                                (local_batch, 0),
                            ),
                        )
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(
                    q_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.output_bf16,
                )
            elif projection == 1:
                projection_stage.publish(
                    k_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.output_bf16,
                )
            else:
                projection_stage.publish(
                    v_workspace_gm,
                    m_group,
                    value_head,
                    subblock_idx,
                    conv_stage.output_bf16,
                )
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm,
                m_group,
                gate_head,
                subblock_idx,
                projection_stage.projection_bf16,
            )
        vec_sync_all()

    @jit
    def _prefetch_n256_panel(
        self,
        conv_stage: ConvSiluStage,
        selected_history,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        n_macro,
        batch_base,
        batches_per_subblock,
        panel,
    ):
        """投影进行时，预取一个数据面板对应的 Conv 元数据。"""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(
                    conv_weight_gm[projection, value_head, None, None],
                    (CONV_KERNEL, TILE),
                    (0, 0),
                ),
            )
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index >= 0:
                        state_view = _conv_slot(conv_state_gm, cache_index)
                        mem_copy(
                            tile_slice(
                                selected_history,
                                (CONV_KERNEL - 1, TILE),
                                (local_batch, 0),
                            ),
                            tile_slice(
                                state_view[
                                    history_offset : history_offset + CONV_KERNEL - 1,
                                    None,
                                ],
                                (CONV_KERNEL - 1, TILE),
                                (0, logical_n),
                            ),
                        )

    @jit
    def frontend_main(
        self, q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc
    ):
        groups = (
            ceil_div(x.shape[0], self.main_rows)
            if const_expr(self.config.ragged_main)
            else x.shape[0] // self.main_rows
        )
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, 32):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection256(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.config.main_weight_l2_cache_ctl
                convolution = ConvSiluStage(8, self.main_rows // 2, self.main_rows // 2)
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((2 * batches * 3, 128))
                )
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(
                        x, wz, group, macro - 3 * self.num_heads // 2
                    )
                h0 = tile_slice(history, (batches * 3, 128), (0, 0))
                h1 = tile_slice(history, (batches * 3, 128), (1, 0))
                self._prefetch_n256_panel(
                    convolution,
                    h0,
                    conv,
                    state_indices,
                    conv_accepted,
                    wc,
                    macro,
                    batch_base,
                    batches,
                    0,
                )
                self._prefetch_n256_panel(
                    convolution,
                    h1,
                    conv,
                    state_indices,
                    conv_accepted,
                    wc,
                    macro,
                    batch_base,
                    batches,
                    1,
                )
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    h0,
                    tile_slice(convolution.weight, (4, 128), (0, 0)),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    state_indices,
                    group,
                    0,
                    batch_base,
                    batches,
                    subblock,
                    macro * 2,
                )
                projection.acquire_result1()
                self._consume_n384_panel(
                    projection,
                    convolution,
                    h1,
                    tile_slice(convolution.weight, (4, 128), (1, 0)),
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    state_indices,
                    group,
                    0,
                    batch_base,
                    batches,
                    subblock,
                    macro * 2 + 1,
                )
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, CORE_NUM):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection384(
                    self.main_rows, 0, self.config.main_weight_l2_cache_ctl
                )
                convolution = ConvSiluStage(8, self.main_rows // 2, self.main_rows // 2)
                batches = self.main_rows // 16
                history = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches * 3, TILE))
                )
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(
                    projection,
                    convolution,
                    history,
                    q,
                    k,
                    v,
                    gate,
                    conv,
                    state_indices,
                    conv_accepted,
                    wc,
                    group,
                    macro,
                    group * (self.main_rows // 8) + subblock * batches,
                    batches,
                    subblock,
                )
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, CORE_NUM):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage(
                    self.main_rows,
                    0,
                    self.config.main_weight_l2_cache_ctl,
                    row_capacity=self.main_rows,
                )
                convolution = ConvSiluStage(8, self.main_rows // 2, self.main_rows // 2)
                self._run_qkvg_task(
                    projection,
                    convolution,
                    tile_slice(x, (self.main_rows, HIDDEN_SIZE), (group, 0)),
                    tile_slice(q, (self.main_rows, self.num_heads * TILE), (group, 0)),
                    tile_slice(k, (self.main_rows, self.num_heads * TILE), (group, 0)),
                    tile_slice(v, (self.main_rows, self.num_heads * TILE), (group, 0)),
                    tile_slice(
                        gate, (self.main_rows, self.num_heads * TILE), (group, 0)
                    ),
                    wqkv,
                    wz,
                    conv,
                    state_indices,
                    conv_accepted,
                    wc,
                    0 if head < 3 * self.num_heads else 1,
                    head if head < 3 * self.num_heads else head - 3 * self.num_heads,
                    group * (self.main_rows // 8),
                    self.main_rows // 8,
                    subblock,
                    56,
                )

    @jit
    def frontend_auxiliary_partitioned(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        for task in range(
            get_block_idx(), groups * (1 + 128 // self.config.fa_width), 32
        ):
            onchip_rewind(reset_sync_id=True)
            group = task % groups
            part = task // groups
            hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
            if part == 0:
                stage = BetaProjectionStage(
                    self.auxiliary_rows,
                    0,
                    0,
                    tile_width=(self.num_heads + 15) // 16 * 16,
                    row_capacity=self.auxiliary_rows,
                )
                stage.project_to_gm(
                    hidden,
                    wbeta,
                    tile_slice(
                        beta,
                        (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16),
                        (group, 0),
                    ),
                    0,
                    56,
                )
            else:
                if const_expr(self.config.fa_width <= 32):
                    stage = FaResident(
                        self.auxiliary_rows,
                        0,
                        0,
                        tile_width=self.config.fa_width,
                        row_capacity=self.auxiliary_rows,
                    )
                else:
                    stage = ProjectionStage(
                        self.auxiliary_rows,
                        0,
                        0,
                        tile_width=self.config.fa_width,
                        row_capacity=self.auxiliary_rows,
                    )
                stage.project_to_gm(
                    hidden,
                    tile_slice(wa, (self.config.fa_width, HIDDEN_SIZE), (part - 1, 0)),
                    tile_slice(
                        fa,
                        (self.auxiliary_rows, self.config.fa_width),
                        (group, part - 1),
                    ),
                    0,
                    56,
                )
            vec_sync_all()

    @jit
    def frontend_auxiliary(self, decay, beta, fa, x, wa, wb, wbeta):
        # 每核只有一个任务时，保持原有 Beta/Fa 的并行执行。
        # 第二个任务可能改变 L0A 的分块几何，因此需要在此处排空整个网格。
        groups = x.shape[0] // self.auxiliary_rows
        if groups * (1 + 128 // self.config.fa_width) <= CORE_NUM:
            self._frontend_auxiliary_concurrent(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self._frontend_auxiliary_separate(decay, beta, fa, x, wa, wb, wbeta)

    @jit
    def _frontend_auxiliary_concurrent(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for task in range(get_block_idx(), 2 * groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                group = task % groups
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if task < groups:
                    stage = BetaProjectionStage(
                        self.auxiliary_rows,
                        0,
                        self.config.auxiliary_weight_l2_cache_ctl,
                        tile_width=(self.num_heads + 15) // 16 * 16,
                        row_capacity=self.auxiliary_rows,
                    )
                    stage.project_to_gm(
                        hidden,
                        wbeta,
                        tile_slice(
                            beta,
                            (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16),
                            (group, 0),
                        ),
                        0,
                        56,
                    )
                    vec_sync_all()
                else:
                    stage = ProjectionStage(
                        self.auxiliary_rows,
                        0,
                        self.config.auxiliary_weight_l2_cache_ctl,
                        row_capacity=self.auxiliary_rows,
                    )
                    if const_expr(self.config.split_fb):
                        stage.project_to_gm(
                            hidden,
                            wa,
                            tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)),
                            0,
                            56,
                        )
                        vec_sync_all()
                    else:
                        low_rank = LowRankDecayStage(stage, self.num_heads)
                        low_rank.project(
                            tile_slice(
                                decay,
                                (self.auxiliary_rows, self.num_heads * TILE),
                                (group, 0),
                            ),
                            hidden,
                            wa,
                            wb,
                            56,
                            subblock,
                        )

    @jit
    def _frontend_auxiliary_separate(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = BetaProjectionStage(
                    self.auxiliary_rows,
                    0,
                    self.config.auxiliary_weight_l2_cache_ctl,
                    tile_width=(self.num_heads + 15) // 16 * 16,
                    row_capacity=self.auxiliary_rows,
                )
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                stage.project_to_gm(
                    hidden,
                    wbeta,
                    tile_slice(
                        beta,
                        (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16),
                        (group, 0),
                    ),
                    0,
                    56,
                )
                vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage(
                    self.auxiliary_rows,
                    0,
                    self.config.auxiliary_weight_l2_cache_ctl,
                    row_capacity=self.auxiliary_rows,
                )
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if const_expr(self.config.split_fb):
                    stage.project_to_gm(
                        hidden,
                        wa,
                        tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)),
                        0,
                        56,
                    )
                    vec_sync_all()
                else:
                    low_rank = LowRankDecayStage(stage, self.num_heads)
                    low_rank.project(
                        tile_slice(
                            decay,
                            (self.auxiliary_rows, self.num_heads * TILE),
                            (group, 0),
                        ),
                        hidden,
                        wa,
                        wb,
                        56,
                        subblock,
                    )

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, CORE_NUM):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(
                self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows
            )
            a = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.auxiliary_rows, TILE)),
                depth=1,
            ).next_write()
            b = RingBuffer(
                MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1
            ).next_write()
            mem_copy(a, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(
                tile_slice(decay, (self.auxiliary_rows, TILE), (group, head))
            )
            vec_sync_all()


class TP4AuxiliaryScheduleFrontendOperations:
    @jit
    def beta_tasks(self, beta, x, wbeta, width):
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = DynamicBetaStage(
                self.auxiliary_rows,
                0,
                4,
                tile_width=width,
                row_capacity=self.auxiliary_rows,
            )
            stage.project_to_gm(
                tile_slice(
                    x,
                    make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)),
                    (group, 0),
                ),
                wbeta,
                tile_slice(
                    beta,
                    make_tiler((self.auxiliary_rows, width), alignment=(16, 16)),
                    (group, 0),
                ),
                0,
                56,
            )
            vec_sync_all()

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta):
        self.num_heads = self.heads
        self.beta_tasks(beta, x, wbeta, 32)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(
                self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows
            )
            stage.project_to_gm(
                tile_slice(
                    x,
                    make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)),
                    (group, 0),
                ),
                wa,
                tile_slice(
                    fa,
                    make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)),
                    (group, 0),
                ),
                0,
                56,
            )
            vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.frontend_fb(decay, fa, wb)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, get_block_num()):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(
                self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows
            )
            a = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.auxiliary_rows, TILE)),
                depth=1,
            ).next_write()
            b = RingBuffer(
                MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1
            ).next_write()
            mem_copy(
                a,
                tile_slice(
                    fa,
                    make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)),
                    (group, 0),
                ),
            )
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(
                tile_slice(
                    decay,
                    make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)),
                    (group, head),
                )
            )
            vec_sync_all()


class TP8AuxiliaryScheduleFrontendOperations:
    @jit
    def beta_tasks(self, beta, x, wbeta, width):
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = DynamicBetaStage(
                self.auxiliary_rows,
                0,
                4,
                tile_width=width,
                row_capacity=self.auxiliary_rows,
            )
            stage.project_to_gm(
                tile_slice(
                    x,
                    make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)),
                    (group, 0),
                ),
                wbeta,
                tile_slice(
                    beta,
                    make_tiler((self.auxiliary_rows, width), alignment=(16, 16)),
                    (group, 0),
                ),
                0,
                56,
            )
            vec_sync_all()

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta):
        self.num_heads = self.heads
        self.beta_tasks(beta, x, wbeta, 16)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(
                self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows
            )
            stage.project_to_gm(
                tile_slice(
                    x,
                    make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)),
                    (group, 0),
                ),
                wa,
                tile_slice(
                    fa,
                    make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)),
                    (group, 0),
                ),
                0,
                56,
            )
            vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.frontend_fb(decay, fa, wb)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, get_block_num()):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(
                self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows
            )
            a = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.auxiliary_rows, TILE)),
                depth=1,
            ).next_write()
            b = RingBuffer(
                MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1
            ).next_write()
            mem_copy(
                a,
                tile_slice(
                    fa,
                    make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)),
                    (group, 0),
                ),
            )
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(
                tile_slice(
                    decay,
                    make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)),
                    (group, head),
                )
            )
            vec_sync_all()


class TP4HeadPanelBackend:
    """使小 batch 的 NB 递推与输出 K 数据面板的累加重叠执行。"""

    def __init__(self, heads):
        self.heads = heads
        self.rows = 32
        self.config = Schedule()

    @jit
    def backend(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
    ):
        batch = replay_decay.indices.shape[0]
        stride = 2 * get_block_num()
        total = batch * self.heads
        recurrent = RecurrentStage(128, self.heads, self.config)
        output_gate = OutputGateStage()
        output = TP4HeadOutputStage(self.rows, self.heads)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = 2 * get_block_idx() + get_subblock_id()
        for slot in range(ceil_div(total, stride)):
            nb_item = slot * stride + first
            if nb_item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    nb_item,
                    nb_item + 1,
                    batch,
                    8,
                    self.heads,
                    128,
                    scale,
                    lower,
                    eps,
                    nb_group_batch=batch,
                )
            ready = (slot + 1) * stride
            if ready > total:
                ready = total
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            output.accumulate(out, q, wo, slot * stride // batch, ready // batch)
            # 跨 head 组发布结果时，保留 Cube 累加器中的中间结果。
        onchip_rewind(reset_sync_id=True)


class TP4BackendSchedule:
    def __init__(self, heads):
        self.heads = heads

    @jit
    def project_template(
        self, out, q, wo, n, chunk, width, rows, heads, resident_input, resident_weight
    ):
        # 声明当前分支的资源前，先完成上一个 Cube 阶段。
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        output = DynamicOutputStage(
            width,
            rows,
            kc=384 if resident_weight else 256,
            row_capacity=rows,
            allow_tail=True,
            num_heads=heads,
            resident_input=resident_input,
            resident_weight=resident_weight,
            tiles_per_core=1,
        )
        if const_expr(resident_weight):
            if chunk == 0:
                output.prefetch_weight(wo)
        output.project(out, q, wo, n, chunk)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def project_output(self, out, q, wo, n, chunk):
        if q.shape[0] == 32:
            self.project_template(
                out, q, wo, n, chunk, 256, 32, TP4_HEADS, False, False
            )
        elif q.shape[0] == 64:
            self.project_template(
                out, q, wo, n, chunk, 256, 64, TP4_HEADS, False, False
            )
        else:
            self.project_template(
                out, q, wo, n, chunk, 256, 128, TP4_HEADS, False, False
            )
        # 所有模板分支都必须在共用的数据块循环回边前完成。
        cube_sync_all()

    @jit
    def backend(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
        beta_weight,
    ):
        n = self.heads
        core_count = get_block_num()
        stride = 2 * core_count
        total = replay_decay.indices.shape[0] * n
        slots = ceil_div(total, stride)
        recurrent = TP4DynamicRecurrentStage()
        output_gate = OutputGateStage()
        publish_rows = 128
        if q.shape[0] == 32:
            publish_rows = 32
        elif q.shape[0] == 64:
            publish_rows = 64

        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            prefetch_recurrent_item(
                recurrent,
                output_gate,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                first,
                replay_decay.indices.shape[0],
                8,
                n,
                128,
                nb_group_batch=publish_rows // 8,
            )
            prefetch_checkpoint_state(
                recurrent,
                initial,
                replay_k,
                replay_decay,
                first,
                replay_decay.indices.shape[0],
                8,
                n,
                128,
                nb_group_batch=publish_rows // 8,
            )
        for slot in range(slots):
            item = slot * stride + first
            if item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    item,
                    item + 1,
                    replay_decay.indices.shape[0],
                    8,
                    n,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=stride,
                    nb_group_batch=publish_rows // 8,
                )
            before = slot * stride
            after = (slot + 1) * stride if (slot + 1) * stride < total else total
            jobs = publish_rows // 8 * n
            ready_before = before // jobs
            ready_after = after // jobs
            if after == total:
                ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                self.project_output(out, q, wo, n, chunk)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)


class TP4TPScheduleBackendOperations:
    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """静态调度使用计算阶段构造函数中设置的策略。"""
        return

    @jit
    def backend(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
    ):
        total = replay_decay.indices.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(
            128, self.num_heads, self.config, state_buffer_depth=1
        )
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = False
        kc = self.config.output_kc or (384 if self.publish_rows <= 64 else 256)
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage(
            256,
            self.publish_rows,
            kc=kc,
            tiles_per_core=1,
            resident_weight=resident,
            row_capacity=self.publish_rows,
            num_heads=self.num_heads,
            allow_tail=self.config.ragged_output,
        )
        output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            prefetch_recurrent_item(
                recurrent,
                output_gate,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                first,
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
            prefetch_checkpoint_state(
                recurrent,
                initial,
                replay_k,
                replay_decay,
                first,
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
        for slot in range(slots):
            item = slot * 64 + first
            if item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    item,
                    item + 1,
                    replay_decay.indices.shape[0],
                    8,
                    self.num_heads,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=64,
                    nb_group_batch=self.publish_rows // 8,
                    checkpoint_prefetched=False,
                )
            before = slot * 64
            after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
            jobs = self.publish_rows // 8 * self.num_heads
            ready_before = before // jobs
            ready_after = after // jobs
            if const_expr(self.config.ragged_output):
                if after == total:
                    ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output.project(out, q, wo, self.num_heads, chunk)
            onchip_rewind(reset_sync_id=True)


class TP8HeadPanelBackend:
    """使小 batch 的 NB 递推与输出 K 数据面板的累加重叠执行。"""

    def __init__(self, heads):
        self.heads = heads
        self.rows = 64
        self.config = Schedule()

    @jit
    def backend(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
    ):
        batch = replay_decay.indices.shape[0]
        stride = 2 * get_block_num()
        total = batch * self.heads
        recurrent = RecurrentStage(128, self.heads, self.config)
        output_gate = OutputGateStage()
        output = TP8HeadOutputStage(self.rows, self.heads)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = 2 * get_block_idx() + get_subblock_id()
        for slot in range(ceil_div(total, stride)):
            nb_item = slot * stride + first
            if nb_item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    nb_item,
                    nb_item + 1,
                    batch,
                    8,
                    self.heads,
                    128,
                    scale,
                    lower,
                    eps,
                    nb_group_batch=batch,
                )
            ready = (slot + 1) * stride
            if ready > total:
                ready = total
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            output.accumulate(out, q, wo, slot * stride // batch, ready // batch)
            # 跨 head 组发布结果时，保留 Cube 累加器中的中间结果。
        onchip_rewind(reset_sync_id=True)


class TP8BackendSchedule:
    def __init__(self, heads):
        self.heads = heads

    @jit
    def project_template(
        self, out, q, wo, n, chunk, width, rows, heads, resident_input, resident_weight
    ):
        # 声明当前分支的资源前，先完成上一个 Cube 阶段。
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        output = DynamicOutputStage(
            width,
            rows,
            kc=384 if resident_weight else 256,
            row_capacity=rows,
            allow_tail=True,
            num_heads=heads,
            resident_input=resident_input,
            resident_weight=resident_weight,
            tiles_per_core=1,
        )
        if const_expr(resident_weight):
            if chunk == 0:
                output.prefetch_weight(wo)
        output.project(out, q, wo, n, chunk)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def project_output(self, out, q, wo, n, chunk):
        if q.shape[0] == 32:
            self.project_template(
                out, q, wo, n, chunk, 256, 32, TP8_HEADS, False, False
            )
        elif q.shape[0] == 64:
            self.project_template(
                out, q, wo, n, chunk, 256, 64, TP8_HEADS, False, False
            )
        else:
            self.project_template(
                out, q, wo, n, chunk, 128, 128, TP8_HEADS, True, False
            )
        # 所有模板分支都必须在共用的数据块循环回边前完成。
        cube_sync_all()

    @jit
    def backend(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
        beta_weight,
    ):
        n = self.heads
        core_count = get_block_num()
        stride = 2 * core_count
        total = replay_decay.indices.shape[0] * n
        slots = ceil_div(total, stride)
        recurrent = TP8DynamicRecurrentStage()
        output_gate = OutputGateStage()
        publish_rows = 128
        if q.shape[0] == 32:
            publish_rows = 32
        elif q.shape[0] == 64:
            publish_rows = 64

        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            prefetch_recurrent_item(
                recurrent,
                output_gate,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                first,
                replay_decay.indices.shape[0],
                8,
                n,
                128,
                nb_group_batch=publish_rows // 8,
            )
            prefetch_checkpoint_state(
                recurrent,
                initial,
                replay_k,
                replay_decay,
                first,
                replay_decay.indices.shape[0],
                8,
                n,
                128,
                nb_group_batch=publish_rows // 8,
            )
        for slot in range(slots):
            item = slot * stride + first
            if item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    item,
                    item + 1,
                    replay_decay.indices.shape[0],
                    8,
                    n,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=stride,
                    nb_group_batch=publish_rows // 8,
                )
            before = slot * stride
            after = (slot + 1) * stride if (slot + 1) * stride < total else total
            jobs = publish_rows // 8 * n
            ready_before = before // jobs
            ready_after = after // jobs
            if after == total:
                ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                self.project_output(out, q, wo, n, chunk)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)


class TP8TPScheduleBackendOperations:
    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """静态调度使用计算阶段构造函数中设置的策略。"""
        return

    @jit
    def backend(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        replay_u,
        replay_k,
        replay_decay,
        scale,
        lower,
        eps,
    ):
        total = replay_decay.indices.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(
            128, self.num_heads, self.config, state_buffer_depth=2
        )
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = False
        kc = self.config.output_kc or (384 if self.publish_rows <= 64 else 256)
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage(
            256,
            self.publish_rows,
            kc=kc,
            tiles_per_core=1,
            resident_weight=resident,
            row_capacity=self.publish_rows,
            num_heads=self.num_heads,
            allow_tail=self.config.ragged_output,
        )
        output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            prefetch_recurrent_item(
                recurrent,
                output_gate,
                q,
                k,
                v,
                decay,
                gate,
                beta,
                first,
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
            prefetch_checkpoint_state(
                recurrent,
                initial,
                replay_k,
                replay_decay,
                first,
                replay_decay.indices.shape[0],
                8,
                self.num_heads,
                128,
                nb_group_batch=self.publish_rows // 8,
            )
        for slot in range(slots):
            item = slot * 64 + first
            if item < total:
                run_recurrent_wave(
                    recurrent,
                    output_gate,
                    q,
                    k,
                    v,
                    decay,
                    gate,
                    beta,
                    initial,
                    replay_u,
                    replay_k,
                    replay_decay,
                    item,
                    item + 1,
                    replay_decay.indices.shape[0],
                    8,
                    self.num_heads,
                    128,
                    scale,
                    lower,
                    eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=64,
                    nb_group_batch=self.publish_rows // 8,
                    checkpoint_prefetched=True,
                )
            before = slot * 64
            after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
            jobs = self.publish_rows // 8 * self.num_heads
            ready_before = before // jobs
            ready_after = after // jobs
            if const_expr(self.config.ragged_output):
                if after == total:
                    ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output.project(out, q, wo, self.num_heads, chunk)
            onchip_rewind(reset_sync_id=True)
