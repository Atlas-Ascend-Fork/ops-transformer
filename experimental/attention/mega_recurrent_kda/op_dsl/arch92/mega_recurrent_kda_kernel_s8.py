# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""S8 小批量 Beta 网格及多核投影与递推流水模板。"""

from __future__ import annotations

from typing import NamedTuple

from cannbotdsl import dtypes, make_layout, MemLoc, PIPE, Tensor
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    update_mask,
    vcast,
    vdups,
    vload,
    vstore,
    vstore_pack,
)
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, make_tiler, tile_slice

if __package__:
    from .mega_recurrent_kda_common import (
        BATCH_TILE,
        BETA_TILE,
        CONV_KERNEL,
        CONV_RAW_V_TO_MTE3_EVENT,
        from_tensor,
        HIDDEN_SIZE,
        publish_vector_grid_to_cube,
        QKV_PANEL_COUNT,
        replay_head,
        ReplayPool,
        S8_SEQUENCE_LENGTH,
        Schedule,
        TILE,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
        VL,
        _checkpoint_head,
        _conv_slot,
    )
    from .mega_recurrent_kda_cube_common import (
        BetaZSharedStage,
        GateDecayProjectionStage,
        LowRankDecayStage,
        N256ProjectionStage,
        N384ProjectionStage,
        ProjectionStage,
        _Core32Projection256,
        _Core32Projection384,
        _Projection384Operations,
        _ResidentN384ProjectionStage,
        _TailMaskedProjection384,
        _TiledOutputProjectionStage,
    )
    from .mega_recurrent_kda_kernel_s4 import S4BetaProjectionStage
    from .mega_recurrent_kda_vector_common import (
        ConvSiluStage,
        KDA_STATE_KEY_UNROLL,
        KDA_STATE_UPDATE_UNROLL,
        OutputGateStage,
        prefetch_checkpoint_state,
        prefetch_recurrent_item,
        RecurrentKDAStage,
        run_recurrent_wave,
    )
else:
    from mega_recurrent_kda_common import (
        BATCH_TILE,
        BETA_TILE,
        CONV_KERNEL,
        CONV_RAW_V_TO_MTE3_EVENT,
        from_tensor,
        HIDDEN_SIZE,
        publish_vector_grid_to_cube,
        QKV_PANEL_COUNT,
        replay_head,
        ReplayPool,
        S8_SEQUENCE_LENGTH,
        Schedule,
        TILE,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
        VL,
        _checkpoint_head,
        _conv_slot,
    )
    from mega_recurrent_kda_cube_common import (
        BetaZSharedStage,
        GateDecayProjectionStage,
        LowRankDecayStage,
        N256ProjectionStage,
        N384ProjectionStage,
        ProjectionStage,
        _Core32Projection256,
        _Core32Projection384,
        _Projection384Operations,
        _ResidentN384ProjectionStage,
        _TailMaskedProjection384,
        _TiledOutputProjectionStage,
    )
    from mega_recurrent_kda_kernel_s4 import S4BetaProjectionStage
    from mega_recurrent_kda_vector_common import (
        ConvSiluStage,
        KDA_STATE_KEY_UNROLL,
        KDA_STATE_UPDATE_UNROLL,
        OutputGateStage,
        prefetch_checkpoint_state,
        prefetch_recurrent_item,
        RecurrentKDAStage,
        run_recurrent_wave,
    )


_BETA_GRID_VARIANT = "s8_small_beta_grid"
_BALANCED_BATCH = 4
_BALANCED_ROWS = _BALANCED_BATCH * S8_SEQUENCE_LENGTH
_BETA_GRID_TILES = (_BALANCED_ROWS, _BALANCED_ROWS * 2, TILE)
_S8_HEADS = (TP4_HEADS, TP8_HEADS, TP16_HEADS)


class S8BetaGrid:
    """单行块的 S8 小批量投影，由统一流水在编译期选中。"""

    @jit
    def project_grid_beta(self, padded, wbeta, beta, task):
        # Drain each Cube's MTE, matmul and FIX before reusing L1/L0.
        # Preserve counter IDs. The ensuing grid fence publishes the GM outputs.
        cube_sync_all()
        onchip_rewind(reset_sync_id=False)
        if get_block_idx() == task % get_block_num():
            beta_projection = S4BetaProjectionStage(self.row_tile, self.beta_width)
            beta_projection.project_to_gm(padded, wbeta, beta, 0, HIDDEN_SIZE // TILE)


# 多核投影模板按网格分配主投影和辅助投影任务。
class TP4GridScheduleFrontendOperations:
    @jit
    def _run_qkvg_task(
        self,
        projection_stage: ProjectionStage,
        conv_stage: ConvSiluStage,
        hidden_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        qkv_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        projection_kind,
        projection_head,
        batch_start,
        batch_count,
        subblock_idx,
        k_tiles,
    ):
        """执行一个完整的 QKV+Conv 任务或门控投影任务。"""
        if projection_kind == 0:
            projection_stage.matmul_hidden(
                hidden_gm, qkv_weight_gm, projection_head, k_tiles
            )
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)),
            )
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(
                        tile_slice(
                            conv_weight_gm[projection, value_head, None, None],
                            (CONV_KERNEL, TILE),
                            (0, 0),
                        )
                    )
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(
                                    tile_slice(
                                        selected_history,
                                        (1, TILE),
                                        (
                                            local_batch * (CONV_KERNEL - 1)
                                            + history_row,
                                            0,
                                        ),
                                    ),
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (history_offset + history_row, candidate_head),
                                    ),
                                )
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index < 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(
                                selected_history,
                                (CONV_KERNEL - 1, TILE),
                                (local_batch, 0),
                            )
                            conv_stage.install_history(history_view)
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_row in range(2):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (cache_row, candidate_head),
                                    ),
                                    tile_slice(
                                        history_view, (1, TILE), (cache_row + 1, 0)
                                    ),
                                )
                            conv_stage.convolve_sequence(
                                local_batch,
                                projection_stage.projection_fp32,
                                tile_slice(
                                    conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)
                                ),
                            )
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_token in range(self.seq_len):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (cache_token + 2, candidate_head),
                                    ),
                                    tile_slice(
                                        conv_stage.raw_bf16,
                                        (1, TILE),
                                        (local_batch * self.seq_len + cache_token, 0),
                                    ),
                                )
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        q_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        k_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head - self.num_heads),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
            else:
                projection_stage.publish_source(
                    tile_slice(
                        v_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head - 2 * self.num_heads),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
        else:
            projection_stage.project(
                hidden_gm, output_gate_weight_gm, projection_head, k_tiles
            )
            projection_stage.publish(
                tile_slice(
                    output_gate_workspace_gm,
                    (projection_stage.row_capacity, TILE),
                    (0, projection_head),
                ),
                subblock_idx,
            )
        vec_sync_all()

    @jit
    def _prefetch_n384_panel(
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
        logical_n = n_macro * 3 + panel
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
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index >= 0:
                    state_view = _conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(
                            selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)
                        ),
                        tile_slice(
                            state_view[
                                history_offset : history_offset + CONV_KERNEL - 1, None
                            ],
                            (CONV_KERNEL - 1, TILE),
                            (0, logical_n),
                        ),
                    )

    @jit
    def _consume_n384_panel(
        self,
        projection_stage: _ResidentN384ProjectionStage,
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
                        tile_slice(state_view[0:2, None], (2, TILE), (0, logical_n)),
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
                            conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)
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
    def _consume_n384_triplet(
        self,
        projection_stage: _ResidentN384ProjectionStage,
        conv_stage: ConvSiluStage,
        selected_history,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
    ):
        history0 = tile_slice(
            selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0)
        )
        history1 = tile_slice(
            selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0)
        )
        history2 = tile_slice(
            selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0)
        )
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(
            conv_stage,
            history0,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            0,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history1,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            1,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history2,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            2,
        )
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history0,
            weight0,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            0,
        )
        projection_stage.acquire_result1()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history1,
            weight1,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            1,
        )
        projection_stage.acquire_result2()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history2,
            weight2,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            2,
        )


class ProjectionScheduleOperationsFrontendOperations:
    @jit
    def _prefetch_n384_panel(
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
        logical_n = n_macro * 3 + panel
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
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index >= 0:
                    state_view = _conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(
                            selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)
                        ),
                        tile_slice(
                            state_view[
                                history_offset : history_offset + CONV_KERNEL - 1, None
                            ],
                            (CONV_KERNEL - 1, TILE),
                            (0, logical_n),
                        ),
                    )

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
    def _consume_n384_triplet(
        self,
        projection_stage: _Projection384Operations,
        conv_stage: ConvSiluStage,
        selected_history,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
    ):
        history0 = selected_history[
            0 * (batches_per_subblock * (CONV_KERNEL - 1)) : (0 + 1)
            * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE : (0 + 1) * TILE,
        ]
        history1 = selected_history[
            1 * (batches_per_subblock * (CONV_KERNEL - 1)) : (1 + 1)
            * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE : (0 + 1) * TILE,
        ]
        history2 = selected_history[
            2 * (batches_per_subblock * (CONV_KERNEL - 1)) : (2 + 1)
            * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE : (0 + 1) * TILE,
        ]
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(
            conv_stage,
            history0,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            0,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history1,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            1,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history2,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            2,
        )
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history0,
            weight0,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            0,
        )
        projection_stage.acquire_result1()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history1,
            weight1,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            1,
        )
        projection_stage.acquire_result2()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history2,
            weight2,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            2,
        )

    @jit
    def _consume_n384_panel(
        self,
        projection_stage: _Projection384Operations,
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


class MultiCoreProjectionSchedule(
    ProjectionScheduleOperationsFrontendOperations, TP4GridScheduleFrontendOperations
):
    """TP4/TP8 S8 默认路径共用的多核投影和卷积调度。"""

    def __init__(self, heads, rows, width):
        self.config = Schedule(
            main_rows=rows,
            main_width=width,
            ragged_main=width == 256,
            split_fb=True,
            ragged_output=True,
        )
        self.heads = heads
        self.num_heads = heads
        self.main_rows = rows
        self.row_capacity = rows
        self.seq_len = S8_SEQUENCE_LENGTH

    @jit
    def main(
        self,
        q,
        k,
        v,
        gate,
        x,
        wqkv,
        wz,
        conv,
        state_indices,
        conv_accepted,
        wc,
        n,
        logical_rows,
        policy=4,
    ):
        self.main_policy = policy
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(
            q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc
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
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N256ProjectionStage(
                    self.main_rows, self.config.ragged_main
                )
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(
                    8, self.main_rows // 2, self.row_capacity // 2
                )
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)),
                ).view(2 * batches * 3, 128)
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(
                        x, wz, group, macro - 3 * self.num_heads // 2
                    )
                h0 = history[
                    0 * (batches * 3) : (0 + 1) * (batches * 3), 0 * 128 : (0 + 1) * 128
                ]
                h1 = history[
                    1 * (batches * 3) : (1 + 1) * (batches * 3), 0 * 128 : (0 + 1) * 128
                ]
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
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N384ProjectionStage(
                    self.main_rows, 0, self.config.main_weight_l2_cache_ctl
                )
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(
                    8, self.main_rows // 2, self.row_capacity // 2
                )
                batches = self.main_rows // 16
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)),
                ).view(3 * batches * 3, TILE)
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
            for task in range(
                get_block_idx(), groups * 4 * self.num_heads, get_block_num()
            ):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage(
                    self.main_rows,
                    0,
                    self.config.main_weight_l2_cache_ctl,
                    row_capacity=self.main_rows,
                )
                convolution = ConvSiluStage(
                    8, self.main_rows // 2, self.row_capacity // 2
                )
                self._run_qkvg_task(
                    projection,
                    convolution,
                    tile_slice(
                        x,
                        make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)),
                        (group, 0),
                    ),
                    tile_slice(
                        q,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
                    ),
                    tile_slice(
                        k,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
                    ),
                    tile_slice(
                        v,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
                    ),
                    tile_slice(
                        gate,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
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


class Core32ProjectionSchedule(MultiCoreProjectionSchedule):
    """TP4/TP8 共用的 32 核主投影调度。"""

    def __init__(self, heads, rows, width):
        super().__init__(heads, rows, width)
        self.projection_groups = 4 * heads // 3

    @jit
    def main(
        self,
        q,
        k,
        v,
        gate,
        x,
        wqkv,
        wz,
        conv,
        state_indices,
        conv_accepted,
        wc,
        n,
        logical_rows,
        enabled=True,
    ):
        # 在共用辅助阶段期间，保持选中的主投影阶段及其资源有效。
        # 外层的宽度分支会强制提前排空跨核通道。
        self.enabled = enabled
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(
            q, k, v, gate, x, wqkv, wz, conv, state_indices, conv_accepted, wc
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
            if not self.enabled:
                task_count = 0
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection256(
                    self.main_rows, self.config.ragged_main
                )
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(
                    8, self.main_rows // 2, self.row_capacity // 2
                )
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)),
                ).view(2 * batches * 3, 128)
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(
                        x, wz, group, macro - 3 * self.num_heads // 2
                    )
                h0 = history[
                    0 * (batches * 3) : (0 + 1) * (batches * 3), 0 * 128 : (0 + 1) * 128
                ]
                h1 = history[
                    1 * (batches * 3) : (1 + 1) * (batches * 3), 0 * 128 : (0 + 1) * 128
                ]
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
            task_count = groups * self.projection_groups
            if not self.enabled:
                task_count = 0
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection384(
                    self.main_rows, 0, self.config.main_weight_l2_cache_ctl
                )
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(
                    8, self.main_rows // 2, self.row_capacity // 2
                )
                batches = self.main_rows // 16
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)),
                ).view(3 * batches * 3, TILE)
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
            for task in range(
                get_block_idx(), groups * 4 * self.num_heads, get_block_num()
            ):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage(
                    self.main_rows,
                    0,
                    self.config.main_weight_l2_cache_ctl,
                    row_capacity=self.main_rows,
                )
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(
                    8, self.main_rows // 2, self.row_capacity // 2
                )
                self._run_qkvg_task(
                    projection,
                    convolution,
                    tile_slice(
                        x,
                        make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)),
                        (group, 0),
                    ),
                    tile_slice(
                        q,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
                    ),
                    tile_slice(
                        k,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
                    ),
                    tile_slice(
                        v,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
                    ),
                    tile_slice(
                        gate,
                        make_tiler(
                            (self.main_rows, self.num_heads * TILE), alignment=(16, 16)
                        ),
                        (group, 0),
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


class TailMaskedCore32ProjectionSchedule(Core32ProjectionSchedule):
    """TP8 尾块的 N384 投影与 Conv，预取时检查有效行边界。"""

    @jit
    def _prefetch_n384_panel(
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
        logical_n = n_macro * 3 + panel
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
        groups = ceil_div(x.shape[0], self.main_rows)
        subblock = get_subblock_id()
        task_count = groups * self.projection_groups
        if not self.enabled:
            task_count = 0
        for task in range(get_block_idx(), task_count, get_block_num()):
            macro = task // groups
            group = task % groups
            onchip_rewind(reset_sync_id=True)
            projection = _TailMaskedProjection384(
                self.main_rows, 0, self.config.main_weight_l2_cache_ctl
            )
            projection.weight_l2_cache_ctl = self.main_policy
            convolution = ConvSiluStage(8, self.main_rows // 2, self.row_capacity // 2)
            batches = self.main_rows // 16
            history = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)),
            ).view(3 * batches * 3, TILE)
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


# TP16 前端核分配与投影任务数。
PROJECTION_TASK_COUNT = 4 * TP16_HEADS
THREE_GROUP_HALF_PROJECTION_CORE_COUNT = 12
FOUR_GROUP_BETA_CORE_START = 24
FULL_FA_K_TILE_COUNT = 6
PROJECTION_CORES_PER_CORE_GROUP = 12


class TP16GridScheduleFrontendOperations:
    @jit
    def _run_qkvg_task(
        self,
        projection_stage: ProjectionStage,
        conv_stage: ConvSiluStage,
        hidden_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        qkv_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        projection_kind,
        projection_head,
        batch_start,
        batch_count,
        subblock_idx,
        k_tiles,
    ):
        """执行一个完整的 QKV+Conv 任务或门控投影任务。"""
        if projection_kind == 0:
            projection_stage.matmul_hidden(
                hidden_gm, qkv_weight_gm, projection_head, k_tiles
            )
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)),
            )
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(
                        tile_slice(
                            conv_weight_gm[projection, value_head, None, None],
                            (CONV_KERNEL, TILE),
                            (0, 0),
                        )
                    )
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(
                                    tile_slice(
                                        selected_history,
                                        (1, TILE),
                                        (
                                            local_batch * (CONV_KERNEL - 1)
                                            + history_row,
                                            0,
                                        ),
                                    ),
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (history_offset + history_row, candidate_head),
                                    ),
                                )
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index < 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(
                                selected_history,
                                (CONV_KERNEL - 1, TILE),
                                (local_batch, 0),
                            )
                            conv_stage.install_history(history_view)
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_row in range(2):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (cache_row, candidate_head),
                                    ),
                                    tile_slice(
                                        history_view, (1, TILE), (cache_row + 1, 0)
                                    ),
                                )
                            conv_stage.convolve_sequence(
                                local_batch,
                                projection_stage.projection_fp32,
                                tile_slice(
                                    conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)
                                ),
                            )
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = (
                            batch_start
                            + subblock_idx * batches_per_subblock
                            + local_batch
                        )
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index >= 0:
                            state_view = _conv_slot(conv_state_gm, cache_index)
                            for cache_token in range(self.seq_len):
                                mem_copy(
                                    tile_slice(
                                        state_view,
                                        (1, TILE),
                                        (cache_token + 2, candidate_head),
                                    ),
                                    tile_slice(
                                        conv_stage.raw_bf16,
                                        (1, TILE),
                                        (local_batch * self.seq_len + cache_token, 0),
                                    ),
                                )
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        q_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        k_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head - self.num_heads),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
            else:
                projection_stage.publish_source(
                    tile_slice(
                        v_workspace_gm,
                        (projection_stage.row_capacity, TILE),
                        (0, projection_head - 2 * self.num_heads),
                    ),
                    conv_stage.output_bf16,
                    subblock_idx,
                )
        else:
            projection_stage.project(
                hidden_gm, output_gate_weight_gm, projection_head, k_tiles
            )
            projection_stage.publish(
                tile_slice(
                    output_gate_workspace_gm,
                    (projection_stage.row_capacity, TILE),
                    (0, projection_head),
                ),
                subblock_idx,
            )
        vec_sync_all()

    @jit
    def _run_frontend_main_task(
        self,
        projection_stage: ProjectionStage,
        conv_stage: ConvSiluStage,
        low_rank_stage: LowRankDecayStage,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        projection_kind,
        projection_head,
        batch_start,
        batch_count,
        subblock_idx,
        k_tiles,
    ):
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * TILE), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(
                projection_stage,
                conv_stage,
                tile_slice(hidden_gm, hidden_tile, (row_tile, 0)),
                tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)),
                qkv_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                projection_kind,
                projection_head,
                batch_start,
                batch_count,
                subblock_idx,
                k_tiles,
            )
        else:
            low_rank_stage.project(
                tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(hidden_gm, hidden_tile, (row_tile, 0)),
                fa_weight_gm,
                fb_weight_gm,
                k_tiles,
                subblock_idx,
            )

    @jit
    def _prefetch_n384_panel(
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
        logical_n = n_macro * 3 + panel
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
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index >= 0:
                    state_view = _conv_slot(conv_state_gm, cache_index)
                    mem_copy(
                        tile_slice(
                            selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)
                        ),
                        tile_slice(
                            state_view[
                                history_offset : history_offset + CONV_KERNEL - 1, None
                            ],
                            (CONV_KERNEL - 1, TILE),
                            (0, logical_n),
                        ),
                    )

    @jit
    def _consume_n384_panel(
        self,
        projection_stage: _ResidentN384ProjectionStage,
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
                        tile_slice(state_view[0:2, None], (2, TILE), (0, logical_n)),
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
                            conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)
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
    def _consume_n384_triplet(
        self,
        projection_stage: _ResidentN384ProjectionStage,
        conv_stage: ConvSiluStage,
        selected_history,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        m_group,
        n_macro,
        batch_base,
        batches_per_subblock,
        subblock_idx,
    ):
        history0 = tile_slice(
            selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0)
        )
        history1 = tile_slice(
            selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0)
        )
        history2 = tile_slice(
            selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0)
        )
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(
            conv_stage,
            history0,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            0,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history1,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            1,
        )
        self._prefetch_n384_panel(
            conv_stage,
            history2,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            n_macro,
            batch_base,
            batches_per_subblock,
            2,
        )
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history0,
            weight0,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            0,
        )
        projection_stage.acquire_result1()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history1,
            weight1,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            1,
        )
        projection_stage.acquire_result2()
        self._consume_n384_panel(
            projection_stage,
            conv_stage,
            history2,
            weight2,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            output_gate_workspace_gm,
            conv_state_gm,
            conv_state_indices_gm,
            m_group,
            n_macro,
            batch_base,
            batches_per_subblock,
            subblock_idx,
            2,
        )

    @jit
    def _frontend_adaptive_n384(
        self,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
    ):
        """将每组的八个 M128xN384 任务均衡分配到启动网格。"""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        task_count = self.batch_groups * self.projection_groups
        batches_per_subblock = BATCH_TILE // 2

        # 按 N 优先排序，保留已经验证的 B64 映射。运行时网格步长
        # 使 28 AIC 和 32 AIC 启动时的任务数都保持均衡。
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = m_group * BATCH_TILE + subblock_idx * batches_per_subblock
            onchip_rewind(reset_sync_id=True)
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage(
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                projection_stage.matmul_hidden3_fa(
                    hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles
                )
                projection_stage.publish_gate(
                    output_gate_workspace_gm, m_group, subblock_idx
                )
                projection_stage.project_fb(
                    decay_workspace_gm, fb_weight_gm, m_group, subblock_idx
                )
            else:
                projection_stage = _ResidentN384ProjectionStage(
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                conv_stage = ConvSiluStage(self.seq_len, TILE // 2)
                selected_history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * batches_per_subblock * (CONV_KERNEL - 1), TILE)),
                )
                if n_macro < QKV_PANEL_COUNT:
                    projection_stage.matmul_hidden3(
                        hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles
                    )
                else:
                    projection_stage.matmul_hidden3(
                        hidden_gm,
                        output_gate_weight_gm,
                        m_group,
                        n_macro - QKV_PANEL_COUNT,
                        k_tiles,
                    )
                self._consume_n384_triplet(
                    projection_stage,
                    conv_stage,
                    selected_history,
                    q_workspace_gm,
                    k_workspace_gm,
                    v_workspace_gm,
                    output_gate_workspace_gm,
                    conv_state_gm,
                    conv_state_indices_gm,
                    conv_accepted_gm,
                    conv_weight_gm,
                    m_group,
                    n_macro,
                    batch_base,
                    batches_per_subblock,
                    subblock_idx,
                )

    @jit
    def _frontend_adaptive_auxiliary(
        self,
        decay_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        hidden_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
    ):
        """将 Beta 和多波次 decay 任务分配给负载最轻的 AIC。"""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = (
            self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        )
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage(
                    row_count=TILE,
                    row_capacity=TILE,
                    tile_width=BETA_TILE,
                    input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                    weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
                )
                beta_stage.project_to_gm(
                    tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)),
                    beta_weight_gm,
                    tile_slice(beta_workspace_gm, (TILE, BETA_TILE), (m_group, 0)),
                    0,
                    k_tiles,
                )
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage(
                    row_count=TILE,
                    row_capacity=TILE,
                    input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                    weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
                )
                low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
                low_rank_stage.project(
                    tile_slice(
                        decay_workspace_gm, (TILE, self.num_heads * TILE), (m_group, 0)
                    ),
                    tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)),
                    fa_weight_gm,
                    fb_weight_gm,
                    k_tiles,
                    subblock_idx,
                )

    @jit
    def _frontend_tail(
        self,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
    ):
        """严格沿用主机模型的任务顺序，各核独立推进，不使用网格屏障。"""
        self.seq_len = S8_SEQUENCE_LENGTH
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = replay_decay_gm.indices.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        frontend_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage(
            row_count=128,
            row_capacity=128,
            input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
            weight_l2_cache_ctl=frontend_weight_l2_cache_ctl,
        )
        full_conv = ConvSiluStage(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage(full_stage, self.num_heads)
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_frontend_main_task(
                full_stage,
                full_conv,
                full_decay,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                projection_kind,
                projection_head,
                group * 16,
                16,
                subblock_idx,
                k_tiles,
            )

        # M128 占用 L0C 空间。将地址和标识复用于 M64 前，先排空本核流水线；
        # LowerRingBuffer 负责结束配对 AIV 的 CrossCore 资源生命周期。
        # 这些操作都在核内完成，不使用网格屏障。
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (
            groups == 3 and block_idx < THREE_GROUP_HALF_PROJECTION_CORE_COUNT
        ):
            half_stage = ProjectionStage(
                row_count=64,
                row_capacity=64,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=frontend_weight_l2_cache_ctl,
            )
            half_conv = ConvSiluStage(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + (block_idx % 2) * 8
            self._run_frontend_main_task(
                half_stage,
                half_conv,
                half_decay,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                hidden_gm,
                qkv_weight_gm,
                fa_weight_gm,
                fb_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                projection_kind,
                projection_head,
                batch_start,
                8,
                subblock_idx,
                k_tiles,
            )
            cube_sync_all()
            vec_sync_all()

        onchip_rewind(reset_sync_id=True)
        quarter_core = (
            0
            if groups == 2
            else THREE_GROUP_HALF_PROJECTION_CORE_COUNT
            if groups == 3
            else 8
        )
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage(
                row_count=32,
                row_capacity=32,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=frontend_weight_l2_cache_ctl,
            )
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(
                tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)),
                output_gate_weight_gm,
                projection_head,
                k_tiles,
            )
            quarter_stage.publish(
                tile_slice(
                    output_gate_workspace_gm, (32, TILE), (row_tile, projection_head)
                ),
                subblock_idx,
            )
            cube_sync_all()
            vec_sync_all()

        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if (
                block_idx >= THREE_GROUP_HALF_PROJECTION_CORE_COUNT
                and block_idx <= 20
                and block_idx % 4 == 0
            ):
                beta_group = (block_idx - THREE_GROUP_HALF_PROJECTION_CORE_COUNT) // 4
        else:
            if block_idx >= FOUR_GROUP_BETA_CORE_START and block_idx < 28:
                beta_group = block_idx - FOUR_GROUP_BETA_CORE_START
        if beta_group >= 0:
            beta_stage = ProjectionStage(
                row_count=128,
                row_capacity=128,
                tile_width=BETA_TILE,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=frontend_weight_l2_cache_ctl,
            )
            beta_stage.project_to_gm(
                tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)),
                beta_weight_gm,
                tile_slice(beta_workspace_gm, (128, BETA_TILE), (beta_group, 0)),
                0,
                k_tiles,
            )

    @jit
    def _frontend_flat_m128(
        self,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
    ):
        self.seq_len = S8_SEQUENCE_LENGTH
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        groups = replay_decay_gm.indices.shape[0] // BATCH_TILE
        task_count = groups * PROJECTION_TASK_COUNT
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * TILE), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE), alignment=(16, 16))

        projection_stage = ProjectionStage(
            row_count=128,
            input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
            weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
            row_capacity=128,
        )
        conv_stage = ConvSiluStage(self.seq_len, 64, row_capacity=64)
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // PROJECTION_TASK_COUNT
                projection = task - group * PROJECTION_TASK_COUNT
                batch_start = group * 16
                self._run_qkvg_task(
                    projection_stage,
                    conv_stage,
                    tile_slice(hidden_gm, hidden_tile, (group, 0)),
                    tile_slice(q_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(k_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(v_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)),
                    qkv_weight_gm,
                    output_gate_weight_gm,
                    conv_state_gm,
                    conv_state_indices_gm,
                    conv_accepted_gm,
                    conv_weight_gm,
                    projection_kind=(0 if projection < 18 else 1),
                    projection_head=(
                        projection if projection < 18 else projection - 18
                    ),
                    batch_start=batch_start,
                    batch_count=16,
                    subblock_idx=subblock_idx,
                    k_tiles=k_tiles,
                )

        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start

        if aux_kind == 0:
            auxiliary_stage = ProjectionStage(
                row_count=128,
                row_capacity=128,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
            )
            low_rank_stage = LowRankDecayStage(auxiliary_stage, self.num_heads)
            low_rank_stage.project(
                tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)),
                tile_slice(hidden_gm, hidden_tile, (aux_group, 0)),
                fa_weight_gm,
                fb_weight_gm,
                k_tiles,
                subblock_idx,
            )
        elif aux_kind == 1:
            beta_stage = ProjectionStage(
                row_count=128,
                row_capacity=128,
                tile_width=BETA_TILE,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl,
            )
            beta_stage.project_to_gm(
                tile_slice(hidden_gm, hidden_tile, (aux_group, 0)),
                beta_weight_gm,
                tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)),
                0,
                k_tiles,
            )

    @jit
    def _frontend_24_single_group(
        self,
        q_workspace_gm,
        k_workspace_gm,
        v_workspace_gm,
        decay_workspace_gm,
        output_gate_workspace_gm,
        beta_workspace_gm,
        fa_workspace_gm,
        norm_exchange_gm,
        hidden_gm,
        qkv_weight_gm,
        fa_weight_gm,
        fb_weight_gm,
        beta_weight_gm,
        output_gate_weight_gm,
        conv_state_gm,
        conv_state_indices_gm,
        conv_accepted_gm,
        conv_weight_gm,
    ):
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage(
                self.row_count,
                self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl,
            )
            conv_stage = ConvSiluStage(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(
                projection_stage,
                conv_stage,
                hidden_gm,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                output_gate_workspace_gm,
                qkv_weight_gm,
                output_gate_weight_gm,
                conv_state_gm,
                conv_state_indices_gm,
                conv_accepted_gm,
                conv_weight_gm,
                0,
                block_idx,
                0,
                BATCH_TILE,
                subblock_idx,
                k_tiles,
            )
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage(
                    self.row_count,
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                first_kc = (
                    (block_idx - 18) * FULL_FA_K_TILE_COUNT
                    if block_idx < 21
                    else 18 + (block_idx - 21) * 5
                )
                kc_count = FULL_FA_K_TILE_COUNT if block_idx < 21 else 5
                accumulator = from_tensor(
                    projection_stage.l0c.next_write(),
                    layout=make_layout(projection_stage.l0c_shape),
                    data_format="nz",
                )
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = from_tensor(
                        projection_stage.a_l1.next_write(),
                        layout=make_layout(projection_stage.a_l1_shape),
                        data_format="nz",
                    )
                    b_slot = projection_stage.b_l1.next_write()
                    mem_copy(
                        a_slot,
                        tile_slice(hidden_gm, (128, 256), (0, kc)),
                        options=copy_options(
                            l2_cache_ctl=self.projection_input_l2_cache_ctl
                        ),
                    )
                    mem_copy(
                        b_slot,
                        tile_slice(fa_weight_gm, (128, 256), (0, kc)),
                        options=copy_options(
                            l2_cache_ctl=self.projection_weight_l2_cache_ctl
                        ),
                    )
                    for ks in range(2):
                        a_input = from_tensor(
                            projection_stage.l0a.next_write(),
                            layout=make_layout(projection_stage.l0a_shape),
                            data_format="nz",
                        )
                        b_input = projection_stage.l0b.next_write()
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(
                            accumulator,
                            a_input,
                            b_input,
                            init=local_kc == 0 and ks == 0,
                        )
                mem_copy(
                    norm_exchange_gm,
                    from_tensor(
                        projection_stage.l0c.next_read(),
                        layout=make_layout(projection_stage.l0c_shape),
                        data_format="nz",
                    ),
                    options=copy_options(atomic_add=True),
                )
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(
                    hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles
                )
                projection_stage.publish(
                    tile_slice(
                        output_gate_workspace_gm, (128, 128), (0, block_idx - 18)
                    ),
                    subblock_idx,
                )
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = from_tensor(
                    RingBuffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((128 * 128,)),
                        depth=1,
                        data_format="nd",
                    ).next_write(),
                    layout=make_layout((self.row_count, 128)),
                    data_format="nz",
                )
                fb_l1 = RingBuffer(
                    MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1
                ).next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(
                    fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0))
                )
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(
                    tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)),
                    from_tensor(
                        projection_stage.l0c.next_read(),
                        layout=make_layout(projection_stage.l0c_shape),
                        data_format="nz",
                    ),
                )
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(
                    MemLoc.UB, dtypes.float32, make_layout((64 * 128,))
                ).view(self.projection_row_block, 128)
                f_half = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((64 * 128,))
                ).view(self.projection_row_block, 128)
                with vf(mode="simd"):
                    full, _ = update_mask(VL, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(self.projection_row_block * 128 // VL):
                        vstore(acc_half, segment * VL, zero, full)
                vec_sync_all()
                mem_copy(
                    tile_slice(
                        norm_exchange_gm,
                        make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0),
                    ),
                    acc_half,
                )
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(
                    acc_half,
                    tile_slice(
                        norm_exchange_gm,
                        make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0),
                    ),
                )
                vec_sync_all()
                with vf(mode="simd"):
                    full, _ = update_mask(VL, elem_bits=32)
                    for segment in range(self.projection_row_block * 128 // VL):
                        offset = segment * VL
                        value = vcast(
                            vload(acc_half, offset), dtypes.bfloat16, mask=full
                        )
                        vstore_pack(
                            f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16
                        )
                vec_sync_all()
                mem_copy(
                    tile_slice(
                        fa_workspace_gm,
                        make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0),
                    ),
                    f_half,
                )
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage(
                    self.row_count,
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                fused.project(
                    hidden_gm,
                    output_gate_weight_gm,
                    beta_weight_gm,
                    tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)),
                    beta_workspace_gm,
                    subblock_idx,
                )
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage(
                    self.row_count,
                    self.projection_input_l2_cache_ctl,
                    self.projection_weight_l2_cache_ctl,
                )
                f_l1 = from_tensor(
                    RingBuffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((128 * 128,)),
                        depth=1,
                        data_format="nd",
                    ).next_write(),
                    layout=make_layout((self.row_count, 128)),
                    data_format="nz",
                )
                fb_l1 = RingBuffer(
                    MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1
                ).next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(
                    tile_slice(decay_workspace_gm, (128, 128), (0, 5)),
                    from_tensor(
                        projection_stage.l0c.next_read(),
                        layout=make_layout(projection_stage.l0c_shape),
                        data_format="nz",
                    ),
                )
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _frontend_large(
        self,
        out_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor,
        norm_exchange_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor,
        o_proj_weight_gm: Tensor,
        a_log_gm: Tensor,
        dt_bias_gm: Tensor,
        initial_state_gm: Tensor,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        scale_value: float,
        lower_bound: float,
        rms_norm_eps: float,
    ):
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = (
                group_idx * 9 + local_idx
                if local_idx < 9
                else (
                    18 + group_idx * 3 + local_idx - 9
                    if local_idx < PROJECTION_CORES_PER_CORE_GROUP
                    else PROJECTION_TASK_COUNT + group_idx
                    if local_idx == PROJECTION_CORES_PER_CORE_GROUP
                    else 26 + group_idx * 3 + local_idx - 13
                )
            )
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage(
                self.row_count,
                self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl,
                tile_width=BETA_TILE,
            )
            beta_stage.project_to_gm(
                hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles
            )
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage(
                self.row_count,
                self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl,
            )
            low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
            conv_stage = ConvSiluStage(self.seq_len, self.projection_row_block)
            selected_history = Buffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)),
            )
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(
                            tile_slice(
                                conv_weight_gm[projection, value_head, None, None],
                                (CONV_KERNEL, TILE),
                                (0, 0),
                            )
                        )
                        for local_batch in range(batches_per_subblock):
                            batch_index = (
                                subblock_idx * batches_per_subblock + local_batch
                            )
                            cache_index = dtypes.int64(
                                conv_state_indices_gm[batch_index]
                            )
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = (
                                conv_accepted - 1 if conv_accepted > 0 else 0
                            )
                            if cache_index >= 0:
                                state_view = _conv_slot(conv_state_gm, cache_index)
                                for history_row in range(CONV_KERNEL - 1):
                                    mem_copy(
                                        tile_slice(
                                            selected_history,
                                            (1, TILE),
                                            (
                                                local_batch * (CONV_KERNEL - 1)
                                                + history_row,
                                                0,
                                            ),
                                        ),
                                        tile_slice(
                                            state_view,
                                            (1, TILE),
                                            (
                                                history_offset + history_row,
                                                channel_tile,
                                            ),
                                        ),
                                    )
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = (
                                subblock_idx * batches_per_subblock + local_batch
                            )
                            cache_index = dtypes.int64(
                                conv_state_indices_gm[batch_index]
                            )
                            if cache_index < 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(
                                    selected_history,
                                    (CONV_KERNEL - 1, TILE),
                                    (local_batch, 0),
                                )
                                conv_stage.install_history(history_view)
                                state_view = _conv_slot(conv_state_gm, cache_index)
                                for cache_row in range(2):
                                    mem_copy(
                                        tile_slice(
                                            state_view,
                                            (1, TILE),
                                            (cache_row, projection_head),
                                        ),
                                        tile_slice(
                                            history_view, (1, TILE), (cache_row + 1, 0)
                                        ),
                                    )
                                conv_stage.convolve_sequence(
                                    local_batch,
                                    projection_stage.projection_fp32,
                                    tile_slice(
                                        conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)
                                    ),
                                )
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        for local_batch in range(batches_per_subblock):
                            batch_index = (
                                subblock_idx * batches_per_subblock + local_batch
                            )
                            cache_index = dtypes.int64(
                                conv_state_indices_gm[batch_index]
                            )
                            if cache_index >= 0:
                                state_view = _conv_slot(conv_state_gm, cache_index)
                                for cache_token in range(self.seq_len):
                                    mem_copy(
                                        tile_slice(
                                            state_view,
                                            (1, TILE),
                                            (cache_token + 2, projection_head),
                                        ),
                                        tile_slice(
                                            conv_stage.raw_bf16,
                                            (1, TILE),
                                            (
                                                local_batch * self.seq_len
                                                + cache_token,
                                                0,
                                            ),
                                        ),
                                    )
                vec_sync_all()
                if n_idx < self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(q_workspace_gm, (128, TILE), (0, n_idx)),
                        conv_stage.output_bf16,
                        subblock_idx,
                    )
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(
                            k_workspace_gm, (128, TILE), (0, n_idx - self.num_heads)
                        ),
                        conv_stage.output_bf16,
                        subblock_idx,
                    )
                else:
                    projection_stage.publish_source(
                        tile_slice(
                            v_workspace_gm, (128, TILE), (0, n_idx - 2 * self.num_heads)
                        ),
                        conv_stage.output_bf16,
                        subblock_idx,
                    )
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(
                    hidden_gm, output_gate_weight_gm, output_head, k_tiles
                )
                projection_stage.publish(
                    tile_slice(output_gate_workspace_gm, (128, TILE), (0, output_head)),
                    subblock_idx,
                )
            if block_idx == self.low_rank_block:
                low_rank_stage.project(
                    decay_workspace_gm,
                    hidden_gm,
                    fa_weight_gm,
                    fb_weight_gm,
                    k_tiles,
                    subblock_idx,
                )


# S8 递推中的检查点预取与门控写回。
S8_CHECKPOINT_PREFETCH_TOKEN = S8_SEQUENCE_LENGTH - 2


class _RawRecurrentContext(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    decay: Tensor
    beta: Tensor
    initial: Tensor
    replay_u: ReplayPool
    replay_k: ReplayPool
    replay_decay: ReplayPool
    scale: float
    lower: float


@jit
def _run_raw_recurrent_item(
    recurrent,
    context,
    batch,
    head,
    raw,
    item,
    *,
    checkpoint_prefetched: bool = False,
    next_batch=0,
    next_head=0,
    next_valid=False,
):
    (q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower) = (
        context
    )
    base = batch * 8
    if const_expr(checkpoint_prefetched):
        recurrent.state = recurrent.state_ring.next_read()
    else:
        recurrent.load_state(
            tile_slice(_checkpoint_head(initial, batch, head), (128, 128), (0, 0))
        )
    recurrent.prefetch_inputs(
        tile_slice(k, (1, 128), (base, head)),
        tile_slice(q, (1, 128), (base, head)),
        tile_slice(decay, (1, 128), (base, head)),
        tile_slice(v, (1, 128), (base, head)),
        tile_slice(beta, (1, 1), (base, head)),
    )
    for token in range(8):
        recurrent.normalize_qk(scale)
        recurrent.publish_replay_k(
            tile_slice(replay_head(replay_k, batch, head), (1, 128), (token, 0))
        )
        recurrent.activate_g_beta(lower, head)
        recurrent.publish_replay_decay(
            tile_slice(replay_head(replay_decay, batch, head), (1, 128), (token, 0))
        )
        if token + 1 < 8:
            recurrent.prefetch_inputs(
                tile_slice(k, (1, 128), (base + token + 1, head)),
                tile_slice(q, (1, 128), (base + token + 1, head)),
                tile_slice(decay, (1, 128), (base + token + 1, head)),
                tile_slice(v, (1, 128), (base + token + 1, head)),
                tile_slice(beta, (1, 1), (base + token + 1, head)),
            )
        if const_expr(checkpoint_prefetched):
            # token 7 的输入在 MTE2 队列中位于此次搬运之前。
            # 最后两个 token 使用当前槽位时，可以预取并填充另一个检查点槽位。
            if token == S8_CHECKPOINT_PREFETCH_TOKEN and next_valid:
                next_state = recurrent.state_ring.next_write()
                mem_copy(
                    next_state,
                    tile_slice(
                        _checkpoint_head(initial, next_batch, next_head),
                        (128, 128),
                        (0, 0),
                    ),
                    options=copy_options(l2_cache_ctl=recurrent.load_policy),
                )
        recurrent.compute_delta()
        recurrent.publish_replay_u(
            tile_slice(replay_head(replay_u, batch, head), (1, 128), (token, 0))
        )
        recurrent.update_state()
        mem_copy(tile_slice(raw, (1, 128), (item // 64 * 8 + token, 0)), recurrent.out)


class _RawGateContext(NamedTuple):
    q: Tensor
    gate: Tensor
    raw: Tensor
    eps: float


@jit
def _store_raw_gated_item(output_gate, context, batch, head, item):
    q, gate, raw, eps = context
    output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 8, head)))
    for token in range(8):
        if token + 1 < 8:
            output_gate.issue_gate(
                tile_slice(gate, (1, 128), (batch * 8 + token + 1, head))
            )
        output_gate.apply_and_store(
            tile_slice(q, (1, 128), (batch * 8 + token, head)),
            eps,
            tile_slice(raw, (1, 128), (item // 64 * 8 + token, 0)),
        )


@jit
def _head_stream_persistent_raw_round(recurrent, context, raw, first, row, chunk):
    item = first + row * 64
    batch = chunk * 32 + item % 32
    head = item // 32
    next_item = item + 64
    next_batch = chunk * 32 + next_item % 32
    next_head = next_item // 32
    next_valid = next_item < 384
    if next_item >= 384:
        # 每个完整窗口消耗每个 AIV 的六个状态槽位。处理最后一个任务时，
        # 发布下一窗口的首个槽位，以保持两个环形缓冲阶段的推进顺序。
        next_batch = (chunk + 1) * 32 + first % 32
        next_head = first // 32
        next_valid = next_batch < context.initial.indices.shape[0]
    _run_raw_recurrent_item(
        recurrent,
        context,
        batch,
        head,
        raw,
        item,
        checkpoint_prefetched=True,
        next_batch=next_batch,
        next_head=next_head,
        next_valid=next_valid,
    )


class GridScheduleBackendOperations:
    @jit
    def _run_backend_stream(
        self,
        out_gm: Tensor,
        q_workspace_gm: Tensor,
        k_workspace_gm: Tensor,
        v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor,
        norm_exchange_gm: Tensor,
        hidden_gm: Tensor,
        qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor,
        fb_weight_gm: Tensor,
        beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor,
        o_proj_weight_gm: Tensor,
        a_log_gm: Tensor,
        dt_bias_gm: Tensor,
        initial_state_gm: Tensor,
        replay_u_gm: ReplayPool,
        replay_k_gm: ReplayPool,
        replay_decay_gm: ReplayPool,
        conv_state_gm,
        conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor,
        scale_value: float,
        lower_bound: float,
        rms_norm_eps: float,
    ):
        batch_size = replay_decay_gm.indices.shape[0]
        total = batch_size * TP16_HEADS
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(
            TILE,
            self.num_heads,
            state_key_unroll=KDA_STATE_KEY_UNROLL,
            state_update_unroll=KDA_STATE_UPDATE_UNROLL,
        )
        output_gate_stage = OutputGateStage()
        if const_expr(self.block_num == 8):
            output_projection_stage = _TiledOutputProjectionStage(
                self.output_tile_width,
                chunk_rows,
                kc=384,
                tiles_per_core=self.output_tiles_per_core,
                row_capacity=64,
                resident_input=True,
                resident_weight=False,
                tile_stride=1,
                l0c_depth=2,
            )
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = _TiledOutputProjectionStage(
                self.output_tile_width,
                chunk_rows,
                kc=384,
                tiles_per_core=self.output_tiles_per_core,
                row_capacity=64,
                resident_input=False,
                resident_weight=False,
                tile_stride=self.block_num,
                l0c_depth=2,
            )
        else:
            output_projection_stage = _TiledOutputProjectionStage(
                self.output_tile_width,
                chunk_rows,
                kc=384,
                tiles_per_core=self.output_tiles_per_core,
                row_capacity=64,
                resident_input=False,
                resident_weight=True,
                tile_stride=1,
                l0c_depth=1,
            )
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        if first_item < total:
            prefetch_recurrent_item(
                recurrent_stage,
                output_gate_stage,
                q_workspace_gm,
                k_workspace_gm,
                v_workspace_gm,
                decay_workspace_gm,
                output_gate_workspace_gm,
                beta_workspace_gm,
                first_item,
                batch_size,
                self.seq_len,
                TP16_HEADS,
                TILE,
                nb_group_batch=chunk_rows // self.seq_len,
            )
            prefetch_checkpoint_state(
                recurrent_stage,
                initial_state_gm,
                replay_k_gm,
                replay_decay_gm,
                first_item,
                batch_size,
                self.seq_len,
                TP16_HEADS,
                TILE,
                nb_group_batch=chunk_rows // self.seq_len,
            )
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave(
                    recurrent_stage,
                    output_gate_stage,
                    q_workspace_gm,
                    k_workspace_gm,
                    v_workspace_gm,
                    decay_workspace_gm,
                    output_gate_workspace_gm,
                    beta_workspace_gm,
                    initial_state_gm,
                    replay_u_gm,
                    replay_k_gm,
                    replay_decay_gm,
                    item,
                    item + 1,
                    batch_size,
                    self.seq_len,
                    TP16_HEADS,
                    TILE,
                    scale_value,
                    lower_bound,
                    rms_norm_eps,
                    defer_final_snapshot=True,
                    first_inputs_prefetched=True,
                    first_state_prefetched=True,
                    next_item_stride=2 * self.block_num,
                    nb_group_batch=chunk_rows // self.seq_len,
                )
            completed_before = (
                slot * slot_capacity if slot * slot_capacity < total else total
            )
            completed_after = (
                (slot + 1) * slot_capacity
                if (slot + 1) * slot_capacity < total
                else total
            )
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(
                    out_gm,
                    q_workspace_gm,
                    o_proj_weight_gm,
                    k_tiles=TP16_HEADS,
                    row_tile=chunk,
                )
            onchip_rewind(reset_sync_id=True)
