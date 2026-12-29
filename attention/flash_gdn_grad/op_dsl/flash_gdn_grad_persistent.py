# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDNGrad Persistent 顶层编排入口（公共状态与 Chunk 原语已拆分至 state/chunk 等模块）。"""

from __future__ import annotations

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    const_expr,
    dtypes,
    make_layout,
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.sync import (
    vec_sync_all,
    vec_sync_block_wait,
)

if __package__:
    from . import flash_gdn_grad as _flash_gdn_grad
    from .flash_gdn_grad_chunk import _finish_masked_track_chunk
    from .flash_gdn_grad_state import (
        StageTwoPersistentState,
        _finish_track_chunk,
        _prepare_native_aqk,
        _prepare_track_chunk,
    )
else:
    import flash_gdn_grad as _flash_gdn_grad
    from flash_gdn_grad_chunk import _finish_masked_track_chunk
    from flash_gdn_grad_state import (
        StageTwoPersistentState,
        _finish_track_chunk,
        _prepare_native_aqk,
        _prepare_track_chunk,
    )


@jit
def run_persistent_flash_gdn_grad(
    stage_two_gm_Aqk,
    stage_two_gm_w,
    stage_two_gm_v_new,
    stage_two_gm_g_cumsum,
    stage_two_gm_chunk_states,
    stage_two_gm_output_gradient,
    stage_two_gm_final_state_gradient,
    stage_two_gm_task_metadata,
    stage_two_gm_sequence_lengths,
    stage_two_gm_d_v_new,
    stage_two_gm_d_Aqk,
    stage_two_gm_d_qg,
    stage_two_gm_d_kg,
    stage_two_gm_d_w,
    stage_two_gm_d_gate_last,
    stage_two_gm_dh0,
    stage_two_gm_state_gradients,
    stage_two_gm_masked_aqk,
    stage_two_gm_masked_key,
    stage_two_gm_masked_v_new,
    stage_two_gm_masked_output_gradient,
    stage_two_gm_d_v_new_output,
    stage_two_gm_d_kg_scratch,
    stage_two_gm_d_v_new_scratch,
    stage_two_gm_d_v_new_low,
    stage_two_gm_d_qg_scratch,
    stage_two_gm_d_w_scratch,
    stage_two_gm_state_high,
    stage_two_gm_saved_state_high,
    stage_one_gm_effective_query,
    stage_one_gm_effective_key,
    stage_one_gm_value,
    stage_one_gm_activated_beta,
    stage_one_gm_Akk,
    stage_one_gm_g_cumsum,
    stage_one_gm_stage_two_d_v_new,
    stage_one_gm_stage_two_d_w,
    stage_one_gm_stage_two_d_qg,
    stage_one_gm_stage_two_d_kg,
    stage_one_gm_stage_two_d_Aqk,
    stage_one_gm_stage_two_d_gate_last,
    stage_one_gm_task_metadata,
    stage_one_gm_public_d_value,
    stage_one_gm_public_d_beta,
    stage_one_gm_raw_gate,
    stage_one_gm_A_log,
    stage_one_gm_dt_bias,
    stage_one_gm_q_rstd,
    stage_one_gm_k_rstd,
    stage_one_gm_public_d_query,
    stage_one_gm_public_d_key,
    stage_one_gm_public_d_gate,
    stage_one_gm_public_dA,
    stage_one_gm_public_dBias,
    stage_one_gm_inverse,
    stage_one_gm_values,
    stage_one_gm_keys,
    stage_one_gm_gamma,
    stage_one_gm_beta,
    stage_one_gm_d_v_new_low,
    stage_one_gm_d_w_low,
    stage_one_gm_weighted_v,
    stage_one_gm_weighted_k,
    stage_one_gm_d_beta_v,
    stage_one_gm_d_beta_k,
    stage_one_gm_d_beta_wy,
    stage_one_gm_d_lower_unmasked,
    stage_one_gm_d_qg,
    stage_one_gm_d_kg,
    stage_one_gm_d_gate_last,
    stage_one_gm_d_query_base,
    stage_one_gm_d_key_base,
    stage_one_gm_d_gate_base,
    stage_one_gm_query,
    stage_one_gm_d_Aqk,
    stage_one_gm_d_beta_matrix,
    stage_one_gm_d_query_pair,
    stage_one_gm_d_key_pair,
    stage_one_gm_d_gate_pair,
    stage_one_gm_d_beta_pair,
    stage_one_gm_d_value,
    stage_one_gm_d_beta,
    stage_one_fused_beta: dtypes.int64,
    stage_one_heads_per_key_head: dtypes.int64,
    stage_one_fused_gate: dtypes.int64,
    stage_one_has_bias: dtypes.int64,
    stage_one_use_l2norm: dtypes.int64,
    stage_one_softplus: dtypes.int64,
    padded_layout: dtypes.int64,
    stage_two_scale: dtypes.float32,
    stage_one_scale: dtypes.float32,
    stage_one_inverse_factor: dtypes.float32,
    stage_one_lower_bound: dtypes.float32,
    recomputed: Constexpr[bool],
    gm_owner_schedule,
):
    state_bytes = (
        (_flash_gdn_grad.VALUE_DIM // 2)
        * _flash_gdn_grad.KEY_DIM
        * _flash_gdn_grad.FP32_ELEMENT_BYTES
    )
    # 融合重算和反向共用 16 个跨核同步编号。两路单缓冲、UB 两项合并和 L1 系数合并各省一个。
    with _flash_gdn_grad._RetainedUBScope(
        state_bytes,
        compact_sync=recomputed,
    ):
        if const_expr(not recomputed):
            _flash_gdn_grad._initialize_backward_gradients(
                stage_one_gm_public_dA,
                stage_one_gm_public_dBias,
                stage_one_fused_gate,
                stage_one_gm_public_d_gate,
            )
        task_count = (
            stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_BATCH]
            * stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_VALUE_HEADS]
        )
        if (
            stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_STATUS]
            != _flash_gdn_grad.STATUS_OK
            or stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_MAGIC]
            != _flash_gdn_grad.MAGIC
            or stage_two_gm_task_metadata[_flash_gdn_grad.HEADER_ABI_VERSION]
            != _flash_gdn_grad.ABI_VERSION
        ):
            task_count = 0
        # 一个任务归属核负责一个序列/QK-head 组，dh0 在步骤间传递 FP32 逆向状态。
        groups = task_count // stage_one_heads_per_key_head
        # 每个 AIV 在 UB 起始位置保留 64×128 个 FP32 状态元素，跨 chunk 复用。
        _flash_gdn_grad.onchip_rewind(reset_sync_id=True)
        persistent_state_cache = Buffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((_flash_gdn_grad.VALUE_DIM // 2, _flash_gdn_grad.KEY_DIM)),
        )
        _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
        begin, end, step = _flash_gdn_grad._owner_loop_bounds(gm_owner_schedule, groups)
        for slot in range(begin, end, step):
            owner = _flash_gdn_grad._scheduled_owner(gm_owner_schedule, slot)
            first_task = owner * stage_one_heads_per_key_head
            chunks = _flash_gdn_grad._metadata._task_info(
                stage_two_gm_task_metadata, stage_two_gm_sequence_lengths, first_task
            )[3]
            # 空任务仍需传递 dht 并清零 padded 输出行。
            for reverse_index in range(max(chunks, 1)):
                chunk = max(chunks - reverse_index - 1, 0)
                for local_head in range(stage_one_heads_per_key_head):
                    task = first_task + local_head
                    # 逆序首块可能带尾行，后续块都完整。只有相邻两次迭代属于同一 head 才能复用预计算。
                    ahead_ready = (
                        stage_two_gm_g_cumsum.shape[-1] == 1
                        and stage_one_heads_per_key_head == 1
                        and chunk < chunks - 1
                    )
                    if not ahead_ready:
                        _prepare_track_chunk(
                            stage_two_gm_Aqk,
                            stage_one_gm_effective_query,
                            stage_two_gm_g_cumsum,
                            stage_two_gm_v_new,
                            stage_two_gm_output_gradient,
                            stage_two_gm_task_metadata,
                            stage_two_gm_sequence_lengths,
                            stage_two_gm_d_v_new,
                            stage_two_gm_d_Aqk,
                            stage_two_gm_state_gradients,
                            stage_two_gm_masked_v_new,
                            stage_two_gm_masked_output_gradient,
                            padded_layout,
                            task,
                            chunk,
                            caller_handoff=True,
                        )
                    if ahead_ready:
                        # 预计算的两个结果只由 Cube 发布，上一轮 AIV 已完成配对交接。
                        _flash_gdn_grad.cube_sync_all()
                        _flash_gdn_grad.cube_sync_block_arrive(PIPE.MTE3, 8, mode=2)
                        vec_sync_block_wait(PIPE.MTE2, 8, mode=2)
                        _flash_gdn_grad._state_cache_rewind(reset_sync_id=False)
                    else:
                        _flash_gdn_grad._sync_cube_vector_handoff(0)
                    state_step = StageTwoPersistentState(
                        stage_two_scale,
                        retain_state=True,
                        state_cache=persistent_state_cache,
                    )
                    state_step.run(
                        stage_one_gm_effective_key,
                        stage_two_gm_w,
                        stage_two_gm_g_cumsum,
                        stage_two_gm_d_v_new,
                        stage_two_gm_final_state_gradient,
                        stage_two_gm_task_metadata,
                        stage_two_gm_sequence_lengths,
                        stage_two_gm_state_gradients,
                        stage_two_gm_dh0,
                        stage_two_gm_Aqk,
                        stage_two_gm_output_gradient,
                        stage_two_gm_masked_aqk,
                        stage_two_gm_masked_output_gradient,
                        stage_two_gm_masked_key,
                        stage_two_gm_masked_v_new,
                        stage_two_gm_d_v_new_output,
                        padded_layout,
                        task,
                        chunk,
                    )
                    # 阶段 2 收尾只读 L1 中的 dH/dV，跨 AIV 的 GM 交接延迟到阶段 1 前。
                    vec_sync_all()
                    _flash_gdn_grad._state_cache_rewind()
                    # 为仍在消费的阶段2 L1操作数保留此前分配的地址区间。
                    retained_l1_prefix = Buffer(
                        MemLoc.L1,
                        dtypes.uint8,
                        make_layout((262144,)),
                        data_format="nd",
                    )
                    _finish_track_chunk(
                        stage_two_gm_v_new,
                        stage_two_gm_chunk_states,
                        stage_two_gm_output_gradient,
                        stage_two_gm_task_metadata,
                        stage_two_gm_sequence_lengths,
                        stage_two_gm_d_v_new,
                        stage_two_gm_d_qg,
                        stage_two_gm_d_kg,
                        stage_two_gm_d_w,
                        stage_two_gm_d_gate_last,
                        stage_two_gm_state_gradients,
                        stage_two_gm_masked_v_new,
                        stage_two_gm_masked_output_gradient,
                        stage_two_gm_d_v_new_scratch,
                        stage_two_gm_d_v_new_low,
                        stage_two_gm_d_kg_scratch,
                        stage_two_gm_d_qg_scratch,
                        stage_two_gm_d_w_scratch,
                        stage_two_gm_state_high,
                        stage_two_gm_saved_state_high,
                        stage_two_scale,
                        padded_layout,
                        task,
                        chunk,
                        caller_handoff=True,
                        resident_state_high=state_step.retained_state_high,
                        resident_dv_low=state_step.retained_dv_low,
                        carry_dw=True,
                    )
                    # 下方统一交接已等待当前阶段完成，无需在此重复往返与重置。

                    # 等待状态梯度写入完成，再复用片上存储。
                    _flash_gdn_grad._sync_cube_vector_handoff(2, reset_sync_id=True)
                    with _flash_gdn_grad._StageOneScratchScope(
                        compact_output=True,
                        carry_dw=True,
                    ):
                        _finish_masked_track_chunk(
                            stage_one_gm_effective_query,
                            stage_one_gm_effective_key,
                            stage_one_gm_value,
                            stage_one_gm_activated_beta,
                            stage_one_gm_Akk,
                            stage_two_gm_v_new,
                            stage_two_gm_chunk_states,
                            stage_two_gm_saved_state_high,
                            stage_one_gm_g_cumsum,
                            stage_one_gm_stage_two_d_v_new,
                            stage_one_gm_stage_two_d_w,
                            stage_one_gm_stage_two_d_qg,
                            stage_one_gm_stage_two_d_kg,
                            stage_one_gm_stage_two_d_Aqk,
                            stage_one_gm_stage_two_d_gate_last,
                            stage_one_gm_task_metadata,
                            stage_two_gm_sequence_lengths,
                            stage_one_gm_public_d_value,
                            stage_one_gm_public_d_beta,
                            stage_one_gm_raw_gate,
                            stage_one_gm_A_log,
                            stage_one_gm_dt_bias,
                            stage_one_gm_q_rstd,
                            stage_one_gm_k_rstd,
                            stage_one_gm_public_d_query,
                            stage_one_gm_public_d_key,
                            stage_one_gm_public_d_gate,
                            stage_one_gm_public_dA,
                            stage_one_gm_public_dBias,
                            stage_one_gm_inverse,
                            stage_one_gm_values,
                            stage_one_gm_keys,
                            stage_one_gm_gamma,
                            stage_one_gm_beta,
                            stage_one_gm_d_v_new_low,
                            stage_one_gm_d_w_low,
                            stage_one_gm_weighted_v,
                            stage_one_gm_weighted_k,
                            stage_one_gm_d_beta_v,
                            stage_one_gm_d_beta_k,
                            stage_one_gm_d_beta_wy,
                            stage_one_gm_d_lower_unmasked,
                            stage_one_gm_d_qg,
                            stage_one_gm_d_kg,
                            stage_one_gm_d_gate_last,
                            stage_one_gm_d_query_base,
                            stage_one_gm_d_key_base,
                            stage_one_gm_d_gate_base,
                            stage_one_gm_query,
                            stage_one_gm_d_Aqk,
                            stage_one_gm_d_beta_matrix,
                            stage_one_gm_d_query_pair,
                            stage_one_gm_d_key_pair,
                            stage_one_gm_d_gate_pair,
                            stage_one_gm_d_beta_pair,
                            stage_one_gm_d_value,
                            stage_one_gm_d_beta,
                            stage_one_scale,
                            stage_one_fused_beta,
                            stage_one_inverse_factor,
                            stage_one_heads_per_key_head,
                            stage_one_fused_gate,
                            stage_one_has_bias,
                            stage_one_use_l2norm,
                            stage_one_softplus,
                            stage_one_lower_bound,
                            padded_layout,
                            False,
                            task,
                            chunk,
                            carry_dv=True,
                            pack_partials=recomputed,
                            prefetch_sources=(
                                (
                                    stage_two_gm_output_gradient,
                                    stage_two_gm_state_gradients,
                                )
                                if stage_two_gm_g_cumsum.shape[-1] == 1
                                else None
                            ),
                        )
        # 任务循环结束后，epilogue 开始新的无条件地址分配阶段。
        _flash_gdn_grad._sync_cube_vector_handoff(3, reset_sync_id=True)
