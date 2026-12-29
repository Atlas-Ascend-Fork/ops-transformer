# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDNGrad 公共 Chunk 反向主干（StageOneMatmul、WY 反传与 _finish_masked_track_chunk）。"""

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
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    vcast,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vlts,
    vmem_bar,
    vmul,
    vpack,
    vreduce_sum,
    vreinterpret,
    vreinterpret_lanes,
    vselect,
    vstore,
    vstore_first,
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
    from . import flash_gdn_grad_state as _state
    from .flash_gdn_grad_state import _staged_cube_to_vector
    from .flash_gdn_grad_causal import (
        _StagedStageOneCausalOperandVector,
        _StagedStageOneCausalResultVector,
        DirectCausalDeltaVector,
        StageOneCausalOperandVector,
        StageOneCausalResultVector,
        StageOneInverseMaskVector,
    )
    from .flash_gdn_grad_outputs import (
        _StagedBaseGradientVector,
        _StagedBetaCombineVector,
        _StagedStageOneVector,
        _StagedValueBetaEpilogueVector,
        BaseGradientVector,
        BetaCombineVector,
        SingleHeadOutputPipeline,
        StageOneVector,
        ValueBetaEpilogueVector,
        _ROWS_PER_VECTOR,
        _WY_LOAD_ENTRY_STATE,
        _WY_NEGATE_BEFORE_CAST,
        _WY_NO_RESIDUAL,
    )
else:
    import flash_gdn_grad as _flash_gdn_grad
    import flash_gdn_grad_state as _state
    from flash_gdn_grad_state import _staged_cube_to_vector
    from flash_gdn_grad_causal import (
        _StagedStageOneCausalOperandVector,
        _StagedStageOneCausalResultVector,
        DirectCausalDeltaVector,
        StageOneCausalOperandVector,
        StageOneCausalResultVector,
        StageOneInverseMaskVector,
    )
    from flash_gdn_grad_outputs import (
        _StagedBaseGradientVector,
        _StagedBetaCombineVector,
        _StagedStageOneVector,
        _StagedValueBetaEpilogueVector,
        BaseGradientVector,
        BetaCombineVector,
        SingleHeadOutputPipeline,
        StageOneVector,
        ValueBetaEpilogueVector,
        _ROWS_PER_VECTOR,
        _WY_LOAD_ENTRY_STATE,
        _WY_NEGATE_BEFORE_CAST,
        _WY_NO_RESIDUAL,
    )


_STATE_ROW_GROUPS = 2
_WY_HANDOFF_ID = 7


class StageOneMatmul:
    """计算 WY、逆矩阵及因果矩阵梯度所需的 Cube 矩阵乘。"""

    def __init__(self, causal_results=None, causal_l1=None, stacked_matrix=None):
        self.weighted_l1 = None
        self.reuse_low_gradients = False
        self.fixed_inverse = False
        self.carry_dv = False
        self.stacked_matrix = stacked_matrix
        self.use_stacked = stacked_matrix is not None
        self.causal_l1 = causal_l1
        self.direct_results = causal_results is not None
        self.causal_results = causal_results
        # 每次矩阵乘先消费完 L0 输入，再加载下一对操作数。
        self._operand_a_storage = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self._operand_b_storage = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        if self.use_stacked:
            self.stacked_a = _flash_gdn_grad._MatrixSlotView(
                self._operand_a_storage,
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
            )
        # WY、逆矩阵和因果矩阵乘依次消费各结果。
        self.shared_c = _flash_gdn_grad._cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        # 融合 kernel 内阶段 1 在阶段 2 后执行，复用阶段 2 的 L0 地址范围，阶段 1 内各地址仍互不重叠。
        self.entry_state_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.KEY_DIM, _flash_gdn_grad.KEY_DIM)),
            depth=1,
        )
        self.inverse_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.gradient_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.inverse_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.gradient_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.SUPPORTED_HEAD_DIM, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.gradient_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            )
        )
        self.pair_left_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.pair_right_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.pair_left_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
        )
        self.pair_right_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
        )
        self.pair_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
            )
        )

        self.left_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.right_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.left_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.right_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.inverse_result_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
            )
        )
        self.matrix_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.feature_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.matrix_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.feature_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.SUPPORTED_HEAD_DIM, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.causal_result_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            )
        )

    def compute_weighted_beta_gradient(
        self, gm_inverse, gm_gradient, gm_result, cache_value=False
    ):
        if not self.fixed_inverse:
            mem_copy(self.inverse_l1.next_write(), gm_inverse)
        # persistent 复用上一阶段保留的 dV_new 面板。
        gradient = self.pair_left_l1 if cache_value else self.gradient_l1
        if not self.carry_dv:
            mem_copy(gradient.next_write(), gm_gradient)
        mem_copy(
            self.inverse_l0a.next_write(), self.inverse_l1.next_read().permute((1, 0))
        )
        mem_copy(
            self.gradient_l0b.next_write(),
            gradient.next_read().permute((1, 0)),
        )
        # 保留 FP32 结果供 d_value 和 beta 归约使用。
        matmul(
            (
                from_tensor(
                    self.gradient_l0c.next_write(),
                    data_format="nz",
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                )
                if self.use_stacked
                else self.gradient_l0c.next_write()
            ),
            self.inverse_l0a.next_read(),
            self.gradient_l0b.next_read(),
            init=True,
        )
        mem_copy(
            gm_result,
            (
                from_tensor(
                    self.gradient_l0c.next_read(),
                    data_format="nz",
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                )
                if self.use_stacked
                else self.gradient_l0c.next_read()
            ),
        )

    def compute_dkb(self, negative_dvb, state, gm_result, resident=False):
        """使用一次低精度 dvb 直接乘入口状态。"""
        if not resident:
            mem_copy(self.gradient_l1.next_write(), negative_dvb)
        if state is not None:
            mem_copy(self.entry_state_l1.next_write(), state)
        mem_copy(
            self.pair_left_l0a.next_write(),
            negative_dvb if resident else self.gradient_l1.next_read(),
        )
        mem_copy(
            self._operand_b_storage.next_write(),
            self.entry_state_l1.next_read().permute((1, 0)),
        )
        matmul(
            (
                from_tensor(
                    self.gradient_l0c.next_write(),
                    data_format="nz",
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                )
                if self.use_stacked
                else self.gradient_l0c.next_write()
            ),
            self.pair_left_l0a.next_read(),
            self._operand_b_storage.next_read(),
            init=True,
        )
        mem_copy(
            gm_result,
            (
                from_tensor(
                    self.gradient_l0c.next_read(),
                    data_format="nz",
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                )
                if self.use_stacked
                else self.gradient_l0c.next_read()
            ),
        )

    def compute_inverse_chain(
        self,
        gm_inverse,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_lower_unmasked,
    ):
        # 复用 gm_weighted_k 和 gm_weighted_v 读取 BF16 的 dvb 和 v_new。
        pair_sum = (
            from_tensor(
                self.pair_l0c.next_write(),
                data_format="nz",
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
                ),
            )
            if self.use_stacked
            else self.pair_l0c.next_write()
        )
        if const_expr(self.weighted_l1 is not None):
            mem_copy(self.pair_left_l0a.next_write(), self.weighted_l1[0])
            mem_copy(self.pair_right_l0b.next_write(), self.weighted_l1[1])
        else:
            mem_copy(self.pair_left_l1.next_write(), gm_weighted_k)
            mem_copy(self.pair_right_l1.next_write(), gm_weighted_v)
            mem_copy(self.pair_left_l0a.next_write(), self.pair_left_l1.next_read())
            mem_copy(self.pair_right_l0b.next_write(), self.pair_right_l1.next_read())
        # 保存模式已在左操作数中合入负号，其余路径在消费端取负。
        matmul(
            pair_sum,
            self.pair_left_l0a.next_read(),
            self.pair_right_l0b.next_read(),
            init=True,
        )
        if const_expr(self.direct_results):
            mem_copy(
                from_tensor(
                    self.causal_results[2],
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE)
                    ),
                ),
                from_tensor(
                    from_tensor(
                        self.pair_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout(
                            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
                        ),
                    )
                    if self.use_stacked
                    else self.pair_l0c.next_read(),
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
                    ),
                ).partition(dim=0),
            )
        else:
            mem_copy(
                gm_d_lower_unmasked,
                (
                    from_tensor(
                        self.pair_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout(
                            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
                        ),
                    )
                    if self.use_stacked
                    else self.pair_l0c.next_read()
                ),
            )

    def _load_causal_operands(self, gm_matrix, gm_feature, transpose_matrix: bool):
        if const_expr(self.direct_results):
            mem_copy(
                self.matrix_l0a.next_write(),
                gm_matrix.permute((1, 0)) if transpose_matrix else gm_matrix,
            )
            mem_copy(self.feature_l0b.next_write(), gm_feature.permute((1, 0)))
        else:
            mem_copy(self.matrix_l1.next_write(), gm_matrix)
            mem_copy(self.feature_l1.next_write(), gm_feature)
            mem_copy(
                self.matrix_l0a.next_write(),
                self.matrix_l1.next_read().permute((1, 0))
                if transpose_matrix
                else self.matrix_l1.next_read(),
            )
            mem_copy(
                self.feature_l0b.next_write(),
                self.feature_l1.next_read().permute((1, 0)),
            )

    def _accumulate_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        result,
        transpose_matrix: bool,
        initialize: bool,
    ):
        # 两次乘法使用同一系数矩阵，L0A 视图依次存活到高、低位计算，只有 feature 操作数变化。
        # 不增加存储，也不改变 FP32 累加顺序。
        self._load_causal_operands(gm_matrix, gm_feature_high, transpose_matrix)
        matrix = self.matrix_l0a.next_read()
        matmul(result, matrix, self.feature_l0b.next_read(), init=initialize)
        if const_expr(self.direct_results):
            mem_copy(self.feature_l0b.next_write(), gm_feature_low.permute((1, 0)))
        else:
            mem_copy(self.feature_l1.next_write(), gm_feature_low)
            mem_copy(
                self.feature_l0b.next_write(),
                self.feature_l1.next_read().permute((1, 0)),
            )
        matmul(result, matrix, self.feature_l0b.next_read(), init=False)

    def _compute_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        gm_output,
        transpose_matrix: bool,
        output_plane: Constexpr[int] = 0,
    ):
        result = (
            from_tensor(
                self.causal_result_l0c.next_write(),
                data_format="nz",
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                ),
            )
            if self.use_stacked
            else self.causal_result_l0c.next_write()
        )
        self._accumulate_causal_feature_split(
            gm_matrix, gm_feature_high, gm_feature_low, result, transpose_matrix, True
        )
        if const_expr(self.direct_results):
            mem_copy(
                self.causal_results[output_plane],
                from_tensor(
                    from_tensor(
                        self.causal_result_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout(
                            (
                                _flash_gdn_grad.CHUNK_SIZE,
                                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            )
                        ),
                    )
                    if self.use_stacked
                    else self.causal_result_l0c.next_read(),
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                ).partition(dim=0),
            )
        else:
            mem_copy(
                gm_output,
                (
                    from_tensor(
                        self.causal_result_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout(
                            (
                                _flash_gdn_grad.CHUNK_SIZE,
                                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            )
                        ),
                    )
                    if self.use_stacked
                    else self.causal_result_l0c.next_read()
                ),
            )

    def compute_causal(
        self,
        gm_output_matrix,
        gm_inverse_unweighted,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_query_exp,
        gm_d_key_col_output,
        gm_d_beta_matrix,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
    ):
        # dQ 只来自 Aqk 分支，dK 还要合并 lower_kk 的行、列贡献。
        if const_expr(self.direct_results):
            gm_query_exp = self.causal_l1[0]
            gm_key_exp = self.causal_l1[1]
            gm_key_inverse_exp = self.causal_l1[2]
            gm_query_exp_low = self.causal_l1[3]
            gm_key_exp_low = self.causal_l1[4]
            gm_key_inverse_exp_low = self.causal_l1[5]
            gm_output_matrix = self.causal_l1[6]
            gm_inverse_unweighted = self.causal_l1[7]
        # 共享行路径使用 beta*BF16(d_lower)，转置路径必须使用同一个 d_lower，并将 beta 放入拆分的 feature。
        # 独立舍入 beta*d_lower 会破坏 gate 导数行列项的抵消，逆序扫描会在 dA_log 中放大误差。
        if const_expr(self.use_stacked):
            self._stacked_query_beta(gm_key_inverse_exp, gm_key_inverse_exp_low)
        else:
            self._compute_causal_feature_split(
                gm_output_matrix,
                gm_key_inverse_exp,
                gm_key_inverse_exp_low,
                gm_d_query_exp,
                False,
            )
        column_sum = (
            from_tensor(
                self.causal_result_l0c.next_write(),
                data_format="nz",
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                ),
            )
            if self.use_stacked
            else self.causal_result_l0c.next_write()
        )
        self._accumulate_causal_feature_split(
            gm_output_matrix, gm_query_exp, gm_query_exp_low, column_sum, True, True
        )
        self._accumulate_causal_feature_split(
            gm_inverse_unweighted, gm_key_exp, gm_key_exp_low, column_sum, True, False
        )
        if const_expr(self.direct_results):
            mem_copy(
                self.causal_results[1],
                from_tensor(
                    from_tensor(
                        self.causal_result_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout(
                            (
                                _flash_gdn_grad.CHUNK_SIZE,
                                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            )
                        ),
                    )
                    if self.use_stacked
                    else self.causal_result_l0c.next_read(),
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                ).partition(dim=0),
            )
        else:
            mem_copy(
                gm_d_key_col_output,
                (
                    from_tensor(
                        self.causal_result_l0c.next_read(),
                        data_format="nz",
                        layout=make_layout(
                            (
                                _flash_gdn_grad.CHUNK_SIZE,
                                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                            )
                        ),
                    )
                    if self.use_stacked
                    else self.causal_result_l0c.next_read()
                ),
            )
        # beta 和行端 dK 共用乘积，无需除以 beta，兼容 beta 为零或 sigmoid 饱和。
        if const_expr(not self.use_stacked):
            self._compute_causal_feature_split(
                gm_inverse_unweighted,
                gm_key_inverse_exp,
                gm_key_inverse_exp_low,
                gm_d_beta_matrix,
                False,
                2,
            )

    def _stacked_query_beta(self, feature_high, feature_low):
        mem_copy(self.stacked_a.next_write(), self.stacked_matrix)
        a = self.stacked_a.next_read()
        mem_copy(self.feature_l0b.next_write(), feature_high.permute((1, 0)))
        result = self.shared_c.next_write()
        matmul(result, a, self.feature_l0b.next_read(), init=True)
        mem_copy(self.feature_l0b.next_write(), feature_low.permute((1, 0)))
        matmul(result, a, self.feature_l0b.next_read(), init=False)
        result_read = self.shared_c.next_read()
        # 两个半块都保留堆叠结果的 128 行 NZ 面板 stride；不能重解释为紧凑的 64 行矩阵。
        mem_copy(
            self.causal_results[0],
            tile_slice(
                result_read,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (0, 0),
            ).partition(dim=0),
        )
        mem_copy(
            self.causal_results[2],
            tile_slice(
                result_read,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (1, 0),
            ).partition(dim=0),
        )


class StageOneWyResultVector:
    """WY Cube 乘法结束后，归约 beta 梯度的两个分支。"""

    def __init__(self, shared: StageOneVector, packed_gate=False):
        self.packed_gate = packed_gate
        self.diagonal_value = shared.wy_diagonal_residual[0]
        self.block_fp32 = shared.batch_fp32
        self.block_bf16 = shared.batch_bf16
        self.block_beta = shared.batch_scalar
        self.reuse_inputs = False
        self.carry_dv = False

    @jit
    def process_chunk(
        self,
        gm_d_value,
        gm_d_key,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_d_beta,
        chunk,
        diagonal_ready=0,
    ):
        """归约 WY 的 beta 行梯度，按需恢复 FP32 单位项贡献。"""
        half_rows = _flash_gdn_grad.CHUNK_SIZE // 2
        row_tile = chunk * 2 + get_subblock_id()
        shape = (half_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        d_value, d_key, gamma = self.block_fp32
        values, keys = self.block_bf16
        mem_copy(d_value, tile_slice(gm_d_value, shape, (row_tile, 0)))
        mem_copy(d_key, tile_slice(gm_d_key, shape, (row_tile, 0)))
        if const_expr(not self.reuse_inputs):
            mem_copy(values, tile_slice(gm_values, shape, (row_tile, 0)))
            mem_copy(keys, tile_slice(gm_keys, shape, (row_tile, 0)))
            _flash_gdn_grad._load_gate_cache(
                gamma, gm_gamma, row_tile * shape[0], shape[0], shape[1], 0
            )
        self._reduce_beta_chunk(
            d_value, d_key, values, keys, gamma, self.block_beta, diagonal_ready
        )
        mem_copy(tile_slice(gm_d_beta, (half_rows,), (row_tile,)), self.block_beta)

    @jit
    def _reduce_beta_chunk(
        self, d_value, d_key, values, keys, gamma, out, diagonal_ready=0
    ):
        # 运行时开关在 VF 边界外的标量侧解析。
        if diagonal_ready:
            self._reduce_beta_chunk_constexpr(
                d_value,
                d_key,
                values,
                keys,
                gamma,
                out,
                True,
            )
        else:
            self._reduce_beta_chunk_constexpr(
                d_value,
                d_key,
                values,
                keys,
                gamma,
                out,
                False,
            )

    @jit
    def _reduce_beta_chunk_constexpr(
        self,
        d_value,
        d_key,
        values,
        keys,
        gamma,
        out,
        diagonal_ready: Constexpr[bool] = 0,
    ):
        # WY 的 beta 梯度沿特征维求和，仅补偿 value 分支。
        dv_stride, dk_stride = (
            d_value.physical_layout.stride[0],
            d_key.physical_layout.stride[0],
        )
        v_stride, k_stride = (
            values.physical_layout.stride[0],
            keys.physical_layout.stride[0],
        )
        g_stride = gamma.physical_layout.stride[0]
        gate_base = _flash_gdn_grad.CHUNK_SIZE + get_subblock_id() * (
            _flash_gdn_grad.CHUNK_SIZE // 2
        )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            for row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                total = vdups(0.0, dtypes.float32, mask=one)
                for half in range_constexpr(2):
                    offset = half * _flash_gdn_grad.LANES
                    value = vcast(
                        vload_unpack(
                            values,
                            row * v_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    key = vcast(
                        vload_unpack(
                            keys,
                            row * k_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    if const_expr(self.packed_gate):
                        gate = vload_broadcast(gamma, gate_base + row)
                    else:
                        gate = vexp(vload(gamma, row * g_stride + offset), mask=full)
                    d_value_row = vload(d_value, row * dv_stride + offset)
                    d_key_row = vload(d_key, row * dk_stride + offset)
                    if const_expr(diagonal_ready != 0):
                        # dV_new 合并时已舍入至 BF16，原 FP32 值减去舍入值的残差恒为零。
                        if const_expr(not self.carry_dv):
                            d_value_row = vadd(
                                d_value_row,
                                vload(
                                    self.diagonal_value,
                                    row * _flash_gdn_grad.SUPPORTED_HEAD_DIM + offset,
                                ),
                                mask=full,
                            )
                    value_term = vmul(d_value_row, value, mask=full)
                    key_term = vmul(d_key_row, vmul(gate, key, mask=full), mask=full)
                    total = vadd(total, vreduce_sum(value_term, mask=full), mask=one)
                    total = vadd(total, vreduce_sum(key_term, mask=full), mask=one)
                vstore_first(out, row, total)


class StageOneProcess:
    """逐 chunk 执行有依赖关系的 WY 逆矩阵及局部梯度阶段。"""

    def __init__(
        self,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
        adjacent_decay=False,
        cube_causal=False,
        resident_wy=False,
        caller_handoff=False,
        direct_tiles=False,
        packed_gate=False,
        carry_dv=False,
    ):
        self.caller_handoff = caller_handoff
        if carry_dv:
            # 与 StageTwoPersistentState 首槽对应，阶段间交接已确认该 L1 面板写入完成。
            dv_panel = Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)),
            )
        self.defer_beta = resident_wy and caller_handoff
        self.vector = StageOneVector(
            batch_rows=True,
            fuse_base=fuse_base,
            resident_dr=resident_dr,
            resident_dw=resident_dw,
            direct_results=cube_causal,
        )
        self.cube_causal = cube_causal
        self.matmul = StageOneMatmul(
            self.vector.causal_results,
            self.vector.causal_l1,
            self.vector.stacked_matrix,
        )
        self.vector.cache_causal_inputs = cube_causal
        if cube_causal:
            self.inverse_mask = StageOneInverseMaskVector(self.vector)
            self.causal_operands = StageOneCausalOperandVector(False, self.vector)
            self.causal_result = StageOneCausalResultVector(False, self.vector)
        self.wy_result = StageOneWyResultVector(self.vector, packed_gate)
        self.base_gradient = BaseGradientVector(self.vector, direct_tiles, packed_gate)
        self.value_beta = ValueBetaEpilogueVector(self.vector)
        self.beta_combine = BetaCombineVector(self.vector)
        self.direct_delta = DirectCausalDeltaVector(
            self.vector,
            adjacent_decay,
            resident_wy,
            self.defer_beta,
            direct_tiles,
            packed_gate,
        )
        if resident_wy and self.direct_delta.scalar_cube_enabled:
            self.matmul.weighted_l1 = (
                self.direct_delta.scalar_cube.query_l1,
                self.direct_delta.scalar_cube.key_l1,
                self.direct_delta.scalar_cube.tail_l1,
            )
            self.matmul.reuse_low_gradients = True
            # 完整块提前将 Akk 载入 L1，尾块在补零完成后再读取。
            if direct_tiles:
                self.matmul.fixed_inverse = True
                self.matmul.inverse_l1 = _flash_gdn_grad._FixedScratchSlot(
                    self.matmul.inverse_l1.next_write()
                )
            c, d = _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM
            if carry_dv:
                self.matmul.pair_left_l1 = _flash_gdn_grad._FixedScratchSlot(dv_panel)
                self.matmul.gradient_l1 = _flash_gdn_grad._FixedScratchSlot(
                    self.matmul.gradient_l1.next_write()
                )
                self.matmul.carry_dv = True
                self.wy_result.carry_dv = True
            else:
                self.matmul.low_pair_l1 = RingBuffer(
                    MemLoc.L1, dtypes.bfloat16, make_layout((c, 2 * d)), depth=1
                ).next_write()
                self.matmul.pair_left_l1 = _flash_gdn_grad._FixedScratchSlot(
                    tile_slice(self.matmul.low_pair_l1, (c, d), (0, 0))
                )
                self.matmul.gradient_l1 = _flash_gdn_grad._FixedScratchSlot(
                    tile_slice(self.matmul.low_pair_l1, (c, d), (0, 1))
                )
            self.wy_result.reuse_inputs = packed_gate
            self.base_gradient.enable_pingpong = True

    @jit
    def process_chunk(
        self,
        gm_inverse,
        vnew_source,
        raw_row_start,
        saved_h,
        state_tile,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_beta_v,
        gm_d_beta_k,
        gm_d_beta_wy,
        gm_d_lower_unmasked,
        gm_d_qg,
        gm_d_kg,
        gm_d_gate_last,
        gm_d_query_base,
        gm_d_key_base,
        gm_d_gate_base,
        gm_query,
        gm_d_Aqk,
        gm_d_beta_matrix,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        gm_d_value,
        gm_d_beta,
        scale: dtypes.float32,
        fused_beta: dtypes.int64,
        inverse_factor: dtypes.float32,
        chunk,
        valid_rows,
        diagonal_ready=0,
        scalar_gate: Constexpr[bool] = False,
        raw_qk=None,
        write_pair=True,
    ):
        # d_beta_v 舍入为 BF16 后同时用于计算 d_beta_k 和未掩码的下三角梯度。
        inverse = tile_slice(
            gm_inverse,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
            (chunk, 0),
        )
        if const_expr(self.matmul.fixed_inverse):
            if valid_rows != _flash_gdn_grad.CHUNK_SIZE:
                mem_copy(self.matmul.inverse_l1.next_write(), inverse)
        self.matmul.compute_weighted_beta_gradient(
            inverse,
            tile_slice(
                gm_d_v_new_low,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            ),
            tile_slice(
                gm_d_beta_v,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            ),
            cache_value=self.matmul.reuse_low_gradients,
        )
        # 复用原加权暂存，分别放置 BF16 的 dvb 和前向修正值。
        _flash_gdn_grad._sync_cube_vector_handoff(_WY_HANDOFF_ID, reset_sync_id=True)
        half = get_subblock_id() * _ROWS_PER_VECTOR
        dest = chunk * _flash_gdn_grad.CHUNK_SIZE + half
        live = max(0, min(_ROWS_PER_VECTOR, valid_rows - half))
        if const_expr(self.matmul.weighted_l1 is not None):
            self.vector.publish_wy_pair(
                gm_d_beta_v,
                dest,
                vnew_source,
                raw_row_start + half,
                live,
                self.matmul.weighted_l1,
                self.matmul.gradient_l1.next_write() if self.matmul.carry_dv else None,
            )
        else:
            self.vector.load_full_chunk_rows(
                gm_d_beta_v,
                dest,
                gm_weighted_k,
                dest,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                True,
                _WY_NO_RESIDUAL,
                valid_rows=live,
            )
            self.vector.load_full_chunk_rows(
                vnew_source,
                raw_row_start + half,
                gm_weighted_v,
                dest,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                valid_rows=live,
            )
            _flash_gdn_grad._sync_cube_vector_handoff(
                _WY_HANDOFF_ID, reset_sync_id=True
            )
        if const_expr(not self.matmul.carry_dv):
            self.vector.load_full_chunk_rows(
                gm_d_beta_v,
                dest,
                gm_d_w_low,
                dest,
                _flash_gdn_grad.KEY_DIM,
                True,
                _WY_NEGATE_BEFORE_CAST,
                valid_rows=live,
            )
        if const_expr(saved_h.dtype == dtypes.bfloat16):
            # 保存模式直接按矩阵视图读取前向 BF16 状态，重算的 FP32 状态才需要分组转换。
            state_tile = from_tensor(
                saved_h,
                layout=make_layout(
                    (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                    stride=(saved_h.physical_layout.stride[-2], 1),
                ),
            )
        else:
            for group in range_constexpr(_STATE_ROW_GROUPS):
                row = group * _flash_gdn_grad.CHUNK_SIZE + half
                self.vector.load_full_chunk_rows(
                    saved_h,
                    row,
                    state_tile,
                    row,
                    _flash_gdn_grad.KEY_DIM,
                    True,
                    _WY_LOAD_ENTRY_STATE,
                )
        # 负 dvb 在 L1 时由编译器跟踪依赖。只有通过 GM 发布该操作数或转换状态时才需跨核交接。
        if const_expr(not self.matmul.carry_dv or saved_h.dtype != dtypes.bfloat16):
            _flash_gdn_grad._sync_cube_vector_handoff(
                _WY_HANDOFF_ID, reset_sync_id=True
            )
        self.matmul.compute_dkb(
            self.matmul.gradient_l1.next_read()
            if self.matmul.carry_dv
            else tile_slice(
                gm_d_w_low,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                (chunk, 0),
            ),
            state_tile,
            tile_slice(
                gm_d_beta_k,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                (chunk, 0),
            ),
            resident=self.matmul.carry_dv,
        )
        if const_expr(self.matmul.weighted_l1 is None):
            _flash_gdn_grad._sync_cube_vector_handoff(
                _WY_HANDOFF_ID, reset_sync_id=True
            )
        else:
            # L1 操作数由自动跨核依赖保护；这里只发布 Cube 已写完的 GM 梯度。
            # 归约仍需读取 GM，因此等待 MTE2，允许其余 Vector 工作继续。
            _flash_gdn_grad.cube_sync_all()
            _flash_gdn_grad.cube_sync_block_arrive(PIPE.MTE3, 8, mode=2)
            vec_sync_block_wait(PIPE.MTE2, 8, mode=2)
        self.matmul.compute_inverse_chain(
            inverse,
            tile_slice(
                gm_d_v_new_low,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            ),
            tile_slice(
                gm_d_w_low,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            ),
            tile_slice(
                gm_weighted_v,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            ),
            tile_slice(
                gm_weighted_k,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            ),
            tile_slice(
                gm_d_lower_unmasked,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                (chunk, 0),
            ),
        )
        self.wy_result.process_chunk(
            gm_d_beta_v,
            gm_d_beta_k,
            gm_values,
            gm_keys,
            gm_gamma,
            gm_d_beta_wy,
            chunk,
            diagonal_ready,
        )
        if const_expr(not self.vector.fuse_base):
            self.base_gradient.process_chunk(
                gm_keys,
                gm_query,
                gm_gamma,
                gm_beta,
                gm_d_beta_k,
                gm_d_qg,
                gm_d_kg,
                gm_d_gate_last,
                gm_d_query_base,
                gm_d_key_base,
                gm_d_gate_base,
                chunk,
                valid_rows,
                raw_qk=raw_qk,
            )
        if const_expr(self.matmul.weighted_l1 is not None):
            # 下三角梯度由 Cube 产生；保留缓冲区依赖，让 AIV 先前的无关写回继续推进。
            _flash_gdn_grad.cube_sync_all()
            _flash_gdn_grad.cube_sync_block_arrive(PIPE.MTE3, 9, mode=2)
            vec_sync_block_wait(PIPE.MTE2, 9, mode=2)
        else:
            _flash_gdn_grad._sync_cube_vector_handoff(1, reset_sync_id=True)
        if const_expr(self.cube_causal):
            # 保持已验证的完整 chunk 流水和资源归属；驻留实现不使用旧 GM 专用参数。
            self.inverse_mask.process_chunk(
                gm_d_lower_unmasked, None, chunk, valid_rows
            )
            self.vector.load_causal_cache(gm_query, gm_keys, gm_gamma, chunk)
            _flash_gdn_grad._sync_cube_vector_handoff(3, reset_sync_id=True)
            self.causal_operands.process_chunk_pair(
                gm_query,  # gm_query
                gm_keys,  # gm_key
                gm_gamma,  # gm_gamma
                gm_beta,  # gm_beta
                gm_d_Aqk,  # gm_d_Aqk
                None,  # gm_d_lower
                None,  # gm_query_exp
                None,  # gm_key_exp
                None,  # gm_key_inverse_exp
                None,  # gm_query_exp_low
                None,  # gm_key_exp_low
                None,  # gm_key_inverse_exp_low
                None,  # gm_d_output_matrix
                None,  # gm_d_inverse_unweighted
                scale,  # scale
                chunk,  # chunk
                valid_rows,  # valid
                0,  # block_start
                _flash_gdn_grad.CHUNK_SIZE,  # block_end
                0,  # midpoint
            )
            _flash_gdn_grad._sync_cube_vector_handoff(1, reset_sync_id=True)
            self.matmul.compute_causal(
                None,  # gm_output_matrix
                None,  # gm_inverse_unweighted
                None,  # gm_query_exp
                None,  # gm_key_exp
                None,  # gm_key_inverse_exp
                None,  # gm_d_query_exp
                None,  # gm_d_key_col_output
                None,  # gm_d_beta_matrix
                None,  # gm_query_exp_low
                None,  # gm_key_exp_low
                None,  # gm_key_inverse_exp_low
            )
            # 新调度复用共享通道前，等待 FIXPIPE 结束。
            _flash_gdn_grad._sync_cube_vector_handoff(2, reset_sync_id=True)
            self.value_beta.process_chunk(
                gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
            )
            if const_expr(self.vector.fuse_base):
                self.vector.prefetch_fused_base(
                    gm_query,
                    gm_keys,
                    gm_gamma,
                    gm_d_beta_k,
                    gm_d_kg,
                    gm_d_gate_last,
                    chunk,
                )
            self.causal_result.process_chunk(
                gm_query,  # gm_query
                gm_keys,  # gm_key
                gm_gamma,  # gm_gamma
                None,  # gm_d_query_exp
                None,  # gm_d_key_col_output
                None,  # gm_d_beta_matrix
                gm_d_query_pair,  # gm_d_query
                gm_d_key_pair,  # gm_d_key
                gm_d_gate_pair,  # gm_d_gate
                gm_d_beta_pair,  # gm_d_beta
                chunk,  # chunk
                valid_rows,  # valid
                0,  # block_start
                _flash_gdn_grad.CHUNK_SIZE,  # block_end
                0,  # midpoint
                True,  # retain_head
            )
            _flash_gdn_grad._sync_cube_vector_handoff(3, reset_sync_id=True)
        else:
            # Cube 完成状态已发布；在消费者处掩码并舍入系数，避免通过 GM 写入中间结果。
            self.direct_delta.process_chunk(
                gm_query,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower_unmasked,
                gm_d_query_pair,
                gm_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                gm_d_beta_matrix,
                scale,
                chunk,
                valid_rows,
                scalar_gate=scalar_gate,
                raw_qk=raw_qk,
                write_pair=write_pair,
            )
            self.value_beta.process_chunk(
                gm_beta, gm_d_beta_v, gm_d_value, chunk, valid_rows
            )
            if const_expr(self.vector.fuse_base):
                self.vector.prefetch_fused_base(
                    gm_query,
                    gm_keys,
                    gm_gamma,
                    gm_d_beta_k,
                    gm_d_kg,
                    gm_d_gate_last,
                    chunk,
                )
            if const_expr(
                self.vector.fuse_base
                or (
                    self.defer_beta
                    and scalar_gate
                    and gm_query.dtype == dtypes.bfloat16
                    and gm_keys.dtype == dtypes.bfloat16
                )
            ):
                # persistent 的逐行结果和 dV 使用不同的 UB 槽，调用方随即统一交接。
                if const_expr(not self.defer_beta):
                    vec_sync_all()
                    _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
            elif const_expr(self.direct_delta.scalar_cube_enabled):
                # 因果Cube结果已经完成，后续仅需配对AIV的value/WY写回供beta合并。
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=1)
                vec_sync_block_wait(PIPE.MTE2, 3, mode=1)
                _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
            else:
                _flash_gdn_grad._sync_cube_vector_handoff(3, reset_sync_id=True)
        if const_expr(
            not (
                self.defer_beta
                and scalar_gate
                and gm_query.dtype == dtypes.bfloat16
                and gm_keys.dtype == dtypes.bfloat16
            )
        ):
            if get_subblock_id() == 0:
                # 两个 AIV 负责不重叠 token 行；每行只合并一次 WY 和因果项，再按请求的梯度 dtype 写出。
                self.beta_combine.process_chunk_single_pair(
                    gm_beta,
                    gm_d_beta_wy,
                    gm_d_beta_pair,
                    gm_d_beta,
                    chunk,
                    valid_rows,
                    fused_beta,
                    inverse_factor,
                )
        if const_expr(not self.vector.fuse_base and not self.caller_handoff):
            _flash_gdn_grad._sync_cube_vector_handoff(0, reset_sync_id=True)


@jit
def _finish_masked_track_chunk(
    gm_effective_query,
    gm_effective_key,
    gm_value,
    gm_activated_beta,
    gm_Akk,
    gm_saved_v_new,
    gm_entry_states,
    gm_entry_state_buf,
    gm_g_cumsum,
    gm_stage_two_d_v_new,
    gm_stage_two_d_w,
    gm_stage_two_d_qg,
    gm_stage_two_d_kg,
    gm_stage_two_d_Aqk,
    gm_stage_two_d_gate_last,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_public_d_value,
    gm_public_d_beta,
    gm_raw_gate,
    gm_A_log,
    gm_dt_bias,
    gm_q_rstd,
    gm_k_rstd,
    gm_public_d_query,
    gm_public_d_key,
    gm_public_d_gate,
    gm_public_dA,
    gm_public_dBias,
    gm_inverse,
    gm_values,
    gm_keys,
    gm_gamma,
    gm_beta,
    gm_d_v_new_low,
    gm_d_w_low,
    gm_weighted_v,
    gm_weighted_k,
    gm_d_beta_v,
    gm_d_beta_k,
    gm_d_beta_wy,
    gm_d_lower_unmasked,
    gm_d_qg,
    gm_d_kg,
    gm_d_gate_last,
    gm_d_query_base,
    gm_d_key_base,
    gm_d_gate_base,
    gm_query,
    gm_d_Aqk,
    gm_d_beta_matrix,
    gm_d_query_pair,
    gm_d_key_pair,
    gm_d_gate_pair,
    gm_d_beta_pair,
    gm_d_value,
    gm_d_beta,
    scale: dtypes.float32,
    fused_beta: dtypes.int64,
    inverse_factor: dtypes.float32,
    heads_per_key_head: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    use_l2norm: dtypes.int64,
    softplus: dtypes.int64,
    lower_bound: dtypes.float32,
    padded_layout: dtypes.int64,
    recompute_single_chunk_alog: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    carry_dv: Constexpr[bool] = False,
    prefetch_sources=None,
    pack_partials: Constexpr[bool] = False,
):
    # persistent 的阶段间归属固定，可复用 L1；融合重算的同步资源另有约束。
    packed_gate = const_expr(not staged and gm_g_cumsum.shape[-1] == 1)
    process = StageOneProcess(
        resident_wy=not staged,
        caller_handoff=True,
        direct_tiles=not staged,
        packed_gate=packed_gate,
        carry_dv=carry_dv,
    )
    # Persistent 重算在生产端按 64 个特征归约，两种搬运方式共用标量逆扫。
    compact = 0
    if const_expr(pack_partials):
        if fused_gate and softplus:
            compact = 1
    process.base_gradient.compact = compact
    process.direct_delta.compact = compact
    vector = process.vector
    block_idx = get_block_idx()
    task = selected_task
    seq_idx, compact_token_start, _, chunks, seq_len, value_head, flat_chunk_start = (
        _flash_gdn_grad._metadata._task_info(
            gm_task_metadata, gm_sequence_lengths, task
        )
    )
    gradient_slot = block_idx
    if const_expr(staged):
        gradient_slot = flat_chunk_start + task + selected_chunk
    raw_batch = 0
    raw_token_start = compact_token_start
    if padded_layout:
        raw_batch = seq_idx
        raw_token_start = 0
    qk_head = value_head // heads_per_key_head
    query_source = gm_effective_query[raw_batch, qk_head, None, None]
    key_source = gm_effective_key[raw_batch, qk_head, None, None]
    value_source = gm_value[raw_batch, value_head, None, None]
    gamma_source = gm_g_cumsum[raw_batch, value_head, None, None]
    d_v_new_source = gm_stage_two_d_v_new[0, 0, None, None]
    d_w_source = gm_stage_two_d_w[0, 0, None, None]
    d_qg_source = gm_stage_two_d_qg[0, 0, None, None]
    d_key_source = gm_stage_two_d_kg[0, 0, None, None]
    d_gate_last_source = gm_stage_two_d_gate_last[0, 0, None, None]
    beta_source = gm_activated_beta[raw_batch, value_head, None, None]
    value_destination = gm_public_d_value[raw_batch, value_head, None, None]
    beta_destination = gm_public_d_beta[raw_batch, value_head, None, 0]
    raw_gate_source = gm_raw_gate[raw_batch, value_head, None, None]
    gate_destination = gm_public_d_gate[raw_batch, value_head, None, None]
    chunk = selected_chunk
    if gm_inverse.shape[0] > 0:
        if chunk < chunks:
            scratch_chunk = block_idx
            valid_rows = seq_len - chunk * _flash_gdn_grad.CHUNK_SIZE
            if valid_rows > _flash_gdn_grad.CHUNK_SIZE:
                valid_rows = _flash_gdn_grad.CHUNK_SIZE
            raw_row_start = raw_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE
            compact_row_start = gradient_slot * _flash_gdn_grad.CHUNK_SIZE
            inverse_batch = dtypes.int64(raw_batch)
            inverse_row_start = raw_row_start
            inverse_source = gm_Akk[inverse_batch, value_head, None, None]
            d_Aqk_source = gm_stage_two_d_Aqk[block_idx, 0, None, None]
            if const_expr(not staged):
                # 阶段 2 已按核写好完整 tile，尾块的无效行也已清零。直接给消费者传局部视图，
                # 避免为了换用阶段 1 的 head 索引而将四份 FP32 数据再经 UB 转存一次。
                dqg_tile = _flash_gdn_grad._full_token_tile(
                    d_qg_source, compact_row_start, _flash_gdn_grad.KEY_DIM
                )
                dkey_tile = _flash_gdn_grad._full_token_tile(
                    d_key_source, compact_row_start, _flash_gdn_grad.KEY_DIM
                )
                dlast_tile = tile_slice(
                    d_gate_last_source, (1, _flash_gdn_grad.KEY_DIM), (gradient_slot, 0)
                )
                daqk_tile = tile_slice(
                    d_Aqk_source,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (0, 0),
                )
            else:
                dqg_tile, dkey_tile = gm_d_qg, gm_d_kg
                dlast_tile, daqk_tile = gm_d_gate_last, gm_d_Aqk
                if get_subblock_id() == 0:
                    vector.load_fp32_row(
                        d_gate_last_source,
                        gradient_slot,
                        gm_d_gate_last,
                        scratch_chunk,
                        True,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        6,
                    )
            diagonal_ready = 0
            half_start = get_subblock_id() * _ROWS_PER_VECTOR
            half_valid_rows = max(0, min(_ROWS_PER_VECTOR, valid_rows - half_start))
            destination_row = scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + half_start
            # 完整块的所有 Q/K 消费者都能直接按原始 token stride 取数，尾块仍补零。
            if const_expr(not packed_gate) or valid_rows != _flash_gdn_grad.CHUNK_SIZE:
                vector.load_full_chunk_rows(
                    query_source,
                    raw_row_start + half_start,
                    gm_query,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=half_valid_rows,
                    transfer_slot=0,
                )
            if const_expr(packed_gate):
                # WY 直接使用各 AIV 的 32 行 K/V。只有尾块的 K 需要补零后经 GM 交给其他消费者。
                rows = _flash_gdn_grad.CHUNK_SIZE // 2
                values, keys = vector.batch_bf16
                vector._load_chunk_input(
                    keys,
                    key_source,
                    raw_row_start + half_start,
                    _flash_gdn_grad.KEY_DIM,
                    half_valid_rows,
                )
                if valid_rows != _flash_gdn_grad.CHUNK_SIZE:
                    mem_copy(
                        tile_slice(
                            gm_keys,
                            (rows, _flash_gdn_grad.KEY_DIM),
                            (destination_row // rows, 0),
                        ),
                        keys,
                    )
                vector._load_chunk_input(
                    values,
                    value_source,
                    raw_row_start + half_start,
                    _flash_gdn_grad.VALUE_DIM,
                    half_valid_rows,
                )
            else:
                vector.load_full_chunk_rows(
                    key_source,
                    raw_row_start + half_start,
                    gm_keys,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=half_valid_rows,
                    transfer_slot=1,
                )
                vector.load_full_chunk_rows(
                    value_source,
                    raw_row_start + half_start,
                    gm_values,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=half_valid_rows,
                    transfer_slot=0,
                )
            if const_expr(not staged):
                if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                    # 完整块直接从前向 Akk 读取。尾块仍使用原先补零的 scratch。
                    mem_copy(
                        process.matmul.inverse_l1.next_write(),
                        _flash_gdn_grad._full_token_tile(
                            inverse_source,
                            inverse_row_start,
                            _flash_gdn_grad.CHUNK_SIZE,
                        ),
                    )
            if const_expr(staged) or valid_rows != _flash_gdn_grad.CHUNK_SIZE:
                vector.load_full_chunk_rows(
                    inverse_source,
                    inverse_row_start + half_start,
                    gm_inverse,
                    destination_row,
                    _flash_gdn_grad.CHUNK_SIZE,
                    valid_rows=half_valid_rows,
                    transfer_slot=1,
                )

            # 基础梯度和因果阶段都使用原始Q/K；qg/kg暂存没有消费者。
            if const_expr(packed_gate):
                # 两个 AIV 各读一次 64 个标量。WY、基础梯度及因果项共用同一份 UB 表。
                gate_table = vector.batch_fp32[2]
                _flash_gdn_grad._load_scalar_gate(
                    gate_table,
                    gamma_source,
                    raw_row_start,
                    valid_rows,
                    _flash_gdn_grad.CHUNK_SIZE,
                    _flash_gdn_grad.KEY_DIM,
                    broadcast=False,
                )
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    gate = vload(gate_table, 0)
                    last = vload_broadcast(gate_table, valid_rows - 1)
                    vstore(
                        gate_table,
                        _flash_gdn_grad.CHUNK_SIZE,
                        vexp(gate, mask=full),
                        full,
                    )
                    delta = vsub(last, gate, mask=full)
                    vstore(
                        gate_table,
                        2 * _flash_gdn_grad.CHUNK_SIZE,
                        vexp(delta, mask=full),
                        full,
                    )
            else:
                vector.load_full_chunk_rows(
                    gamma_source,
                    raw_row_start + half_start,
                    gm_gamma,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=half_valid_rows,
                    transfer_slot=0,
                )
            if const_expr(not carry_dv):
                vector.load_full_chunk_rows(
                    d_v_new_source,
                    compact_row_start + half_start,
                    gm_d_v_new_low,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    True,
                    0,
                    valid_rows=half_valid_rows,
                    transfer_slot=1,
                )
            if const_expr(not carry_dv):
                vector.load_full_chunk_rows(
                    d_w_source,
                    block_idx * _flash_gdn_grad.CHUNK_SIZE + half_start,
                    gm_d_w_low,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    True,
                    _WY_NO_RESIDUAL,
                    valid_rows=half_valid_rows,
                    transfer_slot=0,
                )
            if const_expr(staged):
                vector.load_full_chunk_rows(
                    d_qg_source,
                    block_idx * _flash_gdn_grad.CHUNK_SIZE + half_start,
                    gm_d_qg,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=half_valid_rows,
                    transfer_slot=1,
                )
                vector.load_full_chunk_rows(
                    d_key_source,
                    block_idx * _flash_gdn_grad.CHUNK_SIZE + half_start,
                    gm_d_kg,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=half_valid_rows,
                    transfer_slot=0,
                )
                vector.load_full_chunk_rows(
                    d_Aqk_source,
                    half_start,
                    gm_d_Aqk,
                    destination_row,
                    _flash_gdn_grad.CHUNK_SIZE,
                    valid_rows=half_valid_rows,
                    transfer_slot=1,
                )
            if const_expr(vector.correct_wy_diagonal):
                if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                    diagonal_ready = 1
            if get_subblock_id() == 0:
                if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                    if beta_source.physical_layout.stride[-2] == 1:
                        vector.load_contiguous_beta_chunk(
                            beta_source, raw_row_start, gm_beta, scratch_chunk
                        )
                    else:
                        vector.load_strided_beta_chunk(
                            beta_source, raw_row_start, gm_beta, scratch_chunk
                        )
                else:
                    vector.load_beta_window(
                        beta_source, raw_row_start, gm_beta, scratch_chunk, valid_rows
                    )
            if const_expr(carry_dv) and valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                # 完整块的 dV_new 和 Akk 已在 L1，两个 AIV 通过 GM 交接 beta。
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=1)
                vec_sync_block_wait(PIPE.MTE2, 3, mode=1)
            else:
                _flash_gdn_grad._sync_cube_vector_handoff(0, reset_sync_id=True)
            # 每个任务重新取对应入口状态，避免复用已覆盖的前一阶段暂存。
            state_slot = dtypes.int64(chunk)
            if not padded_layout:
                state_slot = _flash_gdn_grad._tnd_chunk_index(
                    compact_token_start, seq_idx, chunk
                )
            saved_h = gm_entry_states[raw_batch, value_head, state_slot, None, None]
            state_tile = tile_slice(
                gm_entry_state_buf,
                (_flash_gdn_grad.KEY_DIM, _flash_gdn_grad.KEY_DIM),
                (get_block_idx(), 0),
            )
            # 完整块且每个 Q/K head 只有一份梯度贡献时，因果梯度可在本 AIV 直接合入输出。
            retain_pair = const_expr(
                packed_gate
                and gm_query.dtype == dtypes.bfloat16
                and gm_keys.dtype == dtypes.bfloat16
            )
            # Q/K 贡献按 [组内 head, 核, 行] 排列，切出当前 head 后与其他暂存共用核索引。
            span = get_block_num() * _flash_gdn_grad.CHUNK_SIZE
            start = (value_head % heads_per_key_head) * span
            local_d_query_base = gm_d_query_base[start : start + span, None]
            local_d_key_base = gm_d_key_base[start : start + span, None]
            local_d_query_pair = gm_d_query_pair[start : start + span, None]
            local_d_key_pair = gm_d_key_pair[start : start + span, None]
            by_token = None
            if const_expr(
                packed_gate
                and not pack_partials
                and gm_g_cumsum.dtype == dtypes.float32
            ):
                by_token = 0
                if (
                    heads_per_key_head == 2
                    and fused_gate
                    and softplus
                    and valid_rows == _flash_gdn_grad.CHUNK_SIZE
                ):
                    by_token = 1
            process.base_gradient.by_token = by_token
            process.process_chunk(
                gm_inverse,
                gm_saved_v_new[raw_batch, value_head, None, None],
                raw_row_start,
                saved_h,
                state_tile,
                gm_values,
                gm_keys,
                gm_gamma,
                gm_beta,
                gm_d_v_new_low,
                gm_d_w_low,
                gm_weighted_v,
                gm_weighted_k,
                gm_d_beta_v,
                gm_d_beta_k,
                gm_d_beta_wy,
                gm_d_lower_unmasked,
                dqg_tile,
                dkey_tile,
                dlast_tile,
                local_d_query_base,
                local_d_key_base,
                gm_d_gate_base,
                gm_query,
                daqk_tile,
                gm_d_beta_matrix,
                local_d_query_pair,
                local_d_key_pair,
                gm_d_gate_pair,
                gm_d_beta_pair,
                gm_d_value,
                gm_d_beta,
                scale,
                fused_beta,
                inverse_factor,
                scratch_chunk,
                valid_rows,
                diagonal_ready,
                scalar_gate=const_expr(raw_gate_source.shape[-1] == 1),
                raw_qk=(query_source, key_source, raw_row_start)
                if packed_gate
                else None,
                write_pair=not retain_pair
                or valid_rows != _flash_gdn_grad.CHUNK_SIZE
                or heads_per_key_head != 1,
            )
            # 仅AIV发布head/gate消费者的数据；函数末尾保留完整交接保护下一chunk。
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 1, mode=1)
            vec_sync_block_wait(PIPE.MTE2, 1, mode=1)
            _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
            if const_expr(
                not staged
                and raw_gate_source.shape[-1] == 1
                and gm_query.dtype == dtypes.bfloat16
                and gm_keys.dtype == dtypes.bfloat16
            ):
                # 外层已完成配对AIV交接，此时再合并beta，复用同一个生产者完成事件。
                if get_subblock_id() == 0:
                    process.beta_combine.process_chunk_single_pair(
                        gm_beta,
                        gm_d_beta_wy,
                        gm_d_beta_pair,
                        gm_d_beta,
                        scratch_chunk,
                        valid_rows,
                        fused_beta,
                        inverse_factor,
                    )
            if const_expr(prefetch_sources is not None):
                gm_output_gradient, gm_state_gradients = prefetch_sources
                if selected_chunk > 0 and heads_per_key_head == 1:
                    _flash_gdn_grad.cube_sync_all()
                    # 当前因果阶段已读完 dAqk，下一轮仍由阶段 2 的统一交接保证可见性。
                    _state._prepare_next_chunk_ahead(
                        query_source,
                        gamma_source,
                        gm_saved_v_new[raw_batch, value_head, None, None],
                        gm_output_gradient[raw_batch, value_head, None, None],
                        tile_slice(
                            d_Aqk_source,
                            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                            (0, 0),
                        ),
                        tile_slice(
                            gm_state_gradients,
                            (_flash_gdn_grad.VALUE_DIM, _flash_gdn_grad.KEY_DIM),
                            (2 * gradient_slot, 0),
                        ),
                        (vector.transfer_bf16, vector.transfer_fp32),
                        raw_token_start
                        + (selected_chunk - 1) * _flash_gdn_grad.CHUNK_SIZE,
                        process.matmul.weighted_l1,
                    )
            head_io = SingleHeadOutputPipeline(
                vector,
                gm_d_query_base,
                gm_d_query_pair,
                gm_d_key_base,
                gm_d_key_pair,
                gm_effective_query,
                gm_effective_key,
                gm_q_rstd,
                gm_k_rstd,
                gm_public_d_query,
                gm_public_d_key,
                scratch_chunk,
                raw_batch,
                qk_head,
                raw_row_start,
                heads_per_key_head,
                use_l2norm,
                retained=retain_pair,
            )
            # 两种调度必须先分别归约 base、pair，再执行同序的标量逆扫。
            compact_gate = 0
            if fused_gate and softplus and valid_rows > 0:
                compact_gate = 1
            vector.begin_gate_task_chunk()
            alog = 0.0
            if fused_gate:
                alog = gm_A_log[value_head]
            first_half = get_subblock_id()
            half_stride = get_subblock_dim()
            for half in range(first_half, 2, half_stride):
                if half != first_half:
                    vector.begin_gate_task_chunk()
                gate_rows = valid_rows
                if compact_gate:
                    vector.finish_compact_softplus_gate(
                        valid_rows,
                        gm_d_gate_pair,
                        raw_gate_source,
                        gm_dt_bias,
                        gate_destination,
                        scratch_chunk,
                        raw_row_start,
                        half,
                        value_head,
                        alog,
                        has_bias,
                        gm_d_gate_base=None if pack_partials else gm_d_gate_base,
                        by_token=by_token,
                    )
                    gate_rows = 0
                elif fused_gate:
                    if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                        vector.gate_full_chunk(
                            gm_d_gate_base,
                            gm_d_gate_pair,
                            raw_gate_source,
                            gm_dt_bias,
                            gate_destination,
                            scratch_chunk,
                            raw_row_start,
                            half,
                            value_head,
                            alog,
                            has_bias,
                            softplus,
                            lower_bound,
                            head_prefetch=head_io,
                        )
                        gate_rows = 0
                    else:
                        vector.gate_padded_chunk(
                            gm_d_gate_base,
                            gm_d_gate_pair,
                            raw_gate_source,
                            gm_dt_bias,
                            gate_destination,
                            scratch_chunk,
                            raw_row_start,
                            valid_rows,
                            half,
                            value_head,
                            alog,
                            has_bias,
                            softplus,
                            lower_bound,
                        )
                        gate_rows = 0
                elif const_expr(packed_gate):
                    vector.finish_external_gate(
                        valid_rows,
                        gm_d_gate_base,
                        gm_d_gate_pair,
                        gate_destination,
                        scratch_chunk,
                        raw_row_start,
                        half,
                    )
                    gate_rows = 0
                for reverse_row in range(gate_rows):
                    row = valid_rows - reverse_row - 1
                    vector.gate_row(
                        gm_d_gate_base,
                        gm_d_gate_pair,
                        raw_gate_source,
                        gm_dt_bias,
                        gate_destination,
                        scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + row,
                        raw_row_start + row,
                        half,
                        value_head,
                        alog,
                        fused_gate,
                        has_bias,
                        softplus,
                        lower_bound,
                    )
                if fused_gate:
                    if const_expr(not staged):
                        if has_bias and not compact_gate:
                            vector.reduce_gate_bias()
                    vector.store_compact_gate_parameters(
                        gm_public_dA, gm_public_dBias, value_head, has_bias
                    )
            vector.store_value_window(
                gm_d_value,
                scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + half_start,
                value_destination,
                raw_row_start + half_start,
                half_valid_rows,
            )
            if get_subblock_id() == 0:
                beta_output_rows = valid_rows
                if recompute_single_chunk_alog:
                    # FP32 辅助路径负责当前任务的有效 beta 行，其 block 分配不同于阶段 1。
                    if chunks == 1:
                        beta_output_rows = 0
                if (
                    beta_output_rows == _flash_gdn_grad.CHUNK_SIZE
                    and beta_destination.physical_layout.stride[-2] == 1
                ):
                    vector.store_contiguous_beta_chunk(
                        gm_d_beta, scratch_chunk, beta_destination, raw_row_start
                    )
                    beta_output_rows = 0
                if beta_output_rows > 0:
                    vector.store_beta_window(
                        gm_d_beta,
                        scratch_chunk,
                        beta_destination,
                        raw_row_start,
                        beta_output_rows,
                    )
            if heads_per_key_head == 1:
                # 当前 value head 是其 q/k head 的唯一贡献者，下一 chunk 前消费刚生成的行。
                head_output_rows = valid_rows
                head_output_start = 0
                if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                    # 仅 gate_full_chunk 会预取 Q/K 梯度。标量逆扫和外置门控均需在此加载。
                    if compact_gate or not fused_gate:
                        head_io.load()
                    head_io.finish()
                    head_output_rows = 0
                elif valid_rows >= vector.head_batch_rows:
                    vector.finish_single_head_chunk(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        scratch_chunk,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        raw_batch,
                        raw_row_start,
                        use_l2norm,
                        valid_rows=valid_rows,
                    )
                    head_output_start = (
                        valid_rows // vector.head_batch_rows
                    ) * vector.head_batch_rows
                for row in range(
                    head_output_start + get_subblock_id(),
                    head_output_rows,
                    get_subblock_dim(),
                ):
                    scratch_row = scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + row
                    vector.begin_head_row()
                    vector.add_head_row(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        scratch_row,
                    )
                    vector.finish_head_row(
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        raw_batch,
                        qk_head,
                        raw_row_start + row,
                        raw_batch,
                        raw_row_start + row,
                        use_l2norm,
                    )
            # 函数末尾的无条件交接覆盖本段写回，避免重复通知和 rewind。
    # 同组之前的 value head 已在当前核槽位留下 FP32 Q/K 贡献，只有最后一个 head 执行归一化并写出总和。
    if (
        gm_effective_query.shape[2] > 0
        and heads_per_key_head > 1
        and value_head % heads_per_key_head == heads_per_key_head - 1
    ):
        # 只有GQA最终合并会读取另一AIV的前序head贡献；其他分支由末尾交接统一覆盖。
        _flash_gdn_grad._sync_cube_vector_handoff(1, reset_sync_id=True)
        chunk_start = selected_chunk * _flash_gdn_grad.CHUNK_SIZE
        valid = min(_flash_gdn_grad.CHUNK_SIZE, max(seq_len - chunk_start, 0))
        for row in range(get_subblock_id(), valid, get_subblock_dim()):
            vector.begin_head_row()
            for local_head in range(heads_per_key_head):
                slot = local_head * get_block_num() + block_idx
                scratch_row = slot * _flash_gdn_grad.CHUNK_SIZE + row
                vector.add_head_row(
                    gm_d_query_base,
                    gm_d_query_pair,
                    gm_d_key_base,
                    gm_d_key_pair,
                    scratch_row,
                )
            vector.finish_head_row(
                gm_effective_query,
                gm_effective_key,
                gm_q_rstd,
                gm_k_rstd,
                gm_public_d_query,
                gm_public_d_key,
                raw_batch,
                qk_head,
                raw_token_start + chunk_start + row,
                raw_batch,
                raw_token_start + chunk_start + row,
                use_l2norm,
            )

    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(
            gm_public_d_value,
            gm_public_d_beta,
            gm_public_d_query,
            gm_public_d_key,
            seq_idx,
            value_head,
            heads_per_key_head,
            seq_len,
        )
    if const_expr(
        not staged
        and gm_raw_gate.shape[-1] == 1
        and gm_effective_query.dtype == dtypes.bfloat16
        and gm_effective_key.dtype == dtypes.bfloat16
    ):
        # 仅多 head 汇总或跨任务时需要等待另一 AIV 的 GM 发布。单 head 逆扫时
        # 下一块状态留在本地，独立的输出写回在下一次复用 UB 前完成即可。
        vec_sync_all()
        if heads_per_key_head != 1 or selected_chunk == 0:
            vec_sync_block_arrive(PIPE.MTE3, 2, mode=1)
            vec_sync_block_wait(PIPE.MTE2, 2, mode=1)
        _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
    else:
        _flash_gdn_grad._sync_cube_vector_handoff(2, reset_sync_id=True)


class _StagedStageOneMatmul(StageOneMatmul):
    """计算 WY、逆矩阵及因果矩阵梯度所需的 Cube 矩阵乘。"""

    def __init__(
        self,
        causal_results=None,
        causal_l1=None,
        stacked_matrix=None,
        staged_scalar=False,
    ):
        self.stacked_matrix = stacked_matrix
        self.query_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)),
            depth=1,
        ).next_write()
        self.negative_dvb = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.VALUE_DIM)),
            depth=1,
        )
        self.use_stacked = stacked_matrix is not None
        self.causal_l1 = causal_l1
        self.staged_scalar = staged_scalar
        self.direct_results = causal_results is not None
        self.causal_results = causal_results
        # 每次矩阵乘先消费完 L0 输入，再加载下一对操作数。
        self._operand_a_storage = _flash_gdn_grad._cube_ring(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self._operand_b_storage = _flash_gdn_grad._cube_ring(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        # WY、逆矩阵和因果矩阵乘依次消费各结果。
        self.shared_c = _flash_gdn_grad._cube_ring(
            MemLoc.L0C,
            dtypes.float32,
            make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        # 融合 kernel 内阶段 1 在阶段 2 后执行，复用阶段 2 的 L0 地址范围，阶段 1 内各地址仍互不重叠。
        self.inverse_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.gradient_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.inverse_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.gradient_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.SUPPORTED_HEAD_DIM, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.gradient_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            )
        )
        self.pair_left_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.pair_right_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.pair_left_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
        )
        self.pair_right_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
        )
        self.pair_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
            )
        )

        self.left_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.right_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.left_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.right_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.inverse_result_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
            )
        )
        self.matrix_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)),
            depth=1,
        )
        self.feature_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
            ),
            depth=1,
        )
        self.matrix_l0a = _flash_gdn_grad._MatrixSlotView(
            self._operand_a_storage,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.feature_l0b = _flash_gdn_grad._MatrixSlotView(
            self._operand_b_storage,
            (_flash_gdn_grad.SUPPORTED_HEAD_DIM, _flash_gdn_grad.CHUNK_SIZE),
        )
        self.causal_result_l0c = (
            self.shared_c
            if self.use_stacked
            else _flash_gdn_grad._MatrixSlotView(
                self.shared_c,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            )
        )

    @jit
    def publish_dkb(
        self, negative_dvb, by_row, by_feature, entry, row_path: dtypes.int64
    ):
        mem_copy(self.pair_left_l0a.next_write(), negative_dvb)
        mem_copy(self._operand_b_storage.next_write(), entry.permute((1, 0)))
        shape = (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM)
        dst = from_tensor(
            self.gradient_l0c.next_write(), data_format="nz", layout=make_layout(shape)
        )
        matmul(
            dst,
            self.pair_left_l0a.next_read(),
            self._operand_b_storage.next_read(),
            init=True,
        )
        result = from_tensor(
            self.gradient_l0c.next_read(), data_format="nz", layout=make_layout(shape)
        )
        mem_copy(by_row, result.partition(dim=0))
        if not row_path:
            mem_copy(by_feature, result.partition(dim=1))

    def compute_weighted_beta_gradient(
        self,
        gm_inverse,
        gm_gradient,
        gm_result,
        resident_result=False,
        reuse_inverse=False,
    ):
        if const_expr(not reuse_inverse):
            mem_copy(self.inverse_l1.next_write(), gm_inverse)
        if const_expr(not reuse_inverse):
            mem_copy(
                self.inverse_l0a.next_write(),
                self.inverse_l1.next_read().permute((1, 0)),
            )
        matmul(
            (
                from_tensor(
                    self.gradient_l0c.next_write(),
                    data_format="nz",
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                )
                if self.use_stacked
                else self.gradient_l0c.next_write()
            ),
            self.inverse_l0a.next_read(),
            self.gradient_l0b.next_read(),
            init=True,
        )
        result = (
            from_tensor(
                self.gradient_l0c.next_read(),
                data_format="nz",
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                ),
            )
            if self.use_stacked
            else self.gradient_l0c.next_read()
        )
        if const_expr(resident_result):
            mem_copy(gm_result, result.partition(dim=0))
        else:
            mem_copy(gm_result, result)
        negative = self.negative_dvb.next_write()
        mem_copy(negative, result.convert(negative.dtype, scale=-1.0))

    def _accumulate_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        result,
        transpose_matrix: bool,
        initialize: bool,
    ):
        # 两次乘法使用同一系数矩阵，L0A 视图依次存活到高、低位计算，只有 feature 操作数变化。
        # 不增加存储，也不改变 FP32 累加顺序。
        self._load_causal_operands(gm_matrix, gm_feature_high, transpose_matrix)
        matrix = self.matrix_l0a.next_read()
        matmul(result, matrix, self.feature_l0b.next_read(), init=initialize)
        if const_expr(gm_feature_low is not None):
            mem_copy(self.feature_l0b.next_write(), gm_feature_low.permute((1, 0)))
            matmul(result, matrix, self.feature_l0b.next_read(), init=False)

    def _compute_causal_feature_split(
        self,
        gm_matrix,
        gm_feature_high,
        gm_feature_low,
        gm_output,
        transpose_matrix: bool,
        output_plane: Constexpr[int] = 0,
    ):
        result = (
            from_tensor(
                self.causal_result_l0c.next_write(),
                data_format="nz",
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                ),
            )
            if self.use_stacked
            else self.causal_result_l0c.next_write()
        )
        self._accumulate_causal_feature_split(
            gm_matrix, gm_feature_high, gm_feature_low, result, transpose_matrix, True
        )
        mem_copy(
            self.causal_results[output_plane],
            from_tensor(
                from_tensor(
                    self.causal_result_l0c.next_read(),
                    data_format="nz",
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                    ),
                )
                if self.use_stacked
                else self.causal_result_l0c.next_read(),
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                ),
            ).partition(dim=0),
        )

    def compute_causal(self):
        # 每个 AIV 的系数和特征同时按 [M, L]、[Q, βK] 排布。
        coeff, pair, key = self.causal_l1
        n = _flash_gdn_grad.CHUNK_SIZE
        d = _flash_gdn_grad.KEY_DIM
        row_a = _flash_gdn_grad._cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((2 * n, n)), depth=1
        )
        row_b = _flash_gdn_grad._cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((d, n)), depth=1
        )
        mem_copy(row_a.next_write(), coeff)
        mem_copy(row_b.next_write(), key.permute((1, 0)))
        matmul(
            self.shared_c.next_write(), row_a.next_read(), row_b.next_read(), init=True
        )
        rows = from_tensor(self.causal_results[0], layout=make_layout((n, d)))
        mem_copy(rows, self.shared_c.next_read().partition(dim=0))
        # L1 按半块交错存放 M 和 L。按 Persistent 的顺序先累加完整 MᵀQ，再累加 Lᵀ(βK)。
        col_a = _flash_gdn_grad._cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((n, n)), depth=1
        )
        col_c = _flash_gdn_grad._cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout((n, d)), depth=1, _slot=1
        )
        half = n // 2
        result = col_c.next_write()
        for term in range_constexpr(2):
            left = col_a.next_write()
            right = row_b.next_write()
            for side in range(2):
                index = 2 * side + term
                mem_copy(
                    tile_slice(left, (n, half), (0, side)),
                    tile_slice(coeff, (half, n), (index, 0)).permute((1, 0)),
                )
                if const_expr(term == 0):
                    feature = tile_slice(self.query_l1, (half, d), (side, 0))
                else:
                    feature = tile_slice(pair, (half, d), (index, 0))
                mem_copy(
                    tile_slice(right, (d, half), (0, side)), feature.permute((1, 0))
                )
            matmul(result, col_a.next_read(), row_b.next_read(), init=term == 0)
        mem_copy(self.causal_results[2], col_c.next_read().partition(dim=0))


class _StagedStageOneWyResultVector(StageOneWyResultVector):
    """WY Cube 乘法结束后，归约 beta 梯度的两个分支。"""

    def __init__(self, shared: _StagedStageOneVector):
        self.block_fp32 = (
            shared.batch_fp32[0],
            shared.causal_results[1],
            shared.batch_fp32[2],
        )
        self.block_bf16 = shared.batch_bf16
        self.temporary_v = shared.value_output
        self.block_beta = shared.batch_scalar
        self.activated_beta = shared.beta_values
        self.causal_low = shared.value_output
        self.saved_beta = shared.beta_gradient_sum[: _flash_gdn_grad.CHUNK_SIZE // 2]

    @jit
    def process_chunk(
        self,
        gm_d_value,
        gm_d_key,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_d_beta,
        chunk,
        gm_out,
        valid_rows,
        resident_dv=None,
        packed_gamma=None,
        early_v: Constexpr[bool] = False,
        keep_beta: dtypes.int64 = 0,
    ):
        """直接归约值和键分支的梯度，不再叠加 dW 的舍入残差。"""
        half_rows = _flash_gdn_grad.CHUNK_SIZE // 2
        row_tile = chunk * 2 + get_subblock_id()
        shape = (half_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        d_value, d_key, gamma = self.block_fp32
        values, keys = self.block_bf16
        if const_expr(early_v):
            values = from_tensor(
                self.temporary_v.next_read(),
                dtype=dtypes.bfloat16,
                layout=make_layout(shape),
            )
        if const_expr(resident_dv is None):
            mem_copy(d_value, tile_slice(gm_d_value, shape, (row_tile, 0)))
        else:
            d_value = resident_dv
        if const_expr(packed_gamma is None):
            _flash_gdn_grad._load_gate_cache(
                gamma, gm_gamma, row_tile * shape[0], shape[0], shape[1], 0
            )
        self._reduce_beta_chunk(
            d_value,
            d_key,
            values,
            keys,
            gamma,
            self.block_beta,
            valid_rows,
            packed_gamma,
        )
        mem_copy(
            tile_slice(gm_out, shape, (row_tile, 0)),
            tile_slice(self.causal_low.next_read(), shape, (2, 0)),
        )
        if keep_beta:
            mem_copy(self.saved_beta, self.block_beta)
        else:
            mem_copy(tile_slice(gm_d_beta, (half_rows,), (row_tile,)), self.block_beta)

    @jit
    def _reduce_beta_chunk(
        self,
        d_value,
        d_key,
        values,
        keys,
        gamma,
        out,
        valid_rows,
        packed_gamma=None,
    ):
        dv_stride, dk_stride = (
            d_value.physical_layout.stride[0],
            d_key.physical_layout.stride[0],
        )
        v_stride, k_stride = (
            values.physical_layout.stride[0],
            keys.physical_layout.stride[0],
        )
        g_stride = gamma.physical_layout.stride[0]
        first = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
        beta = self.activated_beta.next_read()
        k_panel = from_tensor(
            self.causal_low.next_write(),
            offset=8192,
            data_format="nz",
            layout=make_layout((_ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM)),
        )
        result = tile_slice(
            self.causal_low.next_write(),
            (_ROWS_PER_VECTOR, _flash_gdn_grad.KEY_DIM),
            (2, 0),
        )
        with vf(mode="simd"):
            narrow, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
            full = create_mask(pattern="all")
            for row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                # 保持每个半行先 V 后 K 的 FP32 归约顺序。
                one, _ = update_mask(1, elem_bits=32)
                total = vdups(0.0, dtypes.float32, mask=one)
                factor = vload_broadcast(beta, first + row)
                active = vlts(
                    vdups(first + row, dtypes.int32, mask=full), valid_rows, mask=full
                )
                gate = total
                if const_expr(packed_gamma is not None):
                    gate = vexp(vload_broadcast(packed_gamma, first + row), mask=full)
                for half in range_constexpr(2):
                    offset = half * _flash_gdn_grad.LANES
                    value = vcast(
                        vload_unpack(
                            values,
                            row * v_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    key = vcast(
                        vload_unpack(
                            keys,
                            row * k_stride + offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    if const_expr(packed_gamma is None):
                        gate_input = vload(gamma, row * g_stride + offset)
                        gate = vexp(gate_input, mask=full)
                    # 单独舍入 βK，WY 的 FP32 beta 归约继续使用原始 K。
                    scaled = vcast(
                        vmul(key, factor, mask=full),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    low = vreinterpret(
                        vpack(vreinterpret_lanes(scaled, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        k_panel,
                        row * 16 + half * 4 * k_panel.physical_layout.stride[0],
                        low,
                        narrow,
                        block_stride=k_panel.physical_layout.stride[0] // 16,
                        repeat_stride=0,
                    )
                    d_value_row = vload(d_value, row * dv_stride + offset)
                    d_key_row = vload(d_key, row * dk_stride + offset)
                    dv = vselect(
                        vmul(factor, d_value_row, mask=full),
                        vdups(0.0, dtypes.float32, mask=full),
                        cond_mask=active,
                    )
                    vstore_pack(
                        result,
                        row * _flash_gdn_grad.VALUE_DIM + offset,
                        vcast(dv, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    value_term = vmul(d_value_row, value, mask=full)
                    key_term = vmul(d_key_row, vmul(gate, key, mask=full), mask=full)
                    total = vadd(total, vreduce_sum(value_term, mask=full), mask=one)
                    total = vadd(total, vreduce_sum(key_term, mask=full), mask=one)
                vstore_first(out, row, total)
            vmem_bar("vst_vld")


class _StagedStageOneProcess(StageOneProcess):
    """逐 chunk 执行有依赖关系的 WY 逆矩阵及局部梯度阶段。"""

    def __init__(
        self,
        fuse_base=False,
        resident_dr=None,
        resident_dw=None,
        adjacent_decay=False,
        cube_causal=False,
        staged_scalar=False,
        resident_dqg=None,
        resident_dkg=None,
        local_aqk=False,
    ):
        self.vector = _StagedStageOneVector(
            batch_rows=True,
            fuse_base=fuse_base,
            resident_dr=resident_dr,
            resident_dw=resident_dw,
            direct_results=cube_causal,
            staged_scalar=staged_scalar,
            reuse_result_planes=staged_scalar and resident_dqg is not None,
        )
        self.cube_causal = cube_causal
        self.staged_scalar = staged_scalar
        self.matmul = _StagedStageOneMatmul(
            self.vector.causal_results,
            self.vector.causal_l1,
            self.vector.stacked_matrix,
            staged_scalar=staged_scalar,
        )
        self.vector.cache_causal_inputs = cube_causal
        if cube_causal:
            self.causal_operands = _StagedStageOneCausalOperandVector(
                False, self.vector
            )
            self.causal_operands.local_aqk = local_aqk
            self.causal_result = _StagedStageOneCausalResultVector(False, self.vector)
            self.causal_result.second_q = resident_dqg
            self.causal_result.second_k = resident_dkg
        self.wy_result = _StagedStageOneWyResultVector(self.vector)
        self.base_gradient = _StagedBaseGradientVector(
            self.vector,
            resident_dqg,
            enable_prefetch=True,
            resident_dkg=resident_dkg,
        )
        self.value_beta = _StagedValueBetaEpilogueVector(self.vector)
        self.beta_combine = _StagedBetaCombineVector(self.vector)

    @jit
    def process_chunk(
        self,
        gm_inverse,
        gm_values,
        gm_keys,
        gm_gamma,
        gm_beta,
        gm_d_v_new_low,
        gm_d_w_low,
        gm_weighted_v,
        gm_weighted_k,
        gm_d_beta_v,
        gm_d_beta_k,
        gm_d_beta_wy,
        gm_d_lower_unmasked,
        gm_d_qg,
        gm_d_kg,
        gm_d_gate_last,
        gm_d_query_base,
        gm_d_key_base,
        gm_d_gate_base,
        gm_query,
        gm_d_Aqk,
        gm_d_beta_matrix,
        gm_d_query_pair,
        gm_d_key_pair,
        gm_d_gate_pair,
        gm_d_beta_pair,
        gm_d_value,
        gm_d_beta,
        scale: dtypes.float32,
        fused_beta: dtypes.int64,
        inverse_factor: dtypes.float32,
        chunk,
        valid_rows,
        direct_daqk: Constexpr[bool] = False,
        staged_call: Constexpr[bool] = False,
        packed_gamma=None,
        keep_beta: dtypes.int64 = 0,
        beta_destination=None,
        raw_row_start=0,
        compact_gate: dtypes.int64 = 0,
        retain_pair: dtypes.int64 = 0,
        saved_h=None,
        vnew_source=None,
        inverse_ready: Constexpr[bool] = False,
        row_path: dtypes.int64 = 0,
        q_pair=None,
        k_pair=None,
        head_index=0,
        norm_q=None,
        norm_k=None,
        out_q=None,
        out_k=None,
        normalize: dtypes.int64 = 0,
        gate_source=None,
        dt_bias=None,
        has_bias: dtypes.int64 = 0,
    ):
        # 直接路径固定为完整块，补齐路径按实际长度读写。
        active_rows = valid_rows
        if const_expr(inverse_ready):
            active_rows = _flash_gdn_grad.CHUNK_SIZE
        # 这两次矩阵乘仅依赖已准备的阶段 2 梯度和 Akk，可与 AIV 构造加权 V/K 并行。
        inverse = tile_slice(
            gm_inverse,
            (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
            (chunk, 0),
        )
        resident_dv = None
        resident_dv = self.vector.causal_results[0]
        wy_value_result = resident_dv
        self.matmul.compute_weighted_beta_gradient(
            inverse,
            tile_slice(
                gm_d_v_new_low,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            ),
            wy_value_result,
            resident_result=self.staged_scalar,
            reuse_inverse=inverse_ready,
        )
        # 复用 BF16(-dVβ) 计算 dKβ 和严格下三角项。
        feature_panel = from_tensor(
            self.vector.value_gradient.next_write(),
            offset=32768,
            layout=make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.LANES)),
        )
        self.matmul.publish_dkb(
            self.matmul.negative_dvb.next_read(),
            self.wy_result.block_fp32[1],
            from_tensor(
                self.vector.causal_results[2],
                layout=make_layout((_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.LANES)),
            ),
            saved_h,
            row_path,
        )
        # dKβ 尚在计算，先搬入 WY 归约独立使用的 V、K。
        shape = (_ROWS_PER_VECTOR, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        row_tile = chunk * 2 + get_subblock_id()
        values, keys = self.wy_result.block_bf16
        if const_expr(not inverse_ready):
            mem_copy(values, tile_slice(gm_values, shape, (row_tile, 0)))
            mem_copy(keys, tile_slice(gm_keys, shape, (row_tile, 0)))
        _staged_cube_to_vector(0)
        if row_path:
            mem_copy(
                from_tensor(feature_panel, layout=make_layout(shape)),
                self.vector.causal_results[1],
            )
        else:
            mem_copy(
                feature_panel,
                from_tensor(
                    self.vector.causal_results[2],
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.LANES)
                    ),
                ),
            )
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=2)
        mm = self.matmul
        mem_copy(mm.pair_left_l0a.next_write(), mm.negative_dvb.next_read())
        mem_copy(mm.pair_right_l0b.next_write(), vnew_source)
        matmul(
            mm.pair_l0c.next_write(),
            mm.pair_left_l0a.next_read(),
            mm.pair_right_l0b.next_read(),
            init=True,
        )
        if not row_path:
            _flash_gdn_grad.cube_sync_block_wait(PIPE.S, 3, mode=2)
        mem_copy(
            from_tensor(
                mm.causal_results[2],
                layout=make_layout((_ROWS_PER_VECTOR, _flash_gdn_grad.CHUNK_SIZE)),
            ),
            mm.pair_l0c.next_read().partition(dim=0),
        )
        onchip_rewind(reset_sync_id=True)
        # 原始 K 直接走 Cube MTE2，在 WY 归约和因果掩码期间准备 NZ。
        mem_copy(
            self.vector.causal_l1[2],
            tile_slice(
                gm_keys,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                (chunk, 0),
            ),
        )
        mem_copy(
            self.matmul.query_l1,
            tile_slice(
                gm_query,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                (chunk, 0),
            ),
        )
        if compact_gate:
            self.vector.load_compact_softplus_gate(
                valid_rows, gate_source, dt_bias, raw_row_start, head_index, has_bias
            )
        self.wy_result.process_chunk(
            gm_d_beta_v,
            gm_d_beta_k,
            gm_values,
            gm_keys,
            gm_gamma,
            gm_d_beta_wy,
            chunk,
            gm_d_value,
            valid_rows,
            resident_dv=resident_dv,
            packed_gamma=packed_gamma,
            keep_beta=keep_beta,
            early_v=inverse_ready,
        )
        if const_expr(not inverse_ready):
            self.vector.load_causal_cache(gm_query, gm_keys, gm_gamma, chunk)
        key_panel = from_tensor(
            self.vector.value_output.next_read(),
            offset=8192,
            data_format="nz",
            layout=make_layout(shape),
        )
        mem_copy(
            tile_slice(self.vector.causal_l1[1], shape, (get_subblock_id() * 2 + 1, 0)),
            key_panel,
        )
        # βK 和 dV 写回仍在进行。掩码只依赖 lower 与 dAqk，使用独立的 UB 尾部。
        # 保留同步 ID，等系数面板也发出后再统一排空 AIV。
        cube_sync_all()
        _flash_gdn_grad.cube_sync_block_arrive(PIPE.MTE3, 9, mode=2)
        vec_sync_block_wait(PIPE.S, 9, mode=2)
        self.causal_operands.process_chunk_pair(
            gm_query,  # gm_query
            gm_keys,  # gm_key
            gm_gamma,  # gm_gamma
            gm_beta,  # gm_beta
            gm_d_Aqk,  # gm_d_Aqk
            gm_d_lower_unmasked,  # gm_d_lower
            None,  # gm_query_exp
            None,  # gm_key_exp
            None,  # gm_key_inverse_exp
            None,  # gm_query_exp_low
            None,  # gm_key_exp_low
            None,  # gm_key_inverse_exp_low
            None,  # gm_d_output_matrix
            None,  # gm_d_inverse_matrix
            None,  # gm_d_inverse_unweighted
            scale,  # scale
            chunk,  # chunk
            valid_rows,  # valid
            0,  # block_start
            _flash_gdn_grad.CHUNK_SIZE,  # block_end
            0,  # midpoint
            packed_gamma=packed_gamma,
        )
        # causal 面板由 AIV 单向发布到 L1，下一次复用由计算后的交接保护。
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
        _flash_gdn_grad.cube_sync_block_wait(PIPE.S, 1, mode=2)
        onchip_rewind(reset_sync_id=True)
        self.matmul.compute_causal()
        # 因果输入已驻留 L1，Cube 矩阵乘可与 AIV 基础梯度计算重叠。
        if const_expr(packed_gamma is not None):
            if row_path:
                self.base_gradient._base_by_token(
                    self.vector.batch_bf16[1],
                    self.vector.batch_bf16[0],
                    packed_gamma,
                    gm_d_gate_last,
                    active_rows,
                )
        if not row_path:
            self.base_gradient.process_chunk(
                gm_keys,
                gm_query,
                gm_gamma,
                gm_beta,
                gm_d_beta_k,
                gm_d_qg,
                gm_d_kg,
                gm_d_gate_last,
                gm_d_query_base,
                gm_d_key_base,
                gm_d_gate_base,
                chunk,
                valid_rows,
                compact_gate,
                packed_gamma,
            )
        # 新调度复用共享通道前，等待 FIXPIPE 结束。
        # 单头没有待累加的前一头，直接写出归一化梯度。双头仅在第二个 head 写出。
        if row_path == _flash_gdn_grad.ROW_PAIR:
            retain_pair = 1 + head_index % 2
        finish_rows = row_path == _flash_gdn_grad.ROW_SINGLE or (
            row_path == _flash_gdn_grad.ROW_PAIR and retain_pair == 2 and normalize
        )
        if finish_rows:
            self.causal_result._load_pair_norm(
                norm_q, norm_k, raw_row_start, active_rows, inverse_ready
            )
        _staged_cube_to_vector(2)
        if finish_rows:
            if row_path == _flash_gdn_grad.ROW_SINGLE:
                self.causal_result._normalized_rows(
                    out_q, out_k, raw_row_start, active_rows, inverse_ready, True
                )
            else:
                self.causal_result._normalized_rows(
                    out_q, out_k, raw_row_start, active_rows, inverse_ready
                )
        else:
            self.causal_result.process_chunk(
                gm_query,  # gm_query
                gm_keys,  # gm_key
                gm_gamma,  # gm_gamma
                None,  # gm_d_query_exp
                None,  # gm_d_key_row_exp
                None,  # gm_d_key_col_output
                None,  # gm_d_key_col_inverse
                None,  # gm_d_beta_matrix
                gm_d_query_pair,  # gm_d_query
                gm_d_key_pair,  # gm_d_key
                gm_d_gate_pair,  # gm_d_gate
                gm_d_beta_pair,  # gm_d_beta
                chunk,  # chunk
                valid_rows,  # valid
                0,  # block_start
                _flash_gdn_grad.CHUNK_SIZE,  # block_end
                0,  # midpoint
                retain_pair,
                keep_beta=keep_beta,
                compact_gate=compact_gate,
                row_path=row_path,
            )
        # 同一 AIV 内的 beta 消费只依赖本地 Vector，Q/K 写回可继续。
        if not row_path or not keep_beta:
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=1)
            vec_sync_block_wait(PIPE.S, 3, mode=1)
        onchip_rewind(reset_sync_id=False)
        if const_expr(staged_call and beta_destination is not None):
            if keep_beta:
                self.beta_combine.finish_resident_half(
                    self.causal_result.resident_beta,
                    self.vector.beta_tile,
                    beta_destination,
                    raw_row_start,
                    fused_beta,
                    inverse_factor,
                    active_rows,
                    inverse_ready,
                )
        if not keep_beta and get_subblock_id() == 0:
            # 两个 AIV 负责不重叠 token 行；每行只合并一次 WY 和因果项，再按请求的梯度 dtype 写出.
            self.beta_combine.process_chunk_single_pair(
                gm_beta,
                gm_d_beta_wy,
                gm_d_beta_pair,
                gm_d_beta,
                chunk,
                valid_rows,
                fused_beta,
                inverse_factor,
            )


@jit
def _staged_finish_epilogue_pipes():
    # 两个 AIV 均已发布结果，各流水线可独立排空，让 Cube 提前处理下一头。
    cube_sync_all()
    vec_sync_all()
    onchip_rewind(reset_sync_id=True)


@jit
def _finish_staged_stage_one_chunk(
    gm_effective_query,
    gm_effective_key,
    gm_value,
    gm_activated_beta,
    gm_Akk,
    vnew_source,
    gm_g_cumsum,
    gm_stage_two_d_v_new,
    gm_stage_two_d_w,
    gm_stage_two_d_qg,
    gm_stage_two_d_kg,
    gm_stage_two_d_Aqk,
    gm_stage_two_d_gate_last,
    gm_task_metadata,
    gm_sequence_lengths,
    gm_public_d_value,
    gm_public_d_beta,
    gm_raw_gate,
    gm_A_log,
    gm_dt_bias,
    gm_q_rstd,
    gm_k_rstd,
    gm_public_d_query,
    gm_public_d_key,
    gm_public_d_gate,
    gm_public_dA,
    gm_public_dBias,
    gm_inverse,
    gm_values,
    gm_keys,
    gm_gamma,
    gm_beta,
    gm_d_v_new_low,
    gm_d_w_low,
    gm_weighted_v,
    gm_weighted_k,
    gm_d_beta_v,
    gm_d_beta_k,
    gm_d_beta_wy,
    gm_d_lower_unmasked,
    gm_d_qg,
    gm_d_kg,
    gm_d_gate_last,
    gm_d_query_base,
    gm_d_key_base,
    gm_d_gate_base,
    gm_query,
    gm_d_Aqk,
    gm_d_beta_matrix,
    gm_d_query_pair,
    gm_d_key_pair,
    gm_d_gate_pair,
    gm_d_beta_pair,
    gm_d_value,
    gm_d_beta,
    saved_h,
    gm_state_gradients,
    gm_output_gradient,
    scale: dtypes.float32,
    fused_beta: dtypes.int64,
    inverse_factor: dtypes.float32,
    heads_per_key_head: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    use_l2norm: dtypes.int64,
    softplus: dtypes.int64,
    lower_bound: dtypes.float32,
    padded_layout: dtypes.int64,
    recompute_single_chunk_alog: dtypes.int64,
    selected_task: dtypes.int64,
    selected_chunk: dtypes.int64,
    staged: Constexpr[bool] = False,
    resident_dr=None,
    resident_dw=None,
    ready_dr=None,
    resident_dqg=None,
    resident_dkg=None,
    row_path: dtypes.int64 = 0,
    local_slot=None,
):
    process = _StagedStageOneProcess(
        resident_dr=resident_dr,
        resident_dw=resident_dw,
        resident_dqg=resident_dqg,
        resident_dkg=resident_dkg,
        cube_causal=staged,
        local_aqk=staged and gm_stage_two_d_v_new.dtype == dtypes.bfloat16,
        staged_scalar=staged,
    )
    vector = process.vector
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
    raw_batch = 0
    raw_token_start = compact_token_start
    if padded_layout:
        raw_batch = seq_idx
        raw_token_start = 0
    qk_head = value_head // heads_per_key_head
    query_source = gm_effective_query[raw_batch, qk_head, None, None]
    key_source = gm_effective_key[raw_batch, qk_head, None, None]
    value_source = gm_value[raw_batch, value_head, None, None]
    gamma_source = gm_g_cumsum[raw_batch, value_head, None, None]
    d_v_new_source = gm_stage_two_d_v_new[0, 0, None, None]
    d_w_source = gm_stage_two_d_w[0, 0, None, None]
    d_key_source = gm_stage_two_d_kg[0, 0, None, None]
    beta_source = gm_activated_beta[raw_batch, value_head, None, None]
    value_destination = gm_public_d_value[raw_batch, value_head, None, None]
    beta_destination = gm_public_d_beta[raw_batch, value_head, None, 0]
    raw_gate_source = gm_raw_gate[raw_batch, value_head, None, None]
    gate_destination = gm_public_d_gate[raw_batch, value_head, None, None]
    chunk = selected_chunk
    if fused_gate:
        if chunk < chunks:
            vector.begin_gate_task()
    if gm_inverse.shape[0] > 0:
        if chunk < chunks:
            scratch_chunk = block_idx
            # Q/K 贡献按 [组内 head, 核, 行] 排列，切出当前 head 后与其他暂存共用核索引。
            span = get_block_num() * _flash_gdn_grad.CHUNK_SIZE
            start = (value_head % heads_per_key_head) * span
            local_d_query_base = gm_d_query_base[start : start + span, None]
            local_d_key_base = gm_d_key_base[start : start + span, None]
            local_d_query_pair = gm_d_query_pair[start : start + span, None]
            local_d_key_pair = gm_d_key_pair[start : start + span, None]
            valid_rows = seq_len - chunk * _flash_gdn_grad.CHUNK_SIZE
            if valid_rows > _flash_gdn_grad.CHUNK_SIZE:
                valid_rows = _flash_gdn_grad.CHUNK_SIZE
            raw_row_start = raw_token_start + chunk * _flash_gdn_grad.CHUNK_SIZE
            compact_row_start = gradient_slot * _flash_gdn_grad.CHUNK_SIZE
            inverse_batch = dtypes.int64(raw_batch)
            inverse_row_start = raw_row_start
            inverse_source = gm_Akk[inverse_batch, value_head, None, None]
            d_Aqk_source = gm_stage_two_d_Aqk[block_idx, 0, None, None]
            half_start = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
            destination_row = scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + half_start
            direct_inputs = 0
            if (
                valid_rows == _flash_gdn_grad.CHUNK_SIZE
                and query_source.physical_layout.stride[-1] == 1
                and key_source.physical_layout.stride[-1] == 1
                and value_source.physical_layout.stride[-1] == 1
                and inverse_source.physical_layout.stride[-1] == 1
            ):
                direct_inputs = 1
            if direct_inputs == 0:
                vector.load_full_chunk_rows(
                    query_source,
                    raw_row_start + half_start,
                    gm_query,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - half_start)
                    ),
                )
                vector.load_full_chunk_rows(
                    key_source,
                    raw_row_start + half_start,
                    gm_keys,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - half_start)
                    ),
                )
                vector.load_full_chunk_rows(
                    value_source,
                    raw_row_start + half_start,
                    gm_values,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - half_start)
                    ),
                )
                vector.load_full_chunk_rows(
                    inverse_source,
                    inverse_row_start + half_start,
                    gm_inverse,
                    destination_row,
                    _flash_gdn_grad.CHUNK_SIZE,
                    valid_rows=max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - half_start)
                    ),
                )
            # The staged finish uses effective Q/K and gamma, not saved qg/kg.
            if direct_inputs:
                # 先提交 WY 行归约需要的 V 和 K，再准备标量门控和 dW 残差。
                wy_keys = vector.batch_bf16[1]
                wy_values = from_tensor(
                    vector.value_output.next_write(),
                    dtype=dtypes.bfloat16,
                    layout=make_layout((_ROWS_PER_VECTOR, _flash_gdn_grad.VALUE_DIM)),
                )
                mem_copy(
                    wy_values,
                    _flash_gdn_grad._token_rows_tile(
                        value_source,
                        raw_row_start + half_start,
                        _ROWS_PER_VECTOR,
                        _flash_gdn_grad.VALUE_DIM,
                    ),
                )
                if row_path != _flash_gdn_grad.ROW_PAIR or value_head % 2 == 0:
                    mem_copy(
                        vector.batch_bf16[0],
                        _flash_gdn_grad._token_rows_tile(
                            query_source,
                            raw_row_start + half_start,
                            _ROWS_PER_VECTOR,
                            _flash_gdn_grad.KEY_DIM,
                        ),
                    )
                    mem_copy(
                        wy_keys,
                        _flash_gdn_grad._token_rows_tile(
                            key_source,
                            raw_row_start + half_start,
                            _ROWS_PER_VECTOR,
                            _flash_gdn_grad.KEY_DIM,
                        ),
                    )
            packed_gamma = None
            if const_expr(
                staged
                and gamma_source.shape[-1] == 1
                and gamma_source.dtype == dtypes.float32
            ):
                packed_gamma = tile_slice(
                    vector.fp32_rows[12], (1, _flash_gdn_grad.CHUNK_SIZE), (0, 0)
                )
                if valid_rows < _flash_gdn_grad.CHUNK_SIZE:
                    vector._zero_fp32_row(packed_gamma, _flash_gdn_grad.CHUNK_SIZE)
                if valid_rows > 0:
                    scalar_source = from_tensor(
                        gamma_source,
                        layout=make_layout(
                            (gamma_source.shape[-2], 1),
                            stride=(gamma_source.physical_layout.stride[-2], 1),
                        ),
                    )
                    window = scalar_source[
                        raw_row_start : raw_row_start + valid_rows, None
                    ]
                    mem_copy(
                        packed_gamma[None, :valid_rows],
                        window.permute((1, 0)),
                        options=copy_options(engine="nddma"),
                    )
            else:
                vector.load_full_chunk_rows(
                    gamma_source,
                    raw_row_start + half_start,
                    gm_gamma,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    valid_rows=max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - half_start)
                    ),
                )
            # 窗口路径直接从 L0B 消费 dR，尾块也无需回写一份 BF16 副本。
            if const_expr(local_slot is None) and direct_inputs == 0:
                vector.load_full_chunk_rows(
                    d_v_new_source,
                    compact_row_start + half_start,
                    gm_d_v_new_low,
                    destination_row,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    True,
                    0,
                    valid_rows=max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - half_start)
                    ),
                    resident=resident_dr,
                )
            if const_expr(vector.correct_wy_diagonal and local_slot is None):
                # 窗口路径由 -dVβ 和 H 直接计算 dKβ，无需在此构造 dW 残差。
                vector.prepare_saved_dw_residual()
            # Staged causal masking reads the raw matrix from UB or the producer GM tile.
            if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                if beta_source.physical_layout.stride[-2] == 1:
                    vector.load_contiguous_beta_chunk(
                        beta_source, raw_row_start, gm_beta, scratch_chunk
                    )
                else:
                    vector.load_strided_beta_chunk(
                        beta_source, raw_row_start, gm_beta, scratch_chunk
                    )
            else:
                vector.load_beta_window(
                    beta_source, raw_row_start, gm_beta, scratch_chunk, valid_rows
                )
            # 完整块的 WY 只读已发布的 inverse 和 dR，AIV 的门控、beta 和残差准备无需阻塞 Cube。
            if direct_inputs:
                _staged_finish_epilogue_pipes()
            else:
                _flash_gdn_grad._sync_cube_vector_handoff(0, reset_sync_id=True)
            daqk_operand = gm_d_Aqk
            daqk_operand = d_Aqk_source
            compact_gate = 0
            if fused_gate and softplus and valid_rows > 0:
                compact_gate = 1
            keep_beta = 0
            if beta_destination.physical_layout.stride[-2] == 1:
                if not recompute_single_chunk_alog:
                    keep_beta = direct_inputs
                    if row_path == _flash_gdn_grad.ROW_SINGLE:
                        keep_beta = 1
            if const_expr(gm_stage_two_d_v_new.dtype == dtypes.bfloat16):
                wy_dr = tile_slice(
                    d_v_new_source,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (gradient_slot, 0),
                )
            else:
                wy_dr = tile_slice(
                    ready_dr,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                    (block_idx, 0),
                )
            if direct_inputs:
                retain_pair = 0
                if heads_per_key_head == 2 and value_head % 2 == 1:
                    retain_pair = 1
                process.process_chunk(
                    _flash_gdn_grad._token_rows_tile(
                        inverse_source,
                        inverse_row_start,
                        _flash_gdn_grad.CHUNK_SIZE,
                        _flash_gdn_grad.CHUNK_SIZE,
                    ),
                    _flash_gdn_grad._token_rows_tile(
                        value_source,
                        raw_row_start,
                        _flash_gdn_grad.CHUNK_SIZE,
                        _flash_gdn_grad.VALUE_DIM,
                    ),
                    _flash_gdn_grad._token_rows_tile(
                        key_source,
                        raw_row_start,
                        _flash_gdn_grad.CHUNK_SIZE,
                        _flash_gdn_grad.KEY_DIM,
                    ),
                    tile_slice(
                        gm_gamma,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_beta, (_flash_gdn_grad.CHUNK_SIZE,), (scratch_chunk,)
                    ),
                    wy_dr,
                    tile_slice(
                        gm_d_w_low,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_weighted_v,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_weighted_k,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_d_beta_v,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_d_beta_k,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_d_beta_wy, (_flash_gdn_grad.CHUNK_SIZE,), (scratch_chunk,)
                    ),
                    tile_slice(
                        gm_d_lower_unmasked,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_d_qg,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        d_key_source,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (block_idx, 0),
                    ),
                    gm_stage_two_d_gate_last,
                    tile_slice(
                        local_d_query_base,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        local_d_key_base,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_d_gate_base,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    _flash_gdn_grad._token_rows_tile(
                        query_source,
                        raw_row_start,
                        _flash_gdn_grad.CHUNK_SIZE,
                        _flash_gdn_grad.KEY_DIM,
                    ),
                    daqk_operand,
                    tile_slice(
                        gm_d_beta_matrix,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        local_d_query_pair,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        local_d_key_pair,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_d_gate_pair,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM),
                        (scratch_chunk, 0),
                    ),
                    tile_slice(
                        gm_d_beta_pair, (_flash_gdn_grad.CHUNK_SIZE,), (scratch_chunk,)
                    ),
                    _flash_gdn_grad._token_rows_tile(
                        value_destination,
                        raw_row_start,
                        _flash_gdn_grad.CHUNK_SIZE,
                        _flash_gdn_grad.VALUE_DIM,
                    ),
                    tile_slice(
                        gm_d_beta, (_flash_gdn_grad.CHUNK_SIZE,), (scratch_chunk,)
                    ),
                    scale,
                    fused_beta,
                    inverse_factor,
                    0,
                    valid_rows,
                    direct_daqk=staged and not process.cube_causal,
                    staged_call=staged,
                    packed_gamma=packed_gamma,
                    retain_pair=retain_pair,
                    keep_beta=keep_beta,
                    beta_destination=beta_destination,
                    raw_row_start=raw_row_start,
                    saved_h=saved_h,
                    vnew_source=vnew_source,
                    compact_gate=compact_gate,
                    inverse_ready=True,
                    row_path=row_path,
                    q_pair=gm_d_query_pair,
                    k_pair=gm_d_key_pair,
                    head_index=value_head,
                    norm_q=gm_q_rstd[raw_batch, qk_head, None, None],
                    norm_k=gm_k_rstd[raw_batch, qk_head, None, None],
                    out_q=gm_public_d_query[raw_batch, qk_head, None, None],
                    out_k=gm_public_d_key[raw_batch, qk_head, None, None],
                    normalize=use_l2norm,
                    gate_source=raw_gate_source,
                    dt_bias=gm_dt_bias,
                    has_bias=has_bias,
                )
            else:
                process.process_chunk(
                    gm_inverse,
                    gm_values,
                    gm_keys,
                    gm_gamma,
                    gm_beta,
                    gm_d_v_new_low,
                    gm_d_w_low,
                    gm_weighted_v,
                    gm_weighted_k,
                    gm_d_beta_v,
                    gm_d_beta_k,
                    gm_d_beta_wy,
                    gm_d_lower_unmasked,
                    gm_d_qg,
                    gm_d_kg,
                    gm_stage_two_d_gate_last,
                    local_d_query_base,
                    local_d_key_base,
                    gm_d_gate_base,
                    gm_query,
                    daqk_operand,
                    gm_d_beta_matrix,
                    local_d_query_pair,
                    local_d_key_pair,
                    gm_d_gate_pair,
                    gm_d_beta_pair,
                    gm_d_value,
                    gm_d_beta,
                    scale,
                    fused_beta,
                    inverse_factor,
                    scratch_chunk,
                    valid_rows,
                    direct_daqk=staged and not process.cube_causal,
                    staged_call=staged,
                    packed_gamma=packed_gamma,
                    keep_beta=keep_beta,
                    beta_destination=beta_destination,
                    raw_row_start=raw_row_start,
                    saved_h=saved_h,
                    vnew_source=vnew_source,
                    compact_gate=compact_gate,
                    row_path=row_path,
                    q_pair=gm_d_query_pair,
                    k_pair=gm_d_key_pair,
                    head_index=value_head,
                    norm_q=gm_q_rstd[raw_batch, qk_head, None, None],
                    norm_k=gm_k_rstd[raw_batch, qk_head, None, None],
                    out_q=gm_public_d_query[raw_batch, qk_head, None, None],
                    out_k=gm_public_d_key[raw_batch, qk_head, None, None],
                    normalize=use_l2norm,
                    gate_source=raw_gate_source,
                    dt_bias=gm_dt_bias,
                    has_bias=has_bias,
                )
            vector.begin_gate_chunk()
            alog = 0.0
            if fused_gate:
                alog = gm_A_log[value_head]
            first_half = get_subblock_id()
            half_stride = get_subblock_dim()
            for half in range(first_half, 2, half_stride):
                vector.begin_gate_half()
                gate_rows = valid_rows
                if fused_gate:
                    if compact_gate or valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                        if compact_gate:
                            vector.finish_compact_softplus_gate(
                                valid_rows,
                                gm_d_gate_pair,
                                raw_gate_source,
                                gm_dt_bias,
                                gate_destination,
                                scratch_chunk,
                                raw_row_start,
                                half,
                                value_head,
                                alog,
                                has_bias,
                                row_path,
                            )
                        else:
                            vector.gate_full_chunk(
                                gm_d_gate_base,
                                gm_d_gate_pair,
                                raw_gate_source,
                                gm_dt_bias,
                                gate_destination,
                                scratch_chunk,
                                raw_row_start,
                                half,
                                value_head,
                                alog,
                                has_bias,
                                softplus,
                                lower_bound,
                            )
                        gate_rows = 0
                    else:
                        vector.gate_padded_chunk(
                            gm_d_gate_base,
                            gm_d_gate_pair,
                            raw_gate_source,
                            gm_dt_bias,
                            gate_destination,
                            scratch_chunk,
                            raw_row_start,
                            valid_rows,
                            half,
                            value_head,
                            alog,
                            has_bias,
                            softplus,
                            lower_bound,
                        )
                        gate_rows = 0
                for reverse_row in range(gate_rows):
                    row = valid_rows - reverse_row - 1
                    vector.gate_row(
                        gm_d_gate_base,
                        gm_d_gate_pair,
                        raw_gate_source,
                        gm_dt_bias,
                        gate_destination,
                        scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + row,
                        raw_row_start + row,
                        half,
                        value_head,
                        alog,
                        fused_gate,
                        has_bias,
                        softplus,
                        lower_bound,
                    )
                if fused_gate and not compact_gate:
                    vector.accumulate_gate_chunk(half)
            if compact_gate:
                vector.store_compact_gate_parameters(
                    gm_public_dA, gm_public_dBias, value_head, has_bias
                )
            elif fused_gate:
                vector.finish_gate_task_atomic(
                    gm_public_dA, gm_public_dBias, value_head, has_bias
                )
            half_start = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
            if direct_inputs == 0:
                vector.store_value_window(
                    gm_d_value,
                    scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + half_start,
                    value_destination,
                    raw_row_start + half_start,
                    max(
                        0, min(_flash_gdn_grad.CHUNK_SIZE // 2, valid_rows - half_start)
                    ),
                )
            if not keep_beta and get_subblock_id() == 0:
                beta_output_rows = valid_rows
                if recompute_single_chunk_alog:
                    # FP32 辅助路径负责当前任务的有效 beta 行，其 block 分配不同于阶段 1。
                    if chunks == 1:
                        beta_output_rows = 0
                if beta_output_rows > 0:
                    vector.store_beta_window(
                        gm_d_beta,
                        scratch_chunk,
                        beta_destination,
                        raw_row_start,
                        beta_output_rows,
                    )
            if heads_per_key_head == 1 and row_path != _flash_gdn_grad.ROW_SINGLE:
                # 当前 value head 是其 Q/K head 的唯一贡献者，下一 chunk 前消费刚生成的行。
                head_output_rows = valid_rows
                head_output_start = 0
                if valid_rows == _flash_gdn_grad.CHUNK_SIZE:
                    vector.finish_single_head_chunk(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        scratch_chunk,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        raw_batch,
                        raw_row_start,
                        use_l2norm,
                    )
                    head_output_rows = 0
                elif valid_rows >= vector.head_batch_rows:
                    vector.finish_single_head_chunk(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        scratch_chunk,
                        raw_batch,
                        qk_head,
                        raw_row_start,
                        raw_batch,
                        raw_row_start,
                        use_l2norm,
                        valid_rows=valid_rows,
                    )
                    head_output_start = (
                        valid_rows // vector.head_batch_rows
                    ) * vector.head_batch_rows
                for row in range(
                    head_output_start + get_subblock_id(),
                    head_output_rows,
                    get_subblock_dim(),
                ):
                    scratch_row = scratch_chunk * _flash_gdn_grad.CHUNK_SIZE + row
                    vector.begin_head_row()
                    vector.add_head_row(
                        gm_d_query_base,
                        gm_d_query_pair,
                        gm_d_key_base,
                        gm_d_key_pair,
                        scratch_row,
                    )
                    vector.finish_head_row(
                        gm_effective_query,
                        gm_effective_key,
                        gm_q_rstd,
                        gm_k_rstd,
                        gm_public_d_query,
                        gm_public_d_key,
                        raw_batch,
                        qk_head,
                        raw_row_start + row,
                        raw_batch,
                        raw_row_start + row,
                        use_l2norm,
                    )
    # 同组之前的 value head 已在当前核槽位留下 FP32 Q/K 贡献，只有最后一个 head 执行归一化并写出总和。
    if (
        gm_effective_query.shape[2] > 0
        and heads_per_key_head > 1
        and value_head % heads_per_key_head == heads_per_key_head - 1
    ):
        chunk_start = selected_chunk * _flash_gdn_grad.CHUNK_SIZE
        valid = min(_flash_gdn_grad.CHUNK_SIZE, max(seq_len - chunk_start, 0))
        gqa_begin = 0
        if valid > 0 and heads_per_key_head == 2:
            if not row_path or not use_l2norm:
                vector.finish_gqa_pair_chunk(
                    gm_d_query_base,
                    gm_d_query_pair,
                    gm_d_key_base,
                    gm_d_key_pair,
                    gm_effective_query,
                    gm_effective_key,
                    gm_q_rstd,
                    gm_k_rstd,
                    gm_public_d_query,
                    gm_public_d_key,
                    block_idx,
                    raw_batch,
                    qk_head,
                    raw_token_start + chunk_start,
                    use_l2norm,
                    valid,
                    resident_dqg,
                    resident_dkg,
                    row_path,
                )
            gqa_begin = valid
        for row in range(gqa_begin + get_subblock_id(), valid, get_subblock_dim()):
            vector.begin_head_row()
            for local_head in range(heads_per_key_head):
                scratch_row = (
                    local_head * get_block_num() + block_idx
                ) * _flash_gdn_grad.CHUNK_SIZE + row
                vector.add_head_row(
                    gm_d_query_base,
                    gm_d_query_pair,
                    gm_d_key_base,
                    gm_d_key_pair,
                    scratch_row,
                )
            vector.finish_head_row(
                gm_effective_query,
                gm_effective_key,
                gm_q_rstd,
                gm_k_rstd,
                gm_public_d_query,
                gm_public_d_key,
                raw_batch,
                qk_head,
                raw_token_start + chunk_start + row,
                raw_batch,
                raw_token_start + chunk_start + row,
                use_l2norm,
            )

    if padded_layout and selected_chunk == 0:
        vector.zero_task_padding(
            gm_public_d_value,
            gm_public_d_beta,
            gm_public_d_gate,
            gm_public_d_query,
            gm_public_d_key,
            seq_idx,
            value_head,
            heads_per_key_head,
            seq_len,
        )
    _staged_finish_epilogue_pipes()
