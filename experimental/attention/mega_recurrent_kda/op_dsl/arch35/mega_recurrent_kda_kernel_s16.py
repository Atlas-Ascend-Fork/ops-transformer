# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA S16 专用流水，均衡窗口和尾窗口流水。"""

from __future__ import annotations

from cannbotdsl import PIPE, dtypes
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)

if __package__:
    from .mega_recurrent_kda_common import BETA_TILE_WIDTH, HEAD_DIM, ReplayPool
    from .mega_recurrent_kda_cube_common import (
        CubeOnlyLowRankDecayStage,
        H7168CubeProjectionStage,
        H7168S4BetaProjectionStage,
        H7168S4ProjectionStage,
    )
    from .mega_recurrent_kda_kernel import (
        H7168VariableLengthMegaKernel,
        _S16Launch,
        _WindowTransfer,
    )
    from .mega_recurrent_kda_vector_common import (
        ConvWindowS16,
        H7168SequenceRecurrentStage,
    )
else:
    from mega_recurrent_kda_common import BETA_TILE_WIDTH, HEAD_DIM, ReplayPool
    from mega_recurrent_kda_cube_common import (
        CubeOnlyLowRankDecayStage,
        H7168CubeProjectionStage,
        H7168S4BetaProjectionStage,
        H7168S4ProjectionStage,
    )
    from mega_recurrent_kda_kernel import (
        H7168VariableLengthMegaKernel,
        _S16Launch,
        _WindowTransfer,
    )
    from mega_recurrent_kda_vector_common import (
        ConvWindowS16,
        H7168SequenceRecurrentStage,
    )


class H7168ProjectionOnlyStage:
    """Future-window Cube work runs alongside current-window Vector replay."""

    def __init__(self, heads, rows=128):
        # 按头数和行分块配置投影。
        self.heads = int(heads)
        self.rows = int(rows)
        self.panel_rows = 64 if int(rows) == 192 else min(int(rows), 128)
        assert self.rows % self.panel_rows == 0
        self.row_partition = self.rows >= 256 and self.heads == 6
        self.beta_groups = self.rows // self.panel_rows if self.row_partition else 1
        self.decay_groups = self.rows // self.panel_rows if self.row_partition else 3
        self.beta_width = (
            (heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH
        ) * BETA_TILE_WIDTH

    @jit
    def project(
        self, x, wqkv, wa, wb, wbeta, wz, unused, qkv_projection, decay, beta, gate
    ):
        # 按行分派主投影与辅助投影任务。
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        block = get_block_idx()
        projection_cores = get_block_num() - (self.decay_groups + self.beta_groups)
        # QKV 与输出门控共用一组投影核，按任务号切换目标张量和权重。
        if block < projection_cores:
            projection = H7168CubeProjectionStage(self.rows)
            for task in range(block, 4 * self.heads, projection_cores):
                if task < 3 * self.heads:
                    projection.project_tile(qkv_projection, x, wqkv, 0, task)
                else:
                    projection.project_tile(gate, x, wz, 0, task - 3 * self.heads)
        else:
            onchip_rewind(reset_sync_id=True)
            auxiliary = block - projection_cores
            # beta 使用前一段辅助任务编号，剩余编号重新映射到低秩投影。
            if auxiliary < self.beta_groups:
                beta_stage = H7168S4BetaProjectionStage(
                    self.panel_rows, self.beta_width
                )
                for panel in range(
                    auxiliary, self.rows // self.panel_rows, self.beta_groups
                ):
                    beta_stage.project_to_gm(
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wbeta,
                        beta[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        0,
                        x.shape[1] // 128,
                    )
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            if auxiliary >= self.beta_groups:
                if const_expr(self.row_partition):
                    stage = H7168S4ProjectionStage(self.panel_rows)
                    low_rank = CubeOnlyLowRankDecayStage(stage, self.heads)
                    for panel in range(
                        auxiliary - self.beta_groups,
                        self.rows // self.panel_rows,
                        self.decay_groups,
                    ):
                        low_rank.project(
                            decay[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            x[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            wa,
                            wb,
                            x.shape[1] // 128,
                            get_subblock_id(),
                        )
                else:
                    stage = H7168S4ProjectionStage(self.panel_rows)
                    low_rank = CubeOnlyLowRankDecayStage(
                        stage, self.heads // self.decay_groups
                    )
                    begin = (
                        (auxiliary - self.beta_groups)
                        * (self.heads // self.decay_groups)
                        * 128
                    )
                    end = begin + self.heads // self.decay_groups * 128
                    for panel in range(self.rows // self.panel_rows):
                        low_rank.project(
                            decay[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                begin:end,
                            ],
                            x[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            wa,
                            wb[begin:end, None],
                            x.shape[1] // 128,
                            get_subblock_id(),
                        )


class H7168HeadStage(H7168ProjectionOnlyStage):
    """Publish each QKV channel to its paired AIV without a grid barrier."""

    def __init__(self, heads, rows=128, precise_div=True):
        # 按头数和行分块配置投影。
        super().__init__(heads, rows)

    @jit
    def execute(
        self,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        unused,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        conv,
        indices,
        accepted,
        seq_offsets,
        conv_weight,
        conv_stride,
        window_start,
        window_end,
        first_sequence,
        uniform_length,
    ):
        # 按头和行分块执行投影与卷积。
        block = get_block_idx()
        projection_cores = get_block_num() - (self.decay_groups + self.beta_groups)
        # 前三个头区间需要卷积，最后一个区间只生成门控输入。
        if block < projection_cores:
            projection = H7168CubeProjectionStage(self.rows)
            convolution = ConvWindowS16(precise_silu_div=True)
            rounds = (4 * self.heads + projection_cores - 1 - block) // projection_cores
            for iteration in range(rounds):
                task = block + iteration * projection_cores
                if task < 3 * self.heads:
                    projection.project_tile(qkv_projection, x, wqkv, 0, task)
                    cube_sync_block_arrive(PIPE.FIXPIPE, 4 + iteration % 10, mode=2)
                    vec_sync_block_wait(PIPE.S, 4 + iteration % 10, mode=2)
                    convolution.convolve(
                        convolved,
                        qkv_projection,
                        conv,
                        indices,
                        accepted,
                        seq_offsets,
                        conv_weight,
                        conv_stride,
                        window_start,
                        window_end,
                        first_sequence,
                        uniform_length,
                        task,
                    )
                else:
                    projection.project_tile(gate, x, wz, 0, task - 3 * self.heads)
            # At most three QKV rounds for N=6/12/24 and 32 cores: flags do
            # not wrap. Drain once, allowing the next Cube panel to overlap
            # this panel's Vector convolution.
            if block < 3 * self.heads:
                vec_sync_block_arrive(PIPE.MTE3, 14, mode=2)
                cube_sync_block_wait(PIPE.S, 14, mode=2)
        else:
            onchip_rewind(reset_sync_id=True)
            auxiliary = block - projection_cores
            # 辅助核按照分配的行范围写 beta，后续核心分摊衰减投影。
            if auxiliary < self.beta_groups:
                beta_stage = H7168S4BetaProjectionStage(
                    self.panel_rows, self.beta_width
                )
                for panel in range(
                    auxiliary, self.rows // self.panel_rows, self.beta_groups
                ):
                    beta_stage.project_to_gm(
                        x[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        wbeta,
                        beta[
                            panel * self.panel_rows : (panel + 1) * self.panel_rows,
                            None,
                        ],
                        0,
                        x.shape[1] // 128,
                    )
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            if auxiliary >= self.beta_groups:
                if const_expr(self.row_partition):
                    stage = H7168S4ProjectionStage(self.panel_rows)
                    low_rank = CubeOnlyLowRankDecayStage(stage, self.heads)
                    for panel in range(
                        auxiliary - self.beta_groups,
                        self.rows // self.panel_rows,
                        self.decay_groups,
                    ):
                        low_rank.project(
                            decay[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            x[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            wa,
                            wb,
                            x.shape[1] // 128,
                            get_subblock_id(),
                        )
                else:
                    stage = H7168S4ProjectionStage(self.panel_rows)
                    low_rank = CubeOnlyLowRankDecayStage(
                        stage, self.heads // self.decay_groups
                    )
                    begin = (
                        (auxiliary - self.beta_groups)
                        * (self.heads // self.decay_groups)
                        * 128
                    )
                    end = begin + self.heads // self.decay_groups * 128
                    for panel in range(self.rows // self.panel_rows):
                        low_rank.project(
                            decay[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                begin:end,
                            ],
                            x[
                                panel * self.panel_rows : (panel + 1) * self.panel_rows,
                                None,
                            ],
                            wa,
                            wb[begin:end, None],
                            x.shape[1] // 128,
                            get_subblock_id(),
                        )


class S16PipelinedKernel(_S16Launch, _WindowTransfer, H7168VariableLengthMegaKernel):
    """H7168 BSH S16: alternate recurrence/projection and Conv/output.

    Two request-aligned row banks preserve request boundaries. Conv and KDA use the
    same AIV owner for every (request, head), allowing local completion
    before the last recurrence without a grid barrier.
    """

    def __init__(
        self,
        heads,
        hidden_size,
        use_fixed_seq_len,
        low_rank_gate=False,
        window_rows=256,
        balanced_output=False,
    ):
        # 配置窗口流水的递推和输出处理方式。
        super().__init__(heads, hidden_size, use_fixed_seq_len, low_rank_gate)
        self.window_rows = int(window_rows)
        self.balanced_output = bool(balanced_output)
        assert self.window_rows in (256, 512)
        assert self.window_rows == 256 or int(heads) == 6
        self.use_native_div = True

    @jit
    def prepare_input(self, x, padded, window):
        self._prepare_input(x, padded, window, self.window_rows)

    @jit
    def copy_output(self, out, padded, window):
        self._copy_output(out, padded, window, self.window_rows)

    @jit
    def replay_window(
        self,
        gated,
        convolved,
        decay,
        beta,
        gate,
        gamma,
        alog,
        bias,
        checkpoint,
        indices,
        seq_offsets,
        replay_u,
        replay_k,
        replay_decay,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        window,
        total,
    ):
        # 按窗口边界选择状态槽并执行递推。
        start = window * self.window_rows
        end = start + self.window_rows
        if end > total:
            end = total
        first = start // 16
        last = end // 16
        selected = indices[first:last,]
        replay_u_pool = ReplayPool(replay_u, selected, u_stride, self.heads, record_s)
        replay_k_pool = ReplayPool(replay_k, selected, k_stride, self.heads, record_s)
        replay_decay_pool = ReplayPool(
            replay_decay, selected, decay_stride, self.heads, record_s
        )
        stage = H7168SequenceRecurrentStage(
            self.heads,
            use_token_window=True,
            use_aiv_subblocks=True,
            use_fixed_seq_len=True,
            use_strict_math=False,
            prefetch_state=True,
            use_native_div=self.use_native_div,
        )
        stage.replay(
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            selected,
            seq_offsets,
            replay_u_pool,
            replay_k_pool,
            replay_decay_pool,
            checkpoint_stride,
            scale,
            lower,
            eps,
            start,
            end,
            carry0,
            carry1,
            first,
            16,
        )

    @kernel
    def pipeline(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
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
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 组织窗口内投影、卷积、递推和输出投影的执行顺序。
        if const_expr(self.window_rows == 512):
            self.multi_window(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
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
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        # 超过上一档容量后提升分块行数，实际写回仍以输入的有效行数为准。
        elif x.shape[0] <= 64:
            stage = S16SingleWindowStage(
                self.heads, self.hidden_size, 64, balanced_output=self.balanced_output
            )
            stage.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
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
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        elif x.shape[0] <= 128:
            stage = S16SingleWindowStage(
                self.heads, self.hidden_size, 128, balanced_output=self.balanced_output
            )
            stage.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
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
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        elif x.shape[0] <= 192:
            stage = S16SingleWindowStage(
                self.heads, self.hidden_size, 192, balanced_output=self.balanced_output
            )
            stage.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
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
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        elif x.shape[0] <= 256:
            stage = S16SingleWindowStage(
                self.heads, self.hidden_size, 256, balanced_output=self.balanced_output
            )
            stage.execute(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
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
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )
        else:
            # 超过单窗口容量时，按窗口依次推进投影、卷积和回放。
            self.multi_window(
                out,
                x,
                wqkv,
                wa,
                wb,
                wbeta,
                wz,
                wga,
                wgb,
                gamma,
                wo,
                wc,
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
                padded_x,
                raw,
                decay,
                beta,
                gate,
                convolved,
                gated,
                padded_out,
                conv_stride,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                uniform_length,
            )

    @jit
    def multi_window(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        wc,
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
        padded_x,
        raw,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 在相邻窗口间传递状态并安排输入输出搬运。
        windows = (x.shape[0] + (self.window_rows - 1)) // self.window_rows
        self.prepare_input(x, padded_x[0 : self.window_rows, None], 0)
        self.prepare_input(
            x, padded_x[self.window_rows : (2 * self.window_rows), None], 1
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        first_end = dtypes.int64(self.window_rows)
        if first_end > x.shape[0]:
            first_end = x.shape[0]
        projection_pipeline = H7168HeadStage(self.heads, self.window_rows)
        projection_pipeline.execute(
            padded_x[0 : self.window_rows, None],
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            wgb,
            raw[0 : self.window_rows, None],
            decay[0 : self.window_rows, None],
            beta[0 : self.window_rows, None],
            gate[0 : self.window_rows, None],
            convolved[0 : self.window_rows, None],
            conv,
            indices[0 : first_end // 16,],
            accepted[0 : first_end // 16,],
            cu,
            wc,
            conv_stride,
            0,
            first_end,
            0,
            16,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        # 两个槽交替服务相邻窗口，上一窗口的输出要在槽被复用前写回。
        for window in range(windows):
            bank = window % 2
            offset = bank * self.window_rows
            if window > 0 and window + 1 < windows:
                previous = (window - 1) % 2 * self.window_rows
                self.copy_output(
                    out,
                    padded_out[previous : previous + self.window_rows, None],
                    window - 1,
                )
                vec_sync_all()
                onchip_rewind(reset_sync_id=True)
            # AIV replays this window while AIC produces the next window.
            self.replay_window(
                gated[offset : offset + self.window_rows, None],
                convolved[offset : offset + self.window_rows, None],
                decay[offset : offset + self.window_rows, None],
                beta[offset : offset + self.window_rows, None],
                gate[offset : offset + self.window_rows, None],
                gamma,
                alog,
                bias,
                checkpoint,
                indices,
                cu,
                replay_u,
                replay_k,
                replay_decay,
                checkpoint_stride,
                u_stride,
                k_stride,
                decay_stride,
                record_s,
                scale,
                lower,
                eps,
                carry0,
                carry1,
                window,
                x.shape[0],
            )
            # 下一窗口还有有效输入时才安排投影，尾窗口可使用较小的行块。
            if window + 1 < windows:
                next_offset = (1 - bank) * self.window_rows
                if x.shape[0] - (window + 1) * self.window_rows <= 128:
                    projection = H7168ProjectionOnlyStage(self.heads, 128)
                    projection.project(
                        padded_x[next_offset : next_offset + 128, None],
                        wqkv,
                        wa,
                        wb,
                        wbeta,
                        wz,
                        wgb,
                        raw[next_offset : next_offset + 128, None],
                        decay[next_offset : next_offset + 128, None],
                        beta[next_offset : next_offset + 128, None],
                        gate[next_offset : next_offset + 128, None],
                    )
                else:
                    onchip_rewind(reset_sync_id=True)
                    projection = H7168ProjectionOnlyStage(self.heads, self.window_rows)
                    projection.project(
                        padded_x[next_offset : next_offset + self.window_rows, None],
                        wqkv,
                        wa,
                        wb,
                        wbeta,
                        wz,
                        wgb,
                        raw[next_offset : next_offset + self.window_rows, None],
                        decay[next_offset : next_offset + self.window_rows, None],
                        beta[next_offset : next_offset + self.window_rows, None],
                        gate[next_offset : next_offset + self.window_rows, None],
                    )
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            # 末轮不再生产新的投影阶段结果，转而完成上一窗口尚未执行的输出投影。
            if window + 1 == windows:
                previous = (window - 1) % 2 * self.window_rows
                output = H7168CubeProjectionStage(
                    self.window_rows,
                    input_columns=self.heads * HEAD_DIM,
                    output_columns=(
                        224 if self.balanced_output and self.window_rows <= 256 else 128
                    ),
                )
                output.project(
                    padded_out[previous : previous + self.window_rows, None],
                    gated[previous : previous + self.window_rows, None],
                    wo,
                )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            # AIV consumes the next window while AIC projects this output.
            # 用真实输入末端裁剪下一窗口的边界，卷积只消费落在区间内的行。
            if window + 1 < windows:
                next_start = (window + 1) * self.window_rows
                next_end = next_start + self.window_rows
                if next_end > x.shape[0]:
                    next_end = x.shape[0]
                next_offset = (1 - bank) * self.window_rows
                convolution = ConvWindowS16(precise_silu_div=True)
                convolution.convolve(
                    convolved[next_offset : next_offset + self.window_rows, None],
                    raw[next_offset : next_offset + self.window_rows, None],
                    conv,
                    indices[next_start // 16 : next_end // 16,],
                    accepted[next_start // 16 : next_end // 16,],
                    cu,
                    wc,
                    conv_stride,
                    next_start,
                    next_end,
                    next_start // 16,
                    16,
                )
                # 相隔两轮的窗口使用同一个输入槽，当前轮完成取数后才能覆盖。
                if window + 2 < windows:
                    self.prepare_input(
                        x,
                        padded_x[offset : offset + self.window_rows, None],
                        window + 2,
                    )
            if window + 1 == windows:
                previous = (window - 1) % 2 * self.window_rows
                self.copy_output(
                    out,
                    padded_out[previous : previous + self.window_rows, None],
                    window - 1,
                )
            # 常规轮次直接安排输出，倒数第二轮的输出在最后一轮补齐。
            if window + 2 < windows or window + 1 == windows:
                if x.shape[0] - window * self.window_rows <= 128:
                    output = H7168CubeProjectionStage(
                        128, input_columns=self.heads * HEAD_DIM
                    )
                    output.project(
                        padded_out[offset : offset + 128, None],
                        gated[offset : offset + 128, None],
                        wo,
                    )
                else:
                    onchip_rewind(reset_sync_id=True)
                    output = H7168CubeProjectionStage(
                        self.window_rows,
                        input_columns=self.heads * HEAD_DIM,
                        output_columns=(
                            224
                            if self.balanced_output and self.window_rows <= 256
                            else 128
                        ),
                    )
                    output.project(
                        padded_out[offset : offset + self.window_rows, None],
                        gated[offset : offset + self.window_rows, None],
                        wo,
                    )
            if window + 2 == windows:
                # Conv and KDA map the same head to the same AIV. Only local
                # completion is needed before the final window's recurrence.
                cube_sync_all()
                vec_sync_all()
            else:
                global_sync_all()
            onchip_rewind(reset_sync_id=True)
        last_offset = (windows - 1) % 2 * self.window_rows
        self.copy_output(
            out,
            padded_out[last_offset : last_offset + self.window_rows, None],
            windows - 1,
        )
        vec_sync_all()


class S16SingleWindowStage(S16PipelinedKernel):
    """Reuse the S6 stages without reading or copying an absent second window."""

    def __init__(self, heads, hidden_size, rows, balanced_output=False):
        # 固定单窗口处理的行数和除法模式。
        super().__init__(
            heads, hidden_size, True, False, balanced_output=balanced_output
        )
        self.single_rows = int(rows)
        self.use_native_div = False

    @jit
    def execute(
        self,
        out,
        x,
        wqkv,
        wa,
        wb,
        wbeta,
        wz,
        wga,
        wgb,
        gamma,
        wo,
        conv_weight,
        conv,
        checkpoint,
        indices,
        accepted,
        seq_offsets,
        alog,
        bias,
        replay_u,
        replay_k,
        replay_decay,
        padded_x,
        qkv_projection,
        decay,
        beta,
        gate,
        convolved,
        gated,
        padded_out,
        conv_stride,
        checkpoint_stride,
        u_stride,
        k_stride,
        decay_stride,
        record_s,
        scale,
        lower,
        eps,
        carry0,
        carry1,
        uniform_length,
    ):
        # 在单窗口内完成计算，无需预取下一窗口。
        self.prepare_input(x, padded_x, 0)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        projection_pipeline = H7168HeadStage(
            self.heads, self.single_rows, precise_div=True
        )
        projection_pipeline.execute(
            padded_x,
            wqkv,
            wa,
            wb,
            wbeta,
            wz,
            wgb,
            qkv_projection,
            decay,
            beta,
            gate,
            convolved,
            conv,
            indices,
            accepted,
            seq_offsets,
            conv_weight,
            conv_stride,
            0,
            x.shape[0],
            0,
            16,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.replay_window(
            gated,
            convolved,
            decay,
            beta,
            gate,
            gamma,
            alog,
            bias,
            checkpoint,
            indices,
            seq_offsets,
            replay_u,
            replay_k,
            replay_decay,
            checkpoint_stride,
            u_stride,
            k_stride,
            decay_stride,
            record_s,
            scale,
            lower,
            eps,
            carry0,
            carry1,
            0,
            x.shape[0],
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        output = H7168CubeProjectionStage(
            self.single_rows,
            input_columns=self.heads * HEAD_DIM,
            output_columns=(
                224 if self.balanced_output and self.single_rows >= 192 else 128
            ),
        )
        # 单窗口无需切换缓冲槽，递推完成后直接将各头结果投影回隐藏维。
        output.project(
            padded_out[0 : self.single_rows, None],
            gated[0 : self.single_rows, None],
            wo,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.copy_output(out, padded_out, 0)
        vec_sync_all()
