# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 公开入口、路径选型、内核编译与下发。"""

from __future__ import annotations

import math
import threading
from typing import NamedTuple

import cannbotdsl
import torch
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.aot import compile_cache, export

if __package__:
    from .mega_recurrent_kda_common import (
        BETA_TILE_WIDTH,
        CONV_KERNEL_SIZE,
        HEAD_DIM,
        H7168,
        H4096,
        MODEL_HEAD_COUNT,
        S4,
        S8,
        TP4_HEADS,
        TP4,
        TP8_HEADS,
        TP8,
        TP16_HEADS,
        TP16,
        mega_workspace_views,
        pack_conv_weights,
        physical_span,
        _S6_HEADS,
        _S6_TOKENS,
        H4096_TP4_HEADS,
        PROJ_TILE_M,
        PROJ_TILE_N,
        conv_weight_shape,
    )
    from .mega_recurrent_kda_validation import (
        InputValidation,
        KDAExecutionGuard,
        resolve_core_count,
    )
    from .mega_recurrent_kda_kernel import (
        H7168VariableLengthMegaKernel,
        MX_GROUP,
        TH_WINDOW_ROWS,
        TP16OptimizedKernel,
        TP4OptimizedKernel,
        TP8OptimizedKernel,
        VariableLengthMegaKernel,
        _MXFP8Kernel,
    )
    from .mega_recurrent_kda_kernel_s16 import S16PipelinedKernel
    from .mega_recurrent_kda_kernel_s6 import (
        S6ExactKernel,
        S6Head48Kernel,
        S6HeadFlowKernel,
        S6PipelinedKernel,
        _S6_CUBES,
        _S6_EXACT_PREFIX_HEADS,
        _S6_EXACT_ROW_ALIGNMENT,
    )
else:
    from mega_recurrent_kda_common import (
        BETA_TILE_WIDTH,
        CONV_KERNEL_SIZE,
        HEAD_DIM,
        H7168,
        H4096,
        MODEL_HEAD_COUNT,
        S4,
        S8,
        TP4_HEADS,
        TP4,
        TP8_HEADS,
        TP8,
        TP16_HEADS,
        TP16,
        mega_workspace_views,
        pack_conv_weights,
        physical_span,
        _S6_HEADS,
        _S6_TOKENS,
        H4096_TP4_HEADS,
        PROJ_TILE_M,
        PROJ_TILE_N,
        conv_weight_shape,
    )
    from mega_recurrent_kda_validation import (
        InputValidation,
        KDAExecutionGuard,
        resolve_core_count,
    )
    from mega_recurrent_kda_kernel import (
        H7168VariableLengthMegaKernel,
        MX_GROUP,
        TH_WINDOW_ROWS,
        TP16OptimizedKernel,
        TP4OptimizedKernel,
        TP8OptimizedKernel,
        VariableLengthMegaKernel,
        _MXFP8Kernel,
    )
    from mega_recurrent_kda_kernel_s16 import S16PipelinedKernel
    from mega_recurrent_kda_kernel_s6 import (
        S6ExactKernel,
        S6Head48Kernel,
        S6HeadFlowKernel,
        S6PipelinedKernel,
        _S6_CUBES,
        _S6_EXACT_PREFIX_HEADS,
        _S6_EXACT_ROW_ALIGNMENT,
    )


# 支持的分片头数。
SUPPORTED_HEAD_COUNTS = (TP16_HEADS, TP8_HEADS, TP4_HEADS)


# 固定长度融合路径支持的 AIC 核数。
OPTIMIZED_CORE_COUNTS = (8, 16, 24, 28, 32)

# 主投影按列宽分组，组内行数递增。值为原模板编号，成本相同时优先选小编号。
MAIN_TEMPLATES = {
    (32, 384): 0,
    (64, 384): 1,
    (128, 384): 2,
    (128, 256): 4,
    (256, 256): 5,
}

# 紧凑调度为每个模型批次预留的核数。
COMPACT_CORES_PER_BATCH = 24


class _S8Plan(NamedTuple):
    main_rows: int
    width: int
    weight_policy: int
    prefer_stream: int


class _S4Plan(NamedTuple):
    main_rows: int
    width: int
    weight_policy: int
    template: int


def _select_main_tile(rows, heads, cores):
    """TP4/TP8 非 32 核路径按主投影波次估算成本，同成本优先选原编号较小的模板。"""

    def rank(tile):
        # 先按估算成本排序，成本相同时使用原模板编号。
        tile_rows, tile_cols = tile
        groups = (rows + tile_rows - 1) // tile_rows
        jobs = groups * (4 * heads * HEAD_DIM // tile_cols)
        rounds = (jobs + cores - 1) // cores
        # N384 要求行分块完整，N256 支持尾行掩码。
        cost = (
            1 << 60
            if tile_cols == 384 and rows % tile_rows
            else rounds * (tile_rows + HEAD_DIM)
        )
        return cost, MAIN_TEMPLATES[tile]

    return min(MAIN_TEMPLATES, key=rank)


def _core32_main_tile(model_batch, rows):
    """TP4/TP8 的 32 核主投影，保留原有的对齐和尾块策略。"""
    if model_batch >= 8 and rows % 128 == 0:
        return 128, 384
    if rows <= 128 and rows & (rows - 1) == 0:
        return rows, 384
    # 非对齐行数向上取到 2 的幂，单块最多 256 行。
    return min(256, 1 << (rows - 1).bit_length()), 256


def _tp8_prefer_streamed_main(rows, heads, cores, normal_m, normal_n):
    """比较完整主投影波次的开销；此结果用于运行时选择，不作为编译缓存键。"""
    if cores != 32 or rows % 256:
        return 0
    normal_jobs = ((rows + normal_m - 1) // normal_m) * (
        4 * heads * HEAD_DIM // normal_n
    )
    delayed_jobs = rows // 128 * heads
    normal_work = ((normal_jobs + cores - 1) // cores) * normal_m * normal_n
    delayed_work = ((delayed_jobs + cores - 1) // cores) * 128 * 384
    return int(delayed_work < normal_work)


def _s8_plan(model_batch, tp, cores):
    """返回 S8 内核使用的分块、权重缓存策略和流式调度开关。"""
    rows = model_batch * tp * S8
    # TP16 先判断每个模型批次能否独占所需核心，再按任务覆盖率选择列宽。
    if tp == TP16:
        compact = cores >= 24 and COMPACT_CORES_PER_BATCH * model_batch <= cores
        width = 384 if not compact and model_batch * 32 >= cores * 3 else 128
        policy = 4 if cores == 32 and model_batch == 1 else 1
        return _S8Plan(128, width, policy, 0)

    heads = MODEL_HEAD_COUNT // tp
    # 32 核使用专用分块规则，其余配置比较各候选模板的预计轮数。
    if cores == 32:
        tile_rows, tile_cols = _core32_main_tile(model_batch, rows)
        policy = 4
    else:
        tile_rows, tile_cols = _select_main_tile(rows, heads, cores)
        policy = 0 if rows > tile_rows else 4
    prefer_stream = 0
    # 流式主投影仅在 TP8 上参与比较，保留前面选出的常规分块作为参照。
    if tp == TP8:
        prefer_stream = _tp8_prefer_streamed_main(
            rows, heads, cores, tile_rows, tile_cols
        )
    return _S8Plan(tile_rows, tile_cols, policy, prefer_stream)


def _s4_plan(model_batch, tp, cores):
    """TP4/TP8 共用默认分块，32 核的特殊批次使用各自的流水模板。"""
    rows = model_batch * tp * S4
    # 最大公约数同时整除总行数和 128，保证初始行块不需要尾行掩码。
    tile_rows = math.gcd(rows, 128)
    policy = 4 if rows <= 128 else 0
    if tp == TP16:
        return _S4Plan(tile_rows, 128 if rows <= 128 else 384, policy, 0)

    tile_cols = 384
    # 大批次且行数对齐到 256 时，用更高的行块换取较少的行组。
    if rows >= 512 and rows % 256 == 0:
        tile_rows, tile_cols = 256, 256
    template = 0
    # 32 核下少数批次有专用模板，最后覆盖通用分块结果。
    if cores == 32:
        if tp == TP4 and model_batch in (3, 4):
            template = 2
        elif tp == TP8:
            if model_batch <= 2:
                tile_rows, tile_cols, template = rows, 128, 1
            elif model_batch in (8, 16):
                tile_rows, tile_cols, template = 128, 384, 2
    return _S4Plan(tile_rows, tile_cols, policy, template)


def _fixed_plan(model_batch, tp, sequence, cores):
    """固定长度路径的下发参数顺序与各 TP 的 Kernel 入口一致。"""
    if tp not in (TP4, TP8, TP16):
        raise ValueError("requires TP4, TP8 or TP16")
    if not 1 <= model_batch <= 32 or cores not in OPTIMIZED_CORE_COUNTS:
        raise ValueError("requires model batch 1..32, AIC 8/16/24/28/32")
    if sequence == S8:
        return _s8_plan(model_batch, tp, cores)
    if sequence == S4:
        return _s4_plan(model_batch, tp, cores)
    raise ValueError("fixed schedule requires S4 or S8")


def _conv_weight_strides(heads):
    # 推导卷积权重在不同布局下的行步长。
    return (
        None,
        (heads * HEAD_DIM, HEAD_DIM, 3 * heads * HEAD_DIM, 1),
        (CONV_KERNEL_SIZE * HEAD_DIM, 0, HEAD_DIM, 1),
    )


def _optimized_specification(sequence, heads, tp, hidden_size=H7168, conv_stride=None):
    # 定义定长内核输入、状态池和工作区的形状及类型。
    batch_size = cannbotdsl.Dim("batch", min=tp, max=32 * tp, multiple_of=tp)
    rows = sequence * batch_size
    projection_width = heads * HEAD_DIM
    beta_width = ((heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH) * BETA_TILE_WIDTH
    checkpoint_span = cannbotdsl.Dim("checkpoint_span", min=1)
    conv_span = cannbotdsl.Dim("conv_span", min=1)
    replay_u_span = cannbotdsl.Dim("replay_u_span", min=1)
    replay_k_span = cannbotdsl.Dim("replay_k_span", min=1)
    replay_decay_span = cannbotdsl.Dim("replay_decay_span", min=1)
    bf16, fp32 = dtypes.bfloat16, dtypes.float32

    def nd(shape, dt=bf16):
        # 描述按ND布局传入的张量形状与类型。
        return TensorSpec(shape, dt)

    def nz(shape):
        # 描述按NZ布局传入的权重形状。
        return TensorSpec(shape, bf16, storage_format="nz")

    return (
        nd((rows, hidden_size)),
        *(nd((rows, projection_width)) for _ in range(5)),
        nd((rows, beta_width)),
        nd((rows, HEAD_DIM)),
        nd((HEAD_DIM, HEAD_DIM), fp32),
        nd((rows, hidden_size)),
        nz((3 * projection_width, hidden_size)),
        nz((HEAD_DIM, hidden_size)),
        nz((projection_width, HEAD_DIM)),
        nz((heads, hidden_size)),
        nz((projection_width, hidden_size)),
        nd((HEAD_DIM,), fp32),
        nz((hidden_size, projection_width)),
        nd((heads,), fp32),
        nd((heads, HEAD_DIM), fp32),
        nd((checkpoint_span,), fp32),
        nd((conv_span,)),
        nd((batch_size,), dtypes.int32),
        nd((batch_size,), dtypes.int32),
        TensorSpec((3, heads, CONV_KERNEL_SIZE, HEAD_DIM), bf16, stride=conv_stride),
        nd((replay_u_span,), fp32),
        nd((replay_k_span,), dtypes.float16),
        nd((replay_decay_span,), fp32),
        # checkpoint 和 Conv 步长、Conv 长度、U/K/decay 步长及记录长度 S。
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        # 缩放系数、门控下界和 RMSNorm epsilon。
        dtypes.float32,
        dtypes.float32,
        dtypes.float32,
        # 主投影行数、列宽、缓存策略、路径选择器和启动核数。
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
    )


def _compile_fixed(heads, sequence, hidden_size, layout):
    # 按头数、序列长度和权重布局编译定长内核。
    impl = implementation(heads)
    conv_stride = _conv_weight_strides(heads)[layout]
    run = impl.optimized_kernel(sequence, hidden_size).run
    spec = _optimized_specification(sequence, heads, impl.tp, hidden_size, conv_stride)
    return cannbotdsl.compile(run, *spec)


class _TPImplementation:
    """按 TP 保存头数和内核工厂。"""

    def __init__(self, heads, tp, optimized_kernel):
        # 由分片头数确定TP度数与对应的内核实现。
        self.heads = heads
        self.tp = tp
        self.optimized_kernel = optimized_kernel

    def _compile(self, sequence, hidden_size=H7168, conv_stride=None):
        # 获取当前TP分片对应的定长内核。
        layout = _conv_weight_strides(self.heads).index(conv_stride)
        return _compile_native(
            "fixed", self.heads, hidden_size, sequence=sequence, layout=layout
        )

    def execute_optimized(self, arguments, batch, sequence, cores):
        # 准备工作区和状态池视图，启动选定的定长内核。
        rows = batch * sequence
        hidden_size = arguments["hidden_states"].shape[-1]
        x = arguments["hidden_states"].view(rows, hidden_size)
        # 临时区在当前流分配和使用，图捕获时使用图的独立内存池。
        # beta 每头只有一个标量，工作区按列块宽度向上对齐。
        beta_width = (
            (self.heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH
        ) * BETA_TILE_WIDTH
        widths = (self.heads * HEAD_DIM,) * 5 + (beta_width, HEAD_DIM)
        workspace = torch.empty(
            rows * sum(widths), dtype=torch.bfloat16, device=x.device
        )
        views = mega_workspace_views(workspace, rows, widths)
        norm = torch.empty((HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=x.device)

        launch_args = _fixed_plan(batch // self.tp, self.tp, sequence, cores)
        # 输出沿用输入设备和类型，卷积权重另按实际步长选择编译规格。
        out = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=x.device)
        conv_weight = pack_conv_weights(arguments["conv1d_weight"], self.heads)
        conv_stride = None if conv_weight.is_contiguous() else conv_weight.stride()
        self._compile(sequence, hidden_size, conv_stride)(
            out,
            *views,
            norm,
            x,
            arguments["qkv_projection_weight"],
            arguments["decay_projection_a_weight"],
            arguments["decay_projection_b_weight"],
            arguments["beta_projection_weight"],
            arguments["output_gate_projection_weight"],
            arguments["output_norm_weight"],
            arguments["output_projection_weight"],
            arguments["A_log"],
            arguments["dt_bias"],
            physical_span(arguments["checkpoint_state"]),
            physical_span(arguments["conv_state"]),
            arguments["state_indices"],
            arguments["conv_num_accepted_tokens"],
            conv_weight,
            physical_span(arguments["replay_u"]),
            physical_span(arguments["replay_k"]),
            physical_span(arguments["replay_decay"]),
            arguments["checkpoint_state"].stride(0),
            arguments["conv_state"].stride(0),
            arguments["conv_state"].shape[1],
            arguments["replay_u"].stride(0),
            arguments["replay_k"].stride(0),
            arguments["replay_decay"].stride(0),
            arguments["replay_u"].shape[2],
            arguments["scale"],
            arguments["lower_bound"],
            arguments["rms_norm_eps"],
            *launch_args,
            cores,
        )
        return out.view(arguments["hidden_states"].shape), (views, norm, out)


def _make_implementation_lookup():
    # 建立各头数到TP实现的映射。
    instances = {}
    lock = threading.Lock()

    def implementation(heads):
        # 查询和构造共用一把锁，确保同一 TP 只初始化一次。
        with lock:
            impl = instances.get(heads)
            if impl is not None:
                return impl

            if heads == TP4_HEADS:
                impl = _TPImplementation(TP4_HEADS, TP4, TP4OptimizedKernel)
            elif heads == TP8_HEADS:
                impl = _TPImplementation(TP8_HEADS, TP8, TP8OptimizedKernel)
            elif heads == TP16_HEADS:
                # 按本地头数缓存构造好的实现，后续同一分片规格复用内核对象。
                impl = _TPImplementation(TP16_HEADS, TP16, TP16OptimizedKernel)
            else:
                raise ValueError(
                    f"Expected 24, 12 or 6 heads for TP4, TP8 or TP16, but got {heads}"
                )
            instances[heads] = impl
            return impl

    return implementation


# 运行时选择算子实现的查询入口。
implementation = _make_implementation_lookup()


# 窗口路径的调度选型、编译和下发。
# S6 精确分块、按头流水和专用调优路径的批量上限。
_S6_EXACT_LAST_BATCH = 3
_S6_HEAD_FLOW_LAST_BATCH = 42
_S6_TUNED_LAST_BATCH = 50
# 成对处理的最大行数、按头流水对齐粒度及双窗口容量。
_S6_EXACT_PAIRED_MAX_ROWS = 2 * _S6_EXACT_ROW_ALIGNMENT
_S6_HEAD_FLOW_ROW_ALIGNMENT = _S6_EXACT_ROW_ALIGNMENT
_S6_DOUBLE_WINDOW_ROWS = 4 * PROJ_TILE_M


class _S6PipelinePlan(NamedTuple):
    kernel: type
    workspace_rows: int
    tile_rows: int = 0
    tile_step: int = 0
    tokens: int = 0


def _s6_pipeline_plan(batch):
    # 根据批次选择S6窗口、工作区和分组参数。
    tokens = batch * _S6_TOKENS
    if _S6_HEAD_FLOW_LAST_BATCH < batch <= _S6_TUNED_LAST_BATCH:
        alignment = _S6_EXACT_ROW_ALIGNMENT
        rows = (tokens + alignment - 1) // alignment * alignment
        # S6 batches through 50 need at most 304 aligned rows. Head48 has
        # three input panels and a 256 KiB L0C for its FP32 N192 accumulator.
        if rows <= 3 * PROJ_TILE_M and rows * 192 * 4 <= 256 * 1024:
            return _S6PipelinePlan(
                S6Head48Kernel, _S6_DOUBLE_WINDOW_ROWS, tokens=tokens
            )
    if batch == 1:
        return _S6PipelinePlan(S6PipelinedKernel, PROJ_TILE_M, tokens=tokens)
    if batch <= _S6_EXACT_LAST_BATCH:
        tile_step = _S6_EXACT_ROW_ALIGNMENT
        kernel = S6ExactKernel
    elif batch <= _S6_HEAD_FLOW_LAST_BATCH:
        tile_step = _S6_HEAD_FLOW_ROW_ALIGNMENT
        kernel = S6HeadFlowKernel
    else:
        return _S6PipelinePlan(S6PipelinedKernel, _S6_DOUBLE_WINDOW_ROWS)

    tile_rows = (tokens + tile_step - 1) // tile_step * tile_step
    workspace_rows = PROJ_TILE_M if tile_rows <= PROJ_TILE_M else 2 * PROJ_TILE_M
    return _S6PipelinePlan(kernel, workspace_rows, tile_rows, tile_step, tokens=tokens)


def _s6_head_flow_local_tail_fits(physical_rows):
    # 估算尾块的片上空间需求并检查是否超出容量。
    fp32_bytes = 4
    bf16_bytes = 2
    l0c_capacity_bytes = 256 * 1024
    ub_capacity_bytes = 256 * 1024
    projection_columns = 2 * PROJ_TILE_N
    retained_handoff_bytes = physical_rows * PROJ_TILE_N * fp32_bytes
    # Head48OnchipConv uses two eight-request slots for history,
    # output and state, plus one shared four-row weight tile.
    requests_per_block = 8
    buffer_count = 2
    history_rows = 3
    state_rows = _S6_TOKENS + 2
    weight_rows = 4
    convolution = (
        (
            buffer_count * requests_per_block * (history_rows + _S6_TOKENS + state_rows)
            + weight_rows
        )
        * HEAD_DIM
        * bf16_bytes
    )
    return (
        physical_rows * projection_columns * fp32_bytes <= l0c_capacity_bytes
        and retained_handoff_bytes + convolution <= ub_capacity_bytes
    )


def _s6_can_use_direct_input(plan):
    # 判断S6计划能否直接读取输入而省去补齐搬运。
    if plan is None:
        return False
    if plan.kernel is S6HeadFlowKernel:
        return plan.tokens != 0 and plan.tokens == plan.tile_rows
    if plan.kernel is S6Head48Kernel:
        return plan.tokens % _S6_EXACT_ROW_ALIGNMENT == 0
    return False


def _compile_window(
    heads,
    hidden_size,
    uniform,
    cu_dtype,
    conv_rank,
    low_rank_gate=False,
    s6_batch=0,
    aux24=False,
):
    # 按序列布局和S6计划生成动态输入规格并编译。
    conv_shape = conv_weight_shape(heads, conv_rank)
    s6_plan = _s6_pipeline_plan(s6_batch) if s6_batch else None
    token_count = cannbotdsl.Dim("tokens", min=1)
    workspace_rows = cannbotdsl.Dim(
        "workspace_rows", min=PROJ_TILE_M, max=TH_WINDOW_ROWS, multiple_of=PROJ_TILE_M
    )
    batch_size = cannbotdsl.Dim("batch", min=1)
    if aux24:
        # 两个窗口共用 run 入口，需在调用契约中区分特化形状，避免 Native 符号重名。
        # 保留动态轴和设备侧 cu 检查，图回放时仍可改变各序列的实际长度。
        token_count = cannbotdsl.Dim("tokens", min=24, max=24)
        batch_size = cannbotdsl.Dim("batch", min=4, max=4)
    direct_input = _s6_can_use_direct_input(s6_plan)
    live_rows = 0
    if (
        s6_plan is not None
        and s6_plan.tile_rows
        and s6_plan.tokens != s6_plan.tile_rows
    ):
        live_rows = s6_plan.tokens
    if s6_plan is not None:
        # 由分块高度和步长反推可共用这一规格的 token 区间，区间边界按六行对齐。
        if s6_plan.tile_rows:
            rows, step = s6_plan.tile_rows, s6_plan.tile_step
            min_tokens = (max(0, rows - step) // _S6_TOKENS + 1) * _S6_TOKENS
            max_tokens = min(rows // _S6_TOKENS, _S6_HEAD_FLOW_LAST_BATCH) * _S6_TOKENS
            # 直接输入或只处理有效行时固定实际长度，补齐路径可在同一分块区间内复用动态规格。
            if direct_input or live_rows:
                token_count = s6_plan.tokens
            else:
                token_count = cannbotdsl.Dim(
                    "exact_tokens",
                    min=min_tokens,
                    max=max_tokens,
                    multiple_of=_S6_TOKENS,
                )
            workspace_rows = s6_plan.workspace_rows
        elif s6_plan.tokens:
            token_count, workspace_rows = s6_plan.tokens, s6_plan.workspace_rows
            if token_count == _S6_TOKENS:
                batch_size = 1
            elif s6_plan.kernel is S6Head48Kernel:
                batch_size = token_count // 6
        else:
            workspace_rows = cannbotdsl.Dim(
                "pipelined_workspace_rows",
                min=PROJ_TILE_M,
                max=s6_plan.workspace_rows,
                multiple_of=PROJ_TILE_M,
            )
    # 各状态池的物理跨度独立，允许相邻槽之间带填充。
    conv_span, checkpoint_span, replay_u_span, replay_k_span, replay_decay_span = (
        cannbotdsl.Dim(name, min=1) for name in ("cv", "cp", "us", "ks", "ds")
    )
    projection_width = heads * HEAD_DIM
    beta_width = (heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH * BETA_TILE_WIDTH

    def nd(shape, dt=dtypes.bfloat16):
        # 描述按ND布局传入的张量形状与类型。
        return TensorSpec(shape, dt)

    def nz(shape):
        # 描述按NZ布局传入的权重形状。
        return TensorSpec(shape, dtypes.bfloat16, storage_format="nz")

    fp32, i32, i64 = dtypes.float32, dtypes.int32, dtypes.int64
    specs = (
        nd((token_count, hidden_size)),
        nd((token_count, hidden_size)),
        nz((3 * projection_width, hidden_size)),
        nz((HEAD_DIM, hidden_size)),
        nz((projection_width, HEAD_DIM)),
        nz((heads, hidden_size)),
        nz((projection_width, HEAD_DIM if low_rank_gate else hidden_size)),
        nz((HEAD_DIM, hidden_size)),
        nz((projection_width, HEAD_DIM)),
        nd((HEAD_DIM,), fp32),
        nz((hidden_size, projection_width)),
        nd(conv_shape),
        nd((conv_span,)),
        nd((checkpoint_span,), fp32),
        nd((batch_size,), i32),
        nd((batch_size,), i32),
        nd((batch_size if uniform else batch_size + 1,), cu_dtype),
        nd((heads,), fp32),
        nd((heads, HEAD_DIM), fp32),
        nd((replay_u_span,), fp32),
        nd((replay_k_span,), dtypes.float16),
        nd((replay_decay_span,), fp32),
        nd((workspace_rows, hidden_size)),
        nd((workspace_rows, 3 * projection_width), fp32),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, beta_width)),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, 3 * projection_width)),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, hidden_size)),
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        fp32,
        fp32,
        fp32,
        nd((heads * HEAD_DIM, HEAD_DIM), fp32),
        nd((heads * HEAD_DIM, HEAD_DIM), fp32),
        i64,
        i64,
    )
    # 通用序列路径无需 S6 计划，专用路径则按计划选择内核及其行块参数。
    if s6_plan is None:
        program = VariableLengthMegaKernel(
            heads, hidden_size, uniform, low_rank_gate, aux24
        )
        return cannbotdsl.compile(program.run, *specs)
    kernel_args = (heads, hidden_size, uniform, low_rank_gate)
    if s6_plan.tile_rows:
        kernel_args = (*kernel_args, s6_plan.tile_rows)
        if s6_plan.kernel is S6HeadFlowKernel:
            batch = s6_plan.tokens // _S6_TOKENS
            tail_heads = _S6_HEADS - _S6_EXACT_PREFIX_HEADS
            use_exact_m32 = (
                s6_plan.tile_rows <= _S6_EXACT_PAIRED_MAX_ROWS
                and batch * tail_heads <= 2 * _S6_CUBES
            )
            local_tail = _s6_head_flow_local_tail_fits(s6_plan.tile_rows)
            kernel_args = (
                *kernel_args,
                direct_input,
                live_rows,
                local_tail,
                use_exact_m32,
            )
        elif s6_plan.kernel is S6ExactKernel:
            kernel_args = (
                *kernel_args,
                s6_plan.tile_rows <= _S6_EXACT_PAIRED_MAX_ROWS,
                live_rows,
            )
    elif s6_plan.kernel is S6Head48Kernel:
        token_alignment = _S6_EXACT_ROW_ALIGNMENT
        tokens = s6_plan.tokens
        aligned_rows = (
            (tokens + token_alignment - 1) // token_alignment * token_alignment
        )
        batch = tokens // _S6_TOKENS
        tail_heads = _S6_HEADS // 4
        tail_rotation = batch * tail_heads % _S6_HEADS
        live_rows = 0 if direct_input else tokens
        kernel_args = (
            *kernel_args,
            aligned_rows,
            tail_rotation,
            direct_input,
            live_rows,
        )
    program = s6_plan.kernel(*kernel_args)
    return cannbotdsl.compile(program._run_s6_pipeline, *specs)


def _window_inputs(arguments, indices, uniform_length):
    """定长请求用索引张量占位，TH 请求保留原始偏移类型和状态池顺序。"""
    offsets = indices if uniform_length else arguments["cu_seqlens"]
    offset_dtype = dtypes.int64 if offsets.dtype == torch.int64 else dtypes.int32
    states = tuple(
        arguments[name]
        for name in (
            "conv_state",
            "checkpoint_state",
            "replay_u",
            "replay_k",
            "replay_decay",
        )
    )
    return offsets, offset_dtype, arguments["conv1d_weight"], states


def _allocate_window_buffers(x, rows, heads):
    """按下发顺序分配八个窗口工作区和两个跨窗口状态缓冲。"""
    hidden_size = x.shape[-1]
    projection_width = heads * HEAD_DIM
    beta_width = (heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH * BETA_TILE_WIDTH

    def work(columns, dtype=torch.bfloat16):
        return torch.empty((rows, columns), dtype=dtype, device=x.device)

    # 前四项为输入、QKV 投影、衰减和 beta，后四项为门控、卷积、递推及输出投影。
    buffers = (
        work(hidden_size),
        work(3 * projection_width, torch.float32),
        work(projection_width),
        work(beta_width),
        work(projection_width),
        work(3 * projection_width),
        work(projection_width),
        work(hidden_size),
    )
    # 两份状态按窗口奇偶轮换，避免覆盖上一窗口仍在读取的状态。
    carry = tuple(
        torch.empty((projection_width, HEAD_DIM), dtype=torch.float32, device=x.device)
        for _ in range(2)
    )
    return buffers, carry


def _can_use_s16_pipeline(arguments, heads, cores):
    """S16 专用流水依赖完整门控、二维卷积权重和 32 核配置。"""
    hidden = arguments["hidden_states"]
    return (
        hidden.ndim == 3
        and hidden.shape[1] == 16
        and hidden.shape[-1] == 7168
        and heads in (24, 12, 6)
        and cores == 32
        and arguments["output_gate_projection_weight"] is not None
        and tuple(arguments["conv1d_weight"].shape) == (4, 3 * heads * HEAD_DIM)
    )


def _execute_unified_variable(arguments, heads, cores):
    # 准备序列边界、状态池和临时张量，启动变长路径。
    hidden = arguments["hidden_states"]
    if (
        hidden.ndim == 2
        and hidden.shape[-1] == 7168
        and heads in (6, 12, 24)
        and arguments["output_gate_projection_weight"] is not None
    ):
        # Retain the original arch35 recurrence accuracy for H7168 TH inputs.
        return execute_h7168(arguments, heads, cores)
    if _can_use_s16_pipeline(arguments, heads, cores):
        return execute_h7168(arguments, heads, cores)
    hidden_size = hidden.shape[-1]
    x = hidden.view(-1, hidden_size)
    low_rank_gate = arguments["output_gate_projection_weight"] is None
    indices = arguments["state_indices"]
    s6_batch = 0
    if (
        heads == _S6_HEADS
        and hidden_size == H4096
        and cores == _S6_CUBES
        and low_rank_gate
    ):
        s6_batch = min(indices.numel(), _S6_TUNED_LAST_BATCH + 1)
    s6_plan = _s6_pipeline_plan(s6_batch) if s6_batch else None
    # 优先使用计划已给出的工作区行数，未命中时再按窗口上限分配。
    if s6_plan is not None:
        rows = s6_plan.workspace_rows
    elif heads == _S6_HEADS:
        rows = PROJ_TILE_M
    else:
        rows = min(
            TH_WINDOW_ROWS, (x.shape[0] + PROJ_TILE_M - 1) // PROJ_TILE_M * PROJ_TILE_M
        )
    result = torch.empty_like(hidden)
    uniform_length = (
        _S6_TOKENS
        if heads == _S6_HEADS
        else (hidden.shape[1] if hidden.ndim == 3 else 0)
    )
    seq_offsets, cu_dtype, conv_weight, states = _window_inputs(
        arguments, indices, uniform_length
    )
    conv, checkpoint, replay_u_tensor, replay_k_tensor, replay_decay_tensor = states
    buffers, carry = _allocate_window_buffers(x, rows, heads)
    if low_rank_gate:
        gate_a = arguments["output_gate_a_projection_weight"]
        gate_b = arguments["output_gate_b_projection_weight"]
        gate = gate_b
    else:
        gate_a = arguments["decay_projection_a_weight"]
        gate_b = arguments["decay_projection_b_weight"]
        gate = arguments["output_gate_projection_weight"]
    # 特化形状必须与 _compile_window 的 Native 契约一致。
    aux24 = (
        hidden_size == H4096
        and heads == H4096_TP4_HEADS
        and low_rank_gate
        and cores == 28
        and x.shape[0] == 24
        and indices.numel() == 4
        and not uniform_length
    )
    handle = _compile_native(
        "window_aux24" if aux24 else "window",
        heads,
        hidden_size,
        bool(uniform_length),
        cu_dtype,
        conv_weight.ndim,
        low_rank_gate,
        s6_batch=s6_batch,
    )
    handle(
        result.view(x.shape),
        x,
        arguments["qkv_projection_weight"],
        arguments["decay_projection_a_weight"],
        arguments["decay_projection_b_weight"],
        arguments["beta_projection_weight"],
        gate,
        gate_a,
        gate_b,
        arguments["output_norm_weight"],
        arguments["output_projection_weight"],
        conv_weight,
        physical_span(conv),
        physical_span(checkpoint),
        indices,
        arguments["conv_num_accepted_tokens"],
        seq_offsets,
        arguments["A_log"],
        arguments["dt_bias"],
        physical_span(replay_u_tensor),
        physical_span(replay_k_tensor),
        physical_span(replay_decay_tensor),
        *buffers,
        conv.stride(0),
        checkpoint.stride(0),
        replay_u_tensor.stride(0),
        replay_k_tensor.stride(0),
        replay_decay_tensor.stride(0),
        replay_u_tensor.shape[2],
        arguments["scale"],
        arguments["lower_bound"],
        arguments["rms_norm_eps"],
        *carry,
        uniform_length,
        cores,
    )
    return result, (*buffers, *carry)


def _compile_h7168(
    heads,
    hidden_size,
    uniform,
    cu_dtype,
    conv_rank,
    low_rank_gate=False,
    pipelined=False,
    fast_s16=False,
    wide_s16=False,
    balanced_s16_output=False,
):
    # 生成H7168序列路径的编译规格并选择流水模板。
    token_count = cannbotdsl.Dim("tokens", min=1)
    workspace_rows = cannbotdsl.Dim(
        "workspace_rows", min=PROJ_TILE_M, max=TH_WINDOW_ROWS, multiple_of=PROJ_TILE_M
    )
    # 流水路径的工作区需容纳交替使用的窗口，通用路径按单窗口约束行数。
    if pipelined:
        workspace_rows = cannbotdsl.Dim(
            "pipelined_workspace_rows",
            min=PROJ_TILE_M,
            max=1024 if wide_s16 else 512,
            multiple_of=PROJ_TILE_M,
        )
    batch_size = cannbotdsl.Dim("batch", min=1)
    # 各状态池的物理跨度独立，允许相邻槽之间带填充。
    conv_span, checkpoint_span, replay_u_span, replay_k_span, replay_decay_span = (
        cannbotdsl.Dim(name, min=1) for name in ("cv", "cp", "us", "ks", "ds")
    )
    projection_width = heads * HEAD_DIM
    beta_width = ((heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH) * BETA_TILE_WIDTH

    def nd(shape, dt=dtypes.bfloat16):
        # 描述按ND布局传入的张量形状与类型。
        return TensorSpec(shape, dt)

    def nz(shape):
        # 描述按NZ布局传入的权重形状。
        return TensorSpec(shape, dtypes.bfloat16, storage_format="nz")

    fp32, i32, i64 = dtypes.float32, dtypes.int32, dtypes.int64
    specs = (
        nd((token_count, hidden_size)),
        nd((token_count, hidden_size)),
        nz((3 * projection_width, hidden_size)),
        nz((HEAD_DIM, hidden_size)),
        nz((projection_width, HEAD_DIM)),
        nz((heads, hidden_size)),
        nz((projection_width, HEAD_DIM if low_rank_gate else hidden_size)),
        nz((HEAD_DIM, hidden_size)),
        nz((projection_width, HEAD_DIM)),
        nd((HEAD_DIM,), fp32),
        nz((hidden_size, projection_width)),
        nd(conv_weight_shape(heads, conv_rank)),
        nd((conv_span,)),
        nd((checkpoint_span,), fp32),
        nd((batch_size,), i32),
        nd((batch_size,), i32),
        nd((batch_size if uniform else batch_size + 1,), cu_dtype),
        nd((heads,), fp32),
        nd((heads, HEAD_DIM), fp32),
        nd((replay_u_span,), fp32),
        nd((replay_k_span,), dtypes.float16),
        nd((replay_decay_span,), fp32),
        nd((workspace_rows, hidden_size)),
        nd((workspace_rows, 3 * projection_width), fp32),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, beta_width)),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, 3 * projection_width)),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, hidden_size)),
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        fp32,
        fp32,
        fp32,
        nd((heads * HEAD_DIM, HEAD_DIM), fp32),
        nd((heads * HEAD_DIM, HEAD_DIM), fp32),
        i64,
        i64,
    )
    # TH 全秩门控和定长 S16 流水的入口不同，先判断是否使用通用 H7168 序列实现。
    if (
        not pipelined
        and hidden_size == 7168
        and heads in (6, 12, 24)
        and not uniform
        and not low_rank_gate
    ):
        program = H7168VariableLengthMegaKernel(
            heads, hidden_size, uniform, low_rank_gate
        )
        return cannbotdsl.compile(program._run_h7168_th, *specs)
    if not (pipelined and fast_s16 and hidden_size == 7168 and not low_rank_gate):
        raise ValueError("H7168 S16 specialization requires its public dispatch guard")
    program = S16PipelinedKernel(
        heads,
        hidden_size,
        uniform,
        low_rank_gate,
        window_rows=512 if wide_s16 else 256,
        balanced_output=balanced_s16_output,
    )
    entry = program._run_balanced_s16 if balanced_s16_output else program._run_tail_s16
    return cannbotdsl.compile(entry, *specs)


def execute_h7168(arguments, heads, cores):
    # 准备H7168序列工作区和状态池并下发内核。
    hidden = arguments["hidden_states"]
    hidden_size = hidden.shape[-1]
    x = hidden.view(-1, hidden_size)
    # S16 专用流水同时依赖 BSH 布局、头数、核数、全秩门控与卷积权重形状。
    pipelined = _can_use_s16_pipeline(arguments, heads, cores)
    # 只有六头且能整分 512 行的长输入才使用宽窗口，避免额外尾块。
    wide_s16 = bool(
        pipelined
        and hidden_size == 7168
        and heads == 6
        and x.shape[0] >= 1024
        and x.shape[0] % 512 == 0
    )
    # 短尾块时宽输出投影的收尾开销已被隐藏，保留原分块以免影响与末轮递推的重叠。
    balanced_s16_output = bool(
        pipelined
        and hidden_size == 7168
        and (x.shape[0] <= 256 or x.shape[0] % (512 if wide_s16 else 256) == 0)
    )
    # 多窗口要为两个交替槽预留行数，单窗口只分配对齐后所需的空间。
    if pipelined:
        rows = (
            1024
            if wide_s16
            else (128 if x.shape[0] <= 128 else (256 if x.shape[0] <= 256 else 512))
        )
    else:
        rows = min(
            TH_WINDOW_ROWS,
            ((x.shape[0] + PROJ_TILE_M - 1) // PROJ_TILE_M) * PROJ_TILE_M,
        )
    result = torch.empty_like(hidden)
    uniform_length = hidden.shape[1] if hidden.ndim == 3 else 0
    indices = arguments["state_indices"]
    seq_offsets, cu_dtype, conv_weight, states = _window_inputs(
        arguments, indices, uniform_length
    )
    conv, checkpoint, replay_u_tensor, replay_k_tensor, replay_decay_tensor = states
    buffers, carry = _allocate_window_buffers(x, rows, heads)
    _compile_native(
        "h7168",
        heads,
        hidden_size,
        bool(uniform_length),
        cu_dtype,
        conv_weight.ndim,
        pipelined=pipelined,
        fast_s16=pipelined,
        wide_s16=wide_s16,
        balanced_s16_output=balanced_s16_output,
    )(
        result.view(x.shape),
        x,
        arguments["qkv_projection_weight"],
        arguments["decay_projection_a_weight"],
        arguments["decay_projection_b_weight"],
        arguments["beta_projection_weight"],
        arguments["output_gate_projection_weight"],
        arguments["decay_projection_a_weight"],
        arguments["decay_projection_b_weight"],
        arguments["output_norm_weight"],
        arguments["output_projection_weight"],
        conv_weight,
        physical_span(conv),
        physical_span(checkpoint),
        indices,
        arguments["conv_num_accepted_tokens"],
        seq_offsets,
        arguments["A_log"],
        arguments["dt_bias"],
        physical_span(replay_u_tensor),
        physical_span(replay_k_tensor),
        physical_span(replay_decay_tensor),
        *buffers,
        conv.stride(0),
        checkpoint.stride(0),
        replay_u_tensor.stride(0),
        replay_k_tensor.stride(0),
        replay_decay_tensor.stride(0),
        replay_u_tensor.shape[2],
        arguments["scale"],
        arguments["lower_bound"],
        arguments["rms_norm_eps"],
        *carry,
        uniform_length,
        cores,
    )
    return result, (*buffers, *carry)


# MXFP8 量化权重路径。
def _compile_mxfp8(heads, hidden_size, uniform, cu_dtype, conv_rank, low_rank_gate):
    # 按MXFP8输入形状和量化布局构造编译句柄。
    token_count = cannbotdsl.Dim("mx_tokens", min=1)
    workspace_rows = cannbotdsl.Dim(
        "mx_workspace_rows",
        min=PROJ_TILE_M,
        max=TH_WINDOW_ROWS,
        multiple_of=PROJ_TILE_M,
    )
    batch_size = cannbotdsl.Dim("mx_batch", min=1)
    # 各状态池的物理跨度独立，允许相邻槽之间带填充。
    conv_span, checkpoint_span, replay_u_span, replay_k_span, replay_decay_span = (
        cannbotdsl.Dim(name, min=1)
        for name in ("mx_cv", "mx_cp", "mx_us", "mx_ks", "mx_ds")
    )
    projection_width = heads * HEAD_DIM
    beta_width = ((heads + BETA_TILE_WIDTH - 1) // BETA_TILE_WIDTH) * BETA_TILE_WIDTH

    def nd(shape, dt=dtypes.bfloat16):
        # 描述按ND布局传入的张量形状与类型。
        return TensorSpec(shape, dt)

    def nz(shape):
        # 描述按NZ布局传入的权重形状。
        return TensorSpec(shape, dtypes.bfloat16, storage_format="nz")

    fp32, i32, i64 = dtypes.float32, dtypes.int32, dtypes.int64
    # QKV 权重以压缩字节传入，其余投影权重使用 NZ 布局。临时张量按窗口容量分配。
    specs = (
        nd((token_count, hidden_size)),
        nd((token_count, hidden_size)),
        nd((3 * projection_width, hidden_size), dtypes.uint8),
        nz((HEAD_DIM, hidden_size)),
        nz((projection_width, HEAD_DIM)),
        nz((heads, hidden_size)),
        nz((projection_width, HEAD_DIM if low_rank_gate else hidden_size)),
        nz((HEAD_DIM, hidden_size)),
        nz((projection_width, HEAD_DIM)),
        nd((HEAD_DIM,), fp32),
        nz((hidden_size, projection_width)),
        nd(conv_weight_shape(heads, conv_rank)),
        nd((conv_span,)),
        nd((checkpoint_span,), fp32),
        nd((batch_size,), i32),
        nd((batch_size,), i32),
        nd((batch_size if uniform else batch_size + 1,), cu_dtype),
        nd((heads,), fp32),
        nd((heads, HEAD_DIM), fp32),
        nd((replay_u_span,), fp32),
        nd((replay_k_span,), dtypes.float16),
        nd((replay_decay_span,), fp32),
        nd((workspace_rows, hidden_size)),
        nd((workspace_rows, 3 * projection_width), fp32),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, beta_width)),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, 3 * projection_width)),
        nd((workspace_rows, projection_width)),
        nd((workspace_rows, hidden_size)),
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        fp32,
        fp32,
        fp32,
        nd((heads * HEAD_DIM, HEAD_DIM), fp32),
        nd((heads * HEAD_DIM, HEAD_DIM), fp32),
        i64,
        i64,
    )
    # 每组 K 元素共用一个指数字节，缩放张量的行顺序与 QKV 权重一致。
    specs += (nd((3 * projection_width, hidden_size // MX_GROUP), dtypes.uint8),)
    return cannbotdsl.compile(
        _MXFP8Kernel(heads, hidden_size, uniform, low_rank_gate).run, *specs
    )


def execute_mxfp8(arguments, heads, cores):
    # 准备量化权重、工作区和状态视图并启动MXFP8内核。
    hidden = arguments["hidden_states"]
    hidden_size = hidden.shape[-1]
    x = hidden.view(-1, hidden_size)
    rows = (
        PROJ_TILE_M
        if heads == 64
        else min(
            TH_WINDOW_ROWS,
            ((x.shape[0] + PROJ_TILE_M - 1) // PROJ_TILE_M) * PROJ_TILE_M,
        )
    )
    projection_width = heads * HEAD_DIM
    result = torch.empty_like(hidden)
    uniform_length = 6 if heads == 64 else (hidden.shape[1] if hidden.ndim == 3 else 0)
    indices = arguments["state_indices"]
    seq_offsets, cu_dtype, conv_weight, states = _window_inputs(
        arguments, indices, uniform_length
    )
    conv, checkpoint, replay_u_tensor, replay_k_tensor, replay_decay_tensor = states
    buffers, carry = _allocate_window_buffers(x, rows, heads)
    # 下发参数顺序与编译规格一一对应，状态池视图和物理步长分开传入。
    _compile_native(
        "mxfp8",
        heads,
        hidden_size,
        bool(uniform_length),
        cu_dtype,
        conv_weight.ndim,
        arguments["output_gate_projection_weight"] is None,
    )(
        result.view(x.shape),
        x,
        arguments["qkv_projection_weight"].view(torch.uint8),
        arguments["decay_projection_a_weight"],
        arguments["decay_projection_b_weight"],
        arguments["beta_projection_weight"],
        arguments["output_gate_b_projection_weight"]
        if arguments["output_gate_projection_weight"] is None
        else arguments["output_gate_projection_weight"],
        arguments.get("output_gate_a_projection_weight")
        if arguments["output_gate_projection_weight"] is None
        else arguments["decay_projection_a_weight"],
        arguments.get("output_gate_b_projection_weight")
        if arguments["output_gate_projection_weight"] is None
        else arguments["decay_projection_b_weight"],
        arguments["output_norm_weight"],
        arguments["output_projection_weight"],
        conv_weight,
        physical_span(conv),
        physical_span(checkpoint),
        indices,
        arguments["conv_num_accepted_tokens"],
        seq_offsets,
        arguments["A_log"],
        arguments["dt_bias"],
        physical_span(replay_u_tensor),
        physical_span(replay_k_tensor),
        physical_span(replay_decay_tensor),
        *buffers,
        conv.stride(0),
        checkpoint.stride(0),
        replay_u_tensor.stride(0),
        replay_k_tensor.stride(0),
        replay_decay_tensor.stride(0),
        replay_u_tensor.shape[2],
        arguments["scale"],
        arguments["lower_bound"],
        arguments["rms_norm_eps"],
        *carry,
        uniform_length,
        cores,
        arguments["mx_scale"]
        .view(torch.uint8)
        .view(3 * projection_width, hidden_size // MX_GROUP),
    )
    return result, (*buffers, *carry)


# 算子统一校验、路径分发与 Native 导出。
def _execute_mega(arguments):
    # 校验输入并准备算子下发所需的运行参数。
    tensors = InputValidation.validate_inputs(arguments)
    writable = ("conv_state", "replay_u", "replay_k", "replay_decay")
    cores = InputValidation.real_boundary(tensors, writable)
    with KDAExecutionGuard.ordered(tensors, writable) as launch:
        prefix = InputValidation.validate_mega_values(arguments)
        heads = arguments["beta_projection_weight"].shape[0]
        # H4096 捕获时不回读 cu_seqlens。变长内核在每次回放时读取设备上的边界。
        lengths = None
        if prefix is not None:
            lengths = [end - start for start, end in zip(prefix, prefix[1:])]
            InputValidation.check_sequence_lengths(heads, lengths)
        return launch(_launch_mega, arguments, heads, lengths, cores)


def _launch_mega(arguments, heads, lengths, cores):
    # 根据输入布局、头数和可用核数选择执行路径。
    global _last_backend
    # 量化权重需要额外的缩放数据，先分流到 MXFP8 的专用下发入口。
    if arguments.get("mx_scale") is not None:
        _last_backend = "mxfp8_e4m3"
        return execute_mxfp8(arguments, heads, cores)[0]

    # 固定长度 S4/S8 模板按 H=7168 划分输出列。
    if heads == _S6_HEADS:
        _last_backend = "uniform_s6_n64"
        return _execute_unified_variable(arguments, heads, cores)[0]
    if arguments["output_gate_projection_weight"] is None:
        _last_backend = "variable_length_low_rank_gate"
        return _execute_unified_variable(arguments, heads, cores)[0]
    if arguments["hidden_states"].shape[-1] != H7168:
        _last_backend = "variable_length"
        return _execute_unified_variable(arguments, heads, cores)[0]

    batch = len(lengths)
    tp = MODEL_HEAD_COUNT // heads
    module = implementation(heads)
    # 此处的 batch 包含各 TP 分片。只有能整除分片数且所有序列同长，才可用定长模板。
    if (
        cores in OPTIMIZED_CORE_COUNTS
        and batch % tp == 0
        and 1 <= batch // tp <= 32
        and all(length == S8 for length in lengths)
    ):
        _last_backend = "optimized_s8"
        result, _ = module.execute_optimized(arguments, batch, S8, cores)
    elif (
        cores in OPTIMIZED_CORE_COUNTS
        and batch % tp == 0
        and 1 <= batch // tp <= 32
        and all(length == S4 for length in lengths)
    ):
        _last_backend = "optimized_s4"
        result, _ = module.execute_optimized(arguments, batch, S4, cores)
    else:
        _last_backend = "variable_length"
        result, _ = _execute_unified_variable(arguments, heads, cores)
    return result


@KDAExecutionGuard.on_device
def mega_recurrent_kda(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor,
    decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor,
    output_gate_projection_weight: torch.Tensor | None,
    output_norm_weight: torch.Tensor,
    output_projection_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    lower_bound: float,
    rms_norm_eps: float = 1e-5,
    cu_seqlens: torch.Tensor | None = None,
    output_gate_a_projection_weight: torch.Tensor | None = None,
    output_gate_b_projection_weight: torch.Tensor | None = None,
    mx_scale: torch.Tensor | None = None,
):
    """通过 PA 状态池和记录池回放 BSH/TH 序列。

    arch35 的 E4M3 QKV 使用独立 MXFP8 路径，mx_scale 为每32个K元素的
    E8M0指数字节；BF16 QKV要求mx_scale=None。

    arch35 的 H=4096 仅支持 TH，要求 0 < T < 1000000，并按窗口处理。
    H=4096 的 TP4 分片含 16 个本地头，使用 BF16 QKV 与低秩输出门控。

    output_gate_projection_weight 与 output_gate_a_projection_weight /
    output_gate_b_projection_weight 两种表示互斥。低秩 A/B 的逻辑形状分别为
    [D,H]、[N*D,D]，采用 FP32 累加并在两级之间舍入为 BF16。

    所有池均有 block_num 个块，并通过 state_indices[b] 寻址。
    仅第 0 轴允许非连续，各池独立使用自己的 stride(0)。
    replay 形状为 [block_num,N,S,D]；U、K、decay 分别为 FP32、FP16、FP32。
    当前 D=128。S 表示记录的 token 容量，必须覆盖每个请求的序列长度。
    块 0 是有效块，checkpoint_state 保持只读。
    返回 (out,conv_state,replay_u,replay_k,replay_decay)，后四项与同名输入互为别名。
    """
    out = _execute_mega(locals().copy())
    return out, conv_state, replay_u, replay_k, replay_decay


@compile_cache
def _compile_native(
    path,
    heads,
    hidden_size,
    uniform=False,
    cu_dtype=dtypes.int32,
    conv_rank=2,
    low_rank_gate=False,
    *,
    sequence=0,
    layout=0,
    s6_batch=0,
    pipelined=False,
    fast_s16=False,
    wide_s16=False,
    balanced_s16_output=False,
):
    """下发与导出共用同一个缓存入口。每次调用只编译一个 Native 规格。"""
    if path == "fixed":
        return _compile_fixed(heads, sequence, hidden_size, layout)
    if path in ("window", "window_aux24"):
        return _compile_window(
            heads,
            hidden_size,
            uniform,
            cu_dtype,
            conv_rank,
            low_rank_gate,
            s6_batch,
            path == "window_aux24",
        )
    if path == "h7168":
        return _compile_h7168(
            heads,
            hidden_size,
            uniform,
            cu_dtype,
            conv_rank,
            low_rank_gate,
            pipelined,
            fast_s16,
            wide_s16,
            balanced_s16_output,
        )
    if path == "mxfp8":
        return _compile_mxfp8(
            heads, hidden_size, uniform, cu_dtype, conv_rank, low_rank_gate
        )
    raise ValueError(f"Unknown Mega KDA compilation path: {path}")


def _h7168_specs():
    """全秩 S16 和 TH 使用独立的 Host 入口，宽窗口仅支持对齐输出。"""
    for heads in SUPPORTED_HEAD_COUNTS:
        for wide in (False, True) if heads == TP16_HEADS else (False,):
            for balanced in (True,) if wide else (False, True):
                yield dict(
                    path="h7168",
                    heads=heads,
                    hidden_size=H7168,
                    uniform=True,
                    pipelined=True,
                    fast_s16=True,
                    wide_s16=wide,
                    balanced_s16_output=balanced,
                )
    for heads in SUPPORTED_HEAD_COUNTS:
        for rank in (2, 3, 4):
            for dtype in (dtypes.int32, dtypes.int64):
                yield dict(
                    path="h7168",
                    heads=heads,
                    hidden_size=H7168,
                    cu_dtype=dtype,
                    conv_rank=rank,
                )


def _s6_specs():
    """每种卷积布局覆盖全秩、低秩专用批次、动态大批次和核数不足的回退路径。"""
    for rank in (2, 3, 4):
        config = dict(
            path="window",
            heads=_S6_HEADS,
            hidden_size=H4096,
            uniform=True,
            conv_rank=rank,
        )
        yield config
        # 最后一项覆盖超过调优上限的所有 batch。
        for batch in range(1, _S6_TUNED_LAST_BATCH + 2):
            yield dict(config, low_rank_gate=True, s6_batch=batch)
        yield dict(config, low_rank_gate=True)


def _mxfp8_specs():
    """量化路径按头数、隐藏维、序列布局、门控和卷积权重维度展开。"""
    for heads in (*SUPPORTED_HEAD_COUNTS, _S6_HEADS):
        for hidden in (H4096,) if heads == _S6_HEADS else (H4096, H7168):
            layouts = (
                (True,)
                if heads == _S6_HEADS
                else ((False, True) if hidden == H7168 else (False,))
            )
            for uniform in layouts:
                for dtype in (
                    (dtypes.int32,) if uniform else (dtypes.int32, dtypes.int64)
                ):
                    for low_rank in (False, True):
                        for rank in (2, 3, 4):
                            yield dict(
                                path="mxfp8",
                                heads=heads,
                                hidden_size=hidden,
                                uniform=uniform,
                                cu_dtype=dtype,
                                conv_rank=rank,
                                low_rank_gate=low_rank,
                            )


def _native_specs():
    """按原有导出顺序枚举规格，所有参数均可由 OpKit 跨进程回放。"""
    yield from _h7168_specs()
    yield from _s6_specs()
    for heads in SUPPORTED_HEAD_COUNTS:
        for sequence in (S8, S4):
            for layout in range(len(_conv_weight_strides(heads))):
                yield dict(
                    path="fixed",
                    heads=heads,
                    hidden_size=H7168,
                    sequence=sequence,
                    layout=layout,
                )
        for rank in (2, 3, 4):
            window = dict(path="window", heads=heads, conv_rank=rank)
            for low_rank in (False, True):
                yield dict(
                    window, hidden_size=H7168, uniform=True, low_rank_gate=low_rank
                )
                for dtype in (dtypes.int32, dtypes.int64):
                    yield dict(
                        window,
                        hidden_size=H4096,
                        cu_dtype=dtype,
                        low_rank_gate=low_rank,
                    )
            # H7168 全秩 TH 已由 _h7168_specs 覆盖。
            for dtype in (dtypes.int32, dtypes.int64):
                yield dict(
                    window, hidden_size=H7168, cu_dtype=dtype, low_rank_gate=True
                )
    yield from _mxfp8_specs()
    # 28 核的 24 行低秩窗口使用独立缓存键，两条路径均需覆盖全部卷积秩和索引类型。
    for path in ("window", "window_aux24"):
        for rank in (2, 3, 4):
            for dtype in (dtypes.int32, dtypes.int64):
                yield dict(
                    path=path,
                    heads=H4096_TP4_HEADS,
                    hidden_size=H4096,
                    cu_dtype=dtype,
                    conv_rank=rank,
                    low_rank_gate=True,
                )


@export("mega_recurrent_kda")
def export_mega_recurrent_kda():
    """保留单循环和单编译工厂调用，供 OpKit 识别并行 Prepare。"""
    for spec in _native_specs():
        _compile_native(**spec)
