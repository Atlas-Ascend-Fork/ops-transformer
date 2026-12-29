# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDN 反向的纯 Host 参数校验模块。

运行时与 Meta 共用公开接口约束。NPU 执行前另行检查调用方提供的 metadata 表头。
本模块不导入 DSL 或 NPU 运行库，ABI 常量由 metadata 生成器和设备计算共同使用。
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

import torch

CHUNK_SIZE = 64
SUPPORTED_HEAD_DIM = 128
MAX_AIC_CORES = 36
MAX_ACTIVE_AIC_CORES = 32
STAGED_FULL_VALUE_ROWS = SUPPORTED_HEAD_DIM
STAGED_SPLIT_VALUE_ROWS = 16
MAGIC = 0x4B444142
ABI_VERSION = 2
HEADER_MAGIC = 0
HEADER_ABI_VERSION = 1
HEADER_STATUS = 2
HEADER_BATCH = 3
HEADER_VALUE_HEADS = 4
HEADER_STORAGE_LENGTH = 5
HEADER_CHUNK_COUNT = 6
HEADER_FLAGS = 7
HEADER_QUERY_HEADS = 8
HEADER_CORE_NUM = 9
HEADER_CHUNK_WORK = 10
HEADER_HAS_MASKED = 11
HEADER_STATE_PARTS = 12
HEADER_PERSIST_BALANCED = 13
HEADER_LENGTHS_HASH = 14
HEADER_LENGTHS_HASH2 = 15
HEADER_PLAN_SUMMARIES = 16
HEADER_GRADIENT_SLOTS = 28
HEADER_CAPACITY = 29
HEADER_CORE_CAPACITY = 30
HEADER_WORDS = 32
PLAN_PERSISTENT = 0
PLAN_CHUNK = 1
PLAN_STATE = 2
PLAN_COUNT = 3
PLAN_SUMMARY_WORDS = 4
PLAN_ACTIVE_CORES = 0
PLAN_UNITS = 1
PLAN_TOTAL_WEIGHT = 2
PLAN_MAX_LOAD = 3
CORE_WORDS = 16
CORE_BEGIN_B = 0
CORE_BEGIN_N = 1
CORE_BEGIN_S = 2
CORE_BEGIN_P = 3
CORE_END_B = 4
CORE_END_N = 5
CORE_END_S = 6
CORE_END_P = 7
CORE_TOKEN_START = 8
CORE_CHUNK_PREFIX = 9
CORE_VALID_CHUNK_PREFIX = 10
CORE_WORK_BEGIN = 11
CORE_WORK_END = 12
CORE_EST_WEIGHT = 13
CORE_ACTIVE = 14
CORE_RESERVED = 15
METADATA_WORDS = HEADER_WORDS + PLAN_COUNT * MAX_AIC_CORES * CORE_WORDS
# ABI v1 任务表偏移常量，仅保留供旧单测导入；ABI v2 使用定长分核计划，不再写入任务表。
TASK_SEQUENCE = 0
TASK_COMPACT_TOKEN_START = 1
TASK_FIRST_CHUNK = 2
TASK_CHUNKS = 3
TASK_LENGTH = 4
TASK_VALUE_HEAD = 5
TASK_FLAT_CHUNK_START = 6
TASK_WORDS = 7
STATUS_OK = 0
STATUS_BAD_CU_START = 1
STATUS_BAD_LENGTH = 2
STATUS_BAD_PADDED_LENGTH = 3
STATUS_BAD_PACKED_END = 4
STATUS_BAD_METADATA_CAPACITY = 5
INT32_MAX = (1 << 31) - 1


def metadata_capacity(batch: int, value_heads: int) -> int:
    """定长 INT32 metadata 容量（1760 words），与 batch / heads 无关。"""
    if (
        isinstance(batch, bool)
        or not isinstance(batch, int)
        or not 1 <= batch <= INT32_MAX
    ):
        raise ValueError(
            f"Parameter batch must be a positive int32 integer, got {batch}"
        )
    if (
        isinstance(value_heads, bool)
        or not isinstance(value_heads, int)
        or not 1 <= value_heads <= INT32_MAX
    ):
        raise ValueError(
            f"Parameter value_heads must be a positive int32 integer, got {value_heads}"
        )
    return METADATA_WORDS


RECOMPUTABLE_CACHES = ("Aqk", "chunk_states", "w", "u", "v_new", "g_cumsum")
BF16_CACHES = ("Akk", "Aqk", "chunk_states", "w", "u", "v_new")
FP32_INPUTS = (
    "g_cumsum",
    "q_rstd",
    "k_rstd",
    "beta_sigmoid",
    "A_log",
    "dt_bias",
)


def _require(condition, message, is_meta=False):
    # 形状等详细信息只在报错时拼接，避免将符号维度转为具体值。
    if is_meta:
        torch._check(condition, message if callable(message) else lambda: message)
    elif not condition:
        raise ValueError(message() if callable(message) else message)


def _shape(tensor, expected, name, is_meta=False, layout=None):
    # Eager 的具体形状可整体比较。符号形状仍逐维交给 torch._check。
    if not is_meta and tensor.shape == expected:
        return

    def mismatch():
        context = f" for {layout}" if layout else ""
        message = f"Input {name} must have shape {expected}{context}, got {tuple(tensor.shape)}"
        if tensor.ndim != len(expected):
            return f"{message} (expected rank {len(expected)}, got {tensor.ndim})"
        return message

    _require(tensor.ndim == len(expected), mismatch, is_meta)
    for actual, wanted in zip(tensor.shape, expected):
        _require(actual == wanted, mismatch, is_meta)


def _check_tensor(name, tensor, is_meta):
    if not is_meta and isinstance(tensor, torch.Tensor):
        return
    _require(tensor is not None, f"Input {name} is required", is_meta)
    _require(
        isinstance(tensor, torch.Tensor),
        f"Input {name} must be a Tensor, got {type(tensor).__name__}",
        is_meta,
    )


def _check_int32_vector(name, tensor, is_meta):
    _require(
        tensor.dtype == torch.int32,
        f"Input {name} must be int32, got {tensor.dtype}",
        is_meta,
    )
    _require(
        tensor.ndim == 1, f"Input {name} must have rank 1, got {tensor.ndim}", is_meta
    )
    _require(
        tensor.is_contiguous(),
        lambda: f"Input {name} must be contiguous, got stride {tensor.stride()}",
        is_meta,
    )


def validate_parameter_policy(
    caches,
    A_log,
    dt_bias,
    disable_recompute,
    use_gate_in_kernel,
    use_qk_l2norm_in_kernel,
):
    """在读取任何张量属性之前拒绝当前模式下禁止传入的参数。"""
    # 开启重算时  不允许传入那些会被重新计算的缓存
    if not disable_recompute:
        supplied = [name for name in RECOMPUTABLE_CACHES if caches[name] is not None]
        if supplied:
            raise ValueError(
                "Recompute mode (disable_recompute=False) does not accept "
                "these parameters; omit: " + ", ".join(supplied)
            )
    # 外部提供激活后的 gate 时，禁止再传 A_log 或 dt_bias。
    if not use_gate_in_kernel:
        supplied = [
            name
            for name, value in (("A_log", A_log), ("dt_bias", dt_bias))
            if value is not None
        ]
        if supplied:
            raise ValueError(
                "When use_gate_in_kernel=False, omit " + ", ".join(supplied)
            )

    # 逆范数只供归一化反向使用；关闭融合时先拒绝传参，不访问其张量属性。
    if not use_qk_l2norm_in_kernel:
        supplied = [name for name in ("q_rstd", "k_rstd") if caches[name] is not None]
        if supplied:
            raise ValueError(
                "When use_qk_l2norm_in_kernel=False, omit " + ", ".join(supplied)
            )


class BackwardShape(NamedTuple):
    batch: int
    value_heads: int
    qk_heads: int
    storage_length: int


def validate_scale(scale):
    if scale is None:
        return SUPPORTED_HEAD_DIM**-0.5
    try:
        scale = float(scale)
    except (TypeError, ValueError, OverflowError) as error:
        value = repr(scale) if isinstance(scale, (str, float)) else type(scale).__name__
        raise ValueError(
            f"Scale must convert to a finite number, got {value}"
        ) from error
    if not math.isfinite(scale):
        raise ValueError(f"Scale must be finite, got {scale}")
    return scale


def validate_scalar_gate_cache(cache, prefix, is_meta=False):
    """每个 token、每个 V 头一个标量，也兼容末维为 1 或 128 的缓存。"""
    rank = len(prefix)
    _require(
        cache.ndim in (rank, rank + 1),
        f"Input g_cumsum must have rank {rank} or {rank + 1}, got {cache.ndim}",
        is_meta,
    )
    for actual, wanted in zip(cache.shape, prefix):
        _require(
            actual == wanted,
            lambda: f"Input g_cumsum must start with shape {prefix}, got {tuple(cache.shape)}",
            is_meta,
        )
    if cache.ndim == rank + 1:
        width = cache.shape[-1]
        _require(
            (width == 1) | (width == SUPPORTED_HEAD_DIM),
            lambda: f"Input g_cumsum last dimension must be 1 or {SUPPORTED_HEAD_DIM}, got {width}",
            is_meta,
        )


def _validate_fixed_metadata_size(metadata, is_meta=False):
    """ABI v2 使用定长分核计划，metadata 长度恒等于 METADATA_WORDS。"""
    _require(
        metadata.numel() == METADATA_WORDS,
        lambda: f"Input metadata must have {METADATA_WORDS} words for ABI v{ABI_VERSION}, got {metadata.numel()}",
        is_meta,
    )


def _check_layout(layout, is_meta):
    _require(
        isinstance(layout, str),
        f"Layout must be a string, got {type(layout).__name__}",
        is_meta,
    )
    _require(
        layout in ("TND", "BSND", "BNSD"),
        f"Layout must be TND, BNSD, or BSND, got {layout!r}",
        is_meta,
    )


# 只保存最近一次通过校验的具体规格，不保留张量、地址或 metadata 的内容。
_last_backward_spec = None


def _backward_spec(tensors, layout, flags):
    if type(layout) is not str:
        return None
    specs = []
    for t in tensors:
        if t is None:
            specs.append(None)
        elif type(t) is torch.Tensor and t.layout == torch.strided:
            specs.append((t.shape, t.dtype, t.device, t.stride()))
        else:
            return None
    return layout, flags, tuple(specs)


def validate_public_backward_inputs(
    q,
    k,
    v,
    g,
    beta,
    do,
    *,
    Akk,
    metadata,
    Aqk=None,
    initial_state=None,
    dht=None,
    chunk_states=None,
    w=None,
    u=None,
    v_new=None,
    g_cumsum=None,
    q_rstd=None,
    k_rstd=None,
    beta_sigmoid=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    scale=None,
    layout="TND",
    disable_recompute=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    _is_meta=False,
):
    """统一校验真实执行与 Meta 符号推导的公开输入约束。

    仅检查张量属性；不分配或复制数据，不回读 metadata，不操作流或同步设备。
    Dk 和 Dv 固定为 128，返回已校验的批次、头数、存储长度和实际使用的 scale。
    """
    if cu_seqlens_cpu is not None:
        raise ValueError("Parameter cu_seqlens_cpu must be None")
    for name, value in (
        ("use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel),
        ("use_gate_in_kernel", use_gate_in_kernel),
        ("use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel),
        ("allow_neg_eigval", allow_neg_eigval),
        ("disable_recompute", disable_recompute),
    ):
        if not isinstance(value, bool):
            raise ValueError(
                f"Parameter {name} must be bool, got {type(value).__name__}"
            )
    optional = dict(
        Akk=Akk,
        Aqk=Aqk,
        metadata=metadata,
        initial_state=initial_state,
        dht=dht,
        chunk_states=chunk_states,
        w=w,
        u=u,
        v_new=v_new,
        g_cumsum=g_cumsum,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        beta_sigmoid=beta_sigmoid,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
    )
    # 先检查重算及融合开关的传参策略，再读取张量规格。
    validate_parameter_policy(
        optional,
        A_log,
        dt_bias,
        disable_recompute,
        use_gate_in_kernel,
        use_qk_l2norm_in_kernel,
    )

    # 先执行禁传策略。具体规格相同时仅复用形状判定，scale、任务表和原生绑定仍逐次检查。
    global _last_backward_spec
    spec = None
    if not _is_meta:
        spec = _backward_spec(
            (q, k, v, g, beta, do, *optional.values()),
            layout,
            (
                disable_recompute,
                use_qk_l2norm_in_kernel,
                use_gate_in_kernel,
                use_beta_sigmoid_in_kernel,
                allow_neg_eigval,
            ),
        )
        cached = _last_backward_spec
        if spec is not None and cached is not None and spec == cached[0]:
            return cached[1], validate_scale(scale)

    def check(condition, message):
        _require(condition, message, _is_meta)

    def shape(name, tensor, expected, layout=None):
        _shape(tensor, expected, name, _is_meta, layout)

    _check_layout(layout, _is_meta)
    check(
        not use_gate_in_kernel or A_log is not None,
        "A_log is required when use_gate_in_kernel=True",
    )
    check(
        metadata is not None,
        "Input metadata is required. Call flash_gdn_grad_metadata first.",
    )
    required = dict(q=q, k=k, v=v, g=g, beta=beta, do=do)
    for name, tensor in required.items():
        _check_tensor(name, tensor, _is_meta)
    rank = 3 if layout == "TND" else 4

    def check_main_shape(name, tensor, dim):
        check(
            tensor.ndim == rank,
            f"Input {name} must have rank {rank} for {layout}, got {tensor.ndim}",
        )
        width = tensor.shape[-1]
        check(
            width == SUPPORTED_HEAD_DIM,
            lambda: f"Input {name} {dim} must be {SUPPORTED_HEAD_DIM}, got {width}",
        )

    check_main_shape("q", q, "Dk")
    check_main_shape("k", k, "Dk")
    check_main_shape("v", v, "Dv")
    head_axis = 2 if layout == "BSND" else 1
    length_axis = 0 if layout == "TND" else 1 if layout == "BSND" else 2
    hq, hv = q.shape[head_axis], v.shape[head_axis]
    check(hq >= 1, lambda: f"Q/K must have at least one head, got q={hq}")
    check(hv >= 1, lambda: f"V must have at least one head, got v={hv}")
    # D 已逐个检查。其余各轴必须一致，列出两侧的值，避免将 q 的问题归给 k。
    for axis, label in enumerate(layout[:-1]):
        check(
            q.shape[axis] == k.shape[axis],
            lambda axis=axis, label=label: (
                f"Q/K dimension {label} must match for {layout}, got q={q.shape[axis]}, k={k.shape[axis]}"
            ),
        )
    check(
        hv % hq == 0,
        lambda: f"Value heads must be divisible by QK heads, got v={hv}, q/k={hq}",
    )
    check(
        q.shape[length_axis] == v.shape[length_axis],
        lambda: (
            f"Q/K and V sequence dimensions must match, got Q/K={q.shape[length_axis]}, V={v.shape[length_axis]}"
        ),
    )
    if layout != "TND":
        check(
            q.shape[0] == v.shape[0],
            lambda: f"Q/K and V batch sizes must match, got Q/K={q.shape[0]}, V={v.shape[0]}",
        )
    # do 对应前向 out；padded 输出固定为 BSND，不跟随 v 的 BNSD 布局。
    output_shape = (
        tuple(v.shape)
        if layout == "TND"
        else (v.shape[0], v.shape[length_axis], hv, SUPPORTED_HEAD_DIM)
    )
    output_layout = "TND" if layout == "TND" else "BSND"
    shape("do", do, output_shape, output_layout)
    # 标量 gate/beta 始终为 token 在前，与 Q/K/V 的 padded 布局无关。
    scalar_shape = (
        (v.shape[0], hv) if layout == "TND" else (v.shape[0], v.shape[length_axis], hv)
    )
    shape("g", g, scalar_shape, layout)
    shape("beta", beta, scalar_shape, layout)
    check(
        q.device.type == "npu" or (_is_meta and q.device.type == "meta"),
        f"Input q must be on NPU, got {q.device}",
    )

    device = q.device

    def check_device(name, tensor):
        if not _is_meta and tensor.device == device:
            return
        check(
            tensor.device == device,
            lambda: f"Input {name} must be on {q.device}, got {tensor.device}",
        )

    for name, tensor in required.items():
        check_device(name, tensor)
    for name, tensor in (("q", q), ("k", k), ("v", v), ("do", do)):
        check(
            tensor.dtype == torch.bfloat16,
            lambda: f"Input {name} must be BF16, got {tensor.dtype}",
        )
    # 融合开启时接收原始 gate，BF16 由设备计算提升至 FP32；关闭时只接收 FP32 有效值。
    gate_dtypes = (
        (torch.bfloat16, torch.float32) if use_gate_in_kernel else (torch.float32,)
    )
    if g.dtype not in gate_dtypes:
        expected = " or ".join(str(dtype) for dtype in gate_dtypes)
        raise ValueError(
            f"Input g must have dtype {expected} for use_gate_in_kernel={use_gate_in_kernel}, got {g.dtype}"
        )
    beta_dtypes = (
        (torch.bfloat16, torch.float32)
        if use_beta_sigmoid_in_kernel
        else (torch.float32,)
    )
    if beta.dtype not in beta_dtypes:
        expected = " or ".join(str(dtype) for dtype in beta_dtypes)
        raise ValueError(
            f"Input beta must have dtype {expected} for "
            f"use_beta_sigmoid_in_kernel={use_beta_sigmoid_in_kernel}, got {beta.dtype}"
        )
    check(Akk is not None, "Akk is required")
    for name, tensor in optional.items():
        if tensor is None:
            continue
        _check_tensor(name, tensor, _is_meta)
        check_device(name, tensor)
        if name in ("initial_state", "dht"):
            check(
                tensor.dtype in (torch.bfloat16, torch.float32),
                lambda: f"Input {name} must be BF16 or FP32, got {tensor.dtype}",
            )
        if name in FP32_INPUTS:
            check(
                tensor.dtype == torch.float32,
                lambda: f"Input {name} must be FP32, got {tensor.dtype}",
            )
        if name in BF16_CACHES:
            check(
                tensor.dtype == torch.bfloat16,
                lambda: f"Input {name} must be BF16, got {tensor.dtype}",
            )
        if name in ("metadata", "cu_seqlens", "seqused"):
            _check_int32_vector(name, tensor, _is_meta)
    if initial_state is not None and dht is not None:
        check(
            dht.dtype == initial_state.dtype,
            f"Inputs dht and initial_state must have the same dtype, "
            f"got dht={dht.dtype}, initial_state={initial_state.dtype}",
        )
    check(
        cu_seqlens is None or seqused is None,
        "Inputs cu_seqlens and seqused are mutually exclusive",
    )
    if cu_seqlens is not None:
        check(
            layout == "TND",
            "Input cu_seqlens is only supported for TND; BNSD/BSND use seqused",
        )
        check(
            cu_seqlens.numel() >= 2,
            f"Input cu_seqlens must contain at least two boundaries, got {cu_seqlens.numel()}",
        )
    if seqused is not None:
        check(
            layout != "TND",
            "Input seqused is only supported for BNSD/BSND; TND uses cu_seqlens",
        )
    _validate_fixed_metadata_size(metadata, _is_meta)
    chunks = (q.shape[length_axis] + CHUNK_SIZE - 1) // CHUNK_SIZE
    if layout != "TND":
        batch = q.shape[0]
    elif initial_state is not None:
        batch = initial_state.shape[0]
    elif dht is not None:
        batch = dht.shape[0]
    elif cu_seqlens is not None:
        batch = cu_seqlens.numel() - 1
    elif chunk_states is not None:
        batch = chunk_states.shape[0] - chunks
        check(
            batch >= 1,
            lambda: f"Input chunk_states first dimension must exceed chunk count {chunks}, got {chunk_states.shape[0]}",
        )
    else:
        batch = 1
    if layout == "TND" and cu_seqlens is not None:
        shape("cu_seqlens", cu_seqlens, (batch + 1,))
    if seqused is not None:
        shape("seqused", seqused, (batch,))
    chunk_prefix = (chunks + batch, hv) if layout == "TND" else (batch, chunks, hv)
    matrix_shape = (
        (hv, q.shape[length_axis], CHUNK_SIZE)
        if layout == "TND"
        else (batch, hv, q.shape[length_axis], CHUNK_SIZE)
    )
    state_dims = (SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)
    for name, tensor, expected in (
        ("Akk", Akk, matrix_shape),
        ("Aqk", Aqk, matrix_shape),
        ("chunk_states", chunk_states, chunk_prefix + state_dims),
        ("initial_state", initial_state, (batch, hv, *state_dims)),
        ("dht", dht, (batch, hv, *state_dims)),
    ):
        if tensor is not None:
            shape(name, tensor, expected)
    token_prefix = matrix_shape[:-1]
    token_shape = (*token_prefix, SUPPORTED_HEAD_DIM)
    for name, tensor in (("w", w), ("u", u), ("v_new", v_new)):
        if tensor is not None:
            shape(name, tensor, token_shape)
    if g_cumsum is not None:
        validate_scalar_gate_cache(g_cumsum, token_prefix, _is_meta)
    norm_shape = (
        (hq, q.shape[0]) if layout == "TND" else (batch, hq, q.shape[length_axis])
    )
    if use_qk_l2norm_in_kernel:
        norms = (("q_rstd", q_rstd), ("k_rstd", k_rstd))
        missing = [name for name, tensor in norms if tensor is None]
        check(
            not missing,
            "Missing inputs for use_qk_l2norm_in_kernel=True: " + ", ".join(missing),
        )
        for name, tensor in norms:
            shape(name, tensor, norm_shape)
    if beta_sigmoid is not None:
        shape("beta_sigmoid", beta_sigmoid, token_prefix)
    check(
        not use_beta_sigmoid_in_kernel or beta_sigmoid is not None,
        "Input beta_sigmoid is required when use_beta_sigmoid_in_kernel=True",
    )
    for name, tensor in (("A_log", A_log), ("dt_bias", dt_bias)):
        if tensor is not None:
            shape(name, tensor, (hv,))
    check(dt_bias is None or A_log is not None, "Input dt_bias requires A_log")
    check(
        not allow_neg_eigval or use_beta_sigmoid_in_kernel,
        "Enabling allow_neg_eigval requires use_beta_sigmoid_in_kernel=True",
    )
    if disable_recompute:
        missing = [name for name in RECOMPUTABLE_CACHES if optional[name] is None]
        check(
            not missing,
            "Backward requires all saved forward caches; missing: "
            + ", ".join(missing),
        )
    result = BackwardShape(batch, hv, hq, q.shape[length_axis]), validate_scale(scale)
    if spec is not None:
        _last_backward_spec = spec, result[0]
    return result


def validate_metadata_inputs(
    cu_seqlens,
    seqused,
    batch_size,
    n_heads_qk,
    n_heads_v,
    seqlens,
    headdim_qk,
    headdim_v,
    layout,
    _is_meta=False,
):
    """分配 metadata 前，检查显式维度、属性及序列长度张量。"""

    def check(condition, message):
        _require(condition, message, _is_meta)

    def check_integer(name, value):
        check(
            not isinstance(value, bool) and isinstance(value, (int, torch.SymInt)),
            f"Parameter {name} must be an integer, got {type(value).__name__}",
        )

    def check_dimension(name, value, minimum=1):
        check_integer(name, value)
        check(
            value >= minimum,
            lambda: f"Parameter {name} must be at least {minimum}, got {value}",
        )
        check(
            value <= INT32_MAX,
            lambda: f"Parameter {name} must not exceed {INT32_MAX}, got {value}",
        )

    _check_layout(layout, _is_meta)
    check_dimension("batch_size", batch_size)
    check_dimension("n_heads_qk", n_heads_qk)
    check_dimension("n_heads_v", n_heads_v)
    check_dimension("seqlens", seqlens, minimum=0)
    for name, width in (("headdim_qk", headdim_qk), ("headdim_v", headdim_v)):
        check_integer(name, width)
        check(
            width == SUPPORTED_HEAD_DIM,
            f"Parameter {name} must be {SUPPORTED_HEAD_DIM}, got {width}",
        )
    check(
        n_heads_v % n_heads_qk == 0,
        lambda: (
            f"Parameter n_heads_v must be divisible by n_heads_qk, got n_heads_v={n_heads_v}, n_heads_qk={n_heads_qk}"
        ),
    )
    if cu_seqlens is not None and seqused is not None:
        raise ValueError("Inputs cu_seqlens and seqused are mutually exclusive")
    if seqused is not None and layout == "TND":
        raise ValueError(
            "Input seqused is only supported for BNSD/BSND; TND uses cu_seqlens"
        )
    if cu_seqlens is not None and layout != "TND":
        raise ValueError(
            "Input cu_seqlens is only supported for TND; BNSD/BSND use seqused"
        )
    if layout == "TND" and cu_seqlens is None:
        check(
            batch_size == 1,
            lambda: f"TND without cu_seqlens requires batch_size=1, got {batch_size}",
        )
    lengths = cu_seqlens if cu_seqlens is not None else seqused
    if lengths is not None:
        name = "cu_seqlens" if cu_seqlens is not None else "seqused"
        count = batch_size + 1 if cu_seqlens is not None else batch_size
        _check_tensor(name, lengths, _is_meta)
        _check_int32_vector(name, lengths, _is_meta)
        _shape(lengths, (count,), name, _is_meta)
        check(
            lengths.device.type == "npu"
            or (_is_meta and lengths.device.type == "meta"),
            f"Input {name} must be on NPU, got {lengths.device}",
        )
    capacity = METADATA_WORDS
    if lengths is None:
        storage = batch_size * seqlens
        check(
            storage <= INT32_MAX,
            lambda: f"Sequence storage batch_size * seqlens must not exceed {INT32_MAX}, got {storage}",
        )
    return capacity, lengths.device if lengths is not None else None


class BackwardInputs(NamedTuple):
    """保存公开入口的原始张量与开关，校验通过后再构造设备视图。"""

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    do: torch.Tensor
    dht: Optional[torch.Tensor]
    chunk_states: Optional[torch.Tensor]
    Aqk: Optional[torch.Tensor]
    Akk: torch.Tensor
    w: Optional[torch.Tensor]
    u: Optional[torch.Tensor]
    v_new: Optional[torch.Tensor]
    g_cumsum: Optional[torch.Tensor]
    q_rstd: Optional[torch.Tensor]
    k_rstd: Optional[torch.Tensor]
    beta_sigmoid: Optional[torch.Tensor]
    A_log: Optional[torch.Tensor]
    dt_bias: Optional[torch.Tensor]
    metadata: Optional[torch.Tensor] = None
    use_qk_l2norm_in_kernel: bool = False
    use_gate_in_kernel: bool = False
    use_beta_sigmoid_in_kernel: bool = False
    allow_neg_eigval: bool = False
    layout: str = "TND"
    disable_recompute: bool = False
    initial_state: Optional[torch.Tensor] = None


def _validate_metadata_header(header):
    """生成器和外部任务表使用相同的表头。只解读已有的 Host 信息。"""
    if len(header) != HEADER_WORDS:
        raise ValueError(
            f"Backward metadata header requires {HEADER_WORDS} words, got {len(header)}"
        )
    if header[HEADER_MAGIC] != MAGIC:
        raise ValueError(
            f"Backward metadata magic must be {MAGIC:#x}, got {header[HEADER_MAGIC]:#x}"
        )
    if header[HEADER_ABI_VERSION] != ABI_VERSION:
        raise ValueError(
            f"Backward metadata ABI version must be {ABI_VERSION}, got {header[HEADER_ABI_VERSION]}"
        )
    status = header[HEADER_STATUS]
    flags = header[HEADER_FLAGS]
    if status != STATUS_OK:
        # 与 flash_gdn_grad_metadata_kernel 的状态码对应。设备没有返回出错序列的下标。
        reasons = {
            STATUS_BAD_CU_START: "cu_seqlens[0] must be 0",
            STATUS_BAD_LENGTH: (
                "cu_seqlens must be nondecreasing"
                if flags & 2
                else "seqused entries must be nonnegative"
            ),
            STATUS_BAD_PADDED_LENGTH: f"seqused exceeds storage length {header[HEADER_STORAGE_LENGTH]}",
            STATUS_BAD_PACKED_END: f"cu_seqlens[-1] must equal total tokens {header[HEADER_STORAGE_LENGTH]}",
            STATUS_BAD_METADATA_CAPACITY: "insufficient metadata capacity or int32 offset overflow",
        }
        raise ValueError(
            f"Backward metadata status {status}: {reasons.get(status, 'unknown status code')}"
        )
    if flags not in (0, 1, 3):
        raise ValueError(
            f"Invalid backward metadata flags: expected 0, 1 or 3, got {flags}"
        )
    if (
        header[HEADER_BATCH] < 1
        or header[HEADER_VALUE_HEADS] < 1
        or header[HEADER_QUERY_HEADS] < 1
        or header[HEADER_VALUE_HEADS] % header[HEADER_QUERY_HEADS]
        or not 1 <= header[HEADER_CORE_NUM] <= MAX_AIC_CORES
        or header[HEADER_CAPACITY] != METADATA_WORDS
        or header[HEADER_CORE_CAPACITY] != MAX_AIC_CORES
        or header[HEADER_STATE_PARTS]
        not in (1, SUPPORTED_HEAD_DIM // STAGED_SPLIT_VALUE_ROWS)
    ):
        raise ValueError("Backward metadata header dimensions or capacity are invalid")


def validate_backward_metadata(
    host_info, shape, layout, *, cu_seqlens=None, seqused=None
):
    """核对定长 metadata 表头、输入维度以及独立长度张量。"""
    batch, value_heads, qk_heads, storage_length = shape
    header = host_info.header
    _validate_metadata_header(header)
    for field, actual, expected in (
        ("batch", header[HEADER_BATCH], batch),
        ("query_heads", header[HEADER_QUERY_HEADS], qk_heads),
        ("value_heads", header[HEADER_VALUE_HEADS], value_heads),
        ("storage_length", header[HEADER_STORAGE_LENGTH], storage_length),
    ):
        if actual != expected:
            raise ValueError(
                f"Backward metadata {field} must be {expected}, got {actual}"
            )
    flags = header[HEADER_FLAGS]
    if bool(flags & 2) != (layout == "TND"):
        expected = "3" if layout == "TND" else "0 or 1"
        raise ValueError(
            f"Backward metadata for layout {layout} requires flags {expected}, got {flags}"
        )
    if flags == 3 and cu_seqlens is None and batch > 1:
        raise ValueError(
            "Input cu_seqlens is required for multi-sequence TND with fixed metadata"
        )
    if flags == 1 and seqused is None:
        raise ValueError(
            "Input seqused is required when metadata was built with seqused"
        )
    chunk_count = header[HEADER_CHUNK_COUNT]
    limit = batch * ((storage_length + CHUNK_SIZE - 1) // CHUNK_SIZE)
    if not 0 <= chunk_count <= limit:
        raise ValueError(
            f"Backward metadata chunk_count must be in [0, {limit}], got {chunk_count}"
        )


def validate_explicit_metadata_tensor(metadata, generated, device):
    _check_tensor("metadata", metadata, False)
    _check_int32_vector("metadata", metadata, False)
    if metadata.device != device:
        raise ValueError(f"Input metadata must be on {device}, got {metadata.device}")
    _shape(metadata, tuple(generated.shape), "metadata")


def validate_metadata_match(actual, expected):
    fields = (
        (HEADER_MAGIC, "magic"),
        (HEADER_ABI_VERSION, "ABI version"),
        (HEADER_STATUS, "status"),
        (HEADER_BATCH, "batch"),
        (HEADER_QUERY_HEADS, "query_heads"),
        (HEADER_VALUE_HEADS, "value_heads"),
        (HEADER_STORAGE_LENGTH, "storage_length"),
        (HEADER_CHUNK_COUNT, "chunk_count"),
        (HEADER_CORE_NUM, "core_num"),
        (HEADER_LENGTHS_HASH, "lengths_hash"),
        (HEADER_LENGTHS_HASH2, "lengths_hash2"),
    )
    for index, name in fields:
        if actual.header[index] != expected.header[index]:
            raise ValueError(
                f"Metadata {name} must be {expected.header[index]}, got {actual.header[index]}"
            )
    # 满长 padded 表的 flags=0 和 1 都合法，只比较是否为 packed 布局。
    if (actual.header[HEADER_FLAGS] & 2) != (expected.header[HEADER_FLAGS] & 2):
        layout = "TND" if expected.header[HEADER_FLAGS] & 2 else "BNSD/BSND"
        raise ValueError(
            f"Metadata layout mismatch: expected {layout}, got flags {actual.header[HEADER_FLAGS]}"
        )


def validate_metadata_words(words):
    header = tuple(words[:HEADER_WORDS])
    _validate_metadata_header(header)
    if len(words) != METADATA_WORDS:
        raise ValueError(
            f"Metadata ABI v{ABI_VERSION} requires {METADATA_WORDS} words, got {len(words)}"
        )


def validate_backward_variant(
    cube_causal, use_full_chunks, staged, needs_masked_chunks
):
    # 保留编译入口的参数顺序，拒绝已经移除的整块专用流水。
    if use_full_chunks or cube_causal or not needs_masked_chunks:
        raise ValueError("FlashGDNGrad requires the general masked chunk path")


def validate_cube_scratch(shape, dtype_matches, is_l0c, slot):
    if len(shape) != 2:
        raise ValueError(f"Shared GDN scratch requires rank 2, got shape {shape}")
    for axis, width in enumerate(shape):
        if not 0 < width <= SUPPORTED_HEAD_DIM:
            raise ValueError(
                f"Shared GDN scratch dimension {axis} must be in [1, {SUPPORTED_HEAD_DIM}], got {width}"
            )
    if not dtype_matches:
        raise ValueError("Shared GDN scratch dtype does not match its memory location")
    if is_l0c:
        if slot not in (0, 1):
            raise ValueError(f"GDN L0C scratch slot must be 0 or 1, got {slot}")
    elif slot != 0:
        raise ValueError(f"GDN L0A/L0B scratch uses only slot 0, got {slot}")


def validate_scratch_depth(depth):
    if depth != 1:
        raise ValueError(f"Shared GDN L0 scratch requires depth 1, got {depth}")


def validate_export_shard(value, variant_count):
    try:
        index, count = map(int, value.split("/"))
    except ValueError as error:
        raise ValueError("Backward export shard must be INDEX/COUNT") from error
    if not 1 <= count <= variant_count:
        raise ValueError(
            f"Backward export shard COUNT must be in [1, {variant_count}], got {count}"
        )
    if not 0 <= index < count:
        raise ValueError(
            f"Backward export shard INDEX must be in [0, {count}), got {index}"
        )
    return index, count


def validate_export_kind(kind):
    if kind not in ("backward", "recompute"):
        raise ValueError(f"Unknown AOT variant kind: {kind!r}")


def validate_schedule_inputs(heads, value_heads, core_num):
    for name, value in (
        ("core_num", core_num),
        ("heads", heads),
        ("value_heads", value_heads),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"Parameter {name} must be an integer, got {type(value).__name__}"
            )
        if value < 1:
            raise ValueError(f"Parameter {name} must be positive, got {value}")
    if core_num > MAX_AIC_CORES:
        raise ValueError(
            f"Parameter core_num must not exceed {MAX_AIC_CORES}, got {core_num}"
        )
    if value_heads % heads:
        raise ValueError(
            f"Parameter value_heads must be divisible by heads, got value_heads={value_heads}, heads={heads}"
        )


def validate_schedule_metadata(info, heads, value_heads, core_num):
    planned = (
        info.header[HEADER_QUERY_HEADS],
        info.header[HEADER_VALUE_HEADS],
        info.header[HEADER_CORE_NUM],
    )
    requested = (heads, value_heads, core_num)
    if planned != requested:
        raise ValueError(
            "Schedule dimensions or core count do not match metadata "
            f"(Q/K heads, V heads, Cube cores): metadata={planned}, launch={requested}"
        )


def validate_native_binary_mode(mode):
    if mode not in ("prefer", "require", "off"):
        raise ValueError(f"Invalid CANNBOTDSL_NATIVE_BINARY_MODE: {mode}")


def validate_metadata_manifest(manifest, expected_name, source_sha256, target):
    for field, expected in (
        ("schema", 1),
        ("name", expected_name),
        ("metadata_abi", ABI_VERSION),
        ("launch_mode", "interface"),
        ("source_sha256", source_sha256),
    ):
        if manifest.get(field) != expected:
            raise RuntimeError(
                f"Precompiled FlashGDN backward AICPU metadata {field} must be {expected!r}, "
                f"got {manifest.get(field)!r}"
            )
    if manifest.get("target") not in ("dav-3510", "dav-2201"):
        raise RuntimeError(
            f"Unsupported AICPU metadata target {manifest.get('target')!r}, expected dav-3510 or dav-2201"
        )
    if target and target != manifest["target"]:
        raise RuntimeError(
            f"Precompiled AICPU metadata target mismatch: expected {target!r}, got {manifest['target']!r}"
        )
    filename = manifest.get("binary")
    if not isinstance(filename, str) or filename != expected_name + ".so":
        raise RuntimeError(
            f"Precompiled AICPU metadata binary must be {expected_name}.so, got {filename!r}"
        )
    return filename


def validate_metadata_checksum(binary_sha256, manifest):
    if binary_sha256 != manifest.get("binary_sha256"):
        raise RuntimeError(
            f"Precompiled AICPU metadata checksum mismatch: "
            f"expected {manifest.get('binary_sha256')}, got {binary_sha256}"
        )


def validate_graph_metadata(
    metadata, record, versions, *, spec=None, cu_seqlens=None, seqused=None
):
    """捕获仅消费图外验证过的原始快照，禁止回读设备数据来补齐信息。"""
    if record is None:
        raise RuntimeError(
            "NPU Graph capture requires original flash_gdn_grad_metadata output"
        )
    if record["owner"] != id(metadata):
        raise RuntimeError(
            "NPU Graph metadata belongs to another tensor, use the original metadata tensor"
        )
    if record["info"] is None:
        raise RuntimeError("Warm up GDNG with this metadata before NPU Graph capture")
    if versions != record["versions"]:
        for name, got, original in zip(
            ("metadata", "cu_seqlens", "seqused"), versions, record["versions"]
        ):
            if got != original:
                raise RuntimeError(
                    f"NPU Graph {name} changed, regenerate metadata and warm up"
                )
        raise RuntimeError("NPU Graph metadata version count changed")
    if spec is not None and spec != record["spec"]:
        fields = ("device", "layout", "batch", "n_heads_qk", "n_heads_v", "seqlens")
        for name, got, original in zip(fields, spec, record["spec"]):
            if got != original:
                raise RuntimeError(
                    f"NPU Graph metadata expects {name}={original}, got {got}"
                )
        raise RuntimeError("NPU Graph metadata input specification length changed")
    for name, supplied, original in zip(
        ("cu_seqlens", "seqused"), (cu_seqlens, seqused), record["lengths"]
    ):
        if supplied is not None and supplied is not original:
            raise RuntimeError(f"NPU Graph capture requires the original {name} tensor")
    return record
