# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A5/A6 共用高精度参考（支持 CPU / GPU(CUDA) / NPU 三设备运行与落盘），以及按 --plat/架构切换的低精度模拟与 FLA 三方参考。"""

import dataclasses
import importlib
from itertools import accumulate
import logging
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import fla_adapter as fla_mod
from . import inputs as inputs_mod
from . import output_contract
from .arch_config import architecture


def effective(c):
    return inputs_mod.effective(c)


def sequences(*args, **kwargs):
    return inputs_mod.sequences(*args, **kwargs)


CHUNK_SIZE = 64
REFERENCE_BLOCK_SIZE = 16
LOW_DTYPE = torch.bfloat16
SUPPORTED_HEAD_DIM = 128
PERSISTENT_TEMPLATE_ID = 2


@dataclasses.dataclass
class KdaInputs:
    K: torch.Tensor  # (B, Nk, S, D) bf16
    V: torch.Tensor  # (B, Nv, S, D) bf16
    Q: torch.Tensor  # (B, Nk, S, D) bf16
    beta_brc: torch.Tensor  # (B, Nv, S, 1) raw BF16 logits
    g: torch.Tensor  # (B, Nv, S, D) raw BF16 logits
    initial_state: torch.Tensor  # (B, Nv, Dk, Dv) fp32
    scale_value: float
    A_log: torch.Tensor  # (Nv,) fp32
    dt_bias: torch.Tensor  # (Nv, D) fp32


def _chunk_major(x: torch.Tensor) -> torch.Tensor:
    batch, heads, seq_len, dim = x.shape
    chunks = seq_len // CHUNK_SIZE
    return x.reshape(batch, heads, chunks, CHUNK_SIZE, dim).contiguous()


@dataclasses.dataclass
class _StageOneGolden:
    Gamma: torch.Tensor
    K_decayed_beta: torch.Tensor
    K_decayed: torch.Tensor
    Q_decayed: torch.Tensor
    inverse: torch.Tensor
    U_pre: torch.Tensor
    W: torch.Tensor
    Mqk: torch.Tensor
    K_restored: torch.Tensor
    gamma_C: torch.Tensor


@dataclasses.dataclass
class _StageTwoGolden:
    U: torch.Tensor
    O_state: torch.Tensor
    S: torch.Tensor
    H: torch.Tensor


@dataclasses.dataclass
class _StageThreeGolden:
    output: torch.Tensor


@dataclasses.dataclass
class _ChainGolden:
    stage1: _StageOneGolden
    stage2: _StageTwoGolden
    stage3: _StageThreeGolden


def _to_fp16_to_fp32(x: torch.Tensor) -> torch.Tensor:
    """近似 Stage1 FP16 packed/NZ L1 交接。"""
    return x.to(torch.float16).to(torch.float32)


def _to_bf16_to_fp32(x: torch.Tensor) -> torch.Tensor:
    """近似 BF16 GM 读写精度损失。"""
    return x.to(LOW_DTYPE).to(torch.float32)


def _reference_lower_matmul(
    left: torch.Tensor,
    right: torch.Tensor,
    cumulative_decay: torch.Tensor,
    *,
    diagonal: int,
    cast_operand=None,
    safe_diagonal: bool = True,
    shared_references: bool = False,
    left_scale: float = 1.0,
) -> torch.Tensor:
    """按所选参考位置计算因果 QK/KKT；共享路径模拟 32 行中心参考和 BF16 交接。"""
    result = torch.zeros(
        *left.shape[:-1],
        right.shape[-2],
        dtype=torch.float32,
        device=left.device,
    )
    cast = (lambda x: x) if cast_operand is None else cast_operand
    for row_start in range(0, CHUNK_SIZE, REFERENCE_BLOCK_SIZE):
        row_end = row_start + REFERENCE_BLOCK_SIZE
        # 共享路径前后两个 32 行面板分别使用第 16、48 行。
        reference_row = (row_start // 32) * 32 + 16 if shared_references else row_start
        reference = cumulative_decay[..., reference_row : reference_row + 1, :]
        left_values = (
            left[..., row_start:row_end, :]
            * (cumulative_decay[..., row_start:row_end, :] - reference).exp()
        )
        if shared_references:
            # 与 kernel 一致，Q 先乘衰减、再乘 scale，最后转 BF16。
            left_values = left_values * left_scale
        left_rows = cast(left_values)
        for col_start in range(0, row_end, REFERENCE_BLOCK_SIZE):
            col_end = col_start + REFERENCE_BLOCK_SIZE
            if safe_diagonal and col_start == row_start:
                for row in range(row_start, row_end):
                    relative_decay = (
                        cumulative_decay[..., row : row + 1, :]
                        - cumulative_decay[..., row_start : row + 1, :]
                    ).exp()
                    right_cols = cast(
                        right[..., row_start : row + 1, :] * relative_decay
                    )
                    result[..., row : row + 1, row_start : row + 1] = cast(
                        left[..., row : row + 1, :]
                    ) @ right_cols.transpose(-1, -2)
                continue
            right_cols = cast(
                right[..., col_start:col_end, :]
                * (reference - cumulative_decay[..., col_start:col_end, :]).exp()
            )
            result[..., row_start:row_end, col_start:col_end] = (
                left_rows @ right_cols.transpose(-1, -2)
            )

    return result * torch.tril(
        torch.ones(CHUNK_SIZE, CHUNK_SIZE, dtype=torch.float32, device=left.device),
        diagonal=diagonal,
    )


def _npu_neumann_inverse_from_negative_t(negative_t: torch.Tensor) -> torch.Tensor:
    """从 NPU ``-T`` 交接重建驻留逆矩阵（packed64：16→32→64 块下三角组合）。"""
    inverse = torch.zeros_like(negative_t, dtype=torch.float32)
    eye16 = torch.eye(16, dtype=torch.float32, device=negative_t.device)
    for block_idx in range(0, CHUNK_SIZE, 16):
        block = _to_fp16_to_fp32(
            negative_t[..., block_idx : block_idx + 16, block_idx : block_idx + 16]
        )
        diag_inv = eye16 + block
        diag_power2 = block @ block
        diag_inv = diag_inv + _to_fp16_to_fp32(diag_inv) @ _to_fp16_to_fp32(diag_power2)
        diag_power4 = _to_fp16_to_fp32(diag_power2) @ _to_fp16_to_fp32(diag_power2)
        diag_inv = diag_inv + _to_fp16_to_fp32(diag_inv) @ _to_fp16_to_fp32(diag_power4)
        diag_power8 = _to_fp16_to_fp32(diag_power4) @ _to_fp16_to_fp32(diag_power4)
        diag_inv = diag_inv + _to_fp16_to_fp32(diag_inv) @ _to_fp16_to_fp32(diag_power8)
        inverse[..., block_idx : block_idx + 16, block_idx : block_idx + 16] = diag_inv

    for block_idx in range(0, CHUNK_SIZE, 32):
        even = slice(block_idx, block_idx + 16)
        odd = slice(block_idx + 16, block_idx + 32)
        odd_lower_even = _to_fp16_to_fp32(negative_t[..., odd, even])
        lower_tmp = odd_lower_even @ _to_fp16_to_fp32(inverse[..., even, even])
        inverse[..., odd, even] = _to_fp16_to_fp32(
            inverse[..., odd, odd]
        ) @ _to_fp16_to_fp32(lower_tmp)

    even32 = slice(0, 32)
    odd32 = slice(32, 64)
    odd32_lower_even32 = _to_fp16_to_fp32(negative_t[..., odd32, even32])
    lower32_tmp = odd32_lower_even32 @ _to_fp16_to_fp32(inverse[..., even32, even32])
    inverse[..., odd32, even32] = _to_fp16_to_fp32(
        inverse[..., odd32, odd32]
    ) @ _to_fp16_to_fp32(lower32_tmp)
    return _to_bf16_to_fp32(inverse)


def _invert_unit_lower_triangular_fp32(strict_lower: torch.Tensor) -> torch.Tensor:
    """Exact FP32 inverse of ``I + T`` for 64x64 strictly lower-triangular ``T``.

    Uses ``(I - T)(I + T^2)(I + T^4)(I + T^8)(I + T^16)(I + T^32)`` (exact since
    ``T^64 = 0``), relying purely on batched FP32 matmul so NPU execution never
    depends on ``torch.linalg.solve_triangular``.
    """
    identity = torch.eye(CHUNK_SIZE, dtype=torch.float32, device=strict_lower.device)
    inv = identity - strict_lower
    power = strict_lower @ strict_lower
    for _ in range(5):
        inv = inv @ (identity + power)
        power = power @ power
    return inv


def resolve_golden_device(device_mode=None, *, backend=None, tensor=None):
    """Resolve execution device for golden reference across CPU, GPU (CUDA), and NPU.

    Priority:
    1. Explicit ``device_mode`` argument or ``KDA_GOLDEN_DEVICE`` env var
       (``cpu``, ``gpu``/``cuda``/``cuda:N``, ``npu``/``npu:N``, ``auto``).
    2. Input tensor device when already on CUDA or NPU.
    3. TTK ``backend`` hint (``cuda``/``gpu`` -> CUDA, ``npu`` -> NPU, ``cpu`` -> CPU).
    4. Default ``cpu``.
    """
    raw = (
        device_mode if device_mode is not None else os.environ.get("KDA_GOLDEN_DEVICE")
    )
    if raw is not None:
        mode = str(raw).strip().lower()
        if mode in ("", "auto"):
            if torch.cuda.is_available():
                return torch.device("cuda", torch.cuda.current_device())
            npu = getattr(torch, "npu", None)
            if npu is not None and npu.is_available():
                return torch.device("npu", npu.current_device())
            return torch.device("cpu")
        if mode == "cpu":
            return torch.device("cpu")
        if mode == "gpu" or mode == "cuda" or mode.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"FlashKDA golden requested device {raw!r}, but CUDA is unavailable"
                )
            return torch.device("cuda" if mode == "gpu" else mode)
        if mode == "npu" or mode.startswith("npu:"):
            npu = getattr(torch, "npu", None)
            if npu is None:
                try:
                    import torch_npu  # noqa: F401
                except ImportError:
                    pass
                npu = getattr(torch, "npu", None)
            if npu is None or not npu.is_available():
                raise RuntimeError(
                    f"FlashKDA golden requested device {raw!r}, but torch.npu is unavailable"
                )
            return torch.device(mode)
        raise ValueError(
            f"Unsupported FlashKDA golden device_mode {raw!r}; "
            "expected cpu, gpu/cuda, npu, or auto"
        )

    if tensor is not None and hasattr(tensor, "device"):
        dev_type = tensor.device.type
        if dev_type in ("cuda", "npu", "privateuseone"):
            return tensor.device

    hint = str(backend or "").strip().lower()
    if hint in ("gpu", "cuda") and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if hint == "npu":
        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            return torch.device("npu", npu.current_device())
    return torch.device("cpu")


def _stage1_cpu(K, V, Q, beta_brc, g, *, scale_value) -> _StageOneGolden:
    """Stage1 高精度公式（全 fp32，支持 CPU / GPU(CUDA) / NPU）：生成不依赖状态的 chunk 工作区。"""
    if V.shape[1] != K.shape[1]:  # GQA repeat 到 Nv
        repeat = V.shape[1] // K.shape[1]
        K = K.repeat_interleave(repeat, dim=1)
        Q = Q.repeat_interleave(repeat, dim=1)
    K_i = _chunk_major(K).to(torch.float32)
    V_i = _chunk_major(V).to(torch.float32)
    Q_i = _chunk_major(Q).to(torch.float32)
    beta = _chunk_major(beta_brc).to(torch.float32)
    g_i = _chunk_major(g).to(torch.float32)

    cumulative_decay = torch.cumsum(g_i, dim=-2)
    gamma = torch.exp(cumulative_decay)
    K_decayed = gamma * K_i
    K_decayed_beta = beta * K_decayed
    Q_decayed = gamma * Q_i * scale_value

    T = _reference_lower_matmul(beta * K_i, K_i, cumulative_decay, diagonal=-1)

    if K.device.type in ("npu", "privateuseone"):
        inverse = _invert_unit_lower_triangular_fp32(T)
    else:
        identity = torch.eye(CHUNK_SIZE, dtype=torch.float32, device=K.device)
        inverse = torch.linalg.solve_triangular(
            identity + T, identity.expand_as(T), upper=False, unitriangular=True
        )
    M = inverse * beta.transpose(-1, -2)
    U_pre = M @ V_i
    W = M @ K_decayed
    Mqk = _reference_lower_matmul(Q_i * scale_value, K_i, cumulative_decay, diagonal=0)
    gamma_C = gamma[..., -1, :, None].contiguous()
    K_restored = K_i * (cumulative_decay[..., -1:, :] - cumulative_decay).exp()
    return _StageOneGolden(
        gamma,
        K_decayed_beta,
        K_decayed,
        Q_decayed,
        inverse,
        U_pre,
        W,
        Mqk,
        K_restored,
        gamma_C,
    )


def _stage1_npu(
    K, V, Q, beta_brc, g, *, scale_value, safe_diagonal=True, shared_references=False
) -> _StageOneGolden:
    """Stage1 NPU-oriented golden：批量向量化计算 + bf16/fp16 交接。"""
    if V.shape[1] != K.shape[1]:
        rep = V.shape[1] // K.shape[1]
        K = K.repeat_interleave(rep, dim=1)
        Q = Q.repeat_interleave(rep, dim=1)
    K_i = _to_bf16_to_fp32(_chunk_major(K))
    V_i = _chunk_major(V).to(torch.float32)
    Q_i = _to_bf16_to_fp32(_chunk_major(Q))
    beta = _chunk_major(beta_brc).to(torch.float32)
    g_i = _chunk_major(g).to(torch.float32)

    g_cumsum = torch.cumsum(g_i, dim=-2)  # AIV 全程 fp32
    gamma = torch.exp(g_cumsum)
    K_decayed_prepare = gamma * K_i
    K_decayed = _to_bf16_to_fp32(K_decayed_prepare)
    Q_decayed = _to_bf16_to_fp32(gamma * Q_i * scale_value)

    T = (
        _reference_lower_matmul(
            K_i,
            K_i,
            g_cumsum,
            diagonal=-1,
            cast_operand=_to_bf16_to_fp32,
            safe_diagonal=safe_diagonal,
            shared_references=shared_references,
        )
        * beta
    )
    Mqk = _to_bf16_to_fp32(
        _reference_lower_matmul(
            Q_i if shared_references else Q_i * scale_value,
            K_i,
            g_cumsum,
            diagonal=0,
            left_scale=scale_value if shared_references else 1.0,
            cast_operand=_to_bf16_to_fp32,
            safe_diagonal=safe_diagonal,
            shared_references=shared_references,
        )
    )

    negative_t = _to_fp16_to_fp32(-T)
    inverse_out = _npu_neumann_inverse_from_negative_t(negative_t)

    K_decayed_beta = _to_bf16_to_fp32(beta * K_decayed_prepare)
    V_beta = _to_bf16_to_fp32(beta * V_i)
    # Keep the FP32 Cube accumulator for the persistent recurrence.
    U_pre = _to_bf16_to_fp32(inverse_out) @ V_beta
    workspace_w = _to_bf16_to_fp32(
        _to_bf16_to_fp32(inverse_out) @ _to_bf16_to_fp32(-K_decayed_beta)
    )
    W = -workspace_w
    gamma_C = gamma[..., -1, :, None].contiguous()
    K_restored = _to_bf16_to_fp32(K_i * (g_cumsum[..., -1:, :] - g_cumsum).exp())
    return _StageOneGolden(
        gamma,
        K_decayed_beta,
        K_decayed,
        Q_decayed,
        inverse_out,
        U_pre,
        W,
        Mqk,
        K_restored,
        gamma_C,
    )


def _stage2_cpu(stage1: _StageOneGolden, initial_state) -> _StageTwoGolden:
    """Stage2 CPU 公式（全 fp32）：用 stage1 工作区 + 初始 state 递推。"""
    _, _, chunks, _, _ = stage1.U_pre.shape
    U = torch.zeros_like(stage1.U_pre)
    O_state = torch.zeros_like(stage1.U_pre)
    state = initial_state.to(torch.float32).clone()
    H = torch.empty(
        *stage1.U_pre.shape[:3],
        state.shape[-2],
        state.shape[-1],
        dtype=torch.float32,
        device=state.device,
    )
    U_pre = stage1.U_pre.to(torch.float32)
    W = stage1.W.to(torch.float32)
    Q_decayed = stage1.Q_decayed.to(torch.float32)
    K_restored = stage1.K_restored.to(torch.float32)
    gamma_C = stage1.gamma_C.to(torch.float32)
    for c in range(chunks):
        H[:, :, c] = state
        U_c = U_pre[:, :, c] - W[:, :, c] @ state
        O_c = Q_decayed[:, :, c] @ state
        state = gamma_C[:, :, c] * state + K_restored[:, :, c].transpose(-1, -2) @ U_c
        U[:, :, c] = U_c
        O_state[:, :, c] = O_c
    return _StageTwoGolden(U=U, O_state=O_state, S=state, H=H)


def _stage2_npu(
    stage1: _StageOneGolden, initial_state, *, direct_u=False
) -> _StageTwoGolden:
    """Stage2 NPU-oriented golden：批量 head 维 + chunk 递推 + bf16 交接。"""
    batch, heads, chunks, _, _ = stage1.U_pre.shape
    U = torch.zeros_like(stage1.U_pre, dtype=torch.float32)
    O_state = torch.zeros_like(stage1.U_pre, dtype=torch.float32)
    U_pre = stage1.U_pre if direct_u else _to_bf16_to_fp32(stage1.U_pre)
    W_neg = _to_bf16_to_fp32(-stage1.W)  # workspace 存负 W
    Q_decayed = _to_bf16_to_fp32(stage1.Q_decayed)
    K_restored = _to_bf16_to_fp32(stage1.K_restored)
    gamma_C = stage1.gamma_C.to(torch.float32)
    state = initial_state.to(torch.float32).clone()
    H = torch.empty(
        batch,
        heads,
        chunks,
        state.shape[-2],
        state.shape[-1],
        dtype=torch.float32,
        device=state.device,
    )
    for c in range(chunks):
        H[:, :, c] = state
        state_bf16 = _to_bf16_to_fp32(state)
        w_s = W_neg[:, :, c] @ state_bf16
        U_c = _to_bf16_to_fp32(U_pre[:, :, c] + w_s)
        O_c = Q_decayed[:, :, c] @ state_bf16
        kr_u = K_restored[:, :, c].transpose(-1, -2) @ U_c
        # Current DSL retains the recurrent accumulator in FP32.
        scaled_state = gamma_C[:, :, c] * state
        state = scaled_state + kr_u
        U[:, :, c] = U_c
        O_state[:, :, c] = O_c
    return _StageTwoGolden(U=U, O_state=O_state, S=state, H=H)


def _stage3_cpu(stage1: _StageOneGolden, stage2: _StageTwoGolden) -> _StageThreeGolden:
    """Stage3 CPU 公式：O = O_state + Mqk @ U。"""
    O_i = stage2.O_state.to(torch.float32) + stage1.Mqk.to(torch.float32) @ stage2.U.to(
        torch.float32
    )
    batch, heads, chunks, chunk, dim = O_i.shape
    return _StageThreeGolden(
        output=O_i.reshape(batch, heads, chunks * chunk, dim).contiguous()
    )


def _stage3_npu(stage1: _StageOneGolden, stage2: _StageTwoGolden) -> _StageThreeGolden:
    """Stage3 NPU-oriented golden：批量 chunk 合成 + bf16 交接。"""
    batch, heads, chunks, chunk, dim = stage2.O_state.shape
    # Q@state and Mqk@U accumulate into one FP32 L0C tile.
    O_state = stage2.O_state.float()
    Mqk = _to_bf16_to_fp32(stage1.Mqk)
    U = _to_bf16_to_fp32(stage2.U)
    O_i = _to_bf16_to_fp32(O_state + Mqk @ U)
    return _StageThreeGolden(
        output=O_i.reshape(batch, heads, chunks * chunk, dim).contiguous()
    )


def _chain_cpu(inputs: KdaInputs) -> _ChainGolden:
    s1 = _stage1_cpu(
        inputs.K,
        inputs.V,
        inputs.Q,
        inputs.beta_brc,
        inputs.g,
        scale_value=inputs.scale_value,
    )
    s2 = _stage2_cpu(s1, inputs.initial_state)
    s3 = _stage3_cpu(s1, s2)
    return _ChainGolden(stage1=s1, stage2=s2, stage3=s3)


def _chain_npu(
    inputs: KdaInputs, *, safe_diagonal=True, direct_u=False, shared_references=False
) -> _ChainGolden:
    s1 = _stage1_npu(
        inputs.K,
        inputs.V,
        inputs.Q,
        inputs.beta_brc,
        inputs.g,
        scale_value=inputs.scale_value,
        safe_diagonal=safe_diagonal,
        shared_references=shared_references,
    )
    s2 = _stage2_npu(s1, inputs.initial_state, direct_u=direct_u)
    s3 = _stage3_npu(s1, s2)
    return _ChainGolden(stage1=s1, stage2=s2, stage3=s3)


def empty():
    return torch.empty(0, dtype=torch.float32)


def _remote_template(c, inputs, profile, cores):
    """Supply the device inputs to the same Host selector used by KDA metadata."""
    from .kda_ttk_ops import sequence_kwargs

    arch = profile.split("_")[0]
    md = importlib.import_module(f".op_dsl.{arch}.flash_kda_metadata", __package__)
    b, s = c["batch_size"], c["seqlens"]
    hq, hv = c["nheads_qk"], c["nheads_v"]
    layout = c["layout"]
    seq = sequence_kwargs(inputs, c)
    cu, used = seq.get("cu_seqlens"), seq.get("seqused")
    spec = md.SequenceSpec(b, hq, hv, s, layout)
    md.validate_sizes(b, hq, hv, s)
    md.validate_length_specs(cu, used, spec)
    lengths = md.read_lengths(cu, used, spec)
    has_cu = cu is not None or used is not None
    short = (
        c["enable_grad"]
        and layout == "BNSD"
        and b == 1
        and hq == hv == md.SHORT_TRAIN_HEADS
        and s >= md.SHORT_TRAIN_MIN_LENGTH
        and s % md.CHUNK_SIZE == 0
        and not has_cu
        and cores == md.MAX_AIC_CORES
    )
    if arch == "arch35":
        dt = profile == "arch35_dt"
        coefficients = md._DT_ROUTE_PARAMETERS if dt else md._ROUTE_PARAMETERS
        calibrated = True
    else:
        coefficients, calibrated = md._get_route_parameters(None)
    packed = layout == "TND"
    capacity = md.metadata_capacity_upper_bound(b, s, is_packed=packed, value_heads=hv)
    args = SimpleNamespace(
        cu_seqlens=list(accumulate(lengths, initial=0)),
        route_coefficients=coefficients,
        calibration_enabled=calibrated,
        layout_kind=int(layout != "BNSD"),
        layout=layout,
        metadata={},
        metadata_word_capacity=capacity,
        batch=b,
        storage_length=s,
        value_heads=hv,
        query_heads=hq,
        has_cu=int(has_cu),
        is_packed=int(packed),
        core_num=cores,
        workspace_slots=md.WORKSPACE_SLOTS,
        max_chunk_group=md.SHORT_TRAIN_CHUNK_GROUP if short else md.MAX_CHUNK_GROUP,
        template_kind=md.TEMPLATE_AUTO,
    )
    template, _ = md._select_template_on_host(args)
    logging.info("FlashKDA XPU %s cores=%d template=%d", profile, cores, template)
    return template


def _routed_persistent(c, inputs) -> bool:
    """metadata 为空时，按算子 host 选路决定 persistent，而不是固定 staged。"""
    target = c.get("xpu_target")
    if target:
        return _remote_template(c, inputs, *target) == PERSISTENT_TEMPLATE_ID
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        return False
    from . import kda_runtime as runtime

    select = getattr(runtime.modules()[1], "select_forward_template", None)
    if select is None:
        return False
    packed = c["layout"] == "TND"
    cu_seqlens = inputs[9] if len(inputs) > 9 and packed else None
    seqused = inputs[10] if len(inputs) > 10 and not packed else None
    template_id = select(
        batch_size=int(c["batch_size"]),
        nheads_qk=int(c["nheads_qk"]),
        nheads_v=int(c["nheads_v"]),
        seqlens=int(c["seqlens"]),
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        enable_grad=True if c["enable_grad"] else False,
        layout=c["layout"],
    )
    return int(template_id) == PERSISTENT_TEMPLATE_ID


PUBLIC_BATCH_CHUNK = 1024


def _run_reference_chain(args, c, f, kind, *, persistent, direct_u):
    if kind == "cpu_chunk":
        return _chain_cpu(args)
    # 按真实模板分支选择参考点；FP32 数学参考保持原计算路径。
    bounded_gate = f["use_gate_in_kernel"] and f["lower_bound"] is not None
    shared_references = (
        bounded_gate
        and f["lower_bound"] >= -5.0
        and -0.125 <= args.scale_value <= 0.125
        and not f["allow_neg_eigval"]
    )
    if persistent:
        # persistent 仅在原融合推理契约下启用共享参考，训练不启用。
        shared_references = (
            shared_references
            and c["inference"]
            and f["output_final_state"]
            and not f["return_intermediate_states"]
            and f["use_qk_l2norm_in_kernel"]
            and f["use_beta_sigmoid_in_kernel"]
            and c["dt_bias_mode"] != "none"
        )
    return _chain_npu(
        # persistent 推理与 staged 均在状态乘积相加前将 U_pre 舍入 BF16。
        args,
        safe_diagonal=not bounded_gate,
        direct_u=direct_u and not c["inference"],
        shared_references=shared_references,
    )


def _reference_equal_length_public(
    q, k, v, g, beta, state, a, bias, c, f, kind, *, persistent, direct_u, selected_arch
):
    """Equal-length non-TND fast path for public outputs: chunked across batch."""
    n = c["valid_lengths"][0]
    total_b = len(c["valid_lengths"])
    pad = (-n) % 64
    result = [[] for _ in range(16)]
    expect_chunks = (c["inference"] and f["return_intermediate_states"]) or (
        not c["inference"] and f["disable_recompute"]
    )
    for b0 in range(0, total_b, PUBLIC_BATCH_CHUNK):
        b1 = min(b0 + PUBLIC_BATCH_CHUNK, total_b)
        if c["layout"] == "BSND":
            qi = q[b0:b1].transpose(1, 2).float()
            ki = k[b0:b1].transpose(1, 2).float()
            vi = v[b0:b1].transpose(1, 2).float()
        else:
            qi = q[b0:b1].float()
            ki = k[b0:b1].float()
            vi = v[b0:b1].float()
        gi = g[b0:b1].transpose(1, 2).float()
        bi = beta[b0:b1].transpose(1, 2).float()
        if f["use_qk_l2norm_in_kernel"]:
            qr = (qi.square().sum(-1) + 1e-6).rsqrt()
            kr = (ki.square().sum(-1) + 1e-6).rsqrt()
            qi = qi * qr.unsqueeze(-1)
            ki = ki * kr.unsqueeze(-1)
        # arch35/arch92 的 g 直接使用 FP32；其他架构保留原有 BF16 舍入。
        if kind == "npu_chunk" and selected_arch not in ("arch35", "arch92"):
            gi = gi.bfloat16().float()
        if f["use_gate_in_kernel"]:
            gb = bias if c["dt_bias_mode"] != "none" else torch.zeros_like(bias)
            logits = gi + gb[None, :, None, :]
            alpha = a.exp()[None, :, None, None]
            bound = f["lower_bound"]
            gi = (
                -alpha * F.softplus(logits)
                if bound is None
                else bound * torch.sigmoid(alpha * logits)
            )
        if f["use_beta_sigmoid_in_kernel"]:
            bi = bi.sigmoid() * (2 if f["allow_neg_eigval"] else 1)
        h0 = (
            state[b0:b1].transpose(-1, -2)
            if c["initial_state_mode"] == "random"
            else torch.zeros_like(state[b0:b1])
        )
        args = KdaInputs(
            K=F.pad(ki, (0, 0, 0, pad)),
            V=F.pad(vi, (0, 0, 0, pad)),
            Q=F.pad(qi, (0, 0, 0, pad)),
            beta_brc=F.pad(bi.unsqueeze(-1), (0, 0, 0, pad)),
            g=F.pad(gi, (0, 0, 0, pad)),
            initial_state=h0,
            scale_value=qi.size(-1) ** -0.5 if f["scale"] is None else f["scale"],
            A_log=a,
            dt_bias=bias,
        )
        chain = _run_reference_chain(
            args, c, f, kind, persistent=persistent, direct_u=direct_u
        )
        result[0].append(chain.stage3.output[:, :, :n].contiguous().flatten())
        if f["output_final_state"]:
            result[1].append(chain.stage2.S.transpose(-1, -2).contiguous().flatten())
        if expect_chunks:
            chunk_h = chain.stage2.H.permute(0, 2, 1, 4, 3)
            if kind == "npu_chunk":
                # 公开 chunk 状态在 FP32 递推完成后转存为 BF16；cpu_chunk 保留 FP32 真值。
                chunk_h = chunk_h.bfloat16().float()
            result[2].append(chunk_h.contiguous().flatten())
    outputs = [
        torch.cat(parts).detach().cpu() if parts else empty() for parts in result
    ]
    if kind == "npu_chunk":
        for slot, dtype in enumerate(output_contract.PUBLIC_OUTPUT_DTYPES):
            outputs[slot] = outputs[slot].to(dtype=dtype)
    return outputs


@torch.no_grad()
def reference(
    inputs, c, kind, *, arch=None, device_mode=None, backend=None, public_only=False
):
    raw_metadata = inputs[5] if len(inputs) > 5 else None
    if kind == "npu_chunk" and c.get("xpu_target"):
        arch = c["xpu_target"][0].split("_")[0]
    selected_arch = arch or architecture(metadata=raw_metadata)
    if raw_metadata is not None:
        inputs_mod.validate_metadata(raw_metadata, arch=selected_arch)
    full_inputs = inputs_mod.materialize_optional_inputs(inputs, c, arch=selected_arch)
    f = effective(c)
    persistent = False
    if kind == "npu_chunk" and selected_arch in ("arch35", "arch92"):
        template_word = inputs_mod.HEADER_FIELDS.index("template")
        if (
            not inputs_mod.is_placeholder_metadata(raw_metadata)
            and raw_metadata.numel() > template_word
        ):
            persistent = raw_metadata[template_word].item() == PERSISTENT_TEMPLATE_ID
        else:
            persistent = _routed_persistent(c, inputs)
    # A5 训练 persistent 保留 FP32 U。A6 两条模板都把 U 交接到 BF16。
    direct_u = persistent and selected_arch == "arch35"
    device = resolve_golden_device(
        device_mode=device_mode, backend=backend, tensor=full_inputs[0]
    )
    q, k, v, g, beta = [x.detach().to(device=device) for x in full_inputs[:5]]
    state, a, bias = [x.detach().to(device=device) for x in full_inputs[6:9]]
    # 一维与二维偏置具有相同的头、通道顺序。
    bias = bias.reshape(c["nheads_v"], q.shape[-1])
    # Raw input values/dtypes are preserved. Only npu_chunk models device casts.
    valid_lengths = c["valid_lengths"]
    if (
        public_only
        and len(valid_lengths) > 1
        and len(set(valid_lengths)) == 1
        and c["layout"] != "TND"
        and valid_lengths[0] == c["seqlens"]
    ):
        return _reference_equal_length_public(
            q,
            k,
            v,
            g,
            beta,
            state,
            a,
            bias,
            c,
            f,
            kind,
            persistent=persistent,
            direct_u=direct_u,
            selected_arch=selected_arch,
        )
    gate_c = dict(c, layout="TND" if c["layout"] == "TND" else "BSND")
    lists = [list(sequences(x, c)) for x in (q, k, v)] + [
        list(sequences(x, gate_c)) for x in (g, beta)
    ]
    result = [[] for _ in range(16)]
    for b, n in enumerate(c["valid_lengths"]):
        qi, ki, vi, gi, bi = [xs[b].float() for xs in lists]
        qr = (qi.square().sum(-1) + 1e-6).rsqrt()
        kr = (ki.square().sum(-1) + 1e-6).rsqrt()
        if f["use_qk_l2norm_in_kernel"]:
            qi = qi * qr.unsqueeze(-1)
            ki = ki * kr.unsqueeze(-1)
        # arch35/arch92 的 g 直接使用 FP32；其他架构保留原有 BF16 舍入。
        if kind == "npu_chunk" and selected_arch not in ("arch35", "arch92"):
            gi = gi.bfloat16().float()
        if f["use_gate_in_kernel"]:
            gb = bias if c["dt_bias_mode"] != "none" else torch.zeros_like(bias)
            logits = gi + gb[None, :, None, :]
            alpha = a.exp()[None, :, None, None]
            bound = f["lower_bound"]
            gi = (
                -alpha * F.softplus(logits)
                if bound is None
                else bound * torch.sigmoid(alpha * logits)
            )
        if f["use_beta_sigmoid_in_kernel"]:
            bi = bi.sigmoid() * (2 if f["allow_neg_eigval"] else 1)
        if not c["inference"] and f["disable_recompute"]:
            result[10].append(
                torch.cat(
                    [chunk.cumsum(dim=2) for chunk in gi.split(CHUNK_SIZE, dim=2)],
                    dim=2,
                ).flatten()
            )
        beta_activation = bi
        h0 = (
            state[b : b + 1].transpose(-1, -2)
            if c["initial_state_mode"] == "random"
            else torch.zeros_like(state[b : b + 1])
        )
        pad = (-n) % 64
        args = KdaInputs(
            K=F.pad(ki, (0, 0, 0, pad)),
            V=F.pad(vi, (0, 0, 0, pad)),
            Q=F.pad(qi, (0, 0, 0, pad)),
            beta_brc=F.pad(bi.unsqueeze(-1), (0, 0, 0, pad)),
            g=F.pad(gi, (0, 0, 0, pad)),
            initial_state=h0,
            scale_value=qi.size(-1) ** -0.5 if f["scale"] is None else f["scale"],
            A_log=a,
            dt_bias=bias,
        )
        chain = _run_reference_chain(
            args, c, f, kind, persistent=persistent, direct_u=direct_u
        )
        result[0].append(chain.stage3.output[:, :, :n].flatten())
        if f["output_final_state"]:
            result[1].append(chain.stage2.S.transpose(-1, -2).flatten())
        if (c["inference"] and f["return_intermediate_states"]) or (
            not c["inference"] and f["disable_recompute"]
        ):
            chunk_h = chain.stage2.H[0].permute(1, 0, 3, 2)
            if kind == "npu_chunk":
                # 公开 chunk 状态在 FP32 递推完成后转存为 BF16；cpu_chunk 保留 FP32 真值。
                chunk_h = chunk_h.bfloat16().float()
            result[2].append(chunk_h.flatten())
        if not c["inference"]:
            stage = chain.stage1
            for slot, matrix in ((3, stage.Mqk), (4, stage.inverse)):
                for ci in range(matrix.size(2)):
                    valid = min(CHUNK_SIZE, n - ci * CHUNK_SIZE)
                    result[slot].append(matrix[0, :, ci, :valid, :valid].flatten())
            if f["disable_recompute"]:
                q_heads = _chunk_major(args.Q).repeat_interleave(
                    vi.size(1) // qi.size(1), dim=1
                )
                # Match the existing _saved_golden reference: BF16 normalized Q
                # and BF16 public qg. Keep the cpu_chunk formula in FP32.
                if kind == "npu_chunk":
                    q_heads = _to_bf16_to_fp32(q_heads)
                qg = stage.Gamma * q_heads
                if kind == "npu_chunk":
                    qg = _to_bf16_to_fp32(qg)
                # The public U_pre cache is BF16 even on the persistent route.
                saved_u = (
                    _to_bf16_to_fp32(stage.U_pre)
                    if kind == "npu_chunk"
                    else stage.U_pre
                )
                for slot, cache in enumerate(
                    (stage.W, saved_u, qg, stage.K_restored, chain.stage2.U), 5
                ):
                    result[slot].append(cache.flatten(2, 3)[:, :, :n].flatten())
        if not c["inference"] and f["use_qk_l2norm_in_kernel"]:
            for j, x in zip(
                (11, 12, 13, 14), (qi.bfloat16().float(), qr, ki.bfloat16().float(), kr)
            ):
                result[j].append(x.flatten())
        if not c["inference"] and f["use_beta_sigmoid_in_kernel"]:
            result[15].append(beta_activation.flatten())
    outputs = [
        torch.cat(parts).detach().cpu() if parts else empty() for parts in result
    ]
    if kind == "npu_chunk":
        # 模拟计算保留 FP32 累加；返回时按公开接口保存前三项（包括空槽位）。
        # out 和 chunk_states 已完成 BF16 舍入，此处不改变其有限数值。
        # CPU 高精度参考保持 FP32，避免对比较基准额外舍入。
        for slot, dtype in enumerate(output_contract.PUBLIC_OUTPUT_DTYPES):
            outputs[slot] = outputs[slot].to(dtype=dtype)
    return outputs


def select_reference(outputs, c, *, forward=False):
    """Select by the requested contract, never by the DUT's observed arity."""
    slots = output_contract.numerical_slots(c, forward=forward)
    return [outputs[slot] for slot in slots]


def materialize_public_outputs(flat_outputs, config, *, promote_low_precision=False):
    """Reconstruct public ``flash_kda`` outputs ``(out, final_state, chunk_states)``.

    Matches ``torch.ops.cann_ops_transformer.flash_kda`` shapes and layouts:
    - ``out``: ``(S, Nv, 128)`` (TND) or ``(B, S, Nv, 128)`` (BSND/BNSD),
      ``float32`` when ``promote_low_precision=True`` else ``bfloat16``
    - ``final_state``: ``(B, Nv, 128, 128)`` ``float32`` if ``output_final_state`` else ``None``
    - ``chunk_states``: ``(J, Nv, 128, 128)`` (TND) or ``(B, J, Nv, 128, 128)`` (BSND/BNSD),
      ``float32`` when ``promote_low_precision=True`` else ``bfloat16`` if enabled else ``None``
    """
    f = effective(config)
    b, nv, s = config["batch_size"], config["nheads_v"], config["seqlens"]
    packed = config["layout"] == "TND"
    device = flat_outputs[0].device
    low_dtype = torch.float32 if promote_low_precision else torch.bfloat16

    if packed:
        out = torch.zeros((s, nv, 128), dtype=low_dtype, device=device)
        pos = 0
        offset = 0
        for n in config["valid_lengths"]:
            numel = nv * n * 128
            seq_val = (
                flat_outputs[0][offset : offset + numel]
                .reshape(nv, n, 128)
                .transpose(0, 1)
            )
            out[pos : pos + n] = seq_val.to(dtype=low_dtype, device=device)
            pos += n
            offset += numel
    else:
        if len(config["valid_lengths"]) == b and all(
            n == s for n in config["valid_lengths"]
        ):
            out = (
                flat_outputs[0]
                .reshape(b, nv, s, 128)
                .transpose(1, 2)
                .to(dtype=low_dtype, device=device)
                .contiguous()
            )
        else:
            out = torch.zeros((b, s, nv, 128), dtype=low_dtype, device=device)
            offset = 0
            for bi, n in enumerate(config["valid_lengths"]):
                numel = nv * n * 128
                seq_val = (
                    flat_outputs[0][offset : offset + numel]
                    .reshape(nv, n, 128)
                    .transpose(0, 1)
                )
                out[bi, :n] = seq_val.to(dtype=low_dtype, device=device)
                offset += numel

    final_state = (
        flat_outputs[1]
        .reshape(b, nv, 128, 128)
        .to(dtype=torch.float32, device=device)
        .contiguous()
        if f["output_final_state"]
        else None
    )

    expect_chunks = (config["inference"] and f["return_intermediate_states"]) or (
        not config["inference"] and f["disable_recompute"]
    )
    chunk_states = None
    if expect_chunks:
        j = (s + 63) // 64 + (b if packed else 0)
        cshape = (j, nv, 128, 128) if packed else (b, j, nv, 128, 128)
        if (
            not packed
            and len(config["valid_lengths"]) == b
            and all(n == s for n in config["valid_lengths"])
        ):
            chunk_states = (
                flat_outputs[2]
                .reshape(b, j, nv, 128, 128)
                .to(dtype=low_dtype, device=device)
                .contiguous()
            )
        else:
            chunk_states = torch.zeros(cshape, dtype=low_dtype, device=device)
            start = 0
            offset = 0
            for bi, n in enumerate(config["valid_lengths"]):
                count = (n + 63) // 64
                numel = count * nv * 128 * 128
                val = (
                    flat_outputs[2][offset : offset + numel]
                    .reshape(count, nv, 128, 128)
                    .to(dtype=low_dtype, device=device)
                )
                if packed:
                    base = start // 64 + bi
                    chunk_states[base : base + count] = val
                else:
                    chunk_states[bi, :count] = val
                start += n
                offset += numel

    return (out, final_state, chunk_states)


def golden(
    q,
    k,
    v,
    g,
    beta,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    **kwargs,
):
    if cu_seqlens_cpu is not None:
        kwargs = dict(kwargs, cu_seqlens_cpu=cu_seqlens_cpu)
    inputs = [
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        seqused,
    ]
    c = inputs_mod.configuration(inputs, kwargs)
    if c["pending"]:
        raise RuntimeError(c["pending"])
    if c["suite"] in (
        "meta",
        "meta_negative",
        "negative",
        "metadata",
        "producer",
        "whitebox",
    ):
        return [torch.ones(1, dtype=torch.bool)]
    device_mode = kwargs.get("device_mode")
    backend = kwargs.get("backend")
    if fla_mod.enabled():
        fla_mod.check_case(c)
        return select_reference(
            reference(inputs, c, "cpu_chunk", device_mode=device_mode, backend=backend),
            c,
        )
    return select_reference(
        reference(inputs, c, "cpu_chunk", device_mode=device_mode, backend=backend),
        c,
        forward=True,
    ) + [torch.ones(1, dtype=torch.bool)]


class CpuSimulation:
    """在 CPU/GPU/NPU 上模拟 NPU 低精度计算，作为适配器入口 cross_check 的三方基准。"""

    def __call__(
        self,
        q,
        k,
        v,
        g,
        beta,
        metadata=None,
        initial_state=None,
        A_log=None,
        dt_bias=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        seqused=None,
        **kwargs,
    ):
        if cu_seqlens_cpu is not None:
            kwargs = dict(kwargs, cu_seqlens_cpu=cu_seqlens_cpu)
        inputs = [
            q,
            k,
            v,
            g,
            beta,
            metadata,
            initial_state,
            A_log,
            dt_bias,
            cu_seqlens,
            seqused,
        ]
        c = inputs_mod.configuration(inputs, kwargs)
        c["xpu_target"] = kwargs.pop("route_target", None)
        if c["suite"] != "accuracy":
            return golden(
                q,
                k,
                v,
                g,
                beta,
                metadata=metadata,
                initial_state=initial_state,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                seqused=seqused,
                **kwargs,
            )
        return select_reference(
            reference(
                inputs,
                c,
                "npu_chunk",
                device_mode=kwargs.get("device_mode"),
                backend=kwargs.get("backend"),
            ),
            c,
            forward=True,
        ) + [torch.ones(1, dtype=torch.bool)]


def op_golden(
    q,
    k,
    v,
    g,
    beta,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=128 ** (-0.5),
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
    **kwargs,
):
    """High-precision reference for ``torch.ops.cann_ops_transformer.flash_kda``."""
    from .npu_preprocess import reset_mode, set_active_case

    reset_mode()
    arch, _, inputs, config = inputs_mod.extract_op_inputs_and_config(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        cu_seqlens_cpu,
        seqused,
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
        extra_kwargs=kwargs,
    )
    set_active_case(arch, config)
    if config["pending"]:
        raise RuntimeError(config["pending"])
    flat_ref = reference(
        inputs,
        config,
        "cpu_chunk",
        arch=arch,
        device_mode=kwargs.get("device_mode"),
        backend=kwargs.get("backend"),
        public_only=True,
    )
    return materialize_public_outputs(flat_ref, config, promote_low_precision=True)


def op_third_party(
    q,
    k,
    v,
    g,
    beta,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    *,
    scale=128 ** (-0.5),
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    disable_recompute=False,
    lower_bound=None,
    layout="TND",
    **kwargs,
):
    """Three-output third-party peer for ``torch.ops.cann_ops_transformer.flash_kda``."""
    target = kwargs.pop("route_target", None)
    arch, _, inputs, config = inputs_mod.extract_op_inputs_and_config(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        cu_seqlens_cpu,
        seqused,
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
        extra_kwargs=kwargs,
        resolve_arch=target is None,
    )
    config["xpu_target"] = target
    if fla_mod.enabled():
        fla_outputs = fla_mod.FLAThirdParty()(
            q,
            k,
            v,
            g,
            beta,
            metadata,
            initial_state=initial_state,
            A_log=A_log,
            dt_bias=dt_bias,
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
            **kwargs,
        )
        return materialize_public_outputs(fla_outputs, config)
    flat_ref = reference(
        inputs,
        config,
        "npu_chunk",
        arch=arch,
        device_mode=kwargs.get("device_mode"),
        backend=kwargs.get("backend"),
        public_only=True,
    )
    return materialize_public_outputs(flat_ref, config)


def adapter_third_party(
    q,
    k,
    v,
    g,
    beta,
    metadata=None,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    **kwargs,
):
    """Unified third-party peer for ``spec.flash_kda``."""
    if fla_mod.enabled():
        kwargs.pop("route_target", None)
        return fla_mod.FLAThirdParty()(
            q,
            k,
            v,
            g,
            beta,
            metadata,
            initial_state=initial_state,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            seqused=seqused,
            **kwargs,
        )
    return CpuSimulation()(
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state=initial_state,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        **kwargs,
    )
