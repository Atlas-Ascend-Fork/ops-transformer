# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 的 CPU Golden 和 CPU、NPU 共用的分步参考计算。"""

from __future__ import annotations


import math
import os

import torch


HEAD_DIM = 128
CONV_KERNEL_SIZE = 4
# Q/K RMS normalisation epsilon is a compile-time constant in the sample
# (``normalize_qk`` uses ``1e-06``); the output RMSNorm uses the runtime scalar.
QK_RMS_EPSILON = 1e-6

_FP32 = torch.float32
_BF16 = torch.bfloat16


def _fp32_runtime_scalar(value) -> float:
    """Return the FP32 value the device actually receives for a runtime scalar."""
    return float(torch.tensor(float(value), dtype=_FP32).item())


# Runtime FP32 value of the fixed Q/K normalisation epsilon, then used as an
# exact FP32 constant (the device adds it in FP32 arithmetic).
_QK_RMS_EPSILON_FP32 = _fp32_runtime_scalar(QK_RMS_EPSILON)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"mega_recurrent_kda cpu_fp32 golden: {message}")


def _project(
    value: torch.Tensor, weight: torch.Tensor, output_dtype: torch.dtype
) -> torch.Tensor:
    """``value @ weight.T`` accumulated in FP32, rounded once at the storage dtype.

    ``weight`` uses the operator's ``[out, in]`` layout.  This is the peer's
    single projection primitive; ``output_dtype`` selects the declared contract
    boundary (FP32 for the raw QKV workspace, BF16 for the four BF16 projections
    and for the final ABI output).
    """
    accumulated = torch.matmul(value.to(_FP32), weight.to(_FP32).transpose(-1, -2))
    return accumulated.to(output_dtype)


def _causal_conv1d_silu(
    raw_qkv: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
):
    """Pooled K=4 causal Conv1D + SiLU with the operator's Conv-state semantics.

    The window products and the SiLU run in FP32; the only rounding points are the
    BF16 Conv output and the BF16 history rows (a FP32 ``raw_qkv`` value is
    rounded to BF16 when it becomes history).  In this private dense helper, slot 0 is an unused null slot:
    it produces an all-zero sequence and keeps its Conv state rows unchanged.  All
    other selected slots receive the last two selected history rows at ``[0:2]``
    and the raw QKV proposals at ``[2:S+2]``; untouched rows/slots are preserved.

    Returns ``(convolved_bf16 [B,S,3P], conv_state_new [C,L,3P])``.
    """
    if raw_qkv.ndim != 3:
        raise ValueError(
            "mega_recurrent_kda cpu_fp32 golden: raw_qkv must be [B,S,3*P]"
        )
    batch_size, seq_len, channels = map(int, raw_qkv.shape)
    _require(
        tuple(conv1d_weight.shape) == (CONV_KERNEL_SIZE, channels),
        "conv1d_weight must be [4,3*P]",
    )
    _require(
        conv_state.ndim == 3 and int(conv_state.shape[2]) == channels,
        "conv_state must be [pool,state_length,3*P]",
    )
    _require(
        int(conv_state.shape[1]) >= seq_len + CONV_KERNEL_SIZE - 2,
        "conv_state state_length must be at least S+2",
    )
    _require(
        tuple(conv_state_indices.shape) == (batch_size,),
        "conv_state_indices must be [B]",
    )
    _require(
        tuple(conv_num_accepted_tokens.shape) == (batch_size,),
        "conv_num_accepted_tokens must be [B]",
    )

    convolved = torch.zeros((batch_size, seq_len, channels), dtype=_BF16)
    conv_state_new = conv_state.clone()
    filter_fp32 = conv1d_weight.to(_FP32)

    for batch_index in range(batch_size):
        cache_index = int(conv_state_indices[batch_index])
        if cache_index == 0:
            # Null slot: zero Conv output for every proposal token, state untouched.
            continue
        accepted = int(conv_num_accepted_tokens[batch_index])
        offset = max(accepted - 1, 0)
        history_stop = offset + CONV_KERNEL_SIZE - 1
        # The selected history window is read from the *original* pool (never from
        # writes of this call), mirroring the device's snapshot semantics.
        history = conv_state[cache_index, offset:history_stop].to(_FP32)
        _require(
            int(history.shape[0]) == CONV_KERNEL_SIZE - 1,
            "accepted Conv history exceeds state_length",
        )
        for token in range(seq_len):
            current = raw_qkv[batch_index, token].to(_FP32)
            window = torch.cat((history, current.unsqueeze(0)), dim=0)
            taps = window * filter_fp32
            convolved_fp32 = taps[0] + taps[1] + (taps[2] + taps[3])
            # SiLU in FP32, then the BF16 Conv-output storage boundary.
            convolved[batch_index, token] = (
                convolved_fp32 * torch.sigmoid(convolved_fp32)
            ).to(_BF16)
            # The FP32 raw QKV value enters the BF16 history rounded to BF16.
            history = torch.cat(
                (history[1:], current.to(_BF16).to(_FP32).unsqueeze(0)), dim=0
            )
        selected = conv_state[cache_index, offset:history_stop]
        conv_state_new[cache_index, :2].copy_(selected[1:])
        proposal_stop = 2 + seq_len
        conv_state_new[cache_index, 2:proposal_stop].copy_(raw_qkv[batch_index])
    return convolved, conv_state_new


@torch.no_grad()
def _dense_golden_fp32(
    hidden_states,
    qkv_projection_weight,
    decay_projection_a_weight,
    decay_projection_b_weight,
    beta_projection_weight,
    output_gate_projection_weight,
    output_norm_weight,
    output_projection_weight,
    conv1d_weight,
    conv_state,
    recurrent_state,
    replay_u,
    replay_k,
    replay_decay,
    conv_state_indices,
    conv_num_accepted_tokens,
    A_log,
    dt_bias,
    scale=128**-0.5,
    lower_bound=-5.0,
    rms_norm_eps=1e-5,
    **kwargs,
):
    t = (
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        output_gate_projection_weight,
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        recurrent_state,
        replay_u,
        replay_k,
        replay_decay,
        conv_state_indices,
        conv_num_accepted_tokens,
        A_log,
        dt_bias,
    )
    assert all(x.device.type == "cpu" for x in t)
    scale, lower_bound, rms_norm_eps = map(
        _fp32_runtime_scalar, (scale, lower_bound, rms_norm_eps)
    )
    b, s, h = t[0].shape
    n = t[4].shape[0]
    f32 = torch.float32
    bf16 = torch.bfloat16
    project = _project
    raw_qkv = project(t[0], t[1], torch.float32)
    qkv, conv = _causal_conv1d_silu(raw_qkv, t[8], t[9], t[14], t[15])
    qkv = qkv.view(b, s, 3, n, 128)
    q, k, v = (qkv[:, :, i].to(f32) for i in range(3))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + _QK_RMS_EPSILON_FP32)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + _QK_RMS_EPSILON_FP32)
    raw_decay = project(project(t[0], t[2], bf16), t[3], bf16).view(b, s, n, 128)
    decay = torch.exp(
        lower_bound
        * torch.sigmoid(
            torch.exp(t[16].to(f32)).view(1, 1, n, 1)
            * (raw_decay.to(f32) + t[17].to(f32).view(1, 1, n, 128))
        )
    )
    beta = torch.sigmoid(project(t[0], t[4], bf16).to(f32))
    gate = project(t[0], t[5], bf16).view(b, s, n, 128)
    current = t[10].to(f32).clone()
    recurrent = torch.empty((b, s, n, 128), dtype=f32)
    u = torch.empty((b, s, n, 128), dtype=torch.float32)
    for token in range(s):
        current = current * decay[:, token].unsqueeze(-2)
        delta = (v[:, token] - (current * k[:, token].unsqueeze(-2)).sum(-1)) * beta[
            :, token
        ].unsqueeze(-1)
        u[:, token] = delta.to(
            torch.float32
        )  # record storage does not round the register carry
        current = current + delta.unsqueeze(-1) * k[:, token].unsqueeze(-2)
        recurrent[:, token] = (current * q[:, token].unsqueeze(-2)).sum(-1) * scale
    normalized = (
        recurrent
        * torch.rsqrt(recurrent.square().mean(-1, keepdim=True) + rms_norm_eps)
        * t[6].to(f32)
    )
    gated = (normalized * torch.sigmoid(gate.to(f32))).to(bf16)
    out = project(gated.flatten(2), t[7], bf16)
    return [out, conv, u, k.to(torch.float16), decay.to(torch.float32)]


@torch.no_grad()
def _run_fp32(
    hidden_states,
    qkv_projection_weight,
    decay_projection_a_weight,
    decay_projection_b_weight,
    beta_projection_weight,
    output_gate_projection_weight,
    output_norm_weight,
    output_projection_weight,
    conv1d_weight,
    conv_state,
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    state_indices,
    conv_num_accepted_tokens,
    A_log,
    dt_bias,
    scale=128**-0.5,
    lower_bound=-5.0,
    rms_norm_eps=1e-5,
    cu_seqlens=None,
):
    t = [
        hidden_states,
        qkv_projection_weight,
        decay_projection_a_weight,
        decay_projection_b_weight,
        beta_projection_weight,
        output_gate_projection_weight,
        output_norm_weight,
        output_projection_weight,
        conv1d_weight,
        conv_state,
        checkpoint_state,
        replay_u,
        replay_k,
        replay_decay,
        state_indices,
        conv_num_accepted_tokens,
        A_log,
        dt_bias,
    ]
    assert all(x.device.type == "cpu" for x in t)
    n = t[4].shape[0]
    p = n * 128
    b = state_indices.numel()
    x = hidden_states.reshape(-1, 7168)
    prefix = (
        cu_seqlens.tolist()
        if cu_seqlens is not None
        else [i * hidden_states.shape[1] for i in range(b + 1)]
    )
    # TTK Promote may widen floating inputs before calling the golden.
    # Restore the declared storage dtypes at all mutable ABI boundaries.
    conv = conv_state.to(torch.bfloat16).clone()
    u = replay_u.to(torch.float32).clone()
    k = replay_k.to(torch.float16).clone()
    decay = replay_decay.to(torch.float32).clone()
    out = []
    wc = conv1d_weight
    if wc.shape != (4, 3 * p):
        if wc.ndim == 3:
            wc = wc[:, None, :, :].expand(3, n, 4, 128)
        wc = wc.permute(2, 0, 1, 3).reshape(4, 3 * p).contiguous()
    # Convert immutable operands once, rather than recasting the same matrix for
    # every request. Conversions are exact from BF16/FP32 and formulas are unchanged.
    compute_dtype = torch.float32
    x = x.to(compute_dtype)
    immutable = [v.to(compute_dtype) for v in t[1:9]]
    wc = wc.to(compute_dtype)
    for batch in range(b):
        slot = int(state_indices[batch])
        start, end = prefix[batch : batch + 2]
        length = end - start
        pool = torch.zeros((2, conv.shape[1], 3 * p), dtype=conv.dtype)
        pool[1].copy_(conv_state[slot])
        args = [
            x[start:end].unsqueeze(0),
            *immutable,
            pool,
            checkpoint_state[slot].unsqueeze(0),
            torch.empty((1, length, n, 128), dtype=torch.float32),
            torch.empty((1, length, n, 128), dtype=torch.float16),
            torch.empty((1, length, n, 128), dtype=torch.float32),
            torch.ones(1, dtype=torch.int32),
            conv_num_accepted_tokens[batch : batch + 1],
            A_log,
            dt_bias,
        ]
        args[8] = wc
        result = _dense_golden_fp32(*args, scale, lower_bound, rms_norm_eps)
        out.append(result[0].squeeze(0))
        conv[slot].copy_(result[1][1])
        for target, value in zip((u, k, decay), result[2:]):
            target[slot, :, :length].copy_(value[0].transpose(0, 1))
    return torch.cat(out).view(hidden_states.shape), conv, u, k, decay


# 按计算阶段对齐分块和类型转换，CPU 和 NPU 各自在本设备上计算。
# Core counts for the arch35 fixed-length schedules used by the reference.
_ARCH35_FIXED_LENGTH_CORES = (8, 16, 24, 28, 32)


def schedule(c, architecture="arch35"):
    if architecture == "arch92":
        # The arch92 public entry always uses SequenceProjectionStage.
        return dict(
            branch="variable_length",
            m=128,
            k=128,
            beta_k=128,
            beta_n=128,
            fa_segments=1,
        )
    if architecture != "arch35":
        raise ValueError(f"Unsupported reference architecture: {architecture}")
    total = sum(c["lengths"])
    tp = 96 // c["N"]
    cores = c.get("cores", 0)
    optimized = (
        (cores == 0 or cores in _ARCH35_FIXED_LENGTH_CORES)
        and c.get("H", 7168) == 7168
        and not c.get("low_rank_gate", False)
        and c["B"] % tp == 0
        and 1 <= c["B"] // tp <= 32
        and len(set(c["lengths"])) == 1
        and c["lengths"][0] in (4, 8)
    )
    if not optimized:
        return dict(
            branch="variable_length",
            m=128,
            k=128,
            beta_k=128,
            beta_n=128,
            fa_segments=1,
        )
    if c["lengths"][0] == 4:
        return dict(
            branch="optimized_s4",
            m=math.gcd(total, 128),
            k=128,
            beta_k=64,
            beta_n=32 if c["N"] == 24 else 16,
            fa_segments=1,
        )
    return dict(
        branch="optimized_s8", m=128, k=128, beta_k=128, beta_n=16, fa_segments=1
    )


def copy_inputs(a, device):
    result = {}
    for key, value in a.items():
        if not isinstance(value, torch.Tensor):
            result[key] = value
            continue
        if value.device.type in ("npu", "privateuseone"):
            import torch_npu

            if torch_npu.get_npu_format(value) == 29:
                value = torch_npu.npu_format_cast(value, 2)
        result[key] = value.to(device).clone()
    return result


@torch.no_grad()
def tile_fullk_mm(value, weight, *, m, n=128, device_kind, vector_num=2):
    rows, inner = value.shape
    cols = weight.shape[0]
    pr = math.ceil(rows / m) * m
    pc = math.ceil(cols / n) * n
    x = torch.zeros((pr, inner), device=value.device, dtype=value.dtype)
    x[:rows] = value
    w = torch.zeros((pc, inner), device=weight.device, dtype=weight.dtype)
    w[:cols] = weight
    if device_kind == "cpu":
        x = x.float()
        w = w.float()
    else:
        assert x.dtype == w.dtype == torch.bfloat16

    def execute():
        out = torch.empty((pr, pc), device=value.device, dtype=torch.float32)
        for row in range(0, pr, m):
            for col in range(0, pc, n):
                left = x[row : row + m].contiguous()
                right = w[col : col + n].T.contiguous()
                out[row : row + m, col : col + n] = (
                    torch.mm(left, right)
                    if device_kind == "cpu"
                    else torch.mm(left, right, out_dtype=torch.float32)
                )
        return out[:rows, :cols].contiguous()

    if device_kind == "cpu":
        return execute()
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    torch.npu.set_stream_limit(stream, cube_num=1, vector_num=vector_num)
    try:
        with torch.npu.stream(stream):
            result = execute()
            torch.npu.synchronize()
        return result
    finally:
        torch.npu.reset_stream_limit(stream)


@torch.no_grad()
def prepare(a, c, device_kind, architecture="arch35"):
    dev = (
        torch.device("cpu")
        if device_kind == "cpu"
        else torch.device("npu", torch.npu.current_device())
    )
    v = copy_inputs(a, dev)
    s = schedule(c, architecture)
    total = sum(c["lengths"])
    x = v["hidden_states"].reshape(total, v["hidden_states"].shape[-1])

    def mm(value, weight, *, n=128):
        return tile_fullk_mm(
            value,
            weight,
            m=s["m"],
            n=n,
            device_kind=device_kind,
            vector_num=1 if architecture == "arch92" else 2,
        )

    def block(weight, n=128):
        return mm(x, v[weight], n=n)

    raw = block("qkv_projection_weight")
    fa32 = block("decay_projection_a_weight")
    fa = fa32.bfloat16()
    fb32 = mm(fa, v["decay_projection_b_weight"])
    fb = fb32.bfloat16()
    beta32 = block("beta_projection_weight", n=s["beta_n"])
    beta = beta32.bfloat16()
    return dict(
        a=v,
        c=c,
        schedule=s,
        raw=raw,
        fa_fp32=fa32,
        fa=fa,
        fb_fp32=fb32,
        fb=fb,
        beta_fp32=beta32,
        beta=beta,
        kind=device_kind,
    )


def project_original(value, weight, kind, dtype=torch.bfloat16):
    if kind == "cpu":
        y = torch.matmul(value.float().unsqueeze(0), weight.float().T).squeeze(0)
    else:
        y = torch.mm(value, weight.T, out_dtype=torch.float32)
    return y.to(dtype)


@torch.no_grad()
def evaluate(prepared, *, explicit_ops):
    v = prepared["a"]
    c = prepared["c"]
    kind = prepared["kind"]
    dev = v["hidden_states"].device
    B = c["B"]
    N = c["N"]
    P = N * 128
    S = max(c["lengths"])
    total = sum(c["lengths"])
    lengths = torch.tensor(c["lengths"], device=dev, dtype=torch.long)
    prefix = torch.cat(
        [torch.zeros(1, device=dev, dtype=torch.long), lengths.cumsum(0)]
    )
    times = torch.arange(S, device=dev)
    valid = times.unsqueeze(0) < lengths.unsqueeze(1)
    positions = (prefix[:-1, None] + times).clamp(max=total - 1)
    slots = v["state_indices"].long()
    counts = v["conv_num_accepted_tokens"].long()
    offsets = (counts - 1).clamp(min=0)
    wc = v["conv1d_weight"]
    if tuple(wc.shape) != (4, 3 * P):
        if wc.ndim == 3:
            wc = wc[:, None, :, :].expand(3, N, 4, 128)
        wc = wc.permute(2, 0, 1, 3).reshape(4, 3 * P).contiguous()
    wc = wc.float()
    history = (
        v["conv_state"][slots[:, None], offsets[:, None] + torch.arange(3, device=dev)]
        .float()
        .clone()
    )
    selected = history[:, 1:3].bfloat16().clone()
    raw = prepared["raw"][positions]
    cv = []
    preacc = []
    silu_values = []
    for t in range(S):
        cur = raw[:, t]
        p1 = history[:, 1] * wc[1]
        p3 = cur * wc[3]
        if explicit_ops:
            acc = torch.addcmul(p1, history[:, 0], wc[0]) + torch.addcmul(
                p3, history[:, 2], wc[2]
            )
        else:
            acc = history[:, 0] * wc[0] + p1 + (history[:, 2] * wc[2] + p3)
        if explicit_ops:
            activated = acc / (torch.exp(-acc) + 1.0)
        else:
            activated = (
                acc * torch.sigmoid(acc)
                if kind == "cpu"
                else torch.nn.functional.silu(acc)
            )
        out = activated.bfloat16()
        cv.append(out)
        preacc.append(acc)
        silu_values.append(activated)
        next_history = torch.cat(
            [history[:, 1:], cur.bfloat16().float().unsqueeze(1)], dim=1
        )
        history = torch.where(valid[:, t, None, None], next_history, history)
    convolved = torch.stack(cv, dim=1)
    q, k, val = convolved.view(B, S, 3, N, 128).float().unbind(2)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    fb = prepared["fb"][positions].float().view(B, S, N, 128)
    beta_raw = prepared["beta"][positions].float()
    if explicit_ops:
        neg_alpha = -v["A_log"].float().exp()
        z = neg_alpha.view(1, 1, N, 1) * (fb + v["dt_bias"].float().view(1, 1, N, 128))
        den = torch.exp(z) + 1.0
        decay = torch.exp(
            float(c["lower_bound"]) * torch.div(torch.ones_like(den), den)
        )
        den_beta = torch.exp(-beta_raw) + 1.0
        beta = torch.div(torch.ones_like(den_beta), den_beta)
    else:
        decay = torch.exp(
            float(c["lower_bound"])
            * torch.sigmoid(
                v["A_log"].float().exp().view(1, 1, N, 1)
                * (fb + v["dt_bias"].float().view(1, 1, N, 128))
            )
        )
        beta = beta_raw.sigmoid()
    state = v["checkpoint_state"][slots].float().clone()
    deltas = []
    recurrent = []
    for t in range(S):
        decayed = state * decay[:, t].unsqueeze(-2)
        delta = (val[:, t] - (decayed * k[:, t].unsqueeze(-2)).sum(-1)) * beta[
            :, t
        ].unsqueeze(-1)
        updated = decayed + delta.unsqueeze(-1) * k[:, t].unsqueeze(-2)
        state = torch.where(valid[:, t, None, None, None], updated, state)
        deltas.append(delta)
        recurrent.append((state * q[:, t].unsqueeze(-2)).sum(-1) * float(c["scale"]))
    u = torch.stack(deltas, dim=1)
    recurrent = torch.stack(recurrent, dim=1)
    norm = (
        recurrent
        * torch.rsqrt(
            recurrent.square().mean(-1, keepdim=True) + float(c["rms_norm_eps"])
        )
        * v["output_norm_weight"].float()
    )
    gate_weight = v["output_gate_projection_weight"]
    gate_values = None
    if gate_weight is None:
        gate_a = project_original(
            v["hidden_states"].reshape(total, -1),
            v["output_gate_a_projection_weight"],
            kind,
        )
        gate_values = project_original(
            gate_a, v["output_gate_b_projection_weight"], kind
        )
    outputs = []
    start = 0
    x = v["hidden_states"].reshape(total, v["hidden_states"].shape[-1])
    for b, length in enumerate(c["lengths"]):
        gate = (
            (
                project_original(x[start : start + length], gate_weight, kind)
                if gate_values is None
                else gate_values[start : start + length]
            )
            .view(length, N, 128)
            .float()
            .sigmoid()
        )
        gated = (norm[b, :length] * gate).bfloat16().flatten(1)
        outputs.append(project_original(gated, v["output_projection_weight"], kind))
        start += length
    conv_pool = v["conv_state"].clone()
    up = v["replay_u"].clone()
    kp = v["replay_k"].clone()
    dp = v["replay_decay"].clone()
    conv_pool[slots, :2] = selected
    for t in range(S):
        selected_slots = slots[valid[:, t]]
        mask = valid[:, t]
        conv_pool[selected_slots, 2 + t] = raw[mask, t].bfloat16()
        up[selected_slots, :, t] = u[mask, t]
        kp[selected_slots, :, t] = k[mask, t].half()
        dp[selected_slots, :, t] = decay[mask, t]
    outputs = (torch.cat(outputs).view(v["hidden_states"].shape), conv_pool, up, kp, dp)
    trace = dict(
        qkv_fp32=prepared["raw"],
        fa_fp32=prepared["fa_fp32"],
        fa_bf16=prepared["fa"],
        fb_fp32=prepared["fb_fp32"],
        fb_bf16=prepared["fb"],
        beta_fp32=prepared["beta_fp32"],
        beta_bf16=prepared["beta"],
        convolved=convolved[valid],
        conv_acc_fp32=torch.stack(preacc, 1)[valid],
        silu_fp32=torch.stack(silu_values, 1)[valid],
    )
    return outputs, trace


# arch92 按两个 64 元素分段执行归约，保持向量计算的舍入边界。
def _half_sum(value):
    """Two 64-lane reductions, then an FP32 addition."""
    return value[..., :64].sum(-1, keepdim=True) + value[..., 64:].sum(-1, keepdim=True)


def _folded_dot(state, vector):
    """Multiply the high half, multiply-add the low half, then reduce 64 lanes."""
    high = state[..., 64:] * vector[..., 64:].unsqueeze(-2)
    return torch.addcmul(high, state[..., :64], vector[..., :64].unsqueeze(-2)).sum(-1)


def _sigmoid(value):
    denominator = torch.exp(-value) + 1.0
    return torch.div(torch.ones_like(denominator), denominator)


@torch.no_grad()
def evaluate_arch92(prepared):
    v, c, kind = prepared["a"], prepared["c"], prepared["kind"]
    dev = v["hidden_states"].device
    batch, heads = c["B"], c["N"]
    width, steps = heads * 128, max(c["lengths"])
    total = sum(c["lengths"])
    lengths = torch.tensor(c["lengths"], device=dev, dtype=torch.long)
    prefix = torch.cat(
        (torch.zeros(1, device=dev, dtype=torch.long), lengths.cumsum(0))
    )
    times = torch.arange(steps, device=dev)
    valid = times.unsqueeze(0) < lengths.unsqueeze(1)
    positions = (prefix[:-1, None] + times).clamp(max=total - 1)
    slots = v["state_indices"].long()
    offsets = (v["conv_num_accepted_tokens"].long() - 1).clamp(min=0)
    wc = v["conv1d_weight"]
    if tuple(wc.shape) != (4, 3 * width):
        if wc.ndim == 3:
            wc = wc[:, None, :, :].expand(3, heads, 4, 128)
        wc = wc.permute(2, 0, 1, 3).reshape(4, 3 * width).contiguous()
    wc = wc.float()
    history = (
        v["conv_state"][slots[:, None], offsets[:, None] + torch.arange(3, device=dev)]
        .float()
        .clone()
    )
    selected = history[:, 1:3].bfloat16().clone()
    raw = prepared["raw"][positions]
    convolved, preacc, silu_values = [], [], []
    for token in range(steps):
        current = raw[:, token]
        acc01 = torch.addcmul(history[:, 1] * wc[1], history[:, 0], wc[0])
        acc23 = torch.addcmul(current * wc[3], history[:, 2], wc[2])
        acc = acc01 + acc23
        activated = acc / (torch.exp(-acc) + 1.0)
        convolved.append(activated.bfloat16())
        preacc.append(acc)
        silu_values.append(activated)
        next_history = torch.cat(
            (history[:, 1:], current.bfloat16().float().unsqueeze(1)), dim=1
        )
        history = torch.where(valid[:, token, None, None], next_history, history)
    convolved = torch.stack(convolved, dim=1)
    q, k, value = convolved.view(batch, steps, 3, heads, 128).float().unbind(2)
    q = torch.div(q, torch.sqrt(_half_sum(q.square()) + 1e-6)) * float(c["scale"])
    k = torch.div(k, torch.sqrt(_half_sum(k.square()) + 1e-6))
    fb = prepared["fb"][positions].float().view(batch, steps, heads, 128)
    negative_alpha = -v["A_log"].float().exp()
    gate_logit = negative_alpha.view(1, 1, heads, 1) * (
        fb + v["dt_bias"].float().view(1, 1, heads, 128)
    )
    gate_denominator = torch.exp(gate_logit) + 1.0
    decay = torch.exp(
        torch.div(torch.ones_like(gate_denominator), gate_denominator)
        * float(c["lower_bound"])
    )
    beta = _sigmoid(prepared["beta"][positions].float())
    state = v["checkpoint_state"][slots].float().clone()
    deltas, recurrent = [], []
    for token in range(steps):
        decay_key = decay[:, token] * k[:, token]
        delta = (value[:, token] - _folded_dot(state, decay_key)) * beta[
            :, token
        ].unsqueeze(-1)
        updates = delta.unsqueeze(-1) * k[:, token].unsqueeze(-2)
        updated = torch.addcmul(updates, state, decay[:, token].unsqueeze(-2))
        deltas.append(delta)
        recurrent.append(_folded_dot(updated, q[:, token]))
        state = torch.where(valid[:, token, None, None, None], updated, state)
    u = torch.stack(deltas, dim=1)
    recurrent = torch.stack(recurrent, dim=1)
    mean_square = _half_sum(recurrent.square()) * (1.0 / 128)
    root = torch.sqrt(mean_square + float(c["rms_norm_eps"]))
    inverse_rms = torch.div(torch.ones_like(root), root)
    normalized = (recurrent * inverse_rms) * v["output_norm_weight"].float()

    def mm(left, right):
        return tile_fullk_mm(left, right, m=128, n=128, device_kind=kind, vector_num=1)

    # Gate and output projections also follow the global padded M dimension,
    # rather than starting a new GEMM at each sequence boundary.
    gate32 = mm(
        v["hidden_states"].reshape(total, 7168), v["output_gate_projection_weight"]
    )
    gate = _sigmoid(gate32.bfloat16().float().view(total, heads, 128))
    gated = (normalized[valid] * gate).bfloat16().flatten(1)
    output = mm(gated, v["output_projection_weight"]).bfloat16()
    conv = v["conv_state"].clone()
    up, kp, dp = (v[name].clone() for name in ("replay_u", "replay_k", "replay_decay"))
    conv[slots, :2] = selected
    for token in range(steps):
        mask = valid[:, token]
        chosen = slots[mask]
        conv[chosen, 2 + token] = raw[mask, token].bfloat16()
        up[chosen, :, token] = u[mask, token]
        kp[chosen, :, token] = k[mask, token].half()
        dp[chosen, :, token] = decay[mask, token]
    outputs = (output.view(v["hidden_states"].shape), conv, up, kp, dp)
    trace = dict(
        qkv_fp32=prepared["raw"],
        fa_fp32=prepared["fa_fp32"],
        fa_bf16=prepared["fa"],
        fb_fp32=prepared["fb_fp32"],
        fb_bf16=prepared["fb"],
        beta_fp32=prepared["beta_fp32"],
        beta_bf16=prepared["beta"],
        conv_acc_fp32=torch.stack(preacc, 1)[valid],
        silu_fp32=torch.stack(silu_values, 1)[valid],
        convolved=convolved[valid],
        gate_fp32=gate32,
    )
    return outputs, trace


@torch.no_grad()
def run_aligned(
    hidden_states,
    qkv_projection_weight,
    decay_projection_a_weight,
    decay_projection_b_weight,
    beta_projection_weight,
    output_gate_projection_weight,
    output_norm_weight,
    output_projection_weight,
    conv1d_weight,
    conv_state,
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    state_indices,
    conv_num_accepted_tokens,
    A_log,
    dt_bias,
    scale=128**-0.5,
    lower_bound=-5.0,
    rms_norm_eps=1e-5,
    cu_seqlens=None,
    output_gate_a_projection_weight=None,
    output_gate_b_projection_weight=None,
    *,
    device_kind,
    architecture="arch35",
    reference_cores=0,
):
    """Compute independent five-output references; never accept DUT captures."""
    a = locals().copy()
    a.pop("device_kind")
    a.pop("architecture")
    a.pop("reference_cores")
    # TTK Promote can widen floating inputs; recover their declared ABI dtypes.
    bf16 = (
        "hidden_states",
        "qkv_projection_weight",
        "decay_projection_a_weight",
        "decay_projection_b_weight",
        "beta_projection_weight",
        "output_gate_projection_weight",
        "output_gate_a_projection_weight",
        "output_gate_b_projection_weight",
        "output_projection_weight",
        "conv1d_weight",
        "conv_state",
    )
    for name in bf16:
        if a[name] is not None:
            a[name] = a[name].to(torch.bfloat16)
    for name in (
        "output_norm_weight",
        "checkpoint_state",
        "replay_u",
        "replay_decay",
        "A_log",
        "dt_bias",
    ):
        a[name] = a[name].to(torch.float32)
    a["replay_k"] = a["replay_k"].to(torch.float16)
    if cu_seqlens is None:
        lengths = [hidden_states.shape[1]] * state_indices.numel()
    else:
        prefix = cu_seqlens.detach().cpu().tolist()
        lengths = [b - a for a, b in zip(prefix, prefix[1:])]
    c = dict(
        H=hidden_states.shape[-1],
        cores=reference_cores,
        low_rank_gate=output_gate_projection_weight is None,
        B=len(lengths),
        N=beta_projection_weight.shape[0],
        lengths=lengths,
        scale=scale,
        lower_bound=lower_bound,
        rms_norm_eps=rms_norm_eps,
    )
    prepared = prepare(a, c, device_kind, architecture)
    if architecture == "arch92":
        out, _ = evaluate_arch92(prepared)
    else:
        out, _ = evaluate(prepared, explicit_ops=True)
    return out


def run_fp32(*args, architecture=None, **kwargs):
    if architecture is None:
        architecture = os.environ.get("KDA_ARCH", "arch35")
    with torch.device("cpu"):
        if architecture in ("arch35", "arch92"):
            return run_aligned(
                *args,
                **kwargs,
                device_kind="cpu",
                architecture=architecture,
            )
        return _run_fp32(*args, **kwargs)
