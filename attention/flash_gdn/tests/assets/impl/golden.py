# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unified FlashGDN high-precision golden (CPU/GPU/NPU) and vectorized NPU-chunk peer.

- High-precision golden (``kind="high_precision"``):
  - CPU / CUDA: FP64 chunked scalar-gate recurrence with exact independent interval
    decay accumulation and ``torch.linalg.solve_triangular``.
  - NPU (``GDN_GOLDEN_DEVICE=npu``): FP32 chunked recurrence using exact 6-step
    batched FP32 matmul triangular inverse (Ascend950 Cube does not support FP64).
  - Unconditionally preserves promoted output precision (``out``/``chunk_states``
    in FP32, ``final_state`` in FP64 for FP32/default state or FP32 for BF16 state)
    even when TTK invokes ``golden()`` without ``--golden-mode Promote``.
- Mixed-precision peer (``kind="npu_chunk"``):
  - Vectorized chunk algebra modeling FP32 vector gates/carry, BF16 Cube operands
    and GM handoffs, and FP16 16->32->64 Neumann inverse blocks.
- Both paths chunk long sequences into bounded chunk groups (``CHUNK_GROUP_SIZE``)
  and batch equal-length non-TND sequences (``PUBLIC_BATCH_CHUNK``) for speed and
  bounded memory.
"""

import os

import torch
import torch.nn.functional as F

from . import fla_adapter as fla_mod
from . import inputs as inputs_mod
from . import output_contract

CHUNK_SIZE = 64
REFERENCE_BLOCK_SIZE = 16
CHUNK_GROUP_SIZE = 128
PUBLIC_BATCH_CHUNK = 1024
PERSISTENT_TEMPLATE_ID = 2


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def _fp16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


def resolve_golden_device(device_mode=None, *, backend=None, tensor=None):
    """Resolve execution device across CPU, GPU (CUDA), and NPU.

    Priority:
    1. Explicit ``device_mode`` argument or ``GDN_GOLDEN_DEVICE`` env var
       (``cpu``, ``gpu``/``cuda``/``cuda:N``, ``npu``/``npu:N``, ``auto``).
    2. Input tensor device when already on CUDA or NPU.
    3. TTK ``backend`` hint (``cuda``/``gpu`` -> CUDA, ``npu`` -> NPU, ``cpu`` -> CPU).
    4. Default ``cpu``.
    """
    raw = (
        device_mode if device_mode is not None else os.environ.get("GDN_GOLDEN_DEVICE")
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
                    f"FlashGDN golden requested device {raw!r}, but CUDA is unavailable"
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
                    f"FlashGDN golden requested device {raw!r}, but torch.npu is unavailable"
                )
            return torch.device(mode)
        raise ValueError(
            f"Unsupported FlashGDN golden device_mode {raw!r}; "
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


def _invert_unit_lower_triangular_fp32(strict_lower: torch.Tensor) -> torch.Tensor:
    """Exact FP32 inverse of ``I + T`` for 64x64 strictly lower-triangular ``T``.

    Uses ``(I - T)(I + T^2)(I + T^4)(I + T^8)(I + T^16)(I + T^32)`` (exact since
    ``T^64 = 0``), relying purely on batched FP32 matmul so NPU execution never
    depends on ``torch.linalg.solve_triangular``.
    """
    n = strict_lower.shape[-1]
    identity = torch.eye(n, dtype=torch.float32, device=strict_lower.device)
    inv = identity - strict_lower
    power = strict_lower @ strict_lower
    step = 2
    while step < n:
        inv = inv @ (identity + power)
        power = power @ power
        step *= 2
    return inv


def _causal_product_npu(
    left: torch.Tensor,
    right: torch.Tensor,
    cumulative: torch.Tensor,
    diagonal: int,
) -> torch.Tensor:
    """Vectorized 16-row reference-panel causal product for ``(..., 64, D)`` operands."""
    batch_shape = left.shape[:-2]
    result = torch.zeros(
        *batch_shape, CHUNK_SIZE, CHUNK_SIZE, dtype=torch.float32, device=left.device
    )
    for row_start in range(0, CHUNK_SIZE, REFERENCE_BLOCK_SIZE):
        row_end = row_start + REFERENCE_BLOCK_SIZE
        reference = cumulative[..., row_start : row_start + 1]
        lhs = _bf16(
            left[..., row_start:row_end, :]
            * (cumulative[..., row_start:row_end] - reference).exp()[..., None]
        )
        for col_start in range(0, row_end, REFERENCE_BLOCK_SIZE):
            col_end = col_start + REFERENCE_BLOCK_SIZE
            if col_start == row_start:
                for row in range(row_start, row_end):
                    decay = (
                        cumulative[..., row : row + 1]
                        - cumulative[..., row_start : row + 1]
                    ).exp()
                    rhs = _bf16(right[..., row_start : row + 1, :] * decay[..., None])
                    result[..., row : row + 1, row_start : row + 1] = _bf16(
                        left[..., row : row + 1, :]
                    ) @ rhs.transpose(-1, -2)
            else:
                rhs = _bf16(
                    right[..., col_start:col_end, :]
                    * (reference - cumulative[..., col_start:col_end]).exp()[..., None]
                )
                result[..., row_start:row_end, col_start:col_end] = lhs @ rhs.transpose(
                    -1, -2
                )
    return result.tril(diagonal)


def _neumann_inverse_npu(negative_lower: torch.Tensor) -> torch.Tensor:
    """Vectorized finite Neumann inverse with FP16 16->32->64 block handoffs."""
    result = torch.zeros_like(negative_lower, dtype=torch.float32)
    eye16 = torch.eye(16, dtype=torch.float32, device=negative_lower.device)
    for start in range(0, CHUNK_SIZE, 16):
        sl = slice(start, start + 16)
        block = _fp16(negative_lower[..., sl, sl])
        inverse = eye16 + block
        power = block @ block
        inverse = inverse + _fp16(inverse) @ _fp16(power)
        power = _fp16(power) @ _fp16(power)
        inverse = inverse + _fp16(inverse) @ _fp16(power)
        power = _fp16(power) @ _fp16(power)
        inverse = inverse + _fp16(inverse) @ _fp16(power)
        result[..., sl, sl] = inverse
    for start in range(0, CHUNK_SIZE, 32):
        even, odd = slice(start, start + 16), slice(start + 16, start + 32)
        tmp = _fp16(negative_lower[..., odd, even]) @ _fp16(result[..., even, even])
        result[..., odd, even] = _fp16(result[..., odd, odd]) @ _fp16(tmp)
    even, odd = slice(0, 32), slice(32, 64)
    tmp = _fp16(negative_lower[..., odd, even]) @ _fp16(result[..., even, even])
    result[..., odd, even] = _fp16(result[..., odd, odd]) @ _fp16(tmp)
    return _bf16(result)


def _run_chunk_group_high_precision(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    scale: float,
    *,
    collect_chunks: bool,
):
    """Run high-precision chunked GDN recurrence on ``[B, Hv, G, C, D]`` chunk group.

    ``state`` is ``[B, Hv, Dv, Dk]``. Uses FP64 on CPU/CUDA and FP32 + exact
    6-step matmul inverse on NPU. Supports any chunk length ``1 <= C <= 64``.
    """
    device = q.device
    work_dtype = q.dtype
    batch, heads, group_chunks, c_len, dim_v = v.shape
    dim_k = q.shape[-1]

    positions = torch.arange(c_len, device=device)
    previous = positions[:, None] > positions[None, :]
    # Sum decay from j+1 to i independently for each column j so a large
    # negative gate (e.g. -1e18) never cancels subsequent small decays.
    interval_gates = torch.where(previous, g.unsqueeze(-1), 0.0)
    decay = interval_gates.cumsum(dim=-2).exp().tril()
    prefix_decay = g.cumsum(dim=-1).exp().unsqueeze(-1)  # [B, Hv, G, C, 1]

    beta_col = beta.unsqueeze(-1)
    lower = (beta_col * (k @ k.transpose(-1, -2)) * decay).tril(-1)
    if device.type in ("npu", "privateuseone"):
        inverse = _invert_unit_lower_triangular_fp32(lower)
        u_pre = inverse @ (beta_col * v)
        w = inverse @ (beta_col * prefix_decay * k)
    else:
        eye = torch.eye(c_len, dtype=work_dtype, device=device)
        system = eye + lower
        rhs = torch.cat([beta_col * v, beta_col * prefix_decay * k], dim=-1)
        solved = torch.linalg.solve_triangular(
            system, rhs, upper=False, unitriangular=True
        )
        u_pre, w = solved[..., :dim_v], solved[..., dim_v:]

    attention = (q @ k.transpose(-1, -2)) * decay
    restored_keys = decay[..., -1, :, None] * k
    gamma_end = prefix_decay[..., -1, :]  # [B, Hv, G, 1]

    residuals = torch.empty_like(u_pre)
    o_state = torch.empty_like(u_pre)
    chunk_entries = (
        torch.empty(
            batch, heads, group_chunks, dim_v, dim_k, dtype=work_dtype, device=device
        )
        if collect_chunks
        else None
    )

    cur = state
    for ci in range(group_chunks):
        if collect_chunks:
            chunk_entries[:, :, ci] = cur
        incoming = cur.transpose(-1, -2)  # [B, Hv, Dk, Dv]
        res_c = u_pre[:, :, ci] - w[:, :, ci] @ incoming
        o_c = prefix_decay[:, :, ci] * (q[:, :, ci] @ incoming)
        cur = (
            gamma_end[:, :, ci].unsqueeze(-1) * cur
            + res_c.transpose(-1, -2) @ restored_keys[:, :, ci]
        )
        residuals[:, :, ci] = res_c
        o_state[:, :, ci] = o_c

    out = scale * (o_state + attention @ residuals)
    return out, cur, chunk_entries


def _run_chunk_group_npu_peer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    scale: float,
    *,
    collect_chunks: bool,
    direct_u: bool = False,
):
    """Run vectorized mixed-precision BF16/FP16 chunk peer on ``[B, Hv, G, 64, D]``."""
    device = q.device
    batch, heads, group_chunks, _, dim_v = v.shape
    dim_k = q.shape[-1]

    cumulative = g.cumsum(dim=-1)
    gamma = cumulative.exp()
    lower = _causal_product_npu(k, k, cumulative, -1) * beta[..., None]
    inverse = _neumann_inverse_npu(_fp16(-lower))
    u_pre_raw = inverse @ _bf16(beta[..., None] * v)
    u_pre = u_pre_raw if direct_u else _bf16(u_pre_raw)
    w = _bf16(inverse @ _bf16((beta * gamma)[..., None] * k))
    q_decayed = _bf16(q * (gamma * scale)[..., None])
    restored_k = _bf16(k * (cumulative[..., -1:] - cumulative).exp()[..., None])
    attention = _bf16(_causal_product_npu(q * scale, k, cumulative, 0))
    gamma_end = gamma[..., -1]  # [B, Hv, G]

    residuals = torch.empty_like(u_pre)
    o_state = torch.empty_like(u_pre)
    chunk_entries = (
        torch.empty(
            batch, heads, group_chunks, dim_v, dim_k, dtype=torch.float32, device=device
        )
        if collect_chunks
        else None
    )

    cur = state
    for ci in range(group_chunks):
        if collect_chunks:
            chunk_entries[:, :, ci] = cur
        state_op = _bf16(cur).transpose(-1, -2)
        res_c = _bf16(u_pre[:, :, ci] - w[:, :, ci] @ state_op)
        o_c = q_decayed[:, :, ci] @ state_op
        cur = (
            cur * gamma_end[:, :, ci, None, None]
            + res_c.transpose(-1, -2) @ restored_k[:, :, ci]
        )
        residuals[:, :, ci] = res_c
        o_state[:, :, ci] = o_c

    out = _bf16(o_state + attention @ residuals)
    return out, cur, chunk_entries


def _run_batched_sequences(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float,
    *,
    kind: str,
    collect_chunks: bool,
    direct_u: bool = False,
):
    """Run chunked recurrence on ``[B, Hv, S, D]`` equal-length sequences."""
    batch, heads, seq_len, dim_v = v.shape
    dim_k = q.shape[-1]

    out_parts = []
    chunk_parts = [] if collect_chunks else None
    cur_state = initial_state.clone()

    if kind == "high_precision":
        full_chunks = seq_len // CHUNK_SIZE
        full_tokens = full_chunks * CHUNK_SIZE
        if full_chunks > 0:
            q_c = q[:, :, :full_tokens].reshape(
                batch, heads, full_chunks, CHUNK_SIZE, dim_k
            )
            k_c = k[:, :, :full_tokens].reshape(
                batch, heads, full_chunks, CHUNK_SIZE, dim_k
            )
            v_c = v[:, :, :full_tokens].reshape(
                batch, heads, full_chunks, CHUNK_SIZE, dim_v
            )
            g_c = g[:, :, :full_tokens].reshape(batch, heads, full_chunks, CHUNK_SIZE)
            b_c = beta[:, :, :full_tokens].reshape(
                batch, heads, full_chunks, CHUNK_SIZE
            )
            for c0 in range(0, full_chunks, CHUNK_GROUP_SIZE):
                c1 = min(c0 + CHUNK_GROUP_SIZE, full_chunks)
                out_grp, cur_state, h_grp = _run_chunk_group_high_precision(
                    q_c[:, :, c0:c1],
                    k_c[:, :, c0:c1],
                    v_c[:, :, c0:c1],
                    g_c[:, :, c0:c1],
                    b_c[:, :, c0:c1],
                    cur_state,
                    scale,
                    collect_chunks=collect_chunks,
                )
                out_parts.append(
                    out_grp.reshape(batch, heads, (c1 - c0) * CHUNK_SIZE, dim_v)
                )
                if collect_chunks:
                    chunk_parts.append(h_grp)
        rem = seq_len - full_tokens
        if rem > 0:
            out_tail, cur_state, h_tail = _run_chunk_group_high_precision(
                q[:, :, full_tokens:].unsqueeze(2),
                k[:, :, full_tokens:].unsqueeze(2),
                v[:, :, full_tokens:].unsqueeze(2),
                g[:, :, full_tokens:].unsqueeze(2),
                beta[:, :, full_tokens:].unsqueeze(2),
                cur_state,
                scale,
                collect_chunks=collect_chunks,
            )
            out_parts.append(out_tail[:, :, 0])
            if collect_chunks:
                chunk_parts.append(h_tail)
        out_full = torch.cat(out_parts, dim=2)
        chunk_full = torch.cat(chunk_parts, dim=2) if collect_chunks else None
        return out_full, cur_state, chunk_full

    pad = (-seq_len) % CHUNK_SIZE
    total_chunks = (seq_len + pad) // CHUNK_SIZE
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))

    q_c = q.reshape(batch, heads, total_chunks, CHUNK_SIZE, dim_k)
    k_c = k.reshape(batch, heads, total_chunks, CHUNK_SIZE, dim_k)
    v_c = v.reshape(batch, heads, total_chunks, CHUNK_SIZE, dim_v)
    g_c = g.reshape(batch, heads, total_chunks, CHUNK_SIZE)
    b_c = beta.reshape(batch, heads, total_chunks, CHUNK_SIZE)

    for c0 in range(0, total_chunks, CHUNK_GROUP_SIZE):
        c1 = min(c0 + CHUNK_GROUP_SIZE, total_chunks)
        out_grp, cur_state, h_grp = _run_chunk_group_npu_peer(
            q_c[:, :, c0:c1],
            k_c[:, :, c0:c1],
            v_c[:, :, c0:c1],
            g_c[:, :, c0:c1],
            b_c[:, :, c0:c1],
            cur_state,
            scale,
            collect_chunks=collect_chunks,
            direct_u=direct_u,
        )
        out_parts.append(out_grp.reshape(batch, heads, (c1 - c0) * CHUNK_SIZE, dim_v))
        if collect_chunks:
            chunk_parts.append(h_grp)

    out_full = torch.cat(out_parts, dim=2)[:, :, :seq_len, :]
    chunk_full = torch.cat(chunk_parts, dim=2) if collect_chunks else None
    return out_full, cur_state, chunk_full


def _preprocess_batch(q, k, v, g, beta, a_log, bias, c, f, *, kind, work_dtype):
    """Apply GDN in-kernel L2Norm / gate / beta-sigmoid / GQA repeat on ``[B, H, S, ...]``."""
    q = q.to(work_dtype)
    k = k.to(work_dtype)
    v = v.to(work_dtype)
    g = g.to(work_dtype)
    beta = beta.to(work_dtype)

    if f["use_qk_l2norm_in_kernel"]:
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        if kind == "npu_chunk":
            q = _bf16(q)
            k = _bf16(k)

    if f["use_gate_in_kernel"]:
        a = a_log.to(work_dtype)[None, :, None]
        if c["dt_bias_mode"] != "none":
            g = g + bias.to(work_dtype)[None, :, None]
        g = -a.exp() * F.softplus(g)

    if f["use_beta_sigmoid_in_kernel"]:
        beta = beta.sigmoid() * (2.0 if f["allow_neg_eigval"] else 1.0)

    group = c["nheads_v"] // c["nheads_qk"]
    if group > 1:
        q = q.repeat_interleave(group, dim=1)
        k = k.repeat_interleave(group, dim=1)
    return q, k, v, g, beta


def _is_persistent_template(raw_metadata):
    if inputs_mod.is_placeholder_metadata(raw_metadata):
        return False
    if raw_metadata.numel() <= inputs_mod.HEADER_TEMPLATE:
        return False
    return (
        int(raw_metadata[inputs_mod.HEADER_TEMPLATE].item()) == PERSISTENT_TEMPLATE_ID
    )


def _promoted_final_dtype(c, raw_v, raw_initial):
    """Determine promoted high-precision dtype for ``final_state`` without losing precision.

    Handles both TTK ``--golden-mode Promote`` (where inputs were pre-promoted:
    bf16->fp32, fp32->fp64) and unpromoted invocations (e.g. CI ``ops_st_test.sh``).
    """
    if not c["has_initial_state"]:
        return torch.float64
    if raw_initial is None:
        return torch.float64
    if raw_initial.dtype == torch.bfloat16:
        return torch.float32
    if raw_initial.dtype == torch.float64:
        return torch.float64
    # raw_initial.dtype == torch.float32:
    # If raw_v was pre-promoted to float32, original initial_state was bfloat16 -> keep float32.
    # If raw_v is still bfloat16, original initial_state was float32 -> promote to float64.
    return torch.float32 if raw_v.dtype == torch.float32 else torch.float64


@torch.no_grad()
def reference(
    inputs,
    c,
    kind="high_precision",
    *,
    device_mode=None,
    backend=None,
    promote_low_precision=None,
):
    """Compute public 3-slot ``(out, final_state, chunk_states)`` reference on CPU/GPU/NPU."""
    if kind not in ("high_precision", "npu_chunk"):
        raise ValueError(f"Unsupported reference kind: {kind!r}")
    if promote_low_precision is None:
        promote_low_precision = kind == "high_precision"

    raw_v = inputs[2]
    raw_metadata = inputs[5] if len(inputs) > 5 else None
    raw_initial = inputs[6] if len(inputs) > 6 else None
    if raw_metadata is not None:
        inputs_mod.validate_metadata(raw_metadata)

    full_inputs = inputs_mod.materialize_optional_inputs(inputs, c)
    f = inputs_mod.effective(c)
    device = resolve_golden_device(
        device_mode=device_mode, backend=backend, tensor=full_inputs[0]
    )
    work_dtype = (
        torch.float32
        if (kind == "npu_chunk" or device.type in ("npu", "privateuseone"))
        else torch.float64
    )
    persistent = kind == "npu_chunk" and _is_persistent_template(raw_metadata)
    direct_u = persistent and not c["inference"]

    q, k, v, g, beta = [x.detach().to(device=device) for x in full_inputs[:5]]
    initial, a_log, bias = [x.detach().to(device=device) for x in full_inputs[6:9]]

    b, hv, s = c["batch_size"], c["nheads_v"], c["seqlens"]
    dqk, dv = c["headdim_qk"], c["headdim_v"]
    packed = c["layout"] == "TND"
    scale = dqk**-0.5 if f["scale"] is None else float(f["scale"])
    want_final = bool(f["output_final_state"])
    want_chunks = inputs_mod.chunk_states_enabled(c)
    out_shape, final_shape, chunk_shape = output_contract.public_shapes(c)

    if promote_low_precision:
        out_dtype = torch.float32
        chunk_dtype = torch.float32
        final_dtype = _promoted_final_dtype(c, raw_v, raw_initial)
    else:
        out_dtype = torch.bfloat16
        chunk_dtype = torch.bfloat16
        final_dtype = (
            getattr(torch, c["initial_state_dtype"])
            if c["has_initial_state"]
            else torch.float32
        )

    valid_lengths = c["valid_lengths"]
    # Fast equal-length batched path for non-TND full-length batches.
    if not packed and len(set(valid_lengths)) == 1 and valid_lengths[0] == s:
        out = torch.zeros(out_shape, dtype=out_dtype, device="cpu")
        final = (
            torch.zeros(final_shape, dtype=final_dtype, device="cpu")
            if want_final
            else None
        )
        chunks = (
            torch.zeros(chunk_shape, dtype=chunk_dtype, device="cpu")
            if want_chunks
            else None
        )
        for b0 in range(0, b, PUBLIC_BATCH_CHUNK):
            b1 = min(b0 + PUBLIC_BATCH_CHUNK, b)
            if c["layout"] == "BSND":
                qb = q[b0:b1].transpose(1, 2)
                kb = k[b0:b1].transpose(1, 2)
                vb = v[b0:b1].transpose(1, 2)
            else:
                qb, kb, vb = q[b0:b1], k[b0:b1], v[b0:b1]
            gb = g[b0:b1].transpose(1, 2)
            bb = beta[b0:b1].transpose(1, 2)
            qb, kb, vb, gb, bb = _preprocess_batch(
                qb, kb, vb, gb, bb, a_log, bias, c, f, kind=kind, work_dtype=work_dtype
            )
            h0 = (
                initial[b0:b1].to(work_dtype)
                if c["has_initial_state"]
                else torch.zeros(b1 - b0, hv, dv, dqk, dtype=work_dtype, device=device)
            )
            ob, sb, cb = _run_batched_sequences(
                qb,
                kb,
                vb,
                gb,
                bb,
                h0,
                scale,
                kind=kind,
                collect_chunks=want_chunks,
                direct_u=direct_u,
            )
            # ob is [B_chunk, Hv, S, Dv] -> public out is [B_chunk, S, Hv, Dv]
            out[b0:b1] = ob.transpose(1, 2).detach().cpu().to(out_dtype)
            if want_final:
                final[b0:b1] = sb.detach().cpu().to(final_dtype)
            if want_chunks:
                # cb is [B_chunk, Hv, C, Dv, Dk] -> public chunks is [B_chunk, C, Hv, Dv, Dk]
                chunks[b0:b1] = cb.transpose(1, 2).detach().cpu().to(chunk_dtype)
        return (out, final, chunks)

    # General variable-length / TND / padded path.
    out = torch.zeros(out_shape, dtype=out_dtype, device="cpu")
    final = (
        torch.zeros(final_shape, dtype=final_dtype, device="cpu")
        if want_final
        else None
    )
    chunks = (
        torch.zeros(chunk_shape, dtype=chunk_dtype, device="cpu")
        if want_chunks
        else None
    )
    seq_lists = [
        list(inputs_mod.sequences(x, c, scalar=i >= 3))
        for i, x in enumerate((q, k, v, g, beta))
    ]
    for bi, n in enumerate(valid_lengths):
        # [n, H, (D)] -> [1, H, n, (D)]
        qs, ks, vs = [xs[bi].transpose(0, 1).unsqueeze(0) for xs in seq_lists[:3]]
        gs, bs = [xs[bi].transpose(0, 1).unsqueeze(0) for xs in seq_lists[3:5]]
        qs, ks, vs, gs, bs = _preprocess_batch(
            qs, ks, vs, gs, bs, a_log, bias, c, f, kind=kind, work_dtype=work_dtype
        )
        h0 = (
            initial[bi : bi + 1].to(work_dtype)
            if c["has_initial_state"]
            else torch.zeros(1, hv, dv, dqk, dtype=work_dtype, device=device)
        )
        ob, sb, cb = _run_batched_sequences(
            qs,
            ks,
            vs,
            gs,
            bs,
            h0,
            scale,
            kind=kind,
            collect_chunks=want_chunks,
            direct_u=direct_u,
        )
        # ob[0]: [Hv, n, Dv] -> [n, Hv, Dv]
        ob_cpu = ob[0].transpose(0, 1).detach().cpu().to(out_dtype)
        if packed:
            out[c["cu"][bi] : c["cu"][bi + 1]] = ob_cpu
        else:
            out[bi, :n] = ob_cpu
        if want_final:
            final[bi] = sb[0].detach().cpu().to(final_dtype)
        if want_chunks:
            # cb[0]: [Hv, C_b, Dv, Dk] -> [C_b, Hv, Dv, Dk]
            cb_cpu = cb[0].transpose(0, 1).detach().cpu().to(chunk_dtype)
            count = cb_cpu.shape[0]
            if packed:
                base = output_contract.chunk_base(c["cu"][bi], bi)
                chunks[base : base + count] = cb_cpu
            else:
                chunks[bi, :count] = cb_cpu
    return (out, final, chunks)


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
    scale=None,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    layout="TND",
    **kwargs,
):
    """High-precision reference for ``torch.ops.cann_ops_transformer.flash_gdn``."""
    from .npu_preprocess import reset_mode, set_active_case

    reset_mode()
    _, inputs, config = inputs_mod.extract_op_inputs_and_config(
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
        layout=layout,
        extra_kwargs=kwargs,
    )
    set_active_case(config)
    return reference(
        inputs,
        config,
        kind="high_precision",
        device_mode=kwargs.get("device_mode"),
        backend=kwargs.get("backend"),
        promote_low_precision=True,
    )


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
    scale=None,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    layout="TND",
    **kwargs,
):
    """Three-slot third-party peer for ``torch.ops.cann_ops_transformer.flash_gdn``."""
    _, inputs, config = inputs_mod.extract_op_inputs_and_config(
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
        layout=layout,
        extra_kwargs=kwargs,
    )
    if fla_mod.enabled():
        return fla_mod.FLAThirdParty().forward_public(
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
            scale=scale,
            output_final_state=output_final_state,
            return_intermediate_states=return_intermediate_states,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            disable_recompute=disable_recompute,
            layout=layout,
            **kwargs,
        )
    return reference(
        inputs,
        config,
        kind="npu_chunk",
        device_mode=kwargs.get("device_mode"),
        backend=kwargs.get("backend"),
        promote_low_precision=False,
    )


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
    """Golden for ``spec.flash_gdn`` adapter suites."""
    cu_seqlens_cpu, seqused = inputs_mod.normalize_length_args(cu_seqlens_cpu, seqused)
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
    if c["suite"] in (
        "meta",
        "meta_negative",
        "negative",
        "length_contents",
        "autograd_guard",
    ):
        return [torch.ones(1, dtype=torch.bool)]
    pub = reference(
        inputs,
        c,
        kind="high_precision",
        device_mode=kwargs.get("device_mode"),
        backend=kwargs.get("backend"),
        promote_low_precision=True,
    )
    return output_contract.pack(pub, c)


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
    """Third-party peer for ``spec.flash_gdn`` adapter suites."""
    cu_seqlens_cpu, seqused = inputs_mod.normalize_length_args(cu_seqlens_cpu, seqused)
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
    if c["suite"] in (
        "meta",
        "meta_negative",
        "negative",
        "length_contents",
        "autograd_guard",
    ):
        return [torch.ones(1, dtype=torch.bool)]
    if fla_mod.enabled():
        pub = fla_mod.FLAThirdParty().forward_public(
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
        return output_contract.pack(pub, c)
    pub = reference(
        inputs,
        c,
        kind="npu_chunk",
        device_mode=kwargs.get("device_mode"),
        backend=kwargs.get("backend"),
        promote_low_precision=False,
    )
    return output_contract.pack(pub, c)
