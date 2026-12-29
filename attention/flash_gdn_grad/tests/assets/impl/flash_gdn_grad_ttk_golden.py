# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU implementations for ``flash_gdn_grad`` (TTK golden and peer).

Two independent reference paths:

``golden``
    FP64 recurrence plus PyTorch autograd — the device-independent truth.

``bf16_peer``
    CPU 参考实现按块执行反向计算，缓存和矩阵乘操作数使用 BF16，累加使用 FP32。

Both return the operator's output order::

    (dq, dk, dv, dh0, dg, dbeta, dA_log, ddt_bias)
"""

from __future__ import annotations

import json
import math
import time

import torch
from torch.utils.checkpoint import checkpoint

__all__ = ["bf16_peer", "golden"]

CHUNK_SIZE = 64
_LAYOUTS = ("BSND", "BNSD", "TND")


class _GoldenProgress:
    """Throttled CPU golden progress; no tensor synchronization is needed."""

    def __init__(self, total):
        self.total = total
        self.done = 0
        self.start = self.last_log = time.monotonic()
        self.next_percent = 0.0
        self.last_done = -1
        self.update(0, force=True)

    @staticmethod
    def duration(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"

    def update(self, count, force=False):
        self.done += count
        if self.done == self.last_done:
            return
        now = time.monotonic()
        percent = (
            100.0 if self.total == 0 else min(100.0, 100.0 * self.done / self.total)
        )
        if not force and self.done < self.total:
            if percent < self.next_percent and now - self.last_log < 30.0:
                return
        elapsed = now - self.start
        eta = (
            self.duration(elapsed * (self.total - self.done) / self.done)
            if 0 < self.done < self.total
            else "00:00:00"
            if self.done >= self.total
            else "--:--:--"
        )
        filled = min(20, int(percent / 5.0))
        print(
            f"[CPU Golden] recurrence [{'#' * filled}{'-' * (20 - filled)}] "
            f"{percent:6.2f}% ({self.done}/{self.total} token-heads), "
            f"elapsed={self.duration(elapsed)}, ETA={eta}",
            flush=True,
        )
        self.last_log, self.last_done = now, self.done
        self.next_percent = min(100.0, (math.floor(percent / 5.0) + 1) * 5.0)


def _to_bsnd(t: torch.Tensor, layout: str) -> torch.Tensor:
    """Return a (B, S, H, D) view; TND input is a packed (T, H, D) tensor."""
    # 仅主输入带 D 轴；标量 g/beta 及梯度本身已经是 BSN。
    if layout == "BNSD" and t.ndim == 4:
        return t.transpose(1, 2)
    return t


def _from_bsnd(t: torch.Tensor, layout: str) -> torch.Tensor:
    # 仅主输入带 D 轴；标量 g/beta 及梯度本身已经是 BSN。
    if layout == "BNSD" and t.ndim == 4:
        return t.transpose(1, 2)
    return t


def _sequence_lengths(layout, batch, tokens, cu_seqlens, seqused):
    if layout == "TND":
        offsets = [int(v) for v in cu_seqlens.tolist()]
        return [offsets[i + 1] - offsets[i] for i in range(len(offsets) - 1)]
    if seqused is not None:
        return [int(v) for v in seqused.tolist()]
    return [tokens] * batch


def _round_like(value: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Round to the storage dtype of ``like`` without changing the value range."""
    if like.dtype == torch.bfloat16:
        return value.to(torch.bfloat16).to(torch.float32)
    if like.dtype == torch.float16:
        return value.to(torch.float16).to(torch.float32)
    return value


def _recurrence_block(h, q, k, v, decay, beta, do, active, scale):
    # 逐 token 递推独立于前向缓存。padding 不更新状态，也不计入损失。
    objective = h.new_zeros(())
    for qi, ki, vi, di, bi, doi, valid in zip(
        *(x.unbind(dim=1) for x in (q, k, v, decay, beta, do, active))
    ):
        decayed = h * di[..., None, None]
        ki = ki.unsqueeze(-2)
        correction = bi[..., None] * (vi - (decayed @ ki.transpose(-1, -2)).squeeze(-1))
        h = torch.where(
            valid[..., None],
            decayed + correction.unsqueeze(-1) * ki,
            h,
        )
        out = (h @ qi.unsqueeze(-1)).squeeze(-1) * scale
        objective = objective + (out * doi * valid).sum()
    return h, objective


def _reference_tnd(
    q, k, v, g, beta, h0, a_log, dt_bias, do, dht, *, cu_seqlens, seqused, **options
):
    """Evaluate packed sequences independently and sum shared parameter gradients."""
    if seqused is not None:
        raise ValueError("TND uses cu_seqlens, not seqused")
    total = q.shape[0]
    offsets = (
        [0, total] if cu_seqlens is None else [int(x) for x in cu_seqlens.tolist()]
    )
    if (
        len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != total
        or any(left > right for left, right in zip(offsets, offsets[1:]))
    ):
        raise ValueError(
            "Input cu_seqlens must partition all TND tokens in nondecreasing order"
        )
    batch = len(offsets) - 1
    for name, state in (("h0", h0), ("dht", dht)):
        if state is not None and state.shape[0] != batch:
            raise ValueError(f"The batch size of {name} must match cu_seqlens")
    if options.get("progress") is None:
        options["progress"] = _GoldenProgress(total * v.shape[1])
    outputs = []
    for seq, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        token_inputs = [t[begin:end].unsqueeze(0) for t in (q, k, v, g, beta)]
        outputs.append(
            _reference(
                *token_inputs,
                None if h0 is None else h0[seq : seq + 1],
                a_log,
                dt_bias,
                do[begin:end].unsqueeze(0),
                None if dht is None else dht[seq : seq + 1],
                layout="BSND",
                cu_seqlens=None,
                seqused=None,
                **options,
            )
        )
    result = []
    for index in range(8):
        values = [out[index] for out in outputs]
        if values[0] is None:
            result.append(None)
        # A_log/dt_bias 由同 head 的所有序列共享，故梯度跨序列相加；
        # token 梯度按打包顺序拼接，dh0 按序列 batch 轴拼接。
        elif index in (6, 7):
            result.append(torch.stack(values).sum(0))
        elif index == 3:
            result.append(torch.cat(values, dim=0))
        else:
            result.append(torch.cat([value[0] for value in values], dim=0))
    return tuple(result)


def _reference(
    q,
    k,
    v,
    g,
    beta,
    h0,
    a_log,
    dt_bias,
    do,
    dht,
    *,
    layout: str,
    cu_seqlens,
    seqused,
    fused: bool,
    accum_dtype,
    round_inputs: bool,
    gate_fused: bool | None = None,
    l2norm: bool = False,
    neg_eigval: bool = False,
    scale: float | None = None,
    progress=None,
):
    """Token-level GDN backward. Returns grads in operator output order."""
    if layout not in _LAYOUTS:
        raise ValueError("Layout must be TND, BSND, or BNSD")
    if layout == "TND":
        return _reference_tnd(
            q,
            k,
            v,
            g,
            beta,
            h0,
            a_log,
            dt_bias,
            do,
            dht,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            fused=fused,
            accum_dtype=accum_dtype,
            round_inputs=round_inputs,
            gate_fused=gate_fused,
            l2norm=l2norm,
            neg_eigval=neg_eigval,
            scale=scale,
            progress=progress,
        )
    q, k, v, g, beta = (_to_bsnd(t, layout).float() for t in (q, k, v, g, beta))
    # do 已按前向 out 的 BSND/TND 布局传入，无需随主输入转置。
    do = do.float()
    if round_inputs:
        q, k, v, g, beta = (
            _round_like(t, o) for t, o in zip((q, k, v, g, beta), (q, k, v, g, beta))
        )
    dtype = accum_dtype
    batch, tokens, heads, kdim = q.shape
    hv = v.shape[2]
    state_shape = (batch, hv, v.shape[-1], kdim)
    h0 = q.new_zeros(state_shape) if h0 is None else h0.float()
    dht = torch.zeros_like(h0) if dht is None else dht.float()
    lengths = _sequence_lengths(layout, batch, tokens, cu_seqlens, seqused)

    gate_fused = fused if gate_fused is None else gate_fused
    # 保留归一化前的叶子张量，以便 autograd 返回原始 Q/K 的梯度。
    q_leaf = q.to(dtype).detach().requires_grad_()
    k_leaf = k.to(dtype).detach().requires_grad_()
    if l2norm:
        q_rstd = torch.rsqrt(q_leaf.square().sum(-1, keepdim=True) + 1e-6)
        k_rstd = torch.rsqrt(k_leaf.square().sum(-1, keepdim=True) + 1e-6)
        q_norm, k_norm = q_leaf * q_rstd, k_leaf * k_rstd
        if round_inputs:
            q_norm = q_norm.to(torch.bfloat16).to(dtype)
            k_norm = k_norm.to(torch.bfloat16).to(dtype)
    else:
        q_norm, k_norm = q_leaf, k_leaf
    # repeat_interleave 的反向会自动合并共享 Q/K 的各组梯度。
    qr = q_norm.repeat_interleave(hv // heads, dim=2)
    kr = k_norm.repeat_interleave(hv // heads, dim=2)
    vr = v.to(dtype).detach().requires_grad_()
    gr = g.to(dtype).detach().requires_grad_()
    br = beta.to(dtype).detach().requires_grad_()
    hr = h0.to(dtype).detach().requires_grad_()
    ar = a_log.to(dtype).detach().requires_grad_() if a_log is not None else None
    biasr = dt_bias.to(dtype).detach().requires_grad_() if dt_bias is not None else None

    if gate_fused:
        if ar is None:
            raise ValueError("Fused gate requires A_log")
        shifted = gr + (biasr if biasr is not None else 0.0)
        # 广播反向会按 head 汇总各序列和 token 对 A_log、dt_bias 的贡献。
        gate = -ar.exp() * torch.nn.functional.softplus(shifted)
    else:
        gate = gr
    if fused:
        beta_eff = br.sigmoid() * (2.0 if neg_eigval else 1.0)
    else:
        beta_eff = br

    active = (torch.arange(tokens)[None, :] < torch.tensor(lengths)[:, None])[
        ..., None, None
    ]
    scale = kdim**-0.5 if scale is None else float(scale)
    if progress is None:
        progress = _GoldenProgress(sum(lengths) * hv)
    h = hr
    objective = torch.zeros((), dtype=dtype)
    if tokens:
        # 长序列分块以限制 autograd 的内存占用，状态在块间连续传递。
        block_size = 64
        use_checkpoint = tokens > block_size and tokens * hr.numel() > 2**24
        # 这里的 checkpoint 只控制 CPU 参考计算的内存占用，与算子重算开关无关。
        tensors = (qr, kr, vr, gate.exp(), beta_eff, do.to(dtype), active)
        for start, block in enumerate(
            zip(*(x.split(block_size, dim=1) for x in tensors))
        ):
            if use_checkpoint:
                h, loss = checkpoint(
                    _recurrence_block,
                    h,
                    *block,
                    scale,
                    use_reentrant=True,
                    preserve_rng_state=False,
                )
            else:
                h, loss = _recurrence_block(h, *block, scale)
            objective = objective + loss
            begin = start * block_size
            count = sum(max(0, min(block_size, length - begin)) for length in lengths)
            progress.update(count * hv)
    # 终态内积引入上游梯度 dht。空序列的终态等于初态，因此 dh0 = dht。
    objective = objective + (h * dht.to(dtype)).sum()

    inputs = [q_leaf, k_leaf, vr, gr, br, hr]
    gate_inputs = [t for t in (ar, biasr) if t is not None] if gate_fused else []
    inputs += gate_inputs
    # Reentrant checkpointing requires backward() without an explicit inputs list.
    print("[CPU Golden] autograd backward started (ETA unavailable)", flush=True)
    backward_start = time.monotonic()
    objective.backward()
    print(
        f"[CPU Golden] autograd backward completed, "
        f"elapsed={progress.duration(time.monotonic() - backward_start)}, "
        f"total elapsed={progress.duration(time.monotonic() - progress.start)}",
        flush=True,
    )
    grads = [t.grad for t in inputs]
    grads = [
        torch.zeros_like(t) if gr_ is None else gr_ for gr_, t in zip(grads, inputs)
    ]

    dq, dk = grads[0], grads[1]
    dv, dg, dbeta, dh0 = grads[2], grads[3], grads[4], grads[5]
    dout = [dq, dk, dv, dh0, dg, dbeta]
    gate_grads = iter(grads[6:])
    dout += [
        next(gate_grads) if gate_fused and t is not None else None for t in (ar, biasr)
    ]

    result = []
    for index, item in enumerate(dout):
        if item is None:
            result.append(None)
            continue
        # Only the token-major outputs need the layout transposed back.
        result.append(_from_bsnd(item, layout) if index in (0, 1, 2, 4, 5) else item)
    return tuple(result)


def _test_sequence_boundaries(q, layout, cu_seqlens, seqused, sequence_lengths):
    """Turn explicit CSV fixture lengths into the operator's ordinary length inputs."""
    if sequence_lengths is None:
        return cu_seqlens, seqused
    if cu_seqlens is not None or seqused is not None:
        raise ValueError("CSV sequence_lengths cannot override explicit length tensors")
    lengths = [int(n) for n in sequence_lengths]
    if not lengths or any(n < 0 for n in lengths):
        raise ValueError("CSV sequence_lengths must be nonnegative and nonempty")
    if layout == "TND":
        if sum(lengths) != q.shape[0]:
            raise ValueError("TND fixture lengths must sum to T")
        values = [0]
        for n in lengths:
            values.append(values[-1] + n)
        return torch.tensor(values, dtype=torch.int32, device=q.device), None
    storage = q.shape[1 if layout == "BSND" else 2]
    if len(lengths) != q.shape[0] or any(n > storage for n in lengths):
        raise ValueError("Padded fixture lengths must fit [B,S]")
    return None, torch.tensor(lengths, dtype=torch.int32, device=q.device)


def prepare_normalized_qk_fixture(q, k, layout, *, q_rstd=None, k_rstd=None):
    """Simulate forward once for raw CSV inputs; supplied caches mean Q/K are ready.

    TND inverse-norm caches use the public [Hq,T] layout.
    CPU FP32 fixture preparation keeps CPU and NPU tests on identical BF16
    normalized inputs. Production backward never calls this helper.
    """
    if q_rstd is not None or k_rstd is not None:
        if q_rstd is None or k_rstd is None:
            raise ValueError("Provide both forward inverse norms")
        return q, k, q_rstd, k_rstd

    def prepare(tensor):
        raw = tensor.detach().cpu().float()
        # 保存 rstd，供反向还原归一化前的梯度。
        inverse = torch.rsqrt(raw.square().sum(-1) + 1e-6)
        # TTK 会提升输入精度，前向 Q/K 缓存仍需按 BF16 舍入。
        normalized = (raw * inverse[..., None]).to(torch.bfloat16)
        if layout == "TND":
            cache = inverse.transpose(0, 1)
        elif layout == "BSND":
            cache = inverse.transpose(1, 2)
        else:
            cache = inverse
        return normalized.to(tensor.device), cache.contiguous().to(tensor.device)

    q, q_rstd = prepare(q)
    k, k_rstd = prepare(k)
    return q, k, q_rstd, k_rstd


def softplus_fp32(x):
    """与核内门控保持一致，先在 FP32 下加一，再取对数。"""
    x = x.float()
    tail = torch.exp(-x.abs())
    return x.clamp_min(0) + torch.log(1.0 + tail)


def _chunk_reference(
    q,
    k,
    v,
    g,
    beta,
    h0,
    a_log,
    dt_bias,
    do,
    dht,
    *,
    layout,
    cu_seqlens=None,
    seqused=None,
    fused=True,
    gate_fused=True,
    neg_eigval=False,
    scale=None,
    accum_dtype=torch.float32,
    quantize=True,
):
    """Independent chunkwise backward, following KDAG's CPU peer construction.

    BF16 cache stores and Cube operands are explicit; vector reductions and
    recurrent states accumulate in FP32. With quantize=False this is exact
    chunk algebra, checked separately against the token/autograd golden.
    """
    if layout not in _LAYOUTS:
        raise ValueError("Layout must be TND, BSND, or BNSD")
    dtype = accum_dtype

    # 分块参考使用转置状态 S = H.T。quantize 开启时，cast 和 mm 保留 BF16 舍入边界。
    def cast(value):
        return value.to(torch.bfloat16).to(dtype) if quantize else value

    def mm(left, right):
        return cast(left) @ cast(right)

    def transpose(value):
        return value.transpose(-1, -2)

    tensors = [q, k, v, g, beta, do]
    views = [
        (_to_bsnd(t, layout) if i != 5 else t).to(dtype) for i, t in enumerate(tensors)
    ]
    qv, kv, vv, gv, bv, dov = views
    batch = (
        (1 if cu_seqlens is None else cu_seqlens.numel() - 1)
        if layout == "TND"
        else q.shape[0]
    )
    tokens = q.shape[0] if layout == "TND" else qv.shape[1]
    hq, hv, dk, dv = (
        q.shape[-2 if layout != "BNSD" else 1],
        v.shape[-2 if layout != "BNSD" else 1],
        q.shape[-1],
        v.shape[-1],
    )
    group = hv // hq
    scale = dk**-0.5 if scale is None else float(scale)
    if layout == "TND":
        offsets = (
            [0, tokens] if cu_seqlens is None else [int(n) for n in cu_seqlens.tolist()]
        )
        lengths = [right - left for left, right in zip(offsets, offsets[1:])]
    else:
        lengths = _sequence_lengths(layout, batch, tokens, None, seqused)
        offsets = [0] * batch
    state_shape = (batch, hv, dv, dk)
    initial = qv.new_zeros(state_shape) if h0 is None else h0.to(dtype)
    terminal = qv.new_zeros(state_shape) if dht is None else dht.to(dtype)
    grads = [torch.zeros_like(t, dtype=dtype) for t in (q, k, v, g, beta)]
    grad_views = [_to_bsnd(t, layout) for t in grads]
    dh0 = torch.empty_like(initial)
    da = (
        torch.zeros_like(a_log, dtype=dtype)
        if gate_fused and a_log is not None
        else None
    )
    dbias = (
        torch.zeros_like(dt_bias, dtype=dtype)
        if gate_fused and dt_bias is not None
        else None
    )

    for seq, length in enumerate(lengths):
        begin = offsets[seq]

        def sequence(t):
            return t[begin : begin + length] if layout == "TND" else t[seq, :length]

        Q, K = [
            sequence(t).transpose(0, 1).repeat_interleave(group, dim=0)
            for t in (qv, kv)
        ]
        V, raw_g, raw_beta, DO = [
            sequence(t).transpose(0, 1) for t in (vv, gv, bv, dov)
        ]
        if gate_fused:
            shifted = raw_g + (
                dt_bias.to(dtype)[:, None] if dt_bias is not None else 0.0
            )
            alpha = a_log.to(dtype).exp()[:, None]
            # 保存与重算共用相同的门控舍入，未量化的数学参考保持原有精度。
            activation = (
                softplus_fp32(shifted)
                if quantize
                else torch.nn.functional.softplus(shifted)
            )
            step = -alpha * activation
        else:
            step = raw_g
        activated = (
            raw_beta.sigmoid() * (2.0 if neg_eigval else 1.0) if fused else raw_beta
        )
        history = []
        state = transpose(initial[seq])
        for start in range(0, length, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, length)
            qc, kc, vc, bc, gamma = (
                Q[:, start:end],
                K[:, start:end],
                V[:, start:end],
                activated[:, start:end],
                step[:, start:end].cumsum(-1),
            )
            n = end - start
            causal = torch.ones((n, n), dtype=torch.bool, device=q.device).tril()
            # L 为严格下三角，P 包含对角线，当前 token 的更新参与自身输出。
            decay = torch.where(
                causal, gamma[:, :, None] - gamma[:, None, :], 0.0
            ).exp()
            decay = torch.where(causal, decay, 0.0)
            lower = torch.tril(
                (kc @ transpose(kc)) * decay * bc[:, :, None], diagonal=-1
            )
            eye = torch.eye(n, dtype=dtype, device=q.device).expand(hv, n, n)
            # Public Akk fixtures use a stable FP64 solve, then BF16 storage.
            solve_dtype = torch.float64 if quantize else dtype
            inverse = cast(
                torch.linalg.solve_triangular(
                    (eye + lower).to(solve_dtype),
                    eye.to(solve_dtype),
                    upper=False,
                    unitriangular=True,
                ).to(dtype)
            )
            # 参考实现独立求解 (I + L) @ A = I，不依赖输入的 Akk。
            aqk = cast((qc @ transpose(kc)) * decay * scale)
            # 两种模式均先合并 beta 与衰减，再对加权 K 做一次 BF16 舍入。
            exp_g = gamma.exp()
            weighted_key = kc * (bc * exp_g)[:, :, None]
            w = cast(mm(inverse, weighted_key))
            u = cast(mm(inverse, bc[:, :, None] * vc))
            entry = cast(state)
            corrected = u - w @ entry
            # 公开 v_new 直接舍入；状态更新先衰减未舍入的修正值，再转 BF16。
            history.append((start, end, inverse, aqk, w, cast(corrected), gamma, entry))
            decayed = cast(corrected * (gamma[:, -1:] - gamma).exp()[:, :, None])
            state = state * exp_g[:, -1:, None] + transpose(kc) @ decayed
        dq, dk_grad, dv_grad = (
            torch.zeros_like(Q),
            torch.zeros_like(K),
            torch.zeros_like(V),
        )
        dg, db = torch.zeros_like(raw_g), torch.zeros_like(raw_beta)
        # 从 dht.T 开始逆扫，每块的入口梯度传给前一块。
        dstate = transpose(terminal[seq])
        for start, end, inverse, aqk, w, corrected, gamma, state in reversed(history):
            qc, kc, vc, bc, doc = (
                Q[:, start:end],
                K[:, start:end],
                V[:, start:end],
                activated[:, start:end],
                DO[:, start:end],
            )
            local_dv = cast(mm(transpose(aqk), doc))
            state_dv = mm(kc, dstate) * (gamma[:, -1:] - gamma).exp()[:, :, None]
            dv_new = cast(state_dv + local_dv)
            d_aqk = torch.tril(mm(doc, transpose(corrected)))
            dqg = scale * mm(doc, transpose(state))
            # dkg 使用 BF16 状态梯度快照。
            dkg = mm(corrected, transpose(dstate))
            decay_last = gamma[:, -1:, None].exp()
            qterm = transpose(qc * gamma.exp()[:, :, None]) @ doc
            dprior = decay_last * dstate + (scale * qterm - mm(transpose(w), dv_new))
            # dbv 保留 FP32，dbk 和 dlower 共享舍入到 BF16 的 dvb。
            dbv = mm(transpose(inverse), dv_new)
            dvb = cast(dbv)
            dbk = -(dvb @ transpose(state))
            dlower = torch.tril(-(dvb @ transpose(corrected)), diagonal=-1)
            dv_grad[:, start:end] = bc[:, :, None] * dbv
            beta_k = dbk
            if quantize and end - start == CHUNK_SIZE:
                # 完整块的 beta 归约还保留原始 dW 的对角残差。
                dw = -(dv_new @ transpose(state))
                beta_k = dbk + (dw - cast(dw))
            kexp = kc * gamma.exp()[:, :, None]
            db_chunk = (dbv * vc).sum(-1) + (beta_k * kexp).sum(-1)
            dkexp = bc[:, :, None] * dbk
            dq_chunk = gamma.exp()[:, :, None] * dqg
            dk_chunk = (
                gamma.exp()[:, :, None] * dkexp
                + (gamma[:, -1:] - gamma).exp()[:, :, None] * dkg
            )
            state_k = (gamma[:, -1:] - gamma).exp()[:, :, None] * dkg
            kr_term = state_k * kc
            # gamma_last 同时影响状态衰减和所有 Kg。先保留 Dk 通道，逆扫后再归约。
            dgamma_features = qc * dq_chunk + kexp * dkexp - kr_term
            terminal_projection = (cast(dstate) * cast(state)).sum(-1)
            dgamma_features[:, -1] += decay_last.squeeze(
                -1
            ) * terminal_projection + kr_term.sum(1)
            causal = torch.ones_like(aqk, dtype=torch.bool).tril()
            decay = torch.where(
                causal, gamma[:, :, None] - gamma[:, None, :], 0.0
            ).exp()
            decay = torch.where(causal, decay, 0.0)
            # 因果系数先舍入再与 Q/K 相乘，beta 只作用于 L 的行端。
            query_pairs = cast((d_aqk * decay) * scale)
            # 两个因果矩阵乘都在加权之后、点积之前舍入。
            lower_pairs = cast(dlower * decay)
            pair_q = query_pairs @ kc
            pair_kq = transpose(query_pairs) @ qc
            key_rows = lower_pairs @ kc
            pair_kr = bc[:, :, None] * key_rows
            pair_kc = transpose(lower_pairs) @ cast(bc[:, :, None] * kc)
            dq_chunk += pair_q
            dk_chunk += pair_kq + pair_kr + pair_kc
            db_chunk += (key_rows * kc).sum(-1)
            dgamma_features += qc * pair_q - kc * pair_kq + kc * pair_kr - kc * pair_kc
            # 前缀和的梯度在每个 chunk 内做后缀和。
            dstep_features = dgamma_features.flip(1).cumsum(1).flip(1)
            dstep = dstep_features.sum(-1)
            if gate_fused:
                shifted_chunk = shifted[:, start:end]
                # 对 A_log 求导时复用当前块的有效门控值。
                slope_bias = -alpha * torch.sigmoid(shifted_chunk)
                slope_alog = step[:, start:end]
                gate_features = dstep_features * slope_bias[:, :, None]
                dg[:, start:end] = gate_features.sum(-1)
                # Parameter gradients share the same FP32 gate-backward terms.
                da += (dstep_features * slope_alog[:, :, None]).sum((-1, -2))
                if dbias is not None:
                    dbias += gate_features.sum((-1, -2))
            else:
                dg[:, start:end] = dstep
            sigmoid = raw_beta[:, start:end].sigmoid()
            db[:, start:end] = (
                db_chunk * (2.0 if neg_eigval else 1.0) * sigmoid * (1.0 - sigmoid)
                if fused
                else db_chunk
            )
            dq[:, start:end], dk_grad[:, start:end] = dq_chunk, dk_chunk
            dstate = dprior
        dh0[seq] = transpose(dstate)
        # GQA 只合并共享的 Q/K 梯度，V、g、beta 保留 value head 维。
        values = [
            dq.reshape(hq, group, length, dk).sum(1),
            dk_grad.reshape(hq, group, length, dk).sum(1),
            dv_grad,
            dg,
            db,
        ]
        for destination, value in zip(grad_views, values):
            if layout == "TND":
                destination[begin : begin + length] = value.transpose(0, 1)
            else:
                destination[seq, :length] = value.transpose(0, 1)
    return grads[0], grads[1], grads[2], dh0, grads[3], grads[4], da, dbias


def prepare_case_inputs(
    q,
    k,
    v,
    g,
    beta,
    do,
    dht,
    h0,
    a_log,
    dt_bias,
    *,
    fixture_seed=-1,
    fixture_ranges="",
    value_profile="standard",
):
    """Generate reproducible test inputs with an independent RNG for each slot.

    Golden, CPU peer and NPU receive the same fixture. Optional absent slots
    never change the random stream of other inputs. Optional per-slot
    distributions reproduce the GDN forward normal inputs; CSV ranges remain
    allocation hints for those slots. This does not generate forward caches
    or change the reference calculation.
    """
    values = [q, k, v, g, beta, do, dht, None, None, h0, a_log, dt_bias]
    if fixture_seed >= 0:
        specification = json.loads(fixture_ranges)
        if not isinstance(specification, dict):
            raise ValueError("Seeded fixtures require original CSV dtypes and ranges")
        ranges = specification["ranges"]
        dtypes = specification["dtypes"]
        distributions = specification.get("distributions", [{} for _ in range(14)])
        if len(ranges) != 14 or len(dtypes) != 14 or len(distributions) != 14:
            raise ValueError(
                "Parameter fixture_ranges must describe all 14 CSV input slots"
            )
        for index, tensor in enumerate(values):
            if tensor is None:
                continue
            low, high = ranges[index]
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(fixture_seed) + 104729 * index)
            data = torch.empty(tuple(tensor.shape), dtype=torch.float32)
            distribution = distributions[index]
            kind = distribution.get("kind", "uniform")
            if kind == "normal":
                mean = float(distribution.get("mean", 0.0))
                std = float(distribution["std"])
                if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
                    raise ValueError(
                        "Normal fixture requires finite mean and nonnegative std"
                    )
                data.normal_(mean=mean, std=std, generator=generator)
            elif kind == "linspace":
                data = torch.linspace(low, high, tensor.numel()).reshape(tensor.shape)
            elif kind == "uniform":
                if low == high:
                    data.fill_(low)
                else:
                    data.uniform_(low, high, generator=generator)
            else:
                raise ValueError("Unsupported fixture distribution: " + kind)
            transform = distribution.get("transform")
            if transform == "sigmoid":
                data = data.sigmoid()
            elif transform == "gdn_log_gate":
                axis = int(distribution["head_axis"])
                head_shape = [1] * data.ndim
                head_shape[axis] = data.shape[axis]
                rate = (
                    torch.linspace(-1.2, -0.7, data.shape[axis])
                    .exp()
                    .reshape(head_shape)
                )
                data = -rate * torch.nn.functional.softplus(data)
            elif transform is not None:
                raise ValueError("Unsupported fixture transform: " + transform)
            # TTK promotes golden tensors to FP64. Round random values to the
            # original CSV dtype first, so all backends see identical inputs.
            data = data.to(getattr(torch, dtypes[index]))
            values[index] = data.to(device=tensor.device, dtype=tensor.dtype)
    if value_profile == "alternating":
        for index in range(3):
            tensor = values[index]
            signs = (torch.arange(tensor.numel(), device=tensor.device) % 2) * 2 - 1
            values[index] = signs.reshape(tensor.shape).to(tensor.dtype)
    elif value_profile == "cancellation":
        signs = (torch.arange(q.shape[-1], device=q.device) % 2) * 2 - 1
        values[1] = (values[0] * signs.to(q.dtype)).contiguous()
    elif value_profile != "standard":
        raise ValueError("Unsupported test value_profile: " + value_profile)
    return tuple(values[i] for i in (0, 1, 2, 3, 4, 5, 6, 9, 10, 11))


def _dispatch(
    accum_dtype,
    round_inputs,
    q,
    k,
    v,
    g,
    beta,
    do,
    dht,
    h0,
    a_log,
    dt_bias,
    layout,
    cu_seqlens,
    seqused,
    use_beta_sigmoid_in_kernel,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    allow_neg_eigval=False,
    scale=None,
    sequence_lengths=None,
    q_rstd=None,
    k_rstd=None,
    inputs_normalized=False,
    **_ignored,
):
    """Shared fixture preparation and optional backward epilogues."""
    q, k, v, g, beta, do, dht, h0, a_log, dt_bias = prepare_case_inputs(
        q,
        k,
        v,
        g,
        beta,
        do,
        dht,
        h0,
        a_log,
        dt_bias,
        fixture_seed=_ignored.get("fixture_seed", -1),
        fixture_ranges=_ignored.get("fixture_ranges", ""),
        value_profile=_ignored.get("value_profile", "standard"),
    )
    if _ignored.get("omit_kernel_defaults", False):
        use_qk_l2norm_in_kernel = False
        use_gate_in_kernel = False
        use_beta_sigmoid_in_kernel = False
    if use_gate_in_kernel and a_log is None:
        raise ValueError("A_log is required when use_gate_in_kernel=True")
    cu_seqlens, seqused = _test_sequence_boundaries(
        q, layout, cu_seqlens, seqused, sequence_lengths
    )
    if not inputs_normalized:
        q, k, q_rstd, k_rstd = prepare_normalized_qk_fixture(
            q, k, layout, q_rstd=q_rstd, k_rstd=k_rstd
        )
    if use_qk_l2norm_in_kernel and (q_rstd is None or k_rstd is None):
        raise ValueError("L2Norm backward requires forward q_rstd and k_rstd")
    # 先求有效 Q/K 的梯度，再统一还原 L2 归一化梯度。
    reference = _chunk_reference if round_inputs else _reference
    result = reference(
        q,
        k,
        v,
        g,
        beta,
        h0,
        a_log,
        dt_bias,
        do,
        dht,
        layout=layout,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        fused=bool(use_beta_sigmoid_in_kernel),
        gate_fused=bool(use_gate_in_kernel),
        **(
            {"quantize": True}
            if round_inputs
            else {"l2norm": False, "round_inputs": False}
        ),
        neg_eigval=bool(allow_neg_eigval),
        scale=scale,
        accum_dtype=accum_dtype,
    )
    if use_qk_l2norm_in_kernel:
        result = list(result)
        for index, normalized, inverse in ((0, q, q_rstd), (1, k, k_rstd)):
            gradient = result[index]
            normalized = normalized.to(gradient.dtype)
            if layout == "TND":
                inverse = inverse.transpose(0, 1)
            elif layout == "BSND":
                inverse = inverse.transpose(1, 2)
            # 组内贡献已合并，dx = rstd * (dQ - Q * <Q, dQ>)，K 同理。
            projection = (gradient * normalized).sum(-1, keepdim=True)
            result[index] = (gradient - normalized * projection) * inverse.to(
                gradient.dtype
            )[..., None]
    if round_inputs:
        dtypes = (
            q.dtype,
            k.dtype,
            v.dtype,
            torch.float32,
            g.dtype,
            beta.dtype,
            torch.float32,
            torch.float32,
        )
        result = [
            None if value is None else value.to(dtype)
            for value, dtype in zip(result, dtypes)
        ]
    # 缺省 H0=0 仍参与内部状态传播；只是接口不返回这个未提供输入的梯度 dh0。
    # 同理 gate 关闭不返回 dA_log/ddt_bias，未提供 dt_bias 时也不返回其梯度。
    if h0 is None:
        result = list(result)
        result[3] = None
    return tuple(result)


def golden(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    a_log=None,
    dt_bias=None,
    *,
    layout="BSND",
    cu_seqlens=None,
    seqused=None,
    use_beta_sigmoid_in_kernel=True,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    allow_neg_eigval=False,
    scale=None,
    sequence_lengths=None,
    q_rstd=None,
    k_rstd=None,
    inputs_normalized=False,
    **_ignored,
):
    """FP64 token-level reference (device-independent truth)."""
    return _dispatch(
        torch.float64,
        False,
        q,
        k,
        v,
        g,
        beta,
        do,
        dht,
        h0,
        a_log,
        dt_bias,
        layout,
        cu_seqlens,
        seqused,
        use_beta_sigmoid_in_kernel,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        scale=scale,
        sequence_lengths=sequence_lengths,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        inputs_normalized=inputs_normalized,
        **_ignored,
    )


def bf16_peer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor | None = None,
    h0: torch.Tensor | None = None,
    a_log=None,
    dt_bias=None,
    *,
    layout="BSND",
    cu_seqlens=None,
    seqused=None,
    use_beta_sigmoid_in_kernel=True,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    allow_neg_eigval=False,
    scale=None,
    sequence_lengths=None,
    q_rstd=None,
    k_rstd=None,
    inputs_normalized=False,
    **_ignored,
):
    """Independent BF16 chunkwise CPU peer; FP64 golden stays unchanged."""
    return _dispatch(
        torch.float32,
        True,
        q,
        k,
        v,
        g,
        beta,
        do,
        dht,
        h0,
        a_log,
        dt_bias,
        layout,
        cu_seqlens,
        seqused,
        use_beta_sigmoid_in_kernel,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        scale=scale,
        sequence_lengths=sequence_lengths,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        inputs_normalized=inputs_normalized,
        **_ignored,
    )
