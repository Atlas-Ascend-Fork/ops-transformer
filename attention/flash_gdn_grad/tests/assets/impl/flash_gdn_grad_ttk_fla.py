# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""使用公共前向缓存进行整批反向交叉验证。

测试夹具准备公共输入、Akk、归一化逆范数和激活后的 beta。
保存模式额外提供门控前缀、w、v_new 和块入口状态。
本模块只转换缓存布局，不执行前向，也不保留前向计算图。
"""

from __future__ import annotations

import importlib
import logging
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

if __package__:
    from .flash_gdn_grad_ttk import _arguments
    from .flash_gdn_grad_ttk_spec import _reference_inputs
else:
    from flash_gdn_grad_ttk import _arguments
    from flash_gdn_grad_ttk_spec import _reference_inputs

# 公共矩阵缓存每行对应一个块的全部列。
_CHUNK_SIZE = 64
_PROJECTION_TILE = 64
_FP32_FRACTION_BITS = 23
_QUERY_FRACTION_BITS = 10
_QUERY_KEEP_MASK = -(1 << (_FP32_FRACTION_BITS - _QUERY_FRACTION_BITS))
_SOFTPLUS_LINEAR_THRESHOLD = 20.0
_LOG2_E = math.log2(math.e)
_LN_2 = math.log(2.0)

__all__ = ["enabled", "fla_entry", "third_party"]


def enabled():
    """校验环境配置，判断是否使用设备端三方实现。"""
    value = os.environ.get("GDN_GRAD_CROSS_CHECK_BACKEND", "cpu").lower()
    if value not in ("cpu", "fla"):
        raise ValueError("交叉验证后端配置无效")
    return value == "fla"


@lru_cache(None)
def fla_entry():
    """加载反向函数及其辅助入口，校验源码和分发配置。"""
    root = os.environ.get("FLA_ROOT")
    folder = Path(root).expanduser().resolve() if root else None
    if folder is not None:
        if not (folder / "fla/ops/gated_delta_rule/chunk.py").is_file():
            raise ValueError("指定的源码目录中缺少反向模块")
        sys.path.insert(0, str(folder))
    os.environ["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
    backends = importlib.import_module("fla.backends")
    if not getattr(backends, "_DISPATCH_DISABLED", False):
        raise RuntimeError("启动服务前需禁用后端自动分发")
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    if folder is not None and not Path(module.__file__).resolve().is_relative_to(
        folder
    ):
        raise RuntimeError("反向模块已从其他源码目录加载")
    if not callable(getattr(module, "chunk_gated_delta_rule_bwd", None)):
        raise RuntimeError("当前模块缺少 GDN 反向入口")
    logging.info("FlashGDNGrad 反向模块路径为 %s", module.__file__)
    return module


def _to_bsnd(value, layout):
    """BNSD 仅转置四维主输入；三维 g/beta 及其梯度已采用 BSN。"""
    return value.transpose(1, 2) if layout == "BNSD" and value.ndim == 4 else value


def _cache_tokens(value, layout):
    """将公共前向缓存从头维在前转换为序列维在前。"""
    if value is None:
        return None
    return value.transpose(0, 1) if layout == "TND" else value.transpose(1, 2)


def _chunk_count(length):
    """计算有效序列所需的块数，包含最后一个不满块。"""
    return (length + _CHUNK_SIZE - 1) // _CHUNK_SIZE


def _gate_prefix(backend, batch, flags):
    """仅在重算模式下计算门控前缀，兼容两种反向接口。"""
    common = dict(
        g=batch["g"],
        chunk_size=_CHUNK_SIZE,
        scale=1.0 / math.log(2.0),
        cu_seqlens=batch["cu"],
        chunk_indices=batch["chunks"],
    )
    if hasattr(backend, "gdn_gate_chunk_cumsum"):
        if flags["use_gate_in_kernel"]:
            return backend.gdn_gate_chunk_cumsum(
                **common, A_log=batch["a_log"], dt_bias=batch["dt_bias"]
            )
        return backend.chunk_local_cumsum(**common)
    gate = importlib.import_module("fla.ops.common.gate")
    return gate.chunk_gate_cumsum_fwd(
        **common,
        A_log=batch["a_log"],
        dt_bias=batch["dt_bias"],
        use_gate=flags["use_gate_in_kernel"],
    )


def _run_backward(backend, batch, flags, scale, saved):
    """执行整批反向计算，并对归一化和 beta 激活应用链式求导。"""
    prefix = batch["prefix"] if saved else _gate_prefix(backend, batch, flags)
    grads = backend.chunk_gated_delta_rule_bwd(
        q=batch["q"],
        k=batch["k"],
        v=batch["v"],
        g=prefix,
        w=batch["w"] if saved else None,
        v_new=batch["v_new"] if saved else None,
        h=batch["h"] if saved else None,
        beta=batch["beta_active"],
        A=batch["Akk"],
        scale=scale,
        initial_state=batch["h0"],
        do=batch["do"],
        dht=batch["dht"],
        state_v_first=True,
        cu_seqlens=batch["cu"],
        cp_context=None,
        chunk_indices=batch["chunks"],
        use_gate_in_kernel=flags["use_gate_in_kernel"],
        g_input=batch["g"] if flags["use_gate_in_kernel"] else None,
        A_log=batch["a_log"],
        dt_bias=batch["dt_bias"],
        chunk_size=_CHUNK_SIZE,
    )
    dq, dk, dv, db, dg, dh0, da, dbias = grads
    if flags["use_qk_l2norm_in_kernel"]:
        dq = backend.l2norm_bwd(batch["q"], batch["q_rstd"], dq)
        dk = backend.l2norm_bwd(batch["k"], batch["k_rstd"], dk)
    if flags["use_beta_sigmoid_in_kernel"]:
        db = backend.fused_beta_sigmoid_bwd(
            x=batch["beta"],
            dy=db,
            scale=2.0 if flags["allow_neg_eigval"] else 1.0,
        )
    return dq, dk, dv, dh0, dg, db, da, dbias


@dataclass(frozen=True)
class _BackwardInputs:
    """保存已适配的反向输入，供独立执行函数读取；不执行计算。"""

    arguments: dict  # 公共接口的原始输入，同时保留输入张量引用。
    backend: object  # 已加载的反向入口及辅助函数。
    flags: dict  # 归一化、门控和 beta 激活的融合开关。
    saved: bool  # 是否直接读取公共前向中间量。
    batch: dict  # 整批输入、序列边界及前向缓存。
    token_rows: torch.Tensor | None  # 带 padding 时，有效 token 在公开输出中的行号。
    state_rows: torch.Tensor | None  # 有空序列时，非空序列在公开状态中的行号。
    scale: float  # 反向计算使用的缩放系数。


def _prepare_backward(data, reference, backend):
    """将公共缓存转换为反向接口所需的输入，仅返回数据，不执行反向。"""
    layout = data["layout"]
    if layout not in ("TND", "BSND", "BNSD"):
        raise ValueError("Layout must be TND, BSND or BNSD")
    for name, value in data.items():
        if torch.is_tensor(value) and value.device != data["q"].device:
            raise ValueError(f"公共输入和缓存必须在同一设备，{name} 的设备不一致")
    # 这里只校验和适配公共缓存，所有实际反向工作留给执行函数。
    flags = {
        name: data[name]
        for name in (
            "use_qk_l2norm_in_kernel",
            "use_gate_in_kernel",
            "use_beta_sigmoid_in_kernel",
            "allow_neg_eigval",
        )
    }
    saved = data["disable_recompute"]
    required = ["Akk"]
    if flags["use_gate_in_kernel"]:
        required += ["A_log"]
    if flags["use_qk_l2norm_in_kernel"]:
        required += ["q_rstd", "k_rstd"]
    if flags["use_beta_sigmoid_in_kernel"]:
        required += ["beta_sigmoid"]
    if saved:
        required.extend(("g_cumsum", "w", "v_new", "chunk_states"))
    for name in required:
        if data[name] is None:
            raise ValueError(f"反向计算必须使用公共前向缓存，缺少 {name}")
    # 将主输入和 head-major 缓存转换为序列维在前的视图。
    tokens = {
        name: _to_bsnd(data[name], layout) for name in ("q", "k", "v", "g", "beta")
    }
    tokens["do"] = data["do"]  # 前向 out 及 do 已固定为 BSND/TND。
    if os.environ.get("GDN_GRAD_FLA_FP32", "0") != "0":
        tokens = {name: value.float() for name, value in tokens.items()}
    token_caches = ["Akk", "q_rstd", "k_rstd", "beta_sigmoid"]
    if saved:
        token_caches.extend(("g_cumsum", "w", "v_new"))
    for name in token_caches:
        tokens[name] = _cache_tokens(data[name], layout)
    lengths = reference["seqused"]
    bounds = reference["cu_seqlens"]
    if layout == "TND":
        bounds = [int(value) for value in bounds.tolist()]
        lengths = [last - first for first, last in zip(bounds, bounds[1:])]
    else:
        lengths = [int(value) for value in lengths.tolist()]
    device = data["q"].device
    active = [i for i, length in enumerate(lengths) if length]
    dense = layout != "TND" and all(n == tokens["q"].shape[1] for n in lengths)
    token_rows = state_rows = None
    batch = {}
    if layout != "TND" and not dense:
        width = tokens["q"].shape[1]
        positions = torch.arange(width, device=device)
        valid = positions.unsqueeze(0) < torch.tensor(lengths, device=device).unsqueeze(
            1
        )
        token_rows = valid.flatten().nonzero().flatten()
    if len(active) != len(lengths):
        state_rows = torch.tensor(active, device=device, dtype=torch.long)
    # 等长满批保留 batch 维；变长批次仅传入有效 token 和非空序列。
    for name, value in tokens.items():
        if value is not None:
            if layout == "TND":
                value = value.unsqueeze(0)
            elif token_rows is not None:
                value = value.flatten(0, 1).index_select(0, token_rows).unsqueeze(0)
            value = value.contiguous()
        batch[name] = value
    batch["cu"] = batch["chunks"] = None
    if not dense and active:
        offsets = [0]
        chunks = []
        for seq, i in enumerate(active):
            offsets.append(offsets[-1] + lengths[i])
            chunks.extend((seq, c) for c in range(_chunk_count(lengths[i])))
        batch["cu"] = torch.tensor(offsets, dtype=torch.int32, device=device)
        batch["chunks"] = torch.tensor(chunks, dtype=torch.int32, device=device)
    for key, name in (("h0", "initial_state"), ("dht", "dht")):
        value = data[name]
        if value is not None and state_rows is not None:
            value = value.index_select(0, state_rows)
        batch[key] = None if value is None else value.contiguous()
    batch["a_log"] = data["A_log"] if flags["use_gate_in_kernel"] else None
    batch["dt_bias"] = data["dt_bias"] if flags["use_gate_in_kernel"] else None
    batch["beta_active"] = (
        batch["beta_sigmoid"] if flags["use_beta_sigmoid_in_kernel"] else batch["beta"]
    )
    if saved and active:
        states = data["chunk_states"]
        if dense:
            states = states[:, : _chunk_count(lengths[0])]
        else:
            # 公共缓存在序列之间可能有对齐槽，只按有效序列收集块入口状态。
            pieces = []
            for i in active:
                count = _chunk_count(lengths[i])
                if layout == "TND":
                    start = bounds[i] // _CHUNK_SIZE + i
                    pieces.append(states[start : start + count])
                else:
                    pieces.append(states[i, :count])
            states = torch.cat(pieces).unsqueeze(0)
        batch["h"] = states.contiguous()
    batch["prefix"] = None
    if saved and active:
        batch["prefix"] = batch["g_cumsum"].float() / math.log(2.0)
    scale = (
        data["q"].shape[-1] ** -0.5 if data["scale"] is None else float(data["scale"])
    )
    return _BackwardInputs(
        data,
        backend,
        flags,
        saved,
        batch,
        token_rows,
        state_rows,
        scale,
    )


@torch.no_grad()
def _execute_backward(prepared):
    """对所有非空序列执行一次整批反向，并恢复公开布局及空序列梯度。"""
    data = prepared.arguments
    layout = data["layout"]
    batch = prepared.batch
    if batch["q"].numel():
        dq, dk, dv, dh, dg, db, da, dbias = _run_backward(
            prepared.backend, batch, prepared.flags, prepared.scale, prepared.saved
        )
    else:
        dq = dk = dv = dh = dg = db = da = dbias = None

    def token_output(grad, name):
        """恢复公开输出的类型和布局，仅在存在 padding 时散写有效 token。"""
        source = data[name]
        if grad is None:
            return torch.zeros_like(source, memory_format=torch.contiguous_format)
        grad = grad.to(source.dtype)
        if layout == "TND":
            return grad.squeeze(0).contiguous()
        if prepared.token_rows is not None:
            output = grad.new_zeros(_to_bsnd(source, layout).shape)
            output.flatten(0, 1).index_copy_(0, prepared.token_rows, grad.squeeze(0))
            grad = output
        return _to_bsnd(grad, layout).contiguous()

    if data["initial_state"] is not None and (
        prepared.state_rows is not None or dh is None
    ):
        # 空序列的状态不变，末状态梯度直接传给初始状态。
        initial = torch.zeros_like(data["initial_state"], dtype=torch.float32)
        if prepared.state_rows is not None and data["dht"] is not None:
            initial.copy_(data["dht"])
        if prepared.state_rows is not None:
            if dh is None:
                initial.index_fill_(0, prepared.state_rows, 0)
            else:
                initial.index_copy_(0, prepared.state_rows, dh.float())
        dh = initial
    if prepared.flags["use_gate_in_kernel"]:
        if da is None:
            da = torch.zeros_like(data["A_log"], dtype=torch.float32)
        if dbias is None and data["dt_bias"] is not None:
            dbias = torch.zeros_like(data["dt_bias"], dtype=torch.float32)
    return (
        token_output(dq, "q"),
        token_output(dk, "k"),
        token_output(dv, "v"),
        dh,
        token_output(dg, "g"),
        token_output(db, "beta"),
        da,
        dbias,
    )


@contextmanager
def _exclude_preparation(device):
    """暂停设备活动采集，等输入与缓存就绪后恢复外层 TTK profiler。"""
    if not torch.autograd._profiler_enabled():
        yield
        return
    activity = (
        torch.profiler.ProfilerActivity.CUDA
        if device.type == "cuda"
        else torch.profiler.ProfilerActivity.CPU
    )
    toggle = getattr(torch.autograd.profiler, "_toggle_collection_dynamic", None)
    if activity not in torch.profiler.supported_activities() or not callable(toggle):
        raise RuntimeError("当前 profiler 无法隔离准备阶段，请检查设备采集支持")
    toggle(False, {activity})
    try:
        yield
    finally:
        try:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        finally:
            toggle(True, {activity})


def _run_device_peer(data):
    """准备公共缓存后，采集整批反向直到最终梯度就绪。"""
    device = data["q"].device
    with _exclude_preparation(device):
        reference = _reference_inputs((), data)
        prepared = _prepare_backward(data, reference, fla_entry())
    outputs = _execute_backward(prepared)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return outputs


def _cpu_softplus(x):
    """按门控核的 FP32 顺序换底、加一、取对数，超出阈值时使用线性分支。"""
    x = x.float()
    nonlinear = torch.log2(1.0 + torch.exp2(x * _LOG2_E)) * _LN_2
    return torch.where(x > _SOFTPLUS_LINEAR_THRESHOLD, x, nonlinear)


def _cpu_bf(x):
    """模拟 BF16 存储，再扩展供 FP32 运算。"""
    return x.bfloat16().float()


def _cpu_tf32(x):
    """仅保留加权查询的符号、指数和十位尾数。"""
    return (x.float().contiguous().view(torch.int32) & _QUERY_KEEP_MASK).view(
        torch.float32
    )


def _cpu_tr(x):
    """转置每个 head 的矩阵。"""
    return x.transpose(-1, -2)


def _cpu_segments(x, cu):
    """按整批或压紧后的变长序列给出有效范围。"""
    if cu is None:
        return [(i, 0, x.size(1)) for i in range(x.size(0))]
    bounds = cu.tolist()
    return [(0, a, b) for a, b in zip(bounds, bounds[1:])]


def _cpu_project(x, y):
    """沿 K 维分 64 列累加，模拟状态核的分片。"""
    tile = _PROJECTION_TILE
    result = x[..., :tile] @ y[:, :tile]
    for start in range(tile, x.size(-1), tile):
        result = torch.baddbmm(
            result, x[..., start : start + tile], y[:, start : start + tile]
        )
    return result


def _cpu_wy_backward(q, k, v, o, beta, A, g, h, dht, corrected, dv, scale):
    """对应融合 WY、dqkg 核，保留 dA、ds 和 dvb 的写回边界。"""
    dvb = _cpu_tr(A) @ dv
    dv_out = _cpu_bf(dvb * beta[..., None])
    db = (dvb * v).sum(-1)
    dvb = _cpu_bf(dvb)
    diff = (g[:, :, None] - g[:, None, :]).tril().exp2()
    ds = _cpu_bf(((o @ _cpu_tr(corrected)) * diff * scale).tril())
    da = _cpu_bf((-(dvb @ _cpu_tr(corrected)) * diff).tril(-1))
    decay = (g[:, -1:] - g).exp2()
    dq = (o @ _cpu_tr(h)) * g.exp2()[..., None] * scale
    dkw = dvb @ _cpu_tr(h)
    dk = (corrected @ _cpu_tr(dht)) * decay[..., None]
    last = (h * dht).sum((1, 2)) * g[:, -1].exp2() + (dk * k).sum((1, 2))
    dq = torch.baddbmm(dq, ds, k)
    dg = (dq * q).sum(-1)
    dk = torch.baddbmm(dk, _cpu_tr(ds), q)
    dkb = da @ k
    dk = torch.baddbmm(dk, _cpu_tr(da), _cpu_bf(k * beta[..., None]))
    dkb -= dkw * g.exp2()[..., None]
    dbk = (dkb * k).sum(-1)
    dg += dbk * beta - (dk * k).sum(-1)
    dg[:, -1] += last
    return _cpu_bf(dq), _cpu_bf(dk + dkb * beta[..., None]), dv_out, db + dbk, dg


class _CpuBackend:
    """在 CPU 上模拟分块反向和中间舍入，复用设备端的输入适配与梯度整理。"""

    @staticmethod
    def chunk_local_cumsum(g, chunk_size, scale, cu_seqlens, chunk_indices):
        """独立计算每条序列内的分块前缀。"""
        out = torch.empty_like(g, dtype=torch.float32)
        for i, a, b in _cpu_segments(g, cu_seqlens):
            for t in range(a, b, chunk_size):
                sl = slice(t, min(b, t + chunk_size))
                out[i, sl] = torch.cumsum(g[i, sl].float(), 0) * scale
        return out

    @staticmethod
    def gdn_gate_chunk_cumsum(g, A_log, dt_bias, **kw):
        """激活原始门控后计算以 2 为底的前缀。"""
        x = g.float() if dt_bias is None else g.float() + dt_bias.float()
        return _CpuBackend.chunk_local_cumsum(
            -A_log.float().exp() * _cpu_softplus(x), **kw
        )

    @staticmethod
    def l2norm_bwd(y, rstd, dy):
        """使用归一化后的输入与公开倒范数做链式求导。"""
        grad = dy.float()
        norm = y.float()
        return (
            (grad - norm * (grad * norm).sum(-1, keepdim=True))
            * rstd.float().unsqueeze(-1)
        ).to(y.dtype)

    @staticmethod
    def fused_beta_sigmoid_bwd(x, dy, scale):
        """按门控核的乘法顺序求 beta 梯度。"""
        y = x.float().sigmoid()
        return (dy.float() * scale * y * (1 - y)).to(x.dtype)

    @staticmethod
    def chunk_gated_delta_rule_bwd(
        q,
        k,
        v,
        g,
        beta,
        A,
        scale,
        initial_state,
        do,
        dht,
        state_v_first,
        cu_seqlens,
        cp_context,
        chunk_indices,
        use_gate_in_kernel,
        g_input,
        A_log,
        dt_bias,
        chunk_size,
        w,
        v_new,
        h,
    ):
        """复现适配器使用的 V 在前布局，逐序列递推并按块归约门控梯度。"""
        if not state_v_first or cp_context is not None or chunk_size != _CHUNK_SIZE:
            raise ValueError("分块反向仅支持 V 在前的本地状态布局及标准块长")
        if (w is None) != (h is None) or (v_new is None) != (h is None):
            raise ValueError("保存模式需要同时提供 w、v_new 和块入口状态")
        hv = v.size(2)
        group = hv // q.size(2)
        dq, dk, dv, db, dg = [torch.empty_like(x) for x in (q, k, v, beta, g)]
        dh0 = (
            None
            if initial_state is None
            else torch.empty_like(initial_state, dtype=torch.float32)
        )
        das, dbias = [], []
        cursor = 0
        shape = (hv, k.size(-1), v.size(-1))

        def state_at(tensor, index):
            """转为核内 K 在前的状态布局。"""
            return (
                q.new_zeros(shape, dtype=torch.float32)
                if tensor is None
                else _cpu_tr(tensor[index].float())
            )

        for seq, (i, start, end) in enumerate(_cpu_segments(q, cu_seqlens)):
            state = state_at(initial_state, seq)
            history = []
            # 保存模式直接读取公共缓存，重算模式复用公共逆矩阵构造块内中间量。
            for j, t in enumerate(range(start, end, chunk_size)):
                sl = slice(t, min(t + chunk_size, end))

                def read(x):
                    """将当前块转成按 head 排列的 FP32 操作数。"""
                    return x[i, sl].transpose(0, 1).float()

                Q, K = [read(x).repeat_interleave(group, 0) for x in (q, k)]
                V, O, B, G = map(read, (v, do, beta, g))
                inv = read(A)[:, :, : G.size(1)].tril()
                if h is None:
                    H = _cpu_bf(state)
                    W = _cpu_bf(inv @ _cpu_bf(K * B[..., None] * G.exp2()[..., None]))
                    U = _cpu_bf(inv @ _cpu_bf(V * B[..., None]))
                    raw = U - _cpu_project(W, H)
                    C = _cpu_bf(raw)
                    decayed = _cpu_bf(raw * (G[:, -1:] - G).exp2()[..., None])
                    state = torch.baddbmm(
                        state * G[:, -1:, None].exp2(), _cpu_tr(K), decayed
                    )
                else:
                    H = _cpu_tr(h[i, j if cu_seqlens is None else cursor].float())
                    W, C = read(w), read(v_new)
                cursor += 1
                history.append((sl, Q, K, V, O, B, G, inv, H, W, C))
            grad = state_at(dht, seq)
            parts = []
            for sl, Q, K, V, O, B, G, inv, H, W, C in reversed(history):
                # 局部 dv 在写回后再次作为 BF16 输入参与跨块计算。
                diff = (G[:, None, :] - G[:, :, None]).triu().exp2()
                att = _cpu_bf(((K @ _cpu_tr(Q)) * scale * diff).triu())
                local = _cpu_bf(att @ O)
                DH = _cpu_bf(grad)
                dv2 = _cpu_bf(
                    _cpu_project(K, DH) * (G[:, -1:] - G).exp2()[..., None] + local
                )
                grad = torch.baddbmm(grad * G[:, -1:, None].exp2(), _cpu_tr(W), -dv2)
                # 仅在跨块状态梯度的查询项截断尾数，其他路径仍使用原查询。
                grad = (_cpu_tr(_cpu_tf32(Q * G.exp2()[..., None])) @ O) * scale + grad
                DQ, DK, DV, DB, DG = _cpu_wy_backward(
                    Q, K, V, O, B, inv, G, H, DH, C, dv2, scale
                )
                for target, x in ((dq, DQ), (dk, DK)):
                    target[i, sl] = (
                        x.transpose(0, 1)
                        .reshape(G.size(1), -1, group, x.size(-1))
                        .sum(2)
                    )
                dv[i, sl] = DV.transpose(0, 1)
                db[i, sl] = DB.T
                dy = DG.flip(1).cumsum(1).flip(1).T
                if use_gate_in_kernel:
                    x = g_input[i, sl].float()
                    if dt_bias is not None:
                        x = x + dt_bias.float()
                    rate = -A_log.float().exp()
                    grad_g = rate * (dy * x.sigmoid())
                    parts.append(
                        ((dy * (rate * _cpu_softplus(x))).sum(0), grad_g.sum(0))
                    )
                    dg[i, sl] = grad_g
                else:
                    dg[i, sl] = dy
            if dh0 is not None:
                dh0[seq] = _cpu_tr(grad)
            for a, b in reversed(parts):
                das.append(a)
                dbias.append(b)
        da = torch.stack(das).sum(0).to(A_log) if das else None
        bias = (
            torch.stack(dbias).sum(0).to(dt_bias)
            if dbias and dt_bias is not None
            else None
        )
        return dq, dk, dv, db, dg, dh0, da, bias


def _run_cpu_peer(data):
    """使用公共输入在 CPU 上完成整批反向。"""
    reference = _reference_inputs((), data)
    return _execute_backward(_prepare_backward(data, reference, _CpuBackend))


def third_party(*args, **kwargs):
    """默认使用 CPU 分块模拟，显式启用设备端时调用原生反向。"""
    data = _arguments(args, kwargs)
    if not enabled():
        return _run_cpu_peer(data)
    if data["q"].device.type != "cuda":
        raise RuntimeError("设备端三方实现需要匹配的加速设备，请检查服务配置")
    return _run_device_peer(data)
