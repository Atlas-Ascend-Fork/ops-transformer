# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK adapter and fixture helpers for FlashGDN backward.

TestSpec hooks prepare fixture tensors before npu() is called.
The npu() entry forwards production parameters unchanged.
"""

import ast
import csv
import importlib
import inspect
import json
import logging
import sys
from functools import lru_cache, wraps
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

if __package__:
    from . import flash_gdn_grad_ttk_golden as reference
else:
    import flash_gdn_grad_ttk_golden as reference


__all__ = ["npu"]

_OPERATOR_ROOT = Path(__file__).resolve().parents[3]

_TENSOR_NAMES = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "do",
    "Akk",
    "metadata",
    "dht",
    "Aqk",
    "initial_state",
    "chunk_states",
    "w",
    "u",
    "v_new",
    "g_cumsum",
    "q_rstd",
    "k_rstd",
    "beta_sigmoid",
    "A_log",
    "dt_bias",
    "cu_seqlens",
    "seqused",
)
_MONITORS = []


def _load_operator():
    """CPU Golden 和 GPU peer 也会加载本文件，只有 NPU 路径才需要 DSL。"""
    root = str(_OPERATOR_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    operator = importlib.import_module("op_dsl.flash_gdn_grad")
    metadata = importlib.import_module("op_dsl.flash_gdn_grad_metadata")
    return operator, metadata.flash_gdn_grad_metadata


def _forward_scalar_cache(tensor, layout):
    if layout == "TND":
        return tensor.transpose(0, 1).contiguous()
    if layout in ("BSND", "BNSD"):
        return tensor.transpose(1, 2).contiguous()
    return tensor.contiguous()


def _sequence_spans(batch, storage, layout, cu_seqlens, seqused):
    """由 cu_seqlens / seqused 推导每条序列的 (start, length, chunks, first_chunk)。"""
    width = reference.CHUNK_SIZE
    spans = []
    first = offset = 0
    cu = None if cu_seqlens is None else cu_seqlens.detach().cpu().tolist()
    used = None if seqused is None else seqused.detach().cpu().tolist()
    for seq in range(batch):
        if layout == "TND":
            start = 0 if cu is None else int(cu[seq])
            length = storage if cu is None else int(cu[seq + 1]) - start
        elif used is not None:
            start, length = offset, int(used[seq])
            offset += length
        else:
            start, length = seq * storage, storage
        chunks = (length + width - 1) // width
        spans.append((start, length, chunks, first))
        first += chunks
    return tuple(spans)


def _gdng_forward_matrices(
    q,
    k,
    g,
    beta,
    A_log,
    dt_bias,
    metadata,
    layout,
    scale,
    fused_gate,
    fused_beta,
    negative,
    need_inverse=False,
    need_aqk=True,
    cu_seqlens=None,
    seqused=None,
):
    """Build test-only Aqk/Akk fixtures, batching up to 32 native chunks.

    Production backward prepares missing Aqk in its native kernel and requires
    Akk from forward. This helper is never called by the production operator.
    """
    operator, _ = _load_operator()
    info = operator._metadata.metadata_host_info(metadata)
    qt, kt, gt, bt = (
        operator._gdng_token_major(
            t, "BSND" if t.ndim == 3 and layout == "BNSD" else layout
        )
        for t in (q, k, g, beta)
    )
    heads, hv = qt.shape[1], gt.shape[1]
    ratio = hv // heads
    storage = q.shape[0] if layout == "TND" else q.shape[1 if layout == "BSND" else 2]
    batch = info.header[operator._metadata.HEADER_BATCH]
    sequences = _sequence_spans(batch, storage, layout, cu_seqlens, seqused)
    shape = (hv, storage, 64) if layout == "TND" else (batch, hv, storage, 64)
    aqk = q.new_zeros(shape, dtype=torch.bfloat16) if need_aqk else None
    akk = q.new_zeros(shape, dtype=torch.bfloat16) if need_inverse else None
    mask = torch.ones((64, 64), device=q.device, dtype=torch.bool).tril()
    identity = torch.eye(64, device=q.device)
    for seq, (start, length, count, _) in enumerate(sequences):
        origin = start if layout == "TND" else seq * storage
        for first in range(0, count, 32):
            size = min(32, count - first)
            sl = slice(origin + first * 64, origin + min(length, (first + size) * 64))
            valid = min(length - first * 64, size * 64)

            def chunks(t, scalar=False):
                if scalar:
                    t = t.unsqueeze(-1)
                t = torch.nn.functional.pad(t, (0, 0, 0, 0, 0, size * 64 - valid))
                return t.reshape(size, 64, hv, -1).permute(0, 2, 1, 3).float()

            K = chunks(kt[sl].repeat_interleave(ratio, dim=1))
            raw = chunks(gt[sl], scalar=True).squeeze(-1)
            if fused_gate:
                shifted = raw + (dt_bias[None, :, None] if dt_bias is not None else 0.0)
                step = -A_log.exp()[None, :, None] * reference.softplus_fp32(shifted)
            else:
                step = raw
            prefix = step.cumsum(-1)
            delta = prefix[..., :, None] - prefix[..., None, :]
            decay = torch.where(mask, delta, torch.zeros_like(delta)).exp()
            target = (
                (slice(None), slice(start + first * 64, start + first * 64 + valid))
                if layout == "TND"
                else (seq, slice(None), slice(first * 64, first * 64 + valid))
            )
            if need_aqk:
                Q = chunks(qt[sl].repeat_interleave(ratio, dim=1))
                m = torch.where(mask, (Q @ K.transpose(-1, -2)) * decay * scale, 0.0)
                aqk[target] = (
                    m.transpose(0, 1).reshape(hv, size * 64, 64)[:, :valid].bfloat16()
                )
            if need_inverse:
                raw_beta = chunks(bt[sl], scalar=True).squeeze(-1)
                b = (
                    raw_beta.sigmoid() * (2.0 if negative else 1.0)
                    if fused_beta
                    else raw_beta
                )
                lower = torch.tril(
                    (K @ K.transpose(-1, -2)) * decay * b[..., :, None], diagonal=-1
                )
                # Nilpotent power expansion in FP32 loses accuracy for
                # strongly correlated keys (notably Dk=1). Build this test-only
                # forward cache with a stable CPU triangular solve instead.
                system = lower.detach().cpu().to(torch.float64)
                eye = torch.eye(64, dtype=torch.float64)
                inverse = torch.linalg.solve_triangular(
                    system + eye,
                    eye.expand_as(system),
                    upper=False,
                    unitriangular=True,
                ).to(device=q.device, dtype=torch.float32)
                akk[target] = (
                    inverse.transpose(0, 1).reshape(hv, size * 64, 64)[:, :valid]
                ).to(torch.bfloat16)
    return aqk, akk


def prepare_forward_akk(
    q,
    k,
    v,
    g,
    beta,
    h0,
    a_log,
    dt_bias,
    metadata,
    layout,
    scale,
    activate,
    use_l2norm=True,
    allow_neg_eigval=False,
):
    """Framework/test helper; production backward still requires forward Akk."""
    if use_l2norm:
        q = (
            q.float() * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)
        ).to(q.dtype)
        k = (
            k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
        ).to(k.dtype)
    return _gdng_forward_matrices(
        q,
        k,
        g,
        beta,
        a_log,
        dt_bias,
        metadata,
        layout,
        q.shape[-1] ** -0.5 if scale is None else float(scale),
        a_log is not None,
        activate,
        allow_neg_eigval,
        need_inverse=True,
    )[1]


def _synth_akk(
    q,
    k,
    v,
    g,
    beta,
    h0,
    a_log,
    dt_bias,
    metadata,
    layout,
    scale,
    use_gate_in_kernel,
    use_beta_sigmoid_in_kernel,
    use_qk_l2norm_in_kernel,
    allow_neg_eigval=False,
):
    """TTK 侧造必需的 Akk（前向算子职责）；用例里 Akk 传 None 时使用。"""
    a = None if not use_gate_in_kernel or a_log is None else a_log.float().contiguous()
    bias = None if a is None or dt_bias is None else dt_bias.float().contiguous()
    return prepare_forward_akk(
        q,
        k,
        v,
        g,
        beta,
        h0,
        a,
        bias,
        metadata,
        layout,
        scale,
        use_beta_sigmoid_in_kernel,
        use_qk_l2norm_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
    )


def _saved_device(tensor):
    """TTK 在主机分配输入，保存模式在当前测试卡上造数；无卡单测沿用主机。"""
    npu = getattr(torch, "npu", None)
    if tensor.device.type == "cpu" and npu is not None and npu.is_available():
        return torch.device("npu", npu.current_device())
    return tensor.device


def _saved_matmul(left, right):
    """与重算一致，矩阵乘的输入取 BF16，累加及输出保留 FP32。"""
    left, right = left.bfloat16(), right.bfloat16()
    # 部分 torch_npu 版本只注册了普通 bmm。保留 BF16 舍入，再在原设备上做 FP32 矩阵乘。
    if (
        left.device.type == "npu"
        and hasattr(torch.ops.aten.bmm, "dtype")
        and torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::bmm.dtype", "PrivateUse1"
        )
    ):
        return torch.bmm(left, right, out_dtype=torch.float32)
    return torch.bmm(left.float(), right.float())


def _saved_prefix(steps):
    """每块独立计算门控前缀，按重算路径逐行补回 FP32 加法的舍入残差。"""
    width = reference.CHUNK_SIZE
    length, heads = steps.shape
    padded = torch.nn.functional.pad(steps, (0, 0, 0, -length % width))
    blocks = padded.reshape(-1, width, heads)
    prefix = torch.zeros_like(blocks[:, 0])
    low = torch.zeros_like(prefix)
    result = []
    for gate in blocks.unbind(1):
        summed = prefix + gate
        carried = summed - prefix
        roundoff = (prefix - (summed - carried)) + (gate - carried)
        tail = low + roundoff
        prefix = summed + tail
        low = tail - (prefix - summed)
        result.append(prefix)
    return torch.stack(result, dim=1).reshape(-1, heads)[:length]


def _synth_saved_caches(operator, data, metadata, akk, activated, scale):
    """在输入准备阶段用小算子重建保存缓存，复用两种模式共有的归一化输入和 Akk。"""
    device = _saved_device(data["k"])
    layout = data["layout"]
    info = operator._metadata.metadata_host_info(metadata)
    width = reference.CHUNK_SIZE
    batch = info.header[operator._metadata.HEADER_BATCH]
    storage = data["k"].shape[0 if layout == "TND" else 1 if layout == "BSND" else 2]
    sequences = _sequence_spans(
        batch, storage, layout, data.get("cu_seqlens"), data.get("seqused")
    )

    def tokens(tensor):
        """向量按公开布局展开，标量的末维始终是头数。"""
        order = "BSND" if tensor.ndim == 3 and layout == "BNSD" else layout
        return operator._gdng_token_major(tensor.detach(), order).to(device)

    q, k, v = (tokens(data[name]) for name in ("q", "k", "v"))
    hq, hv, dk, dv = k.shape[1], v.shape[1], k.shape[-1], v.shape[-1]
    beta = tokens(activated).float()
    step = tokens(data["g"]).float()
    if data["use_gate_in_kernel"]:
        if data["dt_bias"] is not None:
            step = step + data["dt_bias"].to(device)
        step = -data["A_log"].to(device).exp() * reference.softplus_fp32(step)

    matrix = akk.to(device)
    aqk = torch.zeros_like(matrix)
    caches = {
        name: torch.zeros((len(k), hv, size), device=device, dtype=torch.bfloat16)
        for name, size in (("w", dk), ("u", dv), ("v_new", dv))
    }
    caches["g_cumsum"] = torch.zeros_like(step)
    count = (storage + width - 1) // width
    prefix = (count + batch, hv) if layout == "TND" else (batch, count, hv)
    states = torch.zeros((*prefix, dv, dk), device=device, dtype=torch.bfloat16)
    h0 = data["initial_state"]
    initial = (
        torch.zeros((batch, hv, dv, dk), device=device)
        if h0 is None
        else h0.to(device).float()
    )
    for seq, (start, length, chunks, _) in enumerate(sequences):
        if not length:
            continue
        state = initial[seq]
        origin = start if layout == "TND" else seq * storage
        valid = slice(origin, origin + length)
        caches["g_cumsum"][valid] = _saved_prefix(step[valid])
        for chunk in range(chunks):
            offset = chunk * width
            live = min(width, length - offset)
            sl = slice(origin + offset, origin + offset + live)
            if layout == "TND":
                states[start // width + seq + chunk] = state.bfloat16()
                index = (slice(None), sl, slice(live))
            else:
                states[seq, chunk] = state.bfloat16()
                index = (seq, slice(None), slice(offset, offset + live), slice(live))
            inverse = matrix[index]
            query, key = (
                t[sl].repeat_interleave(hv // hq, dim=1).transpose(0, 1) for t in (q, k)
            )
            value = v[sl].transpose(0, 1)
            b = beta[sl].transpose(0, 1)
            gamma = caches["g_cumsum"][sl].transpose(0, 1)
            # 复用同一份前缀，只计算有效下三角的指数，避免上三角溢出。
            delta = gamma[:, :, None] - gamma[:, None, :]
            decay = delta.tril().exp().tril()
            aqk[index] = (
                _saved_matmul(query, key.transpose(1, 2)) * decay * scale
            ).bfloat16()
            weighted_key = key.float() * (b * gamma.exp())[..., None]
            weighted_value = value.float() * b[..., None]
            w = _saved_matmul(inverse, weighted_key).bfloat16()
            u = _saved_matmul(inverse, weighted_value).bfloat16()
            corrected = u.float() - _saved_matmul(w, state.transpose(1, 2))
            for name, tensor in (("w", w), ("u", u), ("v_new", corrected.bfloat16())):
                caches[name][sl] = tensor.transpose(0, 1)
            # 状态递推先对未舍入的修正值施加衰减，再在矩阵乘入口转为 BF16。
            last = gamma[:, -1:]
            decayed = corrected * (last - gamma).exp()[..., None]
            state = state * last.exp()[..., None] + _saved_matmul(
                decayed.transpose(1, 2), key
            )

    for name, tensor in caches.items():
        if layout == "TND":
            caches[name] = tensor.transpose(0, 1).contiguous()
        else:
            caches[name] = (
                tensor.reshape(batch, storage, *tensor.shape[1:])
                .transpose(1, 2)
                .contiguous()
            )
    caches["chunk_states"] = states
    caches["Aqk"] = aqk
    return caches


def npu(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    do: Tensor,
    Akk: Tensor,
    metadata: Tensor,
    *,
    dht: Optional[Tensor] = None,
    Aqk: Optional[Tensor] = None,
    initial_state: Optional[Tensor] = None,
    chunk_states: Optional[Tensor] = None,
    w: Optional[Tensor] = None,
    u: Optional[Tensor] = None,
    v_new: Optional[Tensor] = None,
    g_cumsum: Optional[Tensor] = None,
    q_rstd: Optional[Tensor] = None,
    k_rstd: Optional[Tensor] = None,
    beta_sigmoid: Optional[Tensor] = None,
    A_log: Optional[Tensor] = None,
    dt_bias: Optional[Tensor] = None,
    cu_seqlens: Optional[Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    strategy: str = "auto",
    layout: str = "TND",
):
    """Forward the production parameters unchanged, including None inputs."""
    operator, _ = _load_operator()
    return operator.flash_gdn_grad_npu(
        q,
        k,
        v,
        g,
        beta,
        do,
        Akk,
        metadata,
        dht=dht,
        Aqk=Aqk,
        initial_state=initial_state,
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
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        layout=layout,
    )


@lru_cache(maxsize=1)
def _case_records():
    records = {}
    for path in (Path(__file__).resolve().parents[1] / "cases").glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    detail = json.loads(row["remark"])
                except (ValueError, TypeError):
                    detail = ast.literal_eval(row["remark"])
                if row["testcase_name"] in records:
                    raise ValueError("Duplicate TTK testcase name")
                attributes = ast.literal_eval(row["attributes"])
                detail["provided_tensors"] = [
                    name for name in attributes if name in _TENSOR_NAMES
                ]
                records[row["testcase_name"]] = detail
    return records


def _arguments(args, kwargs):
    signature = inspect.signature(npu)
    bound = signature.bind(
        *args, **{k: v for k, v in kwargs.items() if k in signature.parameters}
    )
    bound.apply_defaults()
    return bound.arguments


def _copy_fixture(target, value):
    # Missing or malformed inputs stay missing/malformed for the real guard.
    if (
        isinstance(target, torch.Tensor)
        and isinstance(value, torch.Tensor)
        and target.shape == value.shape
        and target.dtype == value.dtype
    ):
        target.copy_(value)


def _metadata_fixture(module, q, v, layout, cu_seqlens, seqused):
    storage = q.shape[0 if layout == "TND" else 1 if layout == "BSND" else 2]
    head_axis = 1 if layout in ("TND", "BNSD") else 2
    qk_heads = q.shape[head_axis]
    heads = v.shape[head_axis]
    batch = cu_seqlens.numel() - 1 if layout == "TND" else q.shape[0]
    core_num = module.MAX_ACTIVE_AIC_CORES
    if hasattr(torch, "npu") and torch.npu.is_available():
        core_num = module._metadata_core_num(f"npu:{torch.npu.current_device()}")
    return module.build_cpu_metadata_words(
        batch,
        qk_heads,
        heads,
        storage,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        layout=layout,
        core_num=core_num,
    )


def _prepare_inputs(*args, **kwargs):
    """Fill only CSV-allocated tensors; never replace None or change an ABI."""
    record = _case_records().get(kwargs.get("testcase_name"))
    if record is not None:
        declared = _arguments(args, kwargs)
        data = declared
        fixture = record.get("test_fixture", {})
        baseline = fixture.get("baseline_inputs")
        if baseline is not None:
            # Generate a valid fixture independently of the declared violation.
            # Copy only matching tensors; invalid shapes/dtypes/None stay intact.
            tensors = {
                name: None
                if shape is None
                else torch.zeros(shape, dtype=getattr(torch, dtype))
                for name, shape, dtype in zip(
                    _TENSOR_NAMES, baseline["shapes"], baseline["dtypes"]
                )
            }
            data = _arguments((), dict(tensors, **baseline["attributes"]))

        def write(name, value):
            if data is not declared:
                _copy_fixture(data[name], value)
            if name not in record["provided_tensors"]:
                _copy_fixture(declared[name], value)

        layout = data["layout"]
        can_prepare = layout in ("TND", "BSND", "BNSD") and all(
            data[name] is not None for name in ("q", "k", "v", "g", "beta", "do")
        )
        if can_prepare:
            names = (
                "q",
                "k",
                "v",
                "g",
                "beta",
                "do",
                "dht",
                "initial_state",
                "A_log",
                "dt_bias",
            )
            prepared = reference.prepare_case_inputs(
                *(data[name] for name in names),
                fixture_seed=fixture.get("fixture_seed", -1),
                fixture_ranges=fixture.get("fixture_ranges", ""),
                value_profile=fixture.get("value_profile", "standard"),
            )
            for name, value in zip(names, prepared):
                write(name, value)
            q, k, qr, kr = reference.prepare_normalized_qk_fixture(
                data["q"], data["k"], layout
            )
            for name, value in zip(("q", "k", "q_rstd", "k_rstd"), (q, k, qr, kr)):
                write(name, value)
            activated = data["beta"]
            if data["use_beta_sigmoid_in_kernel"]:
                activated = data["beta"].float().sigmoid()
                if data["allow_neg_eigval"]:
                    activated = activated * 2.0
                write("beta_sigmoid", _forward_scalar_cache(activated, layout))
            cu, used = reference._test_sequence_boundaries(
                data["q"], layout, None, None, fixture.get("sequence_lengths")
            )
            if layout == "TND" and cu is None:
                cu = torch.tensor([0, data["q"].shape[0]], dtype=torch.int32)
            write("cu_seqlens", cu)
            write("seqused", used)
            operator, _ = _load_operator()
            metadata = _metadata_fixture(
                operator._metadata, data["q"], data["v"], layout, cu, used
            )
            write("metadata", metadata)
            saved_names = ("chunk_states", "w", "u", "v_new", "g_cumsum")
            need_saved = data["disable_recompute"] and any(
                data[n] is not None for n in saved_names
            )
            gate_available = not data["use_gate_in_kernel"] or data["A_log"] is not None
            if gate_available and (
                data["Akk"] is not None or need_saved or data["Aqk"] is not None
            ):
                scale = (
                    data["q"].shape[-1] ** -0.5
                    if data["scale"] is None
                    else data["scale"]
                )
                aqk, akk = _gdng_forward_matrices(
                    data["q"],
                    data["k"],
                    data["g"],
                    data["beta"],
                    data["A_log"],
                    data["dt_bias"],
                    metadata,
                    layout,
                    scale,
                    data["use_gate_in_kernel"],
                    data["use_beta_sigmoid_in_kernel"],
                    data["allow_neg_eigval"],
                    need_inverse=True,
                    need_aqk=not need_saved and data["Aqk"] is not None,
                    cu_seqlens=cu,
                    seqused=used,
                )
                write("Akk", akk)
                if need_saved:
                    caches = _synth_saved_caches(
                        operator, data, metadata, akk, activated, scale
                    )
                    for name, value in caches.items():
                        write(name, value)
                elif aqk is not None:
                    write("Aqk", aqk)


def _npu_preprocess(*args, **kwargs):
    """Verify normal metadata; instrument expected-error cases without catching."""
    for monitor in _MONITORS:
        monitor.stop()
    _MONITORS.clear()
    record = _case_records().get(kwargs.get("testcase_name"))
    if record is None:
        return
    operator, build_metadata = _load_operator()
    if "expected_exception" in record:
        hooks = []
        counters = {}
        launch_hooks = (
            "_launch_backward_program",
            "_launch_recompute_program",
            "_prepare_backward_inputs",
            "_run_backward",
        )
        boundaries = launch_hooks + (
            ("_resolve_backward_metadata",)
            if "expected_metadata_resolution_calls" in record
            else ()
        )
        for name in boundaries:
            if hasattr(operator, name):
                monitor = patch.object(
                    operator,
                    name,
                    side_effect=AssertionError(
                        "GDNG_UNEXPECTED_COMPUTE: invalid inputs reached " + name
                    ),
                )
                counters[name] = monitor.start()
                _MONITORS.append(monitor)
                hooks.append(name)
        if not hooks:
            raise AssertionError("No backward launch hooks found")
        public_entry = operator.flash_gdn_grad_npu

        @wraps(public_entry)
        def observe(*call_args, **call_kwargs):
            try:
                return public_entry(*call_args, **call_kwargs)
            except Exception as error:
                logging.info(
                    "GDNG_PUBLIC_EXCEPTION %s",
                    json.dumps(
                        dict(
                            name=record["name"],
                            testcase=kwargs["testcase_name"],
                            exception=type(error).__name__,
                            message=str(error),
                            main_backward_launches=sum(
                                counters[name].call_count
                                for name in launch_hooks
                                if name in counters
                            ),
                            metadata_resolution_calls=(
                                counters["_resolve_backward_metadata"].call_count
                                if "_resolve_backward_metadata" in counters
                                else 0
                            ),
                        )
                    ),
                )
                raise  # Preserve the original exception and its type.

        observer = patch.object(operator, "flash_gdn_grad_npu", new=observe)
        observer.start()
        _MONITORS.append(observer)
        logging.info(
            "GDNG_GUARD_MONITOR %s",
            json.dumps(
                dict(
                    name=record["name"],
                    hooks=hooks,
                    testcase=kwargs["testcase_name"],
                )
            ),
        )
        return
    data = _arguments(args, kwargs)
    info = operator._metadata.metadata_host_info(data["metadata"])
    batch = info.header[operator._metadata.HEADER_BATCH]
    cu, used = data["cu_seqlens"], data["seqused"]
    if data["layout"] == "TND" and cu is None:
        cu = torch.tensor(
            [0, info.header[operator._metadata.HEADER_STORAGE_LENGTH]],
            device=data["q"].device,
            dtype=torch.int32,
        )
    actual = build_metadata(
        cu_seqlens=cu,
        seqused=used,
        layout=data["layout"],
        batch_size=batch,
        n_heads_qk=data["q"].shape[2 if data["layout"] == "BSND" else 1],
        n_heads_v=info.header[operator._metadata.HEADER_VALUE_HEADS],
        seqlens=info.header[operator._metadata.HEADER_STORAGE_LENGTH],
    )
    if not torch.equal(actual.cpu(), data["metadata"].cpu()):
        raise AssertionError(
            "CPU fixture metadata differs from the real metadata producer"
        )
