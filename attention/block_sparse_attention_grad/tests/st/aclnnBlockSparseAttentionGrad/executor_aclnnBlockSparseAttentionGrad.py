# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""aclnnBlockSparseAttentionGrad ATK executor.

Same split as executor_aclnnSparseFlashMlaGrad:
  execute_aclnnBlockSparseAttentionGrad   CPU formula. ATK runs it twice for
                                          cv_fused_double_benchmark: once in fp32
                                          (golden) and once in fp16/bf16 (benchmark).
  pyaclnn_execute_aclnnBlockSparseAttentionGrad
                                          aclnn adapter. The device node must use
                                          backend pyaclnn so this path, not the CPU
                                          formula, is what runs.

The block mask and the forward pair (attentionOut, softmaxLse) are rebuilt from
the case itself on both sides, so CPU and NPU workers agree without a shared
golden_path. The binary cache under BSAG_GOLDEN_ROOT only memoises the CPU
result; the math is untouched.
"""

import ctypes
import hashlib
import json
import math
import os
import tempfile

import torch
import numpy as np

from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import nnopbase
from atk.configs.dataset_config import InputDataset

NPU_AICORE_ERROR_PATTERNS = [
    "aic-error",
    "aicore error",
    "DDR address out of range",
    "aic overflow",
    "aic underflow",
    "TSCH timeout",
    "Device kernel error",
    "bad address",
]

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _tensor_hash(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _bit_view(tensor):
    integer_dtype = {
        torch.float16: torch.int16,
        torch.bfloat16: torch.int16,
        torch.float32: torch.int32,
        torch.float64: torch.int64,
    }[tensor.dtype]
    return tensor.contiguous().view(integer_dtype)


def _ensure_deterministic(case_id):
    torch.use_deterministic_algorithms(True)
    acl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
    acl.aclrtCtxSetSysParamOpt.argtypes = [ctypes.c_int, ctypes.c_int64]
    acl.aclrtCtxGetSysParamOpt.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    value = ctypes.c_int64(-1)
    if (
        acl.aclrtCtxSetSysParamOpt(0, 1)
        or acl.aclrtCtxGetSysParamOpt(0, ctypes.byref(value))
        or value.value != 1
    ):
        raise RuntimeError("BSAG deterministic context readback failed")
    print(
        "BSAG_DETERMINISTIC "
        + json.dumps(
            {
                "id": case_id,
                "torch": torch.are_deterministic_algorithms_enabled(),
                "acl": value.value,
            }
        ),
        flush=True,
    )


def _ceil_div(a, b):
    return int((a + b - 1) // b)


def _get_block_mask(
    batch,
    q_heads,
    seq_q,
    seq_kv,
    block_x,
    block_y,
    sparse_ratio=0.17,
    device="cpu",
    seed=None,
):
    q_blocks = _ceil_div(seq_q, block_x)
    kv_blocks = _ceil_div(seq_kv, block_y)
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(int(seed) & 0x7FFFFFFF)
    mask = (
        torch.rand(
            batch, q_heads, q_blocks, kv_blocks, device=device, generator=generator
        )
        < sparse_ratio
    )
    mask[..., 0] = True
    return mask.to(torch.uint8)


def _mask_seed(layout, q_shape, k_shape, block_x, block_y, num_kv_heads, seqlens=None):
    """Stable seed so CPU and NPU workers build the same block mask."""
    key = f"{layout}|{tuple(q_shape)}|{tuple(k_shape)}|{block_x}|{block_y}|{num_kv_heads}|{seqlens}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _tnd_seqlens(kwargs):
    """Actual per-batch lengths carried by the fixture attrs actualSeqLen0..3."""
    lens = []
    for i in range(4):
        val = kwargs.get(f"actualSeqLen{i}", 0)
        try:
            val = int(val)
        except (TypeError, ValueError):
            val = 0
        if val > 0:
            lens.append(val)
    return lens


def _cumulative(seqlens):
    cu = []
    total = 0
    for seq in seqlens:
        total += seq
        cu.append(total)
    return tuple(cu)


def _expand_block_mask(block_mask, block_x, block_y, seq_q, seq_kv):
    mask_bool = block_mask.ne(0)
    expanded = mask_bool.repeat_interleave(block_x, dim=-2).repeat_interleave(
        block_y, dim=-1
    )
    return expanded[..., :seq_q, :seq_kv]


def _broadcast_kv(num_heads, num_kv_heads, kv_tensor):
    factor = num_heads // num_kv_heads
    if factor == 1:
        return kv_tensor
    # Contiguous Q-head groups share a KV head: [k0, k0, k1, k1],
    # matching the [B, N2, G, S2, D] gradient reduction below.
    return kv_tensor.repeat_interleave(factor, dim=1)


# ---------------------------------------------------------------------------
# Golden / forward binary cache
#
# Saves the CPU reference gradients (dq/dk/dv) as standalone golden files
# (dq_golden.pt / dk_golden.pt / dv_golden.pt, or *_benchmark.pt for fp16/bf16
# inputs) and caches the forward pair (attentionOut, softmaxLse). A fingerprint
# marker is written next to them so a cache produced from different input data
# is never reused. Caching only wraps the existing computation; the math is
# untouched.
# ---------------------------------------------------------------------------
_CACHE_DIRS = {}
# Overridden per run by BSAG_GOLDEN_ROOT. The default keeps the cache out of the
# repository: one directory per case under the system temp dir.
_DEFAULT_CACHE_ROOT = os.path.join(tempfile.gettempdir(), "bsag_golden_cache", "Accu")


def _reference_kind(dtype):
    """Same naming rule as execute_aclnnBlockSparseAttentionGrad.py:
    fp32 workers save 'golden', fp16/bf16 workers save 'benchmark'."""
    return "golden" if dtype == torch.float32 else "benchmark"


def _reference_tag(dtype):
    return "%s_%s" % (_reference_kind(dtype), str(dtype).replace("torch.", ""))


def _cache_dir(case_id):
    key = str(case_id)
    if key in _CACHE_DIRS:
        return _CACHE_DIRS[key]
    safe_id = key.replace("/", "_").replace("\\", "_")
    root = os.environ.get("BSAG_GOLDEN_ROOT", _DEFAULT_CACHE_ROOT).rstrip("/")
    candidates = [
        os.path.join(root, safe_id),
        os.path.join(".", "bsag_golden_cache", safe_id),
    ]
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
            probe = os.path.join(path, ".probe_%d" % os.getpid())
            with open(probe, "w") as handle:
                handle.write("ok")
            os.remove(probe)
            _CACHE_DIRS[key] = path
            return path
        except OSError as exc:
            print("[bsag-cache] 缓存目录不可用 (%s): %s" % (exc, path), flush=True)
    _CACHE_DIRS[key] = None
    return None


def _tensor_fingerprint(tensor, chunk_bytes=1 << 26):
    """SHA-256 over the whole tensor, streamed in host-memory chunks.

    Sampling is not safe: changing one element that falls outside the sampled
    stride keeps the key unchanged, so a replayed case would reuse the stale
    forward pair and gradients. Every byte is hashed instead; chunks bound the
    peak host memory so the large TND inputs still stream instead of being
    copied to CPU in one piece.
    """
    if tensor is None:
        return "none"
    t = tensor.detach()
    if t.numel() == 0:
        return "%s%sempty" % (t.dtype, tuple(t.shape))
    digest = hashlib.sha256()
    digest.update(("%s%s" % (t.dtype, tuple(t.shape))).encode())
    flat = t.reshape(-1)
    step = max(1, chunk_bytes // max(flat.element_size(), 1))
    for start in range(0, flat.numel(), step):
        chunk = flat[start : start + step].cpu().contiguous()
        digest.update(chunk.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _forward_fingerprint(tensor, input_dtype):
    """Fingerprint after the same dtype cast `_forward_inputs` performs.

    CPU workers may receive fp32-promoted inputs while pyaclnn receives the
    declared fp16/bf16 tensor. Both write the same `_fwd.pt` file, so hashing
    the raw dtype makes their keys permanently disagree and every rerun misses
    the cache (then recomputes the full [B,N,S,S] attention, ~800GB at S=53248).
    """
    if tensor is None:
        return "none"
    if (
        input_dtype is not None
        and tensor.is_floating_point()
        and tensor.dtype != input_dtype
    ):
        tensor = tensor.to(input_dtype)
    return _tensor_fingerprint(tensor)


def _cache_key(*parts):
    text = "|".join(str(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _golden_key(
    tensors,
    layout,
    num_kv_heads,
    scale,
    block_x,
    block_y,
    block_mask,
    input_dtype,
    declared_dtype,
    seqlens,
):
    return _cache_key(
        "golden",
        layout,
        num_kv_heads,
        float(scale),
        block_x,
        block_y,
        str(input_dtype),
        str(declared_dtype),
        tuple(seqlens) if seqlens is not None else None,
        _tensor_fingerprint(tensors["query"]),
        _tensor_fingerprint(tensors["key"]),
        _tensor_fingerprint(tensors["value"]),
        _tensor_fingerprint(tensors["dout"]),
        _tensor_fingerprint(block_mask),
    )


def _golden_file_names(dtype):
    kind = _reference_kind(dtype)
    return ["%s_%s.pt" % (name, kind) for name in ("dq", "dk", "dv")]


def _load_golden(case_id, dtype, expected_key, stored_dtype=None):
    """Load dq/dk/dv golden files; only when the fingerprint marker matches.

    `stored_dtype` guards against the shared dq_benchmark.pt name being
    overwritten by a run with a different input dtype.
    """
    directory = _cache_dir(case_id)
    if not directory:
        return None
    names = _golden_file_names(dtype)
    marker = os.path.join(directory, "%s.key" % _reference_tag(dtype))
    paths = [os.path.join(directory, name) for name in names]
    if not os.path.exists(marker) or not all(os.path.exists(p) for p in paths):
        return None
    try:
        with open(marker) as handle:
            stored_key = handle.read().strip()
        if stored_key != expected_key:
            print("[bsag-cache] golden 指纹不匹配，重新计算: %s" % marker, flush=True)
            return None
        payload = tuple(torch.load(path, map_location="cpu") for path in paths)
        if stored_dtype is not None and any(t.dtype != stored_dtype for t in payload):
            print(
                "[bsag-cache] golden dtype 变化，重新计算: %s" % ", ".join(names),
                flush=True,
            )
            return None
        print("[bsag-cache] golden 命中: %s" % ", ".join(names), flush=True)
        return payload
    except Exception as exc:
        print("[bsag-cache] golden 读取失败 (%s)，重新计算" % exc, flush=True)
        return None


def _save_golden(case_id, dtype, key, dq, dk, dv):
    directory = _cache_dir(case_id)
    if not directory:
        return
    names = _golden_file_names(dtype)
    marker = os.path.join(directory, "%s.key" % _reference_tag(dtype))
    try:
        for name, tensor in zip(names, (dq, dk, dv)):
            path = os.path.join(directory, name)
            tmp_path = "%s.%d.tmp" % (path, os.getpid())
            torch.save(tensor.detach().cpu(), tmp_path)
            os.replace(tmp_path, path)
        tmp_marker = "%s.%d.tmp" % (marker, os.getpid())
        with open(tmp_marker, "w") as handle:
            handle.write(key)
        os.replace(tmp_marker, marker)
        print("[bsag-cache] golden 已保存: %s" % ", ".join(names), flush=True)
    except Exception as exc:
        print("[bsag-cache] golden 保存失败 (%s): %s" % (exc, directory), flush=True)


def _forward_cache_name(dtype):
    return "%s_fwd.pt" % _reference_tag(dtype)


def _forward_key(
    tensors,
    layout,
    num_kv_heads,
    scale,
    block_x,
    block_y,
    block_mask,
    input_dtype,
    seqlens,
):
    return _cache_key(
        "fwd",
        layout,
        num_kv_heads,
        float(scale),
        block_x,
        block_y,
        str(input_dtype),
        tuple(seqlens) if seqlens is not None else None,
        _forward_fingerprint(tensors["query"], input_dtype),
        _forward_fingerprint(tensors["key"], input_dtype),
        _forward_fingerprint(tensors["value"], input_dtype),
        _tensor_fingerprint(block_mask),
    )


def _load_forward(case_id, dtype, expected_key):
    directory = _cache_dir(case_id)
    if not directory:
        return None
    path = os.path.join(directory, _forward_cache_name(dtype))
    if not os.path.exists(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        print("[bsag-cache] forward 读取失败 (%s)，重新计算" % exc, flush=True)
        return None
    if payload.get("key") != expected_key:
        print("[bsag-cache] forward 指纹不匹配，重新计算: %s" % path, flush=True)
        return None
    print("[bsag-cache] forward 命中: %s" % path, flush=True)
    return payload["attention_out"], payload["softmax_lse"]


def _save_forward(case_id, dtype, key, attention_out, softmax_lse):
    directory = _cache_dir(case_id)
    if not directory:
        return
    path = os.path.join(directory, _forward_cache_name(dtype))
    try:
        tmp_path = "%s.%d.tmp" % (path, os.getpid())
        torch.save(
            {
                "key": key,
                "attention_out": attention_out.detach().cpu(),
                "softmax_lse": softmax_lse.detach().cpu(),
            },
            tmp_path,
        )
        os.replace(tmp_path, path)
        print("[bsag-cache] forward 已保存: %s" % path, flush=True)
    except Exception as exc:
        print("[bsag-cache] forward 保存失败 (%s): %s" % (exc, path), flush=True)


def _forward_inputs_cached(
    tensors,
    layout,
    num_kv_heads,
    scale,
    block_x,
    block_y,
    block_mask,
    input_dtype,
    seqlens,
    case_id,
):
    key = _forward_key(
        tensors,
        layout,
        num_kv_heads,
        scale,
        block_x,
        block_y,
        block_mask,
        input_dtype,
        seqlens,
    )
    cached = _load_forward(case_id, input_dtype, key)
    if cached is not None:
        return cached
    output, lse = _forward_inputs(
        tensors,
        layout,
        num_kv_heads,
        scale,
        block_x,
        block_y,
        block_mask,
        input_dtype,
        seqlens,
        case_id,
    )
    _save_forward(case_id, input_dtype, key, output, lse)
    return output, lse


# Softmax forward keeps three fp32 temporaries of shape [B, N, rows, S2].
# For S=53248 the full-row version needs ~800GB, which looked like a hang;
# chunk query rows so peak memory stays around this budget.
_FWD_CHUNK_BUDGET = int(os.environ.get("BSAG_FWD_CHUNK_BUDGET", str(4 << 30)))


def _forward_row_chunk(batch, heads, seq_q, seq_kv, block_x, itemsize=4):
    per_row = max(1, batch * heads * seq_kv * itemsize * 3)
    rows = max(1, _FWD_CHUNK_BUDGET // per_row)
    if block_x > 0:
        rows = max(block_x, (rows // block_x) * block_x)
    return int(min(max(rows, 1), max(seq_q, 1)))


def _forward_inputs(
    tensors,
    layout,
    num_kv_heads,
    scale,
    block_x,
    block_y,
    block_mask,
    input_dtype,
    seqlens,
    case_id,
):
    # 各后端按原 dtype 的输入数值构造一致的前向关联数据。
    q, k, v = [
        tensors[name].detach().cpu().to(input_dtype).float()
        for name in ("query", "key", "value")
    ]

    def bnsd_forward(qb, kb, vb, mask):
        kb = _broadcast_kv(qb.shape[1], num_kv_heads, kb)
        vb = _broadcast_kv(qb.shape[1], num_kv_heads, vb)
        seq_q, seq_kv = qb.shape[2], kb.shape[2]
        chunk = _forward_row_chunk(qb.shape[0], qb.shape[1], seq_q, seq_kv, block_x)
        full_bytes = qb.shape[0] * qb.shape[1] * seq_q * seq_kv * 4 * 3

        def chunk_forward(start, end):
            # start is block-aligned so expanding only this block-row range
            # gives exactly the same visibility as the full mask.
            block_start = start // block_x
            block_end = _ceil_div(end, block_x)
            visible = _expand_block_mask(
                mask[..., block_start:block_end, :],
                block_x,
                block_y,
                end - start,
                seq_kv,
            )

            scores = torch.matmul(qb[:, :, start:end], kb.transpose(-1, -2)) * scale
            scores.masked_fill_(~visible, -float("inf"))

            maximum = scores.amax(dim=-1, keepdim=True)
            if not torch.isfinite(maximum).all():
                raise ValueError(
                    "case %s: 存在全 mask 行或非有限分数，无法构造有限 LSE" % case_id
                )
            exp_scores = torch.exp(scores - maximum)
            denominator = exp_scores.sum(dim=-1, keepdim=True)
            probability = exp_scores / denominator

            output = torch.matmul(probability, vb)
            lse = maximum + torch.log(denominator)
            return output, lse

        if full_bytes <= _FWD_CHUNK_BUDGET or chunk >= seq_q:
            return chunk_forward(0, seq_q)

        outputs, lses = [], []
        for start in range(0, seq_q, chunk):
            end = min(start + chunk, seq_q)
            out, lse = chunk_forward(start, end)
            outputs.append(out)
            lses.append(lse)
        return torch.cat(outputs, dim=2), torch.cat(lses, dim=2)

    if layout == "BNSD":
        output, lse = bnsd_forward(q, k, v, block_mask)

    elif layout == "BSND":
        output, lse = bnsd_forward(
            q.permute(0, 2, 1, 3).contiguous(),
            k.permute(0, 2, 1, 3).contiguous(),
            v.permute(0, 2, 1, 3).contiguous(),
            block_mask,
        )
        output = output.permute(0, 2, 1, 3)
        # BSND 的 LSE 按接口要求保持 BNS1。

    elif layout == "TND":
        if not seqlens or sum(seqlens) != q.shape[0] or sum(seqlens) != k.shape[0]:
            raise ValueError("TND 分段长度与 Q/K token 数不一致")

        outputs, lses = [], []
        offset = 0
        for batch, length in enumerate(seqlens):
            segment = slice(offset, offset + length)
            offset += length

            qb, kb, vb = [
                x[segment].permute(1, 0, 2).unsqueeze(0).contiguous() for x in (q, k, v)
            ]

            ob, lb = bnsd_forward(qb, kb, vb, block_mask[batch : batch + 1])

            outputs.append(ob[0].permute(1, 0, 2))
            lses.append(lb[0].permute(1, 0, 2))

        output, lse = torch.cat(outputs), torch.cat(lses)

    else:
        raise ValueError(f"Unsupported layout: {layout}")

    output = output.to(input_dtype).contiguous()
    lse = lse.float().contiguous()

    print(
        "BSAG_FORWARD "
        + json.dumps(
            {
                "id": case_id,
                "layout": layout,
                "worker_input_dtype": str(tensors["query"].dtype),
                "attention_out_sha256": _tensor_hash(output),
                "softmax_lse_sha256": _tensor_hash(lse),
            }
        ),
        flush=True,
    )

    return output, lse


def _cpu_golden_bnsd(
    q,
    k,
    v,
    dout,
    attn_out,
    block_mask,
    block_x,
    block_y,
    scale,
    num_kv_heads,
    input_dtype,
    softmax_lse,
):
    """Consume the same rounded O and FP32 LSE supplied to the NPU.

    The low-dtype worker rounds P/dS to its input dtype. The promoted FP32
    worker keeps P/dS and returned gradients in FP32 for the golden.
    """
    batch, q_heads, seq_q, dim = q.shape
    seq_kv = k.shape[2]
    q_f, k_f, v_f, do_f = [x.float() for x in (q, k, v, dout)]
    k_f = _broadcast_kv(q_heads, num_kv_heads, k_f)
    v_f = _broadcast_kv(q_heads, num_kv_heads, v_f)
    visible = _expand_block_mask(block_mask, block_x, block_y, seq_q, seq_kv)
    scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale
    # The kernel evaluates QK at the operator dtype, so the exponential it
    # consumes differs from an fp32 score by one rounding step. Model that here.
    scores = scores.to(input_dtype).float()
    scores.masked_fill_(~visible, -float("inf"))
    probability = torch.exp(scores - softmax_lse.float())
    dp = torch.matmul(do_f, v_f.transpose(-1, -2))
    # dP is a Cube result and is stored as an operator-dtype tile before the
    # Vector unit subtracts the softmax-gradient reduction from it. The
    # reduction itself comes from the rounded attention output and stays in
    # fp32, so dS keeps the dtype rounding residue of dP instead of cancelling
    # against a reduction that carries the very same rounding.
    dp = dp.to(input_dtype).float()
    attn_f = attn_out.float()
    reduction = (do_f * attn_f).sum(dim=-1, keepdim=True)
    # dS is one operator-dtype tile, so the two products are rounded together.
    ds = probability * (dp - reduction)
    p_cube = probability.to(input_dtype).float()
    ds_cube = ds.to(input_dtype).float()
    dv = torch.matmul(p_cube.transpose(-1, -2), do_f)
    dq = torch.matmul(ds_cube, k_f) * scale
    dk = torch.matmul(ds_cube.transpose(-1, -2), q_f) * scale
    if q_heads != num_kv_heads:
        group = q_heads // num_kv_heads
        dk = dk.reshape(batch, num_kv_heads, group, seq_kv, dim).sum(dim=2)
        dv = dv.reshape(batch, num_kv_heads, group, seq_kv, dim).sum(dim=2)
    return dq.to(q.dtype), dk.to(q.dtype), dv.to(q.dtype), softmax_lse


def _cpu_golden_tnd(
    q,
    k,
    v,
    dout,
    attn_out,
    block_mask,
    block_x,
    block_y,
    scale,
    num_kv_heads,
    seqlens,
    input_dtype,
    softmax_lse,
):
    if sum(seqlens) != q.shape[0] or sum(seqlens) != k.shape[0]:
        raise ValueError("TND segment lengths do not match Q/K token counts")
    parts = [[], [], []]
    offset = 0
    for batch, length in enumerate(seqlens):
        segment = slice(offset, offset + length)
        offset += length
        args = [
            x[segment].permute(1, 0, 2).unsqueeze(0).contiguous()
            for x in (q, k, v, dout, attn_out)
        ]
        lse = softmax_lse[segment].permute(1, 0, 2).unsqueeze(0).contiguous()
        outputs = _cpu_golden_bnsd(
            *args,
            block_mask[batch : batch + 1],
            block_x,
            block_y,
            scale,
            num_kv_heads,
            input_dtype,
            lse,
        )
        for target, tensor in zip(parts, outputs[:3]):
            target.append(tensor[0].permute(1, 0, 2).contiguous())
    return tuple(torch.cat(part, dim=0) for part in parts) + (softmax_lse,)


def _cpu_golden(
    q,
    k,
    v,
    dout,
    attn_out,
    block_mask,
    block_x,
    block_y,
    scale,
    num_kv_heads,
    layout,
    input_dtype,
    softmax_lse,
    seqlens=None,
):
    args = (q, k, v, dout, attn_out)
    if layout == "BNSD":
        return _cpu_golden_bnsd(
            *args,
            block_mask,
            block_x,
            block_y,
            scale,
            num_kv_heads,
            input_dtype,
            softmax_lse,
        )
    if layout == "BSND":
        bnsd_args = [x.permute(0, 2, 1, 3).contiguous() for x in args]
        outputs = _cpu_golden_bnsd(
            *bnsd_args,
            block_mask,
            block_x,
            block_y,
            scale,
            num_kv_heads,
            input_dtype,
            softmax_lse,
        )
        return tuple(x.permute(0, 2, 1, 3).contiguous() for x in outputs[:3]) + (
            softmax_lse,
        )
    if layout == "TND":
        return _cpu_golden_tnd(
            *args,
            block_mask,
            block_x,
            block_y,
            scale,
            num_kv_heads,
            seqlens,
            input_dtype,
            softmax_lse,
        )
    raise ValueError("Unsupported layout: " + str(layout))


def _extract_params(input_data):
    args = list(input_data.args) if input_data.args else []
    kwargs = dict(input_data.kwargs) if input_data.kwargs else {}

    tensors = {}
    tensor_names = ["query", "key", "value", "dout", "attentionOut"]
    for i, name in enumerate(tensor_names):
        if i < len(args) and isinstance(args[i], torch.Tensor):
            tensors[name] = args[i]
        elif name in kwargs and isinstance(kwargs[name], torch.Tensor):
            tensors[name] = kwargs[name]

    layout = kwargs.get("qInputLayout", kwargs.get("q_input_layout", "BNSD"))
    num_kv_heads = kwargs.get("numKeyValueHeads", kwargs.get("num_key_value_heads", 1))
    if not isinstance(num_kv_heads, int):
        num_kv_heads = int(num_kv_heads)
    scale = kwargs.get("scaleValue", kwargs.get("scale_value", 1.0 / math.sqrt(128.0)))
    if not isinstance(scale, float):
        scale = float(scale)
    block_x = kwargs.get("blockShapeX", kwargs.get("block_shape_x", 128))
    block_y = kwargs.get("blockShapeY", kwargs.get("block_shape_y", 128))
    if not isinstance(block_x, int):
        block_x = int(block_x)
    if not isinstance(block_y, int):
        block_y = int(block_y)
    mask_type = kwargs.get("maskType", kwargs.get("mask_type", 0))
    if not isinstance(mask_type, int):
        mask_type = int(mask_type)

    seqlens = _tnd_seqlens(kwargs) if layout == "TND" else None
    return tensors, layout, num_kv_heads, scale, block_x, block_y, mask_type, seqlens


def _build_block_mask(tensors, layout, num_kv_heads, block_x, block_y, seqlens=None):
    q = tensors["query"]
    k = tensors["key"]
    if layout == "BNSD":
        B, N1, S1, D = q.shape
        S2 = k.shape[2]
    elif layout == "BSND":
        B, S1, N1, D = q.shape
        S2 = k.shape[1]
    else:
        if not seqlens:
            raise ValueError("TND requires actualSeqLen0..3")
        B = len(seqlens)
        N1 = q.shape[1]
        S1 = max(seqlens)
        S2 = max(seqlens)
    seed = _mask_seed(layout, q.shape, k.shape, block_x, block_y, num_kv_heads, seqlens)
    return _get_block_mask(B, N1, S1, S2, block_x, block_y, seed=seed)


@register("execute_aclnnBlockSparseAttentionGrad")
class BlockSparseAttentionGradApi(BaseApi):
    def init_by_input_data(self, input_data):
        torch.set_num_threads(1)
        self._dc_kwargs = None
        self._dc_call = 0

    def _is_dc(self):
        tasks = list(self.task_result.task_type or [])
        # ATK can rewrite a DC subtask to 'accuracy'; its node retains the
        # original accuracy_dc selection.
        nodes = self.task_result.nodes
        for node in (nodes.nodes if nodes is not None else []) or []:
            if node.backend == "npu":
                tasks.extend(node.task or [])
        return any(getattr(task, "value", task) == "accuracy_dc" for task in tasks)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        print(
            f"=============================={self.device}__cpu__init__start======================================"
        )
        tensors, layout, num_kv_heads, scale, block_x, block_y, mask_type, seqlens = (
            _extract_params(input_data)
        )
        import logging

        logging.info(
            f"[BSAG] device={self.device}, reference=worker_dtype, "
            f"with_output={with_output}, layout={layout}, "
            f"q_shape={tensors.get('query', torch.empty(0)).shape if 'query' in tensors else 'N/A'}, "
            f"num_kv_heads={num_kv_heads}, block=({block_x},{block_y}), seqlens={seqlens}"
        )

        if "npu" in str(self.device):
            result = self._npu_execute(
                tensors,
                layout,
                num_kv_heads,
                scale,
                block_x,
                block_y,
                mask_type,
                seqlens,
                with_output,
            )
            logging.info(
                f"[BSAG] NPU result type={type(result)}, with_output={with_output}"
            )
            print(
                f"=============================={self.device}__npu__init__end======================================"
            )
            return result
        elif "cpu" in str(self.device):
            result = self._cpu_execute(
                tensors,
                layout,
                num_kv_heads,
                scale,
                block_x,
                block_y,
                seqlens,
                with_output,
            )
            logging.info(
                f"[BSAG] CPU result type={type(result)}, with_output={with_output}"
            )
            print(
                f"=============================={self.device}__cpu__init__end======================================"
            )
            return result
        raise RuntimeError(f"Unsupported device: {self.device}")

    def _get_orig_dtype(self):
        try:
            for inp in self.task_result.case_config.inputs:
                if inp.name == "query" and inp.type == "tensor":
                    dt = inp.dtype
                    return DTYPE_MAP.get(dt, None)
        except Exception:
            pass
        return None

    def _cpu_execute(
        self,
        tensors,
        layout,
        num_kv_heads,
        scale,
        block_x,
        block_y,
        seqlens,
        with_output,
    ):
        q, k, v, dout = [tensors[name] for name in ("query", "key", "value", "dout")]
        orig_dtype = self._get_orig_dtype()
        if orig_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("The case must declare query dtype fp16 or bf16")
        mask = _build_block_mask(
            tensors, layout, num_kv_heads, block_x, block_y, seqlens
        )
        case_id = self.task_result.case_config.id
        golden_key = _golden_key(
            tensors,
            layout,
            num_kv_heads,
            scale,
            block_x,
            block_y,
            mask,
            q.dtype,
            orig_dtype,
            seqlens,
        )
        cached = _load_golden(case_id, q.dtype, golden_key, orig_dtype)
        if cached is not None:
            dq, dk, dv = cached
            print(
                "BSAG_CPU_REFERENCE "
                + json.dumps(
                    {
                        "id": case_id,
                        "input_dtype": str(q.dtype),
                        "declared_dtype": str(orig_dtype),
                        "output_dtype": str(dq.dtype),
                        "reference_kind": _reference_kind(q.dtype),
                        "cache": "命中",
                    }
                ),
                flush=True,
            )
            return (dq, dk, dv) if with_output else None

        attn_out, lse = _forward_inputs_cached(
            tensors,
            layout,
            num_kv_heads,
            scale,
            block_x,
            block_y,
            mask,
            orig_dtype,
            seqlens,
            case_id,
        )
        if _reference_kind(q.dtype) == "benchmark":
            # pyaclnn hands the kernel an attentionOut tile at the operator
            # dtype and the kernel widens it back to fp32 before sum(dOut * O).
            # The benchmark reference must carry the same rounded O; the fp32
            # golden keeps the unrounded one.
            attn_out = attn_out.to(q.dtype).float()
        dq, dk, dv, _ = _cpu_golden(
            q,
            k,
            v,
            dout,
            attn_out,
            mask,
            block_x,
            block_y,
            scale,
            num_kv_heads,
            layout,
            input_dtype=q.dtype,
            softmax_lse=lse,
            seqlens=seqlens,
        )
        # The operator always answers in the declared dtype, including the
        # promoted-precision pass where the inputs arrive as fp32. Saturating
        # the reference the same way keeps inf at the same positions.
        dq, dk, dv = (t.to(orig_dtype) for t in (dq, dk, dv))
        _save_golden(case_id, q.dtype, golden_key, dq, dk, dv)
        print(
            "BSAG_CPU_REFERENCE "
            + json.dumps(
                {
                    "id": case_id,
                    "input_dtype": str(q.dtype),
                    "declared_dtype": str(orig_dtype),
                    "output_dtype": str(dq.dtype),
                    "reference_kind": _reference_kind(q.dtype),
                }
            ),
            flush=True,
        )
        return (dq, dk, dv) if with_output else None

    def _npu_execute(
        self,
        tensors,
        layout,
        num_kv_heads,
        scale,
        block_x,
        block_y,
        mask_type,
        seqlens,
        with_output,
    ):
        import torch_npu

        is_dc = self._is_dc()
        if is_dc and getattr(self, "_dc_kwargs", None) is not None:
            return self._launch(self._dc_kwargs, with_output, is_dc=True)

        block_mask = _build_block_mask(
            tensors, layout, num_kv_heads, block_x, block_y, seqlens
        )
        attn_cpu, lse_cpu = _forward_inputs_cached(
            tensors,
            layout,
            num_kv_heads,
            scale,
            block_x,
            block_y,
            block_mask,
            tensors["query"].dtype,
            seqlens,
            self.task_result.case_config.id,
        )

        q = tensors["query"].npu()
        k = tensors["key"].npu()
        v = tensors["value"].npu()
        dout = tensors["dout"].npu()
        attn_out = attn_cpu.npu()
        softmax_lse = lse_cpu.npu()
        block_mask = block_mask.to(torch.uint8).npu()
        del attn_cpu, lse_cpu

        actual_q = _cumulative(seqlens) if layout == "TND" else None
        actual_kv = _cumulative(seqlens) if layout == "TND" else None

        block_shape = [block_x, block_y]
        kwargs = {
            "d_out": dout,
            "query": q,
            "key": k,
            "value": v,
            "attention_out": attn_out,
            "softmax_lse": softmax_lse,
            "block_sparse_mask": block_mask,
            "block_shape": block_shape,
            "actual_seq_lengths": actual_q,
            "actual_seq_lengths_kv": actual_kv,
            "q_input_layout": layout,
            "kv_input_layout": layout,
            "num_key_value_heads": num_kv_heads,
            "scale_value": scale,
        }

        if is_dc:
            self._dc_kwargs = kwargs
        print(
            "BSAG_PREPARED "
            + json.dumps(
                {
                    "id": self.task_result.case_config.id,
                    "layout": layout,
                    "dtype": str(q.dtype),
                    "query_shape": list(q.shape),
                    "key_shape": list(k.shape),
                    "actual_seq_lengths": actual_q,
                    "input_sha256": {
                        name: _tensor_hash(t)
                        for name, t in kwargs.items()
                        if isinstance(t, torch.Tensor)
                    },
                }
            ),
            flush=True,
        )
        result = self._launch(kwargs, with_output, is_dc)
        if not is_dc:
            del q, k, v, dout, attn_out, block_mask, softmax_lse, kwargs
            torch.npu.empty_cache()
        return result

    def _launch(self, kwargs, with_output, is_dc):
        import torch_npu

        case_id = self.task_result.case_config.id
        _ensure_deterministic(case_id)
        try:
            dq, dk, dv = torch_npu.npu_block_sparse_attention_backward(**kwargs)
            torch.npu.synchronize()
        except Exception as e:
            err_msg = str(e)
            for pattern in NPU_AICORE_ERROR_PATTERNS:
                if pattern in err_msg:
                    q, k = kwargs["query"], kwargs["key"]
                    shape_info = f"query={list(q.shape)}, key={list(k.shape)}, block_shape={kwargs['block_shape']}"
                    raise RuntimeError(
                        f"[NPU_AICORE_ERROR] {pattern} | {shape_info} | dtype={q.dtype} | {err_msg}"
                    )
            raise

        if is_dc:
            self._dc_call = getattr(self, "_dc_call", 0) + 1
            outputs = tuple(t.cpu() for t in (dq, dk, dv))
            print(
                "BSAG_DC "
                + json.dumps(
                    {
                        "id": case_id,
                        "call": self._dc_call,
                        "sha256": dict(
                            zip(("dq", "dk", "dv"), map(_tensor_hash, outputs))
                        ),
                        "finite": [bool(torch.isfinite(t).all()) for t in outputs],
                    }
                ),
                flush=True,
            )
            return tuple(_bit_view(t) for t in outputs) if with_output else None
        return (dq.cpu(), dk.cpu(), dv.cpu()) if with_output else None


@register("pyaclnn_execute_aclnnBlockSparseAttentionGrad")
class BsagAclnnApi(AclnnBaseApi):
    """Drive aclnnBlockSparseAttentionGrad directly through the pyaclnn backend.

    The aclnn prototype takes the derived operands (softmax_lse, block mask) as
    explicit inputs, so this executor builds them the same way the torch plugin
    does and then lays the arguments out in the header order:

        dout, q, k, v, attentionOut, softmaxLse, blockSparseMask, attenMask,
        blockShape, actualSeqLengths, actualSeqLengthsKv,
        qLayout, kvLayout, numKvHeads, maskType, scale, preTokens, nextTokens,
        dq, dk, dv
    """

    def init_by_input_data(self, input_data):
        import ctypes

        print(
            f"=============================={self.device}__pyaclnn__init__start======================================"
        )
        backend = self.backend
        kwargs = dict(input_data.kwargs or {})
        cfg_inputs = [i.name for i in self.task_result.case_config.inputs]

        def get(name):
            if name in kwargs:
                return kwargs[name]
            return input_data.args[cfg_inputs.index(name)]

        tensors = {n: get(n) for n in ("query", "key", "value", "dout", "attentionOut")}
        layout = get("qInputLayout")
        kv_layout = get("kvInputLayout")
        num_kv_heads = int(get("numKeyValueHeads"))
        mask_type = int(get("maskType"))
        scale = float(get("scaleValue"))
        pre_tokens = int(get("preTokens"))
        next_tokens = int(get("nextTokens"))
        block_x = int(get("blockShapeX"))
        block_y = int(get("blockShapeY"))
        seqlens = _tnd_seqlens(kwargs) if layout == "TND" else None
        case_id = self.task_result.case_config.id

        block_mask = _build_block_mask(
            tensors, layout, num_kv_heads, block_x, block_y, seqlens
        )
        attn_cpu, lse_cpu = _forward_inputs_cached(
            tensors,
            layout,
            num_kv_heads,
            scale,
            block_x,
            block_y,
            block_mask,
            tensors["query"].dtype,
            seqlens,
            case_id,
        )

        def acl_tensor(t):
            if t.device.type != "npu":
                t = t.npu()
            return backend.torch_tensor_to_acl(t)

        def int_array(values):
            return nnopbase.create_x_list([ctypes.c_int64(int(v)) for v in values])

        args = [
            acl_tensor(tensors["dout"]),
            acl_tensor(tensors["query"]),
            acl_tensor(tensors["key"]),
            acl_tensor(tensors["value"]),
            acl_tensor(attn_cpu),
            acl_tensor(lse_cpu.float()),
            acl_tensor(block_mask.to(torch.uint8)),
            ctypes.c_void_p(0),  # attenMask: maskType=0 必须为空
            int_array([block_x, block_y]),
        ]
        if seqlens:
            args.append(int_array(_cumulative(seqlens)))
            args.append(int_array(_cumulative(seqlens)))
        else:
            args.append(ctypes.c_void_p(0))
            args.append(ctypes.c_void_p(0))
        args.extend(
            [
                ctypes.c_char_p(layout.encode("utf-8")),
                ctypes.c_char_p(kv_layout.encode("utf-8")),
                ctypes.c_int64(num_kv_heads),
                ctypes.c_int64(mask_type),
                ctypes.c_double(scale),
                ctypes.c_int64(pre_tokens),
                ctypes.c_int64(next_tokens),
            ]
        )

        self.input_args = args
        output_packages = []
        for index, output_data in enumerate(self.task_result.output_info_list):
            output_packages.extend(backend.convert_output_data(output_data, index))
        self.input_args = args + output_packages
        self.output_packages = output_packages
        print(
            f"=============================={self.device}__pyaclnn__init__end======================================"
        )
        return self.input_args, self.output_packages
