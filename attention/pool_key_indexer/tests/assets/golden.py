#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TTK TestSpec for pool_key_indexer (Kernel / GEIR / aclnn / torch e2e).

golden       -> wraps the operator-repo numpy golden (pki_golden) as high-precision truth
third_party  -> torch port of the same algorithm, executed on the remote XPU (CUDA)
tolerance    -> sparse_values (float32): cross_check L1; sparse_indices (int32): binary_equal

PoolKeyIndexerTestSpec      serves kernel / geir (op_name) and torch e2e (api_name), which
                            pass snake_case inputs and attributes.
AclnnPoolKeyIndexerTestSpec serves aclnn, whose golden receives every C header parameter
                            positionally (9 inputs, 9 camelCase attributes, 2 outputs).
"""

import importlib.util
import os

import numpy
import torch

__spec__ = {
    "pool_key_indexer": "PoolKeyIndexerTestSpec",
    "aclnnPoolKeyIndexer": "AclnnPoolKeyIndexerTestSpec",
    "cann_ops_transformer.pool_key_indexer": "PoolKeyIndexerTestSpec",
}

# aclnnPoolKeyIndexer C header: 9 inputs, then the attributes below, then 2 output tensors.
ACLNN_INPUT_COUNT = 9
ACLNN_ATTR_ORDER = (
    "topk",
    "poolSize",
    "layoutQOptional",
    "layoutKOptional",
    "maskMode",
    "quantMode",
    "returnValue",
    "keyStride0",
    "kDescaleStride0",
)

_REPO_GOLDEN = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "pytest",
    "pool_key_indexer",
    "golden.py",
)
FP16_MAX = 65504.0
_SCALE_BASE = 2.0**-3.5  # 1/sqrt(128)
_QK_SCALE_INT8 = _SCALE_BASE * 1024.0
_QK_SCALE_NO_QUANT = _SCALE_BASE
_SCORE_CHUNK_ELEMS = 64 * 1024 * 1024


def _repo_pki_golden():
    spec = importlib.util.spec_from_file_location("pki_repo_golden", _REPO_GOLDEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pki_golden


def _to_f32(x):
    if isinstance(x, numpy.ndarray) and x.dtype.name == "bfloat16":
        return x.astype(numpy.float32)
    return x


def _matmul_fast_int32(orig):
    # numpy integer matmul has no BLAS path (minutes for int8 cases); |q.k| <= 127*127*128 < 2^53,
    # so an fp64 matmul is bit-identical to the INT32 dot product used by golden.py
    def matmul(a, b, *args, **kwargs):
        if (
            getattr(a.dtype, "name", "") == "int32"
            and getattr(b.dtype, "name", "") == "int32"
            and a.ndim == 3
            and b.ndim == 2
        ):
            # one large GEMM instead of S batched small ones (same dot products, still exact)
            out = a.reshape(-1, a.shape[-1]).astype(numpy.float64) @ b.astype(
                numpy.float64
            )
            return out.astype(numpy.int32).reshape(a.shape[:-1] + (b.shape[1],))
        return orig(a, b, *args, **kwargs)

    return matmul


def _batch_lengths(seq, is_accum):
    s = seq.reshape(-1).to(torch.int64)
    if is_accum:
        return torch.diff(
            torch.cat([torch.zeros(1, dtype=torch.int64, device=s.device), s])
        )
    return s.clone()


def _pki_torch(
    query,
    pool_key,
    weights,
    pool_tail_k,
    actual_seq_q,
    actual_seq_k,
    block_table,
    q_descale,
    k_descale,
    *,
    topk,
    pool_size,
    layout_q,
    layout_k,
    mask_mode,
    quant_mode,
    return_value,
    sparse_indices_mode,
):
    dev = query.device
    i64 = torch.int64
    ps = int(pool_size)
    topk = int(topk)
    kp = topk // ps
    is_int8 = quant_mode == 2
    N1, D = query.shape[-2], query.shape[-1]
    lead = tuple(query.shape[:-2])
    S = int(torch.tensor(lead).prod().item()) if lead else 1
    q3 = query.reshape(S, N1, D)
    w2 = weights.reshape(S, N1)

    if layout_q == "BSND":
        B = query.shape[0]
        qc = torch.full((B,), query.shape[1], dtype=i64, device=dev)
    else:
        B = actual_seq_q.numel()
        qc = _batch_lengths(actual_seq_q, True)
    if layout_k == "BSND":
        pc = torch.full((B,), pool_key.shape[1], dtype=i64, device=dev)
    else:
        pc = _batch_lengths(actual_seq_k, layout_k == "TND")

    qcut = torch.cumsum(qc, 0)
    qbid = torch.minimum(
        torch.searchsorted(qcut, torch.arange(S, device=dev), right=True),
        torch.tensor(B - 1, device=dev),
    )
    qpos = torch.arange(S, device=dev) - (qcut - qc)[qbid]

    tk = pool_tail_k.reshape(-1).to(i64).clamp(0, ps - 1)[:B]
    Lk = pc * ps + tk

    poff = torch.cat([torch.zeros(1, dtype=i64, device=dev), torch.cumsum(pc, 0)[:-1]])
    pa_bid = torch.repeat_interleave(torch.arange(B, device=dev), pc)
    pa_idx = torch.arange(pa_bid.numel(), device=dev) - poff[pa_bid]
    if layout_k == "PA_BBND":
        rpb = pool_key.shape[1] * pool_key.shape[2]
        krows = pool_key.reshape(-1, D)
        kdrows = k_descale.reshape(-1) if is_int8 else None
        bt2 = block_table.to(i64).reshape(B, -1)
        blk = torch.minimum(pa_idx // rpb, torch.tensor(bt2.shape[1] - 1, device=dev))
        phys = bt2[pa_bid, blk] * rpb + pa_idx % rpb
        klog = krows[phys]
        kdlog = kdrows[phys].float() if is_int8 else None
        pbid, pidx = pa_bid, pa_idx
    else:
        klog = pool_key.reshape(-1, D)
        kdlog = k_descale.reshape(-1).float() if is_int8 else None
        pbid = torch.minimum(
            torch.searchsorted(
                torch.cumsum(pc, 0), torch.arange(klog.shape[0], device=dev), right=True
            ),
            torch.tensor(B - 1, device=dev),
        )
        pidx = torch.arange(klog.shape[0], device=dev) - poff[pbid]
    P = int(klog.shape[0])

    g = Lk[qbid] - qc[qbid] + qpos
    if mask_mode == 0:
        vtk = tk[qbid]
    else:
        vtk = torch.clamp(torch.minimum(tk[qbid], g - (Lk[qbid] - tk[qbid]) + 1), min=0)

    kf = klog.float()
    islot = torch.arange(topk, device=dev)
    kslot = islot // ps
    tslot = torch.arange(ps - 1, device=dev)
    tok_tl = (Lk[qbid] - tk[qbid])[:, None] + tslot[None, :]
    tok_tl = torch.where(
        tslot[None, :] < vtk[:, None], tok_tl, torch.full_like(tok_tl, -1)
    )

    rows = max(1, min(S, _SCORE_CHUNK_ELEMS // max(1, N1 * max(P, 1))))
    idx_parts, val_parts = [], []
    tf32_prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for s0 in range(0, S, rows):
            c = q3[s0 : s0 + rows]
            if is_int8:
                # |q.k| <= 127*127*128 < 2^24: every fp32 partial sum is an exact integer
                qk = c.float() @ kf.T
                sh = (
                    (qk * 2.0**-10)
                    .clamp(-FP16_MAX, FP16_MAX)
                    .half()
                    .float()
                    .clamp_min_(0)
                )
                wq = (
                    w2[s0 : s0 + rows].half()
                    * q_descale.reshape(S, N1)[s0 : s0 + rows].half()
                ).float()
                spool = torch.einsum("cg,cgp->cp", wq, sh)
                score = (spool * kdlog[None, :]) * _QK_SCALE_INT8
            else:
                sh = (c.float() @ kf.T).clamp_min_(0)
                spool = torch.einsum("cg,cgp->cp", w2[s0 : s0 + rows].float(), sh)
                score = spool * _QK_SCALE_NO_QUANT

            gs = g[s0 : s0 + rows]
            valid = pbid[None, :] == qbid[s0 : s0 + rows, None]
            if mask_mode == 3:
                valid = valid & ((pidx * ps + ps - 1)[None, :] <= gs[:, None])
            nvalid = valid.sum(1)
            cand = torch.where(valid, score, torch.full_like(score, -float("inf")))
            pad = max(0, kp - P)
            if pad > 0:
                cand = torch.cat(
                    [cand, torch.full((cand.shape[0], pad), -float("inf"), device=dev)],
                    1,
                )
            order = torch.argsort(-cand, dim=1, stable=True)[:, :kp]
            topval = torch.gather(cand, 1, order)
            ex_cnt = torch.minimum(nvalid, torch.tensor(kp, device=dev))

            sel_cand = order[:, kslot]
            if P > 0:
                sel_local = torch.where(
                    sel_cand < P,
                    pidx[sel_cand.clamp(0, P - 1)],
                    torch.full_like(sel_cand, -1),
                )
            else:
                sel_local = torch.full_like(sel_cand, -1)
            tok_ex = torch.where(
                kslot[None, :] < ex_cnt[:, None],
                sel_local * ps + (islot % ps)[None, :],
                torch.full_like(sel_local, -1),
            )

            expand_total = ex_cnt * ps
            width = topk + ps - 1
            if sparse_indices_mode == 1:
                col = torch.arange(width, device=dev)[None, :]
                toks = torch.full((tok_ex.shape[0], width), -1, dtype=i64, device=dev)
                toks[:, :topk] = tok_ex
                in_tail = (col >= expand_total[:, None]) & (
                    col < (expand_total + vtk[s0 : s0 + rows])[:, None]
                )
                tail_val = (Lk[qbid] - tk[qbid])[s0 : s0 + rows, None] + (
                    col - expand_total[:, None]
                )
                toks = torch.where(in_tail, tail_val, toks)
            else:
                toks = torch.cat([tok_ex, tok_tl[s0 : s0 + rows]], 1)
            idx_parts.append(toks.to(torch.int32))
            if return_value:
                val_parts.append(
                    torch.where(
                        torch.arange(kp, device=dev)[None, :] < nvalid[:, None],
                        topval,
                        torch.full_like(topval, -float("inf")),
                    ).float()
                )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32_prev

    indices = torch.cat(idx_parts, 0).reshape(lead + (topk + ps - 1,))
    values = (
        torch.cat(val_parts, 0).reshape(lead + (kp,))
        if return_value
        else torch.zeros(0, dtype=torch.float32, device=dev)
    )
    return [indices.contiguous(), values.contiguous()]


class PoolKeyIndexerTorch:
    """Third-party reference: same algorithm as golden.py, computed in fp32 on the XPU."""

    def __call__(
        self,
        query,
        pool_key,
        weights,
        pool_tail_k,
        actual_seq_q=None,
        actual_seq_k=None,
        block_table=None,
        q_descale=None,
        k_descale=None,
        *,
        topk=2048,
        pool_size=16,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        quant_mode=-1,
        return_value=False,
        sparse_indices_mode=0,
        device=None,
        **kwargs,
    ):
        if quant_mode not in (-1, 2):
            raise NotImplementedError(
                f"third-party reference supports quant_mode -1/2 only, got {quant_mode}"
            )
        tensors = [
            query,
            pool_key,
            weights,
            pool_tail_k,
            actual_seq_q,
            actual_seq_k,
            block_table,
            q_descale,
            k_descale,
        ]
        if device is not None:
            tensors = [
                t.to(device) if isinstance(t, torch.Tensor) else None for t in tensors
            ]
        return _pki_torch(
            *tensors,
            topk=topk,
            pool_size=pool_size,
            layout_q=layout_q,
            layout_k=layout_k,
            mask_mode=mask_mode,
            quant_mode=quant_mode,
            return_value=return_value,
            sparse_indices_mode=sparse_indices_mode,
        )


def _int_array_to_tensor(value):
    # aclIntArray inputs may arrive as python lists (aclnn / torch e2e); kernel hands over int64 tensors.
    if value is None or isinstance(value, torch.Tensor):
        return value
    return torch.tensor(value, dtype=torch.int64)


def _pool_key_indexer_golden(
    query,
    pool_key,
    weights,
    pool_tail_k,
    actual_seq_q=None,
    actual_seq_k=None,
    block_table=None,
    q_descale=None,
    k_descale=None,
    *,
    topk=2048,
    pool_size=16,
    layout_q="BSND",
    layout_k="BSND",
    mask_mode=3,
    quant_mode=-1,
    return_value=False,
    sparse_indices_mode=0,
    **kwargs,
):
    if quant_mode not in (-1, 2):
        raise NotImplementedError(
            f"repo golden.py supports quant_mode -1/2 only, got {quant_mode}"
        )
    pool_tail_k = _int_array_to_tensor(pool_tail_k)
    actual_seq_q = _int_array_to_tensor(actual_seq_q)
    actual_seq_k = _int_array_to_tensor(actual_seq_k)
    # Hard guard: golden.py materializes the whole [S, N1, P_total] score matrix on CPU (int8 path via fp64).
    # Oversized cases must fail here instead of exhausting node memory.
    if layout_k == "BSND":
        p_total = pool_key.shape[0] * pool_key.shape[1]
    elif layout_k == "TND":
        p_total = pool_key.shape[0]
    else:
        p_total = int(actual_seq_k.sum())
    score_elems = int(numpy.prod(query.shape[:-2])) * query.shape[-2] * int(p_total)
    if score_elems > (3e9 if quant_mode == 2 else 8e9):
        raise RuntimeError(
            f"golden score matrix too large ({score_elems / 1e9:.1f}G elements), skipped"
        )
    args = [
        _to_f32(a)
        for a in (
            query,
            pool_key,
            weights,
            pool_tail_k,
            actual_seq_q,
            actual_seq_k,
            block_table,
            q_descale,
            k_descale,
        )
    ]
    orig_matmul = numpy.matmul
    numpy.matmul = _matmul_fast_int32(orig_matmul)
    try:
        res = _repo_pki_golden()(
            *args,
            layout_q=layout_q,
            layout_k=layout_k,
            topk=topk,
            pool_size=pool_size,
            mask_mode=mask_mode,
            quant_mode=quant_mode,
            return_value=return_value,
            index_version=2 if sparse_indices_mode == 1 else 1,
        )
    finally:
        numpy.matmul = orig_matmul
    return [res.indices, res.values]


def _aclnn_golden(*args, **kwargs):
    """aclnn golden: inputs in C header order, then the attributes in ACLNN_ATTR_ORDER, then outputs."""
    tensors = args[:ACLNN_INPUT_COUNT]
    attributes = dict(
        zip(
            ACLNN_ATTR_ORDER,
            args[ACLNN_INPUT_COUNT : ACLNN_INPUT_COUNT + len(ACLNN_ATTR_ORDER)],
        )
    )
    attributes.update(
        {name: kwargs[name] for name in ACLNN_ATTR_ORDER if name in kwargs}
    )
    return _pool_key_indexer_golden(
        *tensors,
        topk=attributes["topk"],
        pool_size=attributes["poolSize"],
        layout_q=attributes["layoutQOptional"],
        layout_k=attributes["layoutKOptional"],
        mask_mode=attributes["maskMode"],
        quant_mode=attributes["quantMode"],
        return_value=attributes["returnValue"],
    )


class PoolKeyIndexerTestSpec:
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "int32": {"standard": "binary_equal"},
    }
    third_party = {"torch": PoolKeyIndexerTorch}
    golden = _pool_key_indexer_golden


class AclnnPoolKeyIndexerTestSpec:
    tolerance = PoolKeyIndexerTestSpec.tolerance
    third_party = {"torch": PoolKeyIndexerTorch}
    golden = _aclnn_golden
