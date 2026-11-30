#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def _parts(t, lengths, layout):
    if layout == "TND":
        return list(t.split(lengths))
    return list(t.transpose(1, 2).unbind()) if layout == "BNSD" else list(t.unbind())


def _physical(parts, layout):
    if layout == "TND":
        return torch.cat(parts).contiguous()
    t = torch.stack(parts)
    return (t.transpose(1, 2) if layout == "BNSD" else t).contiguous()


def _visible(c, b, q):
    uq, uk = c.get("used_q", c["qlens"])[b], c.get("used_k", c["klens"])[b]
    return uk if c["mask"] == 0 else max(0, min(uk, uk - uq + q + 1))


def selected_tokens(x, operator, b, h, qi):
    c, bs = x["case"], x["case"]["bs"]
    limit = _visible(c, b, qi)
    if operator == "qsag":
        full = limit // bs
        count = int(x["counts"][b, h, qi])
        if not 0 <= count <= x["indices"].shape[-1]:
            raise ValueError("Count exceeds sparse index capacity")
        blocks = x["indices"][b, h, qi, :count].tolist()
        return [j * bs + r for j in blocks if 0 <= j < full for r in range(bs)] + list(
            range(full * bs, limit)
        )
    tokens = []
    for block, count in enumerate(x["counts"][b, h].tolist()):
        if not 0 <= count <= x["indices"].shape[-1]:
            raise ValueError("Count exceeds sparse index capacity")
        multiplicity = int((x["indices"][b, h, block, :count] == qi).sum())
        tokens += list(range(block * bs, min((block + 1) * bs, limit))) * multiplicity
    return tokens


@torch.no_grad()
def fp64_reference(x, operator):
    """FP64 backward uses the saved native out/LSE, never regenerated ones."""
    c = x["case"]
    arrays = {
        key: _parts(
            x[key].double(),
            c["klens"] if key in ("k", "v") else c["qlens"],
            x["attributes"]["layout_kv"] if key in ("k", "v") else c["layout"],
        )
        for key in ("q", "k", "v", "dout", "out")
    }
    lse = x["lse"].double()
    if operator == "gbsag" and c["layout"] != "TND":
        lses = [t.T.unsqueeze(-1) for t in lse]
    else:
        if lse.ndim == x["q"].ndim - 1:
            lse = lse.unsqueeze(-1)
        lses = _parts(lse, c["qlens"], c["layout"])
    grads = [[torch.zeros_like(t) for t in arrays[key]] for key in ("q", "k", "v")]
    for b, uq in enumerate(c.get("used_q", c["qlens"])):
        for qi in range(uq):
            for h in range(c["nk"]):
                tokens = selected_tokens(x, operator, b, h, qi)
                if not tokens:
                    continue
                heads = slice(h * c["g"], (h + 1) * c["g"])
                q, do, out = [arrays[key][b][qi, heads] for key in ("q", "dout", "out")]
                k, v = [arrays[key][b][tokens, h] for key in ("k", "v")]
                p = torch.exp(q @ k.T * x["scale"] - lses[b][qi, heads])
                ds = p * (do @ v.T - (do * out).sum(-1, keepdim=True))
                grads[0][b][qi, heads] = ds @ k * x["scale"]
                index = torch.tensor(tokens, dtype=torch.int64)
                grads[1][b][:, h].index_add_(0, index, ds.T @ q * x["scale"])
                grads[2][b][:, h].index_add_(0, index, p.T @ do)
    return [
        _physical(values, c["layout"] if i == 0 else x["attributes"]["layout_kv"])
        for i, values in enumerate(grads)
    ]


def primitive_mm(lhs, rhs, dtype):
    """NPU torch.mm with FP16/BF16 inputs and an explicit FP32 output."""
    return torch.mm(lhs.to(dtype), rhs.to(dtype), out_dtype=torch.float32)


def sparse_backward(q, k, v, do, out, lse, scale, dtype, mask=None):
    """One sparse block, following the legacy sparse_backward decomposition."""
    q, k, v, do, out = [t.float() for t in (q, k, v, do, out)]
    score = primitive_mm(q, k.transpose(-1, -2), dtype) * scale
    if mask is not None:
        score = score.masked_fill(~mask, float("-inf"))
    finite_lse = torch.isfinite(lse)
    p = torch.exp(score - torch.where(finite_lse, lse, torch.zeros_like(lse)))
    p = torch.where(finite_lse, p, torch.zeros_like(p))
    di = (do * out).sum(dim=-1, keepdim=True)
    ds = p * (primitive_mm(do, v.transpose(-1, -2), dtype) - di)
    # P/dS are rounded to the input dtype before FP32-output matrix products.
    ph, dsh = p.to(dtype).float(), ds.to(dtype).float()
    return (
        primitive_mm(dsh, k, dtype),
        primitive_mm(dsh.transpose(-1, -2), q, dtype),
        primitive_mm(ph.transpose(-1, -2), do, dtype),
    )


@torch.no_grad()
def prepare_composed(x, operator, device):
    """Stage resident inputs; sparse filtering/expansion stays in each call."""
    if operator not in ("qsag", "gbsag"):
        raise ValueError("Unknown sparse operator")
    c = x["case"]
    layout_kv = x.get("attributes", {}).get(
        "layout_kv", c.get("layout_kv", c["layout"])
    )
    arrays = {
        key: _parts(
            x[key].to(device),
            c["klens"] if key in ("k", "v") else c["qlens"],
            layout_kv if key in ("k", "v") else c["layout"],
        )
        for key in ("q", "k", "v", "dout", "out")
    }
    lse = x["lse"].to(device).float()
    if operator == "gbsag" and c["layout"] != "TND":
        lses = [t.T.unsqueeze(-1) for t in lse]
    else:
        if lse.ndim == x["q"].ndim - 1:
            lse = lse.unsqueeze(-1)
        lses = _parts(lse, c["qlens"], c["layout"])
    return dict(
        arrays=arrays,
        lses=lses,
        sparse_indices=x["indices"].to(device),
        sparse_counts=x["counts"].to(device),
    )


def qsag_token_indices(prepared, c, b, h, qi):
    """Read count, filter blocks and expand tokens on the input device each call."""
    raw = prepared["sparse_indices"][b, h, qi]
    count = prepared["sparse_counts"][b, h, qi]
    limit, bs = _visible(c, b, qi), c["bs"]
    full = limit // bs
    prefix = torch.arange(raw.numel(), device=raw.device) < count
    blocks = raw.masked_select(prefix & (raw >= 0) & (raw < full)).long()
    offsets = torch.arange(bs, device=raw.device)
    tokens = (blocks[:, None] * bs + offsets).reshape(-1)
    tail = torch.arange(full * bs, limit, device=raw.device)
    return torch.cat((tokens, tail))


@torch.no_grad()
def composed_backward(x, operator, device, *, prepared=None):
    """FP32 backward, rounding P/dS to input dtype and scaling dK before scatter.

    Prepared views/raw inputs move only staging outside the timed call. Sparse
    filtering/expansion, gather, matmul, reductions and scatter stay inside.
    """
    prepared = prepare_composed(x, operator, device) if prepared is None else prepared
    c = x["case"]
    layout_kv = x.get("attributes", {}).get(
        "layout_kv", c.get("layout_kv", c["layout"])
    )
    arrays, lses = prepared["arrays"], prepared["lses"]
    gradients = [
        [torch.zeros_like(t, dtype=torch.float32) for t in arrays[key]]
        for key in ("q", "k", "v")
    ]
    for b, used_q in enumerate(c.get("used_q", c["qlens"])):
        if operator == "gbsag":
            # Legacy GBSAG traversal: a KV block gathers the count-prefix Qs.
            used_k = c.get("used_k", c["klens"])[b]
            for h in range(c["nk"]):
                heads = slice(h * c["g"], (h + 1) * c["g"])
                for block in range((used_k + c["bs"] - 1) // c["bs"]):
                    count = int(x["counts"][b, h, block])
                    if not 0 <= count <= x["indices"].shape[-1]:
                        raise ValueError("Count exceeds sparse index capacity")
                    queries = [
                        i
                        for i in x["indices"][b, h, block, :count].tolist()
                        if 0 <= i < used_q
                    ]
                    if not queries:
                        continue
                    index = torch.tensor(queries, dtype=torch.int64, device=device)
                    start, end = block * c["bs"], min((block + 1) * c["bs"], used_k)
                    q, do, out = [
                        arrays[key][b][:, heads].index_select(0, index).transpose(0, 1)
                        for key in ("q", "dout", "out")
                    ]
                    k, v = [
                        arrays[key][b][start:end, h].unsqueeze(0) for key in ("k", "v")
                    ]
                    saved_lse = lses[b][:, heads].index_select(0, index).transpose(0, 1)
                    mask = None
                    if c["mask"] == 1:
                        mask = (
                            torch.arange(start, end, device=device)[None, None, :]
                            <= (used_k - used_q + index)[None, :, None]
                        )
                    dq, dk, dv = sparse_backward(
                        q, k, v, do, out, saved_lse, x["scale"], x["q"].dtype, mask
                    )
                    gradients[0][b][:, heads].index_add_(0, index, dq.transpose(0, 1))
                    gradients[1][b][start:end, h].add_(dk.sum(dim=0))
                    gradients[2][b][start:end, h].add_(dv.sum(dim=0))
            continue
        # QSAG gathers complete KV blocks per Q and appends its visible tail.
        for qi in range(used_q):
            for h in range(c["nk"]):
                index = qsag_token_indices(prepared, c, b, h, qi)
                if not index.numel():
                    continue
                heads = slice(h * c["g"], (h + 1) * c["g"])
                q, do, out = [arrays[key][b][qi, heads] for key in ("q", "dout", "out")]
                k, v = [
                    arrays[key][b][:, h].index_select(0, index) for key in ("k", "v")
                ]
                dq, dk, dv = sparse_backward(
                    q, k, v, do, out, lses[b][qi, heads], x["scale"], q.dtype
                )
                gradients[0][b][qi, heads] = dq
                dk.mul_(x["scale"])
                gradients[1][b][:, h].index_add_(0, index, dk)
                gradients[2][b][:, h].index_add_(0, index, dv)
    for t in gradients[0]:
        t.mul_(x["scale"])
    if operator == "gbsag":
        for t in gradients[1]:
            t.mul_(x["scale"])
    dtype = x["q"].dtype
    return tuple(
        _physical(values, c["layout"] if i == 0 else layout_kv).to(dtype)
        for i, values in enumerate(gradients)
    )


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _lse_bsn_to_bns(lse, query, layout):
    """BSND + LSE as BSN/BSN1 -> BNS/BNS1 for the NPU host ABI."""
    if (
        lse is None
        or str(layout).upper() != "BSND"
        or query is None
        or query.dim() != 4
    ):
        return lse
    b, s, n, _ = query.shape
    if lse.dim() == 3 and tuple(lse.shape) == (b, s, n):
        return lse.transpose(1, 2).contiguous()
    if lse.dim() == 4 and tuple(lse.shape) == (b, s, n, 1):
        return lse.transpose(1, 2).contiguous()
    return lse


def prepare_input(input_data, config):
    """Keep ATK's random tensors; derive only correlated sparse/forward inputs."""
    kw = input_data.kwargs
    fields = {
        f.name: f
        for row in config.inputs
        for f in (row if isinstance(row, list) else [row])
    }
    layout = kw["layout_q"]
    q, k = kw["query"], kw["key"]
    if layout == "TND":
        qlens, klens = [q.shape[0]], [k.shape[0]]
        nq, nk = q.shape[1], k.shape[1]
    else:
        head, seq = (1, 2) if layout == "BNSD" else (2, 1)
        qlens, klens = [q.shape[seq]] * q.shape[0], [k.shape[seq]] * k.shape[0]
        nq, nk = q.shape[head], k.shape[head]
    bs = int(kw["block_shape"][1])
    topk = fields["sparse_block_idx"].shape[-1]
    dtype = DTYPES[fields["query"].dtype]
    c = dict(
        layout=layout,
        nk=nk,
        g=nq // nk,
        d=q.shape[-1],
        bs=bs,
        qlens=qlens,
        klens=klens,
        mask=int(kw["mask_type"]),
    )
    x = {
        key: kw[name].detach().cpu()
        for name, key in [
            ("query", "q"),
            ("key", "k"),
            ("value", "v"),
            ("dout", "dout"),
        ]
    }
    x.update(case=c, attributes={"layout_kv": layout}, scale=float(kw["scale_value"]))
    shape = (len(qlens), nk, max(qlens), topk)
    x["indices"] = torch.full(shape, -777, dtype=torch.int32)
    x["counts"] = torch.zeros(shape[:-1], dtype=torch.int32)
    gen = torch.Generator().manual_seed((config.default_seed or 0) + 1)
    for b, uq in enumerate(qlens):
        for h in range(nk):
            for qi in range(uq):
                pool = _visible(c, b, qi) // bs
                n = min(topk, pool)
                x["indices"][b, h, qi, :n] = torch.randperm(pool, generator=gen)[
                    :n
                ].int()
                x["counts"][b, h, qi] = n
    for key, lengths in [("cu_q", qlens), ("cu_k", klens)]:
        x[key] = (
            torch.tensor(
                [0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int64
            )
            if layout == "TND"
            else None
        )
    x["used_q"] = x["used_k"] = None
    arrays = {
        key: _parts(
            x[key].to(dtype).double(), klens if key in ("k", "v") else qlens, layout
        )
        for key in ("q", "k", "v")
    }
    outs = [torch.zeros_like(q, dtype=dtype) for q in arrays["q"]]
    lses = [torch.zeros((*q.shape[:-1], 1), dtype=torch.float32) for q in arrays["q"]]
    for b, uq in enumerate(qlens):
        for qi in range(uq):
            for h in range(nk):
                tokens = selected_tokens(x, "qsag", b, h, qi)
                if not tokens:
                    continue
                heads = slice(h * c["g"], (h + 1) * c["g"])
                score = (
                    arrays["q"][b][qi, heads] @ arrays["k"][b][tokens, h].T * x["scale"]
                )
                outs[b][qi, heads] = (score.softmax(-1) @ arrays["v"][b][tokens, h]).to(
                    dtype
                )
                lses[b][qi, heads, 0] = score.logsumexp(-1).float()
    x["out"], x["lse"] = _physical(outs, layout), _physical(lses, layout)
    return x


SIGNATURE = """aclnnStatus aclnnGenericBlockSparseAttentionGradGetWorkspaceSize(
 const aclTensor *query, const aclTensor *key, const aclTensor *value,
 const aclTensor *dout, const aclTensor *out, const aclTensor *lse,
 const aclTensor *sparse_block_idx, const aclTensor *sparse_block_count,
 const aclTensor *metadata, const aclTensor *atten_mask,
 const aclTensor *cu_seq_lengths_q, const aclTensor *cu_seq_lengths_kv,
 const aclTensor *seqused_q, const aclTensor *seqused_kv,
 const aclIntArray *block_shape, char *layout_q, char *layout_kv,
 int64_t layout_sparse_pattern, double scale_value, int64_t mask_type,
 int64_t softmax_precision, int64_t window_size_left, int64_t window_size_right,
 int64_t residual_block_mode, bool is_consistent_top_k,
 aclTensor *dQuery, aclTensor *dKey, aclTensor *dValue,
 uint64_t *workspaceSize, aclOpExecutor **executor)"""

INPUT_ORDER = (
    "query",
    "key",
    "value",
    "dout",
    "out",
    "lse",
    "sparse_block_idx",
    "sparse_block_count",
    "metadata",
    "atten_mask",
    "cu_seq_lengths_q",
    "cu_seq_lengths_kv",
    "seqused_q",
    "seqused_kv",
    "block_shape",
    "layout_q",
    "layout_kv",
    "layout_sparse_pattern",
    "scale_value",
    "mask_type",
    "softmax_precision",
    "window_size_left",
    "window_size_right",
    "residual_block_mode",
    "is_consistent_top_k",
)


@register("execute_qsag")
class QsagApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        self.native = None
        if self.device == "npu":
            from atk.tasks.backends.pyaclnn_backend import PyAclnnBackend
            from atk.configs.results_config import OutputData

            dtype = str(input_data.kwargs["query"].dtype)
            outputs = [
                OutputData(
                    dtype=dtype,
                    shape=list(input_data.kwargs[k].shape),
                    stride=list(input_data.kwargs[k].stride()),
                )
                for k in ("query", "key", "value")
            ]
            native_result = self.task_result.model_copy(
                update={
                    "backend": "pyaclnn",
                    "device_id": input_data.kwargs["query"].device.index,
                    "output_info_list": outputs,
                }
            )
            self.native = PyAclnnBackend(native_result)
            self.native.set_input_dataset(input_data)
            self.native.before_call()

    def __call__(self, input_data: InputDataset, with_output=False):
        if self.native is not None:
            # PyTorch staging and ATK ACLNN execution use different streams.
            import torch_npu

            torch.npu.synchronize(input_data.kwargs["query"].device)
            self.native.forward_run(with_output=True)
            self.native.synchronize()
            return tuple(self.native.output_cache)
        x = prepare_input(input_data, self.task_result.case_config)
        if x["q"].dtype in (torch.float32, torch.float64):
            return tuple(fp64_reference(x, "qsag"))
        return composed_backward(x, "qsag", "npu:0")

    def get_cpp_func_signature_type(self):
        return SIGNATURE


@register("pyaclnn_execute_qsag")
class QsagAclnnApi(AclnnBaseApi):
    def __call__(self):
        # ATK searches built-in libraries first. An explicit custom package
        # must take precedence when a built-in operator has the same name.
        import os

        package = os.environ.get("ATTENTION_OPP_PATH")
        if package and not hasattr(self, "custom_library"):
            from atk.tasks.backends.lib_interface.acl_wrapper import AclnnManager

            self.custom_library = AclnnManager(
                os.path.join(package, "op_api/lib/libcust_opapi.so"), "qsag_custom"
            )
            for attr, symbol in [
                (
                    "aclnn_x_get_workspace_size_func",
                    "aclnnGenericBlockSparseAttentionGradGetWorkspaceSize",
                ),
                ("aclnn_x_func", "aclnnGenericBlockSparseAttentionGrad"),
            ]:
                old = getattr(self.backend, attr)
                setattr(
                    self.backend,
                    attr,
                    self.custom_library.bind_function(
                        symbol, old.argtypes, old.restype
                    ),
                )
        return super().__call__()

    def init_by_input_data(self, input_data: InputDataset):
        x = prepare_input(input_data, self.task_result.case_config)
        device = input_data.kwargs["query"].device
        mapping = {
            "out": "out",
            "lse": "lse",
            "sparse_block_idx": "indices",
            "sparse_block_count": "counts",
            "cu_seq_lengths_q": "cu_q",
            "cu_seq_lengths_kv": "cu_k",
            "seqused_q": "used_q",
            "seqused_kv": "used_k",
        }
        for name, key in mapping.items():
            value = x[key]
            if name == "lse":
                value = _lse_bsn_to_bns(
                    value, input_data.kwargs["query"], x["case"]["layout"]
                )
            input_data.kwargs[name] = value.to(device) if value is not None else None
        input_data.kwargs["metadata"] = input_data.kwargs["atten_mask"] = None
        input_data.kwargs = {name: input_data.kwargs[name] for name in INPUT_ORDER}
        args, outputs = super().init_by_input_data(input_data)
        # ATK represents None as void*. Match the typed ACLNN optional pointers.
        pointer_type = type(args[0].tensor)
        for i in (8, 9, 10, 11, 12, 13):
            if not args[i]:
                args[i] = pointer_type()
        return args, outputs

    def get_cpp_func_signature_type(self):
        return SIGNATURE
