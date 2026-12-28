#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Convert pytests TestCases dict → TTK E2E CSV.

Cases call the installed torch.ops.cann_ops_transformer API directly;
pass --plugin <assets directory> without adding assets to PYTHONPATH.

Metadata defaults to (-1,) and requires TTK commit 7b305c89 or later.
The generator always emits dynamic metadata slots.

Usage:
    # 默认: 读取 functional_stc 用例, 输出到 testcase/flash_attn_stc.csv
    python3 gen_cases.py

    # 指定输出路径 (相对 assets/ 目录解析, 也支持绝对路径)
    python3 gen_cases.py -o /tmp/result.csv
    python3 gen_cases.py -o ../output/flash_attn_stc.csv

    # 指定用例模块 (对应 pytests/test_cases/<module>.py, 默认 functional_stc)
    python3 gen_cases.py --case-file functional_stc -o /tmp/result.csv

    # 生成 batch 和 head 一致性用例
    python3 gen_cases.py --suite batch_head

    # 生成的 CSV 用 ttk e2e 跑:
    python3 -m ttk e2e -i testcase/flash_attn_stc.csv --plugin .

参数说明:
    --output, -o         输出 CSV 路径, 相对 assets/ 目录或绝对路径
                         (默认: testcase/flash_attn_stc.csv)
    --case-file          用例模块名, 对应 pytests/test_cases/<name>.py
                         (默认: functional_stc)

注意:
    - -o 路径是相对 assets/ 目录拼接的, 不要再加 assets/ 前缀
    - 父目录不存在会自动创建
    - 非法用例 (nc_kv_dims 非法组合) 会直接报错, 中断生成

Reads functional_stc.py TestCases, normalizes params (same logic as
case_loader.normalize_params), computes tensor shapes, and writes a
TTK E2E CSV file compatible with:
    python3 -m ttk e2e -i flash_attn_stc.csv --plugin .

Tensor order in CSV (matches the registered FlashAttn operator schema):
    [0] q              [3] block_table       [6] seqused_q
    [1] k              [4] cu_seqlens_q      [7] seqused_kv
    [2] v              [5] cu_seqlens_kv      [8] sinks
                                                   [9] attn_mask
                                                  [10] metadata
                                                  [11] seed
                                                  [12] offset

Unused positions use None. Small integer tensors (cu_seqlens, seqused)
get their values from attributes dict → override_tensors_from_attributes.
block_table is filled by customize_inputs.
"""

import argparse
import ast
import csv
from decimal import Decimal, InvalidOperation
from itertools import accumulate
import os
import sys
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_PYTESTS = os.path.join(_HERE, "..", "pytests")
if _PYTESTS not in sys.path:
    sys.path.insert(0, _PYTESTS)

API_NAME = "torch.ops.cann_ops_transformer.flash_attn"

HEADER = [
    "testcase_name",
    "api_name",
    "tensor_view_shapes",
    "tensor_dtypes",
    "tensor_formats",
    "attributes",
    "output_tensor_indexes",
    "golden_api",
    "input_data_ranges",
    "precision_tolerances",
    "absolute_precision",
]

# kv 0 轴非连续声明列(仅套件含 nc_kv_dims 用例时输出)
NC_HEADER = ["tensor_storage_shapes", "tensor_view_offsets", "tensor_view_strides"]

BATCH_HEADER = ["batch_axis", "batch_slice_info", "batch_seed"]

DTYPE_MAP = {"fp16": "float16", "bf16": "bfloat16"}
INT_DTYPE = "int32"


# ── param normalization (mirrors case_loader.normalize_params) ──


def normalize_params(raw):
    c = dict(raw)
    layout_q = c.get("layout_q", "BNSD")
    layout_kv = c.get("layout_kv", layout_q)
    nc_kv_dims = c.get("nc_kv_dims")
    # 非法用例校验: 非 PA 必须连续; PA_BBND 仅 dim0 合法。
    if nc_kv_dims is not None:
        if layout_kv not in ("PA_BBND", "PA_BNBD", "PA_NZ"):
            raise ValueError(
                f"nc_kv_dims={nc_kv_dims} requires a paged layout, got layout_kv={layout_kv}"
            )
        if layout_kv == "PA_BBND" and nc_kv_dims == (0, 1):
            raise ValueError(
                f"Only axis 0 may be non-contiguous for PA_BBND, got nc_kv_dims={nc_kv_dims}"
            )
    c.setdefault("layout_kv", layout_q)
    c.setdefault("layout_out", layout_q)
    c.setdefault("N2", c["N1"])
    c.setdefault("S2", c.get("S1"))
    c.setdefault("DV", c.get("D"))
    c.setdefault("mask_mode", 0)
    c.setdefault("win_left", -1)
    c.setdefault("win_right", -1)
    c.setdefault("return_softmax_lse", False)

    for key in ("cu_seqlens_q", "cu_seqlens_kv", "seqused_q", "seqused_kv"):
        if c.get(key) == [None] or c.get(key) is None:
            c.pop(key, None)

    for layout, field in ((layout_q, "cu_seqlens_q"), (layout_kv, "cu_seqlens_kv")):
        if layout == "TND" and c.get(field) is None:
            raise ValueError(f"{field} is required for TND; declare it explicitly")
    layout_kv_val = c.get("layout_kv", layout_q)
    if layout_kv_val in ("PA_BBND", "PA_BNBD", "PA_NZ"):
        c.setdefault("block_size", 128)
        if "seqused_kv" not in c:
            raise ValueError("paged KV requires explicit seqused_kv")

        if layout_kv_val == "PA_NZ":
            dtype_str = c.get("Dtype", "fp16")
            c["nz_blk_elem"] = 16 if dtype_str in ("fp16", "bf16") else 32
            c["D_nz_sub"] = c["D"] // c["nz_blk_elem"]
            c["DV_nz_sub"] = c.get("DV", c["D"]) // c["nz_blk_elem"]

        if c.get("block_table") is not None and isinstance(c.get("block_table"), list):
            bt_raw = c["block_table"]
            c["num_blocks"] = int(max(max(row) for row in bt_raw)) + 1
            c["_bt_b"] = len(bt_raw)
            c["_bt_max_blk"] = max(len(row) for row in bt_raw)
            return c

        seqused_kv = c["seqused_kv"]
        block_size = c["block_size"]
        bt_shape = c.get("block_table_shape", [])
        if bt_shape:
            b_val = bt_shape[0]
            max_blk = bt_shape[1]
        else:
            b_val = c.get("B", 1)
            if layout_q == "TND":
                cu_q = c.get("cu_seqlens_q")
                b_val = len(cu_q) - 1 if cu_q else 1
            max_blk = (
                (max(seqused_kv) + block_size - 1) // block_size if seqused_kv else 1
            )
        # num_blocks 取按 seqused_kv 顺序填充实际占用的 page 数(与 inputs.py 填充一致),
        # 避免按 max_blk*B 整体分配导致 K/V 缓冲过度分配(如 (30,4096) 多出约 300 倍)
        used = 0
        if len(seqused_kv) != b_val:
            raise ValueError(
                f"seqused_kv has {len(seqused_kv)} lengths, expected {b_val} batches"
            )
        for i in range(b_val):
            s = seqused_kv[i]
            pages = (s + block_size - 1) // block_size
            if pages > max_blk:
                raise ValueError(
                    f"seqused_kv[{i}]={s} requires {pages} pages, block_table row holds {max_blk}"
                )
            used += (int(s) + block_size - 1) // block_size
        c.setdefault("num_blocks", max(used, 1))
        c["_bt_b"] = b_val
        c["_bt_max_blk"] = max_blk
    return c


# ── shape computation ──


def _qkv_shapes(p):
    layout_q = p.get("layout_q", "BNSD")
    layout_kv = p.get("layout_kv", layout_q)
    B = p.get("B", 1)
    N1 = p["N1"]
    N2 = p.get("N2", N1)
    S1 = p.get("S1", 1)
    S2 = p.get("S2", S1)
    D = p["D"]
    DV = p.get("DV", D)

    if layout_q == "BNSD":
        q_shape = (B, N1, S1, D)
    elif layout_q == "BSND":
        q_shape = (B, S1, N1, D)
    elif layout_q == "TND":
        cu_q = p.get("cu_seqlens_q")
        total_s1 = cu_q[-1] if cu_q else S1
        q_shape = (total_s1, N1, D)
    else:
        raise ValueError(f"unsupported layout_q: {layout_q}")

    if layout_kv == "BNSD":
        k_shape = (B, N2, S2, D)
        v_shape = (B, N2, S2, DV)
    elif layout_kv == "BSND":
        k_shape = (B, S2, N2, D)
        v_shape = (B, S2, N2, DV)
    elif layout_kv == "TND":
        cu_kv = p.get("cu_seqlens_kv")
        total_s2 = cu_kv[-1] if cu_kv else S2
        k_shape = (total_s2, N2, D)
        v_shape = (total_s2, N2, DV)
    elif layout_kv == "PA_BBND":
        num_blocks = p.get("num_blocks", 1)
        bs = p.get("block_size", 128)
        k_shape = (num_blocks, bs, N2, D)
        v_shape = (num_blocks, bs, N2, DV)
    elif layout_kv == "PA_BNBD":
        num_blocks = p.get("num_blocks", 1)
        bs = p.get("block_size", 128)
        k_shape = (num_blocks, N2, bs, D)
        v_shape = (num_blocks, N2, bs, DV)
    elif layout_kv == "PA_NZ":
        num_blocks = p.get("num_blocks", 1)
        bs = p.get("block_size", 128)
        nz_sub = p.get("D_nz_sub", D // 16)
        dv_nz_sub = p.get("DV_nz_sub", DV // 16)
        nz_blk = p.get("nz_blk_elem", 16)
        k_shape = (num_blocks, N2, nz_sub, bs, nz_blk)
        v_shape = (num_blocks, N2, dv_nz_sub, bs, nz_blk)
    else:
        raise ValueError(f"unsupported layout_kv: {layout_kv}")

    return q_shape, k_shape, v_shape


def _aux_shapes(p):
    """Compute shapes for block_table, cu_seqlens_q/kv, seqused_q/kv."""
    layout_q = p.get("layout_q", "BNSD")
    layout_kv = p.get("layout_kv", layout_q)
    B = p.get("B", 1)

    bt_shape = None
    if layout_kv in ("PA_BBND", "PA_BNBD", "PA_NZ"):
        bt_b = p.get("_bt_b", B)
        bt_max_blk = p.get("_bt_max_blk", 1)
        bt_shape = (bt_b, bt_max_blk)

    cu_q = p.get("cu_seqlens_q")
    cu_kv = p.get("cu_seqlens_kv")
    sq = p.get("seqused_q")
    skv = p.get("seqused_kv")

    cu_q_shape = (len(cu_q),) if cu_q is not None else None
    cu_kv_shape = (len(cu_kv),) if cu_kv is not None else None
    sq_shape = (len(sq),) if sq is not None else None
    skv_shape = (len(skv),) if skv is not None else None

    return bt_shape, cu_q_shape, cu_kv_shape, sq_shape, skv_shape


# ── attributes builder ──


def _integer_attribute(name, value):
    if isinstance(value, str):
        try:
            parsed = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"{name} must encode an integer, got {value!r}") from exc
        if not parsed.is_finite() or parsed != parsed.to_integral_value():
            raise ValueError(f"{name} must encode an integer, got {value!r}")
        value = int(parsed)
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _build_attrs(p):
    attrs = {}

    def _set(key, val):
        if val is not None:
            attrs[key] = val

    D = p["D"]
    scale = p.get("scale")
    if scale is None:
        scale = 1.0 / (D**0.5)
    _set("softmax_scale", float(scale))

    _set("mask_mode", _integer_attribute("mask_mode", p.get("mask_mode", 0)))

    _set("win_left", _integer_attribute("win_left", p.get("win_left", -1)))
    _set("win_right", _integer_attribute("win_right", p.get("win_right", -1)))

    _set("layout_q", p.get("layout_q", "BNSD"))
    _set("layout_kv", p.get("layout_kv", p.get("layout_q", "BNSD")))
    _set("layout_out", p.get("layout_out", p.get("layout_q", "BNSD")))

    rsl = p.get("return_softmax_lse", False)
    _set(
        "return_softmax_lse",
        bool(int(rsl)) if isinstance(rsl, (int, str)) else bool(rsl),
    )

    # Dropout 参数仅在用例显式声明时输出, 保持无 dropout 用例 CSV 不变。
    if p.get("dropout_p") is not None:
        _set("dropout_p", float(p["dropout_p"]))
    for name in ("seed", "offset"):
        if p.get(name) is not None:
            value = _integer_attribute(name, p[name])
            if not 0 <= value < 1 << 64:
                raise ValueError(f"{name} must fit uint64")
            _set(f"{name}_values", [value])

    layout_q = p.get("layout_q", "BNSD")
    if layout_q == "TND":
        cu_q = p.get("cu_seqlens_q")
        if cu_q:
            _set("batch_size", len(cu_q) - 1)
    else:
        _set("batch_size", int(p.get("B", 1)))

    cu_q = p.get("cu_seqlens_q")
    cu_kv = p.get("cu_seqlens_kv")
    sq = p.get("seqused_q")
    skv = p.get("seqused_kv")
    # 小整数张量的值不直接放同名 attr: TTK match_overload 会把
    # "张量参数名出现在 attrs" 重复计入输入数, 超出 FlashAttn 的
    # 张量参数上限导致 PARAM_PLAN_FAILURE。改用 *_values 键,
    # 由 impl/inputs.py customize_inputs 填入对应张量。
    _set("cu_seqlens_q_values", list(cu_q) if cu_q is not None else None)
    _set("cu_seqlens_kv_values", list(cu_kv) if cu_kv is not None else None)
    _set("seqused_q_values", list(sq) if sq is not None else None)
    _set("seqused_kv_values", list(skv) if skv is not None else None)

    _set("max_seqlen_q", _resolve_max_seqlen(p, "q", cu_q, sq))
    _set("max_seqlen_kv", _resolve_max_seqlen(p, "kv", cu_kv, skv))

    layout_kv = p.get("layout_kv", layout_q)
    if layout_kv in ("PA_BBND", "PA_BNBD", "PA_NZ"):
        _set("block_size", int(p.get("block_size", 128)))

    for key in ("block_table", "sinks_values"):
        if p.get(key) is not None:
            attrs["block_table_values" if key == "block_table" else key] = p[key]
    return attrs


def _resolve_max_seqlen(p, suffix, cu_seqlens, seqused):
    """Same logic as pytests data.py _resolve_max_seqlen."""
    explicit = p.get(f"max_seqlen_{suffix}")
    if explicit is not None:
        return _integer_attribute(f"max_seqlen_{suffix}", explicit)
    if seqused:
        return max(int(x) for x in seqused)
    if cu_seqlens and len(cu_seqlens) > 1:
        return max(
            cu_seqlens[i + 1] - cu_seqlens[i] for i in range(len(cu_seqlens) - 1)
        )
    fallback = p.get("S2", p.get("S1", 1)) if suffix == "kv" else p.get("S1", 1)
    return int(fallback)


# ── precision ──


def _precision(p):
    rtol = 0.0078125 if p["Dtype"] == "bf16" else 0.005
    return ((rtol, 0.005), (0.005, 0.005))


def _absolute_precision(p):
    return (1e-4 if p["Dtype"] == "bf16" else 2.5e-5, 2.5e-5)


# ── data ranges ──


def _data_ranges(p, num_tensors):
    q_range = p.get("q_range", (-5.0, 5.0))
    k_range = p.get("k_range", (-5.0, 5.0))
    v_range = p.get("v_range", (-5.0, 5.0))
    main = [tuple(q_range), tuple(k_range), tuple(v_range)]
    aux = [(None, None)] * (num_tensors - 3)
    return tuple(main + aux)


# ── CSV row builder ──


def _nc_fields(shape, nc_kv_dims):
    """构造 kv 非连续视图的 storage/stride/offset 三元组。

    与 pytests utils/data.py make_noncontiguous 逐位一致:
      nc_kv_dims == 0      -> pad dim1 (+1 元素), 0 轴 stride 膨胀
      nc_kv_dims == (0, 1) -> pad dim2 (+1 元素), 0/1 轴 stride 联动膨胀
    返回 (storage_shape, view_stride, view_offset); 无 NC 时返回 (None, None, None)。
    """
    if nc_kv_dims in (0, (0,)):
        pad_dim = 1
    elif nc_kv_dims == (0, 1):
        pad_dim = 2
    else:
        raise ValueError(f"unsupported nc_kv_dims: {nc_kv_dims}")
    storage = list(shape)
    storage[pad_dim] += 1
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * storage[d + 1]
    return tuple(storage), tuple(strides), 0


def _contiguous_stride(shape):
    """计算 shape 的连续 strides (numpy/torch 行主序约定)。"""
    if not shape:
        return ()
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    return tuple(strides)


def _build_row(case_name, p, *, with_storage=False):
    q_shape, k_shape, v_shape = _qkv_shapes(p)
    bt_shape, cu_q_shape, cu_kv_shape, sq_shape, skv_shape = _aux_shapes(p)
    attrs = _build_attrs(p)

    mask_mode = _integer_attribute("mask_mode", p.get("mask_mode", 0))
    attn_mask_shape = (2048, 2048) if mask_mode in (3, 4) else None

    # Metadata is allocated by npu_preprocess on the execution device.
    metadata_shape = (-1,)

    shapes = [
        q_shape,
        k_shape,
        v_shape,
        bt_shape,
        cu_q_shape,
        cu_kv_shape,
        sq_shape,
        skv_shape,
        (p["N1"],) if p.get("sinks", p.get("enable_learnable_sink", False)) else None,
        attn_mask_shape,
        metadata_shape,
    ]
    if "seed_values" in attrs or "offset_values" in attrs:
        shapes.extend(
            (1,) if f"{name}_values" in attrs else None for name in ("seed", "offset")
        )
    dtype_str = DTYPE_MAP[p["Dtype"]]

    dtypes = [dtype_str, dtype_str, dtype_str]
    for i in range(3, len(shapes)):
        if shapes[i] is None:
            dtypes.append(None)
        elif i == 8:
            dtypes.append("float32")
        elif i == 9:
            dtypes.append("int8")
        elif i > 10:
            dtypes.append("uint64")
        else:
            dtypes.append(INT_DTYPE)

    data_ranges = list(_data_ranges(p, len(shapes)))
    if shapes[8] is not None:
        data_ranges[8] = tuple(p.get("sinks_range", (-1.0, 1.0)))
    data_ranges[10] = (0, 0)  # metadata 占位: TTK 按 range 填充 0 即可
    for i in range(11, len(shapes)):
        if shapes[i] is not None:
            data_ranges[i] = (0, 0)
    data_ranges = tuple(data_ranges)

    prec = _precision(p)

    # kv 0 轴非连续声明列(仅套件含 nc_kv_dims 用例时输出)。
    # 注意: TTK 对这三列没有"留空=None=默认连续"的回退 —— flat_storage_shape/
    # flat_view_offset 会把显式 None 原样返回 (RandomData 与 torch.as_strided 均会
    # 抛错导致 INPUT_GEN_FAILURE), 因此所有有张量的槽位都必须填显式连续值。
    nc_kv_dims = p.get("nc_kv_dims")
    storage_shapes = [None] * len(shapes)
    view_strides = [None] * len(shapes)
    view_offsets = [None] * len(shapes)
    if nc_kv_dims is not None or with_storage:
        for i, shape in enumerate(shapes):
            if shape is None or -1 in shape:
                continue  # Empty and dynamic slots have no host storage override.
            if i in (1, 2) and nc_kv_dims is not None:
                storage_shapes[i], view_strides[i], view_offsets[i] = _nc_fields(
                    shape, nc_kv_dims
                )
            else:
                storage_shapes[i] = shape
                view_strides[i] = _contiguous_stride(shape)
                view_offsets[i] = 0

    return [
        case_name,
        API_NAME,
        repr(tuple(shapes)),
        repr(tuple(dtypes)),
        "",
        repr(attrs),
        "",
        "",
        repr(data_ranges),
        repr(prec),
        repr(_absolute_precision(p)),
        repr(tuple(storage_shapes)),
        repr(tuple(view_offsets)),
        repr(tuple(view_strides)),
    ]


# ── main ──


def metadata_cases():
    raw = dict(
        B=1,
        N1=1,
        N2=1,
        S1=1,
        S2=16,
        D=64,
        Dtype="fp16",
        layout_q="BSND",
        layout_kv="BSND",
        layout_out="BSND",
        return_softmax_lse=True,
        q_range=(0, 0),
        k_range=(0, 0),
        v_range=(1, 1),
    )
    rows = []
    for name, shape, dtype, data_range in (
        ("wrong_dtype", (8192,), "float32", (0, 1)),
        ("wrong_rank", (64, 128), "int32", (0, 1)),
        ("empty", (0,), "int32", (0, 0)),
        ("absent", None, None, (None, None)),
    ):
        row = _build_row(f"fa_metadata_viewshape_{name}", normalize_params(raw))[
            : len(HEADER)
        ]
        shapes = list(ast.literal_eval(row[2]))
        dtypes = list(ast.literal_eval(row[3]))
        ranges = list(ast.literal_eval(row[8]))
        shapes[10] = shape
        dtypes[10] = dtype
        ranges[10] = data_range
        row[2], row[3], row[8] = (
            repr(tuple(shapes)),
            repr(tuple(dtypes)),
            repr(tuple(ranges)),
        )
        rows.append(row)
    return rows


def _sinks_smoke_cases():
    """TND D256 sinks across a 256-token tile boundary, with MHA and GQA."""
    profiles = (
        ("mha", (257,), (257,), 4, 4),
        ("gqa_varlen", (129, 257), (193, 321), 4, 2),
    )
    rows = []
    for dtype in ("fp16", "bf16"):
        for mode, left, right, mask_name in (
            (3, -1, -1, "causal"),
            (4, 127, 0, "window128"),
        ):
            for name, q_lengths, kv_lengths, nq, nk in profiles:
                cu_q, cu_kv = [0], [0]
                for length in q_lengths:
                    cu_q.append(cu_q[-1] + length)
                for length in kv_lengths:
                    cu_kv.append(cu_kv[-1] + length)
                raw = dict(
                    B=len(q_lengths),
                    N1=nq,
                    N2=nk,
                    S1=max(q_lengths),
                    S2=max(kv_lengths),
                    D=256,
                    DV=256,
                    Dtype=dtype,
                    layout_q="TND",
                    layout_kv="TND",
                    layout_out="TND",
                    cu_seqlens_q=cu_q,
                    cu_seqlens_kv=cu_kv,
                    max_seqlen_q=max(q_lengths),
                    max_seqlen_kv=max(kv_lengths),
                    mask_mode=mode,
                    win_left=left,
                    win_right=right,
                    sinks=True,
                    sinks_range=(-1.0, 1.0),
                    return_softmax_lse=True,
                    q_range=(-1.0, 1.0),
                    k_range=(-1.0, 1.0),
                    v_range=(-1.0, 1.0),
                )
                rows.append(
                    _build_row(
                        f"fa3_smoke_tnd_d256_sinks_{mask_name}_{name}_{dtype}",
                        normalize_params(raw),
                        with_storage=True,
                    )
                )
    return rows


def _fa4_boundary_smoke_cases():
    base = dict(
        B=2,
        N1=4,
        N2=1,
        S1=5,
        S2=19,
        D=128,
        layout_q="BSND",
        return_softmax_lse=True,
        q_range=(-1.0, 1.0),
        k_range=(-1.0, 1.0),
        v_range=(-1.0, 1.0),
    )
    profiles = (
        (
            "dense_d72_custom_scale",
            dict(
                D=72,
                S1=33,
                S2=65,
                scale=0.25,
                sinks=True,
                sinks_values=[-4, -1, 1, 4],
            ),
        ),
        (
            "paged_bnbd_d72_reused_pages",
            dict(
                D=72,
                N2=2,
                S2=33,
                layout_q="BNSD",
                layout_kv="PA_BNBD",
                layout_out="BSND",
                block_size=16,
                block_table=[[2, 0, 2], [0, 1, -1]],
                nc_kv_dims=(0, 1),
                seqused_q=[5, 3],
                seqused_kv=[33, 17],
                mask_mode=3,
            ),
        ),
        (
            "paged_nz_d192_dv128_partial_pages",
            dict(
                D=192,
                DV=128,
                N2=2,
                S1=33,
                S2=109,
                layout_q="TND",
                layout_kv="PA_NZ",
                cu_seqlens_q=[0, 33, 50],
                block_size=48,
                block_table=[[2, 0, 2], [2, 1, -1]],
                nc_kv_dims=(0, 1),
                seqused_kv=[109, 49],
                mask_mode=4,
                win_left=-1,
                win_right=5,
            ),
        ),
        (
            "tnd_d192_dv128_gqa3",
            dict(
                D=192,
                DV=128,
                N1=6,
                N2=2,
                S1=129,
                S2=193,
                layout_q="TND",
                cu_seqlens_q=[0, 129, 192],
                cu_seqlens_kv=[0, 193, 290],
                mask_mode=3,
            ),
        ),
        (
            "decode_d256_gqa8_sinks",
            dict(
                D=256,
                N1=8,
                S1=1,
                S2=513,
                mask_mode=3,
                sinks=True,
            ),
        ),
        (
            "tnd_empty_q_prefix",
            dict(
                B=3,
                D=64,
                S1=31,
                S2=65,
                layout_q="TND",
                cu_seqlens_q=[0, 0, 17, 48],
                cu_seqlens_kv=[0, 32, 81, 146],
            ),
        ),
        ("empty_kv_no_sink", dict(seqused_kv=[0, 19])),
        ("fully_masked_causal_no_sink", dict(S1=9, S2=3, mask_mode=3)),
        (
            "fully_masked_right_window_no_sink",
            dict(
                S1=9,
                S2=3,
                mask_mode=4,
                win_left=-1,
                win_right=2,
            ),
        ),
        (
            "left_window_across_tiles",
            dict(
                S1=129,
                S2=257,
                mask_mode=4,
                win_left=32,
                win_right=-1,
                sinks=True,
            ),
        ),
    )
    return [
        _build_row(
            f"fa4_smoke_{name}_{dtype}",
            normalize_params(dict(base, **overrides, Dtype=dtype)),
            with_storage=True,
        )
        for name, overrides in profiles
        for dtype in ("fp16", "bf16")
    ]


def fa4_smoke_cases():
    """Cover supported layout/mask triples and feature boundaries in both dtypes.

    Head dimensions, windows, head ratios, sinks and LSE rotate across layouts
    to keep smoke small instead of expanding their full Cartesian product.
    """
    rows = []
    pairs = ((64, 64), (72, 72), (128, 128), (256, 256), (192, 128))
    windows = ((127, 0), (0, 0), (2, 3), (-1, 5), (5, -1), (-1, -1))
    layouts = [
        (lq, lk, lo)
        for lq in ("BSND", "BNSD", "TND")
        for lk in (lq, "PA_BBND", "PA_BNBD", "PA_NZ")
        for lo in (("BNSD", "BSND") if lq == "BNSD" else (lq,))
    ]
    for index, (lq, lk, lo) in enumerate(layouts):
        d, dv = pairs[index % len(pairs)]
        if lk == "PA_NZ" and d == 72:
            d, dv = 256, 256
        for dtype in ("fp16", "bf16"):
            for mode in (0, 3, 4):
                raw = dict(
                    B=2,
                    N1=4,
                    N2=(1, 2, 4)[index % 3],
                    S1=5,
                    S2=19,
                    D=d,
                    DV=dv,
                    Dtype=dtype,
                    layout_q=lq,
                    layout_kv=lk,
                    layout_out=lo,
                    seqused_q=[4, 2],
                    seqused_kv=[19, 13],
                    mask_mode=mode,
                    win_left=windows[index % len(windows)][0] if mode == 4 else -1,
                    win_right=windows[index % len(windows)][1] if mode == 4 else -1,
                    sinks=bool(index % 2),
                    return_softmax_lse=bool((index // 2) % 2),
                    q_range=(-1.0, 1.0),
                    k_range=(-1.0, 1.0),
                    v_range=(-1.0, 1.0),
                )
                if lq == "TND":
                    raw["cu_seqlens_q"] = [0, 5, 9]
                if lk == "TND":
                    raw["cu_seqlens_kv"] = [0, 19, 34]
                if lk.startswith("PA_"):
                    raw.update(block_size=16, block_table=[[2, 0], [2, -1]])
                name = f"fa3_smoke_{lq}_{lk}_{lo}_d{d}_dv{dv}_mask{mode}_{dtype}"
                rows.append(_build_row(name, normalize_params(raw), with_storage=True))
    # Boundary features not expressed by the structural grid above.
    for dtype in ("fp16", "bf16"):
        for profile in (
            "fixed",
            "empty_q",
            "empty_kv",
            "all_empty",
            "empty_tnd",
            "optional_max",
            "nc_bbnd",
            "nc_bnbd",
            "nc_nz",
        ):
            raw = dict(
                B=3,
                N1=4,
                N2=2,
                S1=7,
                S2=9,
                D=128,
                DV=128,
                Dtype=dtype,
                layout_q="BNSD",
                layout_kv="BNSD",
                layout_out="BSND",
                mask_mode=3,
                return_softmax_lse=True,
                sinks=True,
                q_range=(-1.0, 1.0),
                k_range=(-1.0, 1.0),
                v_range=(-1.0, 1.0),
            )
            if profile != "fixed":
                raw.update(seqused_q=[7, 5, 3], seqused_kv=[9, 3, 1])
            if profile == "empty_q":
                raw["seqused_q"] = [0, 5, 3]
            elif profile == "empty_kv":
                raw["seqused_kv"] = [0, 3, 1]
            elif profile == "all_empty":
                raw.update(seqused_q=[0, 0, 0], seqused_kv=[0, 0, 0])
            elif profile == "empty_tnd":
                raw.update(
                    layout_q="TND",
                    layout_kv="TND",
                    layout_out="TND",
                    cu_seqlens_q=[0, 0, 5, 8],
                    cu_seqlens_kv=[0, 9, 9, 10],
                    seqused_q=[0, 5, 3],
                    seqused_kv=[9, 0, 1],
                )
            elif profile == "optional_max":
                raw.update(max_seqlen_q=-1, max_seqlen_kv=-1)
            elif profile.startswith("nc_"):
                raw.update(
                    layout_kv={
                        "nc_bbnd": "PA_BBND",
                        "nc_bnbd": "PA_BNBD",
                        "nc_nz": "PA_NZ",
                    }[profile],
                    block_size=32 if profile == "nc_bbnd" else 128,
                    block_table=[[1], [0], [1]],
                    nc_kv_dims=(0,) if profile == "nc_bbnd" else (0, 1),
                )
            rows.append(
                _build_row(
                    f"fa3_smoke_{profile}_{dtype}",
                    normalize_params(raw),
                    with_storage=True,
                )
            )
    rows.extend(_sinks_smoke_cases())
    rows.extend(_fa4_boundary_smoke_cases())
    return rows


def _request_slices(layout, batch_size, cu_seqlens):
    """Map each logical request to its interval on tensor axis 0."""
    if layout in ("BSND", "BNSD"):
        return tuple((b, b + 1, 1) for b in range(batch_size))
    if layout != "TND":
        raise ValueError(f"Unsupported batch consistency layout: {layout}")
    if not cu_seqlens or len(cu_seqlens) != batch_size + 1 or cu_seqlens[0] != 0:
        raise ValueError("TND requires B + 1 cumulative lengths starting at zero")
    spans = tuple((a, b, 1) for a, b in zip(cu_seqlens, cu_seqlens[1:]))
    if any(a >= b for a, b, _ in spans):
        raise ValueError("TTK sample slices must be nonempty and increasing")
    return spans


def _consistency_row(name, p, axis, q_slices, kv_slices, seeds, kv_seeds=None):
    row = _build_row(name, normalize_params(p))[: len(HEADER)]
    shapes = ast.literal_eval(row[HEADER.index("tensor_view_shapes")])
    axes, slices, sample_seeds = ([None] * len(shapes) for _ in range(3))

    def bind(slot, dim, spans, ids, offset):
        if len(spans) != len(ids):
            raise ValueError(
                f"{name}: inconsistent slice and seed counts for slot {slot}"
            )
        axes[slot] = (dim,)
        slices[slot] = (spans,)
        sample_seeds[slot] = (tuple(seed + offset for seed in ids),)

    if kv_seeds is None:
        kv_seeds = seeds
    bind(0, axis, q_slices, seeds, 0)
    bind(1, axis, kv_slices, kv_seeds, 1)
    bind(2, axis, kv_slices, kv_seeds, 2)
    if p.get("sinks"):
        bind(8, 0, q_slices, seeds, 3)

    # Prefix lengths and mask values are populated by customize_inputs.
    ranges = list(ast.literal_eval(row[HEADER.index("input_data_ranges")]))
    for i in (4, 5, 9):
        if shapes[i] is not None:
            ranges[i] = (0, 0)
    row[HEADER.index("input_data_ranges")] = repr(tuple(ranges))
    return row + [repr(tuple(field)) for field in (axes, slices, sample_seeds)]


def _request_params(profile, lengths, order, max_q, max_kv):
    p = dict(profile, B=len(order), max_seqlen_q=max_q, max_seqlen_kv=max_kv)
    for index, suffix in enumerate(("q", "kv")):
        sizes = [lengths[i][index] for i in order]
        if p[f"layout_{suffix}"] == "TND":
            p[f"cu_seqlens_{suffix}"] = list(accumulate(sizes, initial=0))
        else:
            if len(set(sizes)) != 1:
                raise ValueError(
                    "Dense consistency cases require a fixed padded length"
                )
            p[f"S{index + 1}"] = sizes[0]
    return p


def _batch_rows(profile, base, lengths, packs, tag=""):
    for suffix, order, max_q, max_kv in packs:
        p = _request_params(profile, lengths, order, max_q, max_kv)
        q = _request_slices(p["layout_q"], p["B"], p.get("cu_seqlens_q"))
        kv = _request_slices(p["layout_kv"], p["B"], p.get("cu_seqlens_kv"))
        # Seeds follow request identity when the pack changes order or size.
        seeds = tuple(base + 10 * i for i in order)
        name = f"fa_batch_{tag}{_consistency_name(p)}_{suffix}"
        yield _consistency_row(name, p, 0, q, kv, seeds)


def _head_rows(profile, base, lengths, max_q, max_kv, *, split_group=False):
    axis = 2 if profile["layout_q"] == "BSND" else 1
    kind = "group" if split_group else "heads"
    for suffix, order in (("full", (0, 1)), ("left", (0,)), ("right", (1,))):
        p = _request_params(profile, lengths, (0, 1), max_q, max_kv)
        p.update(N1=4 * len(order), N2=2 if split_group else len(order), sinks=True)
        seeds = tuple(base + 10 * i for i in order)
        q = tuple((4 * i, 4 * i + 4, 1) for i in range(len(order)))
        kv = tuple((i, i + 1, 1) for i in range(len(order)))
        if split_group:
            # Even/odd Q heads keep both KV heads, changing G from 4 to 2.
            if suffix == "full":
                q = ((0, 8, 2), (1, 8, 2))
            kv = ((0, 2, 1),)
        name = f"fa_{kind}_{_consistency_name(p)}_{suffix}"
        yield _consistency_row(
            name, p, axis, q, kv, seeds, (base,) if split_group else seeds
        )


def _consistency_name(p):
    return f"{p['layout_q']}_{p['D']}_m{p['mask_mode']}_{DTYPE_MAP[p['Dtype']]}"


def _consistency_profile(layout, d, dv, scale, dtype, mask):
    return dict(
        layout_q=layout,
        layout_kv=layout,
        layout_out=layout,
        D=d,
        DV=dv,
        scale=scale,
        Dtype=dtype,
        N1=8,
        N2=2,
        mask_mode=mask,
        win_left=511 if mask == 4 else -1,
        win_right=0 if mask == 4 else -1,
        return_softmax_lse=True,
        q_range=(-1.0, 1.0),
        k_range=(-1.0, 1.0),
        v_range=(-1.0, 1.0),
    )


def batch_head_cases():
    lengths = ((31, 513), (257, 1025), (1, 4097))
    packs = (
        ("solo", (0,), 31, 513),
        ("pair", (0, 1), 257, 1025),
        ("mix", (2, 0, 1), 257, 4097),
        ("reorder", (1, 2, 0), 257, 4097),
    )
    profiles = (
        (64, 64, 0.125, "fp16", 3),
        (72, 72, 0.11785113019775792, "bf16", 0),
        (128, 128, 0.08838834764831843, "bf16", 3),
        (192, 128, 0.07216878364870323, "fp16", 3),
        (256, 256, 0.0625, "bf16", 0),
        (64, 64, 0.125, "bf16", 4),
    )
    rows = []
    for i, spec in enumerate(profiles):
        profile = _consistency_profile("TND", *spec)
        rows.extend(_batch_rows(profile, 1000 + 100 * i, lengths, packs))
        rows.extend(_head_rows(profile, 2000 + 100 * i, lengths, 257, 1025))
    group = _consistency_profile("TND", 64, 64, 0.125, "bf16", 3)
    rows.extend(_head_rows(group, 4000, lengths, 257, 1025, split_group=True))

    dense_packs = [(name, order, 33, 513) for name, order, _, _ in packs]
    for i, (layout, dtype) in enumerate((("BSND", "fp16"), ("BNSD", "bf16"))):
        dense = _consistency_profile(layout, 64, 64, 0.125, dtype, 3)
        rows.extend(_batch_rows(dense, 5000 + 100 * i, ((33, 513),) * 3, dense_packs))
        rows.extend(
            _head_rows(
                dict(dense, mask_mode=0), 6000 + 100 * i, ((33, 513),) * 2, 33, 513
            )
        )

    rows.extend(_batch_boundary_cases())
    return rows


def _batch_boundary_cases():
    # Requests 0 and 2 have identical lengths but distinct seeds.
    prefill = ((127, 255), (128, 256), (127, 255), (129, 257))
    decode = ((1, 4097), (1, 513), (1, 4097), (1, 1025))
    prefill_packs = (
        ("solo", (0,), 127, 255),
        ("pair", (0, 1), 128, 256),
        ("mix", (2, 0, 3, 1), 129, 257),
        ("reorder", (3, 1, 2, 0), 129, 257),
        ("subset", (3, 2), 129, 257),
    )
    decode_packs = [(name, order, 1, 4097) for name, order, _, _ in prefill_packs]
    dense_packs = [(name, order, 129, 257) for name, order, _, _ in prefill_packs]
    for i, spec in enumerate(
        ((128, 128, 0.08838834764831843, "bf16", 3), (256, 256, 0.0625, "fp16", 0))
    ):
        profile = _consistency_profile("TND", *spec)
        yield from _batch_rows(
            profile, 7000 + 100 * i, prefill, prefill_packs, "prefill_"
        )
        yield from _batch_rows(profile, 8000 + 100 * i, decode, decode_packs, "decode_")
    for i, (layout, dtype) in enumerate((("BSND", "bf16"), ("BNSD", "fp16"))):
        profile = _consistency_profile(layout, 128, 128, 0.08838834764831843, dtype, 3)
        yield from _batch_rows(
            profile, 9000 + 100 * i, ((129, 257),) * 4, dense_packs, "prefill_"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Convert pytests TestCases → TTK E2E CSV"
    )
    parser.add_argument(
        "--output",
        "-o",
        default="testcase/flash_attn_stc.csv",
        help="Output CSV path relative to assets (default: testcase/flash_attn_stc.csv)",
    )
    parser.add_argument(
        "--case-file",
        default="functional_stc",
        help="Test case module (default: functional_stc)",
    )
    parser.add_argument(
        "--suite",
        choices=("pytest", "metadata", "fa4_smoke", "batch_head"),
        default="pytest",
    )
    args = parser.parse_args()
    if args.suite != "pytest":
        suites = {
            "metadata": ("flash_attn_metadata_viewshape.csv", metadata_cases, []),
            "fa4_smoke": ("flash_attn_fa4_smoke.csv", fa4_smoke_cases, NC_HEADER),
            "batch_head": ("flash_attn_batch_head.csv", batch_head_cases, BATCH_HEADER),
        }
        filename, generate, extra_header = suites[args.suite]
        output = (
            Path(args.output)
            if args.output != "testcase/flash_attn_stc.csv"
            else Path("testcase") / filename
        )
        if not output.is_absolute():
            output = Path(_HERE) / output
        output.parent.mkdir(parents=True, exist_ok=True)
        rows = generate()
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER + extra_header)
            writer.writerows(rows)
        print(f"wrote {output} ({len(rows)} cases)")
        return
    from core.case_loader import load_case_modules

    cases = load_case_modules([f"test_cases.{args.case_file}"])

    has_nc = any("nc_kv_dims" in raw for raw in cases.values())
    header = HEADER + NC_HEADER if has_nc else HEADER

    out_path = os.path.join(_HERE, args.output)
    rows = []
    for case_id, raw_params in sorted(cases.items()):
        short_name = case_id.rsplit("/", 1)[-1]
        try:
            p = normalize_params(raw_params)
            row = _build_row(short_name, p)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{case_id}: {exc}") from exc
        rows.append(row if has_nc else row[: len(HEADER)])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"wrote {out_path} ({len(rows)} cases)")


if __name__ == "__main__":
    main()
