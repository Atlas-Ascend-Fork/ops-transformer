# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""将独立数值参考的判定结果适配为 TTK 比较记录和展示信息。"""

import importlib.util

import logging

import os

import sys

import torch

_INPUT_NAMES = [
    "x",
    "wqa",
    "wqb",
    "wkva",
    "wkb",
    "norm_weight_qa",
    "norm_weight_kva",
    "kv_cache",
    "cache_index",
    "quant_scale_kv",
    "rope_sin",
    "rope_cos",
]

_REFERENCE_ATTRS = (
    "norm_eps",
    "qkv_quant_mode",
    "cache_mode",
    "qr_scale",
    "kvr_scale",
    "rope_mode",
    "return_qr",
)

TOLERANCE = {
    "bfloat16": {"standard": "stat_rel_err"},
    "float32": {"standard": "stat_rel_err"},
}


def _load_sibling(stem):
    name = f"mla_prolog_v4_ttk_assets_impl_{stem}"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{stem}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _as_torch(value):
    import mla_prolog_v4_ttk_ops as adapter

    tensor = adapter._transport().to_torch(value)
    return tensor.detach().cpu() if tensor is not None else None


def _cache_snapshot(value):
    """创建独立、连续的 CPU Cache 存储快照。

    设备布局由预处理保留；仅整理 CPU 快照，并保持各页 PA_BSND/PA_NZ 的载荷字节。
    """
    tensor = _as_torch(value)
    return tensor.contiguous().clone() if tensor is not None else None


def _mode_attr(name, value):
    import mla_prolog_v4_ttk_ops as adapter

    return adapter._mode_int(name, value)


_THREE_TO_TWO = {
    "cache": "cache",
    "cache_kv": "kv",
    "cache_kr": "kr",
}

_DISPLAY_SLOTS = ("q", "descale_q", "qr", "cache")


def _display_records(records):
    """将详细分段记录汇总到四个公开输出槽位。

    Comparison 列的百分比依次对应 q、descale_q、qr 和 kv_cache。
    KV、KR、cache_descale 及分支诊断继续参与内部判定，不增加展示槽位。
    """
    by_name = {}
    for record in records:
        by_name.setdefault(record["name"], record)

    groups = {
        "q": ("q",),
        "descale_q": ("descale_q",),
        "qr": ("qr",),
        "cache": ("cache",) if "cache" in by_name else ("kv", "kr", "cache_descale"),
    }

    slots = []
    for name in _DISPLAY_SLOTS:
        present = [by_name[src] for src in groups[name] if src in by_name]
        values = [v for item in present if (v := _record_precision(item)) is not None]
        passed = bool(present) and all(bool(item.get("pass")) for item in present)
        detail = None
        if present and not passed:
            failed = [item["name"] for item in present if not item.get("pass")]
            if not failed:
                detail = f"{name} acceptance rejected"
            elif failed == [name]:
                detail = f"{name} not accepted"
            else:
                detail = f"{name}: " + ", ".join(failed)
        slots.append(
            {
                "name": name,
                # 空槽位或已通过结构检查的槽位显示 100%，使其与 Golden 形状逐项对应。
                "precision": min(values) if values else (100.0 if passed else 0.0),
                "pass": passed,
                "error_info": detail,
            }
        )
    return slots


def _record_precision(record):
    """计算比较列显示的记录匹配百分比。"""
    if not isinstance(record, dict):
        return None
    value = record.get("precision")
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    value = record.get("fulfill_percent")
    if isinstance(value, (int, float)):
        return round(float(value), 4)
    elements = record.get("elements")
    failed = record.get("failed_elements")
    if isinstance(elements, int) and isinstance(failed, int) and elements > 0:
        return round(100.0 * (elements - failed) / elements, 4)
    if "passed" in record:
        return 100.0 if record["passed"] else 0.0
    return None


_FLAT_PASS = [
    {"name": name, "pass": True, "precision": 100.0, "error_info": None}
    for name in ("q", "descale_q", "qr", "cache")
]

_LOGGED = False


def _reference_context(context, *, snapshot_cache=True):
    if context is None:
        raise ValueError("missing TTK compare_context; precision is unverified")
    ref = _load_sibling("pytest_reference")
    tensors = list(getattr(context, "input_tensors", None) or [])
    if len(tensors) < 9:
        raise ValueError("incomplete TTK comparison inputs")
    args = [_as_torch(t) for t in tensors]
    args += [None] * (len(_INPUT_NAMES) - len(args))
    if snapshot_cache:
        args[7] = _cache_snapshot(args[7])
    raw = dict(getattr(context, "attributes", None) or {})
    import mla_prolog_v4_ttk_ops as adapter

    fields = dict(getattr(context, "csv_fields", None) or {})
    weight_format = adapter._resolve_weight_format(
        (args[1], args[2], args[3]),
        fields.get("tensor_formats"),
        raw.get("weight_format"),
    )
    args[1:4] = _load_sibling("golden").reference_weights(args[1:4], weight_format)
    attrs = {k: raw[k] for k in _REFERENCE_ATTRS if k in raw}
    return ref, args, attrs


def _unchanged_cache(ref, before, after, index, mode):
    old = (
        ref.cache_to_logical(before, mode)
        .contiguous()
        .view(torch.uint8)
        .reshape(before.shape[0] * before.shape[1], -1)
    )
    new = (
        ref.cache_to_logical(after, mode)
        .contiguous()
        .view(torch.uint8)
        .reshape(before.shape[0] * before.shape[1], -1)
    )
    untouched = torch.ones(old.shape[0], dtype=torch.bool)
    untouched[index[index >= 0]] = False
    if not torch.equal(old[untouched], new[untouched]):
        raise ValueError("Untouched Cache bytes changed")


def _query_math_reference(ref, context, mode):
    from mla_prolog_v4_ttk_ops import _resolve_weight_format

    inputs = {
        name: _as_torch(value)
        for name, value in zip(_INPUT_NAMES, context.input_tensors)
        if name not in ("kv_cache", "cache_index")
    }
    weights = tuple(inputs[name] for name in ("wqa", "wqb", "wkva"))
    attrs = context.attributes
    layout = _resolve_weight_format(
        weights, context.csv_fields.get("tensor_formats"), attrs.get("weight_format")
    )
    inputs["wqa"], inputs["wqb"], inputs["wkva"] = _load_sibling(
        "golden"
    ).reference_weights(weights, layout)
    # The CPU reference requires a Cache argument. Disable all writes to its scratch buffer.
    inputs["kv_cache"] = torch.empty(
        (1, 16, 1, inputs["wkva"].shape[0]), dtype=torch.float32, device="cpu"
    )
    inputs["cache_index"] = torch.full(
        (inputs["x"].shape[0],), -1, dtype=torch.int64, device="cpu"
    )
    return ref.load_math_reference(ref.golden).mla_prolog(
        **inputs,
        qkv_quant_mode=mode,
        norm_eps=attrs.get("norm_eps", 1e-5),
        qr_scale=attrs.get("qr_scale", 1.0),
        rope_mode=_mode_attr("rope_mode", attrs.get("rope_mode", 1)),
        return_qr=attrs.get("return_qr", False),
    )


def _cache_byte_rows(cache, nz):
    pages, block_size, _, width = cache.shape
    row_bytes = width * cache.element_size()
    raw = cache.view(torch.uint8)
    if nz:
        return raw.reshape(pages, row_bytes // 32, block_size, 32).transpose(1, 2)
    return raw.reshape(pages, block_size, 1, row_bytes)


def _cache_fallback(
    ref, context, mode, device, expected, actual_rows, golden_rows, high_references
):
    _, args, attrs = _reference_context(context, snapshot_cache=False)
    inputs = dict(zip(_INPUT_NAMES, args))
    source_index = inputs["cache_index"]
    valid = source_index >= 0
    count, width = actual_rows.shape
    # Work on the logical rows that were written. The high precision reference
    # needs a Cache, so use an independent compact PA_BSND Cache.
    compact_index = torch.full_like(source_index, -1)
    compact_index[valid] = torch.arange(count, dtype=compact_index.dtype)
    inputs["cache_index"] = compact_index
    block_size = 16
    shape = ((count + block_size - 1) // block_size, block_size, 1, width)
    after = torch.empty(shape, dtype=actual_rows.dtype)
    inputs["kv_cache"] = torch.empty_like(after)
    for cache, rows in ((after, actual_rows), (inputs["kv_cache"], golden_rows)):
        raw = rows.view(torch.uint8)
        cache.view(torch.uint8).reshape(-1, raw.shape[-1])[:count].copy_(raw)
    attrs = (
        dict(
            norm_eps=1e-5,
            qr_scale=1.0,
            kvr_scale=1.0,
            rope_mode=1,
            return_qr=False,
        )
        | attrs
    )
    attrs["qkv_quant_mode"] = mode
    attrs["cache_mode"] = ref.CacheMode.PA_BSND
    attrs["rope_mode"] = _mode_attr("rope_mode", attrs["rope_mode"])
    fallback, triples = ref.fallback_segments(
        ref.golden, inputs, attrs, device, after, expected, None
    )
    if high_references is not None:
        if mode == 1:
            high_references[3] = torch.cat((triples["kv"][2], triples["kr"][2]), dim=-1)
            high_references[5] = triples["cache_descale"][2]
        else:
            high_references[3] = triples["cache"][2]
        high_references[4] = source_index[valid]
    return fallback


def _cache_precision(
    ref, context, mode, cache, cache_ref, device, expected, compare_q, high_references
):
    before, index = (_as_torch(value) for value in context.input_tensors[7:9])
    after, golden = _as_torch(cache), _as_torch(cache_ref)
    if (
        after is None
        or golden is None
        or after.shape != golden.shape
        or after.dtype != golden.dtype
        or after.shape != before.shape
        or after.dtype != before.dtype
    ):
        raise ValueError(
            "kv_cache result is missing or its shape/dtype differs from Golden or input"
        )

    nz = _mode_attr("cache_mode", context.attributes.get("cache_mode", 0)) == 1
    old_bytes, actual_bytes, golden_bytes = (
        _cache_byte_rows(value, nz) for value in (before, after, golden)
    )
    pages, block_size = after.shape[:2]
    hits = index[index >= 0]
    page, row = hits // block_size, hits % block_size
    if bool((page >= pages).any()):
        raise ValueError("cache_index exceeds kv_cache capacity")
    untouched = torch.ones((pages, block_size), dtype=torch.bool)
    untouched[page, row] = False
    pages_per_batch = max(1, 1024 // block_size)
    for start in range(0, pages, pages_per_batch):
        batch = slice(start, start + pages_per_batch)
        changed = (old_bytes[batch] != actual_bytes[batch]).any(dim=(-1, -2))
        if bool((untouched[batch] & changed).any()):
            return {
                "name": "kv_cache",
                "precision": 0.0,
                "pass": False,
                "error_info": "kv_cache bytes changed outside cache_index",
            }

    row_bytes = after.shape[-1] * after.element_size()
    actual_rows, golden_rows = (
        raw[page, row].reshape(-1, row_bytes).view(after.dtype)
        for raw in (actual_bytes, golden_bytes)
    )
    if mode == 1:
        kv_end, kr_end = 512, row_bytes - 16
        actual_raw = actual_rows.view(torch.uint8)
        golden_raw = golden_rows.view(torch.uint8)
        direct = {
            "kv": ref.e4m3fn(
                actual_raw[:, :kv_end].contiguous().view(torch.float8_e4m3fn),
                golden_raw[:, :kv_end].contiguous().view(torch.float8_e4m3fn),
            ),
            "kr": ref.mixed(
                actual_raw[:, kv_end:kr_end].contiguous().view(torch.bfloat16),
                golden_raw[:, kv_end:kr_end].contiguous().view(torch.bfloat16),
            ),
            "cache_descale": ref.mixed(
                actual_raw[:, kr_end:].contiguous().view(torch.float32),
                golden_raw[:, kr_end:].contiguous().view(torch.float32),
                scale=True,
            ),
        }
    else:
        direct = {"cache": compare_q(actual_rows, golden_rows)}

    passed = all(metric["passed"] for metric in direct.values())
    if not passed:
        fallback = _cache_fallback(
            ref,
            context,
            mode,
            device,
            expected,
            actual_rows,
            golden_rows,
            high_references,
        )
        passed = all(
            ref.acceptance_status(
                metric["status"], fallback["segments"][name]["status"]
            )
            == "PASS"
            for name, metric in direct.items()
        )
        if not passed and mode != 1:
            passed = all(
                ref.acceptance_status(
                    compare_q(actual_rows[..., section], golden_rows[..., section])[
                        "status"
                    ],
                    fallback["diagnostics"][name]["status"],
                )
                == "PASS"
                for name, section in (("kv", slice(0, 512)), ("kr", slice(512, None)))
            )
    return {
        "name": "kv_cache",
        "precision": min(_record_precision(metric) for metric in direct.values()),
        "pass": passed,
        "error_info": None
        if passed
        else "kv_cache write precision not accepted by MLA",
    }


def mla_prolog_v2_compare(
    q,
    descale_q,
    qr,
    cache,
    q_ref,
    descale_q_ref,
    qr_ref,
    cache_ref,
    *,
    compare_context,
):
    """Compare the public outputs and the updated Cache against Golden."""
    ref = _load_sibling("pytest_reference")
    mode = _mode_attr(
        "qkv_quant_mode", compare_context.attributes.get("qkv_quant_mode", 0)
    )
    device = tuple(_as_torch(value) for value in (q, descale_q, qr))
    expected = tuple(_as_torch(value) for value in (q_ref, descale_q_ref, qr_ref))
    for actual, golden in zip(device, expected):
        if actual.shape != golden.shape or actual.dtype != golden.dtype:
            raise ValueError("output shape/dtype differs from pytest Golden")

    def compare_q(actual, golden):
        if mode < 2:
            return ref.mixed(actual, golden)
        if mode == 2:
            return ref.e4m3fn(actual, golden)
        return ref.hif8(
            ref.decode_hif8(actual.contiguous()), ref.decode_hif8(golden.contiguous())
        )

    direct = (
        compare_q(device[0], expected[0]),
        ref.mixed(device[1], expected[1], scale=True),
        ref.mixed(device[2], expected[2]),
    )
    high = None
    dump_high_golden = _load_sibling("transport").high_golden_dumper(compare_context)
    # q, descale_q, qr, Cache rows, their source indices, grouped Cache descale.
    high_references = [None] * 6 if dump_high_golden is not None else None
    records = []
    choices = {}
    for index, (name, metric) in enumerate(zip(_DISPLAY_SLOTS[:3], direct)):
        accepted_by = "TWO_WAY"
        if not metric["passed"]:
            if high is None:
                high = _query_math_reference(ref, compare_context, mode)
            if high_references is not None:
                high_references[index] = high[index]
            actual, golden, dtype = device[index], expected[index], device[index].dtype
            if index == 0 and mode >= 2:
                convert = ref.decode_hif8 if mode == 3 else torch.Tensor.float
                actual = convert(actual.contiguous()) * device[1]
                golden = convert(golden.contiguous()) * expected[1]
                dtype = torch.float32
            triple = ref.three_way(actual, golden, high[index], dtype)
            accepted_by = (
                "THREE_WAY" if triple["status"] in ("Pass", "warning") else "FAIL"
            )
            if (
                index == 0
                and accepted_by == "FAIL"
                and all(
                    ref.acceptance_status(
                        compare_q(device[0][..., segment], expected[0][..., segment])[
                            "status"
                        ],
                        ref.three_way(
                            actual[..., segment],
                            golden[..., segment],
                            high[0][..., segment],
                            dtype,
                        )["status"],
                    )
                    == "PASS"
                    for segment in (slice(0, 512), slice(512, None))
                )
            ):
                accepted_by = "SPLIT_FALLBACK"
        choices[name] = accepted_by
        records.append(
            {
                "precision": 100.0
                * (1 - metric["failed_elements"] / metric["elements"])
                if metric["elements"]
                else 100.0,
                "pass": accepted_by != "FAIL",
                "error_info": f"{name} not accepted by MLA"
                if accepted_by == "FAIL"
                else None,
            }
        )
    logging.info("MLA query precision acceptance: %s", choices)
    cache_record = _cache_precision(
        ref,
        compare_context,
        mode,
        cache,
        cache_ref,
        device,
        expected,
        compare_q,
        high_references,
    )
    logging.info(
        "MLA kv_cache precision acceptance: %s, two-way matched %.4f%%",
        "PASS" if cache_record["pass"] else "FAIL",
        cache_record["precision"],
    )
    records.append(cache_record)
    if high_references is not None and any(
        value is not None for value in high_references
    ):
        dump_high_golden(high_references)
    return records


def mla_prolog_v4_compare(
    q,
    descale_q,
    qr,
    cache,
    q_ref,
    descale_q_ref,
    qr_ref,
    cache_ref,
    *,
    compare_context=None,
    **kwargs,
):
    ref, args, attrs = _reference_context(compare_context)
    attrs = (
        dict(
            norm_eps=1e-5,
            qkv_quant_mode=0,
            cache_mode="PA_BSND",
            qr_scale=1.0,
            kvr_scale=1.0,
            rope_mode=1,
            return_qr=False,
        )
        | attrs
    )
    mode = _mode_attr("qkv_quant_mode", attrs["qkv_quant_mode"])
    attrs["qkv_quant_mode"] = mode
    cache_mode = attrs["cache_mode"]
    attrs["cache_mode"] = (ref.CacheMode.PA_BSND, ref.CacheMode.PA_NZ)[
        _mode_attr("cache_mode", cache_mode)
    ]
    attrs["rope_mode"] = _mode_attr("rope_mode", attrs["rope_mode"])
    inputs = dict(zip(_INPUT_NAMES, args))
    before = inputs["kv_cache"].clone()
    call_inputs = dict(inputs, kv_cache=before.clone())
    _, captured = ref.golden_with_reference(ref.golden, call_inputs, attrs)
    device = tuple(_as_torch(t) for t in (q, descale_q, qr))
    expected = tuple(_as_torch(t) for t in (q_ref, descale_q_ref, qr_ref))
    after, expected_cache = _cache_snapshot(cache), _cache_snapshot(cache_ref)
    for a, b in zip(device, expected):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("output shape/dtype differs from pytest Golden")
    direct = ref.compare_numeric_outputs(
        ref.golden, device, expected, after, expected_cache, inputs, attrs, captured
    )
    diagnostics = ref.compare_numeric_outputs(
        ref.golden,
        device,
        expected,
        after,
        expected_cache,
        inputs,
        attrs,
        captured,
        split_diagnostics=True,
    )
    fallback = None
    if ref.precision_status(direct) == "FAIL":
        fallback_inputs = dict(inputs, kv_cache=expected_cache)
        fallback, _ = ref.fallback_segments(
            ref.golden, fallback_inputs, attrs, device, after, expected, captured
        )
    verdict = ref.accept_output_comparisons(direct, fallback, diagnostics, mode)
    _unchanged_cache(ref, before, after, inputs["cache_index"], attrs["cache_mode"])
    logging.info("数值验收结果: %s", verdict)
    records = []
    for name, decision in verdict["outputs"].items():
        metric = direct[name]
        passed = decision["accepted_by"] in ("TWO_WAY", "THREE_WAY", "SPLIT_FALLBACK")
        precision = (
            100.0 * (1 - metric.get("failed_elements", 0) / metric["elements"])
            if metric.get("elements")
            else 100.0
        )
        records.append(
            dict(
                name=name,
                pass_=passed,
                precision=precision,
                error_info=None if passed else str(decision),
            )
        )
        records[-1]["pass"] = records[-1].pop("pass_")
    return _display_records(records)
