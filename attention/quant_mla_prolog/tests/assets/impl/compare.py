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

import numpy as np

import torch

_INPUT_NAMES = [
    "x",
    "wqa",
    "wqb",
    "wkva",
    "wkb",
    "descale_x",
    "descale_wqa",
    "descale_wqb",
    "descale_wkva",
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
    "w_qr_quant_mode",
    "qkv_quant_mode",
    "cache_mode",
    "qr_scale",
    "kvr_scale",
    "rope_mode",
    "return_qr",
)

_MODE_NAMES = {
    "w_qr_quant_mode": {"MXFP8": 1, "HIF8": 2},
    "qkv_quant_mode": {
        "NO_QUANT": 0,
        "KV_FP8_PER_TOKEN_GROUP": 1,
        "Q_KV_FP8": 2,
        "Q_KV_HIF8": 3,
    },
    "cache_mode": {"PA_BSND": 0, "PA_NZ": 1},
    "rope_mode": {"NONE": 0, "INTERLEAVE_HALF": 1, "HALF": 2},
}

TOLERANCE = {
    "bfloat16": {"standard": "stat_rel_err"},
    "float32": {"standard": "stat_rel_err"},
    "float8_e4m3fn": {"standard": "stat_rel_err"},
    "float8_e5m2": {"standard": "stat_rel_err"},
}


def _load_sibling(stem):
    name = f"quant_mla_prolog_ttk_assets_impl_{stem}"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{stem}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _as_torch(value):
    """将 TTK 的 NumPy 输出及 BF16、FP8、E8M0、uint8 载体适配为 Torch 张量。"""
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu()
        return value.view(torch.uint8) if "float4_e1m2" in str(value.dtype) else value
    return _load_sibling("transport").to_torch(np.ascontiguousarray(value))


def _mode_int(value, names):
    import quant_mla_ttk_ops as adapter

    mappings = _MODE_NAMES
    name = next(key for key, mapping in mappings.items() if mapping is names)
    return adapter._mode_int(name, value)


def _segment_precision(m):
    """返回单个分段的元素匹配百分比。

    优先使用比较器提供的匹配率，其次使用元素计数。合成验收记录按判定结果显示。
    """
    elements = m.get("elements")
    ratio = m.get("matched_ratio")
    if not isinstance(ratio, (int, float)):
        failed = m.get("failed_elements")
        if isinstance(elements, int) and elements > 0 and isinstance(failed, int):
            ratio = (elements - failed) / elements
    if isinstance(ratio, (int, float)) and elements:
        # 显示四位小数，避免 0.9999984 的匹配率在 method10 失败时被显示为 100.00%。

        return round(float(ratio) * 100.0, 4)
    return 100.0 if m.get("passed", True) else 0.0


def _records(metrics):
    """将数值指标映射为 TTK 比较记录。

    MXFP8 验收路线可将失败分段的 gating 设为 False，保留原始 passed 和指标用于日志。
    整体结论由三方验收记录给出；TTK 必须遵循 gating，不能只使用 passed。
    """
    out = []
    for m in metrics:
        passed = bool(m.get("passed", True))
        gating = bool(m.get("gating", True))
        ok = passed or not gating
        out.append(
            {
                "name": m.get("name", "segment"),
                "pass": ok,
                "precision": _segment_precision(m),
                "error_info": None
                if ok
                else (
                    f"{m.get('name')}: {m.get('failed_elements')} failed / "
                    f"{m.get('elements')} elements, method={m.get('method')}"
                ),
                "metrics": m,
            }
        )
    return out


_TWO_WAY_ALIAS = {
    "Q NoPE/KV": "Q NoPE",
    "Q RoPE/KR": "Q RoPE",
    "Cache NoPE/KV": "Cache NoPE",
    "Cache RoPE/KR": "Cache RoPE",
    "descale_qr E8M0": "descale_qr",
}

_DISPLAY_SLOTS = ("q", "descale_q", "qr", "descale_qr", "kv_cache")


def _display_records(records, w_qr_quant_mode, qkv_quant_mode, return_qr):
    """将输出和原地更新的 Cache 的分段记录汇总到测试结果。"""
    by_name = {}
    for record in records:
        by_name.setdefault(record["name"], record)

    def _num(name):
        record = by_name.get(name)
        value = record.get("precision") if record else None
        return value if isinstance(value, (int, float)) else None

    def _slot(name, sources, acceptance, checks=()):
        values = [(src, _num(src)) for src in sources if _num(src) is not None]
        decision = by_name.get(acceptance)
        if decision is not None:
            passed = bool(decision["pass"])
        else:
            passed = all(by_name[src]["pass"] for src, _ in values)
        failed_checks = [
            check for check in checks if check in by_name and not by_name[check]["pass"]
        ]
        passed = passed and not failed_checks
        # 空槽位或已通过结构检查的槽位显示 100%，保持与 Golden 形状逐项对应。

        precision = min(value for _, value in values) if values else 100.0
        detail = None
        if not passed:
            failed = failed_checks + [
                src for src, value in values if not by_name[src]["pass"]
            ]
            detail = f"{name}: " + (
                ", ".join(failed) if failed else "acceptance rejected"
            )
        return {
            "name": name,
            "precision": precision,
            "pass": passed,
            "error_info": detail,
        }

    scale_name = "descale_qr E8M0" if w_qr_quant_mode == 1 else "descale_qr"
    required = ["Q"]
    if qkv_quant_mode in (2, 3):
        required.append("descale_q")
    if return_qr:
        required.append("QR")
    if w_qr_quant_mode == 1 or return_qr:
        required.append(scale_name)
    for name in required:
        if name not in by_name or name + " acceptance" not in by_name:
            raise ValueError(f"missing {name} comparison/acceptance records")
    display = [
        _slot("q", ("Q",), "Q acceptance"),
        _slot("descale_q", ("descale_q",), "descale_q acceptance"),
        _slot("qr", ("QR",), "QR acceptance"),
        (
            _slot("descale_qr", ("descale_qr E8M0",), "descale_qr E8M0 acceptance")
            if w_qr_quant_mode == 1
            else _slot("descale_qr", ("descale_qr",), "descale_qr acceptance")
            if return_qr
            else {
                "name": "descale_qr",
                "precision": 100.0,
                "pass": True,
                "error_info": None,
            }
        ),
    ]
    if "Cache acceptance" not in by_name or "Cache untouched" not in by_name:
        raise ValueError("missing kv_cache comparison/acceptance records")
    if "Cache descale" in by_name and "Cache descale acceptance" not in by_name:
        raise ValueError("missing kv_cache descale acceptance record")
    display.append(
        _slot(
            "kv_cache",
            ("Cache", "Cache KV", "Cache KR", "Cache descale", "Cache untouched"),
            "Cache acceptance",
            ("Cache descale acceptance", "Cache untouched"),
        )
    )
    return display


_LOGGED = False


def _reference_context(context):
    if context is None:
        raise ValueError("missing TTK compare_context; precision is unverified")
    ref = _load_sibling("reference")
    tensors = list(getattr(context, "input_tensors", None) or [])
    if len(tensors) < 13:
        raise ValueError("incomplete TTK comparison inputs")
    args = [None if i == 11 else _as_torch(t) for i, t in enumerate(tensors)]
    args += [None] * (len(_INPUT_NAMES) - len(args))
    raw = dict(getattr(context, "attributes", None) or {})
    attrs = {k: raw[k] for k in _REFERENCE_ATTRS if k in raw}
    return ref, args, attrs


def _cache_for_comparison(actual, expected, index, mode, *, initial=None):
    """Check unwritten bytes and gather written rows in token order for MLA comparison."""
    if actual is None or expected is None:
        raise ValueError("missing kv_cache readback or Golden")
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("kv_cache shape/dtype differs from pytest Golden")
    pages, block_size, _, width = actual.shape
    row_bytes = width * actual.element_size()

    def _bytes_by_slot(value):
        raw = value.contiguous().view(torch.uint8)
        if mode == 1:
            return raw.reshape(pages, row_bytes // 32, block_size, 32).transpose(1, 2)
        return raw.reshape(pages, block_size, row_bytes)

    a, b = _bytes_by_slot(actual), _bytes_by_slot(expected)
    before = b
    valid = index >= 0
    hits = index[valid]
    if initial is not None:
        if initial.shape != actual.shape or initial.dtype != actual.dtype:
            raise ValueError("initial kv_cache shape/dtype differs from readback")
        if hits.numel() and (
            int(hits.max()) >= pages * block_size
            or hits.unique().numel() != hits.numel()
        ):
            raise ValueError(
                "nonnegative cache indices must be unique and within capacity"
            )
        before = _bytes_by_slot(initial)
    page, row = hits // block_size, hits % block_size
    untouched = torch.ones((pages, block_size), dtype=torch.bool)
    untouched[page, row] = False
    failed = 0
    # Bound temporary copies when a large cache contains mostly unwritten pages.
    pages_per_chunk = max(1, (8 << 20) // (block_size * row_bytes))
    for start in range(0, pages, pages_per_chunk):
        stop = start + pages_per_chunk
        mask = untouched[start:stop]
        failed += int(
            torch.count_nonzero(a[start:stop][mask] != before[start:stop][mask])
        )
    untouched_check = dict(
        name="Cache untouched",
        elements=(pages * block_size - hits.numel()) * row_bytes,
        failed_elements=failed,
        passed=failed == 0,
        method="byte_equal",
    )

    def _dense_cache(value, raw):
        if hits.numel() == 0:
            return value.new_empty((1, 1, 1, width))
        rows = raw[page, row].reshape(-1, row_bytes)
        return rows.view(value.dtype).reshape(1, hits.numel(), 1, width)

    dense_index = torch.where(valid, valid.cumsum(0) - 1, index)
    return (
        _dense_cache(actual, a),
        _dense_cache(expected, b),
        dense_index,
        untouched_check,
    )


def _native_qr_record(actual, expected):
    from quant_l2_views import HiF4Output
    from ttk.core_modules.common.comparison.comparison import compare
    from ttk.core_modules.common.comparison.resolve import resolve_tolerance

    output, target = (np.asarray(HiF4Output(value)) for value in (actual, expected))
    dtypes = (output.dtype,)
    standards = resolve_tolerance({}, None, None, dtypes, None)
    precision, log, passed, report = compare(
        [output], [target], dtypes, standards=standards
    )
    metrics = report.get(0) or {}
    if metrics.get("standard") != "requant" or passed is None:
        raise ValueError("TTK did not apply HiFloat8 requant to QR")
    if not passed:
        logging.error("HiF4 QR requant comparison:\n%s", log)
    return {
        "name": _DISPLAY_SLOTS[2],
        "precision": precision,
        "pass": passed,
        "error_info": None if passed else metrics.get("reason") or "TTK requant failed",
        "metrics": {**metrics, "comparison_standard": "requant", "output_slot": 2},
    }


def _native_l2_record(slot, part):
    from ml_dtypes import bfloat16
    from ttk.core_modules.common.comparison.comparison import compare
    from ttk.core_modules.common.comparison.resolve import resolve_tolerance

    dtype = np.dtype(bfloat16 if part["dtype"] == "bf16" else np.float32)
    standards = resolve_tolerance(
        {dtype.name: {"standard": "cross_check", "level": "L2"}},
        None,
        None,
        (dtype,),
        None,
    )
    actual, high, ordinary = (part[key] for key in ("npu", "cpu_gold", "cpu"))
    if actual is None or any(
        t is None or t.shape != actual.shape for t in (high, ordinary)
    ):
        raise ValueError(
            f"missing or mismatched L2 references for {_DISPLAY_SLOTS[slot]}"
        )
    precision, log, passed, report = compare(
        [actual.float().numpy()],
        [high.float().numpy()],
        (dtype,),
        standards=standards,
        third_parties=[ordinary.float().numpy()],
    )
    metrics = report.get(0) or {}
    if (
        metrics.get("standard") != "cross_check"
        or metrics.get("level") != "L2"
        or passed is None
    ):
        raise ValueError(f"TTK did not apply cross_check L2 to {_DISPLAY_SLOTS[slot]}")
    if not passed:
        logging.error(
            "HiF4 slot %d (%s) L2 comparison:\n%s", slot, _DISPLAY_SLOTS[slot], log
        )
    return {
        "name": _DISPLAY_SLOTS[slot],
        "precision": precision,
        "pass": passed,
        "error_info": None
        if passed
        else metrics.get("reason") or "TTK cross_check L2 failed",
        "metrics": {
            **metrics,
            "comparison_standard": "cross_check",
            "output_slot": slot,
        },
    }


def _compare_hif4(
    ref,
    actual,
    expected,
    cache,
    cache_ref,
    args,
    attrs,
    untouched,
    *,
    observe_high=None,
):
    tokens = args[0].shape[0]
    include_qr = attrs["return_qr"] and tokens > 0
    qr_shapes = ()
    if include_qr:
        rank = args[9].numel()
        qr_shapes = ((tokens, rank // 2), (tokens, rank // ref.HIF4_GROUP))
    for slot in (2, 3):
        name = _DISPLAY_SLOTS[slot]
        for outputs, source in ((actual, "NPU"), (expected, "CPU golden")):
            tensor = outputs[slot]
            if include_qr:
                shape = qr_shapes[slot - 2]
                if tensor.shape != shape or not tensor.numel():
                    raise ValueError(
                        f"invalid {source} {name} shape {tuple(tensor.shape)}, expected nonempty {shape}"
                    )
            elif tensor.numel():
                raise ValueError(f"unexpected nonempty {source} {name}")

    parts = {
        part["name"]: part
        for part in ref.aligned_reference_parts(
            actual,
            expected,
            cache,
            cache_ref,
            args,
            attrs,
            observe_high=observe_high,
            include_qr=include_qr,
        )
    }
    display = [
        {"name": name, "precision": "SUPPRESSED", "pass": True, "error_info": None}
        for name in _DISPLAY_SLOTS
    ]
    for slot, name, required in (
        (0, "Q", tokens > 0),
        (1, "descale_q", attrs["qkv_quant_mode"] == 2 and tokens > 0),
        (4, "Cache", args[12].ge(0).any().item()),
    ):
        if required:
            if name not in parts or not parts[name]["npu"].numel():
                raise ValueError(f"missing nonempty {name} for TTK cross_check L2")
            display[slot] = _native_l2_record(slot, parts[name])
        elif name in parts and parts[name]["npu"].numel():
            raise ValueError(f"unexpected nonempty {name}")

    if include_qr:
        qr = parts["QR"]
        display[2] = _native_qr_record(actual[2], expected[2])
        display[3] = _native_l2_record(
            3,
            {
                **qr,
                "npu": qr["npu"].to(torch.bfloat16),
                "cpu": qr["cpu"].to(torch.bfloat16),
                "dtype": "bf16",
            },
        )

    if not untouched["passed"]:
        display[4]["pass"] = False
        reason = display[4]["error_info"]
        guard = f"Cache write boundary: {untouched['failed_elements']} unwritten bytes changed"
        display[4]["error_info"] = f"{reason}. {guard}" if reason else guard
    logging.info(
        "HiF4 precision slots: %s",
        [(x["name"], x["precision"], x["pass"]) for x in display],
    )
    return display


def quant_mla_prolog_compare(
    q,
    descale_q,
    qr,
    descale_qr,
    kv_cache,
    q_ref,
    descale_q_ref,
    qr_ref,
    descale_qr_ref,
    kv_cache_ref,
    *,
    compare_context,
):
    """Compare Torch outputs and the updated Cache against their Golden values."""
    ref, args, attrs = _reference_context(compare_context)
    attrs = (
        dict(
            norm_eps=1e-5,
            w_qr_quant_mode=1,
            qkv_quant_mode=0,
            cache_mode=0,
            qr_scale=1.0,
            kvr_scale=1.0,
            rope_mode=1,
            return_qr=False,
        )
        | attrs
    )
    for name, names in _MODE_NAMES.items():
        attrs[name] = _mode_int(attrs[name], names)
    raw = dict(getattr(compare_context, "attributes", None) or {})
    import quant_mla_ttk_ops as adapter

    fields = dict(getattr(compare_context, "csv_fields", None) or {})
    weight_format = adapter._resolve_weight_format(
        (args[1], args[2], args[3]),
        fields.get("tensor_formats"),
        raw.get("weight_format"),
    )
    args[1:4] = _load_sibling("golden").reference_weights(
        args[1:4], weight_format, attrs["w_qr_quant_mode"]
    )
    for i in (6, 7, 8):
        args[i] = _load_sibling("golden").descale_logical(
            args[i], weight_format, args[i - 5].shape[0]
        )
    actual = tuple(_as_torch(t) for t in (q, descale_q, qr, descale_qr))
    expected = tuple(
        _as_torch(t) for t in (q_ref, descale_q_ref, qr_ref, descale_qr_ref)
    )
    for a, b in zip(actual, expected):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("output shape/dtype differs from pytest Golden")
    source_index = args[12]
    hif4 = attrs["w_qr_quant_mode"] == 3
    initial_cache = _as_torch(compare_context.input_tensors[11]) if hif4 else None
    if hif4 and initial_cache is None:
        raise ValueError("missing pre-execution kv_cache snapshot")
    cache, cache_ref, index, untouched = _cache_for_comparison(
        _as_torch(kv_cache),
        _as_torch(kv_cache_ref),
        source_index,
        attrs["cache_mode"],
        initial=initial_cache,
    )
    args[11:13] = [cache, index]
    attrs["cache_mode"] = 0
    dump_high_golden = _load_sibling("transport").high_golden_dumper(compare_context)

    def observe_high(outputs, cache_descale):
        # The saved Cache contains only the logical rows written in token order.
        # Nonnegative entries in source_index map the rows to original slots.
        dump_high_golden((*outputs, source_index, cache_descale))

    if hif4:
        return _compare_hif4(
            ref,
            actual,
            expected,
            cache,
            cache_ref,
            args,
            attrs,
            untouched,
            observe_high=observe_high if dump_high_golden is not None else None,
        )

    metrics = ref.compare_for_acceptance(
        actual,
        expected,
        cache,
        cache_ref,
        args,
        attrs,
        None,
        observe_high=observe_high if dump_high_golden is not None else None,
    )
    metrics.append(untouched)
    records = _records(metrics)
    logging.info(
        "Numerical comparison results: %s",
        [
            (m.get("name"), m.get("passed"), m.get("gating", True), m.get("route"))
            for m in metrics
        ],
    )
    gating = [m for m in metrics if m.get("gating", True) and "passed" in m]
    if not gating:
        raise ValueError("pytest produced no verified acceptance records")
    display = _display_records(
        records, attrs["w_qr_quant_mode"], attrs["qkv_quant_mode"], attrs["return_qr"]
    )
    if any(not m["passed"] for m in gating) and all(r["pass"] for r in display):
        raise ValueError("unmapped pytest acceptance failure")
    cache_record = display[-1]
    logging.info(
        "MLA kv_cache precision acceptance: %s, two-way matched %.4f%%",
        "PASS" if cache_record["pass"] else "FAIL",
        cache_record["precision"],
    )
    return display
