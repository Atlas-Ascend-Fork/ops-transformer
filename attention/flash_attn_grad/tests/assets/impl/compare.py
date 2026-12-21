# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK comparison adapter with per-output evidence, including successful outputs."""

import json
import logging
import os
from pathlib import Path
import time

import numpy as np
import torch

from .fusion_compare import compare_with_metrics, current_policy
from ..case_converter.case_schema import ACLNN_INPUT_NAMES, ATTRIBUTE_MAP, INPUT_NAMES

OUTPUT_NAMES = ("dq", "dk", "dv", "dsink")
ATTR_MAP = ATTRIBUTE_MAP


def to_tensor(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu()
    array = np.array(value, copy=True, order="C")
    if str(array.dtype) == "bfloat16":
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _failure(name, reason):
    return {"pass": False, "precision": "invalid", "error_info": f"{name}: {reason}"}


def _record(context, results):
    record = {
        "time_ns": time.time_ns(),
        "pid": os.getpid(),
        "policy": current_policy(),
        "api_name": getattr(context, "api_name", None),
        "testcase_name": getattr(context, "testcase_name", None),
        "outputs": results,
    }
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    logging.getLogger(__name__).info("FAG_METRICS %s", line)
    directory = os.environ.get("FAG_TTK_METRICS_DIR") or os.environ.get(
        "FAG_METRICS_DIR"
    )
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        # Each process owns its file; no concurrent CSV or JSON writers.
        with (path / f"metrics_{os.getpid()}.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return results


def _context_reference(context):
    from .low_precision import backward

    if context is None or context.input_tensors is None:
        raise ValueError(
            "FAG comparison requires compare_context with actual saved inputs"
        )
    api = context.api_name
    if api not in (
        "torch.ops.cann_ops_transformer.flash_attn_grad",
        "aclnnInnerFlashAttnGrad",
    ):
        raise ValueError(f"unexpected FAG API: {api}")
    aclnn = api.startswith("aclnn")
    count = len(ACLNN_INPUT_NAMES) + len(OUTPUT_NAMES) if aclnn else len(INPUT_NAMES)
    if len(context.input_tensors) != count:
        raise ValueError(
            f"expected {count} tensor slots, got {len(context.input_tensors)}"
        )
    inputs = tuple(to_tensor(x) for x in context.input_tensors[: len(INPUT_NAMES)])
    attrs = context.attributes
    if attrs.get("dropoutP" if aclnn else "dropout_p", 0.0) != 0:
        raise ValueError("FAG references require dropout_p=0")
    mapping = ATTR_MAP if aclnn else {k: k for k in ATTR_MAP}
    missing = [src for src in mapping.values() if src not in attrs]
    if missing:
        raise ValueError(f"missing API attributes: {missing}")
    return backward(inputs, **{dst: attrs[src] for dst, src in mapping.items()})


def compare(*outputs, compare_context=None, reference_outputs=None, **kwargs):
    """Exactly four actual outputs followed by four FP64 goldens.

    reference_outputs is an explicit CPU unit-test injection point only.
    Only the three-way comparison gates the result. Standard accuracy is diagnostic.
    """
    if len(outputs) != 8:
        return _record(
            compare_context, [_failure("FAG", "expected 4 actual + 4 golden outputs")]
        )
    actuals, goldens = outputs[:4], outputs[4:]
    try:
        references = (
            _context_reference(compare_context)
            if reference_outputs is None
            else reference_outputs
        )
        if len(references) != 4:
            raise ValueError("expected four low-precision reference outputs")
    except (ValueError, TypeError, RuntimeError, KeyError, AttributeError) as exc:
        return _record(
            compare_context, [_failure("FAG", f"reference unavailable: {exc}")]
        )
    inputs = getattr(compare_context, "input_tensors", None)
    no_sink = inputs is not None and len(inputs) >= 11 and inputs[10] is None
    results = []
    for i, (name, actual, golden, reference) in enumerate(
        zip(OUTPUT_NAMES, actuals, goldens, references)
    ):
        if golden is None:
            if i == 3 and no_sink:
                a = to_tensor(actual)
                q = to_tensor(inputs[0])
                attrs = compare_context.attributes
                layout = attrs.get("layout_q", attrs.get("layoutQOptional"))
                heads = q.shape[2] if layout == "BSND" else q.shape[1]
                if a is None or a.shape != (heads,) or a.dtype != torch.float32:
                    results.append(
                        _failure(
                            name, "undefined dsink still requires [Nq] float32 output"
                        )
                    )
                else:
                    results.append(
                        {
                            "pass": True,
                            "precision": "SUPPRESSED",
                            "metrics": {
                                "output_name": name,
                                "reason": "sinks=None; numerical value undefined",
                            },
                        }
                    )
            else:
                results.append(_failure(name, "missing required FP64 golden"))
            continue
        a, g, r = to_tensor(actual), to_tensor(golden), to_tensor(reference)
        if a is None or r is None:
            results.append(_failure(name, "missing actual or low-precision reference"))
            continue
        if a.shape != g.shape or r.shape != a.shape:
            results.append(
                _failure(
                    name,
                    f"shape mismatch: actual={a.shape}, golden={g.shape}, reference={r.shape}",
                )
            )
            continue
        if (
            g.dtype != torch.float64
            or r.dtype != a.dtype
            or (i == 3 and a.dtype != torch.float32)
        ):
            results.append(
                _failure(
                    name, "expected FP64 golden and reference matching actual dtype"
                )
            )
            continue
        if i < 3 and inputs is not None and a.dtype != to_tensor(inputs[i]).dtype:
            results.append(
                _failure(
                    name, "gradient dtype must match the corresponding input dtype"
                )
            )
            continue
        if not a.numel():
            results.append(
                {
                    "pass": True,
                    "precision": "EMPTY",
                    "metrics": {"output_name": name, "numel": 0},
                }
            )
            continue
        try:
            statuses, metrics = compare_with_metrics(g, a, r, level=2)
            errors = [key for key, value in statuses.items() if value == "error"]
            metrics["output_name"] = name
            results.append(
                {
                    "pass": not errors,
                    "precision": statuses["satisfy_level"] if not errors else "FAIL",
                    "error_info": f"{name}: failed {', '.join(errors)}"
                    if errors
                    else None,
                    "metrics": metrics,
                }
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            results.append(_failure(name, str(exc)))
    return _record(compare_context, results)
