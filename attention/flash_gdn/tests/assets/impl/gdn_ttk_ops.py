# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unified TTK adapter ``spec.flash_gdn`` for negative, Meta, and contract suites."""

from contextlib import contextmanager
import re
from typing import List, Optional

import torch

from . import gdn_runtime as runtime
from . import inputs as inputs_mod
from . import npu_preprocess as prep_mod
from . import output_contract


@contextmanager
def mode(c):
    inference = bool(c.get("inference", True))
    no_grad = bool(c.get("no_grad", True))
    with torch.inference_mode(inference):
        with torch.no_grad() if (inference or no_grad) else torch.enable_grad():
            if torch.is_inference_mode_enabled() != inference:
                raise AssertionError("FlashGDN inference_mode state mismatch")
            yield


def call_kwargs(inputs, c, meta=None):
    f = inputs_mod.effective(c)
    kw = dict(zip(inputs_mod.INPUT_NAMES, inputs))
    kw.update(c["kwargs"])
    if not c["omit_layout"]:
        kw["layout"] = c["layout"]
    if c["initial_state_mode"] == "omit":
        kw.pop("initial_state", None)
    elif c["initial_state_mode"] == "none":
        kw["initial_state"] = None
    if not f["use_gate_in_kernel"]:
        kw["A_log"] = None
        kw["dt_bias"] = None
    elif c["dt_bias_mode"] == "none":
        kw["dt_bias"] = None
    kw["cu_seqlens"] = inputs[9] if c["has_cu"] else None
    kw["seqused"] = inputs[10] if c["has_used"] else None
    if c["omit_seqused"]:
        kw.pop("seqused", None)
    if kw.get("cu_seqlens_cpu") is None:
        kw.pop("cu_seqlens_cpu", None)
    if meta is not None:
        kw["metadata"] = meta
    return kw


def _dut_call(kw, *, forward=False):
    api = runtime.public_api()
    fn = api.flash_gdn_fwd if forward else api.flash_gdn
    return fn(**kw)


def _rejection_target(kw, c):
    if c["test"].get("length_metadata_validation"):
        return runtime.public_api().flash_gdn_metadata(
            cu_seqlens=kw.get("cu_seqlens"),
            seqused=kw.get("seqused"),
            batch_size=c["batch_size"],
            nheads_qk=c["nheads_qk"],
            nheads_v=c["nheads_v"],
            seqlens=c["seqlens"],
            headdim_qk=c["headdim_qk"],
            headdim_v=c["headdim_v"],
            enable_grad=c["enable_grad"],
            layout=c["layout"],
        )
    return _dut_call(dict(kw))


def _reject_call(func, objects, reasons, *, expected_errors=(ValueError,)):
    try:
        func()
    except (ValueError, TypeError, RuntimeError, NotImplementedError) as exc:
        message = str(exc)
        schema_error = isinstance(exc, RuntimeError) and bool(
            re.search(
                r"Expected a value of type|missing value for argument|Unknown keyword argument|Expected.*for argument.*found type",
                message,
                re.I,
            )
        )
        dispatch_error = isinstance(exc, NotImplementedError) and bool(
            re.search(
                r"Could not run .* with arguments from the 'CPU' backend",
                message,
                re.I,
            )
        )
        if (
            not isinstance(exc, expected_errors)
            and not schema_error
            and not dispatch_error
        ):
            raise
        if objects and not any(re.search(p, message, re.I) for p in objects):
            raise AssertionError(f"wrong error object: {message}") from exc
        if reasons and not any(re.search(p, message, re.I) for p in reasons):
            raise AssertionError(f"wrong rejection reason: {message}") from exc
    else:
        raise AssertionError("invalid input was accepted")


def _unchanged(before, after):
    for name, a, b in zip(inputs_mod.INPUT_NAMES, before, after):
        if a is None and b is None:
            continue
        if (a is None) != (b is None) or not torch.equal(
            a.detach().cpu().contiguous().view(torch.uint8),
            b.detach().cpu().contiguous().view(torch.uint8),
        ):
            raise AssertionError(f"input modified: {name}")


def _assert_recovered(baseline, recovered, c):
    base_packed = output_contract.pack(baseline, c)
    rec_packed = output_contract.pack(recovered, c)
    for slot, (b_val, r_val) in enumerate(zip(base_packed, rec_packed)):
        if b_val.shape != r_val.shape or not torch.equal(b_val, r_val):
            raise AssertionError(f"{c['id']} recovery mismatch at slot {slot}")


def _run_negative(inputs, c):
    md = inputs[5]
    with mode(c):
        good = _dut_call(call_kwargs(inputs, c, md))
        output_contract.check(good, inputs, c, forward=False)
    kw, objects, reasons = inputs_mod.mutate(call_kwargs(inputs, c, md), c)
    snapshot = [x.clone() if x is not None else None for x in inputs]
    md_snapshot = md.clone()
    mutation = c["test"]["mutation"]
    if mutation[0] == "missing" and mutation[2] == "omit":
        expected = (TypeError, KeyError, ValueError)
    elif mutation[0] == "requires_grad":
        expected = (NotImplementedError,)
    else:
        expected = (ValueError, TypeError)
    # Autograd guard cases must run with grad enabled and inference_mode disabled.
    case_mode = (
        dict(c, inference=False, no_grad=False) if mutation[0] == "requires_grad" else c
    )
    with mode(case_mode):
        _reject_call(
            lambda: _rejection_target(kw, c),
            objects,
            reasons,
            expected_errors=expected,
        )
    _unchanged(snapshot, inputs)
    if not torch.equal(md_snapshot, md):
        raise AssertionError("negative call changed metadata")
    with mode(c):
        recovered = _dut_call(call_kwargs(inputs, c, md))
        output_contract.check(recovered, inputs, c, forward=False)
    _assert_recovered(good, recovered, c)


def _run_length_contents(inputs, c):
    test = c["test"]
    md = inputs[5]
    with mode(c):
        good = _dut_call(call_kwargs(inputs, c, md))
        output_contract.check(good, inputs, c, forward=False)
    field = test["field"]
    index = inputs_mod.INPUT_NAMES.index(field)
    bad = list(inputs)
    ref_device = inputs[0].device
    bad[index] = torch.tensor(test["values"], dtype=torch.int32, device=ref_device)
    kw = call_kwargs(bad, c, md)
    kw[field] = bad[index]
    forbidden = (c["layout"] == "TND" and field == "seqused") or (
        c["layout"] != "TND" and field == "cu_seqlens"
    )
    message = "must be None" if forbidden else test["message"]
    cu = bad[9] if (c["has_cu"] or field == "cu_seqlens") else None
    used = bad[10] if (c["has_used"] or field == "seqused") else None
    with mode(c):
        for call in (
            lambda: runtime.public_api().flash_gdn_metadata(
                cu_seqlens=cu,
                seqused=used,
                batch_size=c["batch_size"],
                nheads_qk=c["nheads_qk"],
                nheads_v=c["nheads_v"],
                seqlens=c["seqlens"],
                headdim_qk=c["headdim_qk"],
                headdim_v=c["headdim_v"],
                enable_grad=c["enable_grad"],
                layout=c["layout"],
            ),
            lambda: _dut_call(dict(kw)),
        ):
            try:
                call()
            except ValueError as exc:
                if message not in str(exc):
                    raise AssertionError(f"unexpected rejection: {exc}") from exc
            else:
                raise AssertionError(f"accepted invalid {field}")
    with mode(c):
        recovered = _dut_call(call_kwargs(inputs, c, md))
        output_contract.check(recovered, inputs, c, forward=False)
    _assert_recovered(good, recovered, c)


def _run_meta(inputs, c):
    tensors = [
        torch.empty_like(x, device="meta") if x is not None else None for x in inputs
    ]
    if tensors[5] is None:
        tensors[5] = torch.empty(
            (inputs_mod.metadata_capacity(c),), dtype=torch.int32, device="meta"
        )
    kw = call_kwargs(tensors, c, tensors[5])
    if c["suite"] == "meta_negative":
        kw, objects, reasons = inputs_mod.mutate(kw, c)
        mutation = c["test"]["mutation"]
        expected = (
            (NotImplementedError,)
            if mutation[0] == "requires_grad"
            else (ValueError, TypeError)
        )
        case_mode = (
            dict(c, inference=False, no_grad=False)
            if mutation[0] == "requires_grad"
            else c
        )
        with mode(case_mode):
            _reject_call(
                lambda: _rejection_target(kw, c),
                objects,
                reasons,
                expected_errors=expected,
            )
        with mode(c):
            rec = _dut_call(call_kwargs(tensors, c, tensors[5]))
            output_contract.check(rec, tensors, c, meta=True, forward=False)
    else:
        with mode(c):
            out = _dut_call(kw)
            output_contract.check(out, tensors, c, meta=True, forward=False)


def _run_accuracy(inputs, c):
    md = inputs[5]
    with mode(c):
        out = _dut_call(call_kwargs(inputs, c, md), forward=False)
        output_contract.check(out, inputs, c, forward=False)
        fwd = _dut_call(call_kwargs(inputs, c, md), forward=True)
        output_contract.check(fwd, inputs, c, forward=True)
    pub_packed = output_contract.pack(out, c)
    fwd_packed = output_contract.pack(fwd[:3], c)
    for slot, (a, b) in enumerate(zip(pub_packed, fwd_packed)):
        if not torch.equal(a, b):
            raise AssertionError(
                f"{c['id']} flash_gdn vs flash_gdn_fwd mismatch at slot {slot}"
            )
    return pub_packed


def flash_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    metadata: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[List[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    *,
    scale: Optional[float] = None,
    output_final_state: bool = False,
    return_intermediate_states: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = True,
    layout: str = "TND",
    # Test attributes below are consumed here, never forwarded to the DUT.
    inference: bool = True,
    enable_grad: Optional[bool] = None,
    no_grad: Optional[bool] = None,
    valid_lengths: Optional[List[int]] = None,
    initial_state_mode: str = "none",
    dt_bias_mode: str = "none",
    cu_seqlens_value: Optional[List[int]] = None,
    seqused_value: Optional[List[int]] = None,
    seed: int = 101,
    distribution: float = 1.0,
    omitted_attributes: str = "",
    test_config: str = "{}",
    testcase_name: str = "",
):
    cu_seqlens_cpu, seqused = inputs_mod.normalize_length_args(cu_seqlens_cpu, seqused)
    attributes = locals()
    inputs = [
        q,
        k,
        v,
        g,
        beta,
        metadata,
        initial_state,
        A_log,
        dt_bias,
        cu_seqlens,
        seqused,
    ]
    c = inputs_mod.configuration(inputs, attributes)
    if inputs[5] is None and c["suite"] not in ("meta", "meta_negative"):
        with mode(c):
            inputs[5] = prep_mod._produce_for_config(inputs, c).to(device=q.device)

    if c["suite"] == "accuracy":
        if q.device.type == "cpu":
            raise RuntimeError(
                "NPU DUT execution required; CPU is for input/golden preparation only"
            )
        return _run_accuracy(inputs, c)
    if c["suite"] == "negative":
        _run_negative(inputs, c)
    elif c["suite"] == "length_contents":
        _run_length_contents(inputs, c)
    elif c["suite"] in ("meta", "meta_negative"):
        _run_meta(inputs, c)
    else:
        raise ValueError(f"unknown test kind: {c['suite']}")
    return [torch.ones(1, dtype=torch.bool, device=q.device)]
