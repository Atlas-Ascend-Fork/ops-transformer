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

"""Measure steady-state Sparse Flash MLA kernel latency on the NPU."""

import csv
import math
import os
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory, mkdtemp

import pytest

if os.environ.get("SMLA_RUN_PERF_SAMPLE") != "1":
    pytest.skip(
        "Run test_perf_run.sh to enable NPU performance samples",
        allow_module_level=True,
    )

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch_npu.profiler as profiler  # noqa: E402

from sparse_flash_mla_paramset_perf import BEST_PERF_TEST_PARAMS  # noqa: E402

PYTEST_HELPERS_PATH = str(Path(__file__).resolve().parents[1] / "pytest")
if PYTEST_HELPERS_PATH not in sys.path:
    sys.path.insert(0, PYTEST_HELPERS_PATH)

import sparse_flash_mla_golden  # noqa: E402
import utils  # noqa: E402

from cann_ops_transformer.ops import sparse_flash_mla as _smla_registration  # noqa: E402, F401
from cann_ops_transformer.ops import sparse_flash_mla_metadata as _metadata_registration  # noqa: E402, F401


WARMUP_COUNT = 10
SAMPLE_COUNT = 10
L2_FLUSH_BYTES = 8_000_000_000
INPUT_SEED = 20261014
PERF_CASES = utils.generate_param_combinations(BEST_PERF_TEST_PARAMS)
# Count each multiply-add as one MAC. Query the device's core count with asys.
MACS_PER_CUBE_CYCLE = 4096
REFERENCE_CUBE_CLOCK_MHZ = 1650


@cache
def _get_ai_core_count(device_id):
    """Get the Cube core count for the NPU selected by its visible ordinal."""
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    physical_device_id = (
        device_id
        if visible_devices is None
        else int(visible_devices.split(",")[device_id])
    )
    command = ["asys", "info", "-r=status", "-d", str(physical_device_id)]
    try:
        status = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=15
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Could not run {' '.join(command)}: {error}") from error

    counts = re.findall(
        r"^\s*\|\s*AI Core Count\s*\|\s*(\d+)\s*\|", status, re.MULTILINE
    )
    if len(counts) != 1 or int(counts[0]) <= 0:
        raise RuntimeError(
            f"Expected one positive AI Core Count from {' '.join(command)}"
        )

    count = int(counts[0])
    print(f"AI Core Count for NPU {physical_device_id}: {count}", flush=True)
    return count


def _write_summary(output, rows):
    print(f"\nWriting performance summary ({len(rows)} rows)...", flush=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    report = output / f"smla_perf_summary_{timestamp}.csv"
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary) / report.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(report)

    print("Case | Status | Route | Min (us) | Mean (us) | Max (us) | Mean MFU")
    for row in rows:
        metrics = (
            f"{row[name]:{fmt}}" if row[name] is not None else "-"
            for name, fmt in (
                ("Min (us)", ".3f"),
                ("Mean (us)", ".4f"),
                ("Max (us)", ".3f"),
                ("Mean MFU", ".2%"),
            )
        )
        print(" | ".join((row["Case"], row["Status"], row["Route"] or "-", *metrics)))
    print(f"Performance summary CSV: {report}", flush=True)


@pytest.fixture(scope="module")
def performance_report(request):
    selected = [
        item
        for item in request.session.items
        if item.getparent(pytest.Module) is request.node
    ]
    total = len(selected)
    print(f"\nPerformance cases selected: {total}", flush=True)
    for index, item in enumerate(selected, start=1):
        callspec = getattr(item, "callspec", None)
        name = callspec.id if callspec is not None else item.name
        print(f"  {index}. {name}", flush=True)

    output = Path(
        os.environ.get("SMLA_PERF_SAMPLE_OUTPUT_DIR", "result/perf_sample")
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    yield output, rows, total
    _write_summary(output, rows)


def _report_row(params):
    return {
        "Case": params["testcase_name"],
        "Q / KV Layout": f"{params['layout_q']} / {params['layout_kv']}",
        "Q / Output Shape": None,
        "ORI KV Shape": None,
        "CMP KV Shape": None,
        "ORI Length": None,
        "CMP Length": None,
        "ORI TopK": params["K1"],
        "CMP TopK": params["K"],
        "Min (us)": None,
        "Mean (us)": None,
        "Max (us)": None,
        "Mean MFU": None,
        "AI Core Count": None,
        "Route": None,
        "Status": "Failed",
        "Effective Q-KV Pairs": None,
        "Testcase Name": params["testcase_name"],
    }


def _format_shape(tensor):
    if tensor is None:
        return None
    return "(" + ", ".join(str(dim) for dim in tensor.shape) + ")"


def _actual_lengths(inputs, name):
    lengths = inputs[f"seqused_{name}"]
    return lengths if lengths is not None else inputs[f"cu_seqlens_{name}"].diff()


def _count_dense_kv_pairs(inputs, side, num_heads_kv, cmp_ratio):
    q_lengths = _actual_lengths(inputs, "q")
    kv_lengths = _actual_lengths(inputs, f"{side}_kv")
    mask = inputs[f"{side}_mask_mode"]
    if mask == 0:
        return int((q_lengths.long() * kv_lengths).sum()) * num_heads_kv

    ori_lengths = _actual_lengths(inputs, "ori_kv")
    pairs = 0
    for q_length, kv_length, ori_length in zip(
        q_lengths.tolist(), kv_lengths.tolist(), ori_lengths.tolist(), strict=True
    ):
        end = torch.arange(ori_length - q_length + 1, ori_length + 1)
        if mask == 4:
            left, right = inputs["ori_win_left"], inputs["ori_win_right"]
            lower = (
                (end - left - 1).clamp(0, kv_length)
                if left >= 0
                else torch.zeros_like(end)
            )
            upper = (
                (end + right).clamp(0, kv_length)
                if right >= 0
                else torch.full_like(end, kv_length)
            )
            pairs += int((upper - lower).clamp_min(0).sum())
        else:
            assert mask == 3, f"Unsupported {side} mask for MFU: {mask}"
            ratio = cmp_ratio if side == "cmp" else 1
            pairs += int((end // ratio).clamp(0, kv_length).sum())
    return pairs * num_heads_kv


def _count_effective_pairs(input_data):
    inputs = input_data["input"]
    metadata = input_data["metadata_input"]
    pairs = 0
    for side in ("ori", "cmp"):
        if inputs[f"{side}_kv"] is None:
            continue
        indices = inputs[f"{side}_sparse_indices"]
        if indices is None:
            pairs += _count_dense_kv_pairs(
                inputs, side, metadata["num_heads_kv"], metadata["cmp_ratio"]
            )
            continue
        # The generator applies sequence masks and pads unused index slots with -1.
        valid = indices >= 0
        topk_length = metadata[f"{side}_topk_length"]
        if topk_length is not None:
            valid &= torch.arange(indices.shape[-1]) < topk_length.unsqueeze(-1)
        pairs += int(valid.sum())
    return pairs


def _generate_inputs(params):
    numpy_state = np.random.get_state()
    random_state = random.getstate()
    try:
        np.random.seed(INPUT_SEED)
        random.seed(INPUT_SEED)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(INPUT_SEED)
            case = utils.generate_case_with_default_param(params, "off")
            return sparse_flash_mla_golden.gen_data(
                case, prepare_device_storage=False, generate_golden=False
            )
    finally:
        np.random.set_state(numpy_state)
        random.setstate(random_state)


def _prepare_npu_call(input_data):
    """Move inputs to the NPU and bind the eager call before warmup."""
    metadata_input = input_data["metadata_input"]
    operator_inputs = {
        name: value.npu() if isinstance(value, torch.Tensor) else value
        for name, value in input_data["input"].items()
    }
    for name in ("ori_topk_length", "cmp_topk_length"):
        length = metadata_input[name]
        operator_inputs[name] = length.npu() if length is not None else None

    metadata = torch.ops.cann_ops_transformer.sparse_flash_mla_metadata(
        num_heads_q=metadata_input["num_heads_q"],
        num_heads_kv=metadata_input["num_heads_kv"],
        head_dim=metadata_input["head_dim"],
        cu_seqlens_q=operator_inputs["cu_seqlens_q"],
        cu_seqlens_ori_kv=operator_inputs["cu_seqlens_ori_kv"],
        cu_seqlens_cmp_kv=operator_inputs["cu_seqlens_cmp_kv"],
        seqused_q=operator_inputs["seqused_q"],
        seqused_ori_kv=operator_inputs["seqused_ori_kv"],
        seqused_cmp_kv=operator_inputs["seqused_cmp_kv"],
        cmp_residual_kv=operator_inputs["cmp_residual_kv"],
        ori_topk_length=operator_inputs["ori_topk_length"],
        cmp_topk_length=operator_inputs["cmp_topk_length"],
        batch_size=metadata_input["batch_size"],
        max_seqlen_q=metadata_input["max_seqlen_q"],
        max_seqlen_ori_kv=metadata_input["max_seqlen_ori_kv"],
        max_seqlen_cmp_kv=metadata_input["max_seqlen_cmp_kv"],
        ori_topk=metadata_input["ori_topk"],
        cmp_topk=metadata_input["cmp_topk"],
        cmp_ratio=metadata_input["cmp_ratio"],
        ori_mask_mode=operator_inputs["ori_mask_mode"],
        cmp_mask_mode=operator_inputs["cmp_mask_mode"],
        ori_win_left=operator_inputs["ori_win_left"],
        ori_win_right=operator_inputs["ori_win_right"],
        layout_q=operator_inputs["layout_q"],
        layout_kv=operator_inputs["layout_kv"],
        has_ori_kv=operator_inputs["ori_kv"] is not None,
        has_cmp_kv=operator_inputs["cmp_kv"] is not None,
    )
    return partial(
        torch.ops.cann_ops_transformer.sparse_flash_mla,
        **operator_inputs,
        metadata=metadata,
        cmp_ratio=metadata_input["cmp_ratio"],
        return_softmax_lse=input_data["params"]["return_softmax_lse"],
    )


def _kernel_route(name):
    token = name.lower()
    if "sparsen64kernel" in token:
        return "DSL"
    if "sparseflashmla" in token and "metadata" not in token:
        return "ASC"
    return None


def _read_profile(directory):
    profiles = list(directory.rglob("kernel_details.csv"))
    assert len(profiles) == 1, (
        f"Expected one kernel_details.csv in {directory}: {profiles}"
    )
    with profiles[0].open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    kernels = [row for row in rows if _kernel_route(row["Name"])]
    flush_count = sum(
        row["Name"].lower().startswith("aclnninplacezero") for row in rows
    )
    assert len(kernels) == SAMPLE_COUNT, (
        f"Expected {SAMPLE_COUNT} SMLA launches: {profiles[0]}"
    )
    assert flush_count == SAMPLE_COUNT, (
        f"Expected {SAMPLE_COUNT} L2 flushes: {profiles[0]}"
    )
    names = {row["Name"] for row in kernels}
    assert len(names) == 1, f"Expected a single SMLA kernel variant, found {names}"
    samples = [float(row["Duration(us)"]) for row in kernels]
    assert all(math.isfinite(sample) and sample > 0 for sample in samples), samples
    return kernels[0]["Name"], samples


def _profile_kernel(launch, directory, progress):
    print(
        f"{progress} Running {WARMUP_COUNT} warmup launches with an L2 flush before each launch",
        flush=True,
    )

    flush_buffer = torch.empty(L2_FLUSH_BYTES // 4, dtype=torch.int32, device="npu")

    def run_once():
        flush_buffer.zero_()
        return launch()

    for _ in range(WARMUP_COUNT):
        run_once()
    torch.npu.synchronize()

    print(f"{progress} Profiling {SAMPLE_COUNT} NPU launches", flush=True)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level0,
            aic_metrics=profiler.AiCMetrics.AiCoreNone,
            data_simplification=False,
        ),
    ) as trace:
        for _ in range(SAMPLE_COUNT - 1):
            run_once()
        result, _ = run_once()
        torch.npu.synchronize()
        print(f"{progress} Sampling complete. Exporting profiling data.", flush=True)
        trace.step()
    return result


@pytest.mark.parametrize(
    "params", PERF_CASES, ids=[case["testcase_name"] for case in PERF_CASES]
)
def test_sparse_flash_mla_perf_sample(params, performance_report):
    output, rows, total = performance_report
    row = _report_row(params)
    rows.append(row)
    progress = f"[{len(rows)}/{total}] {row['Case']}"
    device = int(os.environ.get("SMLA_PERF_DEVICE", "0"))
    print(f"\n{progress} Initializing NPU {device}", flush=True)
    torch.npu.set_device(device)
    ai_core_count = _get_ai_core_count(device)
    peak_macs_per_us = MACS_PER_CUBE_CYCLE * ai_core_count * REFERENCE_CUBE_CLOCK_MHZ
    row["AI Core Count"] = ai_core_count
    testcase = params["testcase_name"]
    run_dir = Path(mkdtemp(prefix=f"{testcase}-", dir=output))

    print(f"{progress} Generating input tensors and indices", flush=True)
    inputs = _generate_inputs(params)
    tensors = inputs["input"]
    expected_output_shape = tuple(tensors["q"].shape)
    metadata = inputs["metadata_input"]
    row.update(
        {
            "Q / Output Shape": _format_shape(tensors["q"]),
            "ORI KV Shape": _format_shape(tensors["ori_kv"]),
            "CMP KV Shape": _format_shape(tensors["cmp_kv"]),
            "ORI Length": metadata["max_seqlen_ori_kv"],
            "CMP Length": metadata["max_seqlen_cmp_kv"]
            if tensors["cmp_kv"] is not None
            else None,
            "ORI TopK": params["K1"]
            if tensors["ori_sparse_indices"] is not None
            else "Dense",
        }
    )
    effective_pairs = _count_effective_pairs(inputs)
    heads_per_kv = metadata["num_heads_q"] // metadata["num_heads_kv"]
    effective_macs = effective_pairs * heads_per_kv * metadata["head_dim"] * 2
    print(f"{progress} Moving inputs to the NPU and generating metadata", flush=True)
    launch = _prepare_npu_call(inputs)
    del tensors, inputs
    result = _profile_kernel(launch, run_dir, progress)
    assert tuple(result.shape) == expected_output_shape
    print(f"{progress} Reading kernel durations and calculating MFU", flush=True)
    kernel_name, samples = _read_profile(run_dir)
    mean_us = mean(samples)
    mean_mfu = effective_macs / (peak_macs_per_us * mean_us)
    row.update(
        {
            "Min (us)": min(samples),
            "Mean (us)": mean_us,
            "Max (us)": max(samples),
            "Mean MFU": mean_mfu,
            "Route": _kernel_route(kernel_name),
            "Status": "Passed",
            "Effective Q-KV Pairs": effective_pairs,
        }
    )
    print(f"{progress} Complete\nProfiling data: {run_dir}", flush=True)
