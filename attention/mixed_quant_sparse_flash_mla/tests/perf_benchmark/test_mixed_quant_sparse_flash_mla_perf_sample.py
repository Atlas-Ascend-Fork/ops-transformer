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

"""Profile sparse attention with FP8 ORI KV and FP4 CMP KV."""

import csv
import math
import os
import random
import re
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from decimal import Decimal
from functools import cache, partial
from importlib import import_module
from io import StringIO
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory, mkdtemp

import pytest

if os.environ.get("MQSMLA_RUN_PERF_SAMPLE") != "1":
    pytest.skip(
        "Run test_perf_run.sh to enable NPU performance samples",
        allow_module_level=True,
    )

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch_npu.profiler as profiler  # noqa: E402

from mixed_quant_sparse_flash_mla_paramset_perf import BEST_PERF_TEST_PARAMS  # noqa: E402

PYTEST_HELPERS_PATH = str(Path(__file__).resolve().parents[1] / "pytest")
if PYTEST_HELPERS_PATH not in sys.path:
    sys.path.insert(0, PYTEST_HELPERS_PATH)

import mixed_quant_sparse_flash_mla_golden  # noqa: E402
from utils import fill_none_params  # noqa: E402

WARMUP_COUNT = 10
SAMPLE_COUNT = 10
L2_FLUSH_BYTES = 8_000_000_000
INPUT_SEED = 20261014
# Count each multiply-add as one MAC. Query the device's core count with asys.
MACS_PER_CUBE_CYCLE = 4096
REFERENCE_CUBE_CLOCK_MHZ = 1650
PERF_CASES = [
    fill_none_params(dict(zip(case, values, strict=True)))
    for case in BEST_PERF_TEST_PARAMS
    for values in product(*case.values())
]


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
    report = output / f"mqsmla_perf_summary_{timestamp}.csv"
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
        item.callspec.id
        for item in request.session.items
        if item.getparent(pytest.Module) is request.node
    ]
    print(f"\nPerformance cases selected: {len(selected)}", flush=True)
    for number, name in enumerate(selected, start=1):
        print(f"  {number}. {name}", flush=True)

    output = Path(
        os.environ.get("MQSMLA_PERF_SAMPLE_OUTPUT_DIR", "result/perf_sample")
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    yield output, rows, len(selected)
    _write_summary(output, rows)


def _generate_inputs(params):
    numpy_state = np.random.get_state()
    random_state = random.getstate()
    generator_output = StringIO()
    try:
        np.random.seed(INPUT_SEED)
        random.seed(INPUT_SEED)
        with torch.random.fork_rng(devices=[]), redirect_stdout(generator_output):
            torch.default_generator.manual_seed(INPUT_SEED)
            return mixed_quant_sparse_flash_mla_golden.gen_data(
                params, generate_golden=False
            )
    except Exception:
        print(generator_output.getvalue(), end="", flush=True)
        raise
    finally:
        np.random.set_state(numpy_state)
        random.setstate(random_state)


def _prepare_npu_call(data):
    # The full-length TND query is described by cu_seqlens_q.
    operator_inputs = {
        name: value.npu() if isinstance(value, torch.Tensor) else value
        for name, value in data["op_input"].items()
        if name not in {"tile_size", "seqused_q"}
    }
    metadata_inputs = {
        name: value.npu() if isinstance(value, torch.Tensor) else value
        for name, value in data["metadata_input"].items()
        if name != "topk"
    }
    # The QuantMode 4 DSL kernel uses the mode 1 metadata scheduler.
    metadata_inputs["quant_mode"] = 1
    metadata_inputs["cmp_topk"] = data["metadata_input"]["topk"]
    ops = torch.ops.cann_ops_transformer
    metadata = ops.mixed_quant_sparse_flash_mla_metadata(**metadata_inputs)
    torch.npu.synchronize()
    return partial(
        ops.mixed_quant_sparse_flash_mla, **operator_inputs, metadata=metadata
    )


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
        for _ in range(SAMPLE_COUNT):
            result, _ = run_once()
        torch.npu.synchronize()
        print(f"{progress} Sampling complete. Exporting profiling data.", flush=True)
        trace.step()
    return result


def _read_profile(directory):
    profiles = list(directory.rglob("kernel_details.csv"))
    assert len(profiles) == 1, (
        f"Expected one kernel_details.csv in {directory}: {profiles}"
    )
    with profiles[0].open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(
            csv.DictReader(stream), key=lambda row: Decimal(row["Start Time(us)"])
        )

    stages = []
    kernels = []
    for row in rows:
        name = row["Name"].lower()
        if name.startswith("aclnninplacezero"):
            stages.append("flush")
        elif "mqsmlakernel" in name or name == "mixed_quant_sparse_flash_mla":
            stages.append("kernel")
            kernels.append(row)
    assert stages == ["flush", "kernel"] * SAMPLE_COUNT, (
        f"Expected {SAMPLE_COUNT} L2 flush/DSL launch pairs in {profiles[0]}, got {stages}"
    )
    names = {row["Name"] for row in kernels}
    assert len(names) == 1, f"Expected one MQSMLA DSL kernel variant, got {names}"
    samples = [float(row["Duration(us)"]) for row in kernels]
    assert all(math.isfinite(value) and value > 0 for value in samples), samples
    return kernels[0]["Name"], samples


@pytest.mark.parametrize(
    "params", PERF_CASES, ids=[case["Testcase_Name"] for case in PERF_CASES]
)
def test_mixed_quant_sparse_flash_mla_perf_sample(params, performance_report):
    output, rows, total = performance_report
    case = params["Testcase_Name"]
    row = {
        "Case": case,
        "Status": "Failed",
        "Route": None,
        "Quant Mode": params["quant_mode"],
        "Layout": f"{params['layout_q']} + {params['layout_kv']}",
        "B": params["B"],
        "Q Length": params["S1"],
        "Q / Output Shape": None,
        "ORI KV Shape": None,
        "CMP KV Shape": None,
        "ORI Length": None,
        "CMP Length": None,
        "ORI TopK": None,
        "CMP TopK": None,
        "ORI Page Size": None,
        "CMP Page Size": None,
        "Effective Q-KV Pairs": None,
        "Min (us)": None,
        "Mean (us)": None,
        "Max (us)": None,
        "Mean MFU": None,
        "AI Core Count": None,
        "Kernel": None,
    }
    rows.append(row)
    progress = f"[{len(rows)}/{total}] {case}"
    device = int(os.environ.get("MQSMLA_DEVICE_ID", "0"))
    print(f"\n{progress} Initializing NPU {device}", flush=True)
    import_module(os.environ.get("MQSMLA_PACKAGE") or "cann_ops_transformer")
    torch.npu.set_device(device)
    ai_core_count = _get_ai_core_count(device)
    peak_macs_per_us = MACS_PER_CUBE_CYCLE * ai_core_count * REFERENCE_CUBE_CLOCK_MHZ
    row["AI Core Count"] = ai_core_count
    torch.npu.set_deterministic_level(0)

    print(f"{progress} Generating input tensors and indices", flush=True)
    data = _generate_inputs(params)
    print("template_run_mode: ", params["template_run_mode"], flush=True)
    inputs = data["op_input"]
    pairs = 0
    for side in ("ori", "cmp"):
        if inputs[f"{side}_kv"] is None:
            continue
        label = side.upper()
        kv_shape = tuple(inputs[f"{side}_kv"].shape)
        row[f"{label} KV Shape"] = str(kv_shape)
        row[f"{label} Length"] = int(inputs[f"seqused_{side}_kv"][0])
        row[f"{label} TopK"] = inputs[f"{side}_sparse_indices"].shape[-1]
        row[f"{label} Page Size"] = kv_shape[1]
        pairs += int(inputs[f"{side}_topk_length"].sum())

    expected_output_shape = tuple(inputs["q"].shape)
    row["Q / Output Shape"] = str(expected_output_shape)
    row["Effective Q-KV Pairs"] = pairs
    print(f"{progress} Moving inputs to the NPU and generating metadata", flush=True)
    launch = _prepare_npu_call(data)
    del inputs, data

    directory = Path(mkdtemp(prefix=f"{case}-", dir=output))
    result = _profile_kernel(launch, directory, progress)
    assert tuple(result.shape) == expected_output_shape
    print(f"{progress} Reading kernel durations and calculating MFU", flush=True)
    kernel, samples = _read_profile(directory)
    mean_us = mean(samples)
    heads_per_kv = params["N1"] // params["N2"]
    effective_macs = pairs * heads_per_kv * params["D"] * 2
    row.update(
        {
            "Kernel": kernel,
            "Route": "DSL",
            "Status": "Passed",
            "Min (us)": min(samples),
            "Mean (us)": mean_us,
            "Max (us)": max(samples),
            "Mean MFU": effective_macs / (peak_macs_per_us * mean_us),
        }
    )
    print(f"{progress} Complete\nProfiling data: {directory}", flush=True)
