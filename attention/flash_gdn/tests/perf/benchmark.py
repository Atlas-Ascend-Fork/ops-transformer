# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDN benchmark with separate profiled main-kernel and unprofiled E2E passes."""

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

HEADER_CORE_NUM = 2
HEADER_TEMPLATE = 8
TEMPLATE_NAMES = {1: "staged", 2: "persistent"}


def read_cases(path, selected=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if (row.get("is_enabled") or "true").lower() == "true"
            and json.loads(
                ast.literal_eval(row["attributes"]).get("test_config", "{}")
            ).get("kind")
            == "performance"
        ]
    if selected:
        missing = set(selected) - {row["testcase_name"] for row in rows}
        if missing:
            raise ValueError(f"unknown profiling cases: {sorted(missing)}")
        rows = [row for row in rows if row["testcase_name"] in selected]
    return rows


def kernel_samples(folder, template, expected_count):
    paths = list(Path(folder).rglob("kernel_details.csv"))
    if len(paths) != 1:
        raise ValueError(
            f"expected one kernel_details.csv, found {len(paths)} in {folder}"
        )
    values, names = [], set()
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row.get("Name", "")
            lowered = name.lower()
            if "flash_gdn" not in lowered:
                continue
            if not any(
                token in lowered
                for token in (
                    "staged_flash_gdn",
                    "persistent_flash_gdn",
                    "run_flash_gdn",
                )
            ):
                continue
            if (
                template in ("staged", "persistent")
                and f"{template}_flash_gdn" not in lowered
            ):
                raise ValueError(f"unexpected main-kernel template: {name}")
            value = float(row["Duration(us)"])
            if not 0 < value < float("inf"):
                raise ValueError(f"invalid main-kernel duration: {value}")
            values.append(value)
            names.add(name)
    if len(values) != expected_count:
        raise ValueError(
            f"expected {expected_count} main launches, found {len(values)}"
        )
    return values, sorted(names), str(paths[0].resolve())


def decode_header(metadata):
    words = metadata[:10].detach().cpu().tolist()
    if len(words) < 10:
        raise ValueError(f"metadata shorter than 10-word header: got {len(words)}")
    template_id = int(words[HEADER_TEMPLATE])
    return dict(
        core_num=int(words[HEADER_CORE_NUM]),
        template=TEMPLATE_NAMES.get(template_id, f"unknown({template_id})"),
        template_id=template_id,
    )


def _load_assets(assets_dir):
    spec_def = importlib.util.spec_from_file_location(
        "_flash_gdn_perf_spec", assets_dir / "spec.py"
    )
    spec_mod = importlib.util.module_from_spec(spec_def)
    spec_def.loader.exec_module(spec_mod)
    return (
        spec_mod.load_impl_module("inputs"),
        spec_mod.load_impl_module("gdn_runtime"),
    )


def produce_metadata(runtime_mod, c, inputs, template, device):
    cu = inputs[9] if c["has_cu"] else None
    used = inputs[10] if c["has_used"] else None
    if cu is not None and cu.device != device:
        cu = cu.to(device)
    if used is not None and used.device != device:
        used = used.to(device)
    return runtime_mod.produce_metadata(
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
        template=None if template == "auto" else template,
    )


def prepare(inputs_mod, row, torch, device):
    shapes = ast.literal_eval(row["tensor_view_shapes"])
    dtypes = ast.literal_eval(row["tensor_dtypes"])
    attrs = ast.literal_eval(row["attributes"])
    attrs["testcase_name"] = row["testcase_name"]
    ranges = ast.literal_eval(row.get("input_data_ranges") or "()")
    templates = [
        None
        if shape is None or any(dim < 0 for dim in shape)
        else torch.empty(shape, dtype=getattr(torch, dtype), device="meta")
        for shape, dtype in zip(shapes, dtypes)
    ]
    c = inputs_mod.configuration(templates, attrs)
    cpu = inputs_mod.make(c, ranges, include_metadata=False)
    hashes = {}
    for name, value, template in zip(inputs_mod.INPUT_NAMES, cpu, templates):
        if name != "metadata" and template is not None and value is not None:
            hashes[name] = hashlib.sha256(
                value.contiguous().view(torch.uint8).numpy()
            ).hexdigest()
    npu_inputs = [
        None
        if template is None or value is None
        else value.to(device=device).contiguous()
        for value, template in zip(cpu, templates)
    ]
    return c, attrs, npu_inputs, hashes


def _call_kwargs(inputs_mod, c, inputs, metadata):
    flags = inputs_mod.effective(c)
    return dict(
        q=inputs[0],
        k=inputs[1],
        v=inputs[2],
        g=inputs[3],
        beta=inputs[4],
        metadata=metadata,
        initial_state=inputs[6] if c["has_initial_state"] else None,
        A_log=inputs[7] if flags["use_gate_in_kernel"] else None,
        dt_bias=(
            inputs[8]
            if flags["use_gate_in_kernel"] and c["dt_bias_mode"] != "none"
            else None
        ),
        cu_seqlens=inputs[9] if c["has_cu"] else None,
        seqused=inputs[10] if c["has_used"] else None,
        scale=flags["scale"],
        output_final_state=flags["output_final_state"],
        return_intermediate_states=flags["return_intermediate_states"],
        use_qk_l2norm_in_kernel=flags["use_qk_l2norm_in_kernel"],
        use_gate_in_kernel=flags["use_gate_in_kernel"],
        use_beta_sigmoid_in_kernel=flags["use_beta_sigmoid_in_kernel"],
        allow_neg_eigval=flags["allow_neg_eigval"],
        disable_recompute=flags["disable_recompute"],
        layout=flags["layout"],
    )


def sample(
    inputs_mod,
    runtime_mod,
    c,
    inputs,
    kwargs,
    *,
    timing,
    template,
    device,
    dut_call,
    synchronize,
    clock=time.perf_counter_ns,
):
    """One completed forward call. Caller releases previous outputs before timing."""
    start = clock()
    if timing == "e2e":
        current = produce_metadata(runtime_mod, c, inputs, template, device)
        kwargs = _call_kwargs(inputs_mod, c, inputs, current)
    elif timing != "kernel":
        raise ValueError("timing must be kernel or e2e")
    out = dut_call(**kwargs)
    synchronize()
    return out, (clock() - start) / 1000.0


def measure(
    inputs_mod, runtime_mod, c, attrs, inputs, template, folder, args, torch, torch_npu
):
    dut_call = runtime_mod.public_api().flash_gdn
    device = inputs[0].device
    with torch.inference_mode(c["inference"]), torch.no_grad():
        md = produce_metadata(runtime_mod, c, inputs, template, device)
        header = decode_header(md)
        actual = header["template"]
        if template != "auto" and actual != template:
            raise ValueError(
                f"forced metadata template mismatch: expected {template}, got {actual}"
            )
        kwargs = _call_kwargs(inputs_mod, c, inputs, md)
        out = None
        for _ in range(args.warmup):
            out = None
            out, _ = sample(
                inputs_mod,
                runtime_mod,
                c,
                inputs,
                kwargs,
                timing="kernel",
                template=template,
                device=device,
                dut_call=dut_call,
                synchronize=torch.npu.synchronize,
            )
        profiler = torch_npu.profiler
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(str(folder)),
        ) as trace:
            for _ in range(args.samples):
                out = None
                out, _ = sample(
                    inputs_mod,
                    runtime_mod,
                    c,
                    inputs,
                    kwargs,
                    timing="kernel",
                    template=template,
                    device=device,
                    dut_call=dut_call,
                    synchronize=torch.npu.synchronize,
                )
                trace.step()
        values, names, export = kernel_samples(folder, actual, args.samples)
        for _ in range(args.warmup):
            out = None
            out, _ = sample(
                inputs_mod,
                runtime_mod,
                c,
                inputs,
                kwargs,
                timing="e2e",
                template=template,
                device=device,
                dut_call=dut_call,
                synchronize=torch.npu.synchronize,
            )
        e2e = []
        for _ in range(args.samples):
            out = None
            out, elapsed = sample(
                inputs_mod,
                runtime_mod,
                c,
                inputs,
                kwargs,
                timing="e2e",
                template=template,
                device=device,
                dut_call=dut_call,
                synchronize=torch.npu.synchronize,
            )
            e2e.append(elapsed)
        del out
    return dict(
        case_id=attrs["testcase_name"],
        requested_template=template,
        template=actual,
        layout=c["layout"],
        inference=c["inference"],
        flags=inputs_mod.effective(c),
        core_num=header["core_num"],
        metadata_sha256=hashlib.sha256(md.detach().cpu().numpy()).hexdigest(),
        kernel_us=values,
        e2e_us=e2e,
        kernel_names=names,
        kernel_details=export,
    )


def summarize(records):
    groups = {}
    for record in records:
        groups.setdefault((record["case_id"], record["requested_template"]), []).append(
            record
        )
    return [
        dict(
            case_id=case,
            requested_template=template,
            rounds=len(items),
            kernel_us=statistics.median(statistics.mean(r["kernel_us"]) for r in items),
            e2e_us=statistics.median(statistics.mean(r["e2e_us"]) for r in items),
        )
        for (case, template), items in groups.items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sdk-tag", required=True, help="Installed wheel/RUN/source fingerprint"
    )
    parser.add_argument("--cases", nargs="+", help="Default: all 15 profiling cases")
    parser.add_argument(
        "--templates",
        nargs="+",
        choices=("auto", "staged", "persistent"),
        default=["auto"],
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[4]
    assets_dir = Path(__file__).resolve().parents[1] / "assets"
    output = args.output.resolve()
    if root == output or root in output.parents or output.exists():
        parser.error("output must be a new directory outside the source checkout")
    if min(args.warmup, args.samples, args.rounds) < 1:
        parser.error("warmup, samples and rounds must be positive")
    if len(set(args.templates)) != len(args.templates):
        parser.error("templates must be distinct")

    output.mkdir(parents=True)
    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    inputs_mod, runtime_mod = _load_assets(assets_dir)
    dut_info = runtime_mod.describe()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    )
    environment = dict(
        **dut_info,
        commit=revision,
        dirty=dirty,
        sdk_tag=args.sdk_tag,
        torch_version=torch.__version__,
        device=torch.npu.get_device_name(args.device),
        warmup=args.warmup,
        samples=args.samples,
        rounds=args.rounds,
        timing="kernel: profiler main launches; e2e: metadata + forward + sync, no profiler",
    )
    (output / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )
    records = []
    profiling_csv = assets_dir / "cases/flash_gdn_perf_profiling.csv"
    for index, row in enumerate(read_cases(profiling_csv, args.cases)):
        c, attrs, npu_inputs, hashes = prepare(inputs_mod, row, torch, device)
        for repeat in range(args.rounds):
            templates = (
                args.templates if (index + repeat) % 2 == 0 else args.templates[::-1]
            )
            for template in templates:
                record = measure(
                    inputs_mod,
                    runtime_mod,
                    c,
                    attrs,
                    npu_inputs,
                    template,
                    output / attrs["testcase_name"] / f"round{repeat}-{template}",
                    args,
                    torch,
                    torch_npu,
                )
                record.update(round=repeat, input_sha256=hashes)
                records.append(record)
                with (output / "samples.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(
                    attrs["testcase_name"],
                    repeat,
                    template,
                    "kernel_us",
                    statistics.mean(record["kernel_us"]),
                    "e2e_us",
                    statistics.mean(record["e2e_us"]),
                    flush=True,
                )
        del npu_inputs
    (output / "summary.json").write_text(
        json.dumps(summarize(records), indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
