#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Calculate FlashAttn MFU/MBU directly from a TTK result CSV.

Example (peaks are decimal TFLOPS and TB/s, duration defaults to microseconds):
  python calculate_mfu_mbu.py --result result.csv \
      --peak-tflops 378.47 --peak-bandwidth-tb-s 1.6 --output metrics.csv

By default, use api_name, tensor_view_shapes, tensor_dtypes and attributes in
each result row. For reduced results, supply --cases testcase/cases.csv to join
external case CSV(s) by testcase_name instead.
Input encoding defaults to UTF-8 (with optional BOM). Use --encoding to
select another encoding explicitly; output is always UTF-8.

For graph results, select --duration-column graph_aclgraph_device_perf_us.
Other duration columns can be selected explicitly, with --duration-unit us/ms/s.
No torch, NPU, TTK installation or external repository is required.

Formula source: ops-transformer-testkit/core/attention_cost.py,
core/metrics.py and data/flash_attn.py (operator-owned cost model).
MFU = 2*N1*(D+DV)*visible_pairs / seconds / peak_FLOPS.
MBU = (unique visible Q/K/V reads + complete Out/LSE writes) / seconds / peak_BW.
FP16/BF16 tensors use 2 bytes/element; LSE uses 4. Mask modes 0/3/4 are supported.
These are logical costs, excluding metadata, mask/block tables, workspace,
block padding, repeated loads and cross-batch cache sharing. Use main operator
device duration, excluding metadata preparation, for meaningful utilization.
Output mfu/mbu are ratios with four decimal places (0.5000 means 50%);
values are not capped at 1.
Invalid/missing/ambiguous cases or durations get blank metrics and metrics_error;
the script writes all rows and exits 1 if any row could not be calculated.
"""

import argparse
import ast
import csv
import io
import math
from pathlib import Path
import sys


API_NAMES = {
    "torch.ops.cann_ops_transformer.flash_attn",
}
METRIC_FIELDS = (
    "metrics_duration_us",
    "theoretical_flops",
    "theoretical_bytes",
    "achieved_tflops",
    "achieved_bandwidth_tb_s",
    "peak_tflops",
    "peak_bandwidth_tb_s",
    "mfu",
    "mbu",
    "metrics_error",
)


def literal(row, field, default=None):
    value = row.get(field, "")
    if not value.strip():
        return default
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"invalid {field}: {value!r}") from exc


def lengths(value, field):
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError(f"{field}: expected nonempty integer sequence")
    for i, length in enumerate(value):
        if type(length) is not int or length < 0:
            raise ValueError(f"{field}[{i}]={length!r}: expected a nonnegative integer")
    return list(value)


def capacity(shape, layout, side, attrs):
    if layout == "TND":
        field = f"cu_seqlens_{side}_values"
        cu = lengths(attrs.get(field), field)
        if len(cu) < 2:
            raise ValueError(f"{field}: got {len(cu)} offset, expected at least 2")
        if cu[0] != 0:
            raise ValueError(f"{field}[0]={cu[0]}, expected 0")
        if cu[-1] != shape[0]:
            raise ValueError(f"{field}[-1]={cu[-1]}, expected {shape[0]}")
        for i, (start, end) in enumerate(zip(cu, cu[1:])):
            if start > end:
                raise ValueError(
                    f"{field}: offsets decrease at [{i}]={start}, [{i + 1}]={end}"
                )
        return [b - a for a, b in zip(cu, cu[1:])]
    return [shape[2] if layout == "BNSD" else shape[1]] * shape[0]


def used_lengths(attrs, side, capacities):
    field = f"seqused_{side}_values"
    if attrs.get(field) is None:
        return capacities
    used = lengths(attrs[field], field)
    if len(used) != len(capacities):
        raise ValueError(
            f"{field}: got {len(used)} batch lengths, expected {len(capacities)}"
        )
    for i, (length, limit) in enumerate(zip(used, capacities)):
        if length > limit:
            raise ValueError(f"{field}[{i}]={length} exceeds capacity {limit}")
    return used


def visible_counts(q, k, left, right):
    """Right-aligned window: (pairs, nonempty rows, unique columns), O(1).

    Piecewise arithmetic-series equivalent of reference metrics._window_pairs.
    None denotes an unbounded window side.
    """
    if not q or not k:
        return 0, 0, 0
    left = max(q, k) if left is None else left
    right = max(q, k) if right is None else right
    base = k - q

    def clamp(x):
        return max(0, min(x, q))

    points = sorted({0, q, clamp(left - base), clamp(q - right), clamp(-base - right)})
    pairs = 0
    for start, end in zip(points, points[1:]):
        if base + start + right < 0:
            continue
        pos = base + start
        low, high = max(0, pos - left), min(k - 1, pos + right)
        slope = int(pos - left < 0) - int(pos + right > k - 1)
        count = end - start
        pairs += count * (high - low + 1) + slope * count * (count - 1) // 2
    return pairs, min(q, k + right), min(k, q + left)


def theoretical_cost(row):
    """Decode a FlashAttn TTK case without executing its Python API."""
    if row.get("api_name") not in API_NAMES:
        raise ValueError(f"unsupported api_name: {row.get('api_name')!r}")
    shapes = literal(row, "tensor_view_shapes")
    dtypes = literal(row, "tensor_dtypes")
    attrs = literal(row, "attributes", {})
    if (
        not isinstance(attrs, dict)
        or not isinstance(shapes, (list, tuple))
        or len(shapes) < 3
    ):
        raise ValueError("expected attributes dict and Q/K/V shapes")
    if not isinstance(dtypes, (tuple, list)) or not dtypes:
        raise ValueError("missing tensor_dtypes")
    qkv_dtypes = dtypes * 3 if len(dtypes) == 1 else dtypes[:3]
    if len(qkv_dtypes) != 3 or any(
        x not in ("float16", "bfloat16", "fp16", "bf16") for x in qkv_dtypes
    ):
        raise ValueError(
            f"Q/K/V dtypes={tuple(qkv_dtypes)!r} in Q, K, V order; expected FP16/BF16 for all three"
        )
    q, k, v = shapes[:3]
    lq = attrs.get("layout_q", "BSND")
    lk = attrs.get("layout_kv", "BSND")
    ranks = {"BNSD": 4, "BSND": 4, "TND": 3, "PA_BBND": 4, "PA_BNBD": 4, "PA_NZ": 5}
    if lq not in ("BNSD", "BSND", "TND"):
        raise ValueError(f"layout_q={lq!r}: expected BNSD, BSND or TND")
    if lk not in ranks:
        raise ValueError(f"layout_kv={lk!r}: expected one of {', '.join(ranks)}")
    for name, shape, layout in (("Q", q, lq), ("K", k, lk), ("V", v, lk)):
        if not isinstance(shape, (tuple, list)) or len(shape) != ranks[layout]:
            actual = (
                len(shape) if isinstance(shape, (tuple, list)) else type(shape).__name__
            )
            raise ValueError(
                f"{name}: got rank or input type {actual} for {layout}, expected rank {ranks[layout]}"
            )
        for axis, size in enumerate(shape):
            if type(size) is not int or size < 0:
                raise ValueError(
                    f"{name}.shape[{axis}]={size!r}: expected a nonnegative integer"
                )
    n1, d = q[1 if lq in ("BNSD", "TND") else 2], q[-1]
    n2 = k[2 if lk in ("BSND", "PA_BBND") else 1]
    kd = k[2] * k[4] if lk == "PA_NZ" else k[-1]
    dv = v[2] * v[4] if lk == "PA_NZ" else v[-1]

    def geometry(s):
        return (s[0], s[1], s[3], s[4]) if lk == "PA_NZ" else s[:-1]

    if geometry(k) != geometry(v):
        raise ValueError(f"K geometry={geometry(k)}, expected V geometry={geometry(v)}")
    if kd != d:
        raise ValueError(f"K head dimension={kd}, expected Q head dimension={d}")
    if min(n1, n2, d, dv) <= 0:
        raise ValueError(
            f"Q heads={n1}, KV heads={n2}, Q dimension={d}, V dimension={dv}: each must be positive"
        )
    if n1 % n2:
        raise ValueError(f"Q heads={n1} must be divisible by KV heads={n2}")
    q_capacity = capacity(q, lq, "q", attrs)
    q_used = used_lengths(attrs, "q", q_capacity)
    # Tensor values must be explicit: never infer active lengths from names or
    # silently assume all tokens are used when a sequence tensor was provided.
    for index, field in (
        (4, "cu_seqlens_q"),
        (5, "cu_seqlens_kv"),
        (6, "seqused_q"),
        (7, "seqused_kv"),
    ):
        if (
            len(shapes) > index
            and shapes[index] is not None
            and attrs.get(field + "_values") is None
        ):
            raise ValueError(f"missing {field}_values for active sequence tensor")
    if lk.startswith("PA_"):
        value = attrs.get("seqused_kv_values")
        if value is not None:
            kv_used = lengths(value, "seqused_kv_values")
        else:
            # PA storage shape is a block pool, never a per-batch token length.
            size = attrs.get("max_seqlen_kv")
            if type(size) is not int or size < 0:
                raise ValueError(
                    "PA requires seqused_kv_values or explicit max_seqlen_kv"
                )
            kv_used = [size] * len(q_capacity)
    else:
        kv_used = used_lengths(attrs, "kv", capacity(k, lk, "kv", attrs))
    if len(q_used) != len(kv_used):
        raise ValueError(
            f"Q batch count={len(q_used)}, expected KV batch count={len(kv_used)}"
        )
    mode = attrs.get("mask_mode", 0)
    if mode == 0:
        left = right = None
        if len(shapes) > 9 and shapes[9] is not None:
            raise ValueError(
                "explicit mask in mode 0 requires mask values to count visible pairs"
            )
    elif mode == 3:
        left, right = None, 0
    elif mode == 4:
        left, right = attrs.get("win_left", -1), attrs.get("win_right", -1)
        for field, bound in (("win_left", left), ("win_right", right)):
            if type(bound) is not int or not -1 <= bound <= 2**31 - 1:
                raise ValueError(
                    f"{field}={bound!r} ({type(bound).__name__}), expected an integer in [-1, 2147483647]"
                )
        left, right = None if left < 0 else left, None if right < 0 else right
    else:
        raise ValueError(f"mask_mode={mode}: only 0/3/4 are supported")
    counts = [visible_counts(sq, sk, left, right) for sq, sk in zip(q_used, kv_used)]
    pairs, rows, cols = (sum(x[i] for x in counts) for i in range(3))
    output = sum(q_capacity)
    flops = 2 * n1 * (d + dv) * pairs
    total_bytes = 2 * (n1 * d * rows + n2 * (d + dv) * cols + n1 * dv * output)
    if attrs.get("return_softmax_lse", False):
        total_bytes += 4 * n1 * output
    return flops, total_bytes


def read_csv(path, encoding="utf-8-sig"):
    try:
        contents = path.read_text(encoding=encoding)
    except (UnicodeDecodeError, LookupError) as exc:
        raise ValueError(
            f"{path}: cannot decode with {encoding}; specify --encoding explicitly"
        ) from exc
    with io.StringIO(contents, newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "testcase_name" not in reader.fieldnames:
            raise ValueError(f"{path}: missing testcase_name column")
        return reader.fieldnames, list(reader)


def load_cases(paths, encoding="utf-8-sig"):
    cases = {}
    for path in paths:
        files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"no case CSVs found in {path}")
        for file in files:
            _, rows = read_csv(file, encoding)
            for row in rows:
                cases.setdefault(row["testcase_name"], []).append((file, row))
    return cases


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--result", "-r", required=True, type=Path)
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="input CSV encoding for result/cases (default: utf-8-sig)",
    )
    parser.add_argument(
        "--cases",
        "-c",
        nargs="+",
        type=Path,
        help="optional external case CSV(s) or directories; default: use result rows",
    )
    parser.add_argument(
        "--output", "-o", type=Path, help="default: <result_stem>_metrics.csv"
    )
    parser.add_argument(
        "--peak-tflops",
        required=True,
        type=positive,
        help="peak compute in decimal TFLOPS",
    )
    parser.add_argument(
        "--peak-bandwidth-tb-s",
        required=True,
        type=positive,
        help="peak bandwidth in decimal TB/s",
    )
    parser.add_argument(
        "--duration-column",
        default="eager_device_perf_us",
        help="duration column (default: eager_device_perf_us)",
    )
    parser.add_argument("--duration-unit", choices=("us", "ms", "s"), default="us")
    args = parser.parse_args(argv)
    try:
        fields, rows = read_csv(args.result, args.encoding)
        cases = load_cases(args.cases, args.encoding) if args.cases else {}
        column = args.duration_column
        if column is None or column not in fields:
            raise ValueError(
                f"duration column {column!r} not found; available CSV columns: {', '.join(fields)}"
            )
        output = args.output or args.result.with_name(args.result.stem + "_metrics.csv")
        case_files = {
            file.resolve() for matches in cases.values() for file, _ in matches
        }
        if output.resolve() == args.result.resolve() or output.resolve() in case_files:
            raise ValueError("output must not overwrite a result or case input")
        errors = 0
        for row in rows:
            row.update(dict.fromkeys(METRIC_FIELDS, ""))
            row.update(
                peak_tflops=args.peak_tflops,
                peak_bandwidth_tb_s=args.peak_bandwidth_tb_s,
            )
            try:
                if row.get("precision_status", "").strip().upper() in (
                    "FAIL",
                    "FAILED",
                ):
                    raise ValueError("result reports a failed case")
                duration = (
                    float(row[column])
                    * {"us": 1, "ms": 1000, "s": 1e6}[args.duration_unit]
                )
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(
                        f"duration={duration!r} us, expected a finite positive value"
                    )
                if args.cases:
                    matches = cases.get(row["testcase_name"], [])
                    if not matches:
                        raise ValueError("case not found")
                    if row.get("api_name"):
                        for file, case in matches:
                            if row["api_name"] != case.get("api_name"):
                                raise ValueError(
                                    f"result api_name={row['api_name']!r} differs from "
                                    f"case api_name={case.get('api_name')!r} in {file}; narrow --cases"
                                )
                    costs = {theoretical_cost(case) for _, case in matches}
                    if len(costs) != 1:
                        raise ValueError(
                            "ambiguous case name with different costs; narrow --cases"
                        )
                    flops, byte_count = costs.pop()
                else:
                    required = (
                        "api_name",
                        "tensor_view_shapes",
                        "tensor_dtypes",
                        "attributes",
                    )
                    missing = [
                        key for key in required if not (row.get(key) or "").strip()
                    ]
                    if missing:
                        raise ValueError(
                            f"result lacks {', '.join(missing)}; provide --cases"
                        )
                    flops, byte_count = theoretical_cost(row)
                tflops, bandwidth = flops / duration / 1e6, byte_count / duration / 1e6
                row.update(
                    metrics_duration_us=duration,
                    theoretical_flops=flops,
                    theoretical_bytes=byte_count,
                    achieved_tflops=tflops,
                    achieved_bandwidth_tb_s=bandwidth,
                    mfu=f"{tflops / args.peak_tflops:.4f}",
                    mbu=f"{bandwidth / args.peak_bandwidth_tb_s:.4f}",
                )
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                errors += 1
                row["metrics_error"] = str(exc)
                print(
                    f"{row.get('testcase_name', '<unnamed>')}: {exc}", file=sys.stderr
                )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=fields + [x for x in METRIC_FIELDS if x not in fields],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"{output}: {len(rows) - errors}/{len(rows)} calculated, {errors} errors (see metrics_error)"
        )
        return 1 if errors else 0
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
