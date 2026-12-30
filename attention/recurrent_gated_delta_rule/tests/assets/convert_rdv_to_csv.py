#!/usr/bin/env python3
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

"""将 test_recurrent_gated_delta_rule_paramset_rdv.py 的全部用例转换为 TTK CSV。

生成 E2E + ACLNN 两份 CSV，覆盖 RDV 全部用例（含 fp32 state、non-contiguous state）。

用法:
    cd attention/recurrent_gated_delta_rule/tests/assets
    python3 convert_rdv_to_csv.py [--suite {rdv,stc}] [--rdv-file PATH] [--output-dir DIR]

    --suite rdv (默认): 生成 recurrent_gated_delta_rule_rdv.csv / aclnn_recurrent_gated_delta_rule_rdv.csv
    --suite stc:        按 STC_CASE_NAMES 生成 A2/A3 上卡 CI 用例表 recurrent_gated_delta_rule_stc.csv
                        （仅 bfloat16 state，soc_series 限定 Ascend910B/Ascend910_93）
"""

import logging

logger = logging.getLogger(__name__)
import argparse
import csv
import importlib.util
import itertools
import sys
from pathlib import Path

import torch


def _load_rdv_module(rdv_path):
    spec = importlib.util.spec_from_file_location("rdv_cases", rdv_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["rdv_cases"] = module
    spec.loader.exec_module(module)
    return module


DTYPE_MAP = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float16: "float16",
}

# CI 上卡用例表（recurrent_gated_delta_rule_stc.csv）从 RDV 用例中挑选，名称与
# build_e2e_rows() 按全量 RDV 顺序生成的 testcase_name 一致。只使用 bfloat16 state
# 的用例，覆盖特殊形状、batch/mtp、GQA 的 nk/nv 比例、不同 Dk/Dv、小 Dk/Dv 以及
# 非连续 state；大 state 用例只保留必要边界，控制单表 CPU golden 与执行耗时在 CI
# 预算内（A2/A3 单表总预算 1500s）。
STC_CASE_NAMES = (
    # 特殊形状 / 小 Dk、Dv
    "rdv_1_b1_m1_nk65_nv65_dk1_dv1",
    "rdv_2_b1_m1_nk128_nv128_dk4_dv8",
    "rdv_11_b16_m2_nk128_nv128_dk4_dv8",
    "rdv_15_b64_m2_nk128_nv128_dk4_dv8",
    "rdv_16_b1_m1_nk128_nv128_dk16_dv32",
    "rdv_21_b4_m2_nk128_nv128_dk16_dv32",
    "rdv_25_b16_m2_nk128_nv128_dk16_dv32",
    "rdv_34_b32_m1_nk128_nv128_dk8_dv16",
    # GQA nk/nv 比例与不同 mtp / batch
    "rdv_37_b1_m2_nk4_nv8_dk128_dv128",
    "rdv_40_b32_m2_nk4_nv8_dk128_dv128",
    "rdv_43_b64_m1_nk4_nv8_dk128_dv128",
    "rdv_45_b64_m4_nk4_nv8_dk128_dv128",
    "rdv_47_b64_m2_nk1_nv1_dk128_dv128",
    "rdv_49_b64_m2_nk1_nv4_dk128_dv128",
    "rdv_52_b64_m2_nk2_nv8_dk128_dv128",
    "rdv_54_b64_m2_nk4_nv8_dk128_dv128",
    "rdv_55_b64_m2_nk4_nv16_dk128_dv128",
    "rdv_56_b64_m2_nk8_nv8_dk128_dv128",
    # Dk/Dv 变化
    "rdv_65_b64_m2_nk4_nv8_dk32_dv32",
    "rdv_66_b64_m2_nk4_nv8_dk64_dv64",
    "rdv_67_b64_m2_nk4_nv8_dk256_dv256",
    # 非连续 state（bf16）
    "rdv_139_b1_m1_nk65_nv65_dk1_dv1_nc",
    "rdv_140_b1_m1_nk128_nv128_dk4_dv8_nc",
    "rdv_175_b1_m2_nk4_nv8_dk128_dv128_nc",
    "rdv_185_b64_m2_nk1_nv1_dk128_dv128_nc",
    "rdv_192_b64_m2_nk4_nv8_dk128_dv128_nc",
)

# 仅 A2/A3 上卡，A5 暂不启用该用例表；TTK 按 short_soc_version 过滤。
STC_SOC_SERIES = "('Ascend910B','Ascend910_93')"


def dtype_str(dt):
    return DTYPE_MAP.get(dt, str(dt))


def adjust_range(datarange):
    left, right = datarange
    if right < 0:
        return [left, right]
    if left > 0:
        return [-right, -left]
    return [left, 0]


def expand(param_dict):
    keys = list(param_dict.keys())
    return [
        dict(zip(keys, combo))
        for combo in itertools.product(*[param_dict[k] for k in keys])
    ]


def fmt(val):
    """格式化 Python 值为 CSV 单元格字符串（仅去空格，保留字符串引号）。"""
    return str(val).replace(" ", "")


def compute_derived(case):
    b = case["batch_size"]
    mtp = case["mtp"]
    nk = case["nk"]
    nv = case["nv"]
    dk = case["dk"]
    dv = case["dv"]
    block_num = b * mtp
    scale = case["scale_value"] if case["scale_value"] is not None else dk**-0.5
    t = b * mtp
    return b, mtp, nk, nv, dk, dv, block_num, scale, t


def case_name(prefix, idx, b, mtp, nk, nv, dk, dv, sdt_str, non_contig):
    name = f"{prefix}_{idx}_b{b}_m{mtp}_nk{nk}_nv{nv}_dk{dk}_dv{dv}"
    if sdt_str != "bfloat16":
        name += f"_s{sdt_str}"
    if non_contig:
        name += "_nc"
    return name


def contiguous_stride(shape):
    """计算连续 stride（row-major），shape 为 None 时返回 None。"""
    if shape is None:
        return None
    strides = []
    s = 1
    for dim in reversed(shape):
        strides.append(s)
        s *= dim
    return tuple(reversed(strides))


def non_contig_fields(tensor_count, state_idx, state_shape, block_num, nv, dv, dk):
    """构造non-contiguous state 的 storage/stride/offset 字段。

    非 state 张量填连续值（storage=view shape, stride=contiguous, offset=0），
    state 张量填 pad+1 storage（dv 维 +1）+ 对应 stride，与 pytest pad+1 方式一致。
    """
    nc_storage = (block_num, nv, dv + 1, dk)
    nc_stride = contiguous_stride(nc_storage)

    storage_shapes = []
    view_strides = []
    view_offsets = []
    for i in range(tensor_count):
        if i == state_idx:
            storage_shapes.append(nc_storage)
            view_strides.append(nc_stride)
            view_offsets.append(0)
        else:
            shape = state_shape[i] if i < len(state_shape) else ()
            storage_shapes.append(shape)
            view_strides.append(contiguous_stride(shape))
            view_offsets.append(0)
    return tuple(storage_shapes), tuple(view_strides), tuple(view_offsets)


def build_e2e_rows(cases):
    rows = []
    idx = 0
    for param_dict in cases:
        for case in expand(param_dict):
            b, mtp, nk, nv, dk, dv, block_num, scale, t = compute_derived(case)
            has_g = case["has_gamma"] in (True, "True")
            has_gk = case["has_gamma_k"] in (True, "True")
            has_nat = case["has_num_accepted_tokens"] in (True, "True")
            nc = case["state_non_contiguous"]
            dt = dtype_str(case["data_type"])
            sdt = dtype_str(case["state_data_type"])

            shapes = [
                (t, nk, dk),
                (t, nk, dk),
                (t, nv, dv),
                (block_num, nv, dv, dk),
                (t, nv),
                (b,),
                (t,),
            ]
            dtypes = [dt, dt, dt, sdt, dt, "int32", "int32"]
            ranges = [
                tuple(case["query_datarange"]),
                tuple(case["key_datarange"]),
                tuple(case["value_datarange"]),
                tuple(case["state_datarange"]),
                tuple(case["beta_datarange"]),
                (1, mtp),
                (0, t - 1),
            ]
            if has_nat:
                shapes.append((b,))
                dtypes.append("int32")
                ranges.append((1, mtp))
            if has_g:
                shapes.append((t, nv))
                dtypes.append("float32")
                ranges.append(tuple(adjust_range(case["gamma_datarange"])))
            if has_gk:
                shapes.append((t, nv, dk))
                dtypes.append("float32")
                ranges.append(tuple(adjust_range(case["gamma_k_datarange"])))

            row = {
                "testcase_name": case_name("rdv", idx, b, mtp, nk, nv, dk, dv, sdt, nc),
                "api_name": "torch_npu.npu_recurrent_gated_delta_rule",
                "tensor_view_shapes": fmt(tuple(shapes)),
                "tensor_dtypes": fmt(tuple(dtypes)),
                "attributes": "{'scale':" + str(scale) + "}",
                "inplace_input_indexes": "(3,)",
                "input_data_ranges": fmt(tuple(ranges)),
                "is_enabled": True,
            }
            if nc:
                ss, vs, vo = non_contig_fields(
                    len(shapes), 3, shapes, block_num, nv, dv, dk
                )
                row["tensor_storage_shapes"] = fmt(ss)
                row["tensor_view_strides"] = fmt(vs)
                row["tensor_view_offsets"] = fmt(vo)

            rows.append(row)
            idx += 1
    return rows


def build_aclnn_rows(cases):
    rows = []
    idx = 0
    for param_dict in cases:
        for case in expand(param_dict):
            b, mtp, nk, nv, dk, dv, block_num, scale, t = compute_derived(case)
            has_g = case["has_gamma"] in (True, "True")
            has_gk = case["has_gamma_k"] in (True, "True")
            has_nat = case["has_num_accepted_tokens"] in (True, "True")
            nc = case["state_non_contiguous"]
            dt = dtype_str(case["data_type"])
            sdt = dtype_str(case["state_data_type"])

            # aclnn 顺序: query, key, value, beta, stateRef, actualSeqLengths,
            #             ssmStateIndices, g, gk, numAcceptedTokens, out
            shapes = [
                (t, nk, dk),
                (t, nk, dk),
                (t, nv, dv),
                (t, nv),
                (block_num, nv, dv, dk),
                (b,),
                (t,),
            ]
            dtypes = [dt, dt, dt, dt, sdt, "int32", "int32"]
            ranges = [
                tuple(case["query_datarange"]),
                tuple(case["key_datarange"]),
                tuple(case["value_datarange"]),
                tuple(case["beta_datarange"]),
                tuple(case["state_datarange"]),
                (1, mtp),
                (0, t - 1),
            ]

            if has_g:
                shapes.append((t, nv))
                dtypes.append("float32")
                ranges.append(tuple(adjust_range(case["gamma_datarange"])))
            else:
                shapes.append(None)
                dtypes.append(None)
                ranges.append(None)

            if has_gk:
                shapes.append((t, nv, dk))
                dtypes.append("float32")
                ranges.append(tuple(adjust_range(case["gamma_k_datarange"])))
            else:
                shapes.append(None)
                dtypes.append(None)
                ranges.append(None)

            if has_nat:
                shapes.append((b,))
                dtypes.append("int32")
                ranges.append((1, mtp))
            else:
                shapes.append(None)
                dtypes.append(None)
                ranges.append(None)

            shapes.append((t, nv, dv))
            dtypes.append(dt)
            ranges.append(None)

            row = {
                "testcase_name": case_name(
                    "aclnn_rdv", idx, b, mtp, nk, nv, dk, dv, sdt, nc
                ),
                "api_name": "aclnnRecurrentGatedDeltaRule",
                "tensor_view_shapes": fmt(tuple(shapes)),
                "tensor_dtypes": fmt(tuple(dtypes)),
                "attributes": "{'scaleValue':" + str(scale) + "}",
                "output_tensor_indexes": "(10,4)",
                "output_inplace_indexes": "(4,)",
                "input_data_ranges": fmt(tuple(ranges)),
                "is_enabled": True,
            }
            if nc:
                ss, vs, vo = non_contig_fields(
                    len(shapes), 4, shapes, block_num, nv, dv, dk
                )
                row["tensor_storage_shapes"] = fmt(ss)
                row["tensor_view_strides"] = fmt(vs)
                row["tensor_view_offsets"] = fmt(vo)

            rows.append(row)
            idx += 1
    return rows


def write_csv(path, rows, is_aclnn):
    has_nc = any("tensor_storage_shapes" in r for r in rows)
    has_soc_series = any(r.get("soc_series") for r in rows)
    if is_aclnn:
        cols = [
            "testcase_name",
            "api_name",
            "tensor_view_shapes",
            "tensor_dtypes",
            "attributes",
            "output_tensor_indexes",
            "output_inplace_indexes",
            "input_data_ranges",
        ]
    else:
        cols = [
            "testcase_name",
            "api_name",
            "tensor_view_shapes",
            "tensor_dtypes",
            "attributes",
            "inplace_input_indexes",
            "input_data_ranges",
        ]
    if has_nc:
        cols += ["tensor_storage_shapes", "tensor_view_offsets", "tensor_view_strides"]
    cols.append("is_enabled")
    if has_soc_series:
        cols.append("soc_series")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})


def main():
    parser = argparse.ArgumentParser(
        description="Convert rdv paramset cases to ttk CSV"
    )
    parser.add_argument(
        "--rdv-file",
        default=str(
            Path(__file__).resolve().parents[1]
            / "pytest"
            / "test_recurrent_gated_delta_rule_paramset_rdv.py"
        ),
        help="Path to test_recurrent_gated_delta_rule_paramset_rdv.py",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent),
        help="Output directory for CSV files",
    )
    parser.add_argument(
        "--suite",
        choices=("rdv", "stc"),
        default="rdv",
        help="rdv: full RDV e2e+aclnn tables; stc: A2/A3 CI e2e table selected by STC_CASE_NAMES",
    )
    args = parser.parse_args()

    rdv_path = Path(args.rdv_file).resolve()
    if not rdv_path.exists():
        logger.error(f"ERROR: rdv file not found: {rdv_path}")
        sys.exit(1)

    mod = _load_rdv_module(rdv_path)
    cases = mod.ENABLED_PARAMS_RDV

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "stc":
        all_rows = build_e2e_rows(cases)
        by_name = {row["testcase_name"]: row for row in all_rows}
        missing = [name for name in STC_CASE_NAMES if name not in by_name]
        if missing:
            logger.error(f"ERROR: cases not found in RDV paramset: {missing}")
            sys.exit(1)
        stc_rows = []
        for name in STC_CASE_NAMES:
            if "_sfloat32" in name:
                logger.error(f"ERROR: {name} is not a bfloat16-state case")
                sys.exit(1)
            row = dict(by_name[name])
            row["soc_series"] = STC_SOC_SERIES
            stc_rows.append(row)
        stc_path = output_dir / "recurrent_gated_delta_rule_stc.csv"
        write_csv(stc_path, stc_rows, is_aclnn=False)
        logger.info(f"STC E2E CSV: {stc_path} ({len(stc_rows)} cases)")
        return

    e2e_rows = build_e2e_rows(cases)
    e2e_path = output_dir / "recurrent_gated_delta_rule_rdv.csv"
    write_csv(e2e_path, e2e_rows, is_aclnn=False)

    aclnn_rows = build_aclnn_rows(cases)
    aclnn_path = output_dir / "aclnn_recurrent_gated_delta_rule_rdv.csv"
    write_csv(aclnn_path, aclnn_rows, is_aclnn=True)

    total = len(e2e_rows)
    nc_count = sum(1 for r in e2e_rows if "tensor_storage_shapes" in r)
    fp32_count = sum(1 for r in e2e_rows if "_sfloat32" in r["testcase_name"])
    logger.info(f"E2E  CSV: {e2e_path} ({total} cases)")
    logger.info(f"ACLNN CSV: {aclnn_path} ({total} cases)")
    logger.info(f"  non-contiguous state: {nc_count} cases")
    logger.info(f"  fp32 state:   {fp32_count} cases")


if __name__ == "__main__":
    main()
