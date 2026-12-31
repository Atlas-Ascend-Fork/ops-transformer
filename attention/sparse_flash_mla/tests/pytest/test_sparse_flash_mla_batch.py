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

import torch
import torch_npu
import result_compare_method
import utils
from batch import sparse_flash_mla_process
from batch_consistency.config import resolve_consistency_config
from batch_consistency.model import RunResult
from batch_consistency.pytest_support import (
    consistency_fulfill_percent,
    format_consistency_summary,
    run_configured_consistency,
)
import pytest
import random
import pandas as pd
from pathlib import Path
import numpy as np
import os

pt_dir = os.getenv("SMLA_PT_LOAD_PATH", "./data")
result_path = Path(os.getenv("SMLA_RESULT_SAVE_PATH", "./result/smla_result.xlsx"))
batch_test_mode = int(os.environ.get("SMLA_BATCH_TEST_MODE", 0))
excel_path = os.environ.get(
    "SMLA_EXCEL_PATH", os.path.join(os.path.dirname(__file__), "excel", "example.xlsx")
)
excel_sheet = os.environ.get("SMLA_EXCEL_SHEET", "CSA")

_single_case_path = os.environ.get("QSAS_TESTCASE_PATH", "").strip()

locals()["testcase_files"] = []
if _single_case_path:
    if not os.path.isfile(_single_case_path):
        print(
            f"Error: The test case file specified by QSAS_TESTCASE_PATH does not exist: {_single_case_path}"
        )
    else:
        print(f"Isolated mode: Running only: {_single_case_path}")
        locals()["testcase_files"].append(_single_case_path)
elif os.path.isdir(pt_dir):
    pt_files = [f for f in os.listdir(pt_dir) if f.endswith(".pt")]
    if not pt_files:
        print(f"Error: No .pt files found in: {pt_dir}")
    elif batch_test_mode == 1:
        df = pd.read_excel(excel_path, sheet_name=excel_sheet)
        target_names = [
            str(name)
            for name in df["testcase_name"].dropna().tolist()
            if str(name) != "None"
        ]
        if not target_names:
            print(
                f"Error: No valid testcase_name found in: {excel_path} sheet: {excel_sheet}"
            )
        else:
            print(
                f"Read {len(target_names)} target test case names from sheet [{excel_sheet}]"
            )
            for target_name in target_names:
                matched = [f for f in pt_files if target_name in f]
                if matched:
                    for f in matched:
                        filepath = os.path.join(pt_dir, f)
                        if filepath not in locals()["testcase_files"]:
                            locals()["testcase_files"].append(filepath)
                else:
                    print(f"Warning: No .pt file matches test case '{target_name}'")
            print(
                f"Found {len(locals()['testcase_files'])} test case files after spreadsheet filtering"
            )
    else:
        print(f"Found {len(pt_files)} test case files")
        for pt_file in pt_files:
            filepath = os.path.join(pt_dir, pt_file)
            locals()["testcase_files"].append(filepath)
else:
    print(f"Error: Output directory does not exist: {pt_dir}")

print("files:", locals()["testcase_files"])


@pytest.mark.ci
@pytest.mark.parametrize("testcase_files", locals()["testcase_files"])
def test_sparse_flash_mla(testcase_files):
    print("Test case file: ", testcase_files)
    torch_npu.npu.set_device(0)
    test_data = torch.load(testcase_files, map_location="cpu", weights_only=False)
    result_params = test_data["params"].copy()
    result_params["testcase_name"] = Path(testcase_files).name
    consistency_config = resolve_consistency_config(
        test_data, os.environ.get("SMLA_BATCH_CONSISTENCY", "auto")
    )
    if consistency_config is not None:
        report = run_configured_consistency(
            test_data,
            consistency_config,
            lambda data: RunResult(*sparse_flash_mla_process.call_npu(data)),
            result_compare_method.check_result,
            lambda: torch_npu.npu.set_device(0),
        )
        summary = format_consistency_summary(report)
        print(summary, flush=True)
        fulfill_percent = consistency_fulfill_percent(report)
        final_result = "Passed" if report["pass"] else "Failed"
        utils.save_result(final_result, fulfill_percent, result_params, result_path)
        if not report["relations"] and not report.get("default_consistent"):
            pytest.skip(f"batch consistency has no applicable relation: {report}")
        if not report["pass"]:
            pytest.fail(summary)
        return
    npu_result = None
    try:
        npu_result, softmax_lse = sparse_flash_mla_process.call_npu(test_data)
    except Exception as e:
        utils.save_result("Exception", 0, result_params, result_path)
        pytest.fail(f"NPU execution failed: {e}")

    global_failed = False
    fulfill_percent = 0
    if npu_result is not None:
        result, fulfill_percent = result_compare_method.check_result(
            test_data["cpu_output"], npu_result
        )
        if result == "Failed":
            global_failed = True
    else:
        global_failed = True
        fulfill_percent = 0

    if test_data["params"].get("return_softmax_lse"):
        print("return_softmax_lse is true!!!")
        lse_result, lse_percent = result_compare_method.check_result(
            test_data["softmax_lse"], softmax_lse
        )
        if lse_result == "Failed":
            global_failed = True
        fulfill_percent = min(fulfill_percent, lse_percent)

    if global_failed:
        final_result = "Failed"
    else:
        final_result = "Passed"

    utils.save_result(final_result, fulfill_percent, result_params, result_path)
    if final_result not in ("Passed", "passed", "Pass", "pass"):
        pytest.fail(
            f"Test result validation failed: result={final_result}, fulfill_percent={fulfill_percent}"
        )
