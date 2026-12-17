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

import itertools
import torch
from batch import compressor_pt_loadprocess
import pytest
import random
import pandas as pd
from pathlib import Path
import numpy as np
import math
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from compressor_golden import check_result
import concurrent.futures

# 批量模式通过 COMPRESSOR_PT_PATH 传入数据目录，避免改写共享测试文件
TEST_INPUT_PATH = os.environ.get("COMPRESSOR_PT_PATH", "./pt_path")
pt_dir = TEST_INPUT_PATH
# 空串与未设置均回退 result.xlsx，与 test_run.sh 的 ${COMPRESSOR_RESULT_PATH:-result.xlsx} 一致
result_path = Path(os.environ.get("COMPRESSOR_RESULT_PATH") or "result.xlsx")

# 支持通过环境变量 COMPRESSOR_TESTCASE_PATH 指定单条用例文件，实现进程级隔离执行：
#   - 设置时：仅运行该条用例（配合 batch_isolated_run.sh 每条用例拉起独立进程）
#   - 未设置：回退为原有行为，一次性加载目录下全部用例
_single_case_path = os.environ.get("COMPRESSOR_TESTCASE_PATH", "").strip()
_is_isolated_mode = bool(_single_case_path)

excel_path = os.environ.get("TEST_CASE_EXCEL", "")
allowed_names = set()
if excel_path:
    try:
        if os.path.exists(excel_path):
            df = pd.read_excel(excel_path, sheet_name=0)
            df = df.replace({np.nan: None, pd.NA: None})
            if "Testcase_Name" in df.columns:
                allowed_names = set(df["Testcase_Name"].dropna().astype(str))
                print(f"Read {len(allowed_names)} test case names from {excel_path}")
            else:
                print(
                    "Warning: No Testcase_Name column in the workbook. Running all .pt files."
                )
        else:
            print(
                f"Warning: Excel file not found: {excel_path}. Running all .pt files."
            )
    except Exception as e:
        print(f"Warning: Failed to read the workbook ({e}). Running all .pt files.")
else:
    print(f"TEST_CASE_EXCEL is unset. Running all .pt files in {pt_dir}.")

# 生成所有的组合，并转换为字典列表
TESTCASE_FILES = []
if _single_case_path:
    if not os.path.isfile(_single_case_path):
        raise pytest.UsageError(
            f"COMPRESSOR_TESTCASE_PATH points to a missing file: {_single_case_path}"
        )
    print(f"Isolated mode. Running only: {_single_case_path}")
    TESTCASE_FILES.append(_single_case_path)
elif not os.path.isdir(pt_dir):
    raise pytest.UsageError(f"Test data directory does not exist: {pt_dir}")
else:
    pt_files = [f for f in os.listdir(pt_dir) if f.endswith(".pt")]
    # 固定文件枚举顺序，保证同一目录重跑时参数化/报告顺序稳定
    pt_files.sort()
    if not pt_files:
        raise pytest.UsageError(f"No .pt files found in {pt_dir}")
    if allowed_names:
        pt_files = [f for f in pt_files if Path(f).stem in allowed_names]
        if not pt_files:
            raise pytest.UsageError(
                f"No .pt files matched the Excel test case names in {pt_dir}"
            )
    print(f"Found {len(pt_files)} test case files")
    for pt_file in pt_files:
        TESTCASE_FILES.append(os.path.join(pt_dir, pt_file))


def compressor(testcase_files):  # 初始化参数和tensor
    (
        cpu_result,
        kv_mask_result,
        npu_result,
        cpu_kv_state,
        mask_cpu_kv_state,
        cpu_score_state,
        mask_cpu_score_state,
        state_cache,
        params,
    ) = compressor_pt_loadprocess.test_compressor_process(testcase_files, device_id=0)
    if npu_result is not None:
        cpu_kv_state_update = cpu_kv_state[mask_cpu_kv_state]
        cpu_kv_state_origin = cpu_kv_state[~mask_cpu_kv_state]
        cpu_score_state_update = cpu_score_state[mask_cpu_score_state]
        cpu_score_state_origin = cpu_score_state[~mask_cpu_score_state]
        data_type = str(npu_result.dtype).replace("torch.", "")
        print(
            "--------------------------------------------------------------check result-------------------------------------------------------------"
        )
        result_percent, result = check_result(
            cpu_result[kv_mask_result].to(torch.float32),
            npu_result.cpu()[kv_mask_result].to(torch.float32),
            data_type,
        )
        print(
            "--------------------------------------------------------------check kv state update-------------------------------------------------------------"
        )
        kv_state_result_percent, kv_state_result = check_result(
            cpu_kv_state_update.to(torch.float32),
            state_cache.cpu()[:, :, : state_cache.shape[2] // 2][mask_cpu_kv_state].to(
                torch.float32
            ),
            data_type,
        )
        print(
            "--------------------------------------------------------------check score state update-------------------------------------------------------------"
        )
        score_state_result_percent, score_state_result = check_result(
            cpu_score_state_update.to(torch.float32),
            state_cache.cpu()[:, :, state_cache.shape[2] // 2 :][
                mask_cpu_score_state
            ].to(torch.float32),
            data_type,
        )
        print(
            "--------------------------------------------------------------check kv state origin-------------------------------------------------------------"
        )
        kv_state_origin_result_percent, kv_state_origin_result = check_result(
            cpu_kv_state_origin.to(torch.float32),
            state_cache.cpu()[:, :, : state_cache.shape[2] // 2][~mask_cpu_kv_state].to(
                torch.float32
            ),
            data_type,
            0.0,
        )
        print(
            "--------------------------------------------------------------check score state origin-------------------------------------------------------------"
        )
        score_state_origin_result_percent, score_state_origin_result = check_result(
            cpu_score_state_origin.to(torch.float32),
            state_cache.cpu()[:, :, state_cache.shape[2] // 2 :][
                ~mask_cpu_score_state
            ].to(torch.float32),
            data_type,
            0.0,
        )
    else:
        result = "Failed"
        result_percent = 0
        kv_state_result = "Failed"
        kv_state_result_percent = 0
        score_state_result = "Failed"
        score_state_result_percent = 0
        kv_state_origin_result = "Failed"
        kv_state_origin_result_percent = 0
        score_state_origin_result = "Failed"
        score_state_origin_result_percent = 0

    row_data = {
        "Testcase_Name": Path(testcase_files).stem,
        "batch_size": params[0],
        "hidden_size": params[1],
        "Seq_len": params[2],
        "head_dim": params[3],
        "block_size": params[4],
        "cmp_ratio": params[5],
        "coff": params[6],
        "start_p": params[7],
        "cache_mode": params[8],
        "layout_x": params[9],
        "data_type": params[10],
        "cu_seqlens": params[11],
        "seqused": params[12],
        "start_pos": params[13],
        "x_datarange": params[14],
        "wkv_datarange": params[15],
        "wgate_datarange": params[16],
        "ape_datarange": params[17],
        "kv_state_datarange": params[18],
        "score_state_datarange": params[19],
        "result": result,
        "result_percent": result_percent,
        "kv_state_update": kv_state_result,
        "kv_state_update_percent": kv_state_result_percent,
        "score_state_update": score_state_result,
        "score_state_update_percent": score_state_result_percent,
        "kv_state_origin": kv_state_origin_result,
        "kv_state_origin_percent": kv_state_origin_result_percent,
        "score_state_origin": score_state_origin_result,
        "score_state_origin_percent": score_state_origin_result_percent,
    }

    # 检查文件是否存在
    result_path.parent.mkdir(parents=True, exist_ok=True)
    if result_path.exists():
        # 读取现有数据
        df = pd.read_excel(result_path)

        # 检查列名是否一致
        if set(df.columns) != set(row_data.keys()):
            print("Warning: Variable names do not match the Excel column names.")
            print(f"Excel columns: {list(df.columns)}")
            print(f"Variable names: {list(row_data.keys())}")
            print("Check the variable names or the Excel file.")
            return False

        # 追加新行
        new_df = pd.DataFrame([row_data])
        df = pd.concat([df, new_df], ignore_index=True)
    else:
        # 文件不存在，创建新的DataFrame
        df = pd.DataFrame([row_data])

    # 保存到Excel
    df.to_excel(result_path, index=False)


@pytest.mark.ci
@pytest.mark.parametrize("testcase_files", TESTCASE_FILES)
def test_compressor(testcase_files):  # 初始化参数和tensor
    if _is_isolated_mode:
        # 批量隔离模式：shell 层已通过独立 pytest 进程提供进程隔离，内部使用线程池即可
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            futures = executor.submit(compressor, testcase_files)
            for future in concurrent.futures.as_completed([futures]):
                try:
                    result = future.result()
                except Exception as e:
                    pytest.fail(f"Test case failed in the worker thread: {e}")
    else:
        # 非隔离模式（直接 pytest）：使用子进程隔离，防止单条用例崩溃影响整体
        with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
            future1 = executor.submit(compressor, testcase_files)
            for future in concurrent.futures.as_completed([future1]):
                try:
                    result = future.result()
                except Exception as e:
                    pytest.fail(f"Test case failed in the child process: {e}")
