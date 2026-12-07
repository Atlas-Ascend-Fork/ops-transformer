# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent / "norm_rope_concat_grad_data/compare_data.py"
NAMES = [
    "gradQuery",
    "gradKey",
    "gradValue",
    "gradEncoderQuery",
    "gradEncoderKey",
    "gradEncoderValue",
]
SIZES = [2 * 32 * length * 64 for length in [4, 8, 8, 16, 32, 32]]


@pytest.mark.parametrize("corrupt", [None, *NAMES, "all"])
def test_comparator_retains_every_output_failure(tmp_path, corrupt):
    # 复用 test_case_fp32_001 的形状。
    for name, size in zip(NAMES, SIZES):
        golden = np.zeros(size, dtype=np.float32)
        golden.tofile(tmp_path / f"golden_{name}.bin")
        actual = golden.copy()
        if corrupt in (name, "all"):
            actual[0] = 1
        actual.tofile(tmp_path / f"{name}.bin")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "2",
            "32",
            "64",
            "4",
            "8",
            "16",
            "32",
            "float32",
            "0",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (0 if corrupt is None else 2), (
        result.stdout + result.stderr
    )
    # The comparator should continue evaluating all outputs after a mismatch.
    if corrupt == "all":
        for name in NAMES:
            assert f"name:{name}," in result.stdout
