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

"""Compile the MLA pybind signatures against the installed Torch and torch_npu headers.

Run with PyTorch 2.16 and the matching torch_npu to exercise the removal of
c10::string_view. No NPU, model weights or installed operator wheel are needed.
"""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _include_dir(package):
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.origin:
        pytest.skip(f"{package} headers are required")
    return Path(spec.origin).parent / "include"


@pytest.mark.parametrize(
    "name",
    [
        "quant_flash_mla",
        "sparse_flash_mla",
        "sparse_flash_mla_grad",
        "mixed_quant_sparse_flash_mla",
        "quant_sparse_flash_mla",
    ],
)
def test_mla_torch_extension_compiles(name):
    sdk = os.getenv("ASCEND_HOME_PATH")
    compiler = shutil.which(os.getenv("CXX", "c++"))
    if not sdk or not compiler:
        pytest.skip("Requires the CANN SDK and a C++20 compiler")

    torch = _include_dir("torch")
    npu = _include_dir("torch_npu")
    # Search the toolkit before torch_npu's bundled ACL headers, as OpBuilder does.
    includes = [
        torch,
        torch / "torch/csrc/api/include",
        Path(sysconfig.get_path("include")),
        Path(sdk) / "include",
        Path(sdk) / "include/aclnnop",
        ROOT / "torch_extension/cann_ops_transformer/common",
        npu,
        npu / "third_party/hccl/inc",
        npu / "third_party/acl/inc",
        npu / "third_party/op-plugin",
    ]
    src = ROOT / "attention" / name / "torch_extension/csrc" / f"{name}.cpp"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-fsyntax-only",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            f"-DTORCH_EXTENSION_NAME={name}",
            *(f"-I{path}" for path in includes),
            str(src),
        ],
        check=True,
        timeout=180,
    )
