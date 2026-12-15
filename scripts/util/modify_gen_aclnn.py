#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import sys
import os
import shutil
import tempfile
from pathlib import Path


def search_file(aclnn_cpp):
    op_type = None
    index = 0
    with open(aclnn_cpp, "r") as f:
        for line in f.readlines():
            index = index + 1
            if "_op_resource.h" in line:
                op_type = (
                    line.replace('_op_resource.h"', "")
                    .replace('#include "', "")
                    .strip()
                )
            if "EXTERN_OP_RESOURCE" in line or "namespace op {" in line:
                break
    return (op_type, index)


def _rewrite_aclnn_cpp(aclnn_cpp, op_type, index):
    with open(aclnn_cpp, "r", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    if index < 1 or index > len(lines):
        raise ValueError(f"invalid insertion line {index} for {aclnn_cpp}")
    newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    rewritten = []
    for line in lines:
        line = line.replace(f"{op_type}_op_resource.h", "op_resource.h")
        line = line.replace(f"{op_type}_RESOURCES", f"AUTO_GEN_OP_RESOURCE({op_type})")
        rewritten.append(line)
    rewritten.insert(index - 1, f"EXTERN_OP_RESOURCE({op_type}){newline}")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(aclnn_cpp.parent),
            prefix=f".{aclnn_cpp.name}.",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.writelines(rewritten)
        shutil.copymode(aclnn_cpp, tmp_path)
        os.replace(tmp_path, aclnn_cpp)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def modify_gen_aclnn(build_path):
    auto_gen_cpps = Path(os.path.join(build_path, "autogen")).rglob("aclnn*.cpp")
    for aclnn_cpp in auto_gen_cpps:
        (op_type, index) = search_file(aclnn_cpp)
        if op_type:
            _rewrite_aclnn_cpp(aclnn_cpp, op_type, index)
    return


if __name__ == "__main__":
    modify_gen_aclnn(sys.argv[1])
