# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the Engram kernel guards and OOM registration with a recording AscendC test double."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class EngramBoundsTest(unittest.TestCase):
    def test_kernel_guards_and_oom_registration(self):
        fixtures = Path(__file__).resolve().parent / "engram"
        headers = fixtures.parents[2] / "moe" / "op_kernel"
        with tempfile.TemporaryDirectory() as work:
            shutil.copyfile(
                fixtures / "engram_kernel_operator_stub.h",
                Path(work) / "kernel_operator.h",
            )
            binary = Path(work) / "engram_bounds"
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-DASCENDC_OOM=1",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    work,
                    "-I",
                    str(headers),
                    str(fixtures / "test_engram_bounds.cpp"),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
