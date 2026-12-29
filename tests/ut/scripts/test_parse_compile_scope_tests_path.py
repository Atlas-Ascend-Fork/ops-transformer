#!/usr/bin/env python3
# coding: utf-8
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile-scope selection keeps op-local tests in scope for the ST gate."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "cmake/scripts/parse_compile_scope.py"


class ParseCompileScopeTestsPathTests(unittest.TestCase):
    def run_scope(self, lines, soc="ascend910b"):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            fh.write("\n".join(lines) + "\n")
            path = fh.name
        try:
            run = subprocess.run(
                [sys.executable, str(SCRIPT), "-f", path, "--soc", soc],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        finally:
            Path(path).unlink(missing_ok=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return run.stdout.strip()

    def test_op_local_test_assets_pull_operator_into_scope(self):
        for soc in ("ascend910b", "ascend910_93", "ascend950"):
            with self.subTest(soc=soc):
                out = self.run_scope(
                    [
                        "attention/chunk_gated_delta_rule/tests/assets/testcase/"
                        "chunk_gated_delta_rule_stc.csv"
                    ],
                    soc,
                )
                self.assertEqual(out, "chunk_gated_delta_rule;")

    def test_repo_level_tests_and_docs_do_not_pull_operator_into_scope(self):
        out = self.run_scope(
            [
                "tests/compile_scope_whitelist.yaml",
                "attention/chunk_gated_delta_rule/docs/design.md",
            ]
        )
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
