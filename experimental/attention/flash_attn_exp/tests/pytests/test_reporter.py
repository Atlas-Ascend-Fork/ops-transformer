# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""reporter._pct 与 CSV record 回归测试。"""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path


def _load_reporter_module(mod_name: str):
    target = Path(__file__).resolve().parent / "core" / "reporter.py"
    spec = importlib.util.spec_from_file_location(mod_name, target)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestReporterPctAndCsv(unittest.TestCase):
    """验证 flash_attn_exp 的 reporter 模块。"""

    def test_pct_edge_cases_and_normal_values(self):
        mod = _load_reporter_module("rep_exp")
        self.assertEqual(mod._pct(None), "")
        self.assertEqual(mod._pct(float("nan")), "")
        self.assertEqual(mod._pct(-0.01), "")
        self.assertEqual(mod._pct(0), "0.0000%")
        self.assertEqual(mod._pct(0.123456), "12.3456%")

    def test_csv_record_with_numeric_and_nan_fail_ratio(self):
        mod = _load_reporter_module("rep_exp_csv")
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "report.csv"
            reporter = mod.Reporter()
            reporter.set_csv(csv_path)
            attn_ok = {"passed": True, "max_abs": 0.001, "fail_ratio": 0.025}
            lse_ok = {"passed": True, "total": 4, "fail_ratio": 0.0}
            res_ok = {"attn": attn_ok, "lse": lse_ok}
            reporter.record("case_ok", res_ok, dtype="fp16")

            nan_val = float("nan")
            attn_nan = {"passed": False, "fail_ratio": nan_val}
            lse_nan = {"passed": False, "total": 4, "fail_ratio": nan_val}
            res_nan = {"attn": attn_nan, "lse": lse_nan}
            reporter.record("case_nan", res_nan, dtype="bf16")
            if reporter._csv_file:
                reporter._csv_file.close()
                reporter._csv_file = None

            with open(csv_path, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["attn_fail_ratio"], "2.5000%")
            self.assertEqual(rows[0]["lse_fail_ratio"], "0.0000%")
            self.assertEqual(rows[1]["attn_fail_ratio"], "")
            self.assertEqual(rows[1]["lse_fail_ratio"], "")


if __name__ == "__main__":
    unittest.main()
