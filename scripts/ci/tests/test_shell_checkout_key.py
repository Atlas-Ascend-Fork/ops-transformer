# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

util_dir = Path(__file__).resolve().parents[2] / "util"
sys.path.insert(0, str(util_dir))
spec = importlib.util.spec_from_file_location(
    "build_opp_kernel_static", util_dir / "build_opp_kernel_static.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ShellCheckoutKeyTest(unittest.TestCase):
    def test_cat_failure_raises(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(RuntimeError):
                module.shell_checkout_key_func(root, "foo")

    def test_reads_symbol(self):
        with tempfile.TemporaryDirectory() as root:
            symbol_file = Path(root) / "symbols.txt"
            symbol_file.write_text("a b c d e f g _ZN3Foo3barEv\n", encoding="utf-8")
            self.assertEqual(
                module.shell_checkout_key_func(str(symbol_file), "Foo"),
                "Foo::bar()\n",
            )


if __name__ == "__main__":
    unittest.main()
