# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

script = Path(__file__).resolve().parents[2] / "util" / "modify_gen_aclnn.py"
spec = importlib.util.spec_from_file_location("modify_gen_aclnn", script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SOURCE = '#include "foo_op_resource.h"\n#define foo_RESOURCES 1\n\nnamespace op {\n}\n'
EXPECTED = (
    '#include "op_resource.h"\n'
    "#define AUTO_GEN_OP_RESOURCE(foo) 1\n"
    "\n"
    "EXTERN_OP_RESOURCE(foo)\n"
    "namespace op {\n"
    "}\n"
)


class ModifyGenAclnnTest(unittest.TestCase):
    def make_build_dir(self, root):
        autogen = Path(root) / "autogen"
        autogen.mkdir()
        source = autogen / "aclnn_test.cpp"
        source.write_text(SOURCE, encoding="utf-8")
        return source

    def test_rewrite_and_idempotent(self):
        with tempfile.TemporaryDirectory() as root:
            source = self.make_build_dir(root)
            module.modify_gen_aclnn(root)
            self.assertEqual(source.read_text(encoding="utf-8"), EXPECTED)
            module.modify_gen_aclnn(root)
            self.assertEqual(source.read_text(encoding="utf-8"), EXPECTED)

    def test_retry_after_replace_failure(self):
        with tempfile.TemporaryDirectory() as root:
            source = self.make_build_dir(root)
            with mock.patch.object(
                module.os, "replace", side_effect=OSError("injected failure")
            ):
                with self.assertRaises(OSError):
                    module.modify_gen_aclnn(root)
            self.assertEqual(source.read_text(encoding="utf-8"), SOURCE)
            self.assertEqual(
                [p.name for p in source.parent.iterdir()], ["aclnn_test.cpp"]
            )
            module.modify_gen_aclnn(root)
            self.assertEqual(source.read_text(encoding="utf-8"), EXPECTED)


if __name__ == "__main__":
    unittest.main()
