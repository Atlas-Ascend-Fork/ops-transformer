# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import os
import shlex
import tempfile
import threading
import time
import unittest
from pathlib import Path

script = Path(__file__).resolve().parents[2] / "util" / "shell_exec_utils.py"


def load_module():
    spec = importlib.util.spec_from_file_location("shell_exec_utils_under_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def is_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class ShellExecUtilsTest(unittest.TestCase):
    def setUp(self):
        self.module = load_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def wait_dead(self, pid):
        deadline = time.time() + 3
        while time.time() < deadline:
            if not is_alive(pid):
                return
            time.sleep(0.05)
        self.assertFalse(is_alive(pid), f"process {pid} is still alive")

    def test_nonzero_exit_raises_runtime_error(self):
        with self.assertRaises(RuntimeError):
            self.module.shell_exec(["bash", "-c", "exit 7"])

    def test_timeout_kills_process_group(self):
        pid_file = self.dir / "pid"
        child_file = self.dir / "child_pid"
        command = (
            f"echo $$ > {shlex.quote(str(pid_file))}; "
            f"sleep 30 & echo $! > {shlex.quote(str(child_file))}; wait"
        )
        with self.assertRaises(RuntimeError):
            self.module.shell_exec(["bash", "-c", command], timeout=1.0)
        self.wait_dead(int(pid_file.read_text()))
        self.wait_dead(int(child_file.read_text()))

    def test_terminate_kills_active_process(self):
        pid_file = self.dir / "pid"
        command = f"echo $$ > {shlex.quote(str(pid_file))}; sleep 30"

        def worker():
            try:
                self.module.shell_exec(["bash", "-c", command])
            except RuntimeError:
                pass

        thread = threading.Thread(target=worker)
        thread.start()
        deadline = time.time() + 3
        while time.time() < deadline and not pid_file.exists():
            time.sleep(0.05)
        self.assertTrue(pid_file.exists())
        self.module.terminate_active_processes()
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.wait_dead(int(pid_file.read_text()))

    def test_terminate_blocks_new_commands(self):
        marker = self.dir / "marker"
        self.module.terminate_active_processes()
        with self.assertRaises(RuntimeError):
            self.module.shell_exec(["bash", "-c", f"touch {shlex.quote(str(marker))}"])
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
