# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compiler options for the arch92 SMLA kernel."""

import contextlib
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path


# fmt: off
_COMPILER_FLAGS = (
    "-Ofast", "-mllvm", "-enable-hiipu-vf-loop-unroll", "-mllvm",
    "-cce-aicore-dcpreload-args=false", "--cce-res-usage")
# fmt: on
_COMPILER_WRAPPER = r"""import sys, subprocess
real, flags = _compiler_config
args = sys.argv[1:]
if args == ['--version']:
    result = subprocess.run([real] + args, capture_output=True, text=True)
    lines = (result.stdout or result.stderr).splitlines()
    if lines:
        lines[0] += ' SMLA flags=' + repr(flags)
    print('\n'.join(lines))
    sys.exit(result.returncode)
if '-c' in args and '-x' in args and 'asc' in args:
    args = list(flags) + [x for x in args if x != '-O3']
sys.exit(subprocess.run([real] + args).returncode)
"""

_COMPILATION_LOCK = threading.RLock()
# Keep compiler overrides stable for factory lookups; binaries are owned by DSL.
_COMPILER_WRAPPERS = {}


def _restore_compilation_environment(old):
    for key, value in old.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@contextlib.contextmanager
def _compilation_environment():
    """Apply SMLA options before the official factory performs its lookup."""
    with _COMPILATION_LOCK:
        # fmt: off
        real_compiler = (
            os.environ.get("CANNBOTDSL_BISHENG_PATH")
            or os.environ.get("CANNBOTDSL_BISHENG")
            or shutil.which("bisheng"))
        # fmt: on
        if not real_compiler:
            raise RuntimeError("Source the CANN environment before compiling")
        real_compiler = str(Path(real_compiler).resolve())
        key = (real_compiler, _COMPILER_FLAGS)
        if key not in _COMPILER_WRAPPERS:
            directory = tempfile.TemporaryDirectory(prefix="cannbot_smla_compiler_")
            wrapper = Path(directory.name) / "bisheng-wrapper"
            wrapper_code = _COMPILER_WRAPPER.replace("_compiler_config", repr(key), 1)
            wrapper.write_text("#!" + sys.executable + "\n" + wrapper_code)
            wrapper.chmod(0o755)
            _COMPILER_WRAPPERS[key] = (directory, wrapper)
        _, wrapper = _COMPILER_WRAPPERS[key]
        # fmt: off
        settings = {
            "CANNBOTDSL_BISHENG_PATH": str(wrapper),
            "CANNBOTDSL_NPU_ARCH": "dav-9201",
            "CANNBOTDSL_AUTO_BUFFER_SYNC": "1",
            "CANNBOTDSL_BARALL": "0",
            "CANNBOTDSL_DEBUG_ASC_SYNC": ""}
        # fmt: on
        old = {key: os.environ.get(key) for key in settings}
        os.environ.update(settings)
        try:
            yield
        finally:
            _restore_compilation_environment(old)
