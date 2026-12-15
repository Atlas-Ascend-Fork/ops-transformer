#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Shared shell command execution helper for build scripts."""

import logging as log
import os
import signal
import subprocess
import threading

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PROCESSES = set()
_SHUTTING_DOWN = False


def _kill_process(ps):
    if ps.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(ps.pid, signal.SIGKILL)
            return
        except OSError:
            pass
    try:
        ps.kill()
    except OSError:
        pass


def terminate_active_processes():
    """Kill all shell_exec children, including their process groups."""
    global _SHUTTING_DOWN
    with _ACTIVE_LOCK:
        _SHUTTING_DOWN = True
        processes = list(_ACTIVE_PROCESSES)
    for ps in processes:
        _kill_process(ps)


def shell_exec(cmd, shell=False, timeout=180):
    global _SHUTTING_DOWN
    ps = None
    try:
        with _ACTIVE_LOCK:
            if _SHUTTING_DOWN:
                raise RuntimeError("shell_exec interrupted")
            ps = subprocess.Popen(cmd, shell=shell, start_new_session=True)
            _ACTIVE_PROCESSES.add(ps)
        ps.communicate(timeout=timeout)
        if ps.returncode != 0:
            raise RuntimeError(
                f"command failed with return code {ps.returncode}: {cmd}"
            )
    except BaseException as e:
        log.error(f"shell_exec error: {e}")
        if ps is not None:
            _kill_process(ps)
            ps.communicate()
        if isinstance(e, (KeyboardInterrupt, RuntimeError)):
            raise
        raise RuntimeError(f"shell_exec failed: {e}") from e
    finally:
        if ps is not None:
            with _ACTIVE_LOCK:
                _ACTIVE_PROCESSES.discard(ps)
