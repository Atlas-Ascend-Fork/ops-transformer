# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Internal helpers for user-facing MoonEP DSL error messages.

Call sites preserve ValueError / TypeError / RuntimeError / CommError
so existing ``except`` clauses remain compatible.
"""

from __future__ import annotations


def _moonep_error(problem: str, fix: str = "") -> str:
    """Return a trimmed, period-terminated MoonEP error problem statement."""
    problem = str(problem).strip()
    if not problem.endswith("."):
        problem += "."
    fix = str(fix).strip()
    if not fix.endswith("."):
        fix += "."
    return f"{problem}"
