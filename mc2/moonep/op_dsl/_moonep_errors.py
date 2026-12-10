# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""User-facing exception messages for the MoonEP DSL operators.

Every exception raised by the MoonEP DSL layer goes through the internal
:func:`_moonep_error` helper (not part of the public MoonEP API)
so the message consistently states what went wrong (with the offending values
when known) and how to fix it:

    Unsupported grad_dtype 'fp64'; ... How to fix: Pass grad_dtype='bf16' ...

The original exception types (ValueError / TypeError / RuntimeError /
CommError) are preserved, so existing ``except`` clauses keep working.
"""

from __future__ import annotations


def _moonep_error(problem: str, fix: str) -> str:
    problem = str(problem).strip()
    if not problem.endswith("."):
        problem += "."
    fix = str(fix).strip()
    if not fix.endswith("."):
        fix += "."
    return f"{problem} How to fix: {fix}"
