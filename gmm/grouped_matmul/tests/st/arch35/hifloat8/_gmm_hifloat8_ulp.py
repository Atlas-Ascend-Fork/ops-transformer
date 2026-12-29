# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Opt-in TTK precision policy for GroupedMatmul HiFloat8 outputs.

The leading underscore keeps this file out of TTK's recursive plugin discovery.
Pass the file explicitly with --plugin and select only HiFloat8 output cases.
"""

import logging
from functools import lru_cache
from pathlib import Path
from runpy import run_path

import numpy as np


TESTS_DIR_DEPTH = 3
HIFLOAT8_CODE_COUNT = np.iinfo(np.uint8).max + 1
MAX_HIFLOAT8_ULP = 1
PERCENT_SCALE = 100

_REFERENCE = run_path(
    str(Path(__file__).resolve().parents[TESTS_DIR_DEPTH] / "assets/gmm_reference.py")
)
__spec__ = {
    "aclnnGroupedMatmulV5": "GroupedMatmulHiFloat8AclnnTestSpec",
    "torch_npu.npu_grouped_matmul": "GroupedMatmulHiFloat8TorchTestSpec",
}


@lru_cache(maxsize=1)
def _hifloat8_order():
    import en_dtypes

    values = (
        np.arange(HIFLOAT8_CODE_COUNT, dtype=np.uint8)
        .view(en_dtypes.hifloat8)
        .astype(np.float32)
    )
    finite = np.isfinite(values)
    # HiFloat8 codes are not ordered by value. Rank the decoded finite values.
    _, order = np.unique(values[finite], return_inverse=True)
    ranks = np.zeros(HIFLOAT8_CODE_COUNT, dtype=np.int16)
    ranks[finite] = order
    return ranks, finite


def compare_hifloat8(output, expected):
    """Require every finite output to be at most one representable step away."""
    while isinstance(output, (tuple, list)) and len(output) == 1:
        output = output[0]
    while isinstance(expected, (tuple, list)) and len(expected) == 1:
        expected = expected[0]
    actual, golden = np.asarray(output), np.asarray(expected)
    code_types = {"uint8", "hifloat8"}
    if (
        actual.shape != golden.shape
        or actual.dtype.name not in code_types
        or golden.dtype.name not in code_types
    ):
        return {
            "pass": False,
            "precision": 0,
            "error_info": "Expected matching HiFloat8 code tensors",
        }
    actual, golden = actual.view(np.uint8), golden.view(np.uint8)
    ranks, finite = _hifloat8_order()
    both_finite = finite[actual] & finite[golden]
    distance = np.where(
        both_finite,
        np.abs(ranks[actual] - ranks[golden]),
        (MAX_HIFLOAT8_ULP + 1) * (actual != golden),
    )
    bad_count = int(np.count_nonzero(distance > MAX_HIFLOAT8_ULP))
    different_bytes = int(np.count_nonzero(actual != golden))
    max_ulp = int(distance.max(initial=0))
    if different_bytes:
        logging.info(
            "HiFloat8 comparison: max_ulp=%d, over_1_ulp=%d, different_bytes=%d",
            max_ulp,
            bad_count,
            different_bytes,
        )
    return {
        "pass": bad_count == 0,
        "precision": PERCENT_SCALE * (1 - bad_count / max(1, distance.size)),
        "error_info": "HiFloat8 output exceeded one ULP" if bad_count else None,
        "metrics": {
            "max_ulp": max_ulp,
            "over_1_ulp": bad_count,
            "different_bytes": different_bytes,
        },
    }


class GroupedMatmulHiFloat8AclnnTestSpec(_REFERENCE["GroupedMatmulV5TestSpec"]):
    compare = staticmethod(compare_hifloat8)


class GroupedMatmulHiFloat8TorchTestSpec(_REFERENCE["TorchNpuGroupedMatmulTestSpec"]):
    compare = staticmethod(compare_hifloat8)
