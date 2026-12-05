# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU reference and output validation for TTK cross-checks."""

import numpy as np

from .golden import mixed_reference

TOLERANCE = {
    dtype: {"standard": "cross_check", "level": "L2"}
    for dtype in ("float16", "bfloat16", "float32")
}


class TorchReference:
    def __call__(
        self,
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        **kwargs,
    ):
        if query.device.type != "cpu":
            raise ValueError(
                f"third-party reference requires CPU inputs, got {query.device}"
            )
        return mixed_reference(
            query,
            key,
            value,
            sparse_indices,
            scale_value,
            key_quant_mode,
            value_quant_mode,
            **kwargs,
        ).to(query.dtype)


def pre_compare(*outputs):
    """Validate the attention slot and leave NaN/Inf matching to TTK L2."""
    if len(outputs) != 2:
        raise ValueError("expected 1 target and 1 golden outputs")
    actual, expected = outputs
    if actual is None or expected is None:
        raise ValueError("output 0 is missing")
    actual_shape, expected_shape = np.shape(actual), np.shape(expected)
    if actual_shape != expected_shape:
        raise ValueError(f"output 0 shape mismatch: {actual_shape} vs {expected_shape}")
    return outputs
