# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from typing import List, Optional, Tuple

import torch
from torch.library import impl
from cann_ops_transformer.op_builder import OpBuilder, get_as_library


_HIFLOAT4_BLOCK_SIZE = 64
_HIFLOAT4_PER_BYTE = 2


def _validate(
    x, cos, sin, scale, y_dtype, round_mode, rotary_mode, partial_slice, scale_alg
):
    if y_dtype not in (0, 1):
        raise ValueError("y_dtype must be 0 (HiFloat8) or 1 (HiFloat4).")
    if scale_alg not in (0, 1):
        raise ValueError("scale_alg must be 0 (mse_first) or 1 (unbiased).")
    if y_dtype == 0 and scale_alg != 0:
        raise ValueError(
            "scale_alg=1 (unbiased) is only supported when y_dtype=1 (HiFloat4)."
        )
    if rotary_mode not in (0, 1, 2, 3):
        raise ValueError("rotary_mode must be 0, 1, 2 or 3.")
    if y_dtype == 1 and rotary_mode not in (0, 1):
        raise ValueError("HiFloat4 requires rotary_mode=0 (half) or 1 (interleave).")
    if round_mode not in ("", "round", "hybrid"):
        raise ValueError("round_mode must be empty, 'round' or 'hybrid'.")
    if x.dim() != 4 or cos.dim() != 4 or sin.dim() != 4:
        raise ValueError("x, cos and sin must be 4D tensors.")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x must have dtype float16, bfloat16 or float32.")
    if cos.dtype != x.dtype or sin.dtype != x.dtype:
        raise ValueError("x, cos and sin must have the same dtype.")
    if cos.shape != sin.shape:
        raise ValueError("cos and sin must have the same shape.")
    if any(size <= 0 for size in x.shape):
        raise ValueError("x must have positive dimensions.")
    d = x.size(-1)
    bounds = partial_slice or (0, d if y_dtype == 1 else 0)
    if len(bounds) != 2:
        raise ValueError("partial_slice must be empty or contain [start, end].")
    start, end = bounds
    no_rope = start == end
    divisor = 4 if rotary_mode == 2 else 2
    if not (0 <= start <= end <= d <= 1024) or (not no_rope and end != d):
        raise ValueError(
            "partial_slice must be empty within [0, D] or satisfy 0 <= start < end == D <= 1024."
        )
    if y_dtype == 1 and (
        no_rope or d % _HIFLOAT4_BLOCK_SIZE or start % _HIFLOAT4_BLOCK_SIZE
    ):
        raise ValueError(
            "HiFloat4 requires a nonempty rotary slice and D and slice start divisible by 64."
        )
    if not no_rope and (d % divisor != 0 or (end - start) % divisor != 0):
        raise ValueError(f"D and rotary slice length must be divisible by {divisor}.")
    if not no_rope and cos.size(-1) != end - start:
        raise ValueError("cos/sin last dimension must equal the rotary slice length.")
    if not no_rope:
        if any(size <= 0 for size in cos.shape):
            raise ValueError(
                "cos and sin must have positive dimensions for a nonempty rotary slice."
            )
        for actual, expected in zip(cos.shape[:3], x.shape[:3]):
            if actual != 1 and actual != expected:
                raise ValueError("cos/sin leading dimensions must broadcast to x.")
    if y_dtype == 1:
        if cos.shape[:3] not in (x.shape[:3], (1, 1, 1)) and (
            cos.size(0) != x.size(0) or cos.size(2) != 1
        ):
            raise ValueError(
                "HiFloat4 requires cos/sin in BSND, 111D, B11D or BS1D layout."
            )
    if scale is not None and (scale.dtype != torch.float32 or scale.numel() != 1):
        raise ValueError("scale must be a single-element FP32 tensor.")


class PartialRotaryMulQuantOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("partial_rotary_mul_quant", category="posembedding")

    def sources(self):
        return ["csrc/posembedding/partial_rotary_mul_quant.cpp"]

    def schema(self):
        return (
            "partial_rotary_mul_quant(Tensor x, Tensor cos, Tensor sin, "
            "Tensor? scale=None, int y_dtype=0, int quant_mode=0, "
            'str round_mode="round", int axis=-1, int rotary_mode=0, '
            "int[]? partial_slice=None, int scale_alg=0) -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def partial_rotary_mul_quant_meta(
            x,
            cos,
            sin,
            scale=None,
            y_dtype=0,
            quant_mode=0,
            round_mode="round",
            axis=-1,
            rotary_mode=0,
            partial_slice=None,
            scale_alg=0,
        ):
            _validate(
                x,
                cos,
                sin,
                scale,
                y_dtype,
                round_mode,
                rotary_mode,
                partial_slice,
                scale_alg,
            )
            if y_dtype == 1:
                leading = x.shape[:-1]
                d = x.size(-1)
                return (
                    x.new_empty((*leading, d // _HIFLOAT4_PER_BYTE), dtype=torch.uint8),
                    x.new_empty(
                        (*leading, d // _HIFLOAT4_BLOCK_SIZE, 1), dtype=torch.float32
                    ),
                )
            return (
                x.new_empty(x.shape, dtype=torch.uint8),
                x.new_empty((0,), dtype=torch.float32),
            )


partial_rotary_mul_quant_op_builder = PartialRotaryMulQuantOpBuilder()
partial_rotary_mul_quant_op_builder._ensure_initialized()
# Compile before Dynamo tracing or ACL graph capture begins.
partial_rotary_mul_quant_op_builder.load()


@impl(get_as_library(), partial_rotary_mul_quant_op_builder.name, "PrivateUse1")
def _partial_rotary_mul_quant(
    x,
    cos,
    sin,
    scale=None,
    y_dtype=0,
    quant_mode=0,
    round_mode="round",
    axis=-1,
    rotary_mode=0,
    partial_slice=None,
    scale_alg=0,
):
    return partial_rotary_mul_quant_op_builder.load().partial_rotary_mul_quant(
        x,
        cos,
        sin,
        scale,
        y_dtype,
        quant_mode,
        round_mode,
        axis,
        rotary_mode,
        partial_slice or [],
        scale_alg,
    )


def partial_rotary_mul_quant(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    y_dtype: int = 0,
    quant_mode: int = 0,
    round_mode: str = "round",
    axis: int = -1,
    rotary_mode: int = 0,
    partial_slice: Optional[List[int]] = None,
    scale_alg: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply partial RoPE and quantize the full result to HiFloat8 or HiFloat4.

    x, cos and sin are 4D FP16, BF16 or FP32 tensors with matching dtypes.
    For a nonempty [start, end) slice, end equals D (x's last dimension,
    at most 1024), and the last dimension of cos and sin equals end - start.

    y_dtype=0 selects HiFloat8 on Ascend950/Ascend960DT. An omitted or empty
    partial_slice skips RoPE, as does any [start, start] slice. For other slices, cos and sin
    broadcast over the leading dimensions of x. rotary_mode supports 0 (half),
    1 (interleave), 2 (quarter) and 3 (interleave-half). D and the slice length
    must be multiples of 2, or 4 for quarter mode. A supplied single-element
    FP32 scale multiplies the entire result. round_mode accepts an empty string,
    'round' or 'hybrid'. Outputs are uint8 with shape x.shape and an empty FP32
    tensor with shape (0,).

    y_dtype=1 selects HiFloat4 on Ascend960DT. An omitted or empty
    partial_slice uses [0, D]. Explicit slices must be nonempty, with D and
    start divisible by 64. rotary_mode supports 0 and 1. For BSND x, cos and
    sin support BSND, 111D, B11D and BS1D leading layouts. Outputs are packed
    uint8 of shape (*x.shape[:-1], D // 2) and HiFloat4 scale storage carried
    as FP32 of shape (*x.shape[:-1], D // 64, 1). The HiFloat4 kernel ignores
    the optional input scale and round_mode.

    scale_alg selects the HiFloat4 scale-halving thresholds: 0 (mse_first, the
    default) uses 4 and 2 and minimizes MSE; 1 (unbiased) uses 3.75 and 1.875
    and is recommended for training. scale_alg must be 0 when y_dtype=0 (HiFloat8);
    passing 1 with HiFloat8 raises an error.

    quant_mode and axis are retained for ACLNN compatibility. This inference
    operator does not implement backward.
    """
    return torch.ops.cann_ops_transformer.partial_rotary_mul_quant(
        x,
        cos,
        sin,
        scale,
        y_dtype,
        quant_mode,
        round_mode,
        axis,
        rotary_mode,
        partial_slice,
        scale_alg,
    )
