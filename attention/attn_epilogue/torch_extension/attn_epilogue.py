# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from collections import OrderedDict
import threading

import torch
from torch.library import impl

from cann_ops_transformer.op_builder import get_as_library

SCRATCH_LOCK = threading.RLock()
_SCRATCH = OrderedDict()
_CACHE_LIMIT = 8


def _projection_shape(x, woa, wob, descale_woa, descale_wob):
    """Validate the documented weight/scale contract and return the dispatch metadata.

    Only rank, shape and dtype are inspected; device, stride and private-format
    scans stay out of the entry so valid calls keep the same graph path.  The
    checks are required because the failing inputs are byte-identical to valid
    ones: ``bool``/``int8`` scales are one byte like E8M0, a 2-D ND weight
    satisfies the numel view, and NZ-ordered scales fit the ND view as well.
    """
    from .op_dsl.attn_epilogue import DIM, F, HEAD_DIM, MX_DIVISOR, O_LORA

    if x.ndim != 3 or x.shape[1] not in (8, 16, 64) or x.shape[2] != HEAD_DIM:
        raise ValueError("x must have shape (T>=1, H, 512), H in (8, 16, 64)")
    t, heads, _ = x.shape
    if t < 1:
        raise ValueError("x must have shape (T>=1, H, 512), H in (8, 16, 64)")
    ng = heads // 8
    k2 = ng * O_LORA

    if woa.dtype != torch.float8_e4m3fn:
        raise TypeError("woa must be float8_e4m3fn")
    if wob.dtype != torch.float8_e4m3fn:
        raise TypeError("wob must be float8_e4m3fn")
    if descale_woa.dtype != torch.float8_e8m0fnu:
        raise TypeError("descale_woa must be float8_e8m0fnu")
    if descale_wob.dtype != torch.float8_e8m0fnu:
        raise TypeError("descale_wob must be float8_e8m0fnu")

    if tuple(woa.shape) == (ng, F, O_LORA):
        first_nz = True
    elif tuple(woa.shape) == (ng, O_LORA, F):
        first_nz = False
    else:
        raise ValueError(
            f"woa must be ({ng}, {O_LORA}, {F}) for ND or ({ng}, {F}, {O_LORA}) "
            f"for NZ weights, got {tuple(woa.shape)}"
        )
    if tuple(wob.shape) == (k2, DIM):
        second_nz = True
    elif tuple(wob.shape) == (DIM, k2):
        second_nz = False
    else:
        raise ValueError(
            f"wob must be ({DIM}, {k2}) for ND or ({k2}, {DIM}) for NZ weights, "
            f"got {tuple(wob.shape)}"
        )

    want_woa_scale = (
        (ng, F // MX_DIVISOR, O_LORA, 2)
        if first_nz
        else (ng, O_LORA, F // MX_DIVISOR, 2)
    )
    if tuple(descale_woa.shape) != want_woa_scale:
        raise ValueError(
            "descale_woa must be "
            f"({ng}, {O_LORA}, {F // MX_DIVISOR}, 2) for ND weights or "
            f"({ng}, {F // MX_DIVISOR}, {O_LORA}, 2) for NZ weights, "
            f"got {tuple(descale_woa.shape)}"
        )
    want_wob_scale = (
        (k2 // MX_DIVISOR, DIM, 2) if second_nz else (DIM, k2 // MX_DIVISOR, 2)
    )
    if tuple(descale_wob.shape) != want_wob_scale:
        raise ValueError(
            "descale_wob must be "
            f"({DIM}, {k2 // MX_DIVISOR}, 2) for ND weights or "
            f"({k2 // MX_DIVISOR}, {DIM}, 2) for NZ weights, "
            f"got {tuple(descale_wob.shape)}"
        )
    return t, ng, first_nz, second_nz


def _get_scratch(device, t, capture, ng, m):
    """Reuse four byte workspaces per device/stream/shape; capture allocates in its graph pool."""
    from .op_dsl.attn_epilogue import F, O_LORA

    stream = torch.npu.current_stream(device)
    key = (device, stream.npu_stream, t, ng, m)
    # Capture gets graph-pool storage, independent of eager calls and other graphs.
    with SCRATCH_LOCK:
        if not capture and key in _SCRATCH:
            _SCRATCH.move_to_end(key)
            return _SCRATCH[key]
        k = ng * O_LORA
        rows = ng * m
        specs = [
            ((rows, F), torch.uint8),
            ((rows, F // 32), torch.uint8),
            ((m, k), torch.uint8),
            ((m, k // 32), torch.uint8),
        ]
        buffers = tuple(
            torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs
        )
        if not capture:
            _SCRATCH[key] = buffers
            if len(_SCRATCH) > _CACHE_LIMIT:
                _SCRATCH.popitem(last=False)
        return buffers


get_as_library().define(
    "attn_epilogue("
    "Tensor x, Tensor woa, Tensor wob, Tensor descale_woa, Tensor descale_wob, "
    "Tensor rope_sin, Tensor rope_cos) -> Tensor"
)


@impl(get_as_library(), "attn_epilogue", "Meta")
def _attn_epilogue_meta(x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos):
    from .op_dsl.attn_epilogue import DIM

    del rope_sin, rope_cos
    t, _, _, _ = _projection_shape(x, woa, wob, descale_woa, descale_wob)
    return torch.empty((t, DIM), dtype=torch.bfloat16, device="meta")


@impl(get_as_library(), "attn_epilogue", "PrivateUse1")
def _attn_epilogue_npu(
    x: torch.Tensor,
    woa: torch.Tensor,
    wob: torch.Tensor,
    descale_woa: torch.Tensor,
    descale_wob: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
) -> torch.Tensor:
    """NPU implementation; reached through the dispatcher, see ``attn_epilogue``."""
    from .op_dsl.attn_epilogue import (
        DIM,
        F,
        MX_DIVISOR,
        O_LORA,
        _get_compiled,
        core_budget,
        padded_tokens,
    )

    t, ng, first_nz, second_nz = _projection_shape(
        x, woa, wob, descale_woa, descale_wob
    )
    block_num = core_budget()
    m = padded_tokens(t, ng, first_nz, second_nz, block_num)
    with torch.npu.device(x.device):
        scratch = _get_scratch(
            x.device, t, torch.npu.is_current_stream_capturing(), ng, m
        )
        out = torch.empty((m, DIM), dtype=torch.bfloat16, device=x.device)
        _get_compiled(t, ng, first_nz, second_nz, m, block_num)(
            x.view(t * ng, F),
            rope_cos,
            rope_sin,
            woa if first_nz else woa.view(ng * O_LORA, F),
            descale_woa.view(torch.uint8)
            if first_nz
            else descale_woa.view(torch.uint8).view(ng * O_LORA, F // MX_DIVISOR, 2),
            wob,
            descale_wob.view(torch.uint8),
            scratch[0],
            scratch[1],
            scratch[2],
            scratch[3],
            out,
        )
        return out[:t]


def attn_epilogue(
    x: torch.Tensor,
    woa: torch.Tensor,
    wob: torch.Tensor,
    descale_woa: torch.Tensor,
    descale_wob: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
) -> torch.Tensor:
    """Project BF16 [T, NG*8, 512] to [T, 5120] using prequantized ND/NZ weights.

    The caller supplies contiguous tensors on one NPU with the shapes/dtypes
    documented in README.  The entry validates the effective activation dimensions
    and the dtype, rank, and shape of the weights and scales (metadata only).  It
    does not scan device, stride, contiguity, or private format; the dtype, stride,
    and format of ``x``, ``woa``, and ``wob`` are enforced by the kernel-side
    argument checks, which raise on invalid input.

    The call goes through ``torch.ops`` on purpose: Dynamo treats the dispatcher
    op as an opaque custom op and uses the Meta implementation for tracing, so
    ``torch.compile`` does not trace the host-side stream queries of the NPU
    implementation.
    """
    return torch.ops.cann_ops_transformer.attn_epilogue(
        x, woa, wob, descale_woa, descale_wob, rope_sin, rope_cos
    )
