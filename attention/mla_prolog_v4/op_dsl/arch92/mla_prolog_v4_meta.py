# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Torch-only input checks and output inference for MLA Prolog V4 Meta kernels."""

import math
import struct
from typing import Optional, Tuple

import torch

_KV_LORA = 512
_ROPE_DIM = 64
# Mode 1 packs each row as 512 FP8 values, Dr BF16 values and four FP32 group descales.
_GROUP_DESCALE_BYTES = 4 * 4


def _same_shape(actual, expected):
    # Ranks are checked first. Keep each comparison symbolic until torch._check.
    matches = True
    for size, wanted in zip(actual, expected):
        matches = matches & (size == wanted)
    return matches


def _contiguous(shape, strides):
    elements = 1
    matches = True
    for size, stride in zip(reversed(shape), reversed(strides)):
        matches = matches & ((size == 1) | (stride == elements))
        elements = elements * size
    return (elements == 0) | matches


def make_fake_impl(
    validate_modes, validate_scalar_types, require_rank, validation_error
):
    def check(condition, name, actual, expected, code="INVALID_ARGUMENT"):
        if isinstance(condition, bool):
            if not condition:
                raise validation_error(
                    code,
                    parameter=name,
                    diagnostic=(
                        "error_for_invalid_value_with_reason",
                        str(actual),
                        expected,
                    ),
                )
        else:
            torch._check(condition, lambda: f"{name}: {expected}")

    def tensor(name, value, rank, dtype, device, shape=None, *, contiguous=True):
        require_rank(name, value, rank, f"for {name}")
        check(
            value.dtype == dtype, name, value.dtype, f"Expected {dtype}", "INVALID_TYPE"
        )
        if device is not None:
            check(
                value.device == device,
                name,
                value.device,
                f"Expected the same device as x ({device})",
            )
        check(
            value.layout == torch.strided,
            name,
            value.layout,
            "Expected a strided tensor",
        )
        if shape is not None:
            check(
                _same_shape(value.shape, shape),
                name,
                value.shape,
                f"Expected shape {shape}",
            )
        if contiguous:
            check(
                _contiguous(value.shape, value.stride()),
                name,
                value.stride(),
                "Expected contiguous strides",
            )

    def mla_prolog_v2_fake(
        x: torch.Tensor,
        wqa: torch.Tensor,
        wqb: torch.Tensor,
        wkva: torch.Tensor,
        wkb: torch.Tensor,
        norm_weight_qa: torch.Tensor,
        norm_weight_kva: torch.Tensor,
        kv_cache: torch.Tensor,
        cache_index: torch.Tensor,
        qkv_quant_mode: int,
        *,
        quant_scale_kv: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        norm_eps: float = 1e-5,
        cache_mode: int = 0,
        qr_scale: float = 1.0,
        kvr_scale: float = 1.0,
        rope_mode: int = 1,
        return_qr: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        validate_modes(qkv_quant_mode, cache_mode, rope_mode)
        validate_scalar_types(norm_eps, qr_scale, kvr_scale)
        check(
            isinstance(return_qr, bool),
            "return_qr",
            type(return_qr).__name__,
            "Expected bool",
            "INVALID_TYPE",
        )
        for name, value in (
            ("norm_eps", norm_eps),
            ("qr_scale", qr_scale),
            ("kvr_scale", kvr_scale),
        ):
            try:
                fp32 = struct.unpack("f", struct.pack("f", float(value)))[0]
            except OverflowError:
                fp32 = math.inf
            check(math.isfinite(fp32), name, fp32, "Expected a finite FP32 value")
            if name == "norm_eps":
                check(fp32 > 0, name, fp32, "Expected a positive FP32 value")
        check(
            qkv_quant_mode != 1 or cache_mode == 0,
            "qkv_quant_mode/cache_mode",
            (qkv_quant_mode, cache_mode),
            "Mode 1 requires PA_BSND",
        )

        tensor("x", x, 2, torch.bfloat16, None)
        device = x.device
        check(
            device.type in ("meta", "npu", "privateuseone"),
            "x.device",
            device,
            "Expected NPU or Meta",
        )
        tokens, dim = x.shape
        check(
            (dim >= 1024) & (dim <= 8192) & (dim % 256 == 0),
            "x.shape[1]",
            dim,
            "Expected dim in [1024, 8192], divisible by 256",
        )
        tensor("norm_weight_qa", norm_weight_qa, 1, torch.float32, device)
        q_lora = norm_weight_qa.shape[0]
        check(
            (q_lora == 640) | (q_lora == 1024) | (q_lora == 1536) | (q_lora == 2048),
            "norm_weight_qa",
            q_lora,
            "Expected q_lora in {640, 1024, 1536, 2048}",
        )
        tensor(
            "norm_weight_kva", norm_weight_kva, 1, torch.float32, device, (_KV_LORA,)
        )
        tensor("wkb", wkb, 3, torch.bfloat16, device)
        heads, dn, kv_lora = wkb.shape
        check(
            (heads >= 1) & (heads <= 128),
            "wkb.shape[0]",
            heads,
            "Expected N in [1, 128]",
        )
        check(kv_lora == _KV_LORA, "wkb.shape[2]", kv_lora, "Expected kv_lora=512")
        check(
            (dn == 128) | (dn == 192) | (dn == 256),
            "wkb.shape[1]",
            dn,
            "Expected Dn in {128, 192, 256}",
        )
        dr = torch.sym_ite(dn == 256, 0, _ROPE_DIM)
        if rope_mode:
            check(dr != 0, "rope_mode", rope_mode, "Dr=0 requires NO_ROPE")

        # Fake tensors have no NPU storage descriptor. A single orientation must fit all three.
        nd = nz = True
        for name, weight, rows, cols in (
            ("wqa", wqa, q_lora, dim),
            ("wqb", wqb, heads * (dn + dr), q_lora),
            ("wkva", wkva, _KV_LORA + dr, dim),
        ):
            tensor(name, weight, 2, torch.bfloat16, device)
            nd = nd & _same_shape(weight.shape, (rows, cols))
            nz = nz & _same_shape(weight.shape, (cols, rows))
        check(
            nd | nz,
            "wqa/wqb/wkva",
            (wqa.shape, wqb.shape, wkva.shape),
            "Expected all three projection shapes in a common ND or NZ orientation",
        )

        fp8 = torch.float8_e4m3fn
        cache_dtype = (torch.bfloat16, fp8, fp8, torch.uint8)[qkv_quant_mode]
        tensor("kv_cache", kv_cache, 4, cache_dtype, device, contiguous=False)
        blocks, block_size, cache_heads, width = kv_cache.shape
        expected_width = (
            _KV_LORA + 2 * dr + _GROUP_DESCALE_BYTES
            if qkv_quant_mode == 1
            else _KV_LORA + dr
        )
        check(blocks > 0, "kv_cache.shape[0]", blocks, "Expected at least one block")
        check(
            (block_size >= 16) & (block_size <= 1024) & (block_size % 16 == 0),
            "kv_cache.shape[1]",
            block_size,
            "Expected block_size in [16, 1024], divisible by 16",
        )
        check(
            cache_heads == 1, "kv_cache.shape[2]", cache_heads, "Expected one KV head"
        )
        check(
            width == expected_width,
            "kv_cache.shape[3]",
            width,
            f"Expected width {expected_width}",
        )
        strides = kv_cache.stride()
        check(
            _same_shape(strides[1:], (width, width, 1))
            & (strides[0] >= block_size * width),
            "kv_cache.stride",
            strides,
            "Expected dense inner axes and nonoverlapping pages",
        )
        tensor("cache_index", cache_index, 1, torch.int64, device, (tokens,))
        if qkv_quant_mode in (2, 3):
            tensor("quant_scale_kv", quant_scale_kv, 1, torch.float32, device, (1,))
        else:
            check(
                quant_scale_kv is None,
                "quant_scale_kv",
                type(quant_scale_kv).__name__,
                "Modes 0 and 1 require None",
            )
        if rope_mode or rope_sin is not None or rope_cos is not None:
            for name, value in (("rope_sin", rope_sin), ("rope_cos", rope_cos)):
                tensor(name, value, 2, torch.bfloat16, device, (tokens, dr))

        q_dtype = (torch.bfloat16, torch.bfloat16, fp8, torch.uint8)[qkv_quant_mode]
        # Mode 2 returns a scale per token/head. Mode 3 returns one scale for a nonempty call.
        scale_shape = (0,)
        if qkv_quant_mode == 2:
            scale_shape = (tokens, heads, 1)
        elif qkv_quant_mode == 3:
            scale_shape = (torch.sym_min(tokens, 1),)
        return (
            x.new_empty((tokens, heads, _KV_LORA + dr), dtype=q_dtype),
            x.new_empty(scale_shape, dtype=torch.float32),
            x.new_empty((tokens, q_lora) if return_qr else (0,), dtype=torch.bfloat16),
        )

    return mla_prolog_v2_fake
