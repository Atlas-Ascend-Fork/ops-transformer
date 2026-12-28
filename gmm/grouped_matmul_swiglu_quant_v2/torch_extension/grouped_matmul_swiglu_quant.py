# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import List, Optional, Tuple, Union

import torch
import torch_npu
from torch.library import impl

from cann_ops_transformer.op_builder import OpBuilder, get_as_library


GE_DTYPE_FLOAT = 0
TORCH_DTYPE_FLOAT = 6
GE_DTYPE_INT8 = 1
GE_DTYPE_BF16 = 27
GE_DTYPE_FLOAT8_E5M2 = 35
GE_DTYPE_FLOAT8_E4M3FN = 36
GE_DTYPE_FLOAT8_E8M0 = 37
GE_DTYPE_FLOAT4_E2M1 = 40
GE_DTYPE_FLOAT4_E1M2 = 41
# Matches the common ACL descriptor definitions.
GE_DTYPE_HIFLOAT4 = 42
GE_DTYPE_HIFLOAT4_SCALE = 43
ACL_DTYPE_OFFSET = 256
MX_GROUP_SIZE = 64
WEIGHT_SCALE_RANK = 4
WEIGHT_SCALE_N_AXIS = 2
X_RANK = 2
SWIGLU_SPLIT_FACTOR = 2
FP4_PACK_FACTOR = 2
MX_SCALE_PAIR_SIZE = 2
CEIL_DIV_ADJUSTMENT = 1
MX_QUANT_MODE = 2

FLOAT8_E8M0_DTYPE = getattr(
    torch_npu, "float8_e8m0fnu", getattr(torch, "float8_e8m0fnu", torch.uint8)
)

_TORCH_DTYPE_TO_GE_DTYPE = {
    torch.float32: GE_DTYPE_FLOAT,
    torch.bfloat16: GE_DTYPE_BF16,
    torch.int8: GE_DTYPE_INT8,
    FLOAT8_E8M0_DTYPE: GE_DTYPE_FLOAT8_E8M0,
}
for _module in (torch, torch_npu):
    for _name, _ge in (
        ("float8_e8m0fnu", GE_DTYPE_FLOAT8_E8M0),
        ("float8_e5m2", GE_DTYPE_FLOAT8_E5M2),
        ("float8_e4m3fn", GE_DTYPE_FLOAT8_E4M3FN),
        ("float4_e2m1fn_x2", GE_DTYPE_FLOAT4_E2M1),
        ("float4_e1m2fn_x2", GE_DTYPE_FLOAT4_E1M2),
    ):
        _attr = getattr(_module, _name, None)
        if isinstance(_attr, torch.dtype):
            _TORCH_DTYPE_TO_GE_DTYPE[_attr] = _ge


def _normalize_tensor_list(value, name):
    if not isinstance(value, list):
        raise TypeError(
            f"{name} must be a TensorList (list of Tensor), but got {type(value)}."
        )
    for index, tensor in enumerate(value):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name}[{index}] must be a Tensor, but got {type(tensor)}."
            )
    return value


def _normalize_optional_tensor_list(value, name):
    if value is None:
        return None
    return _normalize_tensor_list(value, name)


def _normalize_bias(bias):
    if bias is None:
        return []
    return _normalize_tensor_list(bias, "bias")


def _normalize_dtype(dtype):
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        if dtype not in _TORCH_DTYPE_TO_GE_DTYPE:
            raise TypeError(f"Unsupported dtype attr: {dtype}.")
        return _TORCH_DTYPE_TO_GE_DTYPE[dtype]
    if isinstance(dtype, int):
        return dtype - ACL_DTYPE_OFFSET if dtype >= ACL_DTYPE_OFFSET else dtype
    raise TypeError(f"Unsupported dtype attr type: {type(dtype)}.")


def _normalize_wrapper_dtype(dtype):
    dtype = _normalize_dtype(dtype)
    return None if dtype is None else dtype + ACL_DTYPE_OFFSET


def _normalize_v3_quant_dtype(dtype, is_a4w4=False):
    dtype = _normalize_dtype(dtype)
    supported = (
        (GE_DTYPE_FLOAT4_E2M1, GE_DTYPE_FLOAT4_E1M2, GE_DTYPE_FLOAT8_E4M3FN)
        if is_a4w4
        else (GE_DTYPE_FLOAT8_E4M3FN,)
    )
    if dtype is not None and dtype not in supported:
        raise TypeError("Unsupported MX output dtype for the input combination.")
    return dtype


def _is_fp4(tensor, dtype):
    return (
        _normalize_dtype(dtype) in (GE_DTYPE_FLOAT4_E2M1, GE_DTYPE_FLOAT4_E1M2)
        if dtype is not None
        else tensor.dtype == getattr(torch, "float4_e2m1fn_x2", None)
    )


def _is_a8w4(x, weight, weight_dtype):
    return x.dtype == torch.float8_e4m3fn and (
        _normalize_dtype(weight_dtype) == GE_DTYPE_FLOAT4_E2M1
        if weight_dtype is not None
        else weight.dtype == getattr(torch, "float4_e2m1fn_x2", None)
    )


def _infer_v3_n(weight_scale, x=None, is_a8w4=False):
    if not is_a8w4 and weight_scale.dim() == WEIGHT_SCALE_RANK - 1:
        return weight_scale.shape[1]
    if weight_scale.dim() != WEIGHT_SCALE_RANK:
        raise ValueError("weight_scale[0] must be 4D in the V3 MX scenario.")
    if is_a8w4:
        if x.dim() != X_RANK:
            raise ValueError("MX A8W4 requires 2D x.")
        k_groups = (x.shape[1] + MX_GROUP_SIZE - CEIL_DIV_ADJUSTMENT) // MX_GROUP_SIZE
        torch._check(
            (weight_scale.shape[1] == k_groups)
            | (weight_scale.shape[WEIGHT_SCALE_N_AXIS] == k_groups),
            lambda: "MX A8W4 weight_scale must have a ceil(K/64) axis.",
        )
        return weight_scale.shape[
            WEIGHT_SCALE_N_AXIS if weight_scale.shape[1] == k_groups else 1
        ]
    return weight_scale.shape[WEIGHT_SCALE_N_AXIS]


def _hif4_meta(
    x,
    weight,
    weight_scale,
    x_scale,
    quant_dtype,
    x_dtype,
    weight_dtype,
    weight_scale_dtype,
    x_scale_dtype,
):
    hx = _normalize_dtype(x_dtype) == GE_DTYPE_HIFLOAT4
    hw = _normalize_dtype(weight_dtype) == GE_DTYPE_HIFLOAT4
    if not (hx or hw):
        return None
    if not hw:
        raise ValueError("HIF4 weight_dtype is required when using HIFLOAT4.")
    w, ws = weight[0], weight_scale[0]
    if ws.dim() != WEIGHT_SCALE_RANK:
        raise ValueError("weight_scale[0] must be 4D in the V3 HIF4 scenario.")
    if w.dtype != torch.uint8 or (hx and x.dtype != torch.uint8):
        raise TypeError("HIF4 requires packed torch.uint8 storage.")
    e4 = getattr(torch, "float8_e4m3fn", None)
    if not hx:
        if e4 is None:
            raise RuntimeError("This PyTorch SDK does not provide float8_e4m3fn.")
        if x.dtype != e4:
            raise TypeError("Mixed HIF4 requires torch.float8_e4m3fn x.")
    out = GE_DTYPE_HIFLOAT4 if hx else GE_DTYPE_FLOAT8_E4M3FN
    if _normalize_dtype(quant_dtype) not in (None, out):
        raise TypeError("HIF4 output dtype must match the input combination.")
    if ws.dtype != torch.int32 or _normalize_dtype(weight_scale_dtype) not in (
        None,
        GE_DTYPE_HIFLOAT4_SCALE,
    ):
        raise TypeError("HIF4 weight_scale requires int32 HIFLOAT4_SCALE storage.")
    if hx:
        if x_scale.dtype != torch.int32 or _normalize_dtype(x_scale_dtype) not in (
            None,
            GE_DTYPE_HIFLOAT4_SCALE,
        ):
            raise TypeError("Dual HIF4 x_scale requires int32 HIFLOAT4_SCALE storage.")
    elif x_scale.dtype not in (
        torch.int8,
        torch.uint8,
        getattr(torch, "float8_e8m0fnu", None),
        FLOAT8_E8M0_DTYPE if isinstance(FLOAT8_E8M0_DTYPE, torch.dtype) else None,
    ) or _normalize_dtype(x_scale_dtype) not in (None, GE_DTYPE_FLOAT8_E8M0):
        raise TypeError("Mixed HIF4 x_scale requires E8M0 storage.")
    m, n = x.shape[0], ws.shape[WEIGHT_SCALE_N_AXIS]
    out_col_divisor = (
        SWIGLU_SPLIT_FACTOR * FP4_PACK_FACTOR if hx else SWIGLU_SPLIT_FACTOR
    )
    if n < 0 or n % out_col_divisor != 0:
        raise ValueError("The logical N dimension is invalid.")
    return (
        torch.empty(
            (m, n // out_col_divisor), dtype=torch.uint8 if hx else e4, device="meta"
        ),
        torch.empty(
            (
                m,
                ((n // SWIGLU_SPLIT_FACTOR) + MX_GROUP_SIZE - CEIL_DIV_ADJUSTMENT)
                // MX_GROUP_SIZE,
                1 if hx else MX_SCALE_PAIR_SIZE,
            ),
            dtype=torch.int32 if hx else getattr(torch, "float8_e8m0fnu", torch.uint8),
            device="meta",
        ),
    )


class GroupedMatmulSwigluQuantOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("grouped_matmul_swiglu_quant", category="gmm")

    def sources(self):
        return ["csrc/gmm/grouped_matmul_swiglu_quant.cpp"]

    def schema(self):
        return (
            "grouped_matmul_swiglu_quant("
            "Tensor x, Tensor[] weight, Tensor[] weight_scale, Tensor x_scale, Tensor group_list, "
            "*, Tensor? smooth_scale=None, Tensor[]? weight_assist_matrix=None, Tensor[]? bias=None, "
            f"int? dequant_mode={MX_QUANT_MODE}, int? dequant_dtype={TORCH_DTYPE_FLOAT}, "
            f"int? quant_mode={MX_QUANT_MODE}, int? quant_dtype=None, "
            "int? group_list_type=0, int[]? tuning_config=None, int? x_dtype=None, int? weight_dtype=None, "
            "int? weight_scale_dtype=None, int? x_scale_dtype=None, int? swiglu_mode=None, "
            "float? clamp_limit=None, float? glu_alpha=None, float? glu_bias=None, "
            'str round_mode="rint", int scale_alg=0, float dst_type_max=0.0) -> (Tensor, Tensor?)'
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def grouped_matmul_swiglu_quant_meta(
            x,
            weight,
            weight_scale,
            x_scale,
            group_list,
            smooth_scale=None,
            weight_assist_matrix=None,
            bias=None,
            dequant_mode=MX_QUANT_MODE,
            dequant_dtype=TORCH_DTYPE_FLOAT,
            quant_mode=MX_QUANT_MODE,
            quant_dtype=None,
            group_list_type=0,
            tuning_config=None,
            x_dtype=None,
            weight_dtype=None,
            weight_scale_dtype=None,
            x_scale_dtype=None,
            swiglu_mode=None,
            clamp_limit=None,
            glu_alpha=None,
            glu_bias=None,
            round_mode="rint",
            scale_alg=0,
            dst_type_max=0.0,
        ):
            if swiglu_mode is None:
                raise ValueError(
                    "The cann_ops_transformer wrapper currently requires swiglu_mode=2; "
                    "legacy V2 calls remain available through torch_npu."
                )
            # Meta only checks the bridge inputs needed for output inference.
            # ACLNN validates supported modes, tensor counts and input dtypes.
            if not weight or not weight_scale:
                raise ValueError(
                    "weight and weight_scale must not be empty for output inference."
                )
            if x.dim() == 0:
                raise ValueError("x must have a dimension for output shape inference.")
            hif4 = _hif4_meta(
                x,
                weight,
                weight_scale,
                x_scale,
                quant_dtype,
                x_dtype,
                weight_dtype,
                weight_scale_dtype,
                x_scale_dtype,
            )
            if hif4 is not None:
                torch._check(
                    swiglu_mode == 2,
                    lambda: "The V3 Torch wrapper only supports swiglu_mode=2.",
                )
                return hif4
            is_a4w4 = _is_fp4(x, x_dtype)
            output_dtype = _normalize_v3_quant_dtype(quant_dtype, is_a4w4)
            output_dtype = (
                output_dtype if output_dtype is not None else GE_DTYPE_FLOAT8_E4M3FN
            )
            torch._check(
                swiglu_mode == 2,
                lambda: "The V3 Torch wrapper only supports swiglu_mode=2.",
            )
            is_a8w4 = _is_a8w4(x, weight[0], weight_dtype)
            if is_a8w4:
                torch._check(
                    weight[0].dtype
                    in (
                        torch.int8,
                        torch.uint8,
                        getattr(torch, "float4_e2m1fn_x2", None),
                    ),
                    lambda: "MX A8W4 weight must use native packed FP4 or int8/uint8 packed storage.",
                )
            n = _infer_v3_n(weight_scale[0], x, is_a8w4)
            packed_fp4_out = output_dtype in (
                GE_DTYPE_FLOAT4_E2M1,
                GE_DTYPE_FLOAT4_E1M2,
            )
            out_col_divisor = SWIGLU_SPLIT_FACTOR * (2 if packed_fp4_out else 1)
            if n < 0 or n % out_col_divisor != 0:
                raise ValueError("The logical N dimension is invalid.")
            m = x.shape[0]
            return (
                torch.empty(
                    (m, n // out_col_divisor),
                    dtype=torch.uint8 if packed_fp4_out else torch.float8_e4m3fn,
                    device="meta",
                ),
                torch.empty(
                    (
                        m,
                        (
                            (n // SWIGLU_SPLIT_FACTOR)
                            + MX_GROUP_SIZE
                            - CEIL_DIV_ADJUSTMENT
                        )
                        // MX_GROUP_SIZE,
                        MX_SCALE_PAIR_SIZE,
                    ),
                    dtype=getattr(torch, "float8_e8m0fnu", torch.uint8),
                    device="meta",
                ),
            )


_op_builder = GroupedMatmulSwigluQuantOpBuilder()
_op_builder._ensure_initialized()


@impl(get_as_library(), _op_builder.name, "PrivateUse1")
def _grouped_matmul_swiglu_quant(
    x,
    weight,
    weight_scale,
    x_scale,
    group_list,
    smooth_scale=None,
    weight_assist_matrix=None,
    bias=None,
    dequant_mode=MX_QUANT_MODE,
    dequant_dtype=TORCH_DTYPE_FLOAT,
    quant_mode=MX_QUANT_MODE,
    quant_dtype=None,
    group_list_type=0,
    tuning_config=None,
    x_dtype=None,
    weight_dtype=None,
    weight_scale_dtype=None,
    x_scale_dtype=None,
    swiglu_mode=None,
    clamp_limit=None,
    glu_alpha=None,
    glu_bias=None,
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0,
):
    module = _op_builder.load()
    return module.grouped_matmul_swiglu_quant(
        x,
        weight,
        weight_scale,
        x_scale,
        group_list,
        smooth_scale,
        weight_assist_matrix,
        bias,
        dequant_mode,
        dequant_dtype,
        quant_mode,
        quant_dtype,
        group_list_type,
        tuning_config,
        x_dtype,
        weight_dtype,
        weight_scale_dtype,
        x_scale_dtype,
        swiglu_mode,
        clamp_limit,
        glu_alpha,
        glu_bias,
        round_mode,
        scale_alg,
        dst_type_max,
    )


def grouped_matmul_swiglu_quant(
    x: torch.Tensor,
    weight: List[torch.Tensor],
    weight_scale: List[torch.Tensor],
    x_scale: torch.Tensor,
    group_list: torch.Tensor,
    *,
    smooth_scale: Optional[torch.Tensor] = None,
    weight_assist_matrix: Optional[List[torch.Tensor]] = None,
    bias: Optional[List[torch.Tensor]] = None,
    dequant_mode: Optional[int] = MX_QUANT_MODE,
    dequant_dtype: Optional[Union[int, torch.dtype]] = TORCH_DTYPE_FLOAT,
    quant_mode: Optional[int] = MX_QUANT_MODE,
    quant_dtype: Optional[Union[int, torch.dtype]] = None,
    group_list_type: Optional[int] = 0,
    tuning_config: Optional[List[int]] = None,
    x_dtype: Optional[Union[int, torch.dtype]] = None,
    weight_dtype: Optional[Union[int, torch.dtype]] = None,
    weight_scale_dtype: Optional[Union[int, torch.dtype]] = None,
    x_scale_dtype: Optional[Union[int, torch.dtype]] = None,
    swiglu_mode: Optional[int] = None,
    clamp_limit: Optional[float] = None,
    glu_alpha: Optional[float] = None,
    glu_bias: Optional[float] = None,
    round_mode: str = "rint",
    scale_alg: int = 0,
    dst_type_max: float = 0.0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """调用 GroupedMatmulSwigluQuantWeightNzV3。

    DAV9201 HIF4 uses packed uint8 data and int32 HIF4_SCALE storage, with a
    single transposed batched weight. Scale words are opaque prepacked payloads;
    callers supply the backend HIF4 scale layout without numerical conversion.
    Both HIF4 paths currently require scale_alg=0.
    Dual HIF4 requires dequant_mode=3 and quant_mode=3 and
    defaults to packed HIF4 output; mixed E4M3FN/HIF4 uses dequant_mode=2 and quant_mode=2.

    当前扩展仅支持 ``swiglu_mode=2`` 的 Ascend 950/DAV9201 MX A8W8/MX A4W4（单批量或逐 expert
    TensorList）、MX A8W4 及 DAV9201 A8HIF4/HIF4HIF4（单批量转置）FRACTAL_NZ weight 场景；
    未传 ``swiglu_mode`` 的旧 V2 场景仍使用
    ``torch_npu.npu_grouped_matmul_swiglu_quant_v2``。
    """
    weight = _normalize_tensor_list(weight, "weight")
    weight_scale = _normalize_tensor_list(weight_scale, "weight_scale")
    weight_assist_matrix = _normalize_optional_tensor_list(
        weight_assist_matrix, "weight_assist_matrix"
    )
    bias = _normalize_bias(bias)
    if swiglu_mode is None:
        raise ValueError(
            "cann_ops_transformer.grouped_matmul_swiglu_quant currently requires swiglu_mode=2; "
            "use torch_npu.npu_grouped_matmul_swiglu_quant_v2 for legacy V2 scenarios."
        )
    if weight_scale_dtype is None:
        weight_scale_dtype = (
            GE_DTYPE_HIFLOAT4_SCALE
            if _normalize_dtype(weight_dtype) == GE_DTYPE_HIFLOAT4
            else FLOAT8_E8M0_DTYPE
        )
    if x_scale_dtype is None:
        x_scale_dtype = (
            GE_DTYPE_HIFLOAT4_SCALE
            if _normalize_dtype(x_dtype) == GE_DTYPE_HIFLOAT4
            else FLOAT8_E8M0_DTYPE
        )
    # Normalize Python/dispatcher representations here. The C++ bridge guards
    # descriptor construction/output allocation; ACLNN owns scenario checks.
    return torch.ops.cann_ops_transformer.grouped_matmul_swiglu_quant(
        x,
        weight,
        weight_scale,
        x_scale,
        group_list,
        smooth_scale=smooth_scale,
        weight_assist_matrix=weight_assist_matrix,
        bias=bias,
        dequant_mode=dequant_mode,
        dequant_dtype=_normalize_dtype(dequant_dtype),
        quant_mode=quant_mode,
        quant_dtype=_normalize_dtype(quant_dtype),
        group_list_type=group_list_type,
        tuning_config=tuning_config,
        x_dtype=_normalize_wrapper_dtype(x_dtype),
        weight_dtype=_normalize_wrapper_dtype(weight_dtype),
        weight_scale_dtype=_normalize_wrapper_dtype(weight_scale_dtype),
        x_scale_dtype=_normalize_wrapper_dtype(x_scale_dtype),
        swiglu_mode=swiglu_mode,
        clamp_limit=clamp_limit,
        glu_alpha=glu_alpha,
        glu_bias=glu_bias,
        round_mode=round_mode,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )
