# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import logging
import os
from typing import List, Optional, Tuple

import torch
from cann_ops_transformer.op_builder import OpBuilder, get_as_library
from torch.library import impl

_logger = logging.getLogger(__name__)

# ubmem context 固定 tag 后缀（eager 与图模式共用）
UBMEM_CONTEXT_TAG_SUFFIX = "quant_matmul_reduce_scatter_ubmem"

# dtype 枚举: <256 为 torch ScalarType 枚举, >=256 为 ACL 枚举 + 256
_DTYPE_ENUM_FP16 = 5
_DTYPE_ENUM_BF16 = 15
_DTYPE_ENUM_FP8_E5M2 = 23
_DTYPE_ENUM_FP8_E4M3FN = 24
_DTYPE_ENUM_FP4_E2M1 = 296  # ACL_FLOAT4_E2M1, 以 uint8 打包存储(2 元素/字节)
_DTYPE_ENUM_ACL_FP16 = 257  # ACL_FLOAT16 + 256
_DTYPE_ENUM_ACL_BF16 = 283  # ACL_BF16 + 256

_ACL_DTYPE_TO_TORCH_DTYPE = {
    _DTYPE_ENUM_FP16: torch.float16,
    _DTYPE_ENUM_BF16: torch.bfloat16,
    _DTYPE_ENUM_ACL_FP16: torch.float16,
    _DTYPE_ENUM_ACL_BF16: torch.bfloat16,
}

_TORCH_DTYPE_TO_ENUM = {
    torch.float16: _DTYPE_ENUM_FP16,
    torch.bfloat16: _DTYPE_ENUM_BF16,
}


def _resolve_dtype_enum(dtype_enum, tensor_dtype, default=None):
    # 把调用方三种可能形态的dtype参数，统一为枚举
    if isinstance(dtype_enum, int):
        return dtype_enum
    if isinstance(dtype_enum, torch.dtype):
        return _TORCH_DTYPE_TO_ENUM.get(dtype_enum)
    if tensor_dtype is not None:
        return _TORCH_DTYPE_TO_ENUM.get(tensor_dtype)
    return default


def _infer_n(x1, x2, x2_scale):
    """推导输出 N（契约：2D view 恒 [K,N]，转置 B 为 .t() 视图）。

    - 2D view：N = view.dim1。
    - 4D FRACTAL_NZ storage view（cpp 直调兼容）：无 view 方向信号，按 x2_scale 推导。
    """
    if x2.dim() == 2:
        return x2.size(1)
    k = x1.size(1)
    kd = (k + 63) // 64
    if x2_scale is None or x2_scale.dim() != 3 or x2_scale.size(2) != 2:
        raise ValueError(
            f"4D FRACTAL_NZ x2 requires x2_scale shape [N, kd, 2] or [kd, N, 2], "
            f"but got {tuple(x2_scale.shape) if x2_scale is not None else None}."
        )
    s0, s1 = x2_scale.size(0), x2_scale.size(1)
    if s0 != kd and s1 != kd:
        raise ValueError(
            f"x2_scale first two dims must contain kd={kd} (ceil(K/64)), but got [{s0}, {s1}]."
        )
    if s0 == kd and s1 != kd:
        return s1  # 非转置 B：scale=[kd,n,2]
    if s1 == kd and s0 != kd:
        return s0  # 转置 B：scale=[n,kd,2]
    return s1 if s0 == kd else s0  # K==N 等歧义，仍按 scale 取 N


class _QuantMatmulReduceScatterOpBuilder(OpBuilder):
    def __init__(self):
        super(_QuantMatmulReduceScatterOpBuilder, self).__init__(
            "npu_quant_matmul_reduce_scatter", category="mc2"
        )

    def sources(self):
        return ["csrc/mc2/quant_matmul_reduce_scatter.cpp"]

    def include_paths(self):
        # apace 通信建链头文件（hccl_common.h/apace/*）随 CANN custom_transformer 包安装，
        # 与 mc2/common/torch_extension 的 CommChannelBuilderManagerOpBuilder 保持一致
        paths = super().include_paths()
        candidate_paths = [
            os.path.join(
                self._cann_path,
                "opp/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/common",
            ),
            os.path.join(
                self._cann_path,
                "vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/common",
            ),
            os.path.join(
                self._cann_path,
                "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common",
            ),
            os.path.join(
                self._cann_path,
                "opp/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/common/op_kernel",
            ),
            os.path.join(
                self._cann_path,
                "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common/op_kernel",
            ),
        ]
        for path in candidate_paths:
            if os.path.isdir(path):
                paths.append(path)
        return paths

    def schema(self) -> str:
        return (
            "npu_quant_matmul_reduce_scatter(Tensor x1, Tensor x2, str group_key, int group_size, *, "
            "Tensor? bias=None, Tensor? x1_scale=None, Tensor? x2_scale=None, "
            "int[] group_sizes=[], "
            "int? x1_dtype=None, int? x2_dtype=None, "
            "int? x1_scale_dtype=None, int? x2_scale_dtype=None, int? y_dtype=None, "
            "str comm_mode=None"
            ") -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def npu_quant_matmul_reduce_scatter_meta(
            x1,
            x2,
            group_key,
            group_size,
            bias=None,
            x1_scale=None,
            x2_scale=None,
            group_sizes=None,
            x1_dtype=None,
            x2_dtype=None,
            x1_scale_dtype=None,
            x2_scale_dtype=None,
            y_dtype=None,
            comm_mode=None,
        ):
            if group_size <= 0:
                raise ValueError(
                    f"group_size should be greater than 0, but got {group_size}."
                )
            if bias is not None:
                raise ValueError("bias not supported in ubmem path")
            if comm_mode is not None and comm_mode != "aiv":
                raise ValueError(
                    f"comm_mode only supports 'aiv' in this experimental build, but got '{comm_mode}'."
                )
            if x1.dim() != 2:
                raise ValueError(f"x1 should be 2D, but got {x1.dim()}D.")
            if x2.dim() != 2 and x2.dim() != 4:
                raise ValueError(
                    f"x2 should be a 2D view [K, N] (ND, or FRACTAL_NZ logical view; transposed B "
                    f"is a .t() view with non-contiguous strides) or 4D FRACTAL_NZ storage, "
                    f"but got {x2.dim()}D."
                )
            if x1_scale is None or x2_scale is None:
                raise ValueError(
                    "x1_scale and x2_scale are required for MX quantization."
                )
            m = x1.size(0)
            # 图模式 M 可能是 SymInt，运行时 tiling 再校验
            if not isinstance(m, torch.SymInt) and m % group_size != 0:
                raise ValueError(
                    f"x1.size(0) should be divisible by rank_size, but got {m} % {group_size} != 0."
                )
            n = _infer_n(x1, x2, x2_scale)
            y_dtype = _resolve_dtype_enum(y_dtype, None, default=_DTYPE_ENUM_BF16)
            if y_dtype not in _ACL_DTYPE_TO_TORCH_DTYPE:
                raise ValueError(
                    f"y_dtype only supports 15 (BF16) / 5 (FP16) dtype enum, "
                    f"but got {y_dtype}."
                )
            out_dtype = _ACL_DTYPE_TO_TORCH_DTYPE[y_dtype]
            y = x1.new_empty(tuple([m // group_size, n]), dtype=out_dtype)
            amax_out = x1.new_empty((0,), dtype=torch.float32)
            return (y, amax_out)


_quant_matmul_reduce_scatter_op_builder = _QuantMatmulReduceScatterOpBuilder()
_quant_matmul_reduce_scatter_op_builder._ensure_initialized()


@impl(get_as_library(), _quant_matmul_reduce_scatter_op_builder.name, "PrivateUse1")
def _npu_quant_matmul_reduce_scatter(
    x1,
    x2,
    group_key,
    group_size,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    group_sizes=None,
    x1_dtype=None,
    x2_dtype=None,
    x1_scale_dtype=None,
    x2_scale_dtype=None,
    y_dtype=None,
    comm_mode=None,
):
    # Runs at capture phase for compiled graphs / eagerly otherwise. All
    # ProcessGroup queries, pybind context creation and logging live here, outside
    # Dynamo tracing.
    if group_size <= 0:
        raise ValueError(f"group_size should be greater than 0, but got {group_size}.")
    group = _resolve_group(group_key, group_size)
    rank_id, rank_size, comm_name = _comm_info(group)
    op_module = _quant_matmul_reduce_scatter_op_builder.load()
    ctx_tag = comm_name + UBMEM_CONTEXT_TAG_SUFFIX
    # Context creation is capture-safe: it builds the HCCL engine ctx and wraps the
    # device ctx pointer directly (no D2H/H2D copy, no cache), so the same path runs
    # both eagerly and during graph capture.
    context = op_module.create_ubmem_context(comm_name, ctx_tag)
    hccl_buffer_size = int(op_module.get_hccl_buffer_size(comm_name))
    _check_hccl_buffer(x1, x2, x2_scale, rank_size, hccl_buffer_size)
    _logger.info(
        "rank=%s, rank_size=%s, calling npu_quant_matmul_reduce_scatter ...",
        rank_id,
        rank_size,
    )
    return op_module.npu_quant_matmul_reduce_scatter(
        context,
        x1,
        x2,
        hccl_buffer_size,
        comm_name,
        rank_size,
        bias,
        x1_scale,
        x2_scale,
        group_sizes if group_sizes is not None else [],
        x1_dtype,
        x2_dtype,
        x1_scale_dtype,
        x2_scale_dtype,
        y_dtype,
        comm_mode if comm_mode is not None else "aiv",
    )


def _check_params(
    x1,
    x2,
    x1_scale,
    x2_scale,
    bias,
    x1_dtype,
    x2_dtype,
    x1_scale_dtype,
    x2_scale_dtype,
    group_sizes,
    comm_mode,
):
    """Validate input parameters (ubmem path only)."""
    if x1 is None:
        raise ValueError("x1 must not be None.")
    if x2 is None:
        raise ValueError("x2 must not be None.")
    if bias is not None:
        raise ValueError(
            "bias is not supported in the ubmem path of quant_matmul_reduce_scatter."
        )
    # group_sizes 的合法性（空 / [1,1,32] / 字段级混合，0 = 该维度自动推导）由 tiling 层的
    # 推导与收敛校验把关
    if comm_mode is not None and comm_mode != "aiv":
        raise ValueError(
            f"comm_mode only supports 'aiv' in this experimental build, but got '{comm_mode}'."
        )
    if x1.dim() != 2:
        raise ValueError(f"x1 should be 2D, but got {x1.dim()}D.")
    if x2.dim() != 2 and x2.dim() != 4:
        raise ValueError(
            f"x2 should be a 2D view [K, N] (ND, or FRACTAL_NZ logical view; transposed B "
            f"is a .t() view with non-contiguous strides) or 4D FRACTAL_NZ storage, "
            f"but got {x2.dim()}D."
        )
    if x1_dtype is not None and not isinstance(x1_dtype, (int, torch.dtype)):
        raise ValueError(
            f"x1_dtype must be an int (ACL dtype enum), a torch.dtype, or None, "
            f"but got {type(x1_dtype).__name__}."
        )
    if x2_dtype is not None and not isinstance(x2_dtype, (int, torch.dtype)):
        raise ValueError(
            f"x2_dtype must be an int (ACL dtype enum), a torch.dtype, or None, "
            f"but got {type(x2_dtype).__name__}."
        )
    if x1_scale_dtype is not None and not isinstance(
        x1_scale_dtype, (int, torch.dtype)
    ):
        raise ValueError(
            f"x1_scale_dtype must be an int (ACL dtype enum), a torch.dtype, or None, "
            f"but got {type(x1_scale_dtype).__name__}."
        )
    if x2_scale_dtype is not None and not isinstance(
        x2_scale_dtype, (int, torch.dtype)
    ):
        raise ValueError(
            f"x2_scale_dtype must be an int (ACL dtype enum), a torch.dtype, or None, "
            f"but got {type(x2_scale_dtype).__name__}."
        )
    # ACL dtype 枚举（GetAclDataType 的 +256 偏移口径，与 csrc 一致）：
    #   291 = FLOAT8_E5M2, 292 = FLOAT8_E4M3FN, 293 = FLOAT8_E8M0, 296 = FLOAT4_E2M1
    fp8_e4m3_dtype_enum = 292
    fp8_e5m2_dtype_enum = 291
    fp4_e2m1_dtype_enum = 296
    # fp4 不支持；放在 uint8 枚举校验之前，传入 296 时直接报出原因
    if x1_dtype == fp4_e2m1_dtype_enum or x2_dtype == fp4_e2m1_dtype_enum:
        raise ValueError(
            f"fp4 input is not supported in this version (x1_dtype/x2_dtype=296), "
            f"but got x1_dtype={x1_dtype}, x2_dtype={x2_dtype}."
        )
    x_dtype_enum_list = (fp8_e4m3_dtype_enum, fp8_e5m2_dtype_enum)
    if x1.dtype == torch.uint8 and x1_dtype != fp8_e4m3_dtype_enum:
        raise ValueError(
            f"x1 is uint8 tensor (fp8 bitcast) but x1_dtype={x1_dtype} "
            f"is not the supported enum 292 (fp8_e4m3fn); e5m2 x1 is not supported."
        )
    if x2.dtype == torch.uint8 and x2_dtype not in x_dtype_enum_list:
        raise ValueError(
            f"x2 is uint8 tensor (fp8 bitcast) but x2_dtype={x2_dtype} "
            f"is not a valid enum (291=fp8_e5m2, 292=fp8_e4m3fn). "
            f"Please pass the matching x2_dtype."
        )
    # x1/x2 只支持 e4m3
    if x1_dtype is not None and x1_dtype != fp8_e4m3_dtype_enum:
        raise ValueError(
            f"x1 only supports e4m3 (x1_dtype=292); e5m2 x1 is not supported in this version, "
            f"but got x1_dtype={x1_dtype}."
        )
    if x2_dtype is not None and x2_dtype != fp8_e4m3_dtype_enum:
        raise ValueError(
            f"x2 only supports e4m3 (x2_dtype=292); e5m2 x2 is not supported in this version, "
            f"but got x2_dtype={x2_dtype}."
        )
    fp8_e8m0_dtype_enum = 293
    if (
        x1_scale is not None
        and x1_scale.dtype == torch.uint8
        and x1_scale_dtype != fp8_e8m0_dtype_enum
    ):
        raise ValueError(
            f"x1_scale is uint8 tensor (fp8_e8m0 stored as uint8) but "
            f"x1_scale_dtype={x1_scale_dtype} is not 293 (fp8_e8m0). "
            f"Please pass x1_scale_dtype=293."
        )
    if (
        x2_scale is not None
        and x2_scale.dtype == torch.uint8
        and x2_scale_dtype != fp8_e8m0_dtype_enum
    ):
        raise ValueError(
            f"x2_scale is uint8 tensor (fp8_e8m0 stored as uint8) but "
            f"x2_scale_dtype={x2_scale_dtype} is not 293 (fp8_e8m0). "
            f"Please pass x2_scale_dtype=293."
        )


def _resolve_group(group_name, group_size):
    """Resolve ProcessGroup by (group_name, size) inside the op implementation."""
    # 此处引用distributed c10d模块为使用其中_world.pg_map的私有方法，仅import distributed 不够
    import torch.distributed.distributed_c10d as c10d

    for pg in list(c10d._world.pg_map.keys()):
        if getattr(pg, "group_name", None) == group_name and pg.size() == group_size:
            return pg
    raise RuntimeError(
        f"ProcessGroup not found for group_name={group_name!r}, size={group_size}."
    )


def _comm_info(group):
    """Host-side query of rank/rank_size/hccl comm name (eager/capture impl only)."""
    rank_id = torch.distributed.get_rank(group)
    rank_size = torch.distributed.get_world_size(group)
    if rank_size <= 0:
        rank_size = torch.distributed.get_rank_size()
    group_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank_id)
    return rank_id, rank_size, group_name


def _check_hccl_buffer(x1, x2, x2_scale, rank_size, hccl_buffer_size, log_info=True):
    """Check comm window bytes <= hccl_buffer_size.

    窗口布局与 kernel 侧 apace/utils/apace_constant.h 保持一致：
    APACE_MTE_STATE_WIN_SIZE = 1MB（状态窗口）+ (rank_size - 1) * APACE_EP_RANK_OFFSET_STEP(1024B)
    + 本 rank 全量 matmul 输出 C（[M, N] bf16，2B/元素）。
    N 推导与 meta/csrc 一致（2D view 恒 [K,N]，转置 B 为 .t() 视图，N 取 view.dim1；
    4D NZ 直调兼容形态仍按 x2_scale 推导）。
    """
    if x2_scale is None:
        # scale 已声明为 optional，但 MX 路径仍必须传；缺失交由 csrc/meta 报错，这里跳过窗口预检。
        return
    state_win_bytes = 1024 * 1024
    rank_offset_step_bytes = 1024
    m = x1.size(0)
    n = _infer_n(x1, x2, x2_scale)
    comm_data_bytes = m * n * 2
    need_bytes = (
        state_win_bytes + (rank_size - 1) * rank_offset_step_bytes + comm_data_bytes
    )
    if log_info:
        _logger.info(
            "hccl_buffer_size=%s bytes (%.2f MB), comm_data_bytes=%s bytes (%.2f MB), "
            "need (state win %s + rank offset %s + C %s)=%s",
            hccl_buffer_size,
            hccl_buffer_size / 1024 / 1024,
            comm_data_bytes,
            comm_data_bytes / 1024 / 1024,
            state_win_bytes,
            (rank_size - 1) * rank_offset_step_bytes,
            comm_data_bytes,
            need_bytes,
        )
    if need_bytes > hccl_buffer_size:
        raise ValueError(
            f"Communication buffer required {need_bytes} bytes (state win "
            f"{state_win_bytes} + rank offset {(rank_size - 1) * rank_offset_step_bytes} "
            f"+ matmul C {comm_data_bytes}) exceeds hccl_buffer_size "
            f"({hccl_buffer_size} bytes = {hccl_buffer_size / 1024 / 1024:.2f} MB). "
            f"Please increase HCCL_BUFFSIZE environment variable."
        )


def quant_matmul_reduce_scatter(
    x1: torch.Tensor,
    x2: torch.Tensor,
    group,
    *,
    bias: Optional[torch.Tensor] = None,
    x1_scale: Optional[torch.Tensor] = None,
    x2_scale: Optional[torch.Tensor] = None,
    group_sizes: Optional[List[int]] = None,
    x1_dtype: Optional[int] = None,
    x2_dtype: Optional[int] = None,
    x1_scale_dtype: Optional[int] = None,
    x2_scale_dtype: Optional[int] = None,
    y_dtype: Optional[int] = None,
    comm_mode: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """QuantMatmul + ReduceScatter fused computation (apace UBMEM path).

    Each rank computes the full ``x1 @ x2^T`` first, then the AlltoAll epilogue
    scatters row blocks across ranks and ReduceAdd sums them:
    ``y = ReduceScatter(x1 @ x2^T)``.

    Args:
        x1 (Tensor): Left matrix (per-rank A), shape ``(M, K)``, dtype
            float8_e4m3fn only. ``M`` must be
            divisible by ``rank_size`` and x1 must be non-transposed.
        x2 (Tensor): Right matrix, dtype float8_e4m3fn only. 2D view 恒为
            ``(K, N)``，仅支持 FRACTAL_NZ 存储（ND 会被算子拦截）：
            - FRACTAL_NZ：2D 逻辑 view（``npu_format_cast`` 产物在 torch 层保留
              逻辑 2D sizes）。非转置 B 传 ``format_cast([K, N])``；转置 B 传
              ``format_cast([N, K]).t()``。转置与否由 aclnn 入口按 view stride
              判定（方阵无歧义）。
            - 4D FRACTAL_NZ storage view 为 cpp 直调兼容形态（无 stride 语义，
              方向按分形维度推断）。
        x1_scale (Tensor, optional): MX scale for x1, shape ``(M, Ceil(K/64), 2)``,
            dtype float8_e8m0fnu (32 元素一组，e8m0)，format 恒为 ND。
            接口声明为 optional，但 MX 量化计算仍必须传入。
        x2_scale (Tensor, optional): MX scale for x2, 转置 B shape 为
            ``(N, Ceil(K/64), 2)``、非转置 B shape 为
            ``(Ceil(K/64), N, 2)``，dtype float8_e8m0fnu，format 恒为 ND；
            转置 B 时 scale 亦可以
            转置 view 传入（如 ``(kd, N, 2)`` view over ``(N, kd, 2)`` 存储，
            aclnn 会按 stride 检测并翻回）。
            接口声明为 optional，但 MX 量化计算仍必须传入。
        group (ProcessGroup): torch.distributed process group for
            ReduceScatter communication.
        bias (Tensor, optional): Not supported in the ubmem path (must be None).
        group_sizes (List[int], optional): Quantization group sizes [M, N, K]; MX only.
            Empty/None means full auto; a 0 field is auto-inferred from scale shapes.
            The effective grouping must resolve to [1, 1, 32]; K not divisible by 64
            requires an explicit [1, 1, 32]. Validated only, not used for computation.
        x1_dtype (int, optional): x1 dtype enum for bitcast, None means use tensor dtype.
            292=fp8_e4m3fn only (e5m2 x1 is not supported).
        x2_dtype (int, optional): x2 dtype enum for bitcast, None means use tensor dtype.
            292=fp8_e4m3fn.
        x1_scale_dtype (int, optional): x1_scale dtype enum for bitcast, None means use tensor dtype.
        x2_scale_dtype (int, optional): x2_scale dtype enum for bitcast, None means use tensor dtype.
        y_dtype (int, optional): y dtype, BF16 by default. Accepts a torch.dtype, a torch
            ScalarType enum (15=BF16, 5=FP16) or an ACL dtype enum with the +256 offset
            (283=BF16, 257=FP16); None means BF16.
        comm_mode (str, optional): Communication mode; only ``"aiv"`` is
            supported in this experimental build (default).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: ``(y, amax_out)`` where y has shape
            ``(M // rank_size, N)`` with dtype per ``y_dtype`` (BF16 default), and
            amax_out is an empty float32 placeholder with shape ``(0,)`` (not
            produced in this version). Use ``y, _ = quant_matmul_reduce_scatter(...)``
            to ignore the latter.
    """
    _check_params(
        x1,
        x2,
        x1_scale,
        x2_scale,
        bias,
        x1_dtype,
        x2_dtype,
        x1_scale_dtype,
        x2_scale_dtype,
        group_sizes,
        comm_mode,
    )
    if (
        y_dtype is not None
        and _resolve_dtype_enum(y_dtype, None, default=_DTYPE_ENUM_BF16)
        not in _ACL_DTYPE_TO_TORCH_DTYPE
    ):
        raise ValueError(
            f"y_dtype only supports 15 (BF16) / 5 (FP16) dtype enum, but got {y_dtype}."
        )
    return torch.ops.cann_ops_transformer.npu_quant_matmul_reduce_scatter(
        x1,
        x2,
        group.group_name,
        group.size(),
        bias=bias,
        x1_scale=x1_scale,
        x2_scale=x2_scale,
        group_sizes=group_sizes if group_sizes is not None else [],
        x1_dtype=x1_dtype,
        x2_dtype=x2_dtype,
        x1_scale_dtype=x1_scale_dtype,
        x2_scale_dtype=x2_scale_dtype,
        y_dtype=y_dtype,
        comm_mode=comm_mode if comm_mode is not None else "aiv",
    )
