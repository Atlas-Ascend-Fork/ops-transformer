# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Optional
import torch
import torch_npu  # noqa: F401
from torch.library import impl
from cann_ops_transformer.op_builder import OpBuilder, get_as_library

INT64_MAX = 9223372036854775807
QSFA_D_QK = 576
QSFA_KV_ROW_BYTES = 656
QSFA_MAX_QUERY_HEADS = 128
QSFA_MAX_PA_BLOCK_SIZE = 1024
QSFA_PA_BLOCK_ALIGN = 16
QSFA_N2 = 1
QSFA_MAX_CUBE_CORES = 36
QSFA_DEFAULT_SPARSE_BLOCK_SIZE = 1
QSFA_DEFAULT_SPARSE_MODE = 3
QSFA_DEFAULT_ATTENTION_MODE = 0
QSFA_DEFAULT_QUANT_SCALE_REPO_MODE = 1
QSFA_DEFAULT_TILE_SIZE = 128
QSFA_DEFAULT_ROPE_HEAD_DIM = 64

_DSL_PREFIX = ".op_dsl" if (Path(__file__).parent / "op_dsl").is_dir() else "..op_dsl"


class KvQuantSparseFlashAttentionOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("kv_quant_sparse_flash_attention", category="attention")

    def sources(self):
        return ["csrc/attention/kv_quant_sparse_flash_attention.cpp"]

    def schema(self) -> str:
        return (
            "kv_quant_sparse_flash_attention("
            "Tensor query, Tensor key, Tensor value, Tensor sparse_indices, "
            "float scale_value, int key_quant_mode, int value_quant_mode, *, "
            "Tensor? key_dequant_scale=None, Tensor? value_dequant_scale=None, "
            "Tensor? block_table=None, Tensor? actual_seq_lengths_query=None, "
            "Tensor? actual_seq_lengths_kv=None, "
            f"int sparse_block_size={QSFA_DEFAULT_SPARSE_BLOCK_SIZE}, "
            'str layout_query="BSND", str layout_kv="BSND", '
            f"int sparse_mode={QSFA_DEFAULT_SPARSE_MODE}, "
            f"int pre_tokens={INT64_MAX}, "
            f"int next_tokens={INT64_MAX}, "
            f"int attention_mode={QSFA_DEFAULT_ATTENTION_MODE}, "
            f"int quant_scale_repo_mode={QSFA_DEFAULT_QUANT_SCALE_REPO_MODE}, "
            f"int tile_size={QSFA_DEFAULT_TILE_SIZE}, "
            f"int rope_head_dim={QSFA_DEFAULT_ROPE_HEAD_DIM}, "
            "int? key_dtype=None, int? value_dtype=None, "
            "Tensor? sinks=None, bool return_softmax_lse=False) -> (Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def _meta(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            sparse_indices: torch.Tensor,
            scale_value: float,
            key_quant_mode: int,
            value_quant_mode: int,
            *,
            key_dequant_scale: Optional[torch.Tensor] = None,
            value_dequant_scale: Optional[torch.Tensor] = None,
            block_table: Optional[torch.Tensor] = None,
            actual_seq_lengths_query: Optional[torch.Tensor] = None,
            actual_seq_lengths_kv: Optional[torch.Tensor] = None,
            sparse_block_size: int = 1,
            layout_query: str = "BSND",
            layout_kv: str = "BSND",
            sparse_mode: int = 3,
            pre_tokens: int = INT64_MAX,
            next_tokens: int = INT64_MAX,
            attention_mode: int = 0,
            quant_scale_repo_mode: int = 1,
            tile_size: int = 128,
            rope_head_dim: int = 64,
            key_dtype: Optional[int] = None,
            value_dtype: Optional[int] = None,
            sinks: Optional[torch.Tensor] = None,
            return_softmax_lse: bool = False,
        ):
            if query.numel() == 0:
                raise ValueError("The shape size of query should not be 0")
            out_shape = list(query.shape)
            out_shape[-1] -= rope_head_dim
            attn_out = torch.empty(out_shape, dtype=query.dtype, device="meta")
            if not return_softmax_lse:
                return (
                    attn_out,
                    torch.empty((0,), dtype=torch.float32, device="meta"),
                    torch.empty((0,), dtype=torch.float32, device="meta"),
                )
            kv_head_num = (
                key.shape[2]
                if layout_kv == "BSND" or layout_kv == "PA_BSND"
                else key.shape[1]
            )
            g = query.shape[-2] // kv_head_num
            if layout_query == "BSND":
                lse_shape = [query.shape[0], kv_head_num, query.shape[1], g]
            else:
                lse_shape = [kv_head_num, query.shape[0], g]
            softmax_max = torch.empty(lse_shape, dtype=torch.float32, device="meta")
            softmax_sum = torch.empty(lse_shape, dtype=torch.float32, device="meta")
            return attn_out, softmax_max, softmax_sum


@lru_cache(maxsize=None)
def _qsfa_v2_device_supported(device):
    props = torch.npu.get_device_properties(device)
    name = str(props.name).lower()
    cores = props.cube_core_num
    return (
        name.startswith("ascend950")
        and 0 < cores <= QSFA_MAX_CUBE_CORES
        and cores % 2 == 0
    )


def _qsfa_v2_shape_positive(shape):
    for size in shape:
        if type(size) is not int or size <= 0:
            return False
    return True


def _qsfa_v2_query_ok(query, rank):
    if query.ndim != rank:
        return False
    if not _qsfa_v2_shape_positive(query.shape):
        return False
    if not query.is_contiguous():
        return False
    if query.shape[-1] != QSFA_D_QK:
        return False
    if not 1 <= query.shape[-2] <= QSFA_MAX_QUERY_HEADS:
        return False
    return query.dtype in (torch.bfloat16, torch.float16)


def _qsfa_v2_kv_ok(key, value, rank, *, contiguous=False):
    if key.ndim != rank or key.shape[-2:] != (QSFA_N2, QSFA_KV_ROW_BYTES):
        return False
    if not _qsfa_v2_shape_positive(key.shape):
        return False
    # A dtype marker does not convert a uint8 carrier into typed KV.
    # The DSL entry accepts only real INT8/FP8 storage; keep carriers on ASC.
    if key.dtype not in (torch.float8_e4m3fn, torch.int8):
        return False
    if value.shape != key.shape or value.dtype != key.dtype:
        return False
    if contiguous and not key.is_contiguous():
        return False
    if contiguous and not value.is_contiguous():
        return False
    return True


def _qsfa_v2_indices_ok(indices, query, rank):
    if indices.ndim != rank or indices.dtype != torch.int32:
        return False
    if not indices.is_contiguous():
        return False
    if indices.shape[:-1] != (*query.shape[:-2], QSFA_N2):
        return False
    if type(indices.shape[-1]) is not int:
        return False
    return indices.shape[-1] > 0


def _qsfa_v2_pa_stride_ok(key, value):
    page_size = key.shape[1]
    if page_size > QSFA_MAX_PA_BLOCK_SIZE or page_size % QSFA_PA_BLOCK_ALIGN != 0:
        return False
    if key.stride()[1:] != (QSFA_KV_ROW_BYTES, QSFA_KV_ROW_BYTES, 1):
        return False
    if key.stride(0) < page_size * QSFA_KV_ROW_BYTES:
        return False
    return value.stride() == key.stride()


def _qsfa_v2_lengths_ok(lengths, batch):
    if lengths is None:
        return True
    if lengths.dtype != torch.int32:
        return False
    if not lengths.is_contiguous():
        return False
    return lengths.shape == (batch,)


def _qsfa_v2_sinks_ok(sinks, query):
    if sinks is None:
        return True
    if sinks.dtype != torch.float32:
        return False
    if not sinks.is_contiguous():
        return False
    return sinks.shape == (query.shape[-2],)


def _qsfa_v2_devices_ok(query, tensors):
    for tensor in tensors:
        if tensor is not None and tensor.device != query.device:
            return False
    return True


def _qsfa_v2_nonpa_supported(
    query, key, value, indices, actual_q, actual_kv, sinks, layout_query, layout_kv
):
    if layout_query != layout_kv:
        return False
    rank = 4 if layout_kv == "BSND" else 3
    if not _qsfa_v2_query_ok(query, rank):
        return False
    if not _qsfa_v2_kv_ok(key, value, rank, contiguous=True):
        return False
    if layout_kv == "TND":
        if actual_q is None or actual_kv is None:
            return False
        if actual_q.ndim != 1:
            return False
        batch = actual_q.shape[0]
    else:
        batch = query.shape[0]
        if key.shape[0] != batch:
            return False
    for lengths in (actual_q, actual_kv):
        if not _qsfa_v2_lengths_ok(lengths, batch):
            return False
    if not _qsfa_v2_indices_ok(indices, query, rank):
        return False
    if not _qsfa_v2_sinks_ok(sinks, query):
        return False
    return _qsfa_v2_devices_ok(query, (key, value, indices, actual_q, actual_kv, sinks))


def _qsfa_v2_common_supported(
    query,
    key,
    value,
    sparse_indices,
    block_table,
    actual_q,
    actual_kv,
    sinks,
    layout_query,
    layout_kv,
):
    if layout_kv in ("BSND", "TND"):
        if block_table is not None:
            return False
        return _qsfa_v2_nonpa_supported(
            query,
            key,
            value,
            sparse_indices,
            actual_q,
            actual_kv,
            sinks,
            layout_query,
            layout_kv,
        )
    if layout_kv != "PA_BSND" or layout_query not in ("TND", "BSND"):
        return False
    rank = 3 if layout_query == "TND" else 4
    if not _qsfa_v2_query_ok(query, rank):
        return False
    if not _qsfa_v2_kv_ok(key, value, 4):
        return False
    if not _qsfa_v2_pa_stride_ok(key, value):
        return False
    if not _qsfa_v2_indices_ok(sparse_indices, query, rank):
        return False
    if block_table is None:
        return False
    if block_table.ndim != 2 or block_table.dtype != torch.int32:
        return False
    if not block_table.is_contiguous():
        return False
    if not _qsfa_v2_shape_positive(block_table.shape):
        return False
    batch = block_table.shape[0]
    if layout_query == "BSND" and batch != query.shape[0]:
        return False
    if actual_kv is None:
        return False
    if layout_query == "TND" and actual_q is None:
        return False
    for lengths in (actual_q, actual_kv):
        if not _qsfa_v2_lengths_ok(lengths, batch):
            return False
    if not _qsfa_v2_sinks_ok(sinks, query):
        return False
    return _qsfa_v2_devices_ok(
        query,
        (
            key,
            value,
            sparse_indices,
            block_table,
            actual_q,
            actual_kv,
            sinks,
        ),
    )


_op_builder = KvQuantSparseFlashAttentionOpBuilder()
_op_builder._ensure_initialized()


@impl(get_as_library(), _op_builder.name, "PrivateUse1")
def _kv_quant_sparse_flash_attention_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    *,
    key_dequant_scale: Optional[torch.Tensor] = None,
    value_dequant_scale: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    actual_seq_lengths_query: Optional[torch.Tensor] = None,
    actual_seq_lengths_kv: Optional[torch.Tensor] = None,
    sparse_block_size: int = QSFA_DEFAULT_SPARSE_BLOCK_SIZE,
    layout_query: str = "BSND",
    layout_kv: str = "BSND",
    sparse_mode: int = QSFA_DEFAULT_SPARSE_MODE,
    pre_tokens: int = INT64_MAX,
    next_tokens: int = INT64_MAX,
    attention_mode: int = QSFA_DEFAULT_ATTENTION_MODE,
    quant_scale_repo_mode: int = QSFA_DEFAULT_QUANT_SCALE_REPO_MODE,
    tile_size: int = QSFA_DEFAULT_TILE_SIZE,
    rope_head_dim: int = QSFA_DEFAULT_ROPE_HEAD_DIM,
    key_dtype: Optional[int] = None,
    value_dtype: Optional[int] = None,
    sinks: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
):
    """
    Dispatcher implementation for NPU.
    'PrivateUse1' is the dispatch key for custom NPU backends.
    """
    try:
        dsl = import_module(
            f"{_DSL_PREFIX}.kv_quant_sparse_flash_attention_v2", package=__package__
        )
    except ModuleNotFoundError as error:
        if error.name != "cannbotdsl" and not error.name.startswith("cannbotdsl."):
            raise
        dsl = None
    dsl_route = dsl is not None and dsl.qsfa_v2_route_options_supported(
        sparse_mode,
        key_quant_mode,
        value_quant_mode,
        sparse_block_size,
        attention_mode,
        quant_scale_repo_mode,
        tile_size,
        rope_head_dim,
    )
    if pre_tokens != INT64_MAX or next_tokens != INT64_MAX:
        dsl_route = False
    if key_dequant_scale is not None or value_dequant_scale is not None:
        dsl_route = False
    if (
        dsl_route
        and _qsfa_v2_common_supported(
            query,
            key,
            value,
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
            sinks,
            layout_query,
            layout_kv,
        )
        and _qsfa_v2_device_supported(query.device)
    ):
        if dsl.v2_has_native_profile(key_dtype, layout_kv):
            with torch.npu.device(query.device):
                return dsl.kv_quant_sparse_flash_attention(
                    query,
                    key,
                    value,
                    sparse_indices,
                    scale_value,
                    key_quant_mode,
                    value_quant_mode,
                    key_dequant_scale=key_dequant_scale,
                    value_dequant_scale=value_dequant_scale,
                    block_table=block_table,
                    actual_seq_lengths_query=actual_seq_lengths_query,
                    actual_seq_lengths_kv=actual_seq_lengths_kv,
                    sparse_block_size=sparse_block_size,
                    layout_query=layout_query,
                    layout_kv=layout_kv,
                    sparse_mode=sparse_mode,
                    pre_tokens=pre_tokens,
                    next_tokens=next_tokens,
                    attention_mode=attention_mode,
                    quant_scale_repo_mode=quant_scale_repo_mode,
                    tile_size=tile_size,
                    rope_head_dim=rope_head_dim,
                    key_dtype=key_dtype,
                    value_dtype=value_dtype,
                    sinks=sinks,
                    return_softmax_lse=return_softmax_lse,
                )

    op_module = _op_builder.load()
    return op_module.npu_kv_quant_sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        key_dequant_scale,
        value_dequant_scale,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        sparse_block_size,
        layout_query,
        layout_kv,
        sparse_mode,
        pre_tokens,
        next_tokens,
        attention_mode,
        quant_scale_repo_mode,
        tile_size,
        rope_head_dim,
        key_dtype,
        value_dtype,
        sinks,
        return_softmax_lse,
    )


def kv_quant_sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    *,
    key_dequant_scale: Optional[torch.Tensor] = None,
    value_dequant_scale: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    actual_seq_lengths_query: Optional[torch.Tensor] = None,
    actual_seq_lengths_kv: Optional[torch.Tensor] = None,
    sparse_block_size: int = QSFA_DEFAULT_SPARSE_BLOCK_SIZE,
    layout_query: str = "BSND",
    layout_kv: str = "BSND",
    sparse_mode: int = QSFA_DEFAULT_SPARSE_MODE,
    pre_tokens: int = INT64_MAX,
    next_tokens: int = INT64_MAX,
    attention_mode: int = QSFA_DEFAULT_ATTENTION_MODE,
    quant_scale_repo_mode: int = QSFA_DEFAULT_QUANT_SCALE_REPO_MODE,
    tile_size: int = QSFA_DEFAULT_TILE_SIZE,
    rope_head_dim: int = QSFA_DEFAULT_ROPE_HEAD_DIM,
    key_dtype: Optional[int] = None,
    value_dtype: Optional[int] = None,
    sinks: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
):
    """Dispatch to the registered QSFA Torch operator for eager and graph capture."""
    return torch.ops.cann_ops_transformer.kv_quant_sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        key_quant_mode,
        value_quant_mode,
        key_dequant_scale=key_dequant_scale,
        value_dequant_scale=value_dequant_scale,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        attention_mode=attention_mode,
        quant_scale_repo_mode=quant_scale_repo_mode,
        tile_size=tile_size,
        rope_head_dim=rope_head_dim,
        key_dtype=key_dtype,
        value_dtype=value_dtype,
        sinks=sinks,
        return_softmax_lse=return_softmax_lse,
    )
