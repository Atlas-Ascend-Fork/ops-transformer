# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from dataclasses import dataclass
from functools import cache
from typing import Any, NamedTuple
import cannbotdsl as cbd
import torch

from .sparse_flash_attention_checks import N2, _validate_inputs
from .sparse_flash_attention_compile_env import (
    _PA_WINDOW_ALIGNMENT,
    _addr_tab_w,
    _compilation_environment,
    _pa_address_bytes,
    _pa_configuration,
    _q_storage_dtype,
)
from .impl.sparse_flash_attention_kernel import (
    AIC_CORE_MAX_NUM,
    CUBE_HEAD_TILE,
    D,
    D_QK,
    _KV_LAYOUT_CODES,
    _KV_ROW_BYTES,
    _LAUNCH_BYTES_PER_CORE,
    _get_cube_core_num,
)
from .impl.sparse_flash_attention_launch import _host_for_sfa_variant


def _batch_consistency_enabled():
    """Enable batch consistency at torch_npu deterministic level 3.

    This selects per-row sparse KV copies instead of paired-row DMA.
    """
    try:
        import torch_npu

        return int(torch_npu.npu._get_deterministic_level()) == 3
    except (AttributeError, ImportError):
        return False


def _construct_workspace(device_tensor, addr_bytes=0):
    # Preserve the launch-grid encoding in the per-Cube workspace allocation.
    blocks = _get_cube_core_num(device_tensor.device)
    groups = 1 if device_tensor.shape[-2] <= CUBE_HEAD_TILE else 2
    if not groups <= blocks <= AIC_CORE_MAX_NUM:
        raise ValueError(
            f"N1={device_tensor.shape[-2]} requires {groups}..{AIC_CORE_MAX_NUM} Cube blocks, got {blocks}"
        )
    ws_bytes = blocks * _LAUNCH_BYTES_PER_CORE
    # Allocation only: avoid a zeros device op during ACLGraph capture.
    # Append the prepass row-index table to the same device allocation.
    # The kernel writes and reads the table without host staging or H2D copies.
    return torch.empty(
        ws_bytes + addr_bytes, dtype=torch.uint8, device=device_tensor.device
    )


def _compile_sfa(
    has_sink, address_mode, pa_narrow, layout_kv, has_actual_q, has_actual_kv, layout_query,
):  # fmt: skip
    qtype = _q_storage_dtype()
    batch_size = cbd.Dim("B", min=1)
    total_query_rows = cbd.Dim("T", min=1)
    num_query_heads = cbd.Dim("N", min=1)
    query_s1 = cbd.Dim("S", min=1)
    kv_s = cbd.Dim("KV_S", min=1)
    kv_rows = cbd.Dim("KV_ROWS", min=1)
    bs, pages = cbd.Dim("BS", min=1, max=1024), cbd.Dim("PAGES", min=1)
    top_k, block_table_width = cbd.Dim("K", min=1), cbd.Dim("BT", min=1)
    ks = cbd.Dim("KS", min=1)
    ws = cbd.Dim("WS", min=_LAUNCH_BYTES_PER_CORE, multiple_of=_LAUNCH_BYTES_PER_CORE)
    is_pa = layout_kv == "PA_BSND"
    is_bsnd_query = layout_query == "BSND"
    if is_pa:
        key_spec = cbd.TensorSpec(
            (pages, bs, N2, _KV_ROW_BYTES),
            cbd.dtypes.uint8,
            stride=(ks, _KV_ROW_BYTES, _KV_ROW_BYTES, 1),
        )
    elif is_bsnd_query:
        key_spec = cbd.TensorSpec(
            (batch_size, kv_s, N2, _KV_ROW_BYTES), cbd.dtypes.uint8
        )
    else:
        key_spec = cbd.TensorSpec((kv_rows, N2, _KV_ROW_BYTES), cbd.dtypes.uint8)
    if is_bsnd_query:
        query_shape = (batch_size, query_s1, num_query_heads, D_QK)
        indices_shape = (batch_size, query_s1, N2, top_k)
        out_shape = (batch_size, query_s1, num_query_heads, D)
    else:
        query_shape = (total_query_rows, num_query_heads, D_QK)
        indices_shape = (total_query_rows, N2, top_k)
        out_shape = (total_query_rows, num_query_heads, D)
    specs = [
        cbd.TensorSpec(query_shape, qtype),
        key_spec,
        cbd.TensorSpec(indices_shape, cbd.dtypes.int32),
        cbd.TensorSpec((batch_size, block_table_width), cbd.dtypes.int32)
        if is_pa
        else None,
        cbd.TensorSpec(out_shape, qtype),
        cbd.TensorSpec((cbd.Dim("SINK_HEADS", min=CUBE_HEAD_TILE),), cbd.dtypes.float32)
        if has_sink
        else None,
        cbd.TensorSpec((batch_size,), cbd.dtypes.int32) if has_actual_q else None,
        cbd.TensorSpec((batch_size,), cbd.dtypes.int32) if has_actual_kv else None,
        cbd.TensorSpec((ws,), cbd.dtypes.uint8),
        cbd.TensorSpec(
            (
                2,
                cbd.Dim("STATS_ROWS", min=1),
                cbd.Dim("STATS_HEADS", min=CUBE_HEAD_TILE),
            ),
            cbd.dtypes.float32,
        ),
        cbd.dtypes.float32,
        *([cbd.dtypes.int32] * 6),
        cbd.TensorSpec((cbd.Dim("ADDR", min=1),), cbd.dtypes.uint8)
        if address_mode != "off"
        else None,
        cbd.dtypes.int32,
        cbd.dtypes.int32,
        cbd.dtypes.int32,
    ]
    return cbd.compile(
        _host_for_sfa_variant(layout_query, layout_kv, pa_narrow),
        *specs,
        _KV_LAYOUT_CODES[layout_kv],
        layout_query == "BSND",
    )


@cache
def _get_compiled_sfa(
    dtype, has_sink, address_mode, pa_narrow, layout_kv="PA_BSND", has_actual_q=True,
    has_actual_kv=True, layout_query="TND",
):  # fmt: skip
    if layout_kv != "PA_BSND":
        address_mode, pa_narrow = "off", False
    with _compilation_environment(dtype, address_mode, pa_narrow):
        return _compile_sfa(
            has_sink,
            address_mode,
            pa_narrow if address_mode != "off" else False,
            layout_kv,
            has_actual_q,
            has_actual_kv,
            layout_query,
        )


@dataclass(frozen=True)
class SfaLaunchState:
    sparse_indices: Any
    block_table: Any
    address_mode: str
    pa_narrow: bool
    pa_rows: int
    pa_window: int
    workspace: Any
    pa_address_workspace: Any


def _prepare_sfa_launch(
    query, key, block_table, sparse_indices, is_pa, total_query_rows,
):  # fmt: skip
    address_mode, pa_narrow, pa_rows, pa_window = (
        _pa_configuration(key, block_table, sparse_indices)
        if is_pa
        else ("off", False, 1, _PA_WINDOW_ALIGNMENT)
    )
    pa_narrow = pa_narrow if address_mode != "off" else False
    address_bytes = _pa_address_bytes(pa_narrow)
    pa_address_bytes = (
        total_query_rows * _addr_tab_w(sparse_indices.shape[-1]) * address_bytes
        if address_mode != "off"
        else 0
    )
    workspace_allocation = _construct_workspace(query, pa_address_bytes)
    workspace = (
        workspace_allocation[:-pa_address_bytes]
        if pa_address_bytes
        else workspace_allocation
    )
    pa_address_workspace = (
        workspace_allocation[-pa_address_bytes:] if pa_address_bytes else None
    )
    return SfaLaunchState(
        sparse_indices,
        block_table,
        address_mode,
        pa_narrow,
        pa_rows,
        pa_window,
        workspace,
        pa_address_workspace,
    )


def _allocate_sfa_outputs(
    query, device, workspace, total_query_rows, num_query_heads, return_softmax_lse,
):  # fmt: skip
    out = torch.empty((*query.shape[:-1], D), device=device, dtype=query.dtype)
    if return_softmax_lse:
        stats = torch.empty(
            (2, total_query_rows, num_query_heads),
            device=device,
            dtype=torch.float32,
        )
    else:
        stats = (
            workspace[: 2 * num_query_heads * 4]
            .view(torch.float32)
            .view(2, 1, num_query_heads)
        )
    return out, stats


class SfaCompiledArgs(NamedTuple):
    query: Any
    key: Any
    sparse_indices: Any
    block_table: Any
    out: Any
    sinks: Any
    actual_seq_lengths_query: Any
    actual_seq_lengths_kv: Any
    workspace: Any
    stats: Any
    scale: float
    batch_consistency: int
    sparse_mode: int
    query_s1: int
    dynamic_flags: int
    pa_rows: int
    pa_window: int
    pa_address_workspace: Any
    batch_size: int
    kv_s2: int
    num_query_heads: int

    def launch_values(self):
        """Return runtime values in the single ABI order, dropping None slots."""
        return tuple(value for value in self if value is not None)


def _compiled_sfa_args(
    query, key, state, out, stats, sinks, actual_seq_lengths_query, actual_seq_lengths_kv,
    scale_value, sparse_mode, query_s1, batch_size, kv_s2, num_query_heads, return_softmax_lse,
):  # fmt: skip
    has_actual_q = actual_seq_lengths_query is not None
    has_actual_kv = actual_seq_lengths_kv is not None
    return SfaCompiledArgs(
        query,
        key.view(torch.uint8),
        state.sparse_indices,
        state.block_table,
        out,
        sinks,
        actual_seq_lengths_query if has_actual_q else None,
        actual_seq_lengths_kv if has_actual_kv else None,
        state.workspace,
        stats,
        float(scale_value),
        int(_batch_consistency_enabled()),
        int(sparse_mode),
        query_s1,
        (1 if query.dim() == 4 else 0) | (2 if return_softmax_lse else 0),
        state.pa_rows,
        state.pa_window,
        state.pa_address_workspace,
        batch_size,
        kv_s2,
        num_query_heads,
    )


def _sparse_flash_attention(
    query, key, value, sparse_indices, scale_value, *, get_compiled, block_table=None,
    actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None,
    key_rope=None, sinks=None, sparse_block_size=1, layout_query="BSND",
    layout_kv="BSND", sparse_mode=3, pre_tokens=(1 << 63) - 1, next_tokens=(1 << 63) - 1,
    attention_mode=0, return_softmax_lse=False,
):  # fmt: skip
    """Validate packed inputs and launch the selected SFA kernel.

    Inputs are the packed BSND/TND query and KV tensors, int32 sparse indices,
    optional PA block table and sequence lengths, optional float32 sinks and
    the static attention attributes. All tensors must be contiguous on the
    query device; original axes are preserved through the host launch ABI.
    Returns the output tensor and (softmax_max, softmax_sum) statistics; no
    input tensor is modified in place.
    """
    input_info = _validate_inputs(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope,
        key_rope=key_rope,
        sinks=sinks,
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        attention_mode=attention_mode,
    )
    is_pa = input_info.is_pa
    num_query_heads = input_info.num_query_heads
    device = input_info.device
    batch_size = input_info.batch_size
    query_s1 = input_info.query_s1
    kv_s2 = input_info.kv_s2
    total_query_rows = input_info.total_query_rows
    if device.type != "npu":
        raise RuntimeError("Packed DSL requires an NPU tensor")
    state = _prepare_sfa_launch(
        query, key, block_table, sparse_indices, is_pa, total_query_rows
    )
    out, stats = _allocate_sfa_outputs(
        query,
        device,
        state.workspace,
        total_query_rows,
        num_query_heads,
        return_softmax_lse,
    )
    dtype = "float16" if query.dtype == torch.float16 else "bfloat16"
    compiled = get_compiled(
        dtype,
        sinks is not None,
        state.address_mode,
        state.pa_narrow,
        layout_kv,
        actual_seq_lengths_query is not None,
        actual_seq_lengths_kv is not None,
        layout_query,
    )
    args = _compiled_sfa_args(
        query,
        key,
        state,
        out,
        stats,
        sinks,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        scale_value,
        sparse_mode,
        query_s1,
        batch_size,
        kv_s2,
        num_query_heads,
        return_softmax_lse,
    )
    compiled(*args.launch_values())
    if not return_softmax_lse:
        empty = torch.empty((0,), device=device, dtype=torch.float32)
        return out, empty, empty
    shape = (
        (batch_size, 1, query_s1, num_query_heads)
        if layout_query == "BSND"
        else (1, total_query_rows, num_query_heads)
    )
    return out, stats[0].view(shape), stats[1].view(shape)


def sparse_flash_attention(query, key, value, sparse_indices, scale_value, **kwargs):
    """Run packed SFA for BSND/TND Query and PA or matching continuous KV.

    Args:
        query: Contiguous FP16/BF16 packed query with 576 channels and 64/96/128
            query heads in BSND or TND layout.
        key: Contiguous packed key matching query dtype, or a PA_BSND page tensor
            with contiguous page dimensions and 576 packed channels.
        value: Optional tensor matching key shape, dtype and device (the packed
            kernel reads Key's first 512 channels for the value matmul).
        sparse_indices: Contiguous int32 indices with prefix query.shape[:-2] + (1,).
        scale_value: Finite positive softmax scale.
        **kwargs: Validated layout, PA, sequence-length, sink and statistics
            options accepted by the packed DSL entry.

    Returns:
        ``(attention_out, softmax_max, softmax_sum)``. Statistics are empty
        tensors unless ``return_softmax_lse`` is true.

    Preconditions:
        All tensors are contiguous on the same NPU device and satisfy the packed
        contract validated by ``_validate_inputs``. Inputs are read-only; no
        input tensor is updated in place.
    """
    return _sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        get_compiled=_get_compiled_sfa,
        **kwargs,
    )


def _variant_requires_lengths(layout_query, layout_kv, has_actual_q, has_actual_kv):
    return (layout_query == "TND" and not has_actual_q) or (
        layout_kv in ("PA_BSND", "TND") and not has_actual_kv
    )


def _variant_addresses(layout_kv):
    addresses = (("off", False),)
    if layout_kv == "PA_BSND":
        addresses = (("off", False), ("vector", False), ("vector", True))
    return addresses


def _variant_calls():
    """Enumerate compile keys. The query head count is a launch argument."""
    from itertools import product

    layouts = (
        ("BSND", "PA_BSND"),
        ("TND", "PA_BSND"),
        ("BSND", "BSND"),
        ("TND", "TND"),
    )
    for dtype, has_sink, (
        layout_query,
        layout_kv,
    ), has_actual_q, has_actual_kv in product(
        ("bfloat16", "float16"),
        (False, True),
        layouts,
        (False, True),
        (False, True),
    ):
        if _variant_requires_lengths(
            layout_query, layout_kv, has_actual_q, has_actual_kv
        ):
            continue
        addresses = _variant_addresses(layout_kv)
        for address_mode, pa_narrow in addresses:
            yield (
                dtype,
                has_sink,
                address_mode,
                pa_narrow,
                layout_kv,
                has_actual_q,
                has_actual_kv,
                layout_query,
            )


@cbd.aot.export("sparse_flash_attention_dsl")
def export_sfa():
    """Publish all supported packed-Q/K SFA executables."""
    _get_compiled_sfa.cache_clear()
    compiled_handles = []
    try:
        for args in _variant_calls():
            compiled = _get_compiled_sfa(*args)
            if compiled is not None:
                compiled_handles.append(compiled)
    finally:
        for compiled in compiled_handles:
            close = getattr(compiled, "close", None)
            if close is not None:
                close()
        _get_compiled_sfa.cache_clear()
