# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import cannbotdsl as cbd

from .sparse_flash_attention_kernel import (
    CUBE_HEAD_TILE,
    KV_LAYOUT_PA_BSND,
    TILE_N,
    VECTOR_HEAD_TILE,
    SfaKernel,
    _LAUNCH_BYTES_PER_CORE,
)


def _sfa_launch_bindings(
    query_gm,
    key_gm,
    sparse_indices_gm,
    block_table_gm,
    out_gm,
    sinks_gm,
    actual_query_lengths_gm,
    actual_kv_lengths_gm,
    workspace_gm,
    lse_gm,
    scale,
    batch_consistency,
    sparse_mode,
    query_s1,
    dynamic_flags,
    pa_rows,
    pa_window,
    pa_address_workspace_gm,
    batch_size,
    kv_s2,
    num_query_heads,
    kv_layout,
    query_is_bsnd,
):
    """Build the kernel handle, grid size and positional launch arguments."""
    op = SfaKernel(CUBE_HEAD_TILE, VECTOR_HEAD_TILE, TILE_N, kv_layout, query_is_bsnd)
    blocks = workspace_gm.shape[0] // _LAUNCH_BYTES_PER_CORE
    return (
        op,
        blocks,
        (
            out_gm,
            query_gm,
            sinks_gm,
            key_gm,
            block_table_gm,
            sparse_indices_gm,
            actual_query_lengths_gm,
            lse_gm,
            actual_kv_lengths_gm,
            scale,
            batch_consistency,
            sparse_mode,
            query_s1,
            dynamic_flags,
            pa_address_workspace_gm,
            pa_rows,
            pa_window,
            batch_size,
            kv_s2,
            num_query_heads,
        ),
    )


@cbd.host
def _run_sfa(
    query_gm: cbd.Tensor, key_gm: cbd.Tensor, sparse_indices_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
    out_gm: cbd.Tensor, sinks_gm: cbd.Tensor, actual_query_lengths_gm: cbd.Tensor,
    actual_kv_lengths_gm: cbd.Tensor, workspace_gm: cbd.Tensor, lse_gm: cbd.Tensor, scale: cbd.dtypes.float32,
    batch_consistency: cbd.dtypes.int32, sparse_mode: cbd.dtypes.int32, query_s1: cbd.dtypes.int32,
    dynamic_flags: cbd.dtypes.int32, pa_rows: cbd.dtypes.int32, pa_window: cbd.dtypes.int32,
    pa_address_workspace_gm: cbd.Tensor = None, batch_size: cbd.dtypes.int32 = 1,
    kv_s2: cbd.dtypes.int32 = 0, num_query_heads: cbd.dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cbd.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cbd.Constexpr[bool] = False,
):  # fmt: skip
    op, blocks, launch_args = _sfa_launch_bindings(
        query_gm,
        key_gm,
        sparse_indices_gm,
        block_table_gm,
        out_gm,
        sinks_gm,
        actual_query_lengths_gm,
        actual_kv_lengths_gm,
        workspace_gm,
        lse_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_rows,
        pa_window,
        pa_address_workspace_gm,
        batch_size,
        kv_s2,
        num_query_heads,
        kv_layout,
        query_is_bsnd,
    )
    op[blocks](*launch_args)


@cbd.host
def _run_sfa_tnd_pa(
    query_gm: cbd.Tensor, key_gm: cbd.Tensor, sparse_indices_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
    out_gm: cbd.Tensor, sinks_gm: cbd.Tensor, actual_query_lengths_gm: cbd.Tensor,
    actual_kv_lengths_gm: cbd.Tensor, workspace_gm: cbd.Tensor, lse_gm: cbd.Tensor, scale: cbd.dtypes.float32,
    batch_consistency: cbd.dtypes.int32, sparse_mode: cbd.dtypes.int32, query_s1: cbd.dtypes.int32,
    dynamic_flags: cbd.dtypes.int32, pa_rows: cbd.dtypes.int32, pa_window: cbd.dtypes.int32,
    pa_address_workspace_gm: cbd.Tensor = None, batch_size: cbd.dtypes.int32 = 1,
    kv_s2: cbd.dtypes.int32 = 0, num_query_heads: cbd.dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cbd.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cbd.Constexpr[bool] = False,
):  # fmt: skip
    op, blocks, launch_args = _sfa_launch_bindings(
        query_gm,
        key_gm,
        sparse_indices_gm,
        block_table_gm,
        out_gm,
        sinks_gm,
        actual_query_lengths_gm,
        actual_kv_lengths_gm,
        workspace_gm,
        lse_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_rows,
        pa_window,
        pa_address_workspace_gm,
        batch_size,
        kv_s2,
        num_query_heads,
        kv_layout,
        query_is_bsnd,
    )
    op[blocks](*launch_args)


@cbd.host
def _run_sfa_bsnd_pa_narrow(
    query_gm: cbd.Tensor, key_gm: cbd.Tensor, sparse_indices_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
    out_gm: cbd.Tensor, sinks_gm: cbd.Tensor, actual_query_lengths_gm: cbd.Tensor,
    actual_kv_lengths_gm: cbd.Tensor, workspace_gm: cbd.Tensor, lse_gm: cbd.Tensor, scale: cbd.dtypes.float32,
    batch_consistency: cbd.dtypes.int32, sparse_mode: cbd.dtypes.int32, query_s1: cbd.dtypes.int32,
    dynamic_flags: cbd.dtypes.int32, pa_rows: cbd.dtypes.int32, pa_window: cbd.dtypes.int32,
    pa_address_workspace_gm: cbd.Tensor = None, batch_size: cbd.dtypes.int32 = 1,
    kv_s2: cbd.dtypes.int32 = 0, num_query_heads: cbd.dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cbd.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cbd.Constexpr[bool] = False,
):  # fmt: skip
    op, blocks, launch_args = _sfa_launch_bindings(
        query_gm,
        key_gm,
        sparse_indices_gm,
        block_table_gm,
        out_gm,
        sinks_gm,
        actual_query_lengths_gm,
        actual_kv_lengths_gm,
        workspace_gm,
        lse_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_rows,
        pa_window,
        pa_address_workspace_gm,
        batch_size,
        kv_s2,
        num_query_heads,
        kv_layout,
        query_is_bsnd,
    )
    op[blocks](*launch_args)


@cbd.host
def _run_sfa_tnd_pa_narrow(
    query_gm: cbd.Tensor, key_gm: cbd.Tensor, sparse_indices_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
    out_gm: cbd.Tensor, sinks_gm: cbd.Tensor, actual_query_lengths_gm: cbd.Tensor,
    actual_kv_lengths_gm: cbd.Tensor, workspace_gm: cbd.Tensor, lse_gm: cbd.Tensor, scale: cbd.dtypes.float32,
    batch_consistency: cbd.dtypes.int32, sparse_mode: cbd.dtypes.int32, query_s1: cbd.dtypes.int32,
    dynamic_flags: cbd.dtypes.int32, pa_rows: cbd.dtypes.int32, pa_window: cbd.dtypes.int32,
    pa_address_workspace_gm: cbd.Tensor = None, batch_size: cbd.dtypes.int32 = 1,
    kv_s2: cbd.dtypes.int32 = 0, num_query_heads: cbd.dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cbd.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cbd.Constexpr[bool] = False,
):  # fmt: skip
    op, blocks, launch_args = _sfa_launch_bindings(
        query_gm,
        key_gm,
        sparse_indices_gm,
        block_table_gm,
        out_gm,
        sinks_gm,
        actual_query_lengths_gm,
        actual_kv_lengths_gm,
        workspace_gm,
        lse_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_rows,
        pa_window,
        pa_address_workspace_gm,
        batch_size,
        kv_s2,
        num_query_heads,
        kv_layout,
        query_is_bsnd,
    )
    op[blocks](*launch_args)


@cbd.host
def _run_sfa_bsnd_kv_bsnd(
    query_gm: cbd.Tensor, key_gm: cbd.Tensor, sparse_indices_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
    out_gm: cbd.Tensor, sinks_gm: cbd.Tensor, actual_query_lengths_gm: cbd.Tensor,
    actual_kv_lengths_gm: cbd.Tensor, workspace_gm: cbd.Tensor, lse_gm: cbd.Tensor, scale: cbd.dtypes.float32,
    batch_consistency: cbd.dtypes.int32, sparse_mode: cbd.dtypes.int32, query_s1: cbd.dtypes.int32,
    dynamic_flags: cbd.dtypes.int32, pa_rows: cbd.dtypes.int32, pa_window: cbd.dtypes.int32,
    pa_address_workspace_gm: cbd.Tensor = None, batch_size: cbd.dtypes.int32 = 1,
    kv_s2: cbd.dtypes.int32 = 0, num_query_heads: cbd.dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cbd.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cbd.Constexpr[bool] = False,
):  # fmt: skip
    op, blocks, launch_args = _sfa_launch_bindings(
        query_gm,
        key_gm,
        sparse_indices_gm,
        block_table_gm,
        out_gm,
        sinks_gm,
        actual_query_lengths_gm,
        actual_kv_lengths_gm,
        workspace_gm,
        lse_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_rows,
        pa_window,
        pa_address_workspace_gm,
        batch_size,
        kv_s2,
        num_query_heads,
        kv_layout,
        query_is_bsnd,
    )
    op[blocks](*launch_args)


@cbd.host
def _run_sfa_tnd_kv_tnd(
    query_gm: cbd.Tensor, key_gm: cbd.Tensor, sparse_indices_gm: cbd.Tensor, block_table_gm: cbd.Tensor,
    out_gm: cbd.Tensor, sinks_gm: cbd.Tensor, actual_query_lengths_gm: cbd.Tensor,
    actual_kv_lengths_gm: cbd.Tensor, workspace_gm: cbd.Tensor, lse_gm: cbd.Tensor, scale: cbd.dtypes.float32,
    batch_consistency: cbd.dtypes.int32, sparse_mode: cbd.dtypes.int32, query_s1: cbd.dtypes.int32,
    dynamic_flags: cbd.dtypes.int32, pa_rows: cbd.dtypes.int32, pa_window: cbd.dtypes.int32,
    pa_address_workspace_gm: cbd.Tensor = None, batch_size: cbd.dtypes.int32 = 1,
    kv_s2: cbd.dtypes.int32 = 0, num_query_heads: cbd.dtypes.int32 = CUBE_HEAD_TILE,
    kv_layout: cbd.Constexpr[int] = KV_LAYOUT_PA_BSND,
    query_is_bsnd: cbd.Constexpr[bool] = False,
):  # fmt: skip
    op, blocks, launch_args = _sfa_launch_bindings(
        query_gm,
        key_gm,
        sparse_indices_gm,
        block_table_gm,
        out_gm,
        sinks_gm,
        actual_query_lengths_gm,
        actual_kv_lengths_gm,
        workspace_gm,
        lse_gm,
        scale,
        batch_consistency,
        sparse_mode,
        query_s1,
        dynamic_flags,
        pa_rows,
        pa_window,
        pa_address_workspace_gm,
        batch_size,
        kv_s2,
        num_query_heads,
        kv_layout,
        query_is_bsnd,
    )
    op[blocks](*launch_args)


def _host_for_sfa_variant(layout_query, layout_kv, pa_narrow):
    """Select a source-defined host entry for each static DSL contract."""
    if layout_kv == "PA_BSND":
        if pa_narrow:
            return (
                _run_sfa_tnd_pa_narrow
                if layout_query == "TND"
                else _run_sfa_bsnd_pa_narrow
            )
        return _run_sfa_tnd_pa if layout_query == "TND" else _run_sfa
    if layout_query == layout_kv == "BSND":
        return _run_sfa_bsnd_kv_bsnd
    if layout_query == layout_kv == "TND":
        return _run_sfa_tnd_kv_tnd
    raise ValueError(
        f"Continuous KV requires matching layouts, got {layout_query}, {layout_kv}"
    )
