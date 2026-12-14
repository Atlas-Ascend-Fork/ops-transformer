#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple

import torch


def _ensure_graph_op_registered():
    from cann_ops_transformer.ops.attention import compressor as _real  # noqa: F401

    if hasattr(torch.ops.cann_ops_transformer, "_compressor_forward_graph"):
        return

    # 9.2.0 only registers the functional forward. Graph capture needs an explicit
    # state_cache mutation and the same argument order as the native graph op.
    from cann_ops_transformer.ops.attention.compressor.compressor import (
        _compressor_forward_fake,
        compressor_op_builder,
    )

    @torch.library.custom_op(
        "cann_ops_transformer::_compressor_forward_graph",
        mutates_args=("state_cache",),
        device_types="npu",
    )
    def _compressor_forward_graph(
        x: torch.Tensor,
        wkv: torch.Tensor,
        wgate: torch.Tensor,
        state_cache: torch.Tensor,
        ape: torch.Tensor,
        cmp_ratio: int,
        state_block_table: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        seqused: Optional[torch.Tensor] = None,
        start_pos: Optional[torch.Tensor] = None,
        coff: Optional[int] = 1,
        cache_mode: Optional[int] = 1,
        grad_enabled: Optional[bool] = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compressor_op_builder.load().compressor(
            x,
            wkv,
            wgate,
            state_cache,
            ape,
            cmp_ratio,
            state_block_table,
            cu_seqlens,
            seqused,
            start_pos,
            coff,
            cache_mode,
            grad_enabled,
        )

    _compressor_forward_graph.register_fake(_compressor_forward_fake)


class CompressorGraphNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        _ensure_graph_op_registered()

    def forward(
        self,
        x,
        wkv,
        wgate,
        state_cache,
        ape,
        state_block_table=None,
        cu_seqlens=None,
        seqused=None,
        start_pos=None,
        cmp_ratio=4,
        coff=1,
        cache_mode=1,
    ):
        cmp_kv, _, _ = torch.ops.cann_ops_transformer._compressor_forward_graph(
            x,
            wkv,
            wgate,
            state_cache,
            ape,
            cmp_ratio,
            state_block_table,
            cu_seqlens,
            seqused,
            start_pos,
            coff,
            cache_mode,
            False,
        )
        return cmp_kv, state_cache


_V2_GRAPH_OP = None


def _v2_graph_op():
    global _V2_GRAPH_OP
    if _V2_GRAPH_OP is None:
        from cann_ops_transformer.ops.attention import (
            compressor as _real,  # noqa: F401
        )

        _V2_GRAPH_OP = torch.ops.cann_ops_transformer._compressor_v2_forward_graph
    return _V2_GRAPH_OP


class CompressorV2GraphNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x,
        wkv,
        wgate,
        state_cache,
        cmp_ratio,
        ape=None,
        state_block_table=None,
        cu_seqlens=None,
        seqused=None,
        start_pos=None,
        coff=1,
        cache_mode=1,
    ):
        cmp_kv, _, _ = _v2_graph_op()(
            x=x,
            wkv=wkv,
            wgate=wgate,
            state_cache=state_cache,
            cmp_ratio=cmp_ratio,
            ape=ape,
            state_block_table=state_block_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            start_pos=start_pos,
            coff=coff,
            cache_mode=cache_mode,
            grad_enabled=False,
        )
        return cmp_kv, state_cache
