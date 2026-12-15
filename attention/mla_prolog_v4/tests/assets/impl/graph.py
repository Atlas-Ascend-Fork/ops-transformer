#!/usr/bin/python
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""使用公开算子入口的 TTK 图执行适配，静态缓冲区在捕获前准备。"""

import importlib
import logging

import torch


def _adapter():
    """返回即时执行适配模块，按需加载被测算子。"""
    return importlib.import_module("mla_prolog_v4_ttk_ops")


class MlaPrologV4AclGraph(torch.nn.Module):
    """ACLGraph 编译目标，返回 MLA 算子输出及原地更新后的 Cache。

    TTK 按参数名称分离静态权重、归一化权重和控制属性，将其传给 __init__；
    x、kv_cache、cache_index 及可选 scale/RoPE 张量传给 forward。
    必须保留全部控制属性，尤其不能将 PA_NZ 固定为 PA_BSND。
    """

    numerical_views = False

    def __init__(
        self,
        wqa,
        wqb,
        wkva,
        wkb,
        norm_weight_qa,
        norm_weight_kva,
        *,
        kv_cache=None,
        norm_eps=1e-5,
        qkv_quant_mode=0,
        cache_mode="PA_BSND",
        qr_scale=1.0,
        kvr_scale=1.0,
        rope_mode=1,
        return_qr=False,
        weight_format=None,
        **kwargs,
    ):
        super().__init__()
        adapter = _adapter()
        weight_format = adapter._resolve_weight_format(
            (wqa, wqb, wkva), kwargs.get("tensor_formats"), weight_format
        )
        # TTK 在设备绑定时依据 tensor_formats 完成 NZ 转换，捕获前仅保留已准备的权重缓冲区。

        self.register_buffer("wqa", wqa)
        self.register_buffer("wqb", wqb)
        self.register_buffer("wkva", wkva)
        self.register_buffer("wkb", wkb)
        self.register_buffer("norm_weight_qa", norm_weight_qa)
        self.register_buffer("norm_weight_kva", norm_weight_kva)
        # 在捕获前拒绝布尔模式和非有限标量，不执行静默强制转换。

        adapter._validate_unknown_attributes(kwargs)
        adapter._validate_weight_format(weight_format)
        (norm_eps, qr_scale, kvr_scale, qkv_mode, cache_mode, rope_mode) = (
            adapter._validate_attributes(
                norm_eps,
                qr_scale,
                kvr_scale,
                qkv_quant_mode,
                cache_mode,
                rope_mode,
                return_qr,
            )
        )
        self.norm_eps = norm_eps
        self.qkv_quant_mode = qkv_mode
        self.cache_mode = cache_mode
        self.qr_scale = qr_scale
        self.kvr_scale = kvr_scale
        self.rope_mode = rope_mode
        self.return_qr = return_qr
        # The public Python entry selects the registered graph overload during capture.
        from cann_ops_transformer.ops import mla_prolog_v2

        self._mla_op = mla_prolog_v2
        if self.numerical_views and qkv_mode:
            from .l2_views import hif8_table

            self.storage_size = kv_cache.untyped_storage().nbytes()
            self.offset = kv_cache.storage_offset()
            # TTK passes the same Cache to __init__ and forward. Expose the
            # entire allocation before capture so a numel-sized graph input
            # includes the prefix, page gaps and trailing bytes.
            storage = None
            self._cache_owner = None
            if (
                self.offset
                or self.storage_size != kv_cache.numel() * kv_cache.element_size()
            ):
                count = self.storage_size // kv_cache.element_size()
                storage = kv_cache.as_strided((count,), (1,), 0).detach()
                self._cache_owner = kv_cache
                logging.info(
                    "MLA v4 graph Cache: dtype=%s shape=%s stride=%s offset=%d storage_bytes=%d "
                    "flat_elements=%d FP32_buffer_bytes=%s",
                    kv_cache.dtype,
                    tuple(kv_cache.shape),
                    kv_cache.stride(),
                    self.offset,
                    self.storage_size,
                    count,
                    {
                        name: t.untyped_storage().nbytes()
                        for name, t in self.named_buffers()
                        if t.dtype == torch.float32
                    },
                )
            self.register_buffer("cache_storage", storage, persistent=False)
            table = hif8_table().to(wkb.device) if qkv_mode == 3 else None
            self.register_buffer("hif8_table", table)

    def forward(
        self,
        x,
        kv_cache,
        cache_index,
        quant_scale_kv=None,
        rope_sin=None,
        rope_cos=None,
    ):
        if self.numerical_views and self.qkv_quant_mode:
            from .l2_views import run_views

            # Direct callers may pass a different Cache between calls.
            storage = self.cache_storage if kv_cache is self._cache_owner else None
            return run_views(
                self._mla_op,
                x,
                self.wqa,
                self.wqb,
                self.wkva,
                self.wkb,
                self.norm_weight_qa,
                self.norm_weight_kva,
                kv_cache,
                cache_index,
                self.qkv_quant_mode,
                cache_mode=self.cache_mode,
                storage_size=self.storage_size,
                offset=self.offset,
                cache_storage=storage,
                table=self.hif8_table,
                quant_scale_kv=quant_scale_kv,
                rope_sin=rope_sin,
                rope_cos=rope_cos,
                norm_eps=self.norm_eps,
                qr_scale=self.qr_scale,
                kvr_scale=self.kvr_scale,
                rope_mode=self.rope_mode,
                return_qr=self.return_qr,
            )
        outputs = self._mla_op(
            x,
            self.wqa,
            self.wqb,
            self.wkva,
            self.wkb,
            self.norm_weight_qa,
            self.norm_weight_kva,
            kv_cache,
            cache_index,
            quant_scale_kv=quant_scale_kv,
            rope_sin=rope_sin,
            rope_cos=rope_cos,
            norm_eps=self.norm_eps,
            qkv_quant_mode=self.qkv_quant_mode,
            cache_mode=self.cache_mode,
            qr_scale=self.qr_scale,
            kvr_scale=self.kvr_scale,
            rope_mode=self.rope_mode,
            return_qr=self.return_qr,
        )
        return (*outputs, kv_cache)


class MlaPrologV4NumericalGraph(MlaPrologV4AclGraph):
    numerical_views = True
