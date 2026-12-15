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
    return importlib.import_module("quant_mla_ttk_ops")


class QuantMlaPrologAclGraph(torch.nn.Module):
    """ACLGraph 编译目标，将算子输出及原地更新的 Cache 交给 TTK。

    TTK 按参数名称将静态权重、MXFP8 权重 scale、归一化权重和控制属性传给 __init__；
    x、descale_x、kv_cache、cache_index 及可选 scale/RoPE 张量传给 forward。
    必须保留全部控制属性，尤其不能将 PA_NZ 固定为 PA_BSND。
    """

    numerical_views = False

    def __init__(
        self,
        wqa,
        wqb,
        wkva,
        wkb,
        descale_wqa,
        descale_wqb,
        descale_wkva,
        norm_weight_qa,
        norm_weight_kva,
        *,
        kv_cache=None,
        norm_eps=1e-5,
        w_qr_quant_mode=1,
        qkv_quant_mode=0,
        cache_mode=0,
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
        adapter._validate_unknown_attributes(kwargs)
        # 在构造图对象前按严格 bool 契约检查输入。
        adapter._validate_modes(
            qkv_quant_mode, w_qr_quant_mode, cache_mode, rope_mode, return_qr
        )
        from cann_ops_transformer.ops import quant_mla_prolog

        self.register_buffer("wqa", wqa)
        self.register_buffer("wqb", wqb)
        self.register_buffer("wkva", wkva)
        self.register_buffer("wkb", wkb)
        self.register_buffer("descale_wqa", descale_wqa)
        self.register_buffer("descale_wqb", descale_wqb)
        self.register_buffer("descale_wkva", descale_wkva)
        self.register_buffer("norm_weight_qa", norm_weight_qa)
        self.register_buffer("norm_weight_kva", norm_weight_kva)
        self.norm_eps = norm_eps
        self.w_qr_quant_mode = adapter._mode_int("w_qr_quant_mode", w_qr_quant_mode)
        self.qkv_quant_mode = adapter._mode_int("qkv_quant_mode", qkv_quant_mode)
        self.cache_mode = adapter._mode_int("cache_mode", cache_mode)
        self.qr_scale = qr_scale
        self.kvr_scale = kvr_scale
        self.rope_mode = adapter._mode_int("rope_mode", rope_mode)
        self.return_qr = return_qr
        # 实际格式查询属于主机调用，只在捕获前校验一次，不进入被跟踪的 forward。

        adapter._validate_device_formats(
            (wqa, wqb, wkva),
            (descale_wqa, descale_wqb, descale_wkva),
            None,
            adapter._mode_int("w_qr_quant_mode", w_qr_quant_mode),
            weight_format,
        )
        self._quant_op = quant_mla_prolog
        if self.numerical_views:
            from quant_l2_views import qr_decode_table

            self.storage_size = kv_cache.untyped_storage().nbytes()
            self.offset = kv_cache.storage_offset()
            # TTK passes the same Cache to __init__ and forward. A graph backend
            # may copy only the logical elements of a strided input. Expose the
            # full allocation to the graph instead, without copying its bytes.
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
                    "Quant MLA graph Cache: dtype=%s shape=%s stride=%s offset=%d storage_bytes=%d "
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
            table = qr_decode_table(self.w_qr_quant_mode, wkb.device, self.return_qr)
            self.register_buffer("qr_table", table)

    def forward(
        self,
        x,
        descale_x,
        kv_cache,
        cache_index,
        quant_scale_kv=None,
        rope_sin=None,
        rope_cos=None,
    ):
        args = (
            x,
            self.wqa,
            self.wqb,
            self.wkva,
            self.wkb,
            descale_x,
            self.descale_wqa,
            self.descale_wqb,
            self.descale_wkva,
            self.norm_weight_qa,
            self.norm_weight_kva,
            kv_cache,
            cache_index,
        )
        options = dict(
            quant_scale_kv=quant_scale_kv,
            rope_sin=rope_sin,
            rope_cos=rope_cos,
            norm_eps=self.norm_eps,
            w_qr_quant_mode=self.w_qr_quant_mode,
            qkv_quant_mode=self.qkv_quant_mode,
            cache_mode=self.cache_mode,
            qr_scale=self.qr_scale,
            kvr_scale=self.kvr_scale,
            rope_mode=self.rope_mode,
            return_qr=self.return_qr,
        )
        if self.numerical_views:
            from quant_l2_views import run_views

            # A direct caller may pass a different Cache on a later call.
            storage = self.cache_storage if kv_cache is self._cache_owner else None
            return run_views(
                self._quant_op,
                *args,
                storage_size=self.storage_size,
                cache_storage=storage,
                offset=self.offset,
                table=self.qr_table,
                **options,
            )
        outputs = self._quant_op(*args, **options)
        return (*outputs, kv_cache)


class QuantMlaPrologNumericalGraph(QuantMlaPrologAclGraph):
    numerical_views = True
