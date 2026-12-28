# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from cann_ops_transformer.op_builder import OpBuilder, get_as_library


class MoeGatingTopKBuilder(OpBuilder):
    def sources(self):
        return [self.resolve_source("moe_gating_top_k.cpp")]

    def schema(self):
        return (
            "moe_gating_top_k(Tensor x, int k, *, Tensor? bias=None, Tensor? input_ids=None, "
            "Tensor? tid2eid=None, Tensor? additional_bias=None, Tensor? token_mask=None, "
            "int k_group=1, int group_count=1, float routed_scaling_factor=1., float eps=1e-20, "
            "int group_select_mode=0, int renorm=0, int norm_type=0, bool out_flag=False) "
            "-> (Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @torch.library.impl(get_as_library(), self.name, "Meta")
        def meta(x, k, **kwargs):
            shape = (x.size(0), k)
            return (
                x.new_empty(shape),
                x.new_empty(shape, dtype=torch.int32),
                x.new_empty(x.shape, dtype=torch.float32),
            )


_builder = MoeGatingTopKBuilder("moe_gating_top_k", category="moe")
_builder.ensure_initialized()


@torch.library.impl(get_as_library(), _builder.name, "PrivateUse1")
def _run(
    x,
    k,
    *,
    bias=None,
    input_ids=None,
    tid2eid=None,
    additional_bias=None,
    token_mask=None,
    k_group=1,
    group_count=1,
    routed_scaling_factor=1.0,
    eps=1e-20,
    group_select_mode=0,
    renorm=0,
    norm_type=0,
    out_flag=False,
):
    return _builder.load().moe_gating_top_k(
        x,
        k,
        bias,
        input_ids,
        tid2eid,
        additional_bias,
        token_mask,
        k_group,
        group_count,
        routed_scaling_factor,
        eps,
        group_select_mode,
        renorm,
        norm_type,
        out_flag,
    )


moe_gating_top_k = torch.ops.cann_ops_transformer.moe_gating_top_k.default
