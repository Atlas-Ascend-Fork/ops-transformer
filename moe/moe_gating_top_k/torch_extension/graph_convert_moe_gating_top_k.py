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

try:
    from torchair import ge
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )
except ImportError:
    ge = None

if ge is not None:

    @register_fx_node_ge_converter(
        torch.ops.cann_ops_transformer.moe_gating_top_k.default
    )
    def convert(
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
        meta_outputs=None,
    ):
        return ge.custom_op(
            "MoeGatingTopK",
            inputs={
                "x": x,
                "bias": bias,
                "input_ids": input_ids,
                "tid2eid": tid2eid,
                "additional_bias": additional_bias,
                "token_mask": token_mask,
            },
            attrs={
                "k": ge.attr.Int(k),
                "k_group": ge.attr.Int(k_group),
                "group_count": ge.attr.Int(group_count),
                "routed_scaling_factor": ge.attr.Float(routed_scaling_factor),
                "eps": ge.attr.Float(eps),
                "group_select_mode": ge.attr.Int(group_select_mode),
                "renorm": ge.attr.Int(renorm),
                "norm_type": ge.attr.Int(norm_type),
                "out_flag": ge.attr.Bool(out_flag),
            },
            outputs=["y", "expert_idx", "out"],
        )
