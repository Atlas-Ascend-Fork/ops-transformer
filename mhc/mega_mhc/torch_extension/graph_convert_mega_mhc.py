# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lower the MegaMhc Torch operator to one TorchAir GE node."""

from typing import Optional

try:
    import torch
    import torch_npu
    import torchair
    from torchair.ge import attr
    from torchair.ge._ge_graph import Tensor, TensorSpec, auto_convert_to_tensor
    from torchair._ge_concrete_graph.compat_ir import IrDef, ge_op
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )
    from torchair._ge_concrete_graph.utils import force_op_unknown_shape

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False


if _TORCHAIR_AVAILABLE:

    @auto_convert_to_tensor(
        [False] * 11,
        [False] * 7 + [True] * 4,
    )
    def MegaMhc(
        x: Tensor,
        residual: Tensor,
        post_mix: Tensor,
        fn: Tensor,
        mix_scales: Tensor,
        mix_bases: Tensor,
        rms_norm_1_weight: Tensor,
        comb_res_mix: Optional[Tensor] = None,
        shifted_prev_mix: Optional[Tensor] = None,
        rms_norm_0_weight: Optional[Tensor] = None,
        rms_norm_mid_weight: Optional[Tensor] = None,
        *,
        rms_norm_eps: float = 1e-6,
        hc_norm_eps: float = 1e-6,
        hc_pre_eps: float = 1e-6,
        op_impl_mode: int = 0,
        hc_mult: int = 4,
        hc_post_scale: float = 2.0,
        sinkhorn_eps: float = 1e-6,
        num_sinkhorn_iters: int = 0,
        rms_norm_scale: float = 1.0,
        output_mode: int = 0,
        dependencies=None,
        node_name=None,
    ):
        """REG_OP(MegaMhc)
        .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
        .INPUT(residual, TensorType({DT_FLOAT16, DT_BF16}))
        .INPUT(post_mix, TensorType({DT_FLOAT}))
        .INPUT(fn, TensorType({DT_FLOAT}))
        .INPUT(mix_scales, TensorType({DT_FLOAT}))
        .INPUT(mix_bases, TensorType({DT_FLOAT}))
        .INPUT(rms_norm_1_weight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
        .OPTIONAL_INPUT(comb_res_mix, TensorType({DT_FLOAT}))
        .OPTIONAL_INPUT(shifted_prev_mix, TensorType({DT_FLOAT}))
        .OPTIONAL_INPUT(rms_norm_0_weight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
        .OPTIONAL_INPUT(rms_norm_mid_weight, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
        .ATTR(rms_norm_eps, Float, 1e-6)
        .ATTR(hc_norm_eps, Float, 1e-6)
        .ATTR(hc_pre_eps, Float, 1e-6)
        .ATTR(op_impl_mode, Int, 0)
        .ATTR(hc_mult, Int, 4)
        .ATTR(hc_post_scale, Float, 2.0)
        .ATTR(sinkhorn_eps, Float, 1e-6)
        .ATTR(num_sinkhorn_iters, Int, 0)
        .ATTR(rms_norm_scale, Float, 1.0)
        .ATTR(output_mode, Int, 0)
        .OUTPUT(new_residual, TensorType({DT_FLOAT16, DT_BF16}))
        .OUTPUT(new_post_mix, TensorType({DT_FLOAT}))
        .OUTPUT(new_comb_res_mix, TensorType({DT_FLOAT}))
        .OUTPUT(new_prev_mix, TensorType({DT_FLOAT}))
        .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16}))
        .OUTPUT(y_quant, TensorType({DT_FLOAT8_E4M3FN}))
        .OUTPUT(y_scale, TensorType({DT_FLOAT8_E8M0}))

        Keep all seven GE output indices; InferShape assigns empty shapes to
        inactive optional outputs. The FX converter restores their None slots.
        """
        return ge_op(
            op_type="MegaMhc",
            inputs={
                "x": x,
                "residual": residual,
                "post_mix": post_mix,
                "fn": fn,
                "mix_scales": mix_scales,
                "mix_bases": mix_bases,
                "rms_norm_1_weight": rms_norm_1_weight,
                "comb_res_mix": comb_res_mix,
                "shifted_prev_mix": shifted_prev_mix,
                "rms_norm_0_weight": rms_norm_0_weight,
                "rms_norm_mid_weight": rms_norm_mid_weight,
            },
            attrs={
                "rms_norm_eps": attr.Float(rms_norm_eps),
                "hc_norm_eps": attr.Float(hc_norm_eps),
                "hc_pre_eps": attr.Float(hc_pre_eps),
                "op_impl_mode": attr.Int(op_impl_mode),
                "hc_mult": attr.Int(hc_mult),
                "hc_post_scale": attr.Float(hc_post_scale),
                "sinkhorn_eps": attr.Float(sinkhorn_eps),
                "num_sinkhorn_iters": attr.Int(num_sinkhorn_iters),
                "rms_norm_scale": attr.Float(rms_norm_scale),
                "output_mode": attr.Int(output_mode),
            },
            outputs=[
                "new_residual",
                "new_post_mix",
                "new_comb_res_mix",
                "new_prev_mix",
                "y",
                "y_quant",
                "y_scale",
            ],
            dependencies=dependencies,
            node_name=node_name,
            ir=IrDef("MegaMhc")
            .input("x", "DT_FLOAT16, DT_BF16")
            .input("residual", "DT_FLOAT16, DT_BF16")
            .input("post_mix", "DT_FLOAT")
            .input("fn", "DT_FLOAT")
            .input("mix_scales", "DT_FLOAT")
            .input("mix_bases", "DT_FLOAT")
            .input("rms_norm_1_weight", "DT_FLOAT, DT_FLOAT16, DT_BF16")
            .optional_input("comb_res_mix", "DT_FLOAT")
            .optional_input("shifted_prev_mix", "DT_FLOAT")
            .optional_input("rms_norm_0_weight", "DT_FLOAT, DT_FLOAT16, DT_BF16")
            .optional_input("rms_norm_mid_weight", "DT_FLOAT, DT_FLOAT16, DT_BF16")
            .attr("rms_norm_eps", attr.Float(1e-6))
            .attr("hc_norm_eps", attr.Float(1e-6))
            .attr("hc_pre_eps", attr.Float(1e-6))
            .attr("op_impl_mode", attr.Int(0))
            .attr("hc_mult", attr.Int(4))
            .attr("hc_post_scale", attr.Float(2.0))
            .attr("sinkhorn_eps", attr.Float(1e-6))
            .attr("num_sinkhorn_iters", attr.Int(0))
            .attr("rms_norm_scale", attr.Float(1.0))
            .attr("output_mode", attr.Int(0))
            .output("new_residual", "DT_FLOAT16, DT_BF16")
            .output("new_post_mix", "DT_FLOAT")
            .output("new_comb_res_mix", "DT_FLOAT")
            .output("new_prev_mix", "DT_FLOAT")
            .output("y", "DT_FLOAT16, DT_BF16")
            .output("y_quant", "DT_FLOAT8_E4M3FN")
            .output("y_scale", "DT_FLOAT8_E8M0"),
        )

    @register_fx_node_ge_converter(torch.ops.cann_ops_transformer.mega_mhc.default)
    def convert_mega_mhc(
        x: Tensor,
        residual: Tensor,
        post_mix: Tensor,
        fn: Tensor,
        mix_scales: Tensor,
        mix_bases: Tensor,
        rms_norm_1_weight: Tensor,
        *,
        comb_res_mix: Optional[Tensor] = None,
        shifted_prev_mix: Optional[Tensor] = None,
        rms_norm_0_weight: Optional[Tensor] = None,
        rms_norm_mid_weight: Optional[Tensor] = None,
        rms_norm_eps: float = 1e-6,
        hc_norm_eps: float = 1e-6,
        hc_pre_eps: float = 1e-6,
        inner_precise: int = 0,
        hc_mult: int = 4,
        hc_post_scale: float = 2.0,
        sinkhorn_eps: float = 1e-6,
        num_sinkhorn_iters: int = 0,
        rms_norm_scale: float = 1.0,
        output_mode: int = 0,
        meta_outputs: TensorSpec = None,
    ):
        """Match the Torch schema, including inactive optional output slots."""
        outputs = MegaMhc(
            x,
            residual,
            post_mix,
            fn,
            mix_scales,
            mix_bases,
            rms_norm_1_weight,
            comb_res_mix,
            shifted_prev_mix,
            rms_norm_0_weight,
            rms_norm_mid_weight,
            rms_norm_eps=rms_norm_eps,
            hc_norm_eps=hc_norm_eps,
            hc_pre_eps=hc_pre_eps,
            op_impl_mode=inner_precise,
            hc_mult=hc_mult,
            hc_post_scale=hc_post_scale,
            sinkhorn_eps=sinkhorn_eps,
            num_sinkhorn_iters=num_sinkhorn_iters,
            rms_norm_scale=rms_norm_scale,
            output_mode=output_mode,
        )
        # Keep runtime tiling/template dispatch even for concrete Dynamo shapes.
        force_op_unknown_shape(outputs[0])
        return (
            outputs[0],
            outputs[1],
            outputs[2],
            outputs[3] if shifted_prev_mix is not None else None,
            outputs[4] if output_mode == 0 else None,
            outputs[5] if output_mode == 1 else None,
            outputs[6] if output_mode == 1 else None,
        )
