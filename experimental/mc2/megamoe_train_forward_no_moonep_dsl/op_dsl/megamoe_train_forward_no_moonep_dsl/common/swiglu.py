"""BF16 SwiGLU used between the two expert projections."""

import cannbotdsl as dsl
from cannbotdsl import dtypes, reg

from .geometry import META_WORDS, WEIGHT_INDEX


# Adapted from Huawei Technologies' swiglu_activation.h, 2026.
# Licensed under CANN Open Software License Agreement Version 2.0; see LICENSE.


@dsl.jit
def swiglu_tile(
    input_ub,
    output_ub,
    metadata_ub,
    rows,
    columns,
    topk_weights_type,
    activation_clamp,
    uniform_weight=False,
    weight_bits=0,
):
    # Each UB row contains a gate slice followed by the matching up slice.
    with dsl.vf(mode="simd"):
        mask = reg.full_mask(32)
        input_mask, _ = reg.update_mask(128, elem_bits=16)
        for row in dsl.range(rows):
            if dsl.const_expr(topk_weights_type == 1):
                if dsl.const_expr(uniform_weight):
                    weight = reg.vreinterpret(
                        reg.vdups(weight_bits, dtypes.int32), dtypes.float32
                    )
                else:
                    weight = reg.vload_broadcast(
                        metadata_ub, row * META_WORDS + WEIGHT_INDEX
                    )
            for col in dsl.range(columns // 64):
                offset = row * (2 * columns) + col * 64
                gate_bf16 = reg.vload_unpack(input_ub, offset, unpack_mode="b16_to_b32")
                up_bf16 = reg.vload_unpack(
                    input_ub, offset + columns, unpack_mode="b16_to_b32"
                )
                gate = reg.vcast(
                    gate_bf16,
                    dtypes.float32,
                    mask=input_mask,
                    reg_layout=dsl.RegLayout.ZERO,
                )
                up = reg.vcast(
                    up_bf16,
                    dtypes.float32,
                    mask=input_mask,
                    reg_layout=dsl.RegLayout.ZERO,
                )
                if dsl.const_expr(activation_clamp is not None):
                    gate = reg.vmins(gate, activation_clamp, mask=mask)
                    up = reg.vmins(up, activation_clamp, mask=mask)
                    up = reg.vmaxs(up, -activation_clamp, mask=mask)
                neg = reg.vmuls(gate, -1.0, mask=mask)
                exponent = reg.vexp(neg, mask=mask)
                denominator = reg.vadds(exponent, 1.0, mask=mask)
                sigmoid = reg.vdiv(gate, denominator, mask=mask)
                result = reg.vmul(sigmoid, up, mask=mask)
                if dsl.const_expr(topk_weights_type == 1):
                    result = reg.vmul(result, weight, mask=mask)
                rounded = reg.vcast(
                    result,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding="rn",
                    saturate=False,
                    reg_layout=dsl.RegLayout.ZERO,
                )
                reg.vstore_pack(
                    output_ub,
                    row * columns + col * 64,
                    rounded,
                    mask,
                    pack_mode="b32_to_b16",
                )
