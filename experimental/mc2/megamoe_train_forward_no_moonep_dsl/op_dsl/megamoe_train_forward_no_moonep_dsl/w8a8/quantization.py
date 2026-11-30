"""V1.6 Q_K packing for input rows and the original mode1 ACTQ slots.

The Q_K vector arithmetic follows mega_moe_forward/mx_quant.py. The original
CANN Open Software License attribution for SwiGLU and the stage code is retained.
"""

import cannbotdsl as dsl
from cannbotdsl import dtypes, reg
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait

from ..common.device import scalar_min
from ..common.reserves import write_ab_rows
from ..common.swiglu import swiglu_tile


MX_GROUP = 32
_FP32_LANES = 64
_BF16_LANES = 128
_BF16_MAGNITUDE_MASK = 0x7FFF
_BF16_LANE_GROUP_SHIFT = 6
_INPUT_CHUNK = 2 * _BF16_LANES
_INPUT_GROUP_INDEX_SHIFT = 4
_INPUT_SCALE_INDEX_SHIFT = 3
_FP32_EXP_SHIFT = 23
_BF16_BITS_SHIFT = 16
_BF16_EXP_SHIFT = 7
# BF16 bit floor that encodes the minimum E8M0 scale (2**-75).
_BF16_MIN_AMAX_BITS = 0x1E3C
_BF16_SCALE_ROUND = 31
_E8M0_BIAS = 127
_E4M3_MAX_EXP = 8
_E4M3_MAX = 448.0


@dsl.jit
def _scale_code(maximum, full):
    bits = reg.vshr(
        reg.vreinterpret(maximum, dtypes.uint32), _BF16_BITS_SHIFT, mask=full
    )
    bounded = reg.vmaxs(
        reg.vreinterpret(bits, dtypes.int32), _BF16_MIN_AMAX_BITS, mask=full
    )
    rounded = reg.vreinterpret(
        reg.vadds(bounded, _BF16_SCALE_ROUND, mask=full), dtypes.uint32
    )
    exponent = reg.vshr(rounded, _BF16_EXP_SHIFT, mask=full)
    return reg.vadds(
        reg.vreinterpret(exponent, dtypes.int32), -_E4M3_MAX_EXP, mask=full
    )


@dsl.jit
def _mx_inverse(scale_code, full):
    bias_twice = reg.vdups(2 * _E8M0_BIAS, dtypes.int32)
    inverse_bits = reg.vreinterpret(
        reg.vsub(bias_twice, scale_code, mask=full), dtypes.uint32
    )
    return reg.vreinterpret(
        reg.vshl(inverse_bits, _FP32_EXP_SHIFT, mask=full), dtypes.float32
    )


@dsl.jit
def _cast_mx64(values, inverse, maximum, full, zero, output_layout):
    scaled = reg.vmul(values, inverse, mask=full)
    scaled = reg.vmins(reg.vmaxs(scaled, -_E4M3_MAX, mask=full), _E4M3_MAX, mask=full)
    zero_group = reg.veqs(maximum, 0.0, mask=full)
    scaled = reg.vselect(zero, scaled, cond_mask=zero_group)
    return reg.vcast(
        scaled,
        dtypes.float8_e4m3fn,
        mask=full,
        rounding="rn",
        saturate=True,
        reg_layout=output_layout,
    )


@dsl.jit
def _write_mx64(values, maximum, out_q, out_scale, q_offset, scale_offset, full, zero):
    scale_code = _scale_code(maximum, full)
    inverse = _mx_inverse(scale_code, full)
    fp8 = _cast_mx64(values, inverse, maximum, full, zero, dsl.RegLayout.ZERO)
    reg.vstore_pack(out_q, q_offset, fp8, full, pack_mode="b32_to_b8")
    right_code = reg.vdup(scale_code, mask=full, position="highest")
    reg.vstore_first(
        out_scale, scale_offset, reg.vreinterpret_lanes(scale_code, dtypes.uint8)
    )
    reg.vstore_first(
        out_scale, scale_offset + 1, reg.vreinterpret_lanes(right_code, dtypes.uint8)
    )


@dsl.jit
def _write_grouped_mx64(
    bf16_lanes,
    maxima,
    gather_index,
    out_q,
    out_scale,
    q_offset,
    scale_offset,
    full,
    full_bf16,
    zero,
):
    maximum_bf16 = reg.vreinterpret(
        reg.vgather_reg(maxima, gather_index), dtypes.bfloat16
    )
    maximum = reg.vcast(
        maximum_bf16, dtypes.float32, mask=full_bf16, reg_layout=dsl.RegLayout.ZERO
    )
    values = reg.vcast(
        bf16_lanes, dtypes.float32, mask=full_bf16, reg_layout=dsl.RegLayout.ZERO
    )
    _write_mx64(values, maximum, out_q, out_scale, q_offset, scale_offset, full, zero)


@dsl.jit
def _pack_mx_rows(activation, out_q, out_scale, elements, full, full_bf16):
    lane = reg.varange(0, dtypes.uint16)
    low_index = reg.vshr(lane, _BF16_LANE_GROUP_SHIFT, mask=full_bf16)
    high_index = reg.vadds(low_index, _FP32_LANES // MX_GROUP, mask=full_bf16)
    magnitude_mask = reg.vdups(_BF16_MAGNITUDE_MASK, dtypes.uint16)
    zero = reg.vdups(0.0, dtypes.float32)
    for block in dsl.range(elements // _BF16_LANES):
        q_offset = block * _BF16_LANES
        scale_offset = q_offset // MX_GROUP
        packed = reg.vload(activation, q_offset)
        absolute = reg.vbitwise_and(
            reg.vreinterpret(packed, dtypes.uint16), magnitude_mask, mask=full_bf16
        )
        even, odd = reg.vdeinterleave(absolute, absolute)
        pairs = reg.vmax(even, odd, mask=full_bf16)
        maxima = reg.vreduce_max_datablock(pairs, mask=full_bf16)
        low = reg.vload_unpack(activation, q_offset, unpack_mode="b16_to_b32")
        high = reg.vload_unpack(
            activation, q_offset + _FP32_LANES, unpack_mode="b16_to_b32"
        )
        _write_grouped_mx64(
            low,
            maxima,
            low_index,
            out_q,
            out_scale,
            q_offset,
            scale_offset,
            full,
            full_bf16,
            zero,
        )
        _write_grouped_mx64(
            high,
            maxima,
            high_index,
            out_q,
            out_scale,
            q_offset + _FP32_LANES,
            scale_offset + _FP32_LANES // MX_GROUP,
            full,
            full_bf16,
            zero,
        )


@dsl.jit
def quantize_bf16(values, q, scale, elements):
    # Both call sites contain an integral number of 128-value vector blocks.
    with dsl.vf(mode="simd"):
        reg.vmem_bar("vst_vld")
        _pack_mx_rows(values, q, scale, elements, reg.full_mask(32), reg.full_mask(16))


@dsl.jit
def _quantize_input_bf16(values, q, scale, elements):
    with dsl.vf(mode="simd"):
        reg.vmem_bar("vst_vld")
        full = reg.full_mask(32)
        full_bf16 = reg.full_mask(16)
        full_u8 = reg.full_mask(8)
        scale_mask, _ = reg.update_mask(_INPUT_CHUNK // MX_GROUP, elem_bits=8)
        scale_cursor = reg.vstore_unalign_begin(scale)
        magnitude_mask = reg.vdups(_BF16_MAGNITUDE_MASK, dtypes.uint16)
        zero = reg.vdups(0.0, dtypes.float32)
        groups = reg.vshr(
            reg.varange(0, dtypes.uint16), _INPUT_GROUP_INDEX_SHIFT, mask=full_bf16
        )
        # Each FP32 lane represents one quartet; the first lane of each group holds its scale.
        scale_lanes = reg.vshl(
            reg.varange(0, dtypes.uint32), _INPUT_SCALE_INDEX_SHIFT, mask=full
        )
        scale_lanes = reg.vbitwise_and(
            scale_lanes, reg.vdups(_FP32_LANES - 1, dtypes.uint32), mask=full
        )
        for block in dsl.range(elements // _INPUT_CHUNK):
            q_offset = block * _INPUT_CHUNK
            even, odd = reg.vload_deinterleave(values, q_offset, width="b16")
            even_abs = reg.vbitwise_and(
                reg.vreinterpret(even, dtypes.uint16), magnitude_mask, mask=full_bf16
            )
            odd_abs = reg.vbitwise_and(
                reg.vreinterpret(odd, dtypes.uint16), magnitude_mask, mask=full_bf16
            )
            pairs = reg.vmax(even_abs, odd_abs, mask=full_bf16)
            maxima = reg.vreduce_max_datablock(pairs, mask=full_bf16)
            maximum_bf16 = reg.vreinterpret(
                reg.vgather_reg(maxima, groups), dtypes.bfloat16
            )
            maximum = reg.vcast(
                maximum_bf16,
                dtypes.float32,
                mask=full_bf16,
                reg_layout=dsl.RegLayout.ZERO,
            )
            scale_code = _scale_code(maximum, full)
            inverse = _mx_inverse(scale_code, full)

            # Widen the four interleaved positions and write each back to its byte in the quartet.
            p0 = reg.vcast(
                even, dtypes.float32, mask=full_bf16, reg_layout=dsl.RegLayout.ZERO
            )
            p1 = reg.vcast(
                odd, dtypes.float32, mask=full_bf16, reg_layout=dsl.RegLayout.ZERO
            )
            p2 = reg.vcast(
                even, dtypes.float32, mask=full_bf16, reg_layout=dsl.RegLayout.ONE
            )
            p3 = reg.vcast(
                odd, dtypes.float32, mask=full_bf16, reg_layout=dsl.RegLayout.ONE
            )
            q0 = _cast_mx64(p0, inverse, maximum, full, zero, dsl.RegLayout.ZERO)
            q1 = _cast_mx64(p1, inverse, maximum, full, zero, dsl.RegLayout.ONE)
            q2 = _cast_mx64(p2, inverse, maximum, full, zero, dsl.RegLayout.TWO)
            q3 = _cast_mx64(p3, inverse, maximum, full, zero, dsl.RegLayout.THREE)
            q01 = reg.vbitwise_or(
                reg.vreinterpret(q0, dtypes.uint8),
                reg.vreinterpret(q1, dtypes.uint8),
                mask=full_u8,
            )
            q23 = reg.vbitwise_or(
                reg.vreinterpret(q2, dtypes.uint8),
                reg.vreinterpret(q3, dtypes.uint8),
                mask=full_u8,
            )
            reg.vstore(q, q_offset, reg.vbitwise_or(q01, q23, mask=full_u8), full_u8)
            scale_codes = reg.vgather_reg(
                reg.vreinterpret(scale_code, dtypes.uint32), scale_lanes
            )
            packed_scales = reg.vpack(
                reg.vpack(scale_codes, dtypes.uint16), dtypes.uint8
            )
            packed = reg.vsqueeze_and_storeunalign_init(packed_scales, mask=scale_mask)
            reg.vsqueeze_and_storeunalign(scale, 0, packed, scale_cursor)
        reg.vstore_unalign_post(scale, 0, scale_cursor)


@dsl.jit
def consume_fixed_shared(
    storage, quant_gm, scale_gm, ready, index, rows, activation_clamp
):
    compact = storage[:65536,].view(dtype=dtypes.bfloat16)
    q = storage[65536:98304,]
    scale = storage[98304:99328,]
    swiglu_tile(
        storage.view(dtype=dtypes.bfloat16),
        compact,
        compact,
        rows,
        128,
        0,
        activation_clamp,
    )
    quantize_bf16(compact, q, scale, rows * 128)
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
    dsl.mem_copy(
        quant_gm,
        q.reinterpret(dtypes.uint8, dsl.make_layout((rows, 128), stride=(128, 1))),
    )
    dsl.mem_copy(
        scale_gm,
        scale.reinterpret(dtypes.uint8, dsl.make_layout((rows, 4), stride=(4, 1))),
    )
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
    dsl.scalar.vec_store_bypass(ready.ptr((index,)), 1, atomic_add=True)


@dsl.jit
def quantize_shared_half(storage, quant_gm, scale_gm, rows, first, activation_clamp):
    # Keep all scratch in this half after the raw bits from it retire.
    begin = first * 512
    half = storage[begin : begin + 65536,]
    compact = half[:32768,].view(dtype=dtypes.bfloat16)
    q = half[32768:49152,]
    scale = half[49152:49664,]
    swiglu_tile(
        half.view(dtype=dtypes.bfloat16),
        compact,
        compact,
        rows,
        128,
        0,
        activation_clamp,
    )
    quantize_bf16(compact, q, scale, rows * 128)
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 0)
    dsl.mem_copy(
        quant_gm[first : first + rows, 0:128],
        q.reinterpret(dtypes.uint8, dsl.make_layout((rows, 128), stride=(128, 1))),
    )
    dsl.mem_copy(
        scale_gm[first : first + rows, 0:4],
        scale.reinterpret(dtypes.uint8, dsl.make_layout((rows, 4), stride=(4, 1))),
    )


@dsl.jit
def consume_fixed_shared_with_reserve(
    storage, quant_gm, scale_gm, ready, index, rows, a, b, activation_clamp
):
    first = scalar_min(rows, 128)
    # The original FIX ready is received on V. Forward that edge to the
    # first MTE3 user of this slot, then wait before any in-place overwrite.
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, 1)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, 1)
    write_ab_rows(storage, a, b, 0, 1, first, 0, 0)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 1)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 1)
    if rows > 128:
        write_ab_rows(storage, a, b, 128, 1, rows - 128, 128, 0)
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 1)
    quantize_shared_half(storage, quant_gm, scale_gm, first, 0, activation_clamp)
    if rows > 128:
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 1)
        quantize_shared_half(
            storage, quant_gm, scale_gm, rows - 128, 128, activation_clamp
        )
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 0)
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.S, 0)
    dsl.scalar.vec_store_bypass(ready.ptr((index,)), 1, atomic_add=True)


class InputQuantSlot:
    def __init__(self, ub, index, layout):
        h, rec = layout.config.hidden, layout.record_bytes
        begin = index * (2 * h + rec)
        self.x = dsl.make_buffer(ub[begin : begin + 2 * h,].view(dtype=dtypes.bfloat16))
        self.record = dsl.make_buffer(ub[begin + 2 * h : begin + 2 * h + rec,])
        self.q = self.record[:h,]
        self.scale = self.record[
            layout.dispatch.token_bytes : layout.record_weight_offset,
        ]
        self.alpha = self.record[layout.record_weight_offset :,].view(
            dtype=dtypes.float32
        )


@dsl.jit
def make_input_quant_slots(layout):
    ub = dsl.UB.view((262144,), dtype=dtypes.uint8)
    return InputQuantSlot(ub, 0, layout), InputQuantSlot(ub, 1, layout)


@dsl.jit
def quantize_input_row(layout, slot, event, x, alpha, records, row):
    h, k = layout.config.hidden, layout.config.topk
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, event)
    dsl.mem_copy(slot.x.view((1, h)), x[row : row + 1, 0:h])
    dsl.mem_copy(slot.alpha[:k,].view((1, k)), alpha[row : row + 1, 0:k])
    vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.V, event)
    vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.V, event)
    _quantize_input_bf16(slot.x, slot.q, slot.scale, h)
    vec_sync_notify(dsl.PIPE.V, dsl.PIPE.MTE3, event)
    vec_sync_wait(dsl.PIPE.V, dsl.PIPE.MTE3, event)
    dsl.mem_copy(
        records[row : row + 1, 0 : layout.record_bytes],
        slot.record.view((1, layout.record_bytes)),
    )
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, event)


@dsl.jit
def quantize_input(layout, x, alpha, records, begin, end, slots=None):
    if dsl.const_expr(slots is None):
        slots = make_input_quant_slots(layout)
    first, second = slots
    if begin < end:
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 0)
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 1)
        for row in dsl.range(begin, end, 2):
            quantize_input_row(layout, first, 0, x, alpha, records, row)
            if row + 1 < end:
                quantize_input_row(layout, second, 1, x, alpha, records, row + 1)
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 0)
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 1)
