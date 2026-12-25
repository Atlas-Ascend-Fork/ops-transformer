#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

__golden__ = {
    "kernel": {"moe_init_routing_v3": "MoeInitRoutingV3"},
}

__input__ = {
    "kernel": {"moe_init_routing_v3": "MoeInitRoutingV3_input"},
}

__spec__ = {
    "moe_init_routing_v3": "MoeInitRoutingV3KernelSpec",
    "aclnnMoeInitRoutingV3": "AclnnMoeInitRoutingV3Spec",
    "torch_npu.npu_moe_init_routing_v2": "E2eMoeInitRoutingV3Spec",
}

import numpy


def resolve_numpy_dtype(dtype_name):
    try:
        from ttk.utilities.dtypes import resolve_numpy_dtype as resolve
    except ImportError:
        # Standalone golden runs and older TTK versions lack the resolver.
        if dtype_name in ("float8_e4m3fn", "float8_e5m2"):
            import ml_dtypes

            return getattr(ml_dtypes, dtype_name)
        if dtype_name in ("float8_e8m0", "float4_e2m1", "float4_e1m2", "hifloat8"):
            import en_dtypes

            return getattr(en_dtypes, dtype_name)
        raise

    return resolve(dtype_name)


def numpy_float8_e4m3fn():
    return resolve_numpy_dtype("float8_e4m3fn")


def numpy_float8_e5m2():
    return resolve_numpy_dtype("float8_e5m2")


def numpy_float8_e8m0():
    return resolve_numpy_dtype("float8_e8m0")


def numpy_float4_e2m1():
    return resolve_numpy_dtype("float4_e2m1")


def numpy_float4_e1m2():
    return resolve_numpy_dtype("float4_e1m2")


def numpy_hifloat8():
    return resolve_numpy_dtype("hifloat8")


# Golden-only marker for undefined SCATTER padding. GATHER's -1 is defined
# output and must still be compared. This never changes the allocated shape.
_UNDEFINED_SCATTER_ROW_IDX = -2


def MoeInitRoutingV3_input(*input_arrays, **kwargs):
    return tuple(input_arrays)


def To_BF16(x):
    x = numpy.float64(x)
    tmp = numpy.abs(x)
    E = numpy.floor(numpy.log2(tmp + 2 ** (-1000)))
    E = -126 if E < -126 else E
    res = numpy.round(x * 2 ** (-E + 7)) * 2 ** (E - 7)
    return res


def To_BF16_Array(x):
    x = numpy.asarray(x, dtype=numpy.float64)
    tmp = numpy.abs(x)
    E = numpy.floor(numpy.log2(tmp + 2 ** (-1000)))
    E = numpy.maximum(E, -126)
    res = numpy.round(x * 2 ** (-E + 7)) * 2 ** (E - 7)
    return res


def _float32_to_bf16_trunc_bits(x):
    x_f32 = numpy.asarray(x, dtype=numpy.float32)
    return (x_f32.view(numpy.uint32) >> 16).astype(numpy.uint16)


def _bf16_bits_to_float32(x):
    bits = numpy.asarray(x, dtype=numpy.uint16)
    return (bits.astype(numpy.uint32) << 16).view(numpy.float32)


def _row_amax(x_abs):
    """逐行绝对值最大。cols==0 时 kernel 提前返回不写 scale 输出（保持零初始化），
    golden 需返回 0 而不是对空 axis 归约报错。"""
    if x_abs.shape[-1] == 0:
        return numpy.zeros(x_abs.shape[:-1] + (1,), dtype=x_abs.dtype)
    return numpy.max(x_abs, axis=-1, keepdims=True)


def _mxfp8_roundscale_quant_numpy(x, dst_type_str, clamp_amax=False, block_size=32):
    x_array = numpy.asarray(x)
    x_f32 = x_array.astype(numpy.float32)
    rows, cols = x_f32.shape
    valid_scale_cols = (cols + block_size - 1) // block_size
    scale_cols = ((valid_scale_cols + 1) // 2) * 2
    fp8_emax = 15 if dst_type_str == "float8_e5m2" else 8

    scale_code = numpy.zeros((rows, scale_cols), dtype=numpy.uint8)
    inv_scale = numpy.zeros((rows, valid_scale_cols), dtype=numpy.float32)
    is_fp16_input = x_array.dtype == numpy.float16

    for row in range(rows):
        for block_idx in range(valid_scale_cols):
            start = block_idx * block_size
            end = min(start + block_size, cols)
            block = x_f32[row, start:end]
            amax_bits_array = _float32_to_bf16_trunc_bits(block) & numpy.uint16(0x7FFF)
            if is_fp16_input:
                block_fp16 = x_array[row, start:end]
                special_mask = numpy.isinf(block_fp16) | numpy.isnan(block_fp16)
                amax_bits_array[special_mask] = numpy.uint16(0x7F80)

            amax_bits = (
                int(numpy.max(amax_bits_array)) if amax_bits_array.size > 0 else 0
            )
            if clamp_amax and amax_bits < 0x38D2:
                amax_bits = 0x38D2

            if amax_bits >= 0x7F80:
                scale_code[row, block_idx] = numpy.uint8(0xFF)
                inv_scale[row, block_idx] = _bf16_bits_to_float32(
                    numpy.array([0x7F81], dtype=numpy.uint16)
                )[0]
                continue
            if amax_bits == 0:
                scale_code[row, block_idx] = numpy.uint8(0)
                inv_scale[row, block_idx] = 0.0
                continue

            exp_bits = amax_bits >> 7
            mant_bits = amax_bits & 0x007F
            mant_add = 1 if mant_bits > 0x0060 else 0
            rounded_scale = (
                1 if exp_bits <= fp8_emax else exp_bits - fp8_emax + mant_add
            )
            scale_code[row, block_idx] = numpy.uint8(rounded_scale & 0xFF)

            inv_exp = 0x00FE - rounded_scale
            inv_bits = numpy.uint16((inv_exp << 7) & 0xFFFF)
            if rounded_scale == 0x00FE:
                inv_bits = numpy.uint16(0x0040)
            inv_scale[row, block_idx] = _bf16_bits_to_float32(
                numpy.array([inv_bits], dtype=numpy.uint16)
            )[0]

    quant_f32 = x_f32.copy()
    for block_idx in range(valid_scale_cols):
        start = block_idx * block_size
        end = min(start + block_size, cols)
        quant_f32[:, start:end] *= inv_scale[:, block_idx : block_idx + 1]

    quant_f32 = numpy.nan_to_num(quant_f32, nan=0.0, copy=False)
    quant_dtype = "float8_e5m2" if dst_type_str == "float8_e5m2" else "float8_e4m3fn"
    quant_x = quant_f32.astype(resolve_numpy_dtype(quant_dtype), copy=False)
    quant_scale = scale_code.view(resolve_numpy_dtype("float8_e8m0"))
    return quant_scale, quant_x


def _mark_int8_passthrough(expanded_x):
    # TTK selects standards by dtype and pre_compare receives no attributes.
    # TTK copies online NumPy references with ndarray.copy(), which
    # preserves this marker through pre_compare. A .npy round trip drops it,
    # so replaying saved arrays can fall back to the INT8 quant tolerance.
    if expanded_x.dtype == numpy.int8:
        return expanded_x.view(
            numpy.dtype(numpy.int8, metadata={"int8_passthrough": True})
        )
    return expanded_x


def _moe_init_routing_v3_numpy(
    x,
    expert_idx,
    scale,
    offset,
    active_num,
    expert_capacity,
    expert_num,
    drop_pad_mode,
    expert_tokens_num_type,
    expert_tokens_num_flag,
    quant_mode,
    active_expert_range,
    row_idx_type,
):
    # active_expert_range为空列表/None时表示未传入，与算子语义对齐，默认[0, expert_num)
    if active_expert_range is None or len(active_expert_range) == 0:
        active_expert_range = [0, int(expert_num)]
    expert_start = active_expert_range[0]
    expert_end = active_expert_range[1]
    num_rows = x.shape[0]
    h = x.shape[1]
    k = expert_idx.shape[-1]
    total_length = num_rows * k
    if active_num == 0 or active_num == -1:
        x_out_num = total_length
    else:
        x_out_num = min(active_num, total_length)

    if drop_pad_mode == 1 and quant_mode == -1:
        expert_idx_flat = expert_idx.copy().reshape(-1)
        sorted_expert_indices = numpy.argsort(expert_idx_flat, axis=-1, kind="stable")
        sorted_expert_idx = expert_idx_flat[sorted_expert_indices]

        valid_mask = (sorted_expert_idx >= expert_start) & (
            sorted_expert_idx < expert_end
        )
        valid_sorted_row_idx = sorted_expert_indices[valid_mask]
        valid_sorted_expert_idx = sorted_expert_idx[valid_mask]

        sort_row_tmp = numpy.full((expert_num * expert_capacity), -1, dtype=numpy.int64)
        expert_offset = numpy.zeros(expert_num, dtype=numpy.int64)
        for row_idx, expert_id in zip(valid_sorted_row_idx, valid_sorted_expert_idx):
            expert_id = int(expert_id)
            if expert_id < 0 or expert_id >= expert_num:
                continue
            offset_idx = expert_offset[expert_id]
            expert_offset[expert_id] += 1
            if offset_idx >= expert_capacity:
                continue
            sort_row_tmp[expert_id * expert_capacity + offset_idx] = row_idx

        expanded_row_idx = numpy.full((num_rows * k,), -1, dtype=numpy.int32)
        valid_capacity_mask = sort_row_tmp != -1
        expanded_row_idx[sort_row_tmp[valid_capacity_mask]] = numpy.arange(
            expert_num * expert_capacity, dtype=numpy.int32
        )[valid_capacity_mask]

        expanded_x = numpy.zeros((expert_num * expert_capacity, h), dtype=x.dtype)
        expanded_x[valid_capacity_mask] = x[sort_row_tmp[valid_capacity_mask] // k, :]
        expanded_x = expanded_x.reshape((expert_num, expert_capacity, h))

        expanded_scale = None
        if scale is not None:
            scale_shape = (expert_num * expert_capacity,) + scale.shape[1:]
            expanded_scale = numpy.zeros(scale_shape, dtype=scale.dtype)
            if scale.shape[0] == 1:
                expanded_scale[valid_capacity_mask] = scale[0]
            else:
                expanded_scale[valid_capacity_mask] = scale[
                    sort_row_tmp[valid_capacity_mask] // k
                ]
            if expanded_scale.ndim == 2 and expanded_scale.shape[-1] == 1:
                expanded_scale = expanded_scale.reshape(-1)

        if expert_tokens_num_flag:
            expert_tokens_count = numpy.bincount(
                valid_sorted_expert_idx - expert_start,
                minlength=expert_end - expert_start,
            )
            expert_tokens_count = expert_tokens_count[
                : expert_end - expert_start
            ].astype(numpy.int64)
        else:
            expert_tokens_count = numpy.array([], dtype=numpy.int64)
        return (
            _mark_int8_passthrough(expanded_x),
            expanded_row_idx,
            expert_tokens_count,
            expanded_scale,
        )

    expert_idx_in = expert_idx.copy().reshape(-1)
    actual_expert_total_num = numpy.sum(
        (expert_idx_in >= expert_start) & (expert_idx_in < expert_end)
    )

    expert_idx_in[(expert_idx_in < expert_start)] = numpy.int32(
        numpy.iinfo(numpy.int32).max
    )
    sorted_expert_indices = numpy.argsort(expert_idx_in, axis=-1, kind="stable")
    sorted_expert_idx = expert_idx_in[sorted_expert_indices]
    if row_idx_type == 1:
        expanded_row_idx = sorted_expert_indices
    else:
        expanded_row_idx = numpy.ones(num_rows * k).astype(numpy.int32) * -1
        tmp_indices = numpy.arange(actual_expert_total_num)
        expanded_row_idx[sorted_expert_indices[:actual_expert_total_num]] = tmp_indices

    if quant_mode == -1:
        if scale is None:
            expanded_scale = None
        else:
            if (
                x.dtype == numpy_float8_e4m3fn()
                or x.dtype == numpy_float8_e5m2()
                or x.dtype == numpy_float4_e2m1()
                # Golden inputs may be promoted to float32 by the test framework.
                # A 3-D scale is the FP8/FP4 passthrough layout in this interface.
                or numpy.asarray(scale).ndim == 3
            ):
                scale = scale.astype(numpy_float8_e8m0())
                expanded_scale = scale[
                    sorted_expert_indices[:actual_expert_total_num] // k
                ]
            else:
                expanded_scale = scale[
                    sorted_expert_indices[:actual_expert_total_num] // k
                ].flatten()
        expanded_x = x[sorted_expert_indices[:actual_expert_total_num] // k, :]
        expanded_x = _mark_int8_passthrough(expanded_x)

    elif quant_mode == 0:
        expanded_scale = None
        valid_num = min(actual_expert_total_num, x_out_num)
        gathered_x = x[sorted_expert_indices[:valid_num] // k, :]
        x_fp16 = gathered_x.astype(numpy.float16)
        scale_val = scale.astype(numpy.float16)[0]
        offset_val = numpy.float16(0)
        if offset is not None:
            offset_val = offset.astype(numpy.float16)[0]
        expanded_x = x_fp16 * scale_val
        expanded_x = expanded_x + offset_val
        expanded_x = numpy.rint(expanded_x)
        expanded_x = numpy.clip(expanded_x, -128, 127)
        expanded_x = expanded_x.astype(numpy.int8)

    elif quant_mode == 1:
        expanded_x = x[sorted_expert_indices // k, :]
        expanded_x = expanded_x.astype(numpy.float32)
        if scale is None:
            expanded_x = expanded_x[:actual_expert_total_num, :]
            x_abs = numpy.abs(expanded_x)
            x_max = _row_amax(x_abs)
            expanded_scale = x_max / 127
            expanded_x = expanded_x / expanded_scale
            expanded_x = numpy.round(expanded_x).astype(numpy.int8)
        else:
            expended_scale = scale[
                sorted_expert_idx[:actual_expert_total_num] - expert_start, :
            ]
            expanded_x = expanded_x[:actual_expert_total_num, :]
            expanded_x = expanded_x * expended_scale
            x_abs = numpy.abs(expanded_x)
            x_max = _row_amax(x_abs)
            expanded_scale = x_max / 127
            expanded_x = expanded_x / expanded_scale
            expanded_x = numpy.round(expanded_x).astype(numpy.int8)
        # The public expanded_scale output is one-dimensional.
        expanded_scale = expanded_scale.reshape(-1)

    elif quant_mode == 2 or quant_mode == 3 or quant_mode == 16 or quant_mode == 17:
        expanded_x = x[sorted_expert_indices // k, :]
        expanded_x = expanded_x[:actual_expert_total_num, :]
        quant_mode_dtype_str_map = {
            2: "float8_e5m2",
            3: "float8_e4m3fn",
            16: "float8_e5m2",
            17: "float8_e4m3fn",
        }
        expanded_scale, expanded_x = _mxfp8_roundscale_quant_numpy(
            expanded_x,
            quant_mode_dtype_str_map[quant_mode],
            clamp_amax=(quant_mode == 16 or quant_mode == 17),
        )

    elif quant_mode == 6:
        expanded_scale = None
        expanded_x = x[sorted_expert_indices // k, :]
        expanded_x = expanded_x[:actual_expert_total_num, :]

        if expanded_x.dtype == "bfloat16":
            expanded_x = expanded_x.astype(numpy.float32)

        expanded_x = expanded_x.astype(numpy_hifloat8(), copy=False)

    elif quant_mode == 7:
        expanded_scale = None
        HIFLOAT8_MIN = -32768.0
        HIFLOAT8_MAX = 32768.0
        expanded_x = x[sorted_expert_indices // k, :]
        expanded_x = expanded_x.astype(numpy.float32)
        expanded_x = expanded_x[:actual_expert_total_num, :]

        expanded_x = expanded_x * scale
        expanded_x = numpy.clip(expanded_x, HIFLOAT8_MIN, HIFLOAT8_MAX)
        # 与 kernel Reg::Cast(SatMode::SAT) 对齐：NaN 量化值按 0 处理（clip 后仅剩 NaN）
        expanded_x = numpy.nan_to_num(expanded_x, nan=0.0, copy=False)

        expanded_x = expanded_x.astype(numpy_hifloat8(), copy=False)

    elif quant_mode == 8:
        HIFLOAT8_MIN = -32768.0
        HIFLOAT8_MAX = 32768.0
        expanded_x = x[sorted_expert_indices // k, :]
        expanded_x = expanded_x.astype(numpy.float32)
        expanded_x = expanded_x[:actual_expert_total_num, :]

        x_abs = numpy.abs(expanded_x)
        x_max_per_token = _row_amax(x_abs)
        expanded_scale = x_max_per_token / 32768.0

        expanded_scale_safe = numpy.where(expanded_scale == 0, 1.0, expanded_scale)
        expanded_x = expanded_x / expanded_scale_safe
        expanded_x = numpy.clip(expanded_x, HIFLOAT8_MIN, HIFLOAT8_MAX)
        # 与 kernel Reg::Cast(SatMode::SAT) 对齐：NaN 量化值按 0 处理（clip 后仅剩 NaN）
        expanded_x = numpy.nan_to_num(expanded_x, nan=0.0, copy=False)

        expanded_x = expanded_x.astype(numpy_hifloat8(), copy=False)
        expanded_scale = expanded_scale.reshape(-1)

    elif quant_mode == 9:
        expanded_x = x[sorted_expert_indices // k, :]
        expanded_x = expanded_x[:actual_expert_total_num, :].astype(numpy.float32)
        from ttk.utilities.dtypes import mx_quantize

        expanded_scale, expanded_x = mx_quantize(
            expanded_x,
            mx_ele_dtype="float4_e2m1",
            axis=-1,
            block_size=32,
            round_mode="rint",
            scale_alg=0,
        )

    elif quant_mode == 11 or quant_mode == 12:
        expanded_x = x[sorted_expert_indices // k, :]
        expanded_x = expanded_x[:actual_expert_total_num, :]
        quant_mode_dtype_str_map = {11: "float8_e5m2", 12: "float8_e4m3fn"}
        from ttk.utilities import get_dtype_range

        def block_max_with_padding(expanded_x, row_block_size, col_block_size):
            batch, rows, cols = expanded_x.shape
            pad_rows = (row_block_size - rows % row_block_size) % row_block_size
            pad_cols = (col_block_size - cols % col_block_size) % col_block_size

            x_padded = numpy.pad(
                expanded_x,
                ((0, 0), (0, pad_rows), (0, pad_cols)),
                mode="constant",
                constant_values=0,
            )

            padded_batch, padded_rows, padded_cols = x_padded.shape
            row_blocks = padded_rows // row_block_size
            col_blocks = padded_cols // col_block_size

            result = numpy.zeros((padded_batch, row_blocks, col_blocks))

            for k in range(padded_batch):
                for i in range(row_blocks):
                    for j in range(col_blocks):
                        block = x_padded[
                            k,
                            i * row_block_size : (i + 1) * row_block_size,
                            j * col_block_size : (j + 1) * col_block_size,
                        ]
                        result[k, i, j] = numpy.max(block)
            return result

        def pad_to_even_zero(tensor, axis):
            if tensor.shape[axis] % 2 == 0:
                return tensor
            pad_width = [(0, 0)] * tensor.ndim
            pad_width[axis] = (0, 1)
            return numpy.pad(tensor, pad_width, mode="constant", constant_values=0)

        row_block_size = 1
        col_block_size = 128
        expand_flag = False
        if expanded_x.ndim == 2:
            expand_flag = True
            expanded_x = numpy.expand_dims(expanded_x, axis=0)
        dst_type_str = quant_mode_dtype_str_map[quant_mode]
        max_value = 0

        if dst_type_str == "float8_e5m2":
            max_value = (2 - pow(2, -2)) * pow(2, 15)
        elif dst_type_str == "float8_e4m3fn":
            max_value = (2 - pow(2, -2)) * pow(2, 8)

        x_abs = numpy.abs(expanded_x)
        block_max = block_max_with_padding(x_abs, row_block_size, col_block_size)

        block_max_f32 = block_max.astype(numpy.float32)
        scale = block_max_f32 / max_value

        block_max_uint32 = block_max_f32.view(numpy.uint32)
        inf_nan_mask = block_max_uint32 >= numpy.uint32(0x7F800000)
        fp32_nan = numpy.array(numpy.int32(0x7FC00000).view(numpy.float32))
        scale = numpy.where(inf_nan_mask, fp32_nan, scale)

        min_normal_f32 = numpy.finfo(numpy.float32).tiny
        scale = numpy.where(scale < min_normal_f32, 0, scale)
        scale = pad_to_even_zero(scale, axis=2)

        scale_expanded = numpy.zeros_like(expanded_x).astype(numpy.float32)
        for k in range(scale.shape[0]):
            for i in range(scale.shape[1]):
                for j in range(scale.shape[2]):
                    scale_expanded[
                        k,
                        i * row_block_size : (i + 1) * row_block_size,
                        j * col_block_size : (j + 1) * col_block_size,
                    ] = scale[k, i, j]

        x_f32 = expanded_x.astype(numpy.float32)
        out_f32 = x_f32 / scale_expanded

        max_norm = get_dtype_range(dst_type_str)[1]
        numpy.clip(out_f32, a_min=-max_norm, a_max=max_norm, out=out_f32)

        output_scale = scale.astype("float32")
        # Kernel casts the FP32 division result directly to FP8 with RINT.
        # Decimal rounding here can move midpoint values to another FP8 code.
        round_data = numpy.nan_to_num(out_f32, nan=0.0, copy=False)

        round_data = round_data.astype(resolve_numpy_dtype(dst_type_str), copy=False)

        if (
            expand_flag == True
            and round_data.shape[0] == 1
            and output_scale.shape[0] == 1
        ):
            round_data = numpy.squeeze(round_data, axis=0)
            output_scale = numpy.squeeze(output_scale, axis=0)

        expanded_x = round_data
        expanded_scale = output_scale.reshape(
            output_scale.shape[0], output_scale.shape[1] // 2, 2
        )

    elif quant_mode in (4, 5, 14, 15):
        expanded_x = x[sorted_expert_indices[:actual_expert_total_num] // k, :]
        expanded_x_f32 = expanded_x.astype(numpy.float32)
        num_rows_q, h_q = expanded_x_f32.shape
        group_size = 128
        num_groups = (h_q + group_size - 1) // group_size
        padded_h = num_groups * group_size

        expanded_x_padded = numpy.pad(
            expanded_x_f32,
            ((0, 0), (0, padded_h - h_q)),
            mode="constant",
            constant_values=0,
        )
        grouped = expanded_x_padded.reshape(num_rows_q, num_groups, group_size)

        amax = numpy.max(numpy.abs(grouped), axis=-1)

        if quant_mode in (14, 15):
            amax = numpy.maximum(amax, numpy.float32(0.0001))

        amax_uint32 = amax.view(numpy.uint32)
        inf_nan_mask = amax_uint32 >= numpy.uint32(0x7F800000)

        fp8_max = {
            4: numpy.float32(57344.0),
            5: numpy.float32(448.0),
            14: numpy.float32(57344.0),
            15: numpy.float32(448.0),
        }[quant_mode]

        raw_scale = numpy.array(amax / fp8_max, dtype=numpy.float32)

        raw_scale_int = raw_scale.view(numpy.int32)
        exp_bits = (raw_scale_int >> numpy.int32(23)) & numpy.int32(0xFF)
        mant_bits = raw_scale_int & numpy.int32(0x007FFFFF)
        mant_add = numpy.where(
            mant_bits != numpy.int32(0), numpy.int32(1), numpy.int32(0)
        ).astype(numpy.int32)
        rounded_exp = exp_bits - numpy.int32(127) + mant_add
        biased_exp = rounded_exp + numpy.int32(127)
        round_scale_int = (biased_exp << numpy.int32(23)).astype(numpy.int32)
        round_scale = round_scale_int.view(numpy.float32).copy()
        nonzero_mask = raw_scale != numpy.float32(0.0)
        round_scale = numpy.where(nonzero_mask, round_scale, numpy.float32(0.0))

        fp32_nan = numpy.array(numpy.int32(0x7FC00000).view(numpy.float32))
        round_scale = numpy.where(inf_nan_mask, fp32_nan, round_scale)

        divisor = numpy.where(
            round_scale != numpy.float32(0.0), round_scale, numpy.float32(1.0)
        )
        divisor_expanded = divisor[:, :, numpy.newaxis]
        quantized_padded = grouped / divisor_expanded
        quantized_padded = numpy.where(
            inf_nan_mask[:, :, numpy.newaxis], numpy.float32(0.0), quantized_padded
        )

        from ml_dtypes import float8_e5m2, float8_e4m3fn

        fp8_dtype = {
            4: float8_e5m2,
            5: float8_e4m3fn,
            14: float8_e5m2,
            15: float8_e4m3fn,
        }[quant_mode]
        expanded_x = quantized_padded.reshape(num_rows_q, padded_h)[:, :h_q].astype(
            fp8_dtype
        )
        expanded_scale = round_scale

    elif quant_mode == 13:
        from ttk.utilities.dtypes import numpy_int4

        expanded_x = x[sorted_expert_indices // k, :].astype(numpy.float32)

        if scale is None:
            expanded_x = expanded_x[:actual_expert_total_num, :]
        else:
            scale_fp32 = scale.astype(numpy.float32)
            smooth_scale = (
                scale_fp32.reshape(1, -1) if scale_fp32.ndim == 1 else scale_fp32
            )
            expanded_x = expanded_x[:actual_expert_total_num, :] * smooth_scale

        x_abs = numpy.abs(expanded_x)
        x_max = _row_amax(x_abs)
        expanded_scale = numpy.where(
            x_max == 0,
            numpy.float32(0.0),
            (x_max * numpy.float32(1.0 / 7.0)).astype(numpy.float32),
        )
        mul = numpy.where(
            expanded_scale == 0,
            numpy.float32(0.0),
            (numpy.float32(1.0) / expanded_scale).astype(numpy.float32),
        )
        expanded_x = numpy.rint((expanded_x * mul).astype(numpy.float32))
        expanded_x = numpy.clip(expanded_x, -8, 7).astype(numpy_int4())

        valid_num = min(actual_expert_total_num, x_out_num)
        expanded_x = expanded_x[:valid_num, :]
        expanded_scale = expanded_scale.reshape(-1)[:valid_num]

    if not expert_tokens_num_flag:
        expert_tokens_count = numpy.empty((0,), dtype=numpy.int64)
    elif expert_tokens_num_type == 0:
        counts = numpy.bincount(
            sorted_expert_idx[:actual_expert_total_num] - expert_start,
            minlength=expert_end - expert_start,
        )
        expert_tokens_count = numpy.cumsum(counts).astype(numpy.int64)
    elif expert_tokens_num_type == 1:
        expert_tokens_count = numpy.bincount(
            sorted_expert_idx[:actual_expert_total_num] - expert_start
        )
        expert_tokens_count = numpy.concatenate(
            [
                expert_tokens_count,
                numpy.zeros(
                    (expert_end - expert_start) - len(expert_tokens_count)
                ).astype(numpy.int64),
            ]
        )
    elif expert_tokens_num_type == 2:
        expert_id, counts = numpy.unique(
            sorted_expert_idx[:actual_expert_total_num], return_counts=True
        )
        expert_tokens_count = numpy.column_stack((expert_id, counts))
        # KEY_VALUE includes every zero-filled row up to expert_num.
        expert_tokens_count = numpy.pad(
            expert_tokens_count, ((0, expert_num - len(expert_id)), (0, 0))
        )
    if row_idx_type == 1:
        # The mode is known here, unlike in pre_compare. Preserve the full
        # buffer shape but explicitly mark only the undefined suffix. Do not
        # infer SCATTER from a permutation: GATHER can also be a permutation.
        expanded_row_idx = expanded_row_idx.copy()
        expanded_row_idx[expanded_x.shape[0] :] = _UNDEFINED_SCATTER_ROW_IDX
    return (
        expanded_x,
        expanded_row_idx.astype(numpy.int32),
        expert_tokens_count.astype(numpy.int64),
        expanded_scale,
    )


def MoeInitRoutingV3(*input_arrays, **kwargs):
    x = input_arrays[0]
    expert_idx = input_arrays[1]
    scale = input_arrays[2] if len(input_arrays) > 2 else None
    offset = input_arrays[3] if len(input_arrays) > 3 else None

    active_num = kwargs.get("active_num", -1)
    expert_capacity = kwargs.get("expert_capacity", -1)
    expert_num = kwargs.get("expert_num", 256)
    drop_pad_mode = kwargs.get("drop_pad_mode", 0)
    expert_tokens_num_type = kwargs.get("expert_tokens_num_type", 1)
    expert_tokens_num_flag = kwargs.get("expert_tokens_num_flag", False)
    quant_mode = kwargs.get("quant_mode", -1)
    active_expert_range = kwargs.get("active_expert_range", [0, expert_num])
    row_idx_type = kwargs.get("row_idx_type", 1)

    expanded_x, expanded_row_idx, expert_tokens_count, expanded_scale = (
        _moe_init_routing_v3_numpy(
            x,
            expert_idx,
            scale,
            offset,
            active_num,
            expert_capacity,
            expert_num,
            drop_pad_mode,
            expert_tokens_num_type,
            expert_tokens_num_flag,
            quant_mode,
            active_expert_range,
            row_idx_type,
        )
    )
    return expanded_x, expanded_row_idx, expert_tokens_count, expanded_scale


def _rowidx_valid_len(golden_arr):
    """Read explicit Golden-only SCATTER padding; never suppress GATHER -1."""
    golden_flat = numpy.asarray(golden_arr).reshape(-1)
    if golden_arr.ndim != 1 or golden_arr.dtype.kind != "i":
        return golden_flat.size
    markers = numpy.flatnonzero(golden_flat == _UNDEFINED_SCATTER_ROW_IDX)
    if not markers.size:
        return golden_flat.size
    prefix_len = int(markers[0])
    if (golden_flat[:prefix_len] < 0).any() or not numpy.all(
        golden_flat[prefix_len:] == _UNDEFINED_SCATTER_ROW_IDX
    ):
        raise ValueError("Golden SCATTER padding must be a contiguous undefined suffix")
    return prefix_len


def _torch_to_numpy(tensor):
    if tensor is None:
        return None
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu()
    if hasattr(tensor, "numpy"):
        try:
            return tensor.numpy()
        except (TypeError, RuntimeError):
            import torch

            dtype_name = str(getattr(tensor, "dtype", "")).lower()
            if any(name in dtype_name for name in ("e4m3", "e5m2", "e8m0")):
                # Torch FP8 不能直接转为 NumPy 时保留原始 1-byte 编码；若先转
                # float32，会破坏非量化透传场景的 dtype 及后续字节级比较语义。
                dtype_map = {
                    "e4m3": "float8_e4m3fn",
                    "e5m2": "float8_e5m2",
                    "e8m0": "float8_e8m0",
                }
                for name, numpy_dtype_name in dtype_map.items():
                    if name in dtype_name:
                        raw = tensor.view(dtype=torch.uint8).numpy().copy()
                        return raw.view(resolve_numpy_dtype(numpy_dtype_name)).reshape(
                            tuple(tensor.shape)
                        )
            return tensor.to(torch.float32).numpy()
    return numpy.asarray(tensor)


def _restore_fp8_golden_dtype(npu_arr, golden_arr):
    """将框架提升为 float32 的非量化 Golden 恢复为 NPU 输出的 8 位浮点类型。

    Kernel/GEIR 输出适配和 ACLNN Promote 可能使输出 0/3 的 Golden 以 float32 参与
    自定义类型的 raw-byte 比较；仅当 NPU 输出确为对应的低比特类型时才执行恢复。
    """
    if getattr(golden_arr.dtype, "kind", "") != "f":
        return golden_arr
    npu_dtype_name = str(npu_arr.dtype).lower()
    dtype_map = {
        "hifloat8": numpy_hifloat8,
        "e4m3": numpy_float8_e4m3fn,
        "e5m2": numpy_float8_e5m2,
        "e8m0": numpy_float8_e8m0,
    }
    for name, dtype_fn in dtype_map.items():
        if name in npu_dtype_name:
            return golden_arr.astype(dtype_fn(), copy=False)
    return golden_arr


def _to_list(val):
    if val is None:
        return None
    if hasattr(val, "tolist"):
        return val.tolist()
    if hasattr(val, "detach"):
        return val.detach().cpu().tolist()
    return list(val)


# Default to local comparison; --compare cross_check selects the L2 preset.
# Verified with TTK in both modes. resolve_tolerance defaults to
# binary_equal for INT32/INT64 and bin for E8M0/FP4 E2M1. Native HiFloat8
# uses requant (code distance > 1 counts as an error, default ptol 0.001).
_TOLERANCE = {
    "float16": {"standard": "stat_rel_err", "level": "L2"},
    "bfloat16": {"standard": "stat_rel_err", "level": "L2"},
    "float32": {"standard": "stat_rel_err", "level": "L2"},
    # Preserve exact FP8 checks rather than silently relaxing them to mixed.
    # Current FP8 coverage, including PerBlock, passes exact code comparison.
    "float8_e4m3fn": {"standard": "binary_equal"},
    "float8_e5m2": {"standard": "binary_equal"},
    # Quantized values allow one LSB; legacy CSV ptol takes priority over this default.
    "int4": {"standard": "quant", "ptol": 0.001},
    "int8": {"standard": "quant", "ptol": 0.001},
}


def _aclnn_outputs(results, output_dtypes):
    """Keep the declared ACLNN output order, including explicit placeholders.

    CPU receives tensor_dtypes for all API arguments, whereas the Torch
    provider receives only the declared output dtypes. A three-output
    declaration uses INT64 for counts or FP32/E8M0 for scales.
    """
    if not output_dtypes or len(output_dtypes) == 4:
        return results
    if len(output_dtypes) == 2:
        return results[:2]
    if len(output_dtypes) == 3:
        return [*results[:2], results[2 if str(output_dtypes[2]) == "int64" else 3]]
    raise ValueError(f"Unexpected ACLNN output dtypes: {output_dtypes}")


def _cross_check_pre_compare(*outputs):
    result = _prepare_routing_outputs(*outputs)
    # TTK flattens tensors before comparison. Check the logical shapes after
    # unpacking low-bit data and trimming unused routing capacity.
    half = len(result) // 2
    for slot, (actual, expected) in enumerate(zip(result[:half], result[half:])):
        if actual is None or expected is None:
            continue
        if actual.shape != expected.shape:
            raise ValueError(
                f"Output[{slot}] shape mismatch: got {actual.shape}, expected {expected.shape}"
            )
    # Check only defined rows. Keep TTK's quant tolerance for actual quantization
    # and its standard comparison (including third-party scale) for every slot.
    if result:
        expected = result[half]
        metadata = getattr(getattr(expected, "dtype", None), "metadata", None)
        if metadata and metadata.get("int8_passthrough"):
            actual = _torch_to_numpy(result[0])
            if (
                actual is None
                or actual.dtype != numpy.int8
                or not numpy.array_equal(actual, expected)
            ):
                raise ValueError(
                    "INT8 passthrough requires exact expandedX values and shape"
                )
    return result


def _prepare_routing_outputs(*outputs):
    """Restore promoted FP8 types and strip only proven unused capacity.

    Keep all KEY_VALUE rows (including the zero-filled tail) and all GATHER
    indices. Only SCATTER uses the golden-only -2 marker.
    """
    if len(outputs) % 2:
        raise ValueError("pre_compare expects paired NPU and golden output groups")
    half = len(outputs) // 2
    result = list(outputs)

    # Without the optional INT64 count, scale moves to the third slot.
    scale_slot = 3
    if half == 3 and outputs[half + 2] is not None:
        if numpy.asarray(_torch_to_numpy(outputs[half + 2])).dtype != numpy.int64:
            scale_slot = 2
    # Restore promoted FP8 before comparing even full-capacity outputs.
    for slot in (0, scale_slot):
        if slot >= half or outputs[slot] is None or outputs[half + slot] is None:
            continue
        actual = numpy.asarray(_torch_to_numpy(outputs[slot]))
        expected = numpy.asarray(_torch_to_numpy(outputs[half + slot]))
        restored = _restore_fp8_golden_dtype(actual, expected)
        if restored is not expected:
            result[half + slot] = restored
        if (
            slot == scale_slot
            and expected.ndim == 3
            and (actual.ndim != 3 or actual.shape[1:] != expected.shape[1:])
        ):
            raise ValueError(
                f"Invalid expandedScale shape {actual.shape}, expected trailing dimensions {expected.shape[1:]}"
            )
    outputs = result

    if half <= 1 or outputs[1] is None or outputs[half + 1] is None:
        return result

    npu_row_idx = numpy.asarray(_torch_to_numpy(outputs[1]))
    golden_row_idx = numpy.asarray(_torch_to_numpy(outputs[half + 1]))
    valid_rows = _rowidx_valid_len(golden_row_idx)
    has_scatter_marker = valid_rows < golden_row_idx.size
    if npu_row_idx.ndim != 1:
        return result

    if has_scatter_marker:
        if npu_row_idx.size < valid_rows:
            # Leave the short buffer intact for the common shape check.
            return result
        result[1] = npu_row_idx[:valid_rows]
        result[half + 1] = golden_row_idx[:valid_rows]
        logical_rows = valid_rows
    else:
        # GATHER row indices are fully defined (including their -1 suffix), so
        # they stay untouched.  A shorter expanded_x is nevertheless valid
        # when both row-index outputs describe the same larger physical
        # capacity.  Require that cross-output shape relation before trimming;
        # a standalone shape mismatch must remain visible.
        if outputs[0] is None or outputs[half] is None:
            return result
        npu_x = numpy.asarray(_torch_to_numpy(outputs[0]))
        golden_x = numpy.asarray(_torch_to_numpy(outputs[half]))
        if (
            npu_x.ndim == 0
            or npu_x.ndim != golden_x.ndim
            or npu_x.shape[1:] != golden_x.shape[1:]
            or npu_x.shape[0] != npu_row_idx.size
            or golden_row_idx.size != npu_row_idx.size
            or golden_x.shape[0] >= npu_x.shape[0]
        ):
            return result
        logical_rows = golden_x.shape[0]

    if outputs[0] is not None and outputs[half] is not None:
        actual = numpy.asarray(_torch_to_numpy(outputs[0]))
        expected = numpy.asarray(_torch_to_numpy(outputs[half]))
        if (
            actual.ndim > 0
            and actual.shape[1:] == expected.shape[1:]
            and expected.ndim == actual.ndim
            and expected.shape[0] == logical_rows < actual.shape[0]
        ):
            result[0] = actual[:logical_rows]

    # Trim only the unused routing rows. Never flatten away a bad scale
    # layout or shorten a reference to fit a truncated device result.
    if (
        scale_slot < half
        and outputs[scale_slot] is not None
        and outputs[half + scale_slot] is not None
    ):
        actual = numpy.asarray(_torch_to_numpy(outputs[scale_slot]))
        expected = numpy.asarray(_torch_to_numpy(outputs[half + scale_slot]))
        if (
            actual.ndim > 0
            and actual.ndim == expected.ndim
            and actual.shape[1:] == expected.shape[1:]
            and expected.shape[0] == logical_rows < actual.shape[0]
        ):
            result[scale_slot] = actual[:logical_rows]
    return result


def _torch_moe_init_routing_v3_cross_check(
    x,
    expert_idx,
    scale,
    offset,
    active_num,
    expert_capacity,
    expert_num,
    drop_pad_mode,
    expert_tokens_num_type,
    expert_tokens_num_flag,
    quant_mode,
    active_expert_range,
    row_idx_type,
):
    """PyTorch GPU reference for the outputs eligible for cross_check.

    Integer and custom low-bit outputs return ``None`` because TTK routes those
    outputs to binary/quantized standards; float16/bfloat16/float32 outputs are
    produced on the XPU and participate in cross_check.
    """
    import torch

    if active_expert_range is None or len(active_expert_range) == 0:
        active_expert_range = [0, expert_num]
    expert_start, expert_end = (int(v) for v in active_expert_range)

    def row_amax(values):
        if values.shape[-1] == 0:
            return values.new_zeros((values.shape[0], 1))
        return torch.amax(torch.abs(values), dim=-1, keepdim=True)

    hidden = x.shape[1]
    topk = expert_idx.shape[-1]
    flat_idx = expert_idx.reshape(-1)
    valid = (flat_idx >= expert_start) & (flat_idx < expert_end)
    valid_positions = torch.nonzero(valid, as_tuple=False).reshape(-1)
    order = torch.argsort(flat_idx[valid_positions], stable=True)
    sorted_positions = valid_positions[order]
    sorted_experts = flat_idx[sorted_positions]
    row_ids = torch.div(sorted_positions, topk, rounding_mode="floor")

    if drop_pad_mode == 1 and quant_mode == -1:
        slots = expert_num * expert_capacity
        offsets = torch.zeros(expert_num, dtype=torch.long, device=x.device)
        slot_rows = torch.full((slots,), -1, dtype=torch.long, device=x.device)
        for pos, expert in zip(sorted_positions, sorted_experts):
            expert_id = int(expert)
            slot = int(offsets[expert_id])
            offsets[expert_id] += 1
            if slot < expert_capacity:
                slot_rows[expert_id * expert_capacity + slot] = pos
        occupied = slot_rows >= 0
        expanded_x = torch.zeros((slots, hidden), dtype=x.dtype, device=x.device)
        expanded_x[occupied] = x[
            torch.div(slot_rows[occupied], topk, rounding_mode="floor")
        ]
        expanded_x = expanded_x.reshape(expert_num, expert_capacity, hidden)
        expanded_scale = None
        if scale is not None:
            scale_rows = torch.zeros(
                (slots,) + tuple(scale.shape[1:]),
                dtype=scale.dtype,
                device=scale.device,
            )
            source = torch.div(slot_rows[occupied], topk, rounding_mode="floor")
            scale_rows[occupied] = scale[0] if scale.shape[0] == 1 else scale[source]
            expanded_scale = (
                scale_rows.reshape(-1)
                if scale_rows.ndim == 2 and scale_rows.shape[-1] == 1
                else scale_rows
            )
        return [expanded_x, None, None, expanded_scale]

    if quant_mode == -1:
        # Only the native floating slots need a third-party reference.
        # FP8/FP4 passthrough uses a 3-D E8M0 scale and binary comparison.
        expanded_x = (
            x[row_ids]
            if x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else None
        )
        expanded_scale = None
        if scale is not None and scale.ndim != 3:
            expanded_scale = scale[row_ids].reshape(-1)
        return [expanded_x, None, None, expanded_scale]

    gathered = x[row_ids]
    expanded_x = None
    expanded_scale = None
    if quant_mode == 1:
        work = gathered.float()
        if scale is not None:
            work = work * scale[sorted_experts - expert_start]
        expanded_scale = row_amax(work).reshape(-1) / 127.0
    elif quant_mode == 8:
        expanded_scale = row_amax(gathered.float()).reshape(-1) / 32768.0
    elif quant_mode in (4, 5, 14, 15):
        work = gathered.float()
        group_size = 128
        pad = (-work.shape[-1]) % group_size
        if pad:
            work = torch.nn.functional.pad(work, (0, pad))
        amax = torch.amax(
            torch.abs(
                work.reshape(work.shape[0], work.shape[1] // group_size, group_size)
            ),
            dim=-1,
        )
        if quant_mode in (14, 15):
            amax = torch.clamp_min(amax, 0.0001)
        fp8_max = 57344.0 if quant_mode in (4, 14) else 448.0
        raw_scale = amax / fp8_max
        raw_bits = raw_scale.contiguous().view(torch.int32)
        exp_bits = (raw_bits >> 23) & 0xFF
        mantissa = raw_bits & 0x007FFFFF
        rounded_exp = exp_bits - 127 + (mantissa != 0).to(torch.int32)
        rounded_bits = ((rounded_exp + 127) << 23).to(torch.int32)
        expanded_scale = rounded_bits.view(torch.float32)
        expanded_scale = torch.where(
            raw_scale == 0, torch.zeros_like(expanded_scale), expanded_scale
        )
        expanded_scale = torch.where(
            torch.isfinite(amax),
            expanded_scale,
            torch.full_like(expanded_scale, float("nan")),
        )
    elif quant_mode in (11, 12):
        work = gathered.float()
        block_size = 128
        pad = (-work.shape[-1]) % block_size
        if pad:
            work = torch.nn.functional.pad(work, (0, pad))
        amax = torch.amax(
            torch.abs(
                work.reshape(work.shape[0], work.shape[1] // block_size, block_size)
            ),
            dim=-1,
        )
        fp8_max = 57344.0 if quant_mode == 11 else 448.0
        expanded_scale = amax / fp8_max
        expanded_scale = torch.where(
            expanded_scale < torch.finfo(torch.float32).tiny, 0.0, expanded_scale
        )
        if expanded_scale.shape[-1] % 2:
            expanded_scale = torch.nn.functional.pad(expanded_scale, (0, 1))
        expanded_scale = expanded_scale.reshape(
            expanded_scale.shape[0], expanded_scale.shape[1] // 2, 2
        )
    elif quant_mode == 13:
        work = gathered.float()
        if scale is not None:
            work = work * scale.float().reshape(1, -1)
        expanded_scale = row_amax(work).reshape(-1) / 7.0
        if active_num not in (0, -1):
            expanded_scale = expanded_scale[:active_num]

    # The third-party list must preserve all four output slots. Only floating
    # slots consumed by cross_check need a GPU reference value.
    return [expanded_x, None, None, expanded_scale]


class _MoeInitRoutingV3TorchImpl:
    def __call__(
        self,
        x,
        expert_idx,
        *,
        scale=None,
        offset=None,
        active_num=-1,
        expert_capacity=-1,
        expert_num=256,
        drop_pad_mode=0,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=False,
        quant_mode=-1,
        active_expert_range=None,
        row_idx_type=1,
        **kwargs,
    ):
        return _torch_moe_init_routing_v3_cross_check(
            x,
            expert_idx,
            scale,
            offset,
            active_num,
            expert_capacity,
            expert_num,
            drop_pad_mode,
            expert_tokens_num_type,
            expert_tokens_num_flag,
            quant_mode,
            active_expert_range,
            row_idx_type,
        )


class _AclnnMoeInitRoutingV3TorchImpl:
    def __call__(
        self,
        x,
        expertIdx,
        *,
        scaleOptional=None,
        offsetOptional=None,
        activeNum=-1,
        expertCapacity=-1,
        expertNum=256,
        dropPadMode=0,
        expertTokensNumType=1,
        expertTokensNumFlag=False,
        quantMode=-1,
        activeExpertRangeOptional=None,
        rowIdxType=1,
        **kwargs,
    ):
        results = _torch_moe_init_routing_v3_cross_check(
            x,
            expertIdx,
            scaleOptional,
            offsetOptional,
            activeNum,
            expertCapacity,
            expertNum,
            dropPadMode,
            expertTokensNumType,
            expertTokensNumFlag,
            quantMode,
            activeExpertRangeOptional,
            rowIdxType,
        )
        return _aclnn_outputs(results, kwargs.get("output_dtypes"))


class MoeInitRoutingV3KernelSpec:
    """Kernel/GEIR: trim undefined tails, then use standard cross_check."""

    third_party = {"torch": _MoeInitRoutingV3TorchImpl}
    tolerance = _TOLERANCE
    pre_compare = staticmethod(_cross_check_pre_compare)


class E2eMoeInitRoutingV3Spec:
    """E2E spec for torch_npu.npu_moe_init_routing_v2 — same as ACLNN but with snake_case params."""

    third_party = {"torch": _MoeInitRoutingV3TorchImpl}
    tolerance = _TOLERANCE

    @staticmethod
    def pre_compare(*outputs):
        # TTK unpacks 4-bit graph outputs into a flat array. Recover the
        # physical row layout before the common valid-row check.
        if len(outputs) == 8:
            actual, row_idx, expected = outputs[0], outputs[1], outputs[4]
            if (
                isinstance(actual, numpy.ndarray)
                and actual.ndim == 1
                and str(actual.dtype) in ("float4_e2m1", "int4")
                and isinstance(expected, numpy.ndarray)
                and expected.dtype == actual.dtype
                and expected.ndim == 2
                and isinstance(row_idx, numpy.ndarray)
                and row_idx.ndim == 1
                and actual.size == row_idx.size * expected.shape[1]
            ):
                expanded_x = actual.reshape(row_idx.size, expected.shape[1])
                outputs = (expanded_x, *outputs[1:])

        result = _cross_check_pre_compare(*outputs)
        # torch_npu may expose HiFloat8 data and E8M0 scales as bytes.
        # Compare the original codes without a numeric conversion.
        half = len(result) // 2
        for slot, dtype in ((0, "hifloat8"), (3, "float8_e8m0")):
            if slot >= half or result[slot] is None or result[half + slot] is None:
                continue
            expected = _torch_to_numpy(result[half + slot])
            if (
                str(expected.dtype) == dtype
                and _torch_to_numpy(result[slot]).dtype == numpy.uint8
            ):
                result[half + slot] = expected.view(numpy.uint8)
        return result

    @staticmethod
    def golden(
        x,
        expert_idx,
        scale=None,
        offset=None,
        active_num=-1,
        expert_capacity=-1,
        expert_num=-1,
        drop_pad_mode=0,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=False,
        quant_mode=-1,
        active_expert_range=None,
        row_idx_type=0,
        expanded_x_out=None,
        expanded_row_idx_out=None,
        expert_tokens_count_or_cumsum_out=None,
        expanded_scale_out=None,
        **kwargs,
    ):
        x_np = _torch_to_numpy(x)
        expert_idx_np = _torch_to_numpy(expert_idx)
        scale_np = _torch_to_numpy(scale)
        offset_np = _torch_to_numpy(offset)
        if active_expert_range is not None and len(active_expert_range) > 0:
            active_expert_range = _to_list(active_expert_range)
        else:
            active_expert_range = [0, int(expert_num)]

        results = _moe_init_routing_v3_numpy(
            x_np,
            expert_idx_np,
            scale_np,
            offset_np,
            int(active_num),
            int(expert_capacity),
            int(expert_num),
            int(drop_pad_mode),
            int(expert_tokens_num_type),
            bool(expert_tokens_num_flag),
            int(quant_mode),
            active_expert_range,
            int(row_idx_type),
        )
        results = list(results)
        # The Torch tuple retains all four slots even when counts are disabled.
        if not expert_tokens_num_flag:
            results[2] = None
        return results


class AclnnMoeInitRoutingV3Spec:
    """ACLNN: return actual golden shapes and trim undefined tails before comparison."""

    third_party = {"torch": _AclnnMoeInitRoutingV3TorchImpl}
    tolerance = _TOLERANCE
    pre_compare = staticmethod(_cross_check_pre_compare)

    @staticmethod
    def golden(
        x,
        expertIdx,
        scaleOptional,
        offsetOptional,
        activeNum,
        expertCapacity,
        expertNum,
        dropPadMode,
        expertTokensNumType,
        expertTokensNumFlag,
        quantMode,
        activeExpertRangeOptional,
        rowIdxType,
        expandedXOut,
        expandedRowIdxOut,
        expertTokensCountOrCumsumOut,
        expandedScaleOut,
        **kwargs,
    ):
        x_np = _torch_to_numpy(x)
        expert_idx_np = _torch_to_numpy(expertIdx)
        scale_np = _torch_to_numpy(scaleOptional)
        offset_np = _torch_to_numpy(offsetOptional)
        active_expert_range = (
            _to_list(activeExpertRangeOptional)
            if activeExpertRangeOptional is not None
            and len(activeExpertRangeOptional) > 0
            else [0, int(expertNum)]
        )

        results = _moe_init_routing_v3_numpy(
            x_np,
            expert_idx_np,
            scale_np,
            offset_np,
            int(activeNum),
            int(expertCapacity),
            int(expertNum),
            int(dropPadMode),
            int(expertTokensNumType),
            bool(expertTokensNumFlag),
            int(quantMode),
            active_expert_range,
            int(rowIdxType),
        )

        # ACLNN preserves the declared output dtypes even when Promote
        # widens passthrough inputs before calling this golden.
        tensor_dtypes = kwargs.get("tensor_dtypes") or ()
        results = list(results)
        if int(quantMode) == -1:
            for slot in (0, 3):
                index = 4 + slot
                if results[slot] is None or len(tensor_dtypes) <= index:
                    continue
                dtype = str(tensor_dtypes[index]).lower()
                if dtype in ("hifloat8", "float8_e4m3fn", "float8_e5m2", "float8_e8m0"):
                    results[slot] = results[slot].astype(
                        resolve_numpy_dtype(dtype), copy=False
                    )
        # TTK supplies None dtype for absent optional output tensors.
        declared = [dtype for dtype in tensor_dtypes[4:8] if dtype is not None]
        return _aclnn_outputs(results, declared)
