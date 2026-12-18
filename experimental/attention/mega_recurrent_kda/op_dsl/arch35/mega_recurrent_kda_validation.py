# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 参数与设备校验、跨流执行保护和可用核数查询。"""

from __future__ import annotations

import ctypes
import functools
import math
import sys
import threading
from contextlib import contextmanager
from types import ModuleType

import cannbotdsl
import torch

if __package__:
    from .mega_recurrent_kda_common import (
        _S6_TOKENS,
        _S6_HEADS,
        H4096_TP4_HEADS,
        CONV_KERNEL_SIZE,
        HEAD_DIM,
        H7168,
        H4096,
        TP4_HEADS,
        TP8_HEADS,
        TP16_HEADS,
    )
else:
    from mega_recurrent_kda_common import (
        _S6_TOKENS,
        _S6_HEADS,
        H4096_TP4_HEADS,
        CONV_KERNEL_SIZE,
        HEAD_DIM,
        H7168,
        H4096,
        TP4_HEADS,
        TP8_HEADS,
        TP16_HEADS,
    )


# TH 布局的 token 数上限（不含）。
TH_TOKEN_LIMIT = 1_000_000


def _shared_kda_devices():
    """独立装载的 Mega 和 Commit 共用同一设备上的状态依赖。"""
    key = "_cannbotdsl_kda_call_state"
    state = sys.modules.setdefault(key, ModuleType(key))
    return vars(state).setdefault("devices", {})


# 按设备保存 Mega 与 Commit 的共享调用状态。
_devices = _shared_kda_devices()


class InputValidation:
    """负责参数和存储约束校验。"""

    @staticmethod
    def require(condition, message):
        # 将未满足的输入约束转换为参数错误。
        if isinstance(condition, bool):
            if not condition:
                raise ValueError(message() if callable(message) else message)
        else:
            torch._check(condition, message if callable(message) else lambda: message)

    @staticmethod
    def require_tensor(name, value):
        # 检查输入对象是否为张量。
        if not isinstance(value, torch.Tensor):
            actual = "None" if value is None else type(value).__name__
            raise TypeError(f"Expected {name} to be a torch.Tensor, but got {actual}")

    @staticmethod
    def require_rank(name, tensor, *ranks):
        # 检查张量维数是否在允许范围内。
        if tensor.ndim not in ranks:
            expected = " or ".join(
                filter(None, (", ".join(map(str, ranks[:-1])), str(ranks[-1])))
            )
            raise ValueError(
                f"Expected {name} to have rank {expected}, but got rank {tensor.ndim} "
                f"with shape {list(tensor.shape)}"
            )

    @staticmethod
    def require_dtype(name, tensor, *dtypes):
        # 检查张量元素类型是否受支持。
        if tensor.dtype not in dtypes:
            expected = " or ".join(map(str, dtypes))
            raise ValueError(
                f"Expected {name} to have dtype {expected}, but got {tensor.dtype}"
            )

    @staticmethod
    def _check_shape(name, tensor, shape):
        # 逐维校验张量形状。
        InputValidation.require_rank(name, tensor, len(shape))
        for axis, (actual, expected) in enumerate(zip(tensor.shape, shape)):
            if expected is None:
                continue
            InputValidation.require(
                actual == expected,
                lambda axis=axis, actual=actual, expected=expected: (
                    f"Expected {name} to have shape "
                    f"{[v if v is not None else tensor.size(i) for i, v in enumerate(shape)]}, "
                    f"but got {list(tensor.shape)}. Axis {axis} must have size {expected}, got {actual}"
                ),
            )

    @staticmethod
    def _check_storage(name, tensor, device):
        # 检查存储布局和所在设备。
        InputValidation.require(
            tensor.layout == torch.strided,
            f"Expected {name} to use torch.strided layout, but got {tensor.layout}",
        )
        InputValidation.require(
            tensor.device == device,
            f"Expected {name} on the same device as hidden_states ({device}), but got {tensor.device}",
        )
        InputValidation.require(
            not tensor.is_neg() and not tensor.is_conj(),
            f"Expected {name} to have resolved view bits, but got "
            f"is_neg={tensor.is_neg()}, is_conj={tensor.is_conj()}",
        )

    @staticmethod
    def _check_strides(name, tensor, *, paged):
        # 核对各维步长，按状态池规则处理跨页间隔。
        expected = 1
        for axis in range(tensor.ndim - 1, -1, -1):
            actual = tensor.stride(axis)
            if paged and axis == 0:
                InputValidation.require(
                    actual >= expected,
                    lambda axis=axis, actual=actual, expected=expected: (
                        f"Expected {name} to have stride at least {expected} on axis 0, "
                        f"but got {actual}. Adjacent blocks would overlap by "
                        f"{expected - actual} element{'s' if expected - actual != 1 else ''}"
                    ),
                )
                return
            if paged or tensor.shape[axis] != 1:
                InputValidation.require(
                    actual == expected,
                    lambda axis=axis, actual=actual, expected=expected: (
                        f"Expected {name} to have stride {expected} on axis {axis}, "
                        f"but got stride {actual} for shape {list(tensor.shape)}"
                    ),
                )
            expected *= tensor.shape[axis]

    @staticmethod
    def check_tensor(name, tensor, shape, dtype, device):
        # 依次校验类型、形状、设备和连续性。
        InputValidation.require_tensor(name, tensor)
        InputValidation._check_shape(name, tensor, shape)
        InputValidation.require_dtype(name, tensor, dtype)
        InputValidation._check_storage(name, tensor, device)
        if not tensor.is_contiguous():
            InputValidation._check_strides(name, tensor, paged=False)
            raise ValueError(
                f"Expected contiguous {name}, but got shape {list(tensor.shape)} "
                f"and strides {list(tensor.stride())}"
            )

    @staticmethod
    def runtime_scalars(scale, lower_bound, rms_norm_eps):
        # 校验缩放、衰减下界和归一化常数。
        values = []
        for name, value in (
            ("scale", scale),
            ("lower_bound", lower_bound),
            ("rms_norm_eps", rms_norm_eps),
        ):
            value = float(value)
            narrowed = ctypes.c_float(value).value
            if not math.isfinite(value) or not math.isfinite(narrowed):
                actual = (
                    str(value)
                    if math.isfinite(value)
                    else ("NaN" if math.isnan(value) else f"{value:+}")
                )
                detail = f" (FP32: {narrowed:+})" if math.isfinite(value) else ""
                raise ValueError(
                    f"Expected {name} to be finite after conversion to FP32, but got {actual}{detail}"
                )
            values.append(narrowed)
        # 下界限制衰减范围，归一化常数还要确保转成 FP32 后仍为正的正规数。
        InputValidation.require(
            -5.0 <= float(lower_bound) <= 0.0,
            f"Expected lower_bound to be in [-5, 0], but got {lower_bound}",
        )
        InputValidation.require(
            float(rms_norm_eps) > 0.0 and values[2] >= float.fromhex("0x1.0p-126"),
            f"Expected rms_norm_eps to be at least 2**-126 after conversion to FP32, "
            f"but got {rms_norm_eps} (FP32: {values[2]})",
        )
        return tuple(values)

    @staticmethod
    def check_state_pool(name, tensor, shape, dtype, device):
        # 校验状态池形状及允许带间隔的槽步长。
        InputValidation.require_tensor(name, tensor)
        InputValidation._check_shape(name, tensor, shape)
        InputValidation.require_dtype(name, tensor, dtype)
        InputValidation._check_storage(name, tensor, device)
        InputValidation._check_strides(name, tensor, paged=True)

    @staticmethod
    def _records(arguments, batch, heads, device):
        # 检查回放张量的容量、头数和设备。
        replay_u = arguments["replay_u"]
        InputValidation.require_tensor("replay_u", replay_u)
        InputValidation.require_rank("replay_u", replay_u, 4)
        blocks = arguments["checkpoint_state"].shape[0]
        InputValidation.require(
            batch <= blocks,
            f"Expected batch size to be at most checkpoint_state.shape[0] "
            f"(block count={blocks}), but got batch={batch}",
        )
        # 以回放增量张量的时间维为容量基准，其他回放记录必须覆盖相同的槽和时间范围。
        capacity = replay_u.shape[2]
        InputValidation.require(
            capacity > 0,
            f"Expected replay_u.shape[2] (record capacity) to be positive, but got {capacity}",
        )
        for name, dtype in (
            ("replay_u", torch.float32),
            ("replay_k", torch.float16),
            ("replay_decay", torch.float32),
        ):
            InputValidation.check_state_pool(
                name,
                arguments[name],
                (blocks, heads, capacity, HEAD_DIM),
                dtype,
                device,
            )
        return capacity

    @staticmethod
    def _qkv_dtype(arguments, width, projection_width, device):
        # 根据QKV权重类型校验投影形状和量化约束。
        qkv = arguments["qkv_projection_weight"]
        mx_scale = arguments.get("mx_scale")
        if not isinstance(qkv, torch.Tensor) or qkv.dtype != torch.float8_e4m3fn:
            if isinstance(qkv, torch.Tensor) and qkv.dtype == torch.bfloat16:
                InputValidation.require(
                    mx_scale is None, "BF16 QKV requires mx_scale=None"
                )
            return torch.bfloat16
        if not isinstance(mx_scale, torch.Tensor):
            raise TypeError("E4M3 QKV requires Tensor mx_scale")
        InputValidation.require(
            mx_scale.dtype in (torch.uint8, torch.float8_e8m0fnu),
            "mx_scale requires uint8 or E8M0 exponent bytes",
        )
        # 每 32 个输入通道共用一个指数，允许一维分组或把相邻两组折叠为最后一维。
        groups = width // 32
        scale_shape = (
            (3 * projection_width, groups // 2, 2)
            if mx_scale.ndim == 3
            else (3 * projection_width, groups)
        )
        InputValidation.check_tensor(
            "mx_scale", mx_scale, scale_shape, mx_scale.dtype, device
        )
        InputValidation.require(
            not qkv.requires_grad and not mx_scale.requires_grad,
            "MXFP8 QKV and mx_scale are inference-only",
        )
        return qkv.dtype

    @staticmethod
    def _gate_entries(arguments, width, projection_width):
        # 根据输出门控的投影形式生成待校验的张量规格。
        entries = []
        gate = arguments["output_gate_projection_weight"]
        gate_a = arguments.get("output_gate_a_projection_weight")
        gate_b = arguments.get("output_gate_b_projection_weight")
        if gate is None and (
            gate_a is not None or gate_b is not None or width != H7168
        ):
            InputValidation.require(
                gate_a is not None and gate_b is not None,
                "output_gate_projection_weight=None requires both "
                "output_gate_a_projection_weight and output_gate_b_projection_weight",
            )
            entries.extend(
                [
                    (
                        "output_gate_a_projection_weight",
                        (HEAD_DIM, width),
                        torch.bfloat16,
                    ),
                    (
                        "output_gate_b_projection_weight",
                        (projection_width, HEAD_DIM),
                        torch.bfloat16,
                    ),
                ]
            )
        else:
            # 已提供全秩门控权重时，不能再同时指定两级低秩权重。
            InputValidation.require(
                gate_a is None and gate_b is None,
                "output_gate_projection_weight requires both low-rank gate weights to be None",
            )
            entries.append(
                (
                    "output_gate_projection_weight",
                    (projection_width, width),
                    torch.bfloat16,
                )
            )
        return entries

    @staticmethod
    def validate_inputs(arguments):
        # 从BSH或TH布局推导批次和投影宽度，校验各输入约束。
        x = arguments["hidden_states"]
        InputValidation.require_tensor("hidden_states", x)
        InputValidation.require_rank("hidden_states", x, 2, 3)
        seq_offsets = arguments.get("cu_seqlens")
        # BSH 直接从形状读取批次和序列长度，TH 则由相邻偏移确定每个请求的范围。
        if x.ndim == 3:
            InputValidation.require(
                seq_offsets is None,
                f"Expected cu_seqlens to be None for BSH layout, but got {type(seq_offsets).__name__}",
            )
            batch, sequence, width = x.shape
            InputValidation.require(
                sequence > 0,
                f"Expected hidden_states.shape[1] (sequence length) to be positive for BSH layout, but got {sequence}",
            )
        else:
            if seq_offsets is None:
                raise TypeError("Expected cu_seqlens for TH layout, but got None")
            InputValidation.require_tensor("cu_seqlens", seq_offsets)
            InputValidation.require_rank("cu_seqlens", seq_offsets, 1)
            InputValidation.require(
                seq_offsets.shape[0] >= 2,
                f"Expected cu_seqlens to contain at least two offsets for TH layout, but got {seq_offsets.shape[0]}",
            )
            InputValidation.require_dtype(
                "cu_seqlens", seq_offsets, torch.int32, torch.int64
            )
            InputValidation.check_tensor(
                "cu_seqlens",
                seq_offsets,
                seq_offsets.shape,
                seq_offsets.dtype,
                x.device,
            )
            batch = seq_offsets.shape[0] - 1
            width = x.shape[1]
            InputValidation.require(
                x.shape[0] > 0,
                f"Expected hidden_states.shape[0] (token count) to be positive for TH layout, but got {x.shape[0]}",
            )
        InputValidation.require(
            batch > 0,
            f"Expected hidden_states.shape[0] (batch) to be positive for BSH layout, but got {batch}",
        )
        # TH 同时支持两个隐藏维，H4096 还需检查总 token 数上限。
        if x.ndim == 2 and width != H7168:
            InputValidation.require(
                width == H4096,
                f"Expected TH hidden_states width {H7168} or {H4096}, but got {width}",
            )
            InputValidation.require(
                x.shape[0] < TH_TOKEN_LIMIT, "TH H=4096 requires T < 1000000"
            )
        else:
            InputValidation.require(
                width == H7168,
                f"Expected hidden_states.shape[{x.ndim - 1}] (H) to be {H7168}, but got {width}",
            )
        InputValidation.check_tensor(
            "hidden_states", x, x.shape, torch.bfloat16, x.device
        )
        # beta 权重每行对应一个本地头，后续投影宽度由头数乘头维得到。
        beta = arguments["beta_projection_weight"]
        InputValidation.require_tensor("beta_projection_weight", beta)
        InputValidation.require_rank("beta_projection_weight", beta, 2)
        head_count = beta.shape[0]
        # H4096 TP4 仅导出 TH 下的 BF16 低秩门控，A/B 权重形状由 _gate_entries 校验。
        tp4_low_rank = (
            x.ndim == 2
            and width == H4096
            and arguments["output_gate_projection_weight"] is None
            and arguments.get("mx_scale") is None
        )
        extra_heads = " or 64 for TH H=4096" if width != H7168 else ""
        if tp4_low_rank:
            extra_heads += f" or {H4096_TP4_HEADS} for TH H=4096 TP4 low-rank gate"
        InputValidation.require(
            (head_count == TP16_HEADS)
            | (head_count == TP8_HEADS)
            | (head_count == TP4_HEADS)
            | ((head_count == _S6_HEADS) & (x.ndim == 2) & (width != H7168))
            | ((head_count == H4096_TP4_HEADS) & tp4_low_rank),
            f"Expected beta_projection_weight.shape[0] (N) to be {TP4_HEADS} for TP4, "
            f"{TP8_HEADS} for TP8 or {TP16_HEADS} for TP16{extra_heads}, but got {head_count}",
        )
        projection_width = head_count * HEAD_DIM
        device = x.device
        entries = [
            (
                "qkv_projection_weight",
                (3 * projection_width, width),
                InputValidation._qkv_dtype(arguments, width, projection_width, device),
            ),
            ("decay_projection_a_weight", (HEAD_DIM, width), torch.bfloat16),
            ("decay_projection_b_weight", (projection_width, HEAD_DIM), torch.bfloat16),
            ("beta_projection_weight", (head_count, width), torch.bfloat16),
            *InputValidation._gate_entries(arguments, width, projection_width),
            ("output_norm_weight", (HEAD_DIM,), torch.float32),
            ("output_projection_weight", (width, projection_width), torch.bfloat16),
            ("state_indices", (batch,), torch.int32),
            ("conv_num_accepted_tokens", (batch,), torch.int32),
            ("A_log", (head_count,), torch.float32),
            ("dt_bias", (head_count, HEAD_DIM), torch.float32),
        ]
        # 将前面推导出的规格统一用于检查权重、偏置和归一化张量。
        for name, shape, projection_dtype in entries:
            InputValidation.check_tensor(
                name, arguments[name], shape, projection_dtype, device
            )
        conv = arguments["conv_state"]
        checkpoint = arguments["checkpoint_state"]
        InputValidation.check_state_pool(
            "conv_state",
            conv,
            (None, None, 3 * projection_width),
            torch.bfloat16,
            device,
        )
        InputValidation.check_state_pool(
            "checkpoint_state",
            checkpoint,
            (conv.shape[0], head_count, HEAD_DIM, HEAD_DIM),
            torch.float32,
            device,
        )
        InputValidation.require(
            conv.shape[0] > 0,
            f"Expected conv_state.shape[0] (block count) to be positive, but got {conv.shape[0]}",
        )
        InputValidation.require(
            conv.shape[1] >= 3,
            f"Expected conv_state.shape[1] (L) to be at least 3, but got {conv.shape[1]}",
        )
        # 回放池容量按单个请求计算，定长输入可以直接用序列长度检查。
        capacity = InputValidation._records(arguments, batch, head_count, device)
        if x.ndim == 3:
            InputValidation._check_capacity(
                capacity,
                conv.shape[1],
                sequence,
                f"the BSH sequence length is {sequence}",
            )
        conv_weight = arguments["conv1d_weight"]
        InputValidation.require_tensor("conv1d_weight", conv_weight)
        InputValidation.require_rank("conv1d_weight", conv_weight, 2, 3, 4)
        weight_shape = {
            2: (CONV_KERNEL_SIZE, 3 * projection_width),
            3: (3, CONV_KERNEL_SIZE, HEAD_DIM),
            4: (3, head_count, CONV_KERNEL_SIZE, HEAD_DIM),
        }[conv_weight.ndim]
        InputValidation.check_tensor(
            "conv1d_weight", conv_weight, weight_shape, torch.bfloat16, device
        )
        InputValidation.runtime_scalars(
            arguments["scale"], arguments["lower_bound"], arguments["rms_norm_eps"]
        )
        # 状态和回放张量会被原地更新，需单独检查写入约束。
        for name in ("conv_state", "replay_u", "replay_k", "replay_decay"):
            InputValidation.require(
                not arguments[name].requires_grad,
                f"Expected requires_grad=False for writable inference buffer {name}, but got True",
            )
        return {
            name: value
            for name, value in arguments.items()
            if isinstance(value, torch.Tensor)
        }

    @staticmethod
    def _check_capacity(capacity, length, required, reason):
        # 检查回放记录容量是否覆盖所需长度。
        InputValidation.require(
            capacity >= required,
            f"Expected replay_u.shape[2] to be at least {required} because {reason}, but got {capacity}",
        )
        InputValidation.require(
            length >= required + 2,
            f"Expected conv_state.shape[1] (L) to be at least {required + 2} because {reason} "
            f"and two extra positions are required, but got {length}",
        )

    @staticmethod
    def _bounded(values, low, high, name):
        # 逐项检查取值范围并报告非法位置。
        for index, value in enumerate(values):
            if low <= value <= high:
                continue
            if len(values) > 1 and values.count(value) == len(values):
                raise ValueError(
                    f"Expected each value in {name} to be in [{low}, {high}], "
                    f"but all {len(values)} entries are {value}"
                )
            raise ValueError(
                f"Expected {name}[{index}] in [{low}, {high}], but got {value}"
            )

    @staticmethod
    def check_sequence_lengths(heads, lengths):
        # 64 头路径以六个 token 为一条完整请求，不能只检查总行数。
        if heads == _S6_HEADS:
            InputValidation.require(
                all(length == _S6_TOKENS for length in lengths),
                "N=64 requires every sequence length to be 6",
            )

    @staticmethod
    def validate_mega_values(arguments):
        # 检查序列边界和状态索引的实际取值。
        batch = arguments["state_indices"].numel()
        x = arguments["hidden_states"]
        # 把两种布局统一成长度为 batch + 1 的边界表，后续按相邻位置求序列长度。
        if x.ndim == 3:
            prefix = [i * x.shape[1] for i in range(batch + 1)]
        else:
            if x.shape[1] == H4096 and torch.npu.is_current_stream_capturing():
                # H4096 不按主机侧序列长度选型。捕获期间只检查形状能确定的约束，
                # 控制张量的实际值由调用方在图外保证，避免把首次输入固化到图里。
                tokens = x.shape[0]
                InputValidation.require(
                    tokens >= batch, "TH requires at least one token per sequence"
                )
                if arguments["beta_projection_weight"].shape[0] == _S6_HEADS:
                    InputValidation.require(
                        tokens == batch * _S6_TOKENS,
                        "N=64 requires exactly 6 tokens per sequence",
                    )
                InputValidation._check_capacity(
                    arguments["replay_u"].shape[2],
                    arguments["conv_state"].shape[1],
                    (tokens + batch - 1) // batch,
                    "capacity must cover the average sequence length",
                )
                return None
            prefix = arguments["cu_seqlens"].detach().cpu().tolist()
        # 捕获图时直接返回边界，跳过后面依赖主机读取控制张量的检查。
        if torch.npu.is_current_stream_capturing():
            return prefix
        tokens = x.shape[0] if x.ndim == 2 else batch * x.shape[1]
        InputValidation.require(
            prefix[0] == 0, f"Expected cu_seqlens[0] to be 0, but got {prefix[0]}"
        )
        InputValidation.require(
            prefix[-1] == tokens,
            f"Expected cu_seqlens[{batch}] to equal hidden_states.shape[0] ({tokens} tokens), "
            f"but got {prefix[-1]}",
        )
        InputValidation.require(
            tokens < 2**31, f"Expected token count to fit in int32, but got {tokens}"
        )
        # 首尾偏移正确仍可能存在空序列或内部逆序，逐段检查并核对回放容量。
        if x.ndim == 2:
            lengths = []
            for index, (start, end) in enumerate(zip(prefix, prefix[1:])):
                if end <= start:
                    raise ValueError(
                        f"Expected cu_seqlens[{index + 1}] to exceed cu_seqlens[{index}] "
                        f"({start}), but got {end}. TH batch entry {index} has length {end - start}"
                    )
                lengths.append(end - start)
            longest = max(lengths)
            InputValidation._check_capacity(
                arguments["replay_u"].shape[2],
                arguments["conv_state"].shape[1],
                longest,
                f"TH batch entry {lengths.index(longest)} has length {longest}",
            )
        indices = arguments["state_indices"].detach().cpu().tolist()
        InputValidation._bounded(
            indices, 0, arguments["conv_state"].shape[0] - 1, "state_indices"
        )
        # 不同请求写入同一槽会互相覆盖，记录首次使用位置以便报告冲突。
        seen = {}
        for index, slot in enumerate(indices):
            if slot in seen:
                raise ValueError(
                    f"Expected distinct state_indices, but state_indices[{seen[slot]}] "
                    f"and state_indices[{index}] both refer to slot {slot}"
                )
            seen[slot] = index
        counts = arguments["conv_num_accepted_tokens"].detach().cpu().tolist()
        InputValidation._bounded(
            counts, 0, arguments["conv_state"].shape[1] - 2, "conv_num_accepted_tokens"
        )
        return prefix

    @staticmethod
    def _overlap(left, right):
        """先比较整体跨度。仅在跨度相交时跳过块之间的填充区域。"""
        left_start, end_a, width_a, step_a = left
        right_start, end_b, width_b, step_b = right
        stop = min(end_a, end_b)
        while left_start < stop and right_start < stop:
            if left_start + width_a <= right_start:
                left_start += (
                    (right_start - left_start - width_a) // step_a + 1
                ) * step_a
            elif right_start + width_b <= left_start:
                right_start += (
                    (left_start - right_start - width_b) // step_b + 1
                ) * step_b
            else:
                return True
        return False

    @staticmethod
    def validate_aliases(tensors, writable):
        # 根据读写范围检查张量间的存储重叠。
        spans = {}
        for name, tensor in tensors.items():
            InputValidation.require(
                tensor.device.type != "meta",
                f"Expected {name} to have physical storage for alias validation, but got a meta tensor",
            )
            start = tensor.data_ptr()
            size = tensor.numel() * tensor.element_size()
            # 状态池的槽间允许有空隙，重叠检查只计每个槽实际占用的区间。
            if name in (
                "conv_state",
                "checkpoint_state",
                "replay_u",
                "replay_k",
                "replay_decay",
            ):
                width = tensor[0].numel() * tensor.element_size()
                step = tensor.stride(0) * tensor.element_size()
                spans[name] = (
                    start,
                    start + (tensor.shape[0] - 1) * step + width,
                    width,
                    step,
                )
            else:
                if tensor.device.type in ("npu", "privateuseone"):
                    import torch_npu

                    if torch_npu.get_npu_format(tensor) == 29:
                        size = (
                            int(torch_npu.get_storage_size(tensor))
                            * tensor.element_size()
                        )
                spans[name] = (start, start + size, size, size)
        names = tuple(tensors)
        # 两个只读视图可以共享存储；仅当至少一方会写入且设备相同时才比较区间。
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                if left not in writable and right not in writable:
                    continue
                if tensors[left].device != tensors[right].device:
                    continue
                if InputValidation._overlap(spans[left], spans[right]):
                    raise ValueError(
                        f"Tensors {left} and {right} overlap in memory. Use separate buffers"
                    )

    @staticmethod
    def real_boundary(tensors, writable):
        # 在真实设备下发前校验张量类型、设备与存储格式。
        for name, tensor in tensors.items():
            InputValidation.require(
                tensor.device.type in ("npu", "privateuseone"),
                f"Expected {name} on an NPU, but got {tensor.device}",
            )
            if type(tensor) is not torch.Tensor:
                parameter = isinstance(tensor, torch.nn.Parameter)
                actual = "torch.nn.Parameter" if parameter else type(tensor).__name__
                hint = f". Pass {name}.detach() instead" if parameter else ""
                raise ValueError(
                    f"Expected {name} to be a plain torch.Tensor, but got {actual}{hint}"
                )
        InputValidation.validate_aliases(tensors, writable)
        import torch_npu

        nz_weights = (
            "qkv_projection_weight",
            "decay_projection_a_weight",
            "decay_projection_b_weight",
            "beta_projection_weight",
            "output_gate_projection_weight",
            "output_gate_a_projection_weight",
            "output_gate_b_projection_weight",
            "output_projection_weight",
        )

        def check_format(name, expected, formats):
            # 核对张量的NPU物理格式。
            code = torch_npu.get_npu_format(tensors[name])
            if code not in formats:
                actual = {0: "NCHW", 2: "ND", 29: "FRACTAL_NZ"}.get(
                    code, f"format {code}"
                )
                raise ValueError(
                    f"Expected {name} to use {expected} storage, but got {actual}"
                )

        # 先校验普通张量的布局，再单独处理允许特殊物理格式的权重。
        for name in tensors:
            if name not in nz_weights:
                check_format(name, "ND", (0, 2))
        if "hidden_states" in tensors:
            for name in nz_weights:
                if name not in tensors:
                    continue
                if (
                    name == "qkv_projection_weight"
                    and tensors[name].dtype == torch.float8_e4m3fn
                ):
                    check_format(name, "ND", (0, 2))
                else:
                    check_format(name, "FRACTAL_NZ", (29,))
            return resolve_core_count(tensors["hidden_states"])


class KDAExecutionGuard:
    """在设备当前流上管理输入生命周期和跨流读写依赖。"""

    @staticmethod
    def on_device(function):
        @functools.wraps(function)
        # 在输入张量所属设备的上下文中执行。
        def checked(*args, **kwargs):
            # 根据隐藏状态所在设备切换执行上下文。
            ref = args[0] if args else kwargs.get("hidden_states")
            if not isinstance(ref, torch.Tensor) or ref.device.type not in (
                "npu",
                "privateuseone",
            ):
                return function(*args, **kwargs)
            with torch.npu.device(ref.device):
                return function(*args, **kwargs)

        return checked

    @staticmethod
    @contextmanager
    def ordered(tensors, writable):
        """读取控制张量前先等待相关写入，校验成功后才登记本次发射。"""
        device = tensors["hidden_states"].device
        if device.type == "meta" or torch.npu.is_current_stream_capturing():
            yield lambda function, *args: function(*args)
            return

        stream = torch.npu.current_stream(device)
        # 使用底层存储地址，覆盖同一存储上具有不同偏移的视图。
        accessed = set()
        written = set()
        # 用底层存储地址标识依赖，确保不同张量视图也能匹配同一块内存。
        for name, tensor in tensors.items():
            storage = tensor.untyped_storage().data_ptr()
            accessed.add(storage)
            if name in writable:
                written.add(storage)

        # 同一设备的依赖检查与事件登记需成对完成，流内顺序已由设备保证。
        if device not in _devices:
            _devices.setdefault(device, (threading.RLock(), []))
        lock, pending = _devices[device]
        with lock:
            pending[:] = [entry for entry in pending if not entry[1].query()]
            # 跨流时检查旧写与新访问、旧访问与新写两类冲突，纯读之间无需等待。
            for owner, event, used, modified in pending:
                if owner != stream.npu_stream and (
                    not modified.isdisjoint(accessed) or not used.isdisjoint(written)
                ):
                    stream.wait_event(event)
            yield functools.partial(
                KDAExecutionGuard._launch, stream, pending, tensors, accessed, written
            )

    @staticmethod
    def _launch(stream, pending, tensors, accessed, written, function, *args):
        # 记录流依赖并跟踪异步执行涉及的存储。
        for tensor in tensors.values():
            tensor.record_stream(stream)
        done = torch.npu.Event()
        try:
            result = function(*args)
            if result is not None:
                output = result.untyped_storage().data_ptr()
                accessed.add(output)
                written.add(output)
            return result
        finally:
            # 部分下发也需要排序。事件表不保留任何张量引用。
            done.record(stream)
            pending.append((stream.npu_stream, done, accessed, written))


def resolve_core_count(ref):
    """查询硬件和当前流配额，返回能配对运行的 AIC 数。"""
    if ref.device.type not in ("npu", "privateuseone"):
        raise ValueError("mega_recurrent_kda requires an NPU tensor")
    hardware = torch.npu.get_device_properties(ref.device)
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    cube_count = min(int(hardware.cube_core_num), int(info.cube_core_num))
    vector_count = min(int(hardware.vector_core_num), int(info.vector_core_num))
    effective_quota = min(cube_count, vector_count // 2)
    InputValidation.require(
        effective_quota > 0,
        "Mega KDA requires at least one AIC and its paired AIV cores",
    )
    return effective_quota
