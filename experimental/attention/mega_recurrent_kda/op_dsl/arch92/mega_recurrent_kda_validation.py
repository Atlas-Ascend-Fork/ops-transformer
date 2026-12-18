# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""输入与存储校验、核数解析及 Mega 和 Commit 共用的设备执行保护。"""

from __future__ import annotations

import ctypes
import functools
import math
import sys
import threading
from contextlib import contextmanager
from types import ModuleType

import torch

if __package__:
    from .mega_recurrent_kda_common import (
        available_aic,
        CONV_KERNEL,
        D,
        HIDDEN_SIZE,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
    )
else:
    from mega_recurrent_kda_common import (
        available_aic,
        CONV_KERNEL,
        D,
        HIDDEN_SIZE,
        TP16_HEADS,
        TP4_HEADS,
        TP8_HEADS,
    )


def _shared_kda_devices():
    """独立装载的 Mega 和 Commit 共用同一设备上的状态依赖。"""
    key = "_cannbotdsl_kda_call_state"
    state = sys.modules.setdefault(key, ModuleType(key))
    return vars(state).setdefault("devices", {})


_devices = _shared_kda_devices()


class InputValidation:
    """负责参数和存储约束校验。"""

    @staticmethod
    def require(condition, message):
        if isinstance(condition, bool):
            if not condition:
                raise ValueError(message() if callable(message) else message)
        else:
            torch._check(condition, message if callable(message) else lambda: message)

    @staticmethod
    def require_tensor(name, value):
        if not isinstance(value, torch.Tensor):
            actual = "None" if value is None else type(value).__name__
            raise TypeError(f"Expected {name} to be a torch.Tensor, but got {actual}")

    @staticmethod
    def require_rank(name, tensor, *ranks):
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
        if tensor.dtype not in dtypes:
            expected = " or ".join(map(str, dtypes))
            raise ValueError(
                f"Expected {name} to have dtype {expected}, but got {tensor.dtype}"
            )

    @staticmethod
    def _check_shape(name, tensor, shape):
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
    def tensor_metadata(name, tensor, shape, dtype, device):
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
    def state_pool_metadata(name, tensor, shape, dtype, device):
        InputValidation.require_tensor(name, tensor)
        InputValidation._check_shape(name, tensor, shape)
        InputValidation.require_dtype(name, tensor, dtype)
        InputValidation._check_storage(name, tensor, device)
        InputValidation._check_strides(name, tensor, paged=True)

    @staticmethod
    def _records(a, batch, heads, device):
        u = a["replay_u"]
        InputValidation.require_tensor("replay_u", u)
        InputValidation.require_rank("replay_u", u, 4)
        blocks = a["checkpoint_state"].shape[0]
        InputValidation.require(
            batch <= blocks,
            f"Expected batch size to be at most checkpoint_state.shape[0] "
            f"(block count={blocks}), but got batch={batch}",
        )
        capacity = u.shape[2]
        InputValidation.require(
            capacity > 0,
            f"Expected replay_u.shape[2] (record capacity) to be positive, but got {capacity}",
        )
        for name, dtype in (
            ("replay_u", torch.float32),
            ("replay_k", torch.float16),
            ("replay_decay", torch.float32),
        ):
            InputValidation.state_pool_metadata(
                name, a[name], (blocks, heads, capacity, D), dtype, device
            )
        return capacity

    @staticmethod
    def mega_metadata(a):
        x = a["hidden_states"]
        InputValidation.require_tensor("hidden_states", x)
        InputValidation.require_rank("hidden_states", x, 2, 3)
        cu = a.get("cu_seqlens")
        if x.ndim == 3:
            InputValidation.require(
                cu is None,
                f"Expected cu_seqlens to be None for BSH layout, but got {type(cu).__name__}",
            )
            batch, sequence, width = x.shape
            InputValidation.require(
                sequence > 0,
                f"Expected hidden_states.shape[1] (sequence length) to be positive for BSH layout, but got {sequence}",
            )
        else:
            if cu is None:
                raise TypeError("Expected cu_seqlens for TH layout, but got None")
            InputValidation.require_tensor("cu_seqlens", cu)
            InputValidation.require_rank("cu_seqlens", cu, 1)
            InputValidation.require(
                cu.shape[0] >= 2,
                f"Expected cu_seqlens to contain at least two offsets for TH layout, but got {cu.shape[0]}",
            )
            InputValidation.require_dtype("cu_seqlens", cu, torch.int32, torch.int64)
            InputValidation.tensor_metadata(
                "cu_seqlens", cu, cu.shape, cu.dtype, x.device
            )
            batch = cu.shape[0] - 1
            width = x.shape[1]
            InputValidation.require(
                x.shape[0] > 0,
                f"Expected hidden_states.shape[0] (token count) to be positive for TH layout, but got {x.shape[0]}",
            )
        InputValidation.require(
            batch > 0,
            f"Expected hidden_states.shape[0] (batch) to be positive for BSH layout, but got {batch}",
        )
        InputValidation.require(
            width == HIDDEN_SIZE,
            f"Expected hidden_states.shape[{x.ndim - 1}] (H) to be {HIDDEN_SIZE}, but got {width}",
        )
        InputValidation.tensor_metadata(
            "hidden_states", x, x.shape, torch.bfloat16, x.device
        )
        beta = a["beta_projection_weight"]
        InputValidation.require_tensor("beta_projection_weight", beta)
        InputValidation.require_rank("beta_projection_weight", beta, 2)
        n = beta.shape[0]
        InputValidation.require(
            (n == TP16_HEADS) | (n == TP8_HEADS) | (n == TP4_HEADS),
            f"Expected beta_projection_weight.shape[0] (N) to be {TP4_HEADS} for TP4, "
            f"{TP8_HEADS} for TP8 or {TP16_HEADS} for TP16, but got {n}",
        )
        p = n * D
        device = x.device
        entries = [
            ("qkv_projection_weight", (3 * p, HIDDEN_SIZE), torch.bfloat16),
            ("decay_projection_a_weight", (D, HIDDEN_SIZE), torch.bfloat16),
            ("decay_projection_b_weight", (p, D), torch.bfloat16),
            ("beta_projection_weight", (n, HIDDEN_SIZE), torch.bfloat16),
            ("output_gate_projection_weight", (p, HIDDEN_SIZE), torch.bfloat16),
            ("output_norm_weight", (D,), torch.float32),
            ("output_projection_weight", (HIDDEN_SIZE, p), torch.bfloat16),
            ("state_indices", (batch,), torch.int32),
            ("conv_num_accepted_tokens", (batch,), torch.int32),
            ("A_log", (n,), torch.float32),
            ("dt_bias", (n, D), torch.float32),
        ]
        for name, shape, dt in entries:
            InputValidation.tensor_metadata(name, a[name], shape, dt, device)
        conv = a["conv_state"]
        checkpoint = a["checkpoint_state"]
        InputValidation.state_pool_metadata(
            "conv_state", conv, (None, None, 3 * p), torch.bfloat16, device
        )
        InputValidation.state_pool_metadata(
            "checkpoint_state",
            checkpoint,
            (conv.shape[0], n, D, D),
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
        capacity = InputValidation._records(a, batch, n, device)
        if x.ndim == 3:
            InputValidation._check_capacity(
                capacity,
                conv.shape[1],
                sequence,
                f"the BSH sequence length is {sequence}",
            )
        w = a["conv1d_weight"]
        InputValidation.require_tensor("conv1d_weight", w)
        InputValidation.require_rank("conv1d_weight", w, 2, 3, 4)
        weight_shape = {
            2: (CONV_KERNEL, 3 * p),
            3: (3, CONV_KERNEL, D),
            4: (3, n, CONV_KERNEL, D),
        }[w.ndim]
        InputValidation.tensor_metadata(
            "conv1d_weight", w, weight_shape, torch.bfloat16, device
        )
        InputValidation.runtime_scalars(a["scale"], a["lower_bound"], a["rms_norm_eps"])
        for name in ("conv_state", "replay_u", "replay_k", "replay_decay"):
            InputValidation.require(
                not a[name].requires_grad,
                f"Expected requires_grad=False for writable inference buffer {name}, but got True",
            )
        return {
            name: value for name, value in a.items() if isinstance(value, torch.Tensor)
        }

    @staticmethod
    def _check_capacity(capacity, length, required, reason):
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
    def validate_mega_values(a):
        batch = a["state_indices"].numel()
        x = a["hidden_states"]
        if x.ndim == 3:
            prefix = [i * x.shape[1] for i in range(batch + 1)]
        else:
            prefix = a["cu_seqlens"].detach().cpu().tolist()
        if torch.npu.is_current_stream_capturing():
            return prefix
        tokens = x.numel() // HIDDEN_SIZE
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
                a["replay_u"].shape[2],
                a["conv_state"].shape[1],
                longest,
                f"TH batch entry {lengths.index(longest)} has length {longest}",
            )
        indices = a["state_indices"].detach().cpu().tolist()
        InputValidation._bounded(
            indices, 0, a["conv_state"].shape[0] - 1, "state_indices"
        )
        seen = {}
        for index, slot in enumerate(indices):
            if slot in seen:
                raise ValueError(
                    f"Expected distinct state_indices, but state_indices[{seen[slot]}] "
                    f"and state_indices[{index}] both refer to slot {slot}"
                )
            seen[slot] = index
        counts = a["conv_num_accepted_tokens"].detach().cpu().tolist()
        InputValidation._bounded(
            counts, 0, a["conv_state"].shape[1] - 2, "conv_num_accepted_tokens"
        )
        return prefix

    @staticmethod
    def _overlap(left, right):
        """先比较整体跨度。仅在跨度相交时跳过块之间的填充区域。"""
        a, end_a, width_a, step_a = left
        b, end_b, width_b, step_b = right
        stop = min(end_a, end_b)
        while a < stop and b < stop:
            if a + width_a <= b:
                a += ((b - a - width_a) // step_a + 1) * step_a
            elif b + width_b <= a:
                b += ((a - b - width_b) // step_b + 1) * step_b
            else:
                return True
        return False

    @staticmethod
    def validate_aliases(tensors, writable):
        spans = {}
        for name, tensor in tensors.items():
            InputValidation.require(
                tensor.device.type != "meta",
                f"Expected {name} to have physical storage for alias validation, but got a meta tensor",
            )
            start = tensor.data_ptr()
            size = tensor.numel() * tensor.element_size()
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
            "output_projection_weight",
        )

        def check_format(name, expected, formats):
            code = torch_npu.get_npu_format(tensors[name])
            if code not in formats:
                actual = {0: "NCHW", 2: "ND", 29: "FRACTAL_NZ"}.get(
                    code, f"format {code}"
                )
                raise ValueError(
                    f"Expected {name} to use {expected} storage, but got {actual}"
                )

        for name in tensors:
            if name not in nz_weights:
                check_format(name, "ND", (0, 2))
        if "hidden_states" in tensors:
            for name in nz_weights:
                check_format(name, "FRACTAL_NZ", (29,))
            return resolve_core_count(tensors["hidden_states"])


class KDAExecutionGuard:
    """在设备当前流上管理输入生命周期和跨流读写依赖。"""

    @staticmethod
    def on_device(function):
        @functools.wraps(function)
        def checked(*args, **kwargs):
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
    """返回通用内核在当前流可使用的 AIC 数。"""
    return available_aic(ref)
