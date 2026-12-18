# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Commit 两种设备实现共用的参数和状态池校验。"""

from __future__ import annotations

import torch

# 每个头的检查点矩阵大小为 D × D。
D = 128


class InputValidation:
    """负责参数和存储约束校验。"""

    @staticmethod
    def require(condition, message):
        if isinstance(condition, bool):
            if not condition:
                raise ValueError(message)
        else:
            torch._check(condition, lambda: message)

    @staticmethod
    def control_metadata(name, tensor, batch, device):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        InputValidation.require(
            tensor.ndim == 1 and tensor.shape[0] == batch, f"{name} must have shape [B]"
        )
        InputValidation.require(
            tensor.dtype == torch.int32, f"{name} must have dtype int32"
        )
        InputValidation.require(
            tensor.layout == torch.strided, f"{name} must have strided layout"
        )
        InputValidation.require(tensor.is_contiguous(), f"{name} must be contiguous")
        InputValidation.require(
            tensor.device == device, f"{name} must share the input device"
        )
        InputValidation.require(
            not tensor.is_neg() and (not tensor.is_conj()),
            f"{name} must resolve negative/conjugate view bits",
        )

    @staticmethod
    def state_pool_metadata(name, tensor, shape, dtype, device):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        shape_label = (
            "[block_num,N,D,D]" if name == "checkpoint_state" else "[block_num,N,S,D]"
        )
        InputValidation.require(
            tensor.ndim == len(shape), f"{name} must have shape {shape_label}"
        )
        for actual, expected in zip(tensor.shape, shape):
            if expected is not None:
                InputValidation.require(
                    actual == expected, f"{name} must have shape {shape_label}"
                )
        InputValidation.require(
            tensor.dtype == dtype, f"{name} must have dtype {dtype}"
        )
        InputValidation.require(
            tensor.layout == torch.strided and tensor.device == device,
            f"{name} must share input device and strided layout",
        )
        expected = 1
        for axis in range(tensor.ndim - 1, 0, -1):
            InputValidation.require(
                tensor.stride(axis) == expected,
                f"{name} only axis 0 may be non-contiguous",
            )
            expected = expected * tensor.shape[axis]
        InputValidation.require(
            tensor.stride(0) >= expected,
            f"{name} axis-0 stride must not overlap paged-state blocks",
        )
        InputValidation.require(
            not tensor.is_neg() and (not tensor.is_conj()),
            f"{name} must resolve view bits",
        )

    @staticmethod
    def _records(a, batch, heads, device):
        u = a["replay_u"]
        if not isinstance(u, torch.Tensor):
            raise TypeError("replay_u must be a torch.Tensor")
        InputValidation.require(u.ndim == 4, "replay_u must be [block_num,N,S,D]")
        blocks = a["checkpoint_state"].shape[0]
        InputValidation.require(
            (blocks > 0) & (batch > 0) & (batch <= blocks),
            "batch must be in [1,block_num]",
        )
        capacity = u.shape[2]
        InputValidation.require(capacity > 0, "record S capacity must be positive")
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
    def commit_metadata(a):
        checkpoint = a["checkpoint_state"]
        if not isinstance(checkpoint, torch.Tensor):
            raise TypeError("checkpoint_state must be a torch.Tensor")
        InputValidation.require(
            checkpoint.ndim == 4, "checkpoint_state must be [block_num,N,D,D]"
        )
        blocks, heads = checkpoint.shape[:2]
        device = checkpoint.device
        InputValidation.require(
            (blocks > 0) & (heads > 0),
            "paged-state block count and heads must be positive",
        )
        InputValidation.state_pool_metadata(
            "checkpoint_state", checkpoint, (blocks, heads, D, D), torch.float32, device
        )
        idx = a["state_indices"]
        if not isinstance(idx, torch.Tensor):
            raise TypeError("state_indices must be a torch.Tensor")
        InputValidation.require(idx.ndim == 1, "state_indices must be [B]")
        batch = idx.shape[0]
        InputValidation.control_metadata("state_indices", idx, batch, device)
        InputValidation.control_metadata(
            "num_accepted_tokens", a["num_accepted_tokens"], batch, device
        )
        InputValidation._records(a, batch, heads, device)
        InputValidation.require(
            not checkpoint.requires_grad,
            "checkpoint_state is an inference-only writable buffer",
        )
        return {
            name: value for name, value in a.items() if isinstance(value, torch.Tensor)
        }

    @staticmethod
    def _bounded(values, low, high, name, message=None):
        if any((v < low or v > high for v in values)):
            raise ValueError(message or f"{name} values must be in [{low},{high}]")

    @staticmethod
    def validate_commit_values(a):
        if torch.npu.is_current_stream_capturing():
            return
        indices = a["state_indices"].detach().cpu().tolist()
        InputValidation._bounded(
            indices, 0, a["checkpoint_state"].shape[0] - 1, "state_indices"
        )
        InputValidation.require(
            len(indices) == len(set(indices)),
            "state_indices must be distinct across batch",
        )
        InputValidation._bounded(
            a["num_accepted_tokens"].detach().cpu().tolist(),
            0,
            a["replay_u"].shape[2],
            "num_accepted_tokens",
        )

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
                "physical alias validation requires real tensors",
            )
            start = tensor.data_ptr()
            size = tensor.numel() * tensor.element_size()
            if name in ("checkpoint_state", "replay_u", "replay_k", "replay_decay"):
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
                    raise ValueError(f"writable buffer overlap: {left} and {right}")

    @staticmethod
    def real_boundary(tensors, writable):
        for name, tensor in tensors.items():
            InputValidation.require(
                tensor.device.type in ("npu", "privateuseone"),
                f"{name} requires NPU inputs",
            )
            InputValidation.require(
                type(tensor) is torch.Tensor,
                f"{name} must be an exact Tensor; detach Parameter inputs",
            )
        InputValidation.validate_aliases(tensors, writable)
        import torch_npu

        for name, tensor in tensors.items():
            InputValidation.require(
                torch_npu.get_npu_format(tensor) in (0, 2),
                f"{name} requires ND storage; paged-state addressing does not support blocked physical formats",
            )
