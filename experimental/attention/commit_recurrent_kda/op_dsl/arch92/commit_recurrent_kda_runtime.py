# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""按当前流的依赖顺序提交已接受的记录前缀。"""

from __future__ import annotations

import functools
import sys
import threading
from contextlib import contextmanager
from types import ModuleType

import torch

if __package__:
    from .commit_recurrent_kda_validation import InputValidation
else:
    from commit_recurrent_kda_validation import InputValidation


def _shared_kda_devices():
    """独立装载的 Mega 和 Commit 共用同一设备上的状态依赖。"""
    key = "_cannbotdsl_kda_call_state"
    state = sys.modules.setdefault(key, ModuleType(key))
    return vars(state).setdefault("devices", {})


_devices = _shared_kda_devices()


class KDAExecutionGuard:
    """在设备当前流上管理输入生命周期和跨流读写依赖。"""

    @staticmethod
    def on_device(function):
        @functools.wraps(function)
        def checked(*args, **kwargs):
            ref = args[0] if args else kwargs.get("checkpoint_state")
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
        device = tensors["checkpoint_state"].device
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


@KDAExecutionGuard.on_device
def _run_commit(
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    launch_blocks,
    compiled_kernel,
) -> None:
    """将已接受的 PA 记录前缀提交到对应的检查点块。

    checkpoint_state 为 FP32，形状为 [block_num,N,D,D]。
    记录只读，形状为 [block_num,N,S,D]；U、K、decay 分别为 FP32、FP16、FP32。
    当前 D=128。各池均通过 state_indices 寻址，第 0 轴可独立包含填充间隙。
    块 0 是有效块。未选块、PA 间隙和全部记录保持不变。
    """
    a = locals().copy()
    tensors = InputValidation.commit_metadata(a)
    InputValidation.real_boundary(tensors, ("checkpoint_state",))
    batch = state_indices.shape[0]
    heads = checkpoint_state.shape[1]
    lanes = launch_blocks(checkpoint_state, batch, heads)

    def span(tensor):
        length = (tensor.shape[0] - 1) * tensor.stride(0) + tensor[0].numel()
        return tensor.as_strided((length,), (1,))

    with KDAExecutionGuard.ordered(tensors, ("checkpoint_state",)) as launch:
        InputValidation.validate_commit_values(a)
        launch(
            compiled_kernel(),
            span(checkpoint_state),
            span(replay_u),
            span(replay_k),
            span(replay_decay),
            num_accepted_tokens,
            state_indices,
            checkpoint_state.stride(0),
            replay_u.stride(0),
            replay_k.stride(0),
            replay_decay.stride(0),
            heads,
            replay_u.shape[2],
            lanes,
        )
