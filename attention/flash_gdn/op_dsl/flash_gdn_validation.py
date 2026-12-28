# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDN 的 Host 和 Meta 契约。

静态校验不读取张量内容，也不分配设备缓冲区。
所有显式参数检查失败时均抛出 ValueError，在 python -O 下同样有效。"""

import math
from typing import NamedTuple

import torch

CHUNK_SIZE = 64
SUPPORTED_HEAD_DIM = 128
HEAD_DIM = SUPPORTED_HEAD_DIM
MAX_VALUE_HEADS = 96
WORKSPACE_SLOTS = 861
MAX_CHUNK_GROUP = 512
HEADER_WORDS = 10  # 无版本字段的调度头，单位为 INT32。
INT32_MAX = 2**31 - 1
STATUS_OK = 0


class SequenceSpec(NamedTuple):
    batch: int
    n_qk: int
    n_v: int
    length: int
    layout: str


def require(condition, message):
    if not condition:
        # Keep software-defined parameter names intact after the operator prefix.
        raise ValueError(f"flash_gdn: {message}")


def tensor_spec(name, tensor, *, rank, dtypes, shape=None):
    require(tensor is not None, f"{name} is required")
    require(isinstance(tensor, torch.Tensor), f"{name} must be Tensor")
    require(tensor.dim() == rank, f"{name} rank expected {rank}, got {tensor.dim()}")
    require(
        tensor.dtype in dtypes, f"{name} dtype expected {dtypes}, got {tensor.dtype}"
    )
    if shape is not None:
        require(
            tensor.shape == shape,
            f"{name} shape expected {shape}, got {tuple(tensor.shape)}",
        )


def validate_contiguous(name, tensor):
    require(tensor.is_contiguous(), f"{name} must be contiguous")


def validate_layout(layout):
    require(isinstance(layout, str), "layout must be str")
    require(
        layout in ("BNSD", "BSND", "TND"),
        f"layout expected BNSD/BSND/TND, got {layout!r}",
    )


def validate_sizes(batch, n_qk, n_v, length):
    for name, value in (
        ("batch", batch),
        ("Nqk", n_qk),
        ("Nv", n_v),
        ("storage length", length),
    ):
        require(
            isinstance(value, int)
            and not isinstance(value, bool)
            and 0 < value <= INT32_MAX,
            f"{name} must be a positive INT32-sized integer",
        )
    require(n_qk <= n_v <= MAX_VALUE_HEADS, "heads must satisfy 1 <= Nqk <= Nv <= 96")
    require(n_v % n_qk == 0, "GQA requires Nv % Nqk == 0")
    require(batch + HEADER_WORDS < 2**31, "metadata size exceeds int32")


def validate_length_specs(cu_seqlens, seqused, spec):
    # 长度参数按布局互斥；定长布局省略 seqused 时使用完整 S。
    if spec.layout == "TND":
        require(cu_seqlens is not None, "cu_seqlens is required for TND")
        require(seqused is None, "seqused must be None for TND; use cu_seqlens")
    else:
        require(
            cu_seqlens is None, "cu_seqlens must be None for BNSD/BSND; use seqused"
        )
    for name, value, size in (
        ("cu_seqlens", cu_seqlens, spec.batch + 1),
        ("seqused", seqused, spec.batch),
    ):
        if value is not None:
            tensor_spec(name, value, rank=1, dtypes=(torch.int32,), shape=(size,))
            validate_contiguous(name, value)


def validate_inputs(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    A_log,
    dt_bias,
    *,
    metadata,
    cu_seqlens,
    seqused,
    scale,
    output_final_state,
    return_intermediate_states,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    use_beta_sigmoid_in_kernel,
    allow_neg_eigval,
    disable_recompute,
    layout,
    real_execution=False,
    cu_seqlens_cpu=None,
):
    """在构造视图、类型转换、复制或分配前，执行 Python/Meta 共用检查。"""
    validate_layout(layout)
    require(
        cu_seqlens_cpu is None,
        "cu_seqlens_cpu must be None; host lengths are unsupported",
    )
    flags = dict(
        output_final_state=output_final_state,
        return_intermediate_states=return_intermediate_states,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
    )
    for name, flag_value in flags.items():
        require(isinstance(flag_value, bool), f"{name} must be bool")
    require(
        scale is None
        or (isinstance(scale, (int, float)) and not isinstance(scale, bool)),
        "scale must be a number excluding bool, or None",
    )
    if scale is not None:
        require(math.isfinite(scale), f"scale must be finite, got {scale}")
    rank = 3 if layout == "TND" else 4
    inputs = dict(q=q, k=k, v=v, g=g, beta=beta, metadata=metadata)
    # 使用对象属性前，先检查所有必需对象。
    for name, input_tensor in inputs.items():
        require(input_tensor is not None, f"{name} is required")
        require(isinstance(input_tensor, torch.Tensor), f"{name} must be Tensor")
    for name, input_tensor in (("q", q), ("k", k), ("v", v)):
        tensor_spec(name, input_tensor, rank=rank, dtypes=(torch.bfloat16,))
    tensor_spec(
        "g",
        g,
        rank=rank - 1,
        dtypes=(torch.bfloat16, torch.float32)
        if use_gate_in_kernel
        else (torch.float32,),
    )
    tensor_spec(
        "beta",
        beta,
        rank=rank - 1,
        dtypes=(torch.bfloat16, torch.float32)
        if use_beta_sigmoid_in_kernel
        else (torch.float32,),
    )
    if layout == "TND":
        require(cu_seqlens is not None, "cu_seqlens is required for TND")
        tensor_spec("cu_seqlens", cu_seqlens, rank=1, dtypes=(torch.int32,))
        batch, length, n_qk, n_v = (
            cu_seqlens.shape[0] - 1,
            q.shape[0],
            q.shape[1],
            v.shape[1],
        )
        expected_v = (length, n_v, SUPPORTED_HEAD_DIM)
    else:
        batch = q.shape[0]
        length = q.shape[2 if layout == "BNSD" else 1]
        n_qk = q.shape[1 if layout == "BNSD" else 2]
        n_v = v.shape[1 if layout == "BNSD" else 2]
        expected_v = (
            (batch, n_v, length, SUPPORTED_HEAD_DIM)
            if layout == "BNSD"
            else (batch, length, n_v, SUPPORTED_HEAD_DIM)
        )
    validate_sizes(batch, n_qk, n_v, length)
    for name, input_tensor in (("q", q), ("k", k), ("v", v)):
        require(
            input_tensor.shape[-1] == SUPPORTED_HEAD_DIM,
            f"{name} head dimension expected 128, got {input_tensor.shape[-1]}",
        )
    expected_g = (length, n_v) if layout == "TND" else (batch, length, n_v)
    for name, input_tensor, shape in (
        ("k", k, q.shape),
        ("v", v, expected_v),
        ("g", g, expected_g),
        ("beta", beta, expected_g),
    ):
        require(
            input_tensor.shape == shape,
            f"{name} shape expected {tuple(shape)}, got {tuple(input_tensor.shape)}",
        )
    if initial_state is not None:
        tensor_spec(
            "initial_state",
            initial_state,
            rank=4,
            dtypes=(torch.float32, torch.bfloat16),
            shape=(batch, n_v, SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM),
        )
        inputs["initial_state"] = initial_state
    require(
        not allow_neg_eigval or use_beta_sigmoid_in_kernel,
        "allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True",
    )
    if use_gate_in_kernel:
        require(A_log is not None, "A_log is required when use_gate_in_kernel=True")
        tensor_spec("A_log", A_log, rank=1, dtypes=(torch.float32,), shape=(n_v,))
        inputs["A_log"] = A_log
        if dt_bias is not None:
            tensor_spec(
                "dt_bias", dt_bias, rank=1, dtypes=(torch.float32,), shape=(n_v,)
            )
            inputs["dt_bias"] = dt_bias
    else:
        require(A_log is None, "A_log must be None when use_gate_in_kernel=False")
        require(dt_bias is None, "dt_bias must be None when use_gate_in_kernel=False")
    tensor_spec("metadata", metadata, rank=1, dtypes=(torch.int32,))
    require(
        metadata.numel() >= HEADER_WORDS,
        f"metadata shorter than schedule header: expected >=10, got {metadata.numel()}",
    )
    for name, input_tensor in inputs.items():
        validate_contiguous(name, input_tensor)
    spec = SequenceSpec(batch, n_qk, n_v, length, layout)
    validate_length_specs(cu_seqlens, seqused, spec)
    for name, input_tensor in inputs.items():
        require(
            input_tensor.device == q.device, f"{name} must be on the same device as q"
        )
    if real_execution:
        require(
            q.device.type in ("npu", "privateuseone"), "execution device must be NPU"
        )
        require_arch35(q.device)
    return spec


def read_lengths(cu_seqlens, seqused, spec):
    """阻塞复制保证调用流上的写入可见；使用 Python 整数避免溢出。"""
    lengths = None
    if cu_seqlens is not None:
        values = cu_seqlens.detach().cpu().tolist()
        require(values[0] == 0, f"cu_seqlens[0] must be 0, got {values[0]}")
        lengths = [int(end) - int(start) for start, end in zip(values, values[1:])]
        for index, size in enumerate(lengths):
            require(
                size > 0, f"cu_seqlens length[{index}] must be positive, got {size}"
            )
            if spec.layout != "TND":
                require(
                    size <= spec.length,
                    f"cu_seqlens length[{index}] exceeds S={spec.length}: {size}",
                )
        if spec.layout == "TND":
            require(
                values[-1] == spec.length,
                f"cu_seqlens end expected {spec.length}, got {values[-1]}",
            )
    if seqused is not None:
        used = seqused.detach().cpu().tolist()
        for index, size in enumerate(used):
            require(
                0 < size <= spec.length,
                f"seqused[{index}] length out of bounds: {size}",
            )
            if lengths is not None:
                require(
                    size == lengths[index],
                    f"seqused[{index}] expected {lengths[index]} from cu_seqlens, got {size}",
                )
        lengths = used
    if lengths is None:
        lengths = [spec.length] * spec.batch
    require(sum(lengths) <= INT32_MAX, "sequence length prefix exceeds INT32 range")
    return lengths


def validate_schedule(decoded, spec, lengths, core_num, has_cu):
    """根据本次调用检查已解码的 staged/persistent 记录。"""
    expected = {
        "status": STATUS_OK,
        "core_num": core_num,
        "batch": spec.batch,
        "value_heads": spec.n_v,
        "workspace_slots": WORKSPACE_SLOTS,
        "has_cu": int(has_cu),
    }
    for name, value in expected.items():
        require(
            decoded[name] == value,
            f"metadata {name} expected {value}, got {decoded[name]}",
        )
    next_chunk = [0] * spec.batch
    starts = [0] * spec.batch
    if spec.layout == "TND":
        for index in range(1, spec.batch):
            starts[index] = starts[index - 1] + lengths[index - 1]
    if decoded["template"] == "persistent":
        # 解码器已检查任务链边界、环、每个头的唯一性及 B*Nv 完整覆盖。
        # 此处进一步核对每项任务与本次调用是否一致。
        for core, tasks in enumerate(decoded["chunk_tasks_by_core"]):
            for task in tasks:
                batch_idx = task["batch_idx"]
                require(
                    core < core_num, "metadata persistent task uses unavailable core"
                )
                require(
                    task["storage_batch_idx"]
                    == (0 if spec.layout == "TND" else batch_idx),
                    f"metadata persistent batch[{batch_idx}] storage batch mismatch",
                )
                require(
                    task["token_start"] == starts[batch_idx]
                    and task["sequence_length"] == lengths[batch_idx],
                    f"metadata persistent batch[{batch_idx}] token range mismatch",
                )
        return decoded
    for index, record in enumerate(decoded["stage12_rounds"]):
        prefix = f"metadata round[{index}]"
        require(record["stage12_round_idx"] == index, f"{prefix} index mismatch")
        require(
            len(set(record["batch_idx"])) == len(record["batch_idx"]),
            f"{prefix} repeats batch",
        )
        require(
            1
            <= record["group_num"]
            <= min(MAX_CHUNK_GROUP, WORKSPACE_SLOTS // spec.n_v),
            f"{prefix} group_num outside workspace bound",
        )
        for stage in (1, 2):
            require(
                all(
                    pair == (0, 0)
                    for pair in record[f"stage{stage}_core_ranges"][core_num:]
                ),
                f"{prefix} stage{stage} schedules unavailable cores",
            )
        for batch_idx, physical, start, length, chunk, count in zip(
            record["batch_idx"],
            record["storage_batch_idx"],
            record["token_start"],
            record["valid_seq_len"],
            record["chunk_start_per_group"],
            record["chunk_num_per_group"],
        ):
            require(
                0 <= batch_idx < spec.batch,
                f"{prefix} batch index out of bounds: {batch_idx}",
            )
            require(
                physical == (0 if spec.layout == "TND" else batch_idx),
                f"{prefix} storage batch mismatch",
            )
            require(
                start == starts[batch_idx] and length == lengths[batch_idx],
                f"{prefix} batch[{batch_idx}] token range expected {starts[batch_idx]}/{lengths[batch_idx]}, got {start}/{length}",
            )
            require(
                chunk == next_chunk[batch_idx],
                f"{prefix} batch[{batch_idx}] chunk partition is not contiguous",
            )
            require(
                0 < count <= record["group_num"]
                and chunk + count <= (length + CHUNK_SIZE - 1) // CHUNK_SIZE,
                f"{prefix} batch[{batch_idx}] chunk range out of bounds",
            )
            next_chunk[batch_idx] += count
    for batch_idx, length in enumerate(lengths):
        require(
            next_chunk[batch_idx] == (length + CHUNK_SIZE - 1) // CHUNK_SIZE,
            f"metadata batch[{batch_idx}] chunk coverage incomplete",
        )
    return decoded


def validate_storage(name, tensor):
    """接受带步长、无重叠且底层存储容量充足的缓冲区。"""
    span = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            require(stride >= span, f"{name} stride overlaps or is negative")
            span += (size - 1) * stride
    last = tensor.storage_offset() + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    require(
        tensor.storage_offset() >= 0
        and (last + 1) * tensor.element_size() <= tensor.untyped_storage().nbytes(),
        f"{name} accessible range exceeds storage capacity",
    )


def validate_buffer(name, tensor, shape, dtype, *, contiguous=True):
    tensor_spec(name, tensor, rank=len(shape), dtypes=(dtype,), shape=shape)
    if contiguous:
        validate_contiguous(name, tensor)
    validate_storage(name, tensor)


class OutputConditions(NamedTuple):
    final_state: bool
    chunk_states: bool
    matrices: bool
    caches: bool
    norm: bool
    beta: bool


def output_conditions(
    *,
    inference,
    output_final_state,
    return_intermediate_states,
    disable_recompute,
    use_qk_l2norm_in_kernel,
    use_beta_sigmoid_in_kernel,
):
    training = not inference
    return OutputConditions(
        final_state=output_final_state,
        # 推理由状态开关控制，训练在禁用重计算时保存各 chunk 入口状态。
        chunk_states=(inference and return_intermediate_states)
        or (training and disable_recompute),
        matrices=training,
        caches=training and disable_recompute,
        norm=training and use_qk_l2norm_in_kernel,
        beta=training and use_beta_sigmoid_in_kernel,
    )


def require_arch35(device):
    npu = getattr(torch, "npu", None)
    if npu is None:
        raise RuntimeError("flash_gdn: cannot identify the NPU architecture")
    try:
        name = npu.get_device_properties(device).name
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError("flash_gdn: cannot identify the NPU architecture") from error
    if not isinstance(name, str) or not name.upper().startswith("ASCEND950"):
        raise NotImplementedError(
            f"flash_gdn: supports arch35 (Ascend950) only; device {name!r} is unsupported"
        )
    return "arch35"
