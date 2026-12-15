#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Self-contained ATK executor for aclnnMlaPreprocessV2.

The common four-output reference implementation is embedded in this module so
this directory can run independently. V2 support adds the ABI, qDownOut golden,
and five-output handling without importing a sibling executor.
"""

import torch
import torch.nn.functional as F
import numpy as np
import torch_npu
import os
import types
import shutil
import tempfile
import time
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.celery_config import app as celery_app
from atk.tasks.executors.opp_executor import OppExecutor
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat
from atk.tasks.backends.lib_interface.acl_wrapper import nnopbase, TORCH_TO_ACLTYPE
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
import random
import json
from queue import Empty

from kombu.exceptions import ChannelError
from kombu.transport.filesystem import Channel as FilesystemChannel
from kombu.utils.encoding import bytes_to_str
from kombu.utils.json import loads as kombu_json_loads

QUEUE_MESSAGE_RETRY_COUNT = 200
QUEUE_MESSAGE_RETRY_INTERVAL_SECONDS = 0.01
ATK_COMPARE_QUEUE = "127.0.0.1:9090@compare"

celery_app.conf.task_default_queue = ATK_COMPARE_QUEUE


if not getattr(OppExecutor.before_run, "_mla_run_modes_compat", False):
    _ORIGINAL_OPP_EXECUTOR_BEFORE_RUN = OppExecutor.before_run

    def _before_run_with_default_run_modes(self, input_dataset):
        """Normalize omitted run modes for ATK single-process execution."""
        if self.task_result.run_modes is None:
            self.task_result.run_modes = []
        return _ORIGINAL_OPP_EXECUTOR_BEFORE_RUN(self, input_dataset)

    _before_run_with_default_run_modes._mla_run_modes_compat = True
    OppExecutor.before_run = _before_run_with_default_run_modes


def _safe_filesystem_queue_get(self, queue):
    """Claim filesystem-transport messages only after their JSON is complete."""
    queue_suffix = f".{queue}.msg"
    for filename in sorted(os.listdir(self.data_folder_in)):
        if queue_suffix not in filename:
            continue
        source_path = os.path.join(self.data_folder_in, filename)
        message = None
        for _ in range(QUEUE_MESSAGE_RETRY_COUNT):
            try:
                with open(source_path, "rb") as message_file:
                    payload = message_file.read()
                message = kombu_json_loads(bytes_to_str(payload))
                break
            except json.JSONDecodeError:
                time.sleep(QUEUE_MESSAGE_RETRY_INTERVAL_SECONDS)
            except OSError:
                break
        if message is None:
            continue

        processed_folder = (
            self.processed_folder if self.store_processed else tempfile.gettempdir()
        )
        try:
            shutil.move(source_path, processed_folder)
        except OSError:
            continue

        if not self.store_processed:
            message_path = os.path.join(processed_folder, filename)
            try:
                os.remove(message_path)
            except OSError as error:
                raise ChannelError(
                    f"Cannot remove file {message_path!r} from queue."
                ) from error
        return message
    raise Empty()


FilesystemChannel._get = _safe_filesystem_queue_get


QUANTMAX = 127
QUANTMIN = -128
BLOCK_NUM = 192
BLOCK_SIZE = 128
RANDOM_SEED_MODULUS = 1 << 32
ROPE_HEAD_DIM = 64
COS_INPUT_INDEX = 16
SIN_INPUT_INDEX = 17
Q_NOPE_SCALE_INDEX = 23
MLA_KV_CACHE_NC_DIM0_STRIDE = 2


def _is_rope_disabled_tensor(tensor):
    return isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == (0,)


def _resolve_enable_rope(cos, sin, token_num):
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        raise ValueError("cos and sin must both be tensors")
    cos_is_disabled = _is_rope_disabled_tensor(cos)
    sin_is_disabled = _is_rope_disabled_tensor(sin)
    if cos_is_disabled != sin_is_disabled:
        raise ValueError(
            "cos and sin must both use shape [0] or both use normal shapes"
        )
    if cos_is_disabled:
        return False
    if cos.ndim != 2 or sin.ndim != 2:
        raise ValueError("cos and sin must both be matrices")
    expected_shape = (token_num, ROPE_HEAD_DIM)
    if tuple(cos.shape) != expected_shape or tuple(sin.shape) != expected_shape:
        raise ValueError(f"enabled cos and sin must both have shape {expected_shape}")
    return True


def _mla_kv_cache_dim0_nc_view(t: torch.Tensor):
    """把首轴（blockNum）做成非连续：dim0 的 stride = N × hiddenSize（连续应为 1×）。

    参考 FIA 非连续 KV 构造范式：先开一块 N 倍大的扁平 buffer，再用 as_strided
    把首轴步长设为 N×hidden，使逻辑相邻的两个 block 在物理上间隔 N 倍。
    返回 (非连续 view, 底层 buffer)。调用方必须用 buffer 的真实 shape 创建 ACL Tensor，
    不能让 ATK 按逻辑 shape 回填 storage shape。
    """
    if t.ndim < 1 or t.shape[0] == 0:
        return t, None
    N = MLA_KV_CACHE_NC_DIM0_STRIDE
    b0 = t.shape[0]
    rest = tuple(t.shape[1:])
    hidden = 1
    for s in rest:
        hidden *= int(s)

    # N 倍大的扁平 buffer（连续）
    buf = torch.zeros((N * b0,) + rest, dtype=t.dtype, device=t.device)
    # 首轴步长设为 N×hidden，其余轴沿用连续 stride —— 等价于 buf[::N]，但显式表达
    view = buf.as_strided(size=t.shape, stride=(N * hidden,) + tuple(buf.stride()[1:]))
    view.copy_(t)  # 仅填充逻辑 block，间隔的空洞保持为 0
    return view, buf


def _mla_kv_cache_dim0_nc_empty(shape, dtype, device="npu"):
    """构造一个「逻辑 shape=shape、底层 storage 首轴放大 N 倍、dim0 stride=N×hidden」的
    全零 device 张量，用作非连续 cache 的 OUTPUT。

    和 _mla_kv_cache_dim0_nc_view 镜像：先开 N 倍大的真实 buffer，再 as_strided 出逻辑视图。
    这样 create_acl_tensor 读到的是「逻辑 shape 不变、storage=N×、2× stride」——逻辑 shape 不变
    可避免 aclnn InferShape 不匹配；底层 N× buffer 保证 kernel 按 2b 写不越界；回读按 storage
    拷回后，view[b]=buf[N*b] 正好取到写入值，与连续 golden 对齐。
    返回 (strided view, 底层 buffer)。buffer 需被持有以防回收。
    """
    N = MLA_KV_CACHE_NC_DIM0_STRIDE
    shape = tuple(int(s) for s in shape)
    b0 = shape[0]
    rest = shape[1:]
    hidden = 1
    for s in rest:
        hidden *= int(s)
    buf = torch.zeros((N * b0,) + rest, dtype=dtype, device=device)
    view = buf.as_strided(size=shape, stride=(N * hidden,) + tuple(buf.stride()[1:]))
    return view, buf


def _mla_kv_cache_dim0_nc_view_nz(t_nd: torch.Tensor):
    """把 ND cache（[BLOCK_NUM, BLOCK_SIZE, 1, X]）转成「FRACTAL_NZ + 首轴(blockNum)非连续」的
    npu 张量，等价于父类 npu_cast_to_nz 再叠加 dim0 N× 非连续。

    流程：reshape→transdata_nd2nz 得到 NZ 排布的数据 [BLOCK_NUM, C1, 128, 16]；
    再开 N×BLOCK_NUM 的连续 buffer，as_strided 首轴步长为 N×hidden，copy_ 填入（空洞保持 0）。
    NZ 格式由 create_acl_tensor 的 format 参数(FRACTAL_NZ)声明，不做 npu_format_cast——
    kernel 不读输入 cache（只有 dim0 stride 对 tiling 有意义），且 format_cast 会改变物理
    storage/stride，叠加 as_strided 易让 descriptor 与真实 buffer 不一致而越界。
    返回 (非连续 NZ view, 底层 buffer)。buffer 需被持有以防回收。
    """
    N = MLA_KV_CACHE_NC_DIM0_STRIDE
    nz = transdata_nd2nz(t_nd.reshape((BLOCK_NUM, BLOCK_SIZE, -1))).contiguous().npu()
    b0 = nz.shape[0]
    rest = tuple(nz.shape[1:])
    hidden = 1
    for s in rest:
        hidden *= int(s)
    buf = torch.zeros((N * b0,) + rest, dtype=nz.dtype, device=nz.device)
    view = buf.as_strided(size=nz.shape, stride=(N * hidden,) + tuple(buf.stride()[1:]))
    view.copy_(nz)  # 仅填充逻辑 block，间隔空洞保持 0
    return view, buf


def round_up(val: int, align: int) -> int:
    if align == 0:
        return 0
    return -(val // -align) * align


def transdata_nd2nz(x: torch.Tensor) -> torch.Tensor:
    align = 32 if x.dtype == torch.int8 else 16
    x = x if x.dim() == 3 else x.unsqueeze(0)

    batch, row, col = x.shape[0], round_up(x.shape[1], 16), round_up(x.shape[2], align)
    pad_row = row - x.shape[1]
    pad_col = col - x.shape[2]

    ret = F.pad(x, ((0, pad_row, 0, pad_col)))
    ret = torch.reshape(ret, (batch, row // 16, 16, col // align, align))
    ret = torch.permute(ret, [0, 3, 1, 2, 4])
    ret = torch.reshape(
        ret, (ret.shape[0], ret.shape[1], ret.shape[2] * ret.shape[3], ret.shape[4])
    )
    return ret


def reshape_and_cache_cpu(
    key: torch.Tensor,
    key_rope: torch.Tensor,
    key_cache_in: torch.Tensor,
    key_cache_rope_in: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_mode: int,
) -> None:
    key_cache_in, key_cache_rope_in = key_cache_in.clone(), key_cache_rope_in.clone()
    valid_indicies = torch.where(slot_mapping >= 0)[0]
    valid_slots = slot_mapping[valid_indicies]

    key_nope_valid = key[valid_indicies]
    key_rope_valid = key_rope[valid_indicies]

    block_idx = valid_slots // BLOCK_SIZE
    block_offset = valid_slots % BLOCK_SIZE

    if cache_mode == 0:
        key_cache_in[block_idx, block_offset] = torch.unsqueeze(
            torch.cat((key_nope_valid, key_rope_valid), dim=-1), dim=1
        )
        return key_cache_in, torch.zeros_like(key_cache_in)
    key_cache_in[block_idx, block_offset] = torch.unsqueeze(key_nope_valid, dim=1)
    key_cache_rope_in[block_idx, block_offset] = torch.unsqueeze(key_rope_valid, dim=1)
    return key_cache_in, key_cache_rope_in


def rms_norm_cpu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    square_sum = torch.sum(torch.square(x.float()), axis=-1, keepdims=True)
    rms_factor = 1.0 / torch.sqrt(square_sum / x.shape[-1] + epsilon)
    ret = x * rms_factor * gamma.float()
    if beta != None:
        ret += beta.float()
    return ret


def rms_norm_quant_cpu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    quant_scale: torch.Tensor = None,
    quant_offset: torch.Tensor = None,
):
    # RmsNorm
    x_norm = rms_norm_cpu(x, gamma, beta)
    # quant
    dynamic_quant = quant_scale == None and quant_offset == None
    if dynamic_quant:
        max_abs_val, _ = torch.max(torch.abs(x_norm), dim=-1, keepdim=True)
        scale = 127.0 / max_abs_val
        ret = torch.clamp(torch.round(x_norm * scale).half(), min=-128, max=127)
        return ret, 1 / scale
    else:
        quant_scale = 1.0 / quant_scale.float().item()
        quant_offset = quant_offset.float().item()
        ret = x_norm * quant_scale + quant_offset
        ret = torch.clamp(torch.round(ret.half()), min=-128, max=127).to(torch.int8)
    return ret


def mm_w8a8_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    deq_scale: torch.Tensor,
    per_token_scale: torch.Tensor = None,
    deq_offset: torch.Tensor = None,
) -> torch.Tensor:
    ret = torch.matmul(x.to(torch.int32), weight.transpose(0, 1).to(torch.int32))

    deq_scale = deq_scale.reshape((1, -1))
    deq_offset = deq_offset.reshape((1, -1))
    if per_token_scale != None:
        ret = ret.to(torch.float32) * deq_scale * per_token_scale
    else:
        ret += deq_offset
        ret = ret.to(torch.float32) * deq_scale
    return ret


def quant_cpu(
    x: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor = None,
) -> torch.Tensor:
    x = x.to(torch.float32)
    scale = 1.0 / scale.to(torch.float32)

    ret = x * scale
    if offset is not None:
        ret = (ret + offset).half()
    ret = torch.clamp(torch.round(ret).to(torch.int32), min=-128, max=127)
    return ret.to(torch.int8)


def mm_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    x = x.to(torch.float32)
    weight = weight.transpose(1, 0).to(torch.float32)
    return torch.matmul(x, weight)


def mm_einsum_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    x = torch.permute(x, (1, 0, 2)).to(torch.float32)
    weight = weight.to(torch.float32)
    return torch.permute(torch.matmul(x, weight), (1, 0, 2))


def rope_cpu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    def rotate_half(x):
        x0, x1 = x.chunk(2, -1)
        return torch.cat((-x1, x0), dim=x0.ndim - 1)

    x = x.to(torch.float32)
    sin = sin.to(torch.float32)
    cos = cos.to(torch.float32)

    ntoken, head_num, head_size = x.shape
    batch = ntoken
    x = x.view(batch, 1, head_num, head_size)
    cos = cos.view(batch, 1, head_size).unsqueeze(2)
    sin = sin.view(batch, 1, head_size).unsqueeze(2)
    return ((x * cos) + (rotate_half(x) * sin)).view(ntoken, head_num, head_size)


def _get_case_seed(task_result: TaskResult) -> int:
    seed_name = "default_seed" if task_result.disable_id_seed else "case id"
    seed = (
        task_result.case_config.default_seed
        if task_result.disable_id_seed
        else task_result.case_config.id
    )
    if seed is None:
        raise ValueError(f"{seed_name} must be set to initialize random inputs")
    return int(seed) % RANDOM_SEED_MODULUS


def _case_slots(seed, tokens):
    """Use identical, distinct cache slots for CPU and aclnn."""
    slots = np.random.RandomState(seed).choice(
        BLOCK_NUM * BLOCK_SIZE, tokens, replace=False
    )
    return torch.from_numpy(slots.astype(np.int32))


def _generate_case_primary_input(
    task_result: TaskResult, template: torch.Tensor
) -> torch.Tensor:
    """Generate the declared distribution identically for every ATK backend."""
    case_name = task_result.case_config.name
    distributions = ("uniform_small", "uniform_wide", "normal", "outlier")
    distribution = next(
        (name for name in distributions if f".dist_{name}." in case_name), None
    )
    if distribution is None:
        return template
    profile_token = next(
        token for token in case_name.split(".") if token.startswith("profile_")
    )
    profile_id = int(profile_token.removeprefix("profile_"))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(
        (_get_case_seed(task_result) + 0x4D4C4100) % RANDOM_SEED_MODULUS
    )
    shape = tuple(template.shape)
    if distribution == "uniform_small":
        generated = torch.empty(shape, dtype=torch.float32).uniform_(
            -0.001, 0.001, generator=generator
        )
    elif distribution in ("uniform_wide", "outlier"):
        generated = torch.empty(shape, dtype=torch.float32).uniform_(
            -5.0, 5.0, generator=generator
        )
        if distribution == "outlier" and generated.numel() > 0:
            outlier_count = max(1, round(generated.numel() * 0.001))
            indices = torch.randperm(generated.numel(), generator=generator)[
                :outlier_count
            ]
            generated.view(-1)[indices] *= 1000.0
    else:
        mean = -100.0 + float((profile_id * 37) % 201)
        std = 1.0 + float((profile_id * 11) % 25)
        generated = torch.normal(mean, std, size=shape, generator=generator)
    return generated.to(dtype=template.dtype, device=template.device)


# @register("function_aclnn_mla_preprocess")
class FunctionMlaPreprocessApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionMlaPreprocessApi, self).__init__(task_result)
        self.case_seed = _get_case_seed(task_result)
        self.set_seeds(self.case_seed)

    def set_seeds(self, seed: int):
        """设置所有随机源的种子"""
        # 1. Python built-in random
        random.seed(seed)

        # 2. NumPy
        np.random.seed(seed)

        # 3. PyTorch
        torch.manual_seed(seed)

    def generate_primary_input(self, template: torch.Tensor) -> torch.Tensor:
        """Generate the case-declared L2 distribution identically on every backend."""
        return _generate_case_primary_input(self.task_result, template)

    @staticmethod
    def process_deq_scale(deq_scale: torch.Tensor) -> torch.Tensor:
        """Pack FP32 dequant values into, or preserve, the INT64 ACLNN carrier."""
        scale = deq_scale.detach().cpu().contiguous()
        if scale.dtype == torch.int64:
            return scale
        if scale.dtype != torch.float32:
            raise TypeError(
                f"FP16 deScale must be FLOAT32 or INT64, but got {scale.dtype}"
            )
        packed = scale.numpy().view(np.int32).astype(np.int64, copy=True)
        return torch.from_numpy(packed)

    @staticmethod
    def restore_deq_scale(deq_scale: torch.Tensor) -> torch.Tensor:
        """Restore numerical FP32 scales from an INT64 ACLNN carrier."""
        scale = deq_scale.detach().cpu().contiguous()
        if scale.dtype == torch.float32:
            return scale
        if scale.dtype != torch.int64:
            raise TypeError(
                f"FP16 deScale must be FLOAT32 or INT64, but got {scale.dtype}"
            )
        low_bits = (scale.numpy().astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(
            np.uint32
        )
        return torch.from_numpy(low_bits.view(np.float32).copy())

    def _declared_range(self, input_name):
        for input_config in self.task_result.case_config.inputs:
            if input_config.name == input_name:
                return input_config.range_values
        return None

    def _declared_dtype(self, input_name):
        for input_config in self.task_result.case_config.inputs:
            if input_config.name == input_name:
                return str(input_config.dtype).lower()
        return ""

    def _prepare_deq_scales(self, input_data: InputDataset):
        input_dtype = input_data.kwargs["input"].dtype
        is_fp16_case = input_dtype == torch.float16 or "fp16" in self._declared_dtype(
            "input"
        )
        for index, input_name in enumerate(("deScale0", "deScale1")):
            scale = input_data.kwargs[input_name].detach().cpu().contiguous()
            if not is_fp16_case:
                if scale.dtype == torch.int64:
                    raise TypeError("BF16 deScale only supports FLOAT32 input")
                continue
            if scale.dtype == torch.int64 and torch.count_nonzero(scale).item() == 0:
                value_range = self._declared_range(input_name)
                if isinstance(value_range, (list, tuple)) and len(value_range) == 2:
                    low, high = map(float, value_range)
                    if low != high and (not low.is_integer() or not high.is_integer()):
                        generator = torch.Generator(device="cpu")
                        generator.manual_seed(self.case_seed + 0xD35CA1E + index)
                        numeric_scale = torch.empty(scale.shape, dtype=torch.float32)
                        numeric_scale.uniform_(low, high, generator=generator)
                        scale = self.process_deq_scale(numeric_scale)
            if getattr(self, "device", None) == "cpu":
                scale = self.restore_deq_scale(scale)
            else:
                scale = self.process_deq_scale(scale)
            input_data.kwargs[input_name] = scale

    def ein_sum_out_quant_golden(self, input, scale):
        scale = scale[None, :, None]
        if scale.dtype == torch.bfloat16:
            input = input.float()
            scale = scale.float()
        quant = input * scale
        output = torch.round(quant.float()).half()
        output = torch.min(output, torch.tensor(QUANTMAX, dtype=torch.half))
        output = torch.max(output, torch.tensor(QUANTMIN, dtype=torch.half))
        return output.to(torch.int8)

    def init_by_input_data(self, input_data: InputDataset):
        """
        该接口可实现部门场景下api的初始化需要依赖于当前的输入数据，且不希望计入耗时，
        可以在此接口实现
        :param input_data:
        :return:
        """
        self._prepare_deq_scales(input_data)
        input_data.kwargs["slotmapping"] = _case_slots(
            self.case_seed, input_data.kwargs["input"].shape[0]
        )
        self.enable_rope = _resolve_enable_rope(
            input_data.kwargs.get("cos"),
            input_data.kwargs.get("sin"),
            int(input_data.kwargs["input"].shape[0]),
        )

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_data.kwargs["input"] = self.generate_primary_input(
            input_data.kwargs["input"]
        )
        # ATK promotes floating tensors for the second CPU run. Round the inputs
        # to the declared storage dtype before the FP32 reference arithmetic.
        for config in self.task_result.case_config.inputs:
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
                str(config.dtype).lower()
            )
            if dtype is not None:
                input_data.kwargs[config.name] = input_data.kwargs[config.name].to(
                    dtype
                )
        self.cacheMode = input_data.kwargs["cacheMode"]
        self.input1 = input_data.kwargs["input"]
        self.gamma0 = input_data.kwargs["gamma0"]
        self.beta0 = input_data.kwargs["beta0"]
        self.quantScale0 = input_data.kwargs["quantScale0"]
        self.quantOffset0 = input_data.kwargs["quantOffset0"]
        self.wdqkv = input_data.kwargs["wdqkv"]
        self.deScale0 = input_data.kwargs["deScale0"]
        self.bias0 = input_data.kwargs["bias0"]
        self.gamma1 = input_data.kwargs["gamma1"]
        self.beta1 = input_data.kwargs["beta1"]
        self.quantScale1 = input_data.kwargs["quantScale1"]
        self.quantOffset1 = input_data.kwargs["quantOffset1"]
        self.wuq = input_data.kwargs["wuq"]
        self.deScale1 = input_data.kwargs["deScale1"]
        self.bias1 = input_data.kwargs["bias1"]
        self.gamma2 = input_data.kwargs["gamma2"]
        self.cos = input_data.kwargs["cos"]
        self.sin = input_data.kwargs["sin"]
        self.enable_rope = _resolve_enable_rope(
            self.cos, self.sin, int(self.input1.shape[0])
        )
        self.wuk = input_data.kwargs["wuk"]

        self.slotMapping = input_data.kwargs["slotmapping"]
        self.ctkvScale = input_data.kwargs["ctkvScale"]
        self.qNopeScale = input_data.kwargs["qNopeScale"]

        self.kvCache = input_data.kwargs["kvCache"]
        self.kvCacheRope = input_data.kwargs["kvCacheRope"]
        input_token_num = self.input1.shape[0]
        self.INPUT_HIDDEN_SIZE = self.input1.shape[1]
        head_num = self.wuk.shape[0]
        self.data_type = self.input1.dtype

        self.input_token_num = input_token_num
        self.epsilon = 1e-6
        self.headNum = head_num

        do_rms_norm = input_data.kwargs["doRmsNorm"]
        en_w8a8 = self.wdqkv.dtype == torch.int8

        # CPU标杆
        if en_w8a8:
            if do_rms_norm:
                mm1_in = rms_norm_quant_cpu(
                    self.input1,
                    self.gamma0,
                    self.beta0,
                    self.quantScale0,
                    self.quantOffset0,
                )
            else:
                mm1_in = quant_cpu(self.input1, self.quantScale0, self.quantOffset0)
            mm1_out = mm_w8a8_cpu(
                mm1_in, self.wdqkv, self.deScale0, None, self.bias0
            ).to(self.data_type)
        else:
            mm1_out = mm_cpu(self.input1, self.wdqkv).to(self.data_type)

        split1_out = [mm1_out[..., :512], mm1_out[..., 512:576], mm1_out[..., 576:]]

        self.q_down_input = split1_out[2]
        if en_w8a8:
            mm2_in = rms_norm_quant_cpu(
                split1_out[2],
                self.gamma1,
                self.beta1,
                self.quantScale1,
                self.quantOffset1,
            )
            mm2_out = mm_w8a8_cpu(mm2_in, self.wuq, self.deScale1, None, self.bias1).to(
                self.data_type
            )
        else:
            mm2_in = rms_norm_cpu(split1_out[2], self.gamma1).to(self.data_type)
            mm2_out = mm_cpu(mm2_in, self.wuq).to(self.data_type)

        nope_dim = self.wuk.shape[1]
        rope_dim = 64
        mm2_out = mm2_out.reshape(
            self.input_token_num, self.headNum, nope_dim + rope_dim
        )
        split2_out = [mm2_out[..., :nope_dim], mm2_out[..., nope_dim:]]

        einsum_out = mm_einsum_cpu(split2_out[0], self.wuk).to(self.data_type)

        q_out = einsum_out

        q_rope_out = (
            rope_cpu(split2_out[1], self.cos, self.sin).to(self.data_type)
            if self.enable_rope
            else split2_out[1].to(self.data_type)
        )

        rms3_out = rms_norm_cpu(split1_out[0], self.gamma2).to(self.data_type)
        if self.cacheMode == 2:
            key_out = quant_cpu(rms3_out, self.ctkvScale)
        else:
            key_out = rms3_out

        # rope (key)
        key_rope_out = (
            rope_cpu(split1_out[1].unsqueeze(dim=1), self.cos, self.sin)
            .to(self.data_type)
            .squeeze(dim=1)
            if self.enable_rope
            else split1_out[1].to(self.data_type)
        )

        self.kv_cache_out_cpu, self.kv_cache_rope_out_cpu = reshape_and_cache_cpu(
            key_out,
            key_rope_out,
            self.kvCache,
            self.kvCacheRope,
            self.slotMapping,
            self.cacheMode,
        )

        if self.cacheMode > 1:
            self.kv_cache_out_cpu = transdata_nd2nz(
                self.kv_cache_out_cpu.reshape((BLOCK_NUM, BLOCK_SIZE, -1))
            )
            self.kv_cache_rope_out_cpu = transdata_nd2nz(
                self.kv_cache_rope_out_cpu.reshape((BLOCK_NUM, BLOCK_SIZE, -1))
            )

        if self.cacheMode == 0:
            self.q_out_cpu = torch.cat((q_out, q_rope_out), dim=-1)
            self.q_rope_out_cpu = torch.zeros_like(self.q_out_cpu)
        elif self.cacheMode == 2:
            self.q_out_cpu = self.ein_sum_out_quant_golden(q_out, self.qNopeScale)
            self.q_rope_out_cpu = q_rope_out
        else:  # cache_mode == 1, 3
            self.q_out_cpu = q_out
            self.q_rope_out_cpu = q_rope_out

        return (
            self.q_out_cpu,
            self.kv_cache_out_cpu,
            self.q_rope_out_cpu,
            self.kv_cache_rope_out_cpu,
        )


class aclnnMlaPreprocessApi(AclnnBaseApi):
    process_deq_scale = staticmethod(FunctionMlaPreprocessApi.process_deq_scale)
    restore_deq_scale = staticmethod(FunctionMlaPreprocessApi.restore_deq_scale)
    _declared_range = FunctionMlaPreprocessApi._declared_range
    _declared_dtype = FunctionMlaPreprocessApi._declared_dtype
    _prepare_deq_scales = FunctionMlaPreprocessApi._prepare_deq_scales

    def __init__(self, task_result: TaskResult, backend):
        super(aclnnMlaPreprocessApi, self).__init__(task_result, backend)
        self.case_seed = _get_case_seed(task_result)

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        if input_data.kwargs["cacheMode"] in [2, 3]:
            if name in [
                "wdqkv",
                "wuq",
                "kvCache",
                "kvCacheRope",
            ]:  # 5为输出或输出的位置，此时处理第五5位置的入参，可能为输入或输出
                return AclFormat.ACL_FORMAT_FRACTAL_NZ
            if (
                index == 1 or index == 3
            ):  # 5为输出或输出的位置，此时处理第五5位置的入参，可能为输入或输出
                return AclFormat.ACL_FORMAT_FRACTAL_NZ
        else:
            if name in [
                "wdqkv",
                "wuq",
            ]:  # 5为输出或输出的位置，此时处理第五5位置的入参，可能为输入或输出
                return AclFormat.ACL_FORMAT_FRACTAL_NZ

        return AclFormat.ACL_FORMAT_ND

    def init_by_input_data(self, input_data: InputDataset):
        input_data.kwargs["input"] = _generate_case_primary_input(
            self.task_result, input_data.kwargs["input"]
        )
        self._prepare_deq_scales(input_data)
        input_data.kwargs["slotmapping"] = _case_slots(
            self.case_seed, input_data.kwargs["input"].shape[0]
        )
        self.enable_rope = _resolve_enable_rope(
            input_data.kwargs.get("cos"),
            input_data.kwargs.get("sin"),
            int(input_data.kwargs["input"].shape[0]),
        )
        # ATK passes the declared NZ format to aclnn. Pack the weights in that layout.
        for key in ("wdqkv", "wuq"):
            w = input_data.kwargs[key]
            input_data.kwargs[key] = transdata_nd2nz(w).contiguous().reshape_as(w)
        cacheMode = int(input_data.kwargs["cacheMode"])
        npu_cast_to_nz = lambda tensor: torch_npu.npu_format_cast(
            transdata_nd2nz(tensor.reshape((BLOCK_NUM, BLOCK_SIZE, -1)))
            .contiguous()
            .npu(),
            29,
        )
        if cacheMode > 1:
            input_data.kwargs["kvCache"] = npu_cast_to_nz(input_data.kwargs["kvCache"])
            input_data.kwargs["kvCacheRope"] = npu_cast_to_nz(
                input_data.kwargs["kvCacheRope"]
            )

        # 修改atk源码
        def my_convert_output_data(backend_instance, output_data, index):
            if isinstance(output_data, (list, tuple)):
                data_list = []
                for tmp in output_data:
                    # 注意：这里的递归调用也要改成调用新函数
                    data_list.extend(
                        my_convert_output_data(backend_instance, tmp, index)
                    )
                return [nnopbase.create_x_list(data_list)]
            else:
                dtype = output_data.dtype
                if dtype not in TORCH_TO_ACLTYPE:
                    raise ValueError(f"TORCH_TO_ACLTYPE不支持的dtype：{dtype}")
                torch_dtype = getattr(torch, dtype.replace("torch.", ""))
                empty_tensor = torch.zeros(
                    tuple(output_data.shape), dtype=torch_dtype, device="npu"
                )

                backend_instance.output_cache.append(empty_tensor)
                fmt = backend_instance.get_format(index=index)
                storage_shape = backend_instance.get_storage_shape(index=index)
                out_tensor = nnopbase.create_acl_tensor(
                    empty_tensor, fmt, storage_shape
                )
                return [out_tensor]

        orig_convert_output_data = self.backend.convert_output_data
        try:
            # 3. 动态绑定新方法到当前 backend 实例
            self.backend.convert_output_data = types.MethodType(
                my_convert_output_data, self.backend
            )

            # 4. 调用父类方法
            input_args, output_packages = super().init_by_input_data(input_data)
        finally:
            # 5. 无论成功与否，恢复原方法，避免影响其他算子API
            self.backend.convert_output_data = orig_convert_output_data

        if cacheMode == 2:
            # The weekly ACLNN API checks a [1] view, but the kernel reads
            # one scale per head. Back the view with a full broadcast buffer.
            heads = input_data.kwargs["wuk"].size(0)
            self._q_scale = (
                input_data.kwargs["qNopeScale"].expand(heads).contiguous().npu()
            )
            input_args[Q_NOPE_SCALE_INDEX] = nnopbase.create_acl_tensor(
                self._q_scale[:1], AclFormat.ACL_FORMAT_ND, (heads,)
            )

        # The public ACLNN wrapper maps paired nullptrs to internal shape-[0] tensors.
        if not self.enable_rope:
            cos_arg = input_args[COS_INPUT_INDEX]
            sin_arg = input_args[SIN_INPUT_INDEX]
            cos_arg.tensor = type(cos_arg.tensor)()
            sin_arg.tensor = type(sin_arg.tensor)()

        # input_args, output_packages = super().init_by_input_data(input_data)
        # 获取第一个 tensor 的 size
        self.input_args = input_args
        self_tensor = self.acl_tensor_to_torch(self.input_args[0])
        self.self_shape = self_tensor.size()

        return input_args, output_packages

    def get_cpp_func_signature_type(self):
        # 校验函数
        return (
            "aclnnStatus aclnnMlaPreprocessGetWorkspaceSize(const aclTensor *input,  \
        const aclTensor *gamma0, \
        const aclTensor *beta0, \
        const aclTensor *quantScale0, \
        const aclTensor *quantOffset0,\
        const aclTensor *wdqkv, \
        const aclTensor *deScale0, \
        const aclTensor *bias0, \
        const aclTensor *gamma1, \
        const aclTensor *beta1, \
        const aclTensor *quantScale1, \
        const aclTensor *quantOffset1, \
        const aclTensor *wuq, \
        const aclTensor *deScale1, \
        const aclTensor *bias1, \
        const aclTensor *gamma2, \
        const aclTensor *cos, \
        const aclTensor *sin, \
        const aclTensor *wuk, \
        const aclTensor *kvCache, \
        const aclTensor *kvCacheRope, \
        const aclTensor *slotmapping, \
        const aclTensor *ctkvScale, \
        const aclTensor *qNopeScale, \
        int64_t wdqDim, \
        int64_t qRopeDim, \
        int64_t kRopeDim, \
        double epsilon, \
        int64_t qRotaryCoeff, \
        int64_t kRotaryCoeff, \
        bool transposeWdq, \
        bool transposeWuq, \
        bool transposeWuk, \
        int64_t cacheMode, \
        int64_t quantMode, \
        bool doRmsNorm, \
        int64_t wdkvSplitCount, \
        aclTensor *qOut, \
        aclTensor *kvCacheOut, \
        aclTensor *qRopeOut, \
        aclTensor *krCacheOut, \
        uint64_t *workspaceSize, \
        aclOpExecutor **executor)"
        )

    def __call__(self):
        torch.npu.synchronize()
        self.backend.aclnn_x_get_workspace_size()
        self.backend.aclnn_x()


@register("function_pyaclnn_mla_preprocess_kv_cache_nc_dim0")
class aclnnMlaPreprocessKvCacheNcDim0Api(aclnnMlaPreprocessApi):
    """仅 PyACLNN 路径：将 kvCache / kvCacheRope 首轴(dim0/block 维)变为非连续。

    覆盖 cacheMode 0/1（ND cache）与 2/3（NZ cache），统一思路：
      - 让逻辑 shape 不变（过 aclnn InferShape）；
      - 底层 storage 首轴放大 N 倍、dim0 stride = N×hidden（kernel 按 2b 写不越界）；
      - 回读 view[b]=buf[N*b]，与「连续 golden（ND 直接、NZ 经 transdata_nd2nz）」对齐。

    Input：
      - ND：直接把 kwargs 里的 kvCache/kvCacheRope 换成首轴非连续 torch view，交给 super 构造；
      - NZ：父类会先把 kwargs 转成连续 NZ，故在 super 之后用「NZ + 首轴非连续」的手动 acl 张量
            替换 input_args 里的 kvCache/kvCacheRope。
    Output：两种格式都在 super 之后注入「逻辑 shape 不变 / 底层 N× / dim0 N× stride」的张量，
            ND 用 ACL_FORMAT_ND、NZ 用 ACL_FORMAT_FRACTAL_NZ。
    """

    def __init__(self, task_result: TaskResult, backend):
        super().__init__(task_result, backend)

    # 输入张量顺序：... wuk(18), kvCache(19), kvCacheRope(20), ...
    IDX_KV_CACHE_IN = 19
    IDX_KV_CACHE_ROPE_IN = 20
    # 输出顺序：qOut(0), kvCacheOut(1), qRopeOut(2), krCacheOut(3)
    IDX_KV_CACHE_OUT = 1
    IDX_KR_CACHE_OUT = 3

    def init_by_input_data(self, input_data: InputDataset):
        cm = int(input_data.kwargs["cacheMode"])
        is_nd = cm in (0, 1)
        is_nz = cm in (2, 3)
        out_fmt = AclFormat.ACL_FORMAT_FRACTAL_NZ if is_nz else AclFormat.ACL_FORMAT_ND

        # ND：super 之前直接替换 kwargs 为首轴非连续 torch view（父类不会动 ND cache）
        nd_inputs = {}
        if is_nd:
            for name in ("kvCache", "kvCacheRope"):
                t = input_data.kwargs[name]
                view, buf = _mla_kv_cache_dim0_nc_view(t)
                input_data.kwargs[name] = view
                nd_inputs[name] = (view, buf)

        # NZ：先抓原始 ND 数据，super 之后再注入「NZ + 首轴非连续」input
        nz_in_src = {}
        if is_nz:
            for name in ("kvCache", "kvCacheRope"):
                nz_in_src[name] = input_data.kwargs[name]

        input_args, output_packages = super().init_by_input_data(input_data)

        # 持有所有手动构造的 view/buf，防止被回收（device 内存被 acl 张量引用）
        self._nc_out_keepalive = []
        self._nc_in_keepalive = []

        # ATK 默认转换会把 storage_shape 设成逻辑 shape，无法容纳 2 倍 dim0 stride。
        # 使用真实底层 buffer shape 重建描述，保证 aclnnContiguous 的边界校验通过。
        if is_nd:
            for in_idx, name in (
                (self.IDX_KV_CACHE_IN, "kvCache"),
                (self.IDX_KV_CACHE_ROPE_IN, "kvCacheRope"),
            ):
                view, buf = nd_inputs[name]
                acl_struct = nnopbase.create_acl_tensor(
                    view, AclFormat.ACL_FORMAT_ND, tuple(buf.shape)
                )
                self._nc_in_keepalive.append((view, buf, acl_struct))
                input_args[in_idx] = acl_struct

        # NZ input 注入：替换 input_args 里 kvCache/kvCacheRope（父类已转成连续 NZ）
        if is_nz:
            n_in = len(input_args)
            for in_idx, name in (
                (self.IDX_KV_CACHE_IN, "kvCache"),
                (self.IDX_KV_CACHE_ROPE_IN, "kvCacheRope"),
            ):
                view, buf = _mla_kv_cache_dim0_nc_view_nz(nz_in_src[name])
                acl_struct = nnopbase.create_acl_tensor(
                    view, AclFormat.ACL_FORMAT_FRACTAL_NZ, tuple(buf.shape)
                )
                self._nc_in_keepalive.append((view, buf, acl_struct))
                input_args[in_idx] = acl_struct

        # Output 注入（ND/NZ 通用）：output_info_list 里的 shape 即 golden 的逻辑 shape
        # （NZ 已是 transdata_nd2nz 后的 [BLOCK_NUM, C1, 128, 16]）。
        n_out = len(output_packages)
        for out_idx in (self.IDX_KV_CACHE_OUT, self.IDX_KR_CACHE_OUT):
            if out_idx >= n_out:
                print(
                    f"[nc_dim0][WARN] output index {out_idx} >= n_out={n_out}, skip",
                    flush=True,
                )
                continue
            od = self.task_result.output_info_list[out_idx]
            out_dtype = getattr(torch, str(od.dtype).replace("torch.", ""))
            # ND/NZ 都用「连续 2× buffer + 首轴跨步 view」；NZ 仅靠 out_fmt 声明 FRACTAL_NZ，
            # 不做 npu_format_cast（与父类 convert_output_data 的 NZ output 路径一致，
            # format_cast 会改物理 stride 叠加 as_strided 造成 descriptor 越界 → MTE 报错）。
            view, buf = _mla_kv_cache_dim0_nc_empty(od.shape, out_dtype, device="npu")
            acl_struct = nnopbase.create_acl_tensor(view, out_fmt, tuple(buf.shape))
            self._nc_out_keepalive.append((view, buf, acl_struct))
            output_packages[out_idx] = acl_struct
            # input_args 末尾就是 output_packages（按顺序 extend 进去的）
            input_args[len(input_args) - n_out + out_idx] = acl_struct

        return input_args, output_packages

    def after_call(self, output_packages):
        outs = list(super().after_call(output_packages))
        # 对注入的两个 nc cache output，直接 clone 我们持有的 strided device view 重新精确回读：
        # kernel 已把结果写进 buf 的 device 内存（物理行 N*b），view 按 N× stride 取 → view[b]=buf[N*b]，
        # 这绕开 acl_tensor_to_torch 里依赖 data_size 的 memcpy，保证高/低块都正确，且与连续 golden 对齐。
        keepalive = getattr(self, "_nc_out_keepalive", None)
        if keepalive:
            # keepalive 顺序与注入顺序一致：0->IDX_KV_CACHE_OUT, 1->IDX_KR_CACHE_OUT
            order = [self.IDX_KV_CACHE_OUT, self.IDX_KR_CACHE_OUT]
            for k, out_idx in enumerate(order):
                if k < len(keepalive) and out_idx < len(outs):
                    view, buf, _ = keepalive[k]
                    fixed = (
                        view.clone()
                    )  # 在原 device 上按 stride 重新读 buf -> 连续 [192]
                    outs[out_idx] = fixed

        return tuple(outs)


V2_SIGNATURE = """aclnnStatus aclnnMlaPreprocessV2GetWorkspaceSize(
    const aclTensor *input, const aclTensor *gamma0, const aclTensor *beta0,
    const aclTensor *quantScale0, const aclTensor *quantOffset0, const aclTensor *wdqkv,
    const aclTensor *deScale0, const aclTensor *bias0, const aclTensor *gamma1,
    const aclTensor *beta1, const aclTensor *quantScale1, const aclTensor *quantOffset1,
    const aclTensor *wuq, const aclTensor *deScale1, const aclTensor *bias1,
    const aclTensor *gamma2, const aclTensor *cos, const aclTensor *sin,
    const aclTensor *wuk, const aclTensor *kvCache, const aclTensor *kvCacheRope,
    const aclTensor *slotmapping, const aclTensor *ctkvScale, const aclTensor *qNopeScale,
    int64_t wdqDim, int64_t qRopeDim, int64_t kRopeDim, double epsilon,
    int64_t qRotaryCoeff, int64_t kRotaryCoeff, bool transposeWdq,
    bool transposeWuq, bool transposeWuk, int64_t cacheMode, int64_t quantMode,
    bool doRmsNorm, int64_t wdkvSplitCount, bool qDownOutFlag,
    aclTensor *qOut, aclTensor *kvCacheOut, aclTensor *qRopeOut,
    aclTensor *krCacheOut, aclTensor *qDownOut, uint64_t *workspaceSize,
    aclOpExecutor **executor)"""


def _convert_v2_outputs(api, output_packages, fix_noncontiguous_cache=False):
    outputs = list(AclnnBaseApi.after_call(api, output_packages))
    if fix_noncontiguous_cache:
        keepalive = getattr(api, "_nc_out_keepalive", None)
        if keepalive:
            for item_index, output_index in enumerate((1, 3)):
                if item_index < len(keepalive) and output_index < len(outputs):
                    view, _, _ = keepalive[item_index]
                    outputs[output_index] = view.clone()
    return tuple(outputs)


def _dump_outputs(api, backend, outputs):
    """Optionally retain raw tensors for error analysis outside ATK."""
    directory = os.getenv("MLA_V2_DUMP_DIR")
    if directory:
        path = os.path.join(directory, f"{backend}_{api.task_result.case_config.id}.pt")
        torch.save(tuple(t.detach().cpu() for t in outputs), path)


@register("execute_aclnnMlaPreprocessV2_rope")
class FunctionMlaPreprocessV2Api(FunctionMlaPreprocessApi):
    """Extend the local common reference chain with normalized Q-down output."""

    def __call__(self, input_data, with_output=False):
        outputs = super().__call__(input_data, with_output)
        if input_data.kwargs["qDownOutFlag"]:
            beta = self.beta1 if self.wdqkv.dtype == torch.int8 else None
            q_down = rms_norm_cpu(self.q_down_input, self.gamma1, beta).to(
                self.data_type
            )
        else:
            q_down = torch.zeros_like(self.q_down_input)
        _dump_outputs(self, "cpu", (*outputs, q_down))
        return (*outputs, q_down)


class _MlaPreprocessV2Signature:
    def get_cpp_func_signature_type(self):
        return V2_SIGNATURE

    def after_call(self, output_packages):
        outs = _convert_v2_outputs(self, output_packages)
        _dump_outputs(self, "acl", outs)
        return outs


@register("pyaclnn_execute_aclnnMlaPreprocessV2_rope")
class AclnnMlaPreprocessV2Api(_MlaPreprocessV2Signature, aclnnMlaPreprocessApi):
    pass


@register("pyaclnn_execute_aclnnMlaPreprocessV2_rope_Abnormal")
class AclnnMlaPreprocessV2Api(_MlaPreprocessV2Signature, aclnnMlaPreprocessApi):
    def __init__(self, task_result: TaskResult, backend):
        super(AclnnMlaPreprocessV2Api, self).__init__(task_result, backend)
        self.input = None

    def get_format(self, input_data, index=None, name=None):
        # 异常值，不支持的数据格式
        if self.task_result.case_config.id == 2:
            return AclFormat.ACL_FORMAT_FRACTAL_NZ
            # return AclFormat.ACL_FORMAT_NCHW
            # return AclFormat.ACL_FORMAT_NCDHW
        return AclFormat.ACL_FORMAT_ND

    def init_by_input_data(self, input_data: InputDataset):
        # 异常值，不支持的dtype
        if self.task_result.case_config.id == 0:
            input_data.kwargs["input"] = input_data.kwargs["input"].to(torch.float32)
        # 异常用例：不支持的维度
        if self.task_result.case_config.id == 1:
            input_data.kwargs["input"] = input_data.kwargs["input"].unsqueeze(-1)

        input_args, output_packages = super().init_by_input_data(input_data)
        self.input = input_data

        return input_args, output_packages


@register("function_pyaclnn_mla_preprocess_v2_kv_cache_nc_dim0")
class AclnnMlaPreprocessV2KvCacheNcDim0Api(
    _MlaPreprocessV2Signature, aclnnMlaPreprocessKvCacheNcDim0Api
):
    def after_call(self, output_packages):
        return _convert_v2_outputs(self, output_packages, fix_noncontiguous_cache=True)
