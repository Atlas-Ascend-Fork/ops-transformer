# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""aclnnLightningIndexerKLLoss ATK executor.

One executor, two branches on the node device (JSON api_type, same layout as
executor_aclnnQuantFlashMla):

  backend: cpu
      CPU formula. ATK runs it twice for cv_fused_double_benchmark: once in
      fp32 (golden) and once in fp16/bf16 (benchmark). All intermediate math is
      fp32 (fp64 only when the input is fp64); the scalar is cast back to the
      input dtype at the end, matching the kernel's output dtype rule.

  backend: npu
      The operator is exposed through the torch extension as
      ``cann_ops_transformer.ops.lightning_indexer_kl_loss``, which internally
      drives aclnnLightningIndexerKLLoss. It inherits BaseApi, so the device
      node uses backend ``npu``.

Formula (docs/aclnnLightningIndexerKLLoss.md):

    P        = y / (sum(y, dim=-1, keepdim=True) + eps)
    log_P    = log(clamp_min(P, eps))
    log_Y    = log(Y + eps)
    weight   = y  (weightType == 'logits') or P (weightType == 'probs')
    loss     = sum(weight * (log_P - log_Y))          # shape (1,)

Run:

    atk task -n <nodes_single_card.yaml> \\
        -c <atk_aclnnLightningIndexerKLLoss.json> \\
        -p <executor_aclnnLightningIndexerKLLoss.py> -s 0 -e 200 -mt 1
"""

import importlib
import sys
from pathlib import Path

import torch

# ATK 内部用 torch.load(weights_only=True) 加载本地数据集，会拒绝 numpy 对象。
# 本地生成的数据集可信，强制 weights_only=False 以避免逐个 allowlist numpy 类型。
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load

# torch 接口所在包：通用构建为 cann_ops_transformer，自定构建为
# cann_ops_transformer_custom（见 torch_extension/setup.py PACKAGE_NAME）。
# 只有把执行器放回 <repo>/attention/<op>/tests/st/<case>/ 时源码树回退才可用；
# 单独拷到任意目录运行时不参与（解析失败返回 None）。
_OP_PACKAGES = ("cann_ops_transformer", "cann_ops_transformer_custom")


def _source_torch_extension():
    try:
        candidate = Path(__file__).resolve().parents[5] / "torch_extension"
    except IndexError:
        return None
    return candidate if candidate.is_dir() else None


from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

_INPUT_ORDER = ("targetScore", "indexProbs", "eps", "weightType")


def _get_input(input_data: InputDataset, name: str):
    """按用例配置的输入顺序取参，兼容 kwargs 与 args 两种传参方式。"""
    kwargs = input_data.kwargs or {}
    if name in kwargs:
        return kwargs[name]
    args = input_data.args or []
    index = _INPUT_ORDER.index(name)
    if index < len(args):
        return args[index]
    raise KeyError("missing case input: %s" % name)


def _kl_loss_cpu(
    target_score: torch.Tensor, index_probs: torch.Tensor, eps: float, weight_type: str
) -> torch.Tensor:
    """CPU 标杆：按文档公式逐项计算，累加保持 fp32（fp64 输入才用 fp64）。"""
    orig_dtype = target_score.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    y = target_score.to(compute_dtype)
    Y = index_probs.to(compute_dtype)
    reduce_target = torch.sum(y, dim=-1, keepdim=True)
    P = y / (reduce_target + eps)
    log_P = torch.log(torch.clamp_min(P, eps))
    log_Y = torch.log(Y + eps)
    log_ratio = log_P - log_Y
    if weight_type == "logits":
        weight = y
    elif weight_type == "probs":
        weight = P
    else:
        raise ValueError("weight_type must be 'logits' or 'probs'")
    result = weight * log_ratio
    loss = torch.sum(result)
    # 算子输出 shape 为 (1,)，标杆保持同一 shape 便于逐元素比较。
    return loss.reshape(1).to(orig_dtype)


_op_func = None


def _import_torch_op():
    """取 torch 接口 lightning_indexer_kl_loss：先装好的包，再源码树回退。"""
    errors = []
    for attempt in (0, 1):
        if attempt == 1:
            # 源码树下的包没有 ops/<cat>/<op> 目录，找不到就补齐路径并清掉缓存重试。
            source_dir = _source_torch_extension()
            if source_dir is None:
                break
            if str(source_dir) not in sys.path:
                sys.path.insert(0, str(source_dir))
            importlib.invalidate_caches()
            for name in list(sys.modules):
                if name.split(".")[0] in _OP_PACKAGES:
                    del sys.modules[name]
        for package in _OP_PACKAGES:
            try:
                module = importlib.import_module(package + ".ops")
                func = getattr(module, "lightning_indexer_kl_loss")
            except (ImportError, AttributeError) as exc:
                errors.append("%s: %s" % (package, exc))
                continue
            return func
    raise ImportError(
        "lightning_indexer_kl_loss 不可导入，请先构建/安装 torch_extension 包: "
        + "; ".join(errors)
    )


def _kl_loss_npu(
    target_score: torch.Tensor, index_probs: torch.Tensor, eps: float, weight_type: str
) -> torch.Tensor:
    """NPU 侧：调用 torch 接口 lightning_indexer_kl_loss（内部走 aclnn）。"""
    global _op_func
    if _op_func is None:
        _op_func = _import_torch_op()
    return _op_func(target_score, index_probs, eps, weight_type)


@register("execute_aclnnLightningIndexerKLLoss")
class LightningIndexerKLLossApi(BaseApi):
    """按节点设备分流，对应 JSON 的 api_type。

    backend: cpu 节点 -> CPU 标杆公式；backend: npu 节点 -> torch 接口
    cann_ops_transformer.ops.lightning_indexer_kl_loss（内部调
    aclnnLightningIndexerKLLoss）。`backend: npu` 只会取 api_type，因此两侧
    必须由同一个类按 device 分流，与 executor_aclnnQuantFlashMla 一致。
    """

    def init_by_input_data(self, input_data: InputDataset):
        if "cpu" in str(self.device):
            return
        # tensor 上 NPU（kwargs 与 args 两种传参方式都覆盖）
        for k, v in list((input_data.kwargs or {}).items()):
            if isinstance(v, torch.Tensor) and not v.is_npu:
                input_data.kwargs[k] = v.npu()
        for i, v in enumerate(input_data.args or []):
            if isinstance(v, torch.Tensor) and not v.is_npu:
                input_data.args[i] = v.npu()
        # 记录输出 dtype（标量输出，dtype 跟随 targetScore）
        if self.task_result.output_info_list:
            ts_dtype = _get_input(input_data, "targetScore").dtype
            self.task_result.output_info_list[0].dtype = str(ts_dtype)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        target_score = _get_input(input_data, "targetScore")
        index_probs = _get_input(input_data, "indexProbs")
        eps = _get_input(input_data, "eps")
        weight_type = _get_input(input_data, "weightType")
        is_cpu = "cpu" in str(self.device)
        if is_cpu:
            loss = _kl_loss_cpu(target_score, index_probs, eps, weight_type)
        else:
            loss = _kl_loss_npu(target_score, index_probs, eps, weight_type)
        # 每例一行，确认命中的分支/接口与标量量级，便于定位两端不一致。
        print(
            "[lightning_indexer_kl_loss] branch=%s device=%s shape=%s dtype=%s "
            "eps=%r weight_type=%s loss=%r"
            % (
                "cpu" if is_cpu else "npu",
                self.device,
                tuple(target_score.shape),
                target_score.dtype,
                eps,
                weight_type,
                float(loss.reshape(-1)[0]),
            ),
            flush=True,
        )
        return loss
