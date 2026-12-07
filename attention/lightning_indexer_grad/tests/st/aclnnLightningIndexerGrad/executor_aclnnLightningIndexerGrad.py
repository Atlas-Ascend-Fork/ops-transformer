#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
# LightningIndexerGrad ATK ST 用例

`aclnnLightningIndexerGrad/` 包含 16 条门槛用例和配套执行器。
参考既有 DenseLightningIndexerGradKLLoss / LightningIndexerV3 ST 资产组织方式；
其实际 ACLNN 接口为 `aclnnLightningIndexerGrad`。

## 覆盖范围

- FP16、BF16；BSND、TND 布局；单 Batch 和多 Batch。
- sparseMode=0（全 K 消费）与 sparseMode=3（rightDownCausal 因果窗口，
  realTopk=min(topK, S2-S1+s1+1) 仅消费每行前 realTopk 列），含窗口>topK 裁剪档。
- headNum 8/16/32/64（groupNum 上限 64），topK 1~2048（含 2048 上限），D=128 固定。
- 单 token 最小规模、非对齐长度、q==k 因果、q<k、跨 128/256 长度边界。
- deterministic=false/true。

这些用例为门槛回归规模（总执行时间目标不超过 3 分钟），张量取值范围与
`single_bm/high_performance` 比较标准沿用参考资产约定，不作为长序列性能用例的替代。

## 输入与参考计算

BSND 的 sparseIndices 由 ATK 按 `range_values=[0, S2-1]` 生成合法随机索引
（允许重复，scatter-add 累加语义对重复索引天然成立）；TND 的索引必须落在
所属 batch 的 `[0, kLen)` 内（kernel 以 prefixSumS2+index 寻址），ATK 随机
数据无法保证，故执行器在 prepare 侧按确定性规则重建（首个 batch 偏大、
逐批 kLen≥qLen 的前缀和序列长度数组一并确定性重建，ATK 随机数据仅作 shape
载体，算子/标杆两侧一致）。重建规则：每行前 realTopk 列取可见窗口内唯一
有序采样（模拟正向 top-k 输出，同时覆盖 gather 双预取分支），其余列填合法
但被 kernel 忽略的值；重建种子仅由 shape 派生，两侧节点一致。BSND 的序列
数组在 ACLNN 调用时传类型匹配的空指针（json 中以 0 元素占位）。

CPU 参考按接口文档公式计算：S=relu(Q·Gather(K,Indices))（FP32）；Y=Dy·Weights
按输入 dtype 量化；ReluGrad(Y,S)=Y·(S>0)；dW=Reduce(S·dy)（FP32 归约后量化）；
dQ/dK 以量化后的 ReluGrad 与 FP32 累加完成，dK 在 FP32 累加器上 scatter-add、
最终整体量化，与内核 FP32 workspace 汇聚后统一 cast 的行为一致。三个输出均
参与精度比较，不能仅检查运行成功。

## 运行

加载 CANN 和 ATK 环境，节点配置包含 `pyaclnn` accuracy 节点和 CPU accuracy
标杆节点，为前者指定空闲 NPU。使用独立结果目录运行：

```bash
atk task -n /path/to/nodes.yaml \
    -c /path/to/lightning_indexer_grad/tests/st/aclnnLightningIndexerGrad/atk_aclnnLightningIndexerGrad.json \
    -p /path/to/lightning_indexer_grad/tests/st/aclnnLightningIndexerGrad/executor_aclnnLightningIndexerGrad.py \
    -sp -tk accuracy -s 0 -e 16 -l info
```

测试自定义算子包时需加载对应包的环境。检查逐例执行结果、三个输出的精度
详情和最终通过数量；命令正常结束不代表精度通过。
"""

import ctypes

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor

SIGNATURE = (
    "aclnnStatus aclnnLightningIndexerGradGetWorkspaceSize("
    "const aclTensor *query, const aclTensor *key, const aclTensor *dy, "
    "const aclTensor *sparseIndices, const aclTensor *weights, "
    "const aclTensor *actualSeqQLenOptional, const aclTensor *actualSeqKvLenOptional, "
    "int64_t headNum, char *layout, int64_t sparseMode, int64_t preTokens, int64_t nextTokens, "
    "bool deterministic, const aclTensor *dqOut, const aclTensor *dkOut, const aclTensor *dweightsOut, "
    "uint64_t *workspaceSize, aclOpExecutor **executor)"
)


def split_counts(total, parts):
    """Split total into `parts` positive ints; first batch takes the larger share."""
    if parts <= 1:
        return [total]
    first = max(1, min(total - (parts - 1), int(total * 0.6)))
    rest = total - first
    per = max(1, rest // (parts - 1))
    counts = [first] + [per] * (parts - 1)
    counts[-1] += rest - per * (parts - 1)
    return counts


def batch_plans(args):
    """Per-batch plan: prefix offsets and actual lengths.

    BSND uses full S1/S2 for every batch. TND rebuilds deterministic prefix
    sums (first batch larger, kLen>=qLen per batch) and rewrites the seq-len
    tensors in place so the DUT and the reference observe identical values.
    """
    layout = args["layout"]
    if layout == "BSND":
        s1_len, s2_len = args["query"].shape[1], args["key"].shape[1]
        return [
            {"q_pre": b * s1_len, "k_pre": b * s2_len, "aq": s1_len, "ak": s2_len}
            for b in range(args["query"].shape[0])
        ]
    t1, t2 = args["query"].shape[0], args["key"].shape[0]
    batch = args["actualSeqQLenOptional"].shape[0]
    q_parts = split_counts(t1, batch)
    k_parts = split_counts(t2, batch)
    k_parts = [max(kp, qp) for kp, qp in zip(k_parts, q_parts)]
    diff = t2 - sum(k_parts)
    k_parts[-1] += diff
    plans, q_pre, k_pre = [], 0, 0
    for qp, kp in zip(q_parts, k_parts):
        plans.append({"q_pre": q_pre, "k_pre": k_pre, "aq": qp, "ak": kp})
        q_pre += qp
        k_pre += kp
    lens_q = args["actualSeqQLenOptional"]
    lens_k = args["actualSeqKvLenOptional"]
    lens_q.copy_(
        torch.tensor(
            [p["q_pre"] + p["aq"] for p in plans],
            dtype=torch.int32,
            device=lens_q.device,
        )
    )
    lens_k.copy_(
        torch.tensor(
            [p["k_pre"] + p["ak"] for p in plans],
            dtype=torch.int32,
            device=lens_k.device,
        )
    )
    return plans


def real_topk(sparse_mode, aq, ak, s1, top_k):
    """Visible top-k columns per row; right-down causal window for sparseMode=3."""
    if sparse_mode == 0:
        return top_k
    window = ak - aq + s1 + 1
    if window <= 0:
        return 0
    return min(window, top_k)


def rebuild_tnd_indices(args, plans):
    """Regenerate TND sparseIndices deterministically, batch-local valid.

    The kernel addresses keys as prefixSumS2 + index, so TND indices must stay
    inside the owning batch ([0, ak)); ATK random data cannot guarantee that.
    The first realTopk columns mimic a forward top-k (unique, sorted, sampled
    from the visible window); remaining columns are valid but ignored by the
    kernel. Seeded by shapes only so the DUT and reference nodes agree.
    """
    idx = args["sparseIndices"]
    top_k = idx.shape[-1]
    sparse_mode = int(args["sparseMode"])
    seed = (args["query"].shape[0] * 1000003 + args["key"].shape[0] * 1009 + top_k) % (
        2**31
    )
    generator = torch.Generator().manual_seed(seed)
    for plan in plans:
        for s1 in range(plan["aq"]):
            rt = real_topk(sparse_mode, plan["aq"], plan["ak"], s1, top_k)
            row = idx[plan["q_pre"] + s1]
            if rt > 0:
                sample_len = (
                    min(plan["ak"], plan["ak"] - plan["aq"] + s1 + 1)
                    if sparse_mode == 3
                    else plan["ak"]
                )
                picked = torch.randperm(sample_len, generator=generator)[:rt]
                row[:rt] = picked.sort().values.to(torch.int32)
            row[rt:] = torch.arange(rt, top_k, dtype=torch.int32) % plan["ak"]


def prepare_inputs(args):
    """Rebuild derived inputs in place; return the per-batch plan.

    Only existing kwargs tensor entries are mutated (seq-len tensors for TND);
    no new kwargs keys are introduced, because ATK converts every kwargs entry
    as an operator input on the pyaclnn path.
    """
    # Zero-element placeholders in the corpus mean absent optional seq-len tensors.
    for name in ("actualSeqQLenOptional", "actualSeqKvLenOptional"):
        if args[name] is not None and args[name].numel() == 0:
            args[name] = None
    plans = batch_plans(args)
    if args["layout"] == "TND":
        rebuild_tnd_indices(args, plans)
    return plans


def golden(args, plans):
    layout = args["layout"]
    sparse_mode = int(args["sparseMode"])
    top_k = args["dy"].shape[-1]
    dtype = args["query"].dtype
    if layout == "BSND":
        q_all, k_all = args["query"].float(), args["key"].float()
        dy_all, w_all = args["dy"].float(), args["weights"].float()
        idx_all = args["sparseIndices"]
        dq = torch.zeros_like(args["query"])
        dk = torch.zeros_like(args["key"])
        dw = torch.zeros_like(args["weights"])
        for b_idx, plan in enumerate(plans):
            kb = k_all[b_idx, :, 0]
            dk_acc = torch.zeros_like(kb)
            for s1 in range(plan["aq"]):
                rt = real_topk(sparse_mode, plan["aq"], plan["ak"], s1, top_k)
                if rt == 0:
                    continue
                idx_row = idx_all[b_idx, s1, :rt].long()
                gk = kb[idx_row]
                q_row = q_all[b_idx, s1]
                dy_row = dy_all[b_idx, s1, :rt]
                w_row = w_all[b_idx, s1]
                # S = relu(Q @ Gather(K)^T), fp32; Y quantized to the input dtype.
                s = (q_row @ gk.T).relu_()
                y = (dy_row[None, :] * w_row[:, None]).to(dtype)
                r = y * (s > 0)
                dw[b_idx, s1] = (s * dy_row[None, :]).sum(dim=-1).to(dtype)
                dq[b_idx, s1] = (r.float() @ gk).to(dtype)
                dk_acc.index_add_(0, idx_row, r.float().T @ q_row)
            dk[b_idx, :, 0] = dk_acc.to(dtype)
        return dq, dk, dw
    q_all, k_all = args["query"].float(), args["key"][:, 0].float()
    dy_all, w_all = args["dy"].float(), args["weights"].float()
    idx_all = args["sparseIndices"]
    dq = torch.zeros_like(args["query"])
    dk = torch.zeros_like(args["key"])
    dw = torch.zeros_like(args["weights"])
    dk_acc = torch.zeros_like(k_all)
    for plan in plans:
        kb = k_all[plan["k_pre"] : plan["k_pre"] + plan["ak"]]
        for s1 in range(plan["aq"]):
            t_row = plan["q_pre"] + s1
            rt = real_topk(sparse_mode, plan["aq"], plan["ak"], s1, top_k)
            if rt == 0:
                continue
            idx_row = idx_all[t_row, :rt].long()
            gk = kb[idx_row]
            q_row = q_all[t_row]
            dy_row = dy_all[t_row, :rt]
            w_row = w_all[t_row]
            s = (q_row @ gk.T).relu_()
            y = (dy_row[None, :] * w_row[:, None]).to(dtype)
            r = y * (s > 0)
            dw[t_row] = (s * dy_row[None, :]).sum(dim=-1).to(dtype)
            dq[t_row] = (r.float() @ gk).to(dtype)
            dk_acc.index_add_(0, plan["k_pre"] + idx_row, r.float().T @ q_row)
    dk[:, 0] = dk_acc.to(dtype)
    return dq, dk, dw


@register("lightning_indexer_grad_st")
class LightningIndexerGradApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        self.plans = prepare_inputs(input_data.kwargs)

    def __call__(self, input_data: InputDataset, with_output=False):
        return golden(input_data.kwargs, self.plans)

    def get_cpp_func_signature_type(self):
        return SIGNATURE


@register("lightning_indexer_grad_st_npu")
class LightningIndexerGradAclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        prepare_inputs(input_data.kwargs)
        input_args, output_packages = super().init_by_input_data(input_data)
        if input_data.kwargs["layout"] == "BSND":
            for index in (5, 6):
                input_args[index] = ctypes.POINTER(AclTensor)()
        return input_args, output_packages

    def get_cpp_func_signature_type(self):
        return SIGNATURE
