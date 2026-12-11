#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""moe_gating_top_k 逐bit防回退用例专用的TestSpec。

compare钩子按api注册并对该api的全部用例生效, 且不支持返回None回落, 所以主golden(同目录的
golden.py)不注册钩子, 普通用例走TTK标准比对与三方对比; 逐bit判定所需的钩子、设备侧eager参考
和golden的bitwise_ref分支全部放在本文件。逐bit用例单独放在
tests/st/arch35/test_torch_npu_moe_gating_top_k_bitwise_arch35.csv, 运行时用 --plugin 显式指向本文件:

    python3 -m ttk e2e \
      -i moe/moe_gating_top_k/tests/st/arch35/test_torch_npu_moe_gating_top_k_bitwise_arch35.csv \
      --plugin moe/moe_gating_top_k/tests/assets/golden_bitwise.py

本文件与主golden注册同一个api, 按目录扫描插件(如 --plugin moe/moe_gating_top_k/tests/assets)时
两个文件都会被加载, 同一api以后加载的为准: 运行逐bit表须显式指定本文件。

逐bit用例依赖设备侧eager参考, 只适用于普通精度比对, 不适用于XPU三方对比。
"""

import importlib.util
import pathlib

import numpy
import torch

_MODULE_SPEC = importlib.util.spec_from_file_location(
    "moe_gating_top_k_golden", pathlib.Path(__file__).with_name("golden.py")
)
_GOLDEN = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(_GOLDEN)


def _eager_device_ref(
    x,
    k,
    bias,
    input_ids,
    tid2eid,
    k_group,
    group_count,
    group_select_mode,
    renorm,
    norm_type,
    out_flag,
    routed_scaling_factor,
    eps,
):
    """设备侧eager小算子独立参考(逐bit对抗用例专用)。

    在NPU上以torch小算子组合计算参考结果, 与eager侧同口径(torch.sigmoid→aclnnSigmoid,
    sum→aclnnSum, 除法→aclnnDiv), 用于renorm除法档位(DivAlgo)回归的逐bit判定:
    PRECISION_0ULP档与该参考逐bit一致, INTRINSIC(vdiv)档在随机/对抗输入上有9%~25%的
    1ULP级失配。由E2eMoeGatingTopKBitwiseTestSpec.golden的bitwise_ref分支与_bitwise_compare
    钩子消费(TTK把非签名CSV属性经extra_attrs注入golden的**kwargs, 把attributes经
    compare_context注入compare钩子)。"""
    import torch_npu  # noqa: F401  使torch.sigmoid/sum/div分发到aclnn小算子

    ori_dtype = x.dtype
    xd = x.detach().to(torch.float32).npu()
    biasd = bias.detach().to(torch.float32).npu() if bias is not None else None
    idsd = input_ids.detach().to(torch.int64).npu() if input_ids is not None else None
    tabled = tid2eid.detach().to(torch.int64).npu() if tid2eid is not None else None

    if norm_type == 0:
        normalized = torch.softmax(xd, dim=-1)
    elif norm_type in (1, 3):
        normalized = torch.sigmoid(xd)
    elif norm_type == 2:
        normalized = torch.sqrt(torch.nn.functional.softplus(xd))
    else:
        raise ValueError(f"unsupported norm_type: {norm_type}")
    ranking = normalized + biasd if biasd is not None else normalized
    if idsd is not None and tabled is not None:
        _GOLDEN._check_hash_indices(input_ids, tid2eid, normalized.shape[-1])
        indices = tabled[idsd]
    else:
        if group_count > 1:
            grouped = ranking.reshape(ranking.shape[0], int(group_count), -1)
            if group_select_mode == 0:
                group_scores = torch.amax(grouped, dim=-1)
            else:
                group_scores = torch.topk(grouped, 2, dim=-1).values.sum(dim=-1)
            selected_groups = torch.argsort(
                group_scores, dim=-1, descending=True, stable=True
            )[:, : int(k_group)]
            mask = torch.ones(
                (grouped.shape[0], int(group_count)), dtype=torch.bool, device=xd.device
            )
            mask.scatter_(1, selected_groups, False)
            ranking = torch.where(mask.unsqueeze(-1), -torch.inf, grouped).reshape(
                ranking.shape[0], -1
            )
        indices = torch.argsort(ranking, dim=-1, descending=True, stable=True)[
            :, : int(k)
        ]
    y = torch.gather(normalized, 1, indices)
    if _GOLDEN._should_renormalize(norm_type, renorm):
        y = y / (y.sum(dim=-1, keepdim=True) + eps)
    y = y * routed_scaling_factor
    out = normalized.to(torch.float32).cpu() if out_flag else None
    return [y.to(ori_dtype).cpu(), indices.to(torch.int32).cpu(), out]


def _bitwise_compare(*arrays, compare_context=None, **kwargs):
    """TTK custom compare钩子(E2eMoeGatingTopKBitwiseTestSpec.compare): bitwise_ref用例逐bit判定。

    判定语义: renorm除法档位回退为INTRINSIC(vdiv)时, y与设备侧eager小算子参考
    (golden的bitwise_ref分支经_eager_device_ref产出)有9%~25%元素相差1ULP, 本钩子
    FAIL; PRECISION_0ULP档逐bit一致, PASS。y(下标0)按行降序排序后比对以消除topk
    顺序敏感; expertIdx(下标1)跳过(选取顺序属实现自由度); normOut(下标2)按位置
    逐bit。ulp_tol属性可放宽容差(分母累加顺序残余场景)。

    本钩子只服务于逐bit用例表(tests/st/arch35/test_torch_npu_moe_gating_top_k_bitwise_arch35.csv),
    由本文件的E2eMoeGatingTopKBitwiseTestSpec注册; 主golden不注册compare钩子: TTK的compare钩子
    按api注册并对该api的全部用例生效, 且不支持返回None回落, 注册在主golden上会使普通
    用例失去TTK标准比对与三方对比。
    """
    attrs = (
        dict(getattr(compare_context, "attributes", None) or {})
        if compare_context is not None
        else {}
    )
    if not int(attrs.get("bitwise_ref", 0) or 0):
        raise ValueError(
            "bitwise compare hook requires bitwise_ref=1; run non-bitwise cases with tests/assets/golden.py"
        )
    half = len(arrays) // 2
    ulp_tol = int(attrs.get("ulp_tol", 0) or 0)
    items = []
    for idx in range(half):
        actual, gold = arrays[idx], arrays[idx + half]
        if idx == 1 or actual is None or gold is None:
            items.append({"pass": True, "precision": "bitwise_skip"})
            continue
        a = numpy.ascontiguousarray(actual)
        g = numpy.ascontiguousarray(gold)
        if a.shape != g.shape or a.dtype != g.dtype:
            items.append(
                {
                    "pass": False,
                    "precision": "bitwise",
                    "error_info": f"shape/dtype mismatch: {a.shape}/{a.dtype} vs {g.shape}/{g.dtype}",
                }
            )
            continue
        if idx == 0 and a.ndim == 2:
            a = numpy.ascontiguousarray(numpy.sort(a, axis=1)[:, ::-1])
            g = numpy.ascontiguousarray(numpy.sort(g, axis=1)[:, ::-1])
        uint_dtype = numpy.dtype(f"u{a.dtype.itemsize}")
        ab = a.view(uint_dtype)
        gb = g.view(uint_dtype)
        if ulp_tol > 0:
            bad_mask = (
                numpy.abs(ab.astype(numpy.int64) - gb.astype(numpy.int64)) > ulp_tol
            )
        else:
            bad_mask = ab != gb
        bad = int(bad_mask.sum())
        item = {
            "pass": bad == 0,
            "precision": "bitwise" if bad == 0 else f"bitwise_fail({bad})",
        }
        if bad:
            item["error_info"] = (
                f"{bad}/{ab.size} elements differ from eager device reference "
                f"(ulp_tol={ulp_tol}); renorm division mode likely reverted to INTRINSIC(vdiv)"
            )
            item["diff_indices"] = [
                list(map(int, p)) for p in numpy.argwhere(bad_mask)[:8]
            ]
        items.append(item)
    return items


class E2eMoeGatingTopKBitwiseTestSpec(_GOLDEN.E2eMoeGatingTopKTestSpec):
    """主golden的逐bit扩展: golden对bitwise_ref用例给出设备侧eager参考, compare逐bit判定。"""

    @staticmethod
    def golden(
        x,
        k,
        bias=None,
        input_ids=None,
        tid2eid=None,
        k_group=1,
        group_count=1,
        group_select_mode=0,
        renorm=0,
        norm_type=0,
        out_flag=False,
        routed_scaling_factor=1.0,
        eps=1e-20,
        **kwargs,
    ):
        bitwise_ref = int(kwargs.pop("bitwise_ref", 0) or 0)
        if bitwise_ref:
            return _eager_device_ref(
                x,
                k,
                bias,
                input_ids,
                tid2eid,
                k_group,
                group_count,
                group_select_mode,
                renorm,
                norm_type,
                out_flag,
                routed_scaling_factor,
                eps,
            )
        return _GOLDEN.E2eMoeGatingTopKTestSpec.golden(
            x,
            k,
            bias=bias,
            input_ids=input_ids,
            tid2eid=tid2eid,
            k_group=k_group,
            group_count=group_count,
            group_select_mode=group_select_mode,
            renorm=renorm,
            norm_type=norm_type,
            out_flag=out_flag,
            routed_scaling_factor=routed_scaling_factor,
            eps=eps,
            **kwargs,
        )

    compare = staticmethod(_bitwise_compare)


__spec__ = {"torch_npu.npu_moe_gating_top_k": "E2eMoeGatingTopKBitwiseTestSpec"}
