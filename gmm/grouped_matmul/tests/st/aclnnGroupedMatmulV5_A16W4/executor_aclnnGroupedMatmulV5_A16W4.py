#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi


def make_groups(experts, rows, group_list_type):
    # Keep the skewed splits reproducible on both ATK backends.
    rng = torch.Generator().manual_seed(42 + experts + 1000 * rows)
    shares = torch.rand(experts, generator=rng)
    counts = (shares / shares.sum() * rows).long()
    remainder = rows - counts.sum().item()
    counts[shares.argsort(descending=True)[:remainder]] += 1
    order = torch.argsort(counts == 0, stable=True)
    if group_list_type == 1:
        return counts[order]
    if group_list_type == 2:
        return torch.stack((order, counts[order]), dim=1)
    raise ValueError("A16W4 regression cases require groupListType 1 or 2")


def pack_int4(weight):
    # Pack eight signed K values per word. Preserve transpose strides for aclnn.
    experts, k, n = weight.shape
    packed = torch.zeros((experts, k // 8, n), dtype=torch.int32, device=weight.device)
    for lane in range(8):
        packed |= (weight[:, lane::8, :] & 15) << (4 * lane)
    return packed.transpose(1, 2).contiguous().to("npu").transpose(1, 2)


@register("function_aclnn_grouped_matmul_V5_a16w4")
class GroupedMatmulA16W4(BaseApi):
    def init_by_input_data(self, input_data):
        args = input_data.kwargs
        if (
            args["biasOptional"][0].numel()
            or args["antiquantOffsetOptional"][0].numel()
        ):
            raise ValueError("MSD cases require empty bias and antiquantOffset")
        weight = args["weight"][0]
        groups = make_groups(
            weight.size(0), args["x"][0].size(0), args["groupListType"]
        )
        if self.device == "pyaclnn":
            args["weight"][0] = pack_int4(weight)
            groups = groups.to("npu")
        args["groupListOptional"] = groups

    def __call__(self, input_data, with_output=False):
        args = input_data.kwargs
        x = args["x"][0]
        weight = args["weight"][0]
        scales = args["antiquantScaleOptional"][0]
        groups = args["groupListOptional"].tolist()
        segments = enumerate(groups) if args["groupListType"] == 1 else groups
        # ATK promotes the inputs to FP32 for the high-precision reference.
        dtype = torch.float64 if scales.dtype == torch.float32 else x.dtype
        outputs = []
        start = 0
        for expert, count in segments:
            if count == 0:
                continue
            end = start + count
            w = weight[expert].to(dtype).reshape(scales.size(1), -1, weight.size(2))
            dequant = (w * scales[expert].to(dtype).unsqueeze(1)).flatten(0, 1)
            outputs.append(torch.matmul(x[start:end].to(dtype), dequant))
            start = end
        return torch.cat(outputs).to(torch.bfloat16)


@register("function_pyaclnn_grouped_matmul_V5_a16w4")
class AclnnGroupedMatmulA16W4(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        self.task_result.output_info_list = [self.task_result.output_info_list]
        args, outputs = super().init_by_input_data(input_data)
        # Omit scale, offset, perTokenScale, activation inputs and auxiliary outputs.
        for index in (3, 4, 7, 9, 10, 11, 18, 19):
            args.insert(index, ctypes.c_void_p())
        return args, outputs

    def after_call(self, output_packages):
        return [self.backend.acl_tensorlist_to_torch(output_packages[0])[0]]
