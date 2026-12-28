#!/usr/bin/python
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

import itertools
import numpy as np
import torch
import torch_npu
from test_lightning_indexer_paramset import ENABLED_PARAMS
import result_compare_method
import lightning_indexer_golden
import lightning_indexer_acl_graph
import pytest

for _, params in enumerate(ENABLED_PARAMS):
    # 将params的所有字段注册为局部变量
    for key, value in params.items():
        locals()[f"param_{key}"] = value
    param_names = [
        "batch_size",
        "q_seq",
        "k_seq",
        "q_t_size",
        "k_t_size",
        "q_head_num",
        "k_head_num",
        "head_dim",
        "block_size",
        "block_num",
        "qk_dtype",
        "weight_dtype",
        "actual_seq_dtype",
        "act_seq_q",
        "act_seq_k",
        "layout_query",
        "layout_key",
        "sparse_count",
        "sparse_mode",
        "query_datarange",
        "key_datarange",
        "weights_datarange",
    ]
    param_values = [
        locals()["param_batch_size"],
        locals()["param_q_seq"],
        locals()["param_k_seq"],
        locals()["param_q_t_size"],
        locals()["param_k_t_size"],
        locals()["param_q_head_num"],
        locals()["param_k_head_num"],
        locals()["param_head_dim"],
        locals()["param_block_size"],
        locals()["param_block_num"],
        locals()["param_qk_dtype"],
        locals()["param_weight_dtype"],
        locals()["param_actual_seq_dtype"],
        locals()["param_act_seq_q"],
        locals()["param_act_seq_k"],
        locals()["param_layout_query"],
        locals()["param_layout_key"],
        locals()["param_sparse_count"],
        locals()["param_sparse_mode"],
        locals()["param_query_datarange"],
        locals()["param_key_datarange"],
        locals()["param_weights_datarange"],
    ]

    # 生成所有的组合，并转换为字典列表
    locals()["param_combinations"] = []
    for combo in itertools.product(*param_values):
        param_dict = dict(zip(param_names, combo))
        locals()["param_combinations"].append(param_dict)

    @pytest.mark.ci
    @pytest.mark.parametrize("param_combinations", locals()["param_combinations"])
    def test_li(param_combinations):  # 初始化参数和tensor
        batch_size = param_combinations["batch_size"]
        q_seq = param_combinations["q_seq"]
        k_seq = param_combinations["k_seq"]
        q_t_size = param_combinations["q_t_size"]
        k_t_size = param_combinations["k_t_size"]
        q_head_num = param_combinations["q_head_num"]
        k_head_num = param_combinations["k_head_num"]
        head_dim = param_combinations["head_dim"]
        block_size = param_combinations["block_size"]
        block_num = param_combinations["block_num"]
        qk_dtype = param_combinations["qk_dtype"]
        weight_dtype = param_combinations["weight_dtype"]
        actual_seq_dtype = param_combinations["actual_seq_dtype"]
        act_seq_q = param_combinations["act_seq_q"]
        act_seq_k = param_combinations["act_seq_k"]
        layout_query = param_combinations["layout_query"]
        layout_key = param_combinations["layout_key"]
        sparse_count = param_combinations["sparse_count"]
        sparse_mode = param_combinations["sparse_mode"]
        query_datarange = param_combinations["query_datarange"]
        key_datarange = param_combinations["key_datarange"]
        weights_datarange = param_combinations["weights_datarange"]
        torch_npu.npu.set_device(0)
        test_data = (
            batch_size,
            q_seq,
            k_seq,
            q_t_size,
            k_t_size,
            q_head_num,
            k_head_num,
            head_dim,
            block_size,
            block_num,
            qk_dtype,
            weight_dtype,
            actual_seq_dtype,
            act_seq_q,
            act_seq_k,
            layout_query,
            layout_key,
            sparse_count,
            sparse_mode,
            query_datarange,
            key_datarange,
            weights_datarange,
            None,
        )

        # 获得cpu结果(真值)和算子结果（测试值）
        cpu_result, npu_result, topk_value, sparse_value = (
            lightning_indexer_golden.li_output_single(test_data)
        )
        # acl_graph
        # cpu_result, npu_result, topk_value = lightning_indexer_acl_graph.li_output_acl_graph(test_data)
        # 结果精度对比
        result, fulfill_percent = result_compare_method.check_result(
            cpu_result, npu_result, topk_value, sparse_value, test_data
        )
        print("result", result)
        print("result", fulfill_percent)
        if result != "Pass":
            pytest.fail("Test case execution failed")


# PA_BSND key 0轴非连续专项用例：不依赖设备与全局开关，强制构造非连续key（950/910B均原生支持）
@pytest.mark.ci
def test_li_pa_key_noncontiguous():
    from test_lightning_indexer_paramset import TEST_PARAMS

    pa_params = TEST_PARAMS["li_default_a2"]
    fields = [
        "batch_size",
        "q_seq",
        "k_seq",
        "q_t_size",
        "k_t_size",
        "q_head_num",
        "k_head_num",
        "head_dim",
        "block_size",
        "block_num",
        "qk_dtype",
        "weight_dtype",
        "actual_seq_dtype",
        "act_seq_q",
        "act_seq_k",
        "layout_query",
        "layout_key",
        "sparse_count",
        "sparse_mode",
        "query_datarange",
        "key_datarange",
        "weights_datarange",
    ]
    test_data = tuple(pa_params[name][0] for name in fields) + (None,)
    torch_npu.npu.set_device(0)
    cpu_result, npu_result, topk_value, sparse_value = (
        lightning_indexer_golden.li_output_single(
            test_data, force_discontiguous_key=True
        )
    )
    result, fulfill_percent = result_compare_method.check_result(
        cpu_result, npu_result, topk_value, sparse_value, test_data
    )
    print("result", result)
    print("result", fulfill_percent)
    if result != "Pass":
        pytest.fail("Test case execution failed")


# issue #10475 看护：TND 整批无有效 K（act_seq_k 全 0）时 usedCoreNum==0 走 ProcessInvalid，
# 修复前清理量算成 0、输出保留缓冲区旧值。本用例直接断言 NPU 输出全域 -1（不走 topk 宽松
# 比对）：先跑一轮同形状有效 K 使缓存块写入非 -1 索引，随后复跑全空 K，断言必须被完整清理。
@pytest.mark.ci
def test_li_tnd_empty_block_guard():
    from test_lightning_indexer_paramset import TEST_PARAMS

    guard_fields = [
        "batch_size",
        "q_seq",
        "k_seq",
        "q_t_size",
        "k_t_size",
        "q_head_num",
        "k_head_num",
        "head_dim",
        "block_size",
        "block_num",
        "qk_dtype",
        "weight_dtype",
        "actual_seq_dtype",
        "act_seq_q",
        "act_seq_k",
        "layout_query",
        "layout_key",
        "sparse_count",
        "sparse_mode",
        "query_datarange",
        "key_datarange",
        "weights_datarange",
    ]

    def make_test_data(act_seq_k):
        guard_params = dict(TEST_PARAMS["li_tnd_empty_block"])
        guard_params["act_seq_k"] = [act_seq_k]
        return tuple(guard_params[name][0] for name in guard_fields) + (None,)

    torch_npu.npu.set_device(0)
    # 第一轮：同形状有效 K，输出索引非负，同时向缓存块写入非 -1 数据
    _, npu_warm, _, _ = lightning_indexer_golden.li_output_single(
        make_test_data([128, 128])
    )
    warm = npu_warm.cpu().numpy()
    assert warm.size > 0 and not np.all(warm == -1), "warm 轮应产出有效索引"
    # 第二轮：同形状整批无有效 K，输出必须全域 -1（复用同尺寸缓存块，残留可观测）
    _, npu_empty, _, _ = lightning_indexer_golden.li_output_single(
        make_test_data([0, 0])
    )
    empty = npu_empty.cpu().numpy()
    assert np.all(empty == -1), (
        "TND 整批无有效 K 时无效索引未填 -1（issue #10475）："
        f"非 -1 元素 {np.count_nonzero(empty != -1)}/{empty.size}"
    )
