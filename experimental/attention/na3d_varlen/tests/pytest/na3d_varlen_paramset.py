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

"""Na3dVarlen 测试用例集。

分两档：

  tier="ci"   —— 结构等价、规模缩小（每例 ≤ 2.6k token），覆盖
                 {3 个 stage 的 heads×dim} × {单发, 打包} × {k_eff 退化} × {bf16, fp16}。
                 这些形状走与生产相同的 kernel 路径（同窗口、同 stage 通道配置），
                 但 CPU golden 只需秒级，用于日常回归。

  tier="full" —— 从真实视频推理形状里挑出的生产形规模形状，
                 与上库的 fixtures 对齐。CPU golden 分钟级，用于提交前/发版前的
                 完整验收（NA3D_VARLEN_FULL=1）。

  tier="manual" —— 生产形状，但 CPU golden 需要小时级，不进自动回归；
                 设 NA3D_VARLEN_MANUAL=1 才执行。该形状已用存储 golden 单独验证过。

stage 与通道配置的对应（生产固定）：s0 → 4×64，s1 → 8×128，s2 → 16×128。
"""

TEST_PARAMS = {
    # ===================== ci 档：结构覆盖 =====================
    # stage0 单发：kernel ≤ grid，走 union-window 融合路径
    "s0_clip_small": dict(
        sample_shapes=((5, 16, 32),),
        kernel=(5, 9, 9),
        causal=(True, False, False),
        scale=0.125,
        dtype="bfloat16",
        seed=20260901,
        tier="ci",
    ),
    # stage0 anchor：时间轴 grid_t=2 < kernel_t=4，k_eff 退化到整轴
    "s0_anchor_kdegen": dict(
        sample_shapes=((2, 16, 32),),
        kernel=(4, 9, 9),
        causal=(True, False, False),
        scale=0.125,
        dtype="bfloat16",
        seed=20260901,
        tier="ci",
    ),
    # stage1：小 kernel_t + dim=128
    "s1_clip_small": dict(
        sample_shapes=((10, 16, 16),),
        kernel=(2, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="ci",
    ),
    # stage2 单发
    "s2_clip_small": dict(
        sample_shapes=((5, 16, 16),),
        kernel=(5, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="ci",
    ),
    # stage2 打包：clip + anchor 混合，样本数 3
    "s2_pack_n3": dict(
        sample_shapes=((5, 8, 8), (1, 8, 8), (5, 8, 8)),
        kernel=(5, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="ci",
    ),
    # stage2 fp16：dtype 覆盖（生产为 bf16，fp16 需单独验证）
    "s2_fp16_small": dict(
        sample_shapes=((1, 16, 16),),
        kernel=(1, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="float16",
        seed=20260901,
        tier="ci",
    ),
    # ===================== full 档：生产形状 =====================
    # stage2 生产下限：最小 token 数
    "s2_I_image_small": dict(
        sample_shapes=((1, 30, 30),),
        kernel=(1, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage2 打包下限：n=2，纯图像
    "s2_PK_n2_image-only": dict(
        sample_shapes=((1, 44, 60), (1, 44, 60)),
        kernel=(1, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage1 生产单发
    "s1_I_image_small": dict(
        sample_shapes=((2, 60, 60),),
        kernel=(2, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage2 单发视频 clip
    "s2_V_video_single": dict(
        sample_shapes=((5, 100, 44),),
        kernel=(5, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage1 打包中档：n=6，纯图像
    "s1_PK_n6_image-only": dict(
        sample_shapes=(
            (2, 88, 160),
            (2, 120, 88),
            (2, 220, 88),
            (2, 120, 88),
            (2, 168, 88),
            (2, 88, 120),
        ),
        kernel=(2, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage0 单发图像（小图验证档）
    "s0_I_image_small": dict(
        sample_shapes=((4, 120, 120),),
        kernel=(4, 9, 9),
        causal=(True, False, False),
        scale=0.125,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage1 单发视频 clip
    "s1_V_video_pack": dict(
        sample_shapes=((10, 88, 216),),
        kernel=(5, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage0 anchor：时间轴退化 + 生产规模
    "s0_V_video_anchor": dict(
        sample_shapes=((4, 176, 320),),
        kernel=(4, 9, 9),
        causal=(True, False, False),
        scale=0.125,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
    # stage0 单发视频 clip：全集合上边界（token 数最大）
    #
    # 标 manual：这例的 CPU golden 约需 1 小时以上（测试基础设施的限制，与算子无关），
    # 不进自动回归。该形状已用存储 golden 单独验证过：
    #   matched_ratio 1.000000、max_abs 0.00781、rel_rms 2.630e-03。
    "s0_V_video_xlarge": dict(
        sample_shapes=((20, 176, 320),),
        kernel=(5, 9, 9),
        causal=(True, False, False),
        scale=0.125,
        dtype="bfloat16",
        seed=20260901,
        tier="manual",
    ),
    # stage2 打包上限：n=22，clip+anchor 混合（232k token）
    "s2_PK_pack_anchor": dict(
        sample_shapes=tuple([(5, 44, 80), (1, 44, 80)] * 11),
        kernel=(5, 9, 9),
        causal=(True, False, False),
        scale=0.08838834765,
        dtype="bfloat16",
        seed=20260901,
        tier="full",
    ),
}

ENABLED_PARAMS = []

# stage -> (heads, dim)：三个 stage 的通道配置固定
_HEADS_DIM = {"s0": (4, 64), "s1": (8, 128), "s2": (16, 128)}


def build_params():
    for name, spec in TEST_PARAMS.items():
        heads, dim = _HEADS_DIM[name.split("_")[0]]
        ENABLED_PARAMS.append(dict(spec, name=name, heads=heads, dim=dim))


build_params()
