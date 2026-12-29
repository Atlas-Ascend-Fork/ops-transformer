#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""MXFP4 CLIP (quantMode=5, MX_QUANT_CLIP) CPU golden for MoeDistributeDispatchV2 / V3.

纯 numpy 标杆，逐 bit 复刻 kernel 侧 (mc2/common/moe/op_kernel/quantize_functions.h) 三步流水：

    Quant::ComputeMaxExpClip  每 32 个元素求精确 max_abs（按输入 16-bit 格式存位模式，UB 预清零故尾部补 0）
    Quant::ComputeScaleClip   e8m0 scale + BF16 编码的 2^-e 反缩放系数
                               （1e-4 下限 clamp、RCEIL 向上取 2 的幂、全 0 块 / Inf-NaN 块 / extractExp==254 保护）
    Quant::ComputeFp4Data     (FP16 输入先过 FP16Convert) -> BF16 -> 乘反缩放 -> CAST_RINT 转 FP4 -> 2 元素打包 1 字节

定位说明：
    本文件为纯 NumPy CPU 算法标杆与打包格式单元测试（支持 pytest 直接收集），
    不替代 NPU 真机 Dispatch 端到端验证。A5 真机侧非 256 对齐 H（如 H=2050/2176/4098）
    已通过外部 pta-moe-test 真机校验。

用法：
    python3 test_moe_distribute_dispatch_v2_mxfp4_clip_golden.py     # 跑自检
    pytest -v test_moe_distribute_dispatch_v2_mxfp4_clip_golden.py   # pytest 收集执行
    from ... import mxfp4_clip_quant
    out = mxfp4_clip_quant(x_f32[bs, H], in_dtype="bf16", out_dtype="e2m1")
        out["scales"]        -> uint8 [bs, Align2(Ceil(H,32))]  FLOAT8_E8M0 位模式
        out["recip_bf16"]    -> uint16[bs, Align2(Ceil(H,32))]  BF16 位模式的 2^-e
        out["expandx"]       -> uint8 [bs, H//2]                fp4x2 打包（偶数下标低 4 位）
        out["dequant"]       -> float32[bs, H]                   scale * fp4 值，便于和输入比对

FP4 打包约定：byte = (even_elem_code & 0xF) | (odd_elem_code << 4)，对应 RegLayout::ZERO/ONE 的
Cast<fp4x2> 结果按 uint8 相加（Reg::Add）， nibble 不重叠等价于按位或。
"""

import numpy as np

MX_GROUP = 32
EPS_1E_4_U32 = np.uint32(0x38D1B717)  # EPS_1E_4_FP32
FP32_EXP_MASK = np.uint32(0x7F800000)  # MAX_EXP_FOR_FP32
FP32_BIASED_EXP_MAX_NORMAL = np.uint32(254)
FP32_MANTISSA_HALF = np.uint32(0x00400000)
BF16_EXP_BIAS = np.uint32(0x7F00)
BF16_NAN_CUSTOM = np.uint32(0x7F81)
BF16_SPECIAL_EXP_THRESHOLD = np.uint32(0x0040)  # BF16 次正规 2^-127
E8M0_NAN = np.uint32(0xFF)

# 1/dtype_max 的 float32 位模式（kernel 以乘法代替除法）
FP4_DTYPE_MAX_INV = {
    "e2m1": np.uint32(0x3E2AAAAB),  # FP4_E2M1_MAX  1/6.0
    "e1m2": np.uint32(0x3F124925),  # FP4_E1M2_MAX  1/1.75
}
# FP4 编码表（code 0..7 -> |值|），E2M1/E1M2 均无 Inf/NaN
FP4_POSITIVE_GRID = {
    "e2m1": np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32),
    "e1m2": np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], dtype=np.float32),
}
FP16_CONVERT_MASK = {
    "e2m1": np.uint16(0x00FF),
    "e1m2": np.uint16(0x007F),
}  # SPECIAL_VALUE_E2M1 / E1M2
FP16_CONVERT_NEW_MANTISSA = np.uint16(0x0008)


# ---------------------------------------------------------------- 16-bit 浮点位模式工具
def f32_to_bf16_bits(x):
    """float32 -> BF16 位模式（RNE），Inf/NaN 保留。"""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounded = (
        u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    ) & np.uint32(0xFFFF0000)
    nan_input = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = np.where(
        nan_input, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded
    )
    return (out >> np.uint32(16)).astype(np.uint16)


def bf16_bits_to_f32(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def f32_to_fp16_bits(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def fp16_bits_to_f32(bits):
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def round_bf16_mul(a_f32, b_f32):
    """BF16 x BF16 -> BF16：按 float32 相乘后 RNE 回 BF16 位模式。"""
    return f32_to_bf16_bits(
        np.asarray(a_f32, np.float32) * np.asarray(b_f32, np.float32)
    )


def fp16_to_bf16_trunc(bits):
    """FP16 -> BF16，RoundMode::CAST_TRUNC：尾数截断不进位（含次正规数规格化）。"""
    u = fp16_bits_to_f32(bits).view(np.uint32)
    nan_input = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = np.where(nan_input, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), u)
    return (out >> np.uint32(16)).astype(np.uint16)


# ---------------------------------------------------------------- step 1: ComputeMaxExpClip
def compute_max_exp_clip(x_bits, in_dtype):
    """每 32 元素一组精确 max_abs。x_bits: uint16 [bs, H]（bf16/fp16 位模式）。

    kernel 用 MaskPattern::ALL 每次加载 256 个 16-bit 元素，依赖外层按 Align256(H) 分配并
    Duplicate(..., 0) 预清零，因此尾部不足 32 的部分按 0 参与 max。H 必须为偶数。
    返回 uint16 [bs, n_group]，n_group = Ceil(H, 32)。
    """
    abs_mask = np.uint16(0x7FFF)  # ABS_MASK_FOR_16BIT
    bs, h = x_bits.shape
    n_group = (h + MX_GROUP - 1) // MX_GROUP
    padded = np.zeros((bs, n_group * MX_GROUP), dtype=np.uint16)
    padded[:, :h] = x_bits & abs_mask
    padded = padded.reshape(bs, n_group, MX_GROUP)
    # 位模式比较 == 值比较（均为非负 IEEE：bf16/fp16 的 |x| 位模式单调递增，NaN 位模式最大 -> 与 ReduceMax 行为一致）
    return padded.max(axis=2).astype(np.uint16)


# ---------------------------------------------------------------- step 2: ComputeScaleClip
def compute_scale_clip(max_abs_bits, in_dtype, out_dtype):
    """返回 (e8m0_scale uint8[n], recip_bf16_bits uint16[n])，逐 bit 对应 ComputeScaleClip。"""
    if in_dtype == "bf16":
        max32 = bf16_bits_to_f32(max_abs_bits).view(np.uint32)
    elif in_dtype == "fp16":
        max32 = fp16_bits_to_f32(max_abs_bits).view(np.uint32)
    else:
        raise ValueError(f"unsupported in_dtype {in_dtype}")
    dtype_max_inv = FP4_DTYPE_MAX_INV[out_dtype]

    # 注意顺序：cmpResult / zeroMask 必须在 1e-4 clamp 之前基于原始 max32 计算
    cmp_result = max32 < FP32_EXP_MASK  # 有限值（|x| 非负，NaN 位模式 > 0x7f800000）
    zero_mask = max32 != np.uint32(0)

    # 1e-4 下限 clamp（非负浮点位模式序 == 值序，整数 Max 等价浮点 Max）
    max32 = np.maximum(max32, EPS_1E_4_U32)
    # 乘 1/dtype_max（float32 乘法，RNE）
    v = (
        max32.view(np.float32)
        * np.array(dtype_max_inv, dtype=np.uint32).view(np.float32)[()]
    ).view(np.uint32)
    exp32 = v >> np.uint32(23)
    man32 = v & np.uint32(0x007FFFFF)

    # RCEIL 到 2 的幂：正常数且尾数非 0 -> 指数 +1；次正规且尾数 > 0.5 -> 指数 +1（后者在 1e-4 clamp 后实际不可达）
    p0 = (
        (exp32 > np.uint32(0))
        & (exp32 < FP32_BIASED_EXP_MAX_NORMAL)
        & (man32 > np.uint32(0))
    )
    p1 = (exp32 == np.uint32(0)) & (man32 > FP32_MANTISSA_HALF)
    p0 |= p1
    extract_exp = np.where(p0, exp32 + np.uint32(1), exp32).astype(np.uint32)

    extract_exp = np.where(cmp_result, extract_exp, E8M0_NAN).astype(
        np.uint32
    )  # Inf/NaN 块 -> 0xff
    extract_exp = np.where(zero_mask, extract_exp, np.uint32(0)).astype(
        np.uint32
    )  # 全 0 块 -> 0

    # BF16 编码的 2^-e：0x7f00 - (e << 7)
    half_scale = (BF16_EXP_BIAS - (extract_exp << np.uint32(7))).astype(np.uint32)
    half_scale = np.where(cmp_result, half_scale, BF16_NAN_CUSTOM).astype(np.uint32)
    half_scale = np.where(zero_mask, half_scale, np.uint32(0)).astype(np.uint32)
    # E1M2 + BF16 极大值（>= 1.5e38）时 extractExp 达 254，0x7f00-0x7f00 = 0 会把整块清零；改用次正规 2^-127
    special_exp_mask = extract_exp == FP32_BIASED_EXP_MAX_NORMAL
    half_scale = np.where(
        special_exp_mask, BF16_SPECIAL_EXP_THRESHOLD, half_scale
    ).astype(np.uint32)

    e8m0 = extract_exp.astype(np.uint8)  # Pack LOWEST 8 bit
    recip = (half_scale & np.uint32(0xFFFF)).astype(np.uint16)
    return e8m0, recip


# ---------------------------------------------------------------- step 3: ComputeFp4Data
def fp16_convert(bits, out_dtype):
    """Quant::FP16Convert：(bits & special) 落在 (0, 8) 时把尾数 bit3 置 1（避免半精度极小值在截断链路中丢失）。"""
    and_result = bits & FP16_CONVERT_MASK[out_dtype]
    nonzero = and_result > np.uint16(0)
    special = (and_result < FP16_CONVERT_NEW_MANTISSA) & nonzero
    return np.where(special, bits | FP16_CONVERT_NEW_MANTISSA, bits).astype(np.uint16)


def cast_to_fp4_code(v_f32, out_dtype):
    """BF16 值 -> FP4 编码（CAST_RINT：最近偶数舍入；超出最大有限值饱和）。返回 uint8 [N]（含符号位）。"""
    grid = FP4_POSITIVE_GRID[out_dtype]
    v = np.asarray(v_f32, np.float32)
    sign = np.signbit(v).astype(np.uint8)
    a = np.abs(v)
    nan_mask = np.isnan(a)
    idx = np.searchsorted(grid, a, side="left")  # grid[idx-1] <= a < grid[idx]
    idx = np.clip(idx, 1, len(grid) - 1)
    lo = grid[idx - 1]
    hi = grid[idx]
    mid = (lo + hi) * np.float32(0.5)
    # 大于中点 -> hi；小于中点 -> lo；恰在中点 -> 偶数编码（code LSB = 0）：idx 是 hi 的下标，hi 为奇数编码则取 lo
    take_hi = a > mid
    tie = a == mid
    take_hi |= tie & ((idx & 1) == 0)  # hi 为偶数编码则向 hi 进位，否则留在 lo（偶）
    code = np.where(take_hi, idx, idx - 1).astype(np.uint8)
    code = np.where(a >= grid[-1], np.uint8(len(grid) - 1), code)  # 饱和到最大有限值
    # Inf/NaN：FP4 无 Inf/NaN 编码，按硬件饱和行为取最大幅值（标记：硬件相关，ST 以实机为准）
    code = np.where(nan_mask | np.isinf(a), np.uint8(len(grid) - 1), code)
    return (sign << np.uint8(3)) | code


def compute_fp4_data(x_bits, in_dtype, recip_bits, out_dtype):
    """返回 uint8 [bs, H//2] 打包结果。recip_bf16 按 32 元素一组广播（DIST_E2B_B16）。"""
    bs, h = x_bits.shape
    if in_dtype == "bf16":
        x_bf16_bits = x_bits
    elif in_dtype == "fp16":
        x_bf16_bits = fp16_to_bf16_trunc(fp16_convert(x_bits, out_dtype))  # CAST_TRUNC
    else:
        raise ValueError(f"unsupported in_dtype {in_dtype}")
    recip_expanded = np.repeat(recip_bits, MX_GROUP, axis=1)[:, :h]
    prod_bits = round_bf16_mul(
        bf16_bits_to_f32(x_bf16_bits), bf16_bits_to_f32(recip_expanded)
    )
    codes = cast_to_fp4_code(bf16_bits_to_f32(prod_bits), out_dtype)
    even = codes[:, 0::2]
    odd = codes[:, 1::2]
    return (even & np.uint8(0xF)) | ((odd & np.uint8(0xF)) << np.uint8(4))


# ---------------------------------------------------------------- 顶层接口
def mxfp4_clip_quant(x_f32, in_dtype, out_dtype):
    """x_f32: [bs, H] 任意 float（内部先按 in_dtype 量化到位模式）；返回 dict 见模块说明。"""
    x = np.asarray(x_f32, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    bs, h = x.shape
    if h % 2:
        raise ValueError("H must be even for FLOAT4 output (CheckFloat4LastAxis)")
    x_bits = f32_to_bf16_bits(x) if in_dtype == "bf16" else f32_to_fp16_bits(x)
    max_abs = compute_max_exp_clip(x_bits, in_dtype)
    e8m0, recip = compute_scale_clip(max_abs, in_dtype, out_dtype)
    # scale 数量需为偶数（Align2(Ceil32(H))），补位与 kernel 一致补 0
    n_scale = max_abs.shape[1]
    pad = (n_scale + 1) // 2 * 2 - n_scale
    if pad:
        e8m0 = np.concatenate([e8m0, np.zeros((bs, pad), np.uint8)], axis=1)
        recip = np.concatenate([recip, np.zeros((bs, pad), np.uint16)], axis=1)
    packed = compute_fp4_data(x_bits, in_dtype, recip[:, :n_scale], out_dtype)
    return {
        "scales": e8m0,
        "recip_bf16": recip,
        "expandx": packed,
        "dequant": dequant_fp4(packed, e8m0[:, :n_scale], out_dtype),
    }


def dequant_fp4(packed, e8m0, out_dtype):
    """expandx * scale 还原为 float32 [bs, H]（scale 0xff 视为 NaN）。"""
    grid = FP4_POSITIVE_GRID[out_dtype]
    bs, half = packed.shape
    codes = np.stack([packed & np.uint8(0xF), packed >> np.uint8(4)], axis=2).reshape(
        bs, half * 2
    )
    sign = np.where(codes >> np.uint8(3), np.float32(-1.0), np.float32(1.0))
    vals = sign * grid[(codes & np.uint8(0x7)).astype(np.int64)]
    e = e8m0.astype(np.int64)
    scale = np.where(
        e == 0xFF, np.float32(np.nan), np.ldexp(np.float32(1.0), e - 127)
    ).astype(np.float32)
    scale = np.where(e == 0, np.float32(0.0), scale)
    return vals * np.repeat(scale, MX_GROUP, axis=1)[:, : half * 2]


def e8m0_to_f32(e):
    e = np.asarray(e).astype(np.int64)
    out = np.ldexp(np.float32(1.0), e - 127).astype(np.float32)
    out = np.where(e == 0xFF, np.float32(np.nan), out)
    return np.where(e == 0, np.float32(0.0), out).astype(np.float32)


# ---------------------------------------------------------------- 自检
def test_mxfp4_clip_golden():
    with np.errstate(
        all="ignore"
    ):  # 自检故意构造 Inf/NaN/溢出块，屏蔽 numpy 的预期告警
        _run_mxfp4_clip_golden_checks()


def _run_mxfp4_clip_golden_checks():
    rng = np.random.default_rng(0)
    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)

    bf16_max = float(bf16_bits_to_f32(np.uint16(0x7F7F)))

    # 校验 f32_to_bf16_bits 保留低 16 位 payload 的 sNaN（不误变成 +Inf）
    snan = np.array([0x7F800001], dtype=np.uint32).view(np.float32)
    snan_bf16 = int(f32_to_bf16_bits(snan)[0])
    check(snan_bf16 == 0x7FC0, f"sNaN -> bf16 expected 0x7fc0, got 0x{snan_bf16:04x}")
    # 校验 fp16_to_bf16_trunc 确为向零截断（1.0 + 7/1024 = 0x3C07，RNE 会进位到 0x3F81，TRUNC 保持 0x3F80）
    fp16_trunc_in = np.array([0x3C07], dtype=np.uint16)
    check(
        int(fp16_to_bf16_trunc(fp16_trunc_in)[0]) == 0x3F80,
        f"fp16_to_bf16_trunc(0x3c07) expected 0x3f80, got 0x{int(fp16_to_bf16_trunc(fp16_trunc_in)[0]):04x}",
    )

    for out_dtype in ("e2m1", "e1m2"):
        # 块 0：全 0            -> scale 0,        recip 0x0000, 数据全 0
        # 块 1：极小非零 (<1e-4) -> clamp 生效,     scale == 2^ceil(log2(1e-4/max))
        # 块 2：普通随机值        -> 精确 max_abs 路径
        # 块 3：含 Inf            -> scale 0xff,    recip 0x7f81
        # 块 4：含 NaN            -> scale 0xff,    recip 0x7f81
        # 块 5：极大值       -> BF16: E1M2 走 extractExp==254 保护（recip 0x0040），E2M1 不触发；FP16: 最大 65504 远未触发
        x = np.zeros((1, 6 * MX_GROUP), dtype=np.float32)
        x[0, 0:32] = 0.0
        x[0, 32:64] = rng.uniform(1e-6, 1e-5, 32).astype(np.float32)
        x[0, 64:96] = rng.normal(0, 1.0, 32).astype(np.float32)
        x[0, 96:128] = rng.normal(0, 1.0, 32).astype(np.float32)
        x[0, 100] = np.inf
        x[0, 128:160] = rng.normal(0, 1.0, 32).astype(np.float32)
        x[0, 130] = np.nan
        x[0, 160:192] = rng.normal(0, 1.0, 32).astype(np.float32)

        for in_dtype in ("bf16", "fp16"):
            huge_val = (
                bf16_max if in_dtype == "bf16" else 65504.0
            )  # 各输入格式的最大有限值
            x[0, 170] = huge_val
            r = mxfp4_clip_quant(x, in_dtype, out_dtype)
            s, rc = r["scales"][0], r["recip_bf16"][0]
            tag = f"[{in_dtype}/{out_dtype}]"
            fp4_max = 6.0 if out_dtype == "e2m1" else 1.75
            check(
                s[0] == 0 and rc[0] == 0x0000 and np.all(r["expandx"][0, 0:16] == 0),
                f"{tag} zero block",
            )
            # 极小非零块：1e-4 clamp 生效，scale 为满足 scale*fp4_max >= 1e-4 的最小 2 的幂
            eps_scale = np.ldexp(1.0, int(s[1]) - 127)
            expect_e = int(np.ceil(np.log2(1e-4 / fp4_max)))
            check(
                int(s[1]) - 127 == expect_e,
                f"{tag} clamp scale 2^{int(s[1]) - 127} != 2^{expect_e}",
            )
            check(
                eps_scale * fp4_max >= 1e-4 and (eps_scale / 2) * fp4_max < 1e-4,
                f"{tag} clamp scale not rceil",
            )
            # 普通块：scale 为覆盖 max_abs 的最小 2 的幂
            xb = (
                bf16_bits_to_f32(f32_to_bf16_bits(x[0, 64:96]))
                if in_dtype == "bf16"
                else fp16_bits_to_f32(f32_to_fp16_bits(x[0, 64:96]))
            )
            m_abs = float(np.max(np.abs(xb)))
            check(0 < int(s[2]) < 0xFF, f"{tag} normal block scale {int(s[2])}")
            check(
                np.ldexp(1.0, int(s[2]) - 127) * fp4_max >= m_abs * 0.999,
                f"{tag} normal scale too small",
            )
            check(
                np.ldexp(1.0, int(s[2]) - 128) * fp4_max < m_abs,
                f"{tag} normal scale not minimal pow2",
            )
            check(s[3] == 0xFF and rc[3] == 0x7F81, f"{tag} Inf block")
            check(s[4] == 0xFF and rc[4] == 0x7F81, f"{tag} NaN block")
            if in_dtype == "bf16" and out_dtype == "e1m2":
                check(
                    int(s[5]) == 0xFE and rc[5] == 0x0040,
                    f"[bf16/e1m2] huge block: scale={int(s[5])} recip=0x{int(rc[5]):04x} (expect 254/0x0040)",
                )
                # 极大值元素乘 2^-127 后落在 (1.75, 2.0]，FP4 饱和到最大幅值 1.75（code 0x7）；
                # 其余元素不应被整块清零（这正是 extractExp==254 保护要修的问题）
                nib = int(r["expandx"][0, 85]) & 0x0F
                check(
                    nib == 0x7,
                    f"[bf16/e1m2] huge element should saturate to 0x7, got 0x{nib:x}",
                )
                check(
                    np.any(r["expandx"][0, 80:96] != 0),
                    "[bf16/e1m2] huge block must not be zeroed",
                )
            if in_dtype == "bf16" and out_dtype == "e2m1":
                check(
                    int(s[5]) == 0xFD and rc[5] == 0x0080,
                    f"[bf16/e2m1] huge block: scale={int(s[5])} recip=0x{int(rc[5]):04x} (expect 253/0x0080)",
                )
            if in_dtype == "fp16":
                check(
                    int(s[5]) < 0xFE,
                    f"[fp16/{out_dtype}] fp16 max must not reach extractExp 254, got {int(s[5])}",
                )
            # dequant 近似：只看幅度 >= max_abs/4 的元素（更小的元素量化到 0 属正常），
            # 相对误差不超过 FP4 网格半步（E2M1 在 4~6 段最粗，达 1/3）
            dq = r["dequant"][0, 64:96]
            big = np.abs(xb) >= m_abs / 4
            rel = np.abs(dq - xb) / np.maximum(np.abs(xb), 1e-30)
            check(
                np.all(rel[big] <= 0.34),
                f"{tag} dequant rel err too large: {rel[big].max():.3f}",
            )

    # FP4 RNE 平局取舍锁定：E2M1 5.0->4(6) 2.5->2(4) 1.25->1(2) 0.75->1(2)；E1M2 1.125->1(4) 1.375->1.5(6) 0.875->1.0(4)
    tie_cases = {
        "e2m1": (
            [5.0, 2.5, 1.25, 0.75, 7.0, 6.0, -5.0],
            [0x6, 0x4, 0x2, 0x2, 0x7, 0x7, 0xE],
        ),
        "e1m2": (
            [1.125, 1.375, 0.875, 2.0, 1.75, -1.125],
            [0x4, 0x6, 0x4, 0x7, 0x7, 0xC],
        ),
    }
    for dt, (vals, codes) in tie_cases.items():
        got = [int(c) for c in cast_to_fp4_code(np.array(vals, np.float32), dt)]
        check(got == codes, f"[{dt}] fp4 RNE tie-break {vals} -> {got} != {codes}")

    # 奇数 group 触发 Align2 补位及非 32 对齐尾块回归（H=66 -> Ceil(66,32)=3 -> Align2=4）
    x_tail = rng.normal(0, 2.0, (2, 66)).astype(np.float32)
    r_tail = mxfp4_clip_quant(x_tail, "fp16", "e2m1")
    check(
        r_tail["scales"].shape == (2, 4) and r_tail["expandx"].shape == (2, 33),
        f"H=66 odd-group shape mismatch: scales={r_tail['scales'].shape} expandx={r_tail['expandx'].shape}",
    )
    check(
        np.all(r_tail["scales"][:, 3] == 0) and np.all(r_tail["recip_bf16"][:, 3] == 0),
        "H=66 Align2 padded scale column must be 0",
    )

    # H=1026 尾轮 256 元素对齐 CPU 算法标杆校验（仅验证 NumPy 补零语义，真机尾块由 pta-moe-test 覆盖）
    x_1026 = rng.normal(0, 2.5, (2, 1026)).astype(np.float32)
    x_1026[:, 1024] = np.array([3.0, -0.75], dtype=np.float32)
    x_1026[:, 1025] = np.array([-1.5, 0.25], dtype=np.float32)
    for in_dt in ("bf16", "fp16"):
        for out_dt in ("e2m1", "e1m2"):
            r_1026 = mxfp4_clip_quant(x_1026, in_dt, out_dt)
            # 模拟 kernel 按 Align256(1026)=1280 预清零整读后的前 513B / 34 个 scale 应完全一致
            x_1280 = np.zeros((2, 1280), dtype=np.float32)
            x_1280[:, :1026] = x_1026
            r_1280 = mxfp4_clip_quant(x_1280, in_dt, out_dt)
            check(
                r_1026["scales"].shape == (2, 34)
                and r_1026["expandx"].shape == (2, 513),
                f"[{in_dt}/{out_dt}] H=1026 shape mismatch",
            )
            check(
                np.all(r_1026["scales"][:, 33] == 0)
                and np.all(r_1026["recip_bf16"][:, 33] == 0),
                f"[{in_dt}/{out_dt}] H=1026 padded 34th scale must be 0",
            )
            check(
                np.array_equal(r_1026["scales"], r_1280["scales"][:, :34]),
                f"[{in_dt}/{out_dt}] H=1026 scales mismatch vs Align256 padded buffer",
            )
            check(
                np.array_equal(r_1026["expandx"], r_1280["expandx"][:, :513]),
                f"[{in_dt}/{out_dt}] H=1026 expandx mismatch vs Align256 padded buffer",
            )

    # 整体回归：随机 [4, 7168] 与 2^n scale 规则一致（RCEIL 到 2 的幂）
    x = rng.normal(0, 3.0, (4, 7168)).astype(np.float32)
    r = mxfp4_clip_quant(x, "bf16", "e2m1")
    check(
        r["scales"].shape == (4, 224) and r["expandx"].shape == (4, 3584),
        "shape mismatch for H=7168",
    )
    xb = bf16_bits_to_f32(f32_to_bf16_bits(x))
    m_abs = np.abs(xb).reshape(4, 224, 32).max(axis=2)
    exp_v = np.ceil(np.log2(np.maximum(m_abs, 1e-4) / 6.0))
    exp_v = np.where(m_abs == 0, 0, exp_v + 127)
    check(
        np.array_equal(r["scales"].astype(np.int64), exp_v.astype(np.int64)),
        "H=7168 scale mismatch vs log2 rceil",
    )

    assert not failures, "SELF-TEST FAILED:\n" + "\n".join(f"  - {f}" for f in failures)


if __name__ == "__main__":
    test_mxfp4_clip_golden()
    print(
        "SELF-TEST PASSED: zero / clamp / normal / Inf / NaN / huge(BF16+E1M2 protect) blocks, "
        "bf16 & fp16, e2m1 & e1m2; fp4 RNE ties; H=7168 regression"
    )
