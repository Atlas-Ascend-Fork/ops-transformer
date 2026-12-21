#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Golden reference for KvCompressEpilog (KV Cache 压缩写入 epilogue).

对 bf16 激活 x（任意 N-D，末维 d；末 64 列为 rope 段、前 d-64 列为 nope 段）做
量化压缩，按 slot_mapping 散写（scatter）到 uint8 cache（4D
[blockNum, blockSize, 1, headDim]，num_slots = blockNum×blockSize）各行的前
kvCacheCol 字节；slot == -1 的 token 跳过；行内 [kvCacheCol, headDim) 与未被
引用的行保持 cache 原值。输出为 cache 的副本（输入不可变）。

quant_mode（int，缺省 1；支持 0/1/2/3/4/5/6/7/8，其余抛 NotImplementedError）决定编码格式（arch22 A2/A3 上 1 承载 INT8）：
  0  nope 逐 64 元素组动态量化为 FP8 E4M3，每组 scale 以 bf16（2B 小端）存储；
     rope 段以 bf16 原始位（128B）原样写入。
  1  同 0，但每组 scale 以 E8M0 指数（1B = f32 偏置指数，bias 127）存储；
     arch22（A2/A3）上 1 承载 INT8 对称动态量化（d=512、quant_group_size=64、
     headDim>=608、608B 定长行，语义见下段 INT8）。
  2  rope 段乘 x_scale 后量化为 hifloat8（64B，NaN→0、clip ±32768 含端点）；
     nope 按 quant_group_size 元素一组量化为 FLOAT4_E2M1（2 nibble 打包 1 字节，
     偶数下标低半字节），每组 scale 以 bf16（2B 小端）存储。
  arch22（A2/A3）INT8 对称动态量化（由 quant_mode=1 承载；仅 d=512、quant_group_size=64、
     headDim>=608）：rope 段 bf16 位型直通 128B（NaN/Inf/-0 位型保留，禁数值
     往返）；nope 448 列按每 64 元素一组（7 组）以 f32 中间值（uint16 位型
     <<16 解释）计算——amax_g=max|x|，scale_g = 1.0（amax==0）否则 amax/127
     （f32 除法，非乘倒数），q = clip(RNE(x/scale), -128, 127) → int8
     （数学真值 RNE：_rint_exact_ratio 整数域精确计算；2026-11-05 由
     f32 除法+rint 修订，f32 商在 .5 边界可能与真值反向）；
     scale f32→bf16 单次舍入写出。行 608B 定长：
     rope 128B | nope 448B(int8) | scale 14B(7×bf16) | pad 18B(写 0)；
     round_scale/x_scale 不生效。

mode0/1 量化链（逐 64 元素组，组大小硬编码、quant_group_size 被忽略）：
  amax = max|grp|（f32）；s = max(amax, 1e-4) × f32(1/448)；
  round_scale 为真值判断（非 0 一律取整）：scale = 2^⌈log2(s)⌉（f32 位运算：
  偏置指数 + 尾数非零进位），否则 scale = s 原值；mode1 的 E8M0 字节一律取
  （可能已取整的）scale 的偏置指数（rs=0 时为 ⌊log2(s)⌋+127，与数据所用 scale
  不自洽——忠实复现 kernel 语义）；q = grp/scale（f32 除法）→ clip ±448 →
  e4m3fn（RNE）→ 字节 0xFF 改写 0x7F；mode0 scale 为 NaN 时写 0x7FFF 特例
  （仅 rs=0+NaN 可达）。

mode2 量化链（逐 quant_group_size 元素组）：
  scale = bf16(amax × f32(1/6))；amax==0 时 inv = bf16(0) 否则 bf16(6/amax)；
  xq = bf16(grp × inv)（f32 积精确、单次舍入）→ f32 clip ±6 → fp4（RNE）；
  amax=+Inf → nibble 整组覆盖 0、scale 保持 bf16(+Inf)=0x7F80；
  amax=NaN → 仅 scale 覆盖 0x7FFF、nibble 保持 fp4(NaN) 转换结果。

kvCacheCol（headDim 须 ≥ kvCacheCol，否则 ValueError）：
  mode0: (d-64) + 128 + ((d-64)//64)×2，向上对齐 32（填充字节写 0）
  mode1: (d-64) + 128 + ((d-64)//64)×1，不对齐（特例）
  mode2: 64 + (d-64)//2 + ((d-64)//quant_group_size)×2，向上对齐 32（写 0）
  mode1(arch22): 608（d=512、quant_group_size=64 专属，不对齐、定长）

精度：x 为 bf16（torch bf16 走 uint16 位视图保位；非 bf16 先 astype(f32) 再
astype(bf16) 数值转换）；mode0/1 全程 f32；mode2 scale/inv 各自 f32 计算后单次
舍入到 bf16。输出 dtype/shape 与输入 cache 相同（uint8）。面向字节级对比
（tolerance binary_equal）。

加载（于 ops-test-kit 仓库目录下执行，插件路径按仓库相对位置调整）：

    python3 -m ttk kernel -i ttk_kernel_kv_compress_epilog_st.csv \
        --plugin tests/assets/golden.py

mode 3/4（v2，layout1 2D / layout2 4D，MXFP8 / packed MXFP4 全行量化）：
  3  整行按 quant_group_size（仅 32）分组做 MXFP8 动态量化，cache 为
     float8_e4m3fn/e5m2；scale 以 bf16 写出，round_scale 为真时向上取 2 的幂。
  4  整行做 packed MXFP4 量化（两元素一字节 E2M1，共享指数 scale 以 bf16
     按位编码写出），quant_group_size 支持 16/32。
  mode 3/4 无 rope/nope 拆分，cache 支持 2D 平铺与 4D 分页；数值路径与
  legacy 分离（_V2_ 前缀函数），入口按 quant_mode 分发。

mode 5/6（arch35，layout1 2D / layout2 4D，逐行尾轴量化）：
  5  HiF4：每行按 64 元素一组做三层缩放量化（E6M2 组 scale、E1M0 子块标志、
     fp4x2_e1m2 数据），行布局 [data d/2 B | scale (d/64)×4 B]；要求 d%64==0、
     quant_group_size=64、x_scale=1.0。
  6  HiF8：静态量化，整行共用属性 x_scale（x*scale 后 Cast 到 hifloat8，
     SAT + RNA），无 scale 输出，行布局 [data d B]；d∈(0,8192] 任意、x_scale 可负。
  两种模式都逐行编码（for i in range(bs) 每次一行），scatter 落点与 mode3/4 的
  layout1/layout2 相同（bundle = d/2 + scale / d）。

mode 7/8（E8M0 scale，逐行量化，layout 2D和4D，其中4D布局采用每8行一个block）：
  7 E2M1 group32；8 E4M3FN/E5M2 group32/128。amax 传播 NaN，保留 Inf；
  直接对 FP32 amax 提取 scale 指数，倒数也按位构造；
  原生转换不作有限裁剪。NaN 数据规范为 FP4 +0 / FP8 0x7F。
"""

__spec__ = {
    "kv_compress_epilog": "KvCompressEpilogTestSpec",
    "aclnnKvCompressEpilog": "KvCompressEpilogTestSpec",
    "torch.ops.cann_ops_transformer.kv_compress_epilog": "KvCompressEpilogTestSpec",
    "cann_ops_transformer.ops.kv_compress_epilog": "KvCompressEpilogTestSpec",
    "e2e_api.kv_compress_epilog_out": "KvCompressEpilogTestSpec",
}

import os
import warnings

import numpy as np

# 第三方 dtype 句柄懒加载（ml_dtypes 必需；en_dtypes 仅 mode2 需要），保证仅导入
# 本文件运行其它算子 golden 时不强制依赖。
BF16 = None
F8E4M3 = None
FP4E2M1 = None
HIF8 = None
HAS_EN = False
_DTYPES_READY = False

ROPE_SIZE = 64  # rope 段元素数（x 末 64 列）
ROPE_BYTES = 128  # mode0/1 rope 段字节数（64 × bf16）
GROUP = 64  # mode0/1 量化组大小（硬编码，与 quant_group_size 无关）
FP8_E4M3_MAX = np.float32(448.0)  # e4m3fn 最大有限值
COEFF = np.float32(1.0) / np.float32(448.0)  # 与 kernel 的 1.0f/448.0f 一致
EPS = np.float32(1e-4)  # amax 下限
HIF8_MAX = np.float32(32768.0)  # hifloat8 最大幅值
FP4_E2M1_MAX = np.float32(6.0)  # FLOAT4_E2M1 最大可表示幅值
INV6 = np.float32(1.0) / np.float32(6.0)  # 与 kernel 的 1.0f/6.0f 一致

# ---- INT8 对称量化（arch22 由 quant_mode=1 承载）专用常量 ----
INT8_D = 512  # x 尾轴长度（rope 64 + nope 448）
INT8_NOPE = INT8_D - ROPE_SIZE  # 448
INT8_GROUPS = INT8_NOPE // GROUP  # 7
INT8_ROPE_BYTES = ROPE_SIZE * 2  # 128（64 × bf16）
INT8_SCALE_OFF = INT8_ROPE_BYTES + INT8_NOPE  # 576（int8 1B/元素）
INT8_PAD_OFF = INT8_SCALE_OFF + INT8_GROUPS * 2  # 590
INT8_ROW_BYTES = 608  # rope 128B | nope 448B | scale 14B | pad 18B


def _ensure_dtypes():
    """首次调用 golden 时导入 ml_dtypes（必需）与 en_dtypes（mode2 的 fp4/hif8）。"""
    global BF16, F8E4M3, FP4E2M1, HIF8, HAS_EN, _DTYPES_READY
    if _DTYPES_READY:
        return
    try:
        import ml_dtypes
    except ImportError as e:
        raise RuntimeError(
            "ml_dtypes is needed for the kv_compress_epilog golden. "
            "Please install with `pip3 install ml-dtypes`"
        ) from e
    BF16 = ml_dtypes.bfloat16
    F8E4M3 = ml_dtypes.float8_e4m3fn
    try:
        import en_dtypes

        FP4E2M1 = en_dtypes.float4_e2m1
        HIF8 = en_dtypes.hifloat8
        HAS_EN = True
    except ImportError:
        HAS_EN = False
    _DTYPES_READY = True


_PLATFORM_ARCH22 = None


def _is_arch22_platform():
    """当前运行设备是否 arch22（DAV_2201: 910B/910_93）；结果缓存，查询失败按 False。

    quant_mode=1 的平台承载语义：arch22（A2/A3）上为 INT8 对称动态量化（608B
    定长行），其余平台为 FP8 e8m0（对齐下游 MixedQuantSparseFlashMla INT8 CSA
    的 quant_mode=1 用法）。
    """
    global _PLATFORM_ARCH22
    if _PLATFORM_ARCH22 is None:
        try:
            import torch_npu

            name = torch_npu.npu.get_device_name()
        except Exception:
            name = ""
        _PLATFORM_ARCH22 = name.startswith("Ascend910")
    return _PLATFORM_ARCH22


def _to_numpy(t):
    """ndarray/torch 张量统一为连续 numpy；torch bf16 走 uint16 位视图保位转换。"""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and isinstance(t, torch.Tensor):
        tc = t.detach().cpu().contiguous()
        if tc.dtype == torch.bfloat16:
            return tc.view(torch.uint16).numpy().view(BF16)
        return tc.numpy()
    if (
        isinstance(t, np.ndarray)
        and BF16 is not None
        and t.dtype != BF16
        and t.dtype.itemsize == 2
        and t.dtype.kind in ("V", "u")
    ):
        # TTK npy 通道可能以 2 字节 void/uint16 传递 bf16，按原始位视图解释；
        # float16 等真正的 2 字节浮点 dtype 不受影响（保持上游行为）。
        return np.ascontiguousarray(t).view(np.uint16).view(BF16)
    return np.ascontiguousarray(t)


def _f32_bits(s):
    return np.array([s], dtype=np.float32).view(np.uint32)[0]


def _f32_to_bf16_bits(x_f32):
    """f32 → bf16 位型（RNE 单次舍入，位运算实现，与 spec formula 一致）。

    su + 0x7FFF + lsb 后取高 16 位；对 bf16 可精确表示的值（低 16 位为 0）为
    恒等映射，故 NaN/Inf/-0 位型直通保留。输入输出均为位型数组。
    """
    su = np.ascontiguousarray(x_f32, dtype=np.float32).view(np.uint32).astype(np.uint64)
    sb = su + (np.uint64(0x7FFF) + ((su >> np.uint64(16)) & np.uint64(1)))
    return (sb >> np.uint64(16)).astype(np.uint16)


def _round_scale_pow2(s):
    """复现 kernel roundScale 分支的位运算：scale = 2^⌈log2(s)⌉（s>0 正常数）。

    bits = f32(s).view(u32)；尾数非零 → 偏置指数进位；scale = expo<<23。
    返回 (scale, expo)。s 为 NaN 时返回 (-0.0, 256)（expo<<23 溢出至符号位），
    与 kernel 位运算结果一致。
    """
    bits = _f32_bits(s)
    mant = int(bits & np.uint32(0x7FFFFF))
    expo = int(bits >> np.uint32(23))
    if mant != 0:
        expo += 1
    scale = np.array([expo << 23], dtype=np.uint32).view(np.float32)[0]
    return scale, expo


def _kv_cache_col(d, quant_mode, quant_group_size):
    """每行写出的字节数（与 host tiling DoOpTiling 一致）。"""
    if quant_mode == 1 and _is_arch22_platform():
        return INT8_ROW_BYTES  # d=512、quant_group_size=64 由 core 校验
    quant_col = d - ROPE_SIZE
    if quant_mode == 0:
        concat = quant_col + ROPE_BYTES + (quant_col // GROUP) * 2
        return (concat + 31) // 32 * 32
    if quant_mode == 1:
        return quant_col + ROPE_BYTES + (quant_col // GROUP) * 1
    # mode2: 组大小来自 quant_group_size
    concat = ROPE_SIZE + quant_col // 2 + (quant_col // quant_group_size) * 2
    return (concat + 31) // 32 * 32


def _encode_row(x_bf16_row, x_f32_row, quant_mode, round_scale):
    """mode0/1 行编码：[rope bf16 位 128B][nope fp8][scale][pad 0]。"""
    d = x_f32_row.shape[0]
    quant_col = d - ROPE_SIZE
    scale_col = quant_col // GROUP
    scale_bytes = 2 if quant_mode == 0 else 1
    concat = quant_col + ROPE_BYTES + scale_col * scale_bytes
    if quant_mode == 1:
        kv_col = concat  # mode1 不做 32B 对齐（特例）
    else:
        kv_col = (concat + 31) // 32 * 32
    row = np.zeros(kv_col, dtype=np.uint8)

    # rope 段：bf16 原始位拷贝（NaN/Inf/-0 位型原样保留，小端）
    row[:ROPE_BYTES] = (
        np.ascontiguousarray(x_bf16_row[quant_col:]).view(np.uint16).view(np.uint8)
    )

    for g in range(scale_col):
        grp = x_f32_row[g * GROUP : (g + 1) * GROUP]
        amax = np.max(np.abs(grp))
        s = np.maximum(amax, EPS) * COEFF
        if round_scale:  # 真值判断：非 0 一律走向上取整到 2 的幂
            scale, expo = _round_scale_pow2(s)
        else:
            scale = s
            expo = int(_f32_bits(s) >> np.uint32(23))
        q = grp / scale
        q = np.clip(q, -FP8_E4M3_MAX, FP8_E4M3_MAX)
        data = q.astype(F8E4M3).view(np.uint8).copy()
        data[data == 0xFF] = 0x7F  # e4m3fn -NaN 统一改写 +NaN
        row[ROPE_BYTES + g * GROUP : ROPE_BYTES + (g + 1) * GROUP] = data

        off = ROPE_BYTES + quant_col + g * scale_bytes
        if quant_mode == 1:
            row[off] = np.uint8(expo)  # E8M0：scale 的 f32 偏置指数（bias 127）
        elif np.isnan(scale):
            row[off : off + 2] = (0xFF, 0x7F)  # NaN scale 特例 0x7FFF（仅 rs=0 可达）
        else:
            row[off : off + 2] = (
                np.array([scale], dtype=np.float32)
                .astype(BF16)
                .view(np.uint16)
                .view(np.uint8)
            )
    return row


def _encode_row_mode2(x_bf16_row, x_f32_row, group_size, x_scale):
    """mode2 行编码：[rope hifloat8 64B][nope fp4 打包][scale bf16][pad 0]。"""
    if not HAS_EN:
        raise RuntimeError(
            "kv_compress_epilog mode2 golden needs en_dtypes (float4_e2m1/hifloat8)"
        )
    d = x_f32_row.shape[0]
    quant_col = d - ROPE_SIZE
    n_group = quant_col // group_size
    concat = ROPE_SIZE + quant_col // 2 + n_group * 2
    kv_col = (concat + 31) // 32 * 32
    row = np.zeros(kv_col, dtype=np.uint8)

    # rope 段：y = f32(x_rope) × f32(x_scale)；NaN→0；clip ±32768（含端点）→ hif8
    y = x_f32_row[quant_col:] * np.float32(x_scale)
    y = np.where(np.isnan(y), np.float32(0.0), y)
    y = np.clip(y, -HIF8_MAX, HIF8_MAX)
    row[:ROPE_SIZE] = y.astype(HIF8).view(np.uint8)

    fp4_off = ROPE_SIZE
    scale_off = ROPE_SIZE + quant_col // 2
    for g in range(n_group):
        grp_f32 = x_f32_row[g * group_size : (g + 1) * group_size]
        amax = np.max(np.abs(grp_f32))
        scale_bf16 = np.array([amax * INV6], dtype=np.float32).astype(BF16)
        if amax == 0:
            inv = np.zeros(1, dtype=np.float32).astype(BF16)
        else:
            inv = np.array([np.float32(6.0) / amax], dtype=np.float32).astype(BF16)
        # xq = bf16 单次舍入乘积（bf16×bf16 的 f32 积精确 → 一次舍入 = 正确舍入积）
        xq = (grp_f32 * inv.astype(np.float32)).astype(BF16)
        xq = np.clip(xq.astype(np.float32), -FP4_E2M1_MAX, FP4_E2M1_MAX)
        nib = xq.astype(FP4E2M1).view(np.uint8).reshape(-1) & np.uint8(0x0F)
        if np.isinf(amax) and amax > 0:
            nib[:] = 0  # amax=+Inf：nibble 整组覆盖为 FP4E2M1(0)，scale 保持 bf16(+Inf)
        packed = nib[0::2] | (nib[1::2] << np.uint8(4))  # 偶数下标低半字节
        row[fp4_off + g * (group_size // 2) : fp4_off + (g + 1) * (group_size // 2)] = (
            packed
        )
        off = scale_off + g * 2
        if np.isnan(amax):
            row[off : off + 2] = (0xFF, 0x7F)  # amax=NaN：仅 scale 覆盖 0x7FFF
        else:
            row[off : off + 2] = scale_bf16.view(np.uint16).view(np.uint8)
    return row


def _rint_exact_ratio(x_f32, s_f32):
    """精确数学真值 RNE：round(x/s)（round-half-to-even），整数域计算，无 f32 除法。

    x_f32/s_f32 为有限 f32（s>0，NaN 传播由调用方保护）；把两者拆为整数尾数
    m∈[2^23,2^24) 与指数 e（v=m·2^e），商 = xm/sm·2^(xe-se)。用 int64 位移把
    商化为精确整数除法 + 余数 RNE 比较，结果与数学真值逐位一致（不同于 IEEE
    f32 除法：f32 商在 .5 边界上可能与真值相差 <1ulp 而 RNE 方向相反）。
    量程保护：|商|≥2^9 由 clamp 覆盖；商<2^-24 必为 0。
    """
    xb = np.ascontiguousarray(x_f32, dtype=np.float32).view(np.uint32)
    sb = np.ascontiguousarray(s_f32, dtype=np.float32).view(np.uint32)
    xsign = (xb >> np.uint32(31)) & np.uint32(1)
    axb = xb & np.uint32(0x7FFFFFFF)
    xe = (axb >> np.uint32(23)).astype(np.int64)
    xm = (axb & np.uint32(0x7FFFFF)).astype(np.int64)
    sub_x = xe == 0
    xm = np.where(sub_x, xm, xm | np.int64(0x800000))
    xe = np.where(sub_x, np.int64(-126 - 23), xe - np.int64(127 + 23))
    se = (sb >> np.uint32(23)).astype(np.int64)
    sm = (sb & np.uint32(0x7FFFFF)).astype(np.int64)
    sub_s = se == 0
    sm = np.where(sub_s, sm, sm | np.int64(0x800000))
    se = np.where(sub_s, np.int64(-126 - 23), se - np.int64(127 + 23))
    d = xe - se  # 商 = xm/sm · 2^d
    # 量程裁剪到可精确整数化的区间：d>10 → 商≥512 直接饱和；d<-25 → 商<2^-24 → 0
    huge = d > 10
    tiny = d < -25
    dc = np.clip(d, -24, 10)
    num = xm << (dc + 24)  # ≤ 2^24 << 34 = 2^58，int64 安全
    den = sm << np.int64(24)  # ≤ 2^24 << 24 = 2^48
    q = num // den
    rem = num - q * den
    half = den // np.int64(2)
    up = (rem > half) | ((rem == half) & ((q & np.int64(1)) == np.int64(1)))  # RNE
    q = q + up.astype(np.int64)
    q = np.where(tiny, np.int64(0), q)
    q = np.where(huge, np.int64(1) << np.int64(40), q)  # 饱和由下游 clip 完成
    q = np.where(xsign.astype(bool), -q, q)
    return q


def _encode_row_int8(x_u16_row):
    """int8 行编码：rope 128B 位型直通 | nope 448B int8 | scale 14B | pad 18B(0)。

    x_u16_row 为 uint16 [512] bf16 位型；全程位视图保位（禁数值往返），f32
    中间值 = uint16 位型 <<16 解释为 float32（精确、无舍入）。NaN nope 时
    scale 传播为 NaN，q 的 NaN→int8 转换为契约未定义（仅要求不崩溃）。
    """
    row = np.zeros(INT8_ROW_BYTES, dtype=np.uint8)
    # rope 段：bf16 原始位小端直通（NaN/Inf/-0 位型原样保留）
    row[:INT8_ROPE_BYTES] = np.ascontiguousarray(
        x_u16_row[INT8_NOPE:], dtype="<u2"
    ).view(np.uint8)
    # nope 段：7 组 × 64 元素，f32 中间计算
    x_f32 = (
        (x_u16_row[:INT8_NOPE].astype(np.uint32) << np.uint32(16))
        .view(np.float32)
        .reshape(INT8_GROUPS, GROUP)
    )
    amax = np.max(np.abs(x_f32), axis=1)  # [7] f32，NaN 传播
    # 除法语义（非乘倒数）；amax==0 组 scale=1.0
    scale = np.where(amax == np.float32(0.0), np.float32(1.0), amax / np.float32(127.0))
    scale = np.ascontiguousarray(scale, dtype=np.float32)
    # 量化取整：数学真值 RNE（round(x/scale)，round-half-to-even），整数域
    # 精确计算（见 _rint_exact_ratio）。与 f32 除法+rint 的差异仅在商恰好落在
    # .5 边界的样本：f32 商的舍入可能偏离真值 <1ulp 使 RNE 方向相反；此处以
    # 真值为准（CP 决策：golden 语义由「f32 除法」修订为「数学真值 RNE」）。
    # NaN 输入：整数路径输出饱和值，契约未定义（SA-01 仅断言不崩溃）。
    q = _rint_exact_ratio(x_f32, np.broadcast_to(scale[:, None], x_f32.shape))
    q = np.clip(q, np.int64(-128), np.int64(127)).astype(np.int8)
    row[INT8_ROPE_BYTES:INT8_SCALE_OFF] = q.reshape(-1).view(np.uint8)
    # scale f32→bf16 单次舍入（RNE 位运算），小端写出
    row[INT8_SCALE_OFF:INT8_PAD_OFF] = np.ascontiguousarray(
        _f32_to_bf16_bits(scale), dtype="<u2"
    ).view(np.uint8)
    return row  # pad [590, 608) 保持 0


def _kv_compress_epilog_core_int8(cache, x, slot_mapping, quant_group_size=64):
    """int8 逐字节 golden：arch22 专用 int8 量化，608B 行按 slot 散写。

    slot<0 或 >=num_slots 的 token 均跳过（valid mask 语义）；
    行内 [608, headDim) 与未引用行保持 cache 原值。
    """
    if int(quant_group_size) != GROUP:
        raise ValueError(
            "kv_compress_epilog golden: quant_group_size must be 64 when "
            "quant_mode==1 (arch22), got %d" % int(quant_group_size)
        )
    out = _to_numpy(cache).copy()
    head_dim = out.shape[-1]
    if head_dim < INT8_ROW_BYTES:
        raise ValueError(
            "kv_compress_epilog golden: cache headDim(%d) must be >= 608 when "
            "quant_mode==1 (arch22)" % head_dim
        )
    x_np = _to_numpy(x)
    if x_np.dtype != BF16:
        x_np = x_np.astype(np.float32).astype(BF16)
    x_np = x_np.reshape(-1, x_np.shape[-1])  # [bs, d] bf16
    bs, d = x_np.shape
    if d != INT8_D:
        raise ValueError(
            "kv_compress_epilog golden: x last dim d(%d) must be 512 when "
            "quant_mode==1 (arch22)" % d
        )
    x_u16 = np.ascontiguousarray(x_np).view(np.uint16)  # bf16 位视图保位
    sm = _to_numpy(slot_mapping).reshape(-1).astype(np.int64)
    num_slots = out.size // head_dim
    out2d = out.reshape(-1, head_dim)
    for i in range(bs):
        slot = int(sm[i])
        if slot < 0 or slot >= num_slots:  # -1 及越界 slot 跳过（spec valid mask）
            continue
        out2d[slot, :INT8_ROW_BYTES] = _encode_row_int8(x_u16[i])
    return np.ascontiguousarray(out)


def _kv_compress_epilog_core(
    cache,
    x,
    slot_mapping,
    quant_group_size=64,
    quant_mode=1,
    round_scale=1,
    x_scale=1.0,
):
    quant_mode = int(quant_mode)
    if quant_mode not in (0, 1, 2):
        raise NotImplementedError(
            "kv_compress_epilog golden: quant_mode should be 0/1/2, got %d" % quant_mode
        )
    if quant_mode == 1 and _is_arch22_platform():
        return _kv_compress_epilog_core_int8(
            cache, x, slot_mapping, int(quant_group_size)
        )
    out = _to_numpy(cache).copy()
    head_dim = out.shape[-1]
    out2d = out.reshape(-1, head_dim)

    x_bf16 = _to_numpy(x)
    if x_bf16.dtype != BF16:
        x_bf16 = x_bf16.astype(np.float32).astype(BF16)
    x_bf16 = x_bf16.reshape(-1, x_bf16.shape[-1])  # [bs, d]
    x_f32 = x_bf16.astype(np.float32)  # 精确
    bs, d = x_f32.shape
    sm = _to_numpy(slot_mapping).reshape(-1).astype(np.int64)

    kv_cache_col = _kv_cache_col(d, quant_mode, int(quant_group_size))
    if kv_cache_col > head_dim:
        raise ValueError(
            "kv_compress_epilog golden: cache headDim(%d) must be >= kvCacheCol(%d)"
            % (head_dim, kv_cache_col)
        )

    for i in range(bs):
        slot = int(sm[i])
        if slot == -1:  # 仅 -1 跳过该 token
            continue
        if quant_mode == 2:
            enc = _encode_row_mode2(
                x_bf16[i], x_f32[i], int(quant_group_size), float(x_scale)
            )
        else:
            enc = _encode_row(x_bf16[i], x_f32[i], quant_mode, round_scale)
        out2d[slot, :kv_cache_col] = enc
    return np.ascontiguousarray(out)


# ---- mode5 (HiF4) / mode6 (HiF8)：arch35 尾轴量化（逐行编码）----
HIF_GROUP_ELE = 64  # HIF_GROUP_ELE_NUM（mode5 量化组大小）
HIF_GROUP_SCALE_BYTES = 4  # 每组 scale 槽字节数（mode5）
HIF_MAX_D = 8192

# HiF4 常量（fp4x2_e1m2 数据 + E6M2/E1M0 三层缩放）
E6M2_CONST_REC = 0.142578125  # bf16(0x3E12) ≈ 1/7：Ea = Vmax × 1/7
E6M2_MIN = 2.0**-48  # E6M2 最小正规值
E6M2_MAX = 1.5 * 2.0**15  # E6M2 最大有限值（1.75*2^15 为 NaN）
E6M2_OVF = 1.625 * 2.0**15  # RINT 中点：SF >= 该值时 Cast 落到 NaN 码 0xFF
E6M2_NAN_CODE = np.uint8(0xFF)  # 溢出组的 E6M2 字节
E8_THD = np.float32(4.0)  # Eb GE 阈值
E16_THD = np.float32(2.0)  # Ec GE 阈值
E6M2_M7_TABLE = np.array([0.0, 77.0, 43.0, 18.0])  # E6M2_REC 的 7-bit 尾数表
E1M2_STEP = 0.25  # fp4x2_e1m2 量化步长
E1M2_MAX_CODE = 7  # 幅值饱和码（1.75）

# HiF8 常量（码字语义见 _hif8_decode；0x6E/0x6F/0x80 为最大有限值/±Inf/NaN）
HIF8_MAX_CODE = np.uint8(0x6E)
HIF8_SIGN_BIT = np.uint8(0x80)
_HIF8_POS_VALUES = None
_HIF8_POS_CODES = None
_HIF56_MODE_NAMES = {
    "hif4": 5,
    "mode5": 5,
    "fp4x2_e1m2": 5,
    "hif8": 6,
    "mode6": 6,
    "hifloat8": 6,
}


def _quant_mode_int_any(quant_mode):
    """quant_mode -> int；兼容 mode5/6 的字符串别名，其余转交 _V2_quant_mode_int。"""
    if isinstance(quant_mode, str):
        key = quant_mode.strip().lower()
        if key in _HIF56_MODE_NAMES:
            return _HIF56_MODE_NAMES[key]
        return _V2_quant_mode_int(key)
    return int(quant_mode)


def _hif_rne_bf16(x):
    """FP32 -> BF16 值（RNE，返回仍为 FP32 容器但精确落在 BF16 网格）。

    对应 kernel 的 VF CAST_RINT b16：加 half-ulp 后截尾（含次正规，逐位精确）。
    """
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    upper = u >> np.uint32(16)
    bias = (upper & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u + bias) & np.uint32(0xFFFF0000)).view(np.float32)


def _hif8_decode(code):
    """HiF8 8-bit 码 -> 数值（float64）。对应 CANN Hif8ToFloatCommon。

    码字布局：bit7=sign；bit6..4 为变长前缀 D，决定指数/尾数宽度：
      D=000 & bit3=0 -> 次正规 2^(m-23)（0x00 是 +0）
      D=000 & bit3=1 -> 指数 0，尾数 3 bit（1.0..1.875）
      D=001          -> 指数 ±1，尾数 3 bit
      D=01           -> 指数 ±2/±3，尾数 3 bit
      D=10           -> 指数 ±4..±7，尾数 2 bit
      D=11           -> 指数 ±8..±15，尾数 1 bit
    注意指数位是符号-幅值，码字数值不单调（0x70..0x7F 是正的小值）；
    0x6F/0xEF 为 ±Inf，0x80 为 NaN。
    """
    code = int(code)
    if code == 0x00:
        return 0.0
    if code == 0x80:
        return float("nan")
    if code == 0x6F:
        return float("inf")
    if code == 0xEF:
        return float("-inf")
    sign = -1.0 if (code & 0x80) else 1.0
    body = code & 0x7F
    b6 = (body >> 6) & 0x1
    b5 = (body >> 5) & 0x1
    b4 = (body >> 4) & 0x1
    b3 = (body >> 3) & 0x1
    if b6 == 0 and b5 == 0 and b4 == 0:
        if b3 == 0:  # 次正规：value = 2^(m-23)，m=0 即 0x00（上面已特判）
            m = body & 0x7
            return sign * (2.0 ** (m - 23)) if m else 0.0
        exp_w, man_w = 0, 3
    elif b6 == 0 and b5 == 0:  # D=001
        exp_w, man_w = 1, 3
    elif b6 == 0 and b5 == 1:  # D=01
        exp_w, man_w = 2, 3
    elif b6 == 1 and b5 == 0:  # D=10
        exp_w, man_w = 3, 2
    else:  # D=11
        exp_w, man_w = 4, 1
    exp = 0
    if exp_w:
        raw = (body >> man_w) & ((1 << exp_w) - 1)
        exp_msb = (body >> (man_w + exp_w - 1)) & 0x1
        exp = raw | (1 << (exp_w - 1))
        if exp_msb:
            exp = -exp
    man = body & ((1 << man_w) - 1)
    return sign * (1.0 + man / float(1 << man_w)) * (2.0**exp)


def _hif8_tables():
    """构建"正幅值 -> 码字"最近邻查找表（一次性）。

    正值码字为 0x00..0x6E（0x6F=+Inf）与 0x70..0x7F（负指数小值），按数值升序排列。
    与 kernel Cast(SAT + CAST_ROUND=RNA) 对齐：取最近码字，平局取幅值更大者（远离 0）。
    """
    global _HIF8_POS_VALUES, _HIF8_POS_CODES
    if _HIF8_POS_VALUES is not None:
        return _HIF8_POS_VALUES, _HIF8_POS_CODES
    codes = np.array([c for c in range(0x80) if c != 0x6F], dtype=np.uint8)
    values = np.array([_hif8_decode(int(c)) for c in codes], dtype=np.float64)
    order = np.argsort(values, kind="stable")
    _HIF8_POS_VALUES = values[order].astype(np.float32)
    _HIF8_POS_CODES = codes[order]
    return _HIF8_POS_VALUES, _HIF8_POS_CODES


def _hif8_encode(y):
    """FP32 -> HiF8 码（uint8），按值最近邻 + RNA（平局远离零）。

    - NaN（全零组 0/0）-> 0x00（NPU Cast SAT 语义：NaN 归 +0，符号丢弃）
    - ±0 -> 0x00（HiF8 无 -0，0x80 是 NaN）
    - |y| >= 32768（含 Inf）-> 0x6E / 0xEE（SAT 饱和到最大有限值）
    """
    values, codes = _hif8_tables()
    y = np.ascontiguousarray(y, dtype=np.float32)
    ay = np.abs(y)
    idx = np.searchsorted(values, ay)
    lo = np.clip(idx - 1, 0, values.size - 1)
    hi = np.clip(idx, 0, values.size - 1)
    d_lo = ay - values[lo]
    d_hi = values[hi] - ay
    pick_hi = d_hi <= d_lo  # 平局取幅值更大者（RNA）
    out = codes[np.where(pick_hi, hi, lo)].astype(np.uint8)
    out = np.where(np.isnan(y), np.uint8(0x00), out)
    neg = (y < 0) & (out != np.uint8(0x00))
    return np.where(neg, out | HIF8_SIGN_BIT, out).astype(np.uint8)


def _hif4_e6m2_value(sf):
    """BF16 SF -> E6M2 量化值（f64），SAT 语义：钳到 [2^-48, 1.5*2^15] 后 RINT 到 4 档尾数。"""
    v = np.clip(np.asarray(sf, np.float64), E6M2_MIN, E6M2_MAX)
    e = np.floor(np.log2(v + 2.0**-1000))
    r = np.round(v * 2.0 ** (-e + 2.0))  # 1.00/1.25/1.50/1.75，round-half-even
    return r * 2.0 ** (e - 2.0)


def _hif4_e6m2_code(ea):
    """E6M2 值 -> 8-bit 码：code = (E+48)*4 | M2（E6M2 无符号，offset 48）。"""
    e = np.floor(np.log2(ea + 2.0**-1000))
    m2 = np.clip(np.round(ea * 2.0 ** (-e + 2.0) - 4.0), 0.0, 3.0)
    return (((e + 48.0).astype(np.int64) * 4) | m2.astype(np.int64)).astype(np.uint8)


def _hif4_e6m2_reciprocal(ea):
    """E6M2 值 -> 1/Ea（BF16）：ReciprocalCast<bf16, fp8_e6m2> 的查表。

    尾数 {1.0,1.25,1.5,1.75} 的倒数是 2^-E*{1, 1.6, 1.3333, 1.1428}，
    其 BF16 值尾数即 {0, 77, 43, 18}/128 的 7-bit 码。
    """
    e = np.floor(np.log2(ea + 2.0**-1000))
    m2 = np.clip(np.round(ea * 2.0 ** (-e + 2.0) - 4.0), 0.0, 3.0).astype(np.int64)
    m7 = E6M2_M7_TABLE[m2]
    e8 = np.where(m2 == 0, -e, -e - 1.0)
    return (1.0 + m7 * 2.0**-7) * 2.0**e8


def _hif4_e1m2_codes(y):
    """FP64 y（已除尽缩放）-> 4-bit fp4x2_e1m2 码：幅值 RNE 到 0.25 网格，饱和到 7，
    符号位独立保留（-0.0 -> 0x8），对应 CAST_RINT + DIST_PACK4_B32。"""
    # 溢出组 y=NaN：Cast 落 0 码（符号位 0）；显式转 0，避免非有限值转整型告警
    finite = np.isfinite(y)
    q = np.rint(np.abs(y) / E1M2_STEP)
    q = np.clip(np.where(finite, q, 0.0), 0.0, float(E1M2_MAX_CODE)).astype(np.uint8)
    sign = (np.signbit(y) & finite).astype(np.uint8) << np.uint8(3)
    return q | sign


def _encode_row_hif4(x_f32_row):
    """mode5 单行编码 -> (data d/2 B, scale (d/64)*4 B)。

    复算 kernel 的六个 VF 阶段：ComputeMaxPer4/Per8（组内 max）→ ComputeEa
    （E6M2 组 scale）→ ComputeTmpScale（Eb 每 8 元素 / Ec 每 4 元素标志）→
    ComputeOut（fp4x2_e1m2 数据）→ ComputeScale（4B scale 槽）。
    scale 槽字节布局：Byte0=E6M2 码，Byte1=Eb 8×1bit，Byte2/3=Ec 16×1bit。
    """
    d = x_f32_row.shape[0]
    g = d // HIF_GROUP_ELE
    xg = x_f32_row.reshape(g, HIF_GROUP_ELE)

    # ComputeMaxPer4 / ComputeMaxPer8：abs -> 4 元素 max -> 2 元素 max -> 组 max
    v16 = np.abs(xg).reshape(g, 16, 4).max(axis=-1)  # (g,16) 精确 BF16 值
    v8 = v16.reshape(g, 8, 2).max(axis=-1)  # (g,8)
    vmax = v8.max(axis=-1)  # (g,)

    # ComputeEa：bf16 Mul(Vmax, bf16(1/7)) -> Cast E6M2(SAT/RINT) -> code / ReciprocalCast
    sf = _hif_rne_bf16(vmax * np.float32(E6M2_CONST_REC))
    # 非有限 SF（Inf/NaN 输入，或溢出 SF >= 1.625*2^15）：Cast 落到 1.75*2^15（NaN 码
    # 0xFF），ReciprocalCast 得 NaN -> Eb/Ec 标志 0 -> Vin=NaN -> 数据 nibble 0，与
    # kernel 一致。
    nan_scale = ~np.isfinite(sf) | (sf >= E6M2_OVF)
    ea = _hif4_e6m2_value(np.where(nan_scale, np.float32(0.0), sf))
    ea_code = np.where(nan_scale, E6M2_NAN_CODE, _hif4_e6m2_code(ea)).astype(np.uint8)
    ea_rec = np.where(
        nan_scale, np.float32(np.nan), _hif4_e6m2_reciprocal(ea).astype(np.float32)
    )
    ea_rec_k = ea_rec[:, None]  # 按 group 广播到子块/元素维度

    # ComputeTmpScale：Eb(GE 4.0) / Ec(GE 2.0)，BF16 Mul + 2^-Eb/2^-Ec 精确幂缩放
    eb = _hif_rne_bf16(v8 * ea_rec_k) >= E8_THD  # (g,8)
    p8 = np.where(eb, np.float32(0.5), np.float32(1.0))
    p8_v16 = np.repeat(p8, 2, axis=-1)  # Eb 作用于 2 个相邻 micro-block
    ec = _hif_rne_bf16(_hif_rne_bf16(v16 * ea_rec_k) * p8_v16) >= E16_THD  # (g,16)
    de16 = ec.astype(np.int32) + np.repeat(eb.astype(np.int32), 2, axis=-1)
    de64 = np.repeat(de16, 4, axis=-1)  # (g,64)

    # ComputeOut：bf16 Mul(x, tmpScale=EaRec*2^-Eb*2^-Ec) -> Cast fp4x2_e1m2(RINT)
    y = _hif_rne_bf16(xg * ea_rec_k).astype(np.float64) * np.exp2(
        -de64.astype(np.float64)
    )
    nib = _hif4_e1m2_codes(y).reshape(g, HIF_GROUP_ELE // 2, 2)
    data = (nib[..., 0] | (nib[..., 1] << np.uint8(4))).reshape(d // 2)

    # ComputeScale：Byte0=E6M2, Byte1=Eb(bit i<->V8[i]), Byte2/3=Ec(bit i<->V16[i])
    bit = np.arange(8, dtype=np.uint16)
    eb_byte = np.bitwise_or.reduce((eb.astype(np.uint16) << bit), axis=-1).astype(
        np.uint8
    )
    ec_lo = np.bitwise_or.reduce((ec[:, :8].astype(np.uint16) << bit), axis=-1).astype(
        np.uint8
    )
    ec_hi = np.bitwise_or.reduce((ec[:, 8:].astype(np.uint16) << bit), axis=-1).astype(
        np.uint8
    )
    scale = np.stack([ea_code, eb_byte, ec_lo, ec_hi], axis=-1).reshape(g * 4)
    return data, scale


def _encode_row_hif8(x_f32_row, x_scale):
    """mode6 单行静态量化：y = x * x_scale（f32）-> clip ±32768 -> HiF8（SAT+RNA）。"""
    with np.errstate(invalid="ignore", over="ignore"):
        y = x_f32_row * np.float32(x_scale)
    y = np.clip(y, -HIF8_MAX, HIF8_MAX)  # NaN 保持 NaN，随后被 _hif8_encode 归 +0
    return _hif8_encode(y)


def _hif56_kv_compress_epilog_core(
    cache, x, slot_mapping, quant_mode, quant_group_size=64, x_scale=1.0
):
    """mode5/mode6 golden：逐行量化，只计算有效 slot 的 token 并散写 cache。

    slot<0 或越界的 token 直接跳过（不参与量化），与 Mx golden（mode0/1/2）
    "只计算有效行" 的结构一致；kernel 侧同样在搬入时丢弃无效行。

    layout1（cache 2D）：行落点 slot*rowStride，写行首 bundle 字节，尾部保留；
    layout2（cache 4D [B,S,1,C]）：落点 block*blockStride + pos*bundle，
    blockStride = S*C（连续布局）。未引用字节保持原值。
    """
    mode = int(quant_mode)
    if mode == 5:
        if int(quant_group_size) != HIF_GROUP_ELE:
            raise ValueError(
                "kv_compress_epilog golden: quant_group_size must be 64 when "
                "quant_mode==5 (hif4), got %d" % int(quant_group_size)
            )
        if float(x_scale) != 1.0:
            raise ValueError(
                "kv_compress_epilog golden: x_scale must be 1.0 when quant_mode==5 "
                "(hif4), got %s" % x_scale
            )
    cache_np = _to_numpy(cache)
    if cache_np.dtype.itemsize != 1:
        raise TypeError(
            "kv_compress_epilog golden: mode5/6 cache element must be 1 byte, got %s"
            % cache_np.dtype
        )
    out = np.ascontiguousarray(cache_np).view(np.uint8).copy()

    x_np = _to_numpy(x)
    if x_np.ndim < 1:
        raise ValueError(
            "kv_compress_epilog golden: x must have at least 1 dim, got shape %s"
            % (x_np.shape,)
        )
    x_f32 = x_np.astype(np.float32)  # 输入已是 bf16 值，转 f32 无损
    d = int(x_f32.shape[-1])
    if d <= 0 or d > HIF_MAX_D:
        raise ValueError(
            "kv_compress_epilog golden: d=%d out of range (0, %d]" % (d, HIF_MAX_D)
        )
    if mode == 5 and d % HIF_GROUP_ELE != 0:
        raise ValueError(
            "kv_compress_epilog golden: d=%d must be a multiple of 64 for "
            "quant_mode=5 (hif4)" % d
        )
    x2 = np.ascontiguousarray(x_f32).reshape(-1, d)
    bs = int(x2.shape[0])
    sm = _to_numpy(slot_mapping).reshape(-1).astype(np.int64)
    if sm.size != bs:
        raise ValueError(
            "kv_compress_epilog golden: slot_mapping size %d != token count %d"
            % (sm.size, bs)
        )

    data_col = d // 2 if mode == 5 else d
    scale_col = (d // HIF_GROUP_ELE) * HIF_GROUP_SCALE_BYTES if mode == 5 else 0
    bundle = data_col + scale_col

    def _encode(i):
        """第 i 行量化：返回 (data, scale)；mode6 无 scale 段，scale 为 None。"""
        if mode == 5:
            return _encode_row_hif4(x2[i])
        return _encode_row_hif8(x2[i], float(x_scale)), None

    if out.ndim == 4:
        b, s, one, c = out.shape
        if one != 1:
            raise ValueError(
                "kv_compress_epilog golden: layout2 cache dim2 must be 1, got %d" % one
            )
        if b <= 0 or s <= 0 or c <= 0:
            raise ValueError(
                "kv_compress_epilog golden: layout2 cache dims must be positive, "
                "got %s" % (out.shape,)
            )
        if c < bundle:
            raise ValueError(
                "kv_compress_epilog golden: layout2 cache row width %d < token "
                "bundle %d" % (c, bundle)
            )
        rows = out.reshape(b, s * c)
        num_slots = b * s
    elif out.ndim == 2:
        n_rows, row_stride = out.shape
        if row_stride < bundle:
            raise ValueError(
                "kv_compress_epilog golden: cache row width %d < required %d "
                "(data %d + scale %d)" % (row_stride, bundle, data_col, scale_col)
            )
        num_slots = n_rows
    else:
        raise ValueError(
            "kv_compress_epilog golden: cache must be 2D or 4D, got shape %s"
            % (out.shape,)
        )

    # 单遍：逐行读 slot，无效 token 直接跳过，不参与量化
    for i in range(bs):
        slot = int(sm[i])
        if slot < 0 or slot >= num_slots:
            continue
        data, scale = _encode(i)
        if out.ndim == 4:
            bi, pos = divmod(slot, s)
            base = pos * bundle
            rows[bi, base : base + data_col] = data
            if scale is not None:
                rows[bi, base + data_col : base + bundle] = scale
        else:
            out[slot, :data_col] = data
            if scale is not None:
                out[slot, data_col : data_col + scale_col] = scale
    return np.ascontiguousarray(out)


_V2_QUANT_MODE_NAMES = {
    "fp8_bf16": 0,
    "fp8_e8m0": 1,
    "hifloat8_fp4": 2,
    "nope_rope_fp8_bf16": 3,
    "nope_rope_fp4_bf16": 4,
    "nope_rope_fp4_e8m0": 7,
    "nope_rope_fp8_e8m0": 8,
}


def _V2_quant_mode_int(quant_mode):
    if isinstance(quant_mode, str):
        return _V2_QUANT_MODE_NAMES[quant_mode.strip().lower()]
    return int(quant_mode)


def _V2_make_slots(cache, x, slot_mapping):
    """mode 3/4 的 slot 生成：2D cache 按行、4D cache 按 blockNum*blockSize。"""
    bs = int(np.prod(tuple(x.shape[:-1])))
    if cache.ndim == 4:
        num_slots = int(cache.shape[0] * cache.shape[1])
    else:
        num_slots = int(cache.shape[0])
    if bs > num_slots:
        raise ValueError(
            "kv_compress_epilog: bs (%d) must not exceed numSlots (%d)"
            % (bs, num_slots)
        )
    slots = np.arange(bs, dtype=np.int64) * num_slots // bs
    if bs > 1:
        slots[-1] = -1
    if hasattr(slot_mapping, "copy_"):
        import torch

        slot_mapping.copy_(
            torch.as_tensor(
                slots, dtype=slot_mapping.dtype, device=slot_mapping.device
            ).reshape(slot_mapping.shape)
        )
        return (cache, x, slot_mapping)
    slot_data = slots.astype(slot_mapping.dtype).reshape(slot_mapping.shape)
    slot_mapping[...] = slot_data
    return (cache, x, slot_data)


_V2_BF16 = None
_V2_F8E4M3 = None
_V2_F8E5M2 = None
_V2_DTYPES_READY = False
_V2_FP8_E4M3_MAX = np.float32(448.0)
_V2_FP8_E5M2_MAX = np.float32(57344.0)
_V2_EPS = np.float32(1e-4)
_V2_GROUP = 32
_V2_GROUP16 = 16
_V2_LEGAL_COMBOS = {(3, 32), (4, 32), (4, 16)}
_V2_BF16_NAN_BITS = np.uint16(0x7F81)  # KCEV2_BF16_NAN
_V2_BF16_EXP_MASK = np.uint16(0x7F80)
_V2_FP4_E2M1_MAX_EXP_FIELD = 2  # 0x0100 >> 7


def _V2_ensure_dtypes():
    """Lazily import ml_dtypes (bf16 + fp8 views)."""
    global _V2_BF16, _V2_F8E4M3, _V2_F8E5M2, _V2_DTYPES_READY
    if _V2_DTYPES_READY:
        return
    try:
        import ml_dtypes
    except ImportError as e:
        raise RuntimeError(
            "kv_compress_epilog_v2 golden needs ml_dtypes (pip3 install ml-dtypes)"
        ) from e
    _V2_BF16 = ml_dtypes.bfloat16
    _V2_F8E4M3 = ml_dtypes.float8_e4m3fn
    _V2_F8E5M2 = ml_dtypes.float8_e5m2
    _V2_DTYPES_READY = True


def _V2_to_numpy(t):
    """Materialise a (possibly strided torch) tensor as contiguous numpy,
    preserving raw bits for sub-byte / fp8 dtypes."""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and isinstance(t, torch.Tensor):
        tc = t.detach().cpu().contiguous()
        if tc.dtype == torch.bfloat16:
            return tc.view(torch.uint16).numpy().view(_V2_BF16)
        if str(tc.dtype) in ("torch.float8_e4m3fn",):
            return tc.view(torch.uint8).numpy().view(_V2_F8E4M3)
        if str(tc.dtype) in ("torch.float8_e5m2",):
            return tc.view(torch.uint8).numpy().view(_V2_F8E5M2)
        if tc.dtype == torch.uint8:
            return tc.numpy()
        if tc.dtype in (torch.int32, torch.int64):
            return tc.numpy()
        raise TypeError("unsupported tensor dtype: %s" % tc.dtype)
    if (
        isinstance(t, np.ndarray)
        and _V2_BF16 is not None
        and t.dtype != _V2_BF16
        and t.dtype.itemsize == 2
    ):
        # TTK npy 通道可能以 2 字节 void/uint16 传 bf16，按原始位视图解释。
        return np.ascontiguousarray(t).view(np.uint16).view(_V2_BF16)
    return np.ascontiguousarray(t)


def _V2_as_uint8_2d(cache_np):
    """[N, col] cache in any supported element dtype -> uint8 view of same shape."""
    if cache_np.dtype == np.uint8:
        return cache_np
    item = cache_np.dtype.itemsize
    if item != 1:
        raise TypeError("cache element must be 1 byte, got %s" % cache_np.dtype)
    return cache_np.view(np.uint8)


def _V2_fp8_type(cache_np):
    """fp8 element type + qmax of the cache tensor."""
    dt = str(cache_np.dtype)
    if "e5m2" in dt:
        return _V2_F8E5M2, _V2_FP8_E5M2_MAX
    if "e4m3" in dt:
        return _V2_F8E4M3, _V2_FP8_E4M3_MAX
    raise TypeError("mode-3 cache dtype must be float8_e4m3fn/float8_e5m2, got %s" % dt)


def _V2_round_scale_pow2_v2(s_f32):
    """Replicate VFProcessMxFp8 roundScale (f32 pow2-round-up bit arithmetic).

    e=(bits>>23)&0xFF; m=bits&0x7FFFFF; u=e-127+(m!=0); bits=(u+127)<<23.
    (u+127)==256 sets the sign bit (int32 shift) -> -0.0f. Only reachable for
    non-finite s (NaN amax); normal scales stay powers of two.
    """
    bits = np.ascontiguousarray(s_f32, dtype=np.float32).view(np.uint32)
    e = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
    m = (bits & np.uint32(0x7FFFFF)).astype(np.int64)
    u = e - 127 + (m != 0).astype(np.int64)
    newbits = ((u + 127) << 23) & np.int64(0xFFFFFFFF)
    return newbits.astype(np.uint32).view(np.float32)


def _V2_encode_mxfp8_row(x_f32_row, d, fp8_dt, fp8_max, round_scale, group=_V2_GROUP):
    """One row of MXFP8: returns (data bytes [d], scale bits [G] uint16)."""
    g = d // group
    data = np.zeros(d, dtype=np.uint8)
    scales = np.zeros(g, dtype=np.uint16)
    # 冻结契约：scale 必须用"乘倒数"计算（amax * (1/fp8_max)），与 kernel VF 行为位级一致；
    # 勿改成 amax / fp8_max —— 两种写法在浮点下可差 1 bit，导致边界数值（如 431.99997）比对翻转。
    coeff = np.float32(1.0) / np.float32(fp8_max)
    for gi in range(g):
        blk = x_f32_row[gi * group : (gi + 1) * group]
        amax = np.float32(np.abs(blk).max()) if blk.size else np.float32(0.0)
        s = np.maximum(amax, _V2_EPS) * coeff
        if round_scale:
            s = _V2_round_scale_pow2_v2(s)
        s = np.asarray(s, dtype=np.float32).reshape(())  # normalise to 0-d scalar
        q = np.asarray(blk / s, dtype=np.float32)
        q = np.clip(q, np.float32(-fp8_max), np.float32(fp8_max))
        data[gi * group : gi * group + blk.shape[0]] = (
            np.asarray(q, np.float32).astype(fp8_dt).view(np.uint8)
        )
        if np.isnan(s):
            scales[gi] = np.uint16(0x7FFF)
        else:
            scales[gi] = np.float32(s).astype(_V2_BF16).view(np.uint16)
    return data, scales


_V2_FP4_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def _V2_fp4_rne_codes(q_f32):
    """RNE codes (0..15) for fp4_e2m1. NaN -> +0 (code 0); -0 -> 0x8.

    Magnitude grid {0,.5,1,1.5,2,3,4,6}; ties at midpoints resolve to the
    even code (RNE). Values above 6 saturate to 6 (code 7).
    """
    sign = (q_f32.view(np.uint32) >> np.uint32(31)).astype(np.uint8)
    nan = np.isnan(q_f32)
    a = np.where(nan, np.float32(0.0), np.abs(q_f32)).astype(np.float32)
    idx = np.searchsorted(_V2_FP4_MIDS, a, side="left").astype(np.uint8)
    tie = (a[:, None] == _V2_FP4_MIDS[None, :]).any(axis=1)
    code = np.where(tie & (idx % 2 == 1), idx + np.uint8(1), idx).astype(np.uint8)
    code = np.minimum(code, np.uint8(7))
    return (code | (sign << np.uint8(3))).astype(np.uint8)


def _V2_encode_mxfp4_row(x_bf16_bits_row, d, group=_V2_GROUP):
    """One row of MXFP4 (g32 or g16): returns (packed data bytes [d/2],
    scale bits [G] uint16). Numerics identical per group; only the group
    size differs (frozen from VFProcessMxFp4Group16VF)."""
    g = d // group
    nib = np.zeros(d, dtype=np.uint8)
    scales = np.zeros(g, dtype=np.uint16)
    for gi in range(g):
        blk_bits = np.ascontiguousarray(x_bf16_bits_row[gi * group : (gi + 1) * group])
        e_field = ((blk_bits >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
        e_max = int(e_field.max())
        finite = e_max != 0xFF
        nonzero = e_max != 0
        e_c = (
            e_max if e_max > _V2_FP4_E2M1_MAX_EXP_FIELD else _V2_FP4_E2M1_MAX_EXP_FIELD
        )
        shared_field = e_c - _V2_FP4_E2M1_MAX_EXP_FIELD
        if not finite:
            scale_bits = np.uint16(_V2_BF16_NAN_BITS)
            hs_bits = np.uint16(_V2_BF16_NAN_BITS)
        elif not nonzero:
            scale_bits = np.uint16(0x0000)
            hs_bits = np.uint16(0x0000)
        else:
            scale_bits = np.uint16((shared_field << 7) & 0xFFFF)
            hs_bits = np.uint16((0x7F00 - (shared_field << 7)) & 0xFFFF)
        scales[gi] = scale_bits
        if not finite:
            nib[gi * group : (gi + 1) * group] = 0  # x * NaN = NaN -> CAST_RINT -> +0
        else:
            hs_val = (
                np.array([hs_bits], dtype=np.uint16)
                .view(_V2_BF16)
                .astype(np.float32)[0]
            )
            blk_f32 = blk_bits.view(_V2_BF16).astype(np.float32)
            q = (blk_f32 * np.float32(hs_val)).astype(np.float32)  # pow2 mul: exact
            nib[gi * group : (gi + 1) * group] = _V2_fp4_rne_codes(q)
    packed = (nib[0::2] | (nib[1::2] << np.uint8(4))).astype(np.uint8)
    return packed, scales


def _V2_torch_scale_bytes(scale_bits):
    """[T, G] int32 scale bit patterns -> [T, 2G] uint8 little-endian bytes."""
    import torch

    lo = (scale_bits & 0xFF).to(torch.uint8)
    hi = ((scale_bits >> 8) & 0xFF).to(torch.uint8)
    return torch.stack((lo, hi), dim=-1).reshape(scale_bits.shape[0], -1)


def _V2_torch_mxfp8(x_bf16, group, fp8_dtype, fp8_max, round_scale):
    """Torch implementation of MXFP8 row quantization (mode 3)."""
    import torch

    t, d = x_bf16.shape
    g = d // group
    x = x_bf16.reshape(t, g, group).to(torch.float32)
    amax = x.abs().amax(dim=-1)
    s = torch.clamp(amax, min=float(_V2_EPS)) * (1.0 / float(fp8_max))
    if round_scale:
        bits = s.contiguous().view(torch.int32)
        e = (bits >> 23) & 0xFF
        m = bits & 0x7FFFFF
        u = e - 127 + (m != 0).to(torch.int32)
        s = ((u + 127) << 23).view(torch.float32)
    q = torch.clamp(x / s.unsqueeze(-1), -float(fp8_max), float(fp8_max))
    data = q.reshape(t, d).to(fp8_dtype).view(torch.uint8)
    scale_bits = s.to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32)
    return data, _V2_torch_scale_bytes(scale_bits)


_V2_TORCH_MXFP8_COMPILED = None


def _V2_torch_mxfp8_cuda(*args):
    global _V2_TORCH_MXFP8_COMPILED
    if _V2_TORCH_MXFP8_COMPILED is None:
        import torch

        _V2_TORCH_MXFP8_COMPILED = torch.compile(_V2_torch_mxfp8, dynamic=True)
    return _V2_TORCH_MXFP8_COMPILED(*args)


def _V2_torch_mxfp4(x_bf16, group):
    """Torch implementation of packed MXFP4 row quantization (mode 4)."""
    import torch

    t, d = x_bf16.shape
    g = d // group
    xb = x_bf16.contiguous().view(torch.uint16)
    xg = xb.reshape(t, g, group)
    e_field = (xg.to(torch.int32) >> 7) & 0xFF
    e_max = e_field.amax(dim=-1)
    finite = e_max != 0xFF
    nonzero = e_max != 0
    e_c = torch.maximum(e_max, torch.full_like(e_max, _V2_FP4_E2M1_MAX_EXP_FIELD))
    shared = e_c - _V2_FP4_E2M1_MAX_EXP_FIELD
    scale_bits = (shared << 7) & 0xFFFF
    hs_bits = (0x7F00 - (shared << 7)) & 0xFFFF
    zero_bits = torch.zeros_like(scale_bits)
    nan_bits = torch.full_like(scale_bits, _V2_BF16_NAN_BITS)
    scale_bits = torch.where(
        finite, torch.where(nonzero, scale_bits, zero_bits), nan_bits
    )
    hs_bits = torch.where(finite, torch.where(nonzero, hs_bits, zero_bits), nan_bits)

    hs = hs_bits.to(torch.uint16).contiguous().view(torch.bfloat16).to(torch.float32)
    q = x_bf16.reshape(t, g, group).to(torch.float32) * hs.unsqueeze(-1)
    abs_q = q.abs()
    abs_q = torch.where(torch.isnan(q), torch.zeros_like(abs_q), abs_q)
    mids = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=q.device
    )
    idx = torch.searchsorted(mids, abs_q, right=False)
    tie = (abs_q.unsqueeze(-1) == mids).any(dim=-1)
    code = torch.where(tie & (idx % 2 == 1), idx + 1, idx).clamp(max=7)
    sign = (q.contiguous().view(torch.int32) >> 31) & 1
    code = (code | (sign << 3)).to(torch.uint8)
    code = torch.where(finite.unsqueeze(-1), code, torch.zeros_like(code))
    nib = code.reshape(t, d)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
    return packed, _V2_torch_scale_bytes(scale_bits)


def _V2_layout(d, quant_mode, group=_V2_GROUP):
    """Host tiling layout for layout1: no padding, written row = data + scale.
    group in {32, 16} (mode4 only for 16)."""
    g = d // group
    data_col = d if quant_mode == 3 else d // 2
    concat = data_col + g * 2
    return g, data_col, concat, concat, 0


def _V2_layout2_params(d, quant_mode, group):
    """Layout2 token bundle geometry (r8 interleaved):
    (data_col, scale_bytes, token_stride). token_stride = data_col +
    scale_bytes exactly; there is no per-scale padding any more."""
    data_col = d if quant_mode == 3 else d // 2
    scale_bytes = 2 * (d // group)
    token_stride = data_col + scale_bytes
    return data_col, scale_bytes, token_stride


def _V2_kv_compress_core(
    cache,
    x,
    slot_mapping,
    quant_group_size=32,
    quant_mode=3,
    round_scale=True,
    x_scale=1.0,
):
    """Compute the in-place updated cache. Returns cache in its original dtype.

    cache 2D -> layout1: row = [data|scale], no padding, tail preserved.
    cache 4D [B, S, 1, C] -> layout2 paged (r8): interleaved per-token
    [data|scale] bundles, block_stride addressing (0 -> S*C contiguous).
    """
    _V2_ensure_dtypes()
    quant_mode = int(quant_mode)
    quant_group_size = int(quant_group_size)
    round_scale = bool(round_scale) and int(round_scale) != 0
    if (quant_mode, quant_group_size) not in _V2_LEGAL_COMBOS:
        raise ValueError(
            "invalid quant_mode and quant_group_size combination, got "
            "(%d, %d); supported combinations are (3,32), (4,32), and (4,16)."
            % (quant_mode, quant_group_size)
        )
    if quant_mode not in (3, 4):  # defensive; covered by _V2_LEGAL_COMBOS
        raise ValueError("quant_mode must be 3 or 4, got %s" % quant_mode)

    cache_np = _V2_to_numpy(cache)
    x_np = _V2_to_numpy(x)
    sm = np.asarray(_V2_to_numpy(slot_mapping)).reshape(-1).astype(np.int64)

    if cache_np.ndim not in (2, 4):
        raise ValueError("cache must be 2D or 4D, got rank %d" % cache_np.ndim)
    if x_np.dtype != _V2_BF16 and x_np.dtype.itemsize == 2:
        # TTK npy 通道下 bfloat16 以 2 字节 void dtype 传入，按位转回 bf16
        x_np = np.ascontiguousarray(x_np).view(np.uint16).view(_V2_BF16)
    if x_np.dtype != _V2_BF16:
        raise TypeError("x must be bfloat16, got %s" % x_np.dtype)
    T, d = x_np.shape
    x_bits = np.ascontiguousarray(x_np).view(np.uint16)
    if d % quant_group_size != 0:
        raise ValueError(
            "d=%d not divisible by quant_group_size=%d" % (d, quant_group_size)
        )
    if d > 8192:
        raise ValueError("d=%d exceeds the 8192 limit" % d)
    # d%128 约束（v1.12）：与算子 tiling 层同拒非法输入，勿删——非法 d 应被拦截而非参与比对。
    if d % 128 != 0:
        raise ValueError("d=%d must be a multiple of 128 when quant_mode is 3/4" % d)

    if cache_np.ndim == 4:
        return _V2_core_layout2(
            cache_np, x_bits, sm, d, T, quant_group_size, quant_mode, round_scale
        )

    cache_u8 = _V2_as_uint8_2d(cache_np).copy()
    n_rows, row_stride = cache_u8.shape

    g, data_col, concat, kv_col, pad = _V2_layout(d, quant_mode, quant_group_size)
    if row_stride < concat:
        raise ValueError("cache row width %d < required %d" % (row_stride, concat))

    fp8_dt, fp8_max = (None, None)
    if quant_mode == 3:
        fp8_dt, fp8_max = _V2_fp8_type(cache_np)

    for i in range(T):
        slot = int(sm[i])
        if slot < 0 or slot >= n_rows:
            continue
        if quant_mode == 3:
            x_f32_row = x_bits[i].view(_V2_BF16).astype(np.float32)
            data, scales = _V2_encode_mxfp8_row(
                x_f32_row, d, fp8_dt, fp8_max, round_scale, quant_group_size
            )
        else:
            data, scales = _V2_encode_mxfp4_row(x_bits[i], d, quant_group_size)
        row = cache_u8[slot]
        row[0:data_col] = data
        row[data_col:concat] = scales.view(np.uint8)
        # bytes in [concat, row_stride) intentionally preserved (no padding)
    # return in the original cache dtype view
    if cache_np.dtype == np.uint8:
        return cache_u8
    return cache_u8.view(cache_np.dtype)


def _V2_core_layout2(
    cache_np, x_bits, sm, d, T, quant_group_size, quant_mode, round_scale
):
    """Layout2 paged write (r8 interleaved). Models the flat backing buffer
    with the given block stride, applies per-token [data|scale] bundle writes,
    returns the 4D view.

    Contract frozen from op_host/kv_compress_epilog_v2_tiling_arch35.cpp and
    op_kernel/kv_compress_epilog_v2_layout2.h (interleaved redesign):
        block layout: |data0|scale0|data1|scale1|...|tail|
        token_base = bi*bs + p*tokenStride;
        value_off = token_base;  scale_off = token_base + dataCol;
        scale writes exactly scaleBytes (no padding zero);
        tail/gaps/unhit/out-of-range slots preserved; slot range [0, B*S).
    """
    B, S, head, C = cache_np.shape
    if head != 1:
        raise ValueError("layout2 cache dim2 must be 1, got %d" % head)
    if B <= 0 or S <= 0 or C <= 0:
        raise ValueError("layout2 cache dims must be positive")
    data_col, scale_bytes, token_stride = _V2_layout2_params(
        d, quant_mode, quant_group_size
    )
    bs = S * C  # 连续块：blockStride 由 tiling 从 storage shape 派生（= S*C）
    if C < token_stride:
        raise ValueError(
            "layout2 cache row width must be at least %d, got %d" % (token_stride, C)
        )
    # blockStride 只要求 >= S*C；32B 对齐为建议值，不再强制。
    n_rows = B * S

    cache_u8 = np.ascontiguousarray(cache_np).view(np.uint8)
    flat = np.zeros(B * bs, dtype=np.uint8)
    view_rows = cache_u8.reshape(B, S * C)
    for bi in range(B):
        flat[bi * bs : bi * bs + S * C] = view_rows[bi]

    fp8_dt, fp8_max = (None, None)
    if quant_mode == 3:
        fp8_dt, fp8_max = _V2_fp8_type(cache_np)

    for i in range(T):
        slot = int(sm[i])
        if slot < 0 or slot >= n_rows:
            continue
        bi, p = divmod(slot, S)
        base = bi * bs
        if quant_mode == 3:
            x_f32_row = x_bits[i].view(_V2_BF16).astype(np.float32)
            data, scales = _V2_encode_mxfp8_row(
                x_f32_row, d, fp8_dt, fp8_max, round_scale, quant_group_size
            )
        else:
            data, scales = _V2_encode_mxfp4_row(x_bits[i], d, quant_group_size)
        token_base = base + p * token_stride
        flat[token_base : token_base + data_col] = data
        soff = token_base + data_col
        flat[soff : soff + scale_bytes] = scales.view(np.uint8)
    out = np.empty((B, S, 1, C), dtype=np.uint8)
    out_rows = out.reshape(B, S * C)
    for bi in range(B):
        out_rows[bi] = flat[bi * bs : bi * bs + S * C]
    if cache_np.dtype == np.uint8:
        return out
    return out.view(cache_np.dtype)


def _full_row_fp_e8m0_quantize_torch(x, dtype, mode, group):
    """Quantize BF16 rows and return packed data and scale bytes on the input device."""
    import torch

    fp4 = mode == 7
    if group not in ((32,) if fp4 else (32, 128)):
        raise ValueError(f"unsupported quant_group_size={group} for quant_mode={mode}")
    if fp4:
        if dtype != torch.uint8:
            raise TypeError("mode 7 requires uint8 cache")
        max_value, floor, inf_scale = 6.0, 6.0 * 2.0**-126, 253
    elif dtype == torch.float8_e4m3fn:
        max_value, floor, inf_scale = 448.0, 1e-4, 247
    elif dtype == torch.float8_e5m2:
        max_value, floor, inf_scale = 57344.0, 1e-4, 240
    else:
        raise TypeError("mode 8 requires float8_e4m3fn or float8_e5m2 cache")

    tokens, dim = x.shape
    groups = x.contiguous().float().view(tokens, dim // group, group)
    amax = groups.abs().amax(dim=-1)
    # Compute ceil(log2(ratio)) without rounding an exact power up when
    # CUDA log2 returns a value just above the integer boundary.
    safe_amax = amax.double().clamp_min(floor)
    exponent = torch.round(torch.log2(safe_amax / max_value))
    exponent = exponent + (safe_amax > torch.exp2(exponent) * max_value)
    # Ascend assigns consecutive E8M0 codes to Inf and NaN groups.
    scales = torch.where(amax.isinf(), inf_scale, exponent + 127)
    scales = torch.where(amax.isnan(), inf_scale + 1, scales)
    inverse = torch.exp2(127 - scales).float()
    if fp4:
        inverse = torch.where(amax.isnan(), 0.0, inverse)
    normalized = (groups * inverse.unsqueeze(-1)).reshape(tokens, dim)

    if fp4:
        # E2M1 ties go to the even code. NaN maps to +0, including its sign.
        mag = normalized.abs()
        codes = (mag > 0.25).to(torch.uint8)
        for midpoint in (0.75, 1.75, 3.5):
            codes += mag >= midpoint
        for midpoint in (1.25, 2.5, 5.0):
            codes += mag > midpoint
        codes += (
            torch.logical_and(normalized.signbit(), ~normalized.isnan()).to(torch.uint8)
            * 8
        )
        data = codes[:, ::2] + 16 * codes[:, 1::2]
    else:
        # Round in units of the local FP8 spacing. Subnormals use the
        # smallest normal exponent. A mantissa carry advances the exponent.
        e5m2 = dtype == torch.float8_e5m2
        bias, steps = (15, 4) if e5m2 else (7, 8)
        mag = normalized.abs()
        exp = torch.floor(torch.log2(mag.clamp_min(2.0 ** (1 - bias))))
        spacing = torch.exp2(exp) / steps
        codes = (exp + bias - 1) * steps + torch.round(mag / spacing)
        codes += normalized.signbit().float() * 128
        if e5m2:
            infinity = torch.where(normalized.signbit(), 252.0, 124.0)
            codes = torch.where(mag >= 61440.0, infinity, codes)
        else:
            codes = torch.where(mag > 464.0, 127.0, codes)
        data = torch.where(mag.isnan(), 127.0, codes).to(torch.uint8)

    return data, scales.to(torch.uint8)


_FULL_ROW_FP_E8M0_COMPILED = None


def _full_row_fp_e8m0_torch(cache, x, slot_mapping, mode, group):
    """Keep data-dependent slot selection outside the compiled quantization graph."""
    import torch

    global _FULL_ROW_FP_E8M0_COMPILED
    quantize = _full_row_fp_e8m0_quantize_torch
    if x.is_cuda:
        if _FULL_ROW_FP_E8M0_COMPILED is None:
            _FULL_ROW_FP_E8M0_COMPILED = torch.compile(
                quantize, dynamic=True, fullgraph=True
            )
        quantize = _FULL_ROW_FP_E8M0_COMPILED
    data, scales = quantize(x, cache.dtype, mode, group)

    # 4D rows store eight data records followed by their eight scale records.
    per_row = 8 if cache.dim() == 4 else 1
    rows = cache.view(torch.uint8).view(-1, cache.size(-1))
    data_end = per_row * data.size(1)
    data_rows = rows[:, :data_end].view(len(rows), per_row, data.size(1))
    scale_rows = rows[:, data_end:].view(len(rows), per_row, scales.size(1))
    valid = torch.where((slot_mapping >= 0) & (slot_mapping < len(rows) * per_row))[0]
    slots = slot_mapping[valid].long()
    row, sub = slots // per_row, slots % per_row
    data_rows[row, sub] = data[valid]
    scale_rows[row, sub] = scales[valid]
    return [cache]


class KvCompressEpilogThirdPartyTorch:
    """Torch GPU reference for modes 3/4/7/8, used by TTK --xpu-perf."""

    def __call__(
        self,
        cache=None,
        x=None,
        slot_mapping=None,
        quant_group_size=64,
        quant_mode=1,
        round_scale=True,
        x_scale=1.0,
        **kwargs,
    ):
        import torch

        # ACLNN binds C header names, GEIR and E2E bind snake_case names.
        cache = kwargs.pop("cacheRef", cache)
        slot_mapping = kwargs.pop("slotMapping", slot_mapping)
        quant_group_size = kwargs.pop("quantGroupSize", quant_group_size)
        quant_mode = kwargs.pop("quantMode", quant_mode)
        round_scale = kwargs.pop("roundScale", round_scale)
        x_scale = kwargs.pop("xScale", x_scale)
        cache_dtype = kwargs.pop("cache_dtype", kwargs.pop("cacheDtype", ""))
        mode = _V2_quant_mode_int(quant_mode)
        if mode in (7, 8):
            if not round_scale or float(x_scale) != 1.0:
                raise ValueError("modes 7/8 require round_scale=True and x_scale=1.0")
            return _full_row_fp_e8m0_torch(
                cache, x, slot_mapping, mode, int(quant_group_size)
            )
        if mode not in (3, 4):
            raise NotImplementedError(
                "third_party torch reference currently supports quant_mode 3/4/7/8, got %d"
                % mode
            )
        if float(x_scale) != 1.0:
            raise ValueError("x_scale must be 1.0 when quant_mode is 3/4")
        group = int(quant_group_size)
        round_scale = bool(round_scale) and int(round_scale) != 0
        d = int(x.shape[-1])
        x2 = x.reshape(-1, d).contiguous()
        slots = slot_mapping.reshape(-1)
        if mode == 3:
            if cache.dtype == torch.uint8:
                if "e5m2" in str(cache_dtype):
                    cache = cache.view(torch.float8_e5m2)
                elif "e4m3" in str(cache_dtype) or cache_dtype:
                    cache = cache.view(torch.float8_e4m3fn)
                else:
                    raise TypeError("mode-3 cache must be float8_e4m3fn/float8_e5m2")
            fp8_max = 57344.0 if "e5m2" in str(cache.dtype) else 448.0
            if x2.is_cuda:
                data, scale_bytes = _V2_torch_mxfp8_cuda(
                    x2, group, cache.dtype, fp8_max, round_scale
                )
            else:
                data, scale_bytes = _V2_torch_mxfp8(
                    x2, group, cache.dtype, fp8_max, round_scale
                )
        else:
            if cache.dtype != torch.uint8:
                raise TypeError("mode-4 cache must be uint8")
            if x2.is_cuda:
                try:
                    from torch._vendor.quack.mx_utils import to_mxfp4_compiled
                except ImportError:
                    data, scale_bytes = _V2_torch_mxfp4(x2, group)
                else:
                    data, scale_e8m0 = to_mxfp4_compiled(x2, group)
                    scale_bits = scale_e8m0.view(torch.uint8).to(torch.int32) << 7
                    scale_bytes = torch.stack(
                        (
                            (scale_bits & 0xFF).to(torch.uint8),
                            ((scale_bits >> 8) & 0xFF).to(torch.uint8),
                        ),
                        dim=-1,
                    ).reshape(scale_bits.shape[0], -1)
            else:
                data, scale_bytes = _V2_torch_mxfp4(x2, group)

        data_col = int(data.shape[1])
        concat = data_col + int(scale_bytes.shape[1])
        cache_u8 = cache.view(torch.uint8) if cache.dtype != torch.uint8 else cache
        packed = torch.cat((data, scale_bytes), dim=1)
        rows = int(cache.shape[0])
        if cache.dim() != 2:
            block_size = int(cache.shape[1])
            rows *= block_size
        valid = (slots >= 0) & (slots < rows)
        idx = slots[valid].to(torch.long)
        dst_col = torch.arange(concat, device=cache.device)
        if cache.dim() == 2:
            cache_u8[idx.unsqueeze(1), dst_col] = packed[valid]
        else:
            block_size = int(cache.shape[1])
            cache_col = int(cache.shape[3])
            block_view = cache_u8.as_strided(
                (int(cache.shape[0]), block_size * cache_col),
                (cache_u8.stride(0), 1),
            )
            block = torch.div(idx, block_size, rounding_mode="floor")
            base = (idx % block_size) * concat
            block_view[block.unsqueeze(1), base.unsqueeze(1) + dst_col] = packed[valid]
        return [cache_u8]


# ---- int8 npz 定值注入机制（tests/st/data/<testcase_name>.npz）----
# ST runner --input-dir 的 golden 侧入口：注入目录由 set_input_dir() 或环境变量
# KV_COMPRESS_EPILOG_INPUT_DIR 指定，缺省回退到仓内 tests/st/data；
# 用例名来自 customize_inputs 的 kwargs（testcase_name/case_name 等）或环境变量
# KV_COMPRESS_EPILOG_CASE_NAME。npz 约定三个键：cache(uint8)、x_bits(uint16
# bf16 位型；亦兼容 x 存 f32 数值)、slot_mapping(int)。仅 arch22（quant_mode=1 承载 INT8）用例使用。
_INPUT_DIR_ENV = "KV_COMPRESS_EPILOG_INPUT_DIR"
_CASE_NAME_ENV = "KV_COMPRESS_EPILOG_CASE_NAME"
_DEFAULT_INPUT_DIR = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        os.pardir,
        "st",
        "data",
    )
)
_INPUT_DIR_OVERRIDE = None
_CASE_NAME_KEYS = ("testcase_name", "case_name", "test_case", "case", "name")


def set_input_dir(path):
    """设置 npz 注入目录（对应 ST runner 的 --input-dir 参数；None 恢复缺省）。"""
    global _INPUT_DIR_OVERRIDE
    _INPUT_DIR_OVERRIDE = os.path.abspath(path) if path else None


def _resolve_input_dir():
    return _INPUT_DIR_OVERRIDE or os.environ.get(_INPUT_DIR_ENV) or _DEFAULT_INPUT_DIR


def _resolve_case_name(kwargs):
    for key in _CASE_NAME_KEYS:
        value = kwargs.get(key)
        if isinstance(value, str) and value:
            return value
    return os.environ.get(_CASE_NAME_ENV) or None


def _load_case_npz(case_name):
    """按用例名加载注入 npz；文件不存在返回 None（回退确定性 slot 生成）。"""
    if not case_name:
        return None
    path = os.path.join(_resolve_input_dir(), case_name + ".npz")
    if not os.path.isfile(path):
        return None
    data = np.load(path)
    cache_np = np.ascontiguousarray(data["cache"], dtype=np.uint8)
    if "x_bits" in data:
        x_bits = np.ascontiguousarray(data["x_bits"], dtype=np.uint16)
    else:  # 兼容 f32 数值存储：RNE 单次舍入到 bf16 位型
        x_bits = _f32_to_bf16_bits(np.ascontiguousarray(data["x"], dtype=np.float32))
    slot_np = np.ascontiguousarray(data["slot_mapping"], dtype=np.int64)
    return cache_np, x_bits, slot_np


def _inject_case_npz(cache, x, slot_mapping, bundle):
    """用 npz 定值原地覆盖 cache/x/slot_mapping（保持 ttk 传入张量身份不变）。

    shape 必须与 csv 声明一致，不一致即抛错（防注入静默退化，SA-09）。
    """
    cache_np, x_bits, slot_np = bundle
    if tuple(cache_np.shape) != tuple(cache.shape):
        raise ValueError(
            "kv_compress_epilog: injected cache shape %s != expected %s"
            % (tuple(cache_np.shape), tuple(cache.shape))
        )
    if x_bits.size != int(np.prod(tuple(x.shape))):
        raise ValueError(
            "kv_compress_epilog: injected x size %d != expected %d"
            % (x_bits.size, int(np.prod(tuple(x.shape))))
        )
    if slot_np.size != int(np.prod(tuple(slot_mapping.shape))):
        raise ValueError(
            "kv_compress_epilog: injected slot_mapping size %d != expected %d"
            % (slot_np.size, int(np.prod(tuple(slot_mapping.shape))))
        )
    if hasattr(slot_mapping, "copy_"):
        # aclnn 路径：TTK 传 torch 张量并原地消费；bf16 走 uint16 位拷贝保位
        import torch

        cache.copy_(
            torch.from_numpy(cache_np).to(device=cache.device, dtype=cache.dtype)
        )
        x.view(torch.uint16).copy_(
            torch.from_numpy(x_bits.reshape(tuple(x.shape))).to(device=x.device)
        )
        slot_mapping.copy_(
            torch.from_numpy(slot_np.reshape(tuple(slot_mapping.shape))).to(
                device=slot_mapping.device, dtype=slot_mapping.dtype
            )
        )
        return (cache, x, slot_mapping)

    cache[...] = cache_np
    if x.dtype == BF16:
        x_u16 = x.view(np.uint16)  # 同 itemsize 位视图，写穿透回原数组
        x_u16[...] = x_bits.reshape(x_u16.shape)
    else:  # 非 bf16 容器（INT8 路径不出现）：按数值写入
        x[...] = (
            x_bits.reshape(tuple(x.shape)).view(BF16).astype(np.float32).astype(x.dtype)
        )
    slot_mapping[...] = slot_np.reshape(tuple(slot_mapping.shape)).astype(
        slot_mapping.dtype
    )
    return (cache, x, slot_mapping)


def _full_row_fp_e8m0_make_slots(cache, x, slot_mapping):
    """模式 7/8：二维每行 1 个 slot，四维每行 8 个，超出容量的 token 跳过。"""
    tokens = int(np.prod(x.shape[:-1]))
    num_slots = int(cache.shape[0])
    if cache.ndim == 4:
        num_slots *= int(cache.shape[1]) * 8

    slots = np.arange(tokens, dtype=np.int64)
    if tokens > num_slots:
        slots[num_slots:] = -1
    elif tokens:
        slots = slots * num_slots // tokens
    if tokens > 1:
        slots[-1] = -1

    slots = slots.reshape(slot_mapping.shape)
    if hasattr(slot_mapping, "copy_"):
        import torch

        slot_mapping.copy_(
            torch.as_tensor(slots, dtype=slot_mapping.dtype, device=slot_mapping.device)
        )
        return cache, x, slot_mapping
    slot_data = slots.astype(slot_mapping.dtype)
    slot_mapping[...] = slot_data
    return cache, x, slot_data


def _full_row_fp_e8m0_quantize(x, fp4=True, group=32, fp8_type=None):
    """Compute E8M0 scales and round to the nearest representable value, ties to even."""
    _V2_ensure_dtypes()
    e5m2 = fp8_type == _V2_F8E5M2
    if fp4:  # 类型对应的最大值，clamp下限，和特殊值的inf_scale
        max_value, floor, inf_scale = 6.0, 6.0 * 2.0**-126, 253
        midpoints = _V2_FP4_MIDS
    else:
        max_value, floor, inf_scale = (
            (57344.0, 1e-4, 240) if e5m2 else (448.0, 1e-4, 247)
        )
        # 构造fp8的编码，包含subnormal
        bias, steps, last_code = (15, 4, 123) if e5m2 else (7, 8, 126)
        exp, frac = np.divmod(np.arange(last_code + 1), steps)
        levels = ((exp != 0) + frac / steps) * np.exp2(np.maximum(exp, 1) - bias)
        midpoints = ((levels[1:] + levels[:-1]) / 2).astype(np.float32)

    values = _V2_to_numpy(x).astype(np.float32)
    tokens, dim = values.shape
    groups = values.reshape(tokens, dim // group, group)
    amax = np.max(np.abs(groups), axis=-1)
    exponent = np.ceil(np.log2(np.maximum(amax.astype(np.float64), floor) / max_value))
    # 对inf/nan进行处理
    scale = np.where(np.isinf(amax), inf_scale, exponent + 127)
    scale = np.where(np.isnan(amax), inf_scale + 1, scale).astype(np.uint8)
    inverse = np.exp2(127 - scale.astype(np.int32)).astype(np.float32)
    if fp4:  # fp4 nan对应为正0
        inverse = np.where(np.isnan(amax), np.float32(0), inverse)
    with np.errstate(invalid="ignore", under="ignore", over="ignore"):
        normalized = groups * inverse[..., None]

    magnitude = np.abs(normalized)
    # 寻找舍入中点，左边界
    codes = np.searchsorted(midpoints, magnitude, side="left").astype(np.uint8)
    # 如果恰好等于中点值，根据RNE，向偶数舍入
    tie = magnitude == midpoints[np.minimum(codes, len(midpoints) - 1)]
    codes += tie * (codes % 2)  # 判断codes是否是偶数，不是则进位
    if not fp4 and e5m2:
        codes = np.where(
            magnitude >= 61440, 124, codes
        )  # 61440为e5m2下一个中点值，进位为inf
    codes += np.signbit(normalized).astype(np.uint8) * (8 if fp4 else 128)  # 添加符号位
    if fp4:
        codes = np.where(np.isnan(normalized), 0, codes)  # fp4的nan对应为正0
        packed = codes[..., ::2] + 16 * codes[..., 1::2]
    else:
        invalid = np.isnan(normalized)
        if not e5m2:
            invalid = np.logical_or(
                invalid, magnitude > 464
            )  # 464为e4m3最大值的下一个中点值，进位为nan(e4m3无inf)
        packed = np.where(invalid, 127, codes)
    return packed.reshape(tokens, -1).astype(np.uint8, copy=False), scale


def _full_row_fp_e8m0_golden(cache, x, slots, mode=7, group=32):
    """quant_mode 7/8 quantization followed by the cache scatter layout."""
    _V2_ensure_dtypes()
    out = _V2_to_numpy(cache).copy()
    fp8_type = _V2_F8E5M2 if out.dtype == _V2_F8E5M2 else _V2_F8E4M3
    data, scale = _full_row_fp_e8m0_quantize(x, mode == 7, group, fp8_type)
    data_bytes = data.shape[1]
    scale_bytes = scale.shape[1]
    records = out.view(np.uint8).reshape(-1, out.shape[-1])
    per_row = 8 if out.ndim == 4 else 1
    for token, slot in enumerate(_V2_to_numpy(slots).tolist()):
        if 0 <= slot < len(records) * per_row:
            row, sub = divmod(slot, per_row)
            start = sub * data_bytes
            scale_start = per_row * data_bytes + sub * scale_bytes
            records[row, start : start + data_bytes] = data[token]
            records[row, scale_start : scale_start + scale_bytes] = scale[token]
    return out


class KvCompressEpilogTestSpec:
    """KvCompressEpilog 测试规范（kernel/geir 流程 numpy 入参，aclnn 亦可复用）。

    golden 参数：位置输入 cache, x, slot_mapping（顺序同 def.cpp），关键字属性
    quant_group_size/quant_mode/round_scale/x_scale（缺省同算子声明 64/1/True/1.0）。
    """

    @staticmethod
    def golden(
        cache,
        x,
        slot_mapping,
        quant_group_size=64,
        quant_mode=1,
        round_scale=True,
        x_scale=1.0,
        **kwargs,
    ):
        # kernel/geir 传 snake_case 属性；aclnn 跟随 C 接口命名
        quant_group_size = kwargs.pop("quantGroupSize", quant_group_size)
        quant_mode = kwargs.pop("quantMode", quant_mode)
        round_scale = kwargs.pop("roundScale", round_scale)
        x_scale = kwargs.pop("xScale", x_scale)
        mode = _quant_mode_int_any(quant_mode)
        if mode in (5, 6):
            _ensure_dtypes()
            out = _hif56_kv_compress_epilog_core(
                cache,
                x,
                slot_mapping,
                quant_mode=mode,
                quant_group_size=int(quant_group_size),
                x_scale=float(x_scale),
            )
            return [np.ascontiguousarray(out)]
        if mode in (7, 8):
            return [
                _full_row_fp_e8m0_golden(
                    cache, x, slot_mapping, mode, int(quant_group_size)
                )
            ]
        if mode in (3, 4):
            _V2_ensure_dtypes()
            x_np = _V2_to_numpy(x)
            if x_np.ndim > 2:
                x_np = x_np.reshape(-1, x_np.shape[-1])
            slots = np.asarray(_V2_to_numpy(slot_mapping)).reshape(-1)
            out = _V2_kv_compress_core(
                cache,
                x_np,
                slots,
                quant_group_size=int(quant_group_size),
                quant_mode=mode,
                round_scale=round_scale,
                x_scale=float(x_scale),
            )
            return [np.ascontiguousarray(out)]
        _ensure_dtypes()
        out = _kv_compress_epilog_core(
            cache,
            x,
            slot_mapping,
            quant_group_size=quant_group_size,
            quant_mode=quant_mode,
            round_scale=round_scale,
            x_scale=x_scale,
        )
        return [np.ascontiguousarray(out)]

    @staticmethod
    def customize_inputs(
        cache,
        x,
        slot_mapping,
        quant_group_size=64,
        quant_mode=1,
        round_scale=True,
        x_scale=1.0,
        **kwargs,
    ):
        """slot_mapping 取值约束强（-1 或 [0, num_slots)、不应重复），随机数据无法
        满足：改为确定性生成——均匀散布的唯一 slot 覆盖各 cache block，并按 bs
        规模混入 -1 跳过 token（bs>=2 最后一个、bs>=10 另加中间一个）。

        arch22（quant_mode=1）分支：若 <input_dir>/<用例名>.npz 存在
        （input_dir 见 set_input_dir()/KV_COMPRESS_EPILOG_INPUT_DIR，缺省
        tests/st/data；用例名见 kwargs 或 KV_COMPRESS_EPILOG_CASE_NAME），
        则以 npz 定值原地覆盖 cache/x/slot_mapping 并跳过确定性 slot 生成
        （SA-07/SA-08）；注入文件不存在时回退既有确定性逻辑；mode 0/1/2 行为不变。
        """
        _ensure_dtypes()  # customize_inputs 先于 golden 执行, BF16 等 dtype 句柄需先就绪
        quant_mode = kwargs.get("quant_mode", kwargs.get("quantMode", quant_mode))
        if quant_mode is None:
            quant_mode = 1
        mode = _quant_mode_int_any(quant_mode)
        if mode == 1 and _is_arch22_platform():
            bundle = _load_case_npz(_resolve_case_name(kwargs))
            if bundle is not None:
                return _inject_case_npz(cache, x, slot_mapping, bundle)
        if mode in (3, 4):
            return _V2_make_slots(cache, x, slot_mapping)
        if mode in (7, 8):
            return _full_row_fp_e8m0_make_slots(cache, x, slot_mapping)

        bs = int(np.prod(tuple(x.shape[:-1])))
        if mode in (5, 6) and np.ndim(cache) == 2:
            num_slots = int(cache.shape[0])  # layout1: cache [N, rowStride]
        else:
            num_slots = int(
                np.prod(tuple(cache.shape[:3]))
            )  # [blockNum, blockSize, 1, headDim]
        if bs > num_slots:
            raise ValueError(
                "kv_compress_epilog: bs (%d) must not exceed numSlots (%d)"
                % (bs, num_slots)
            )
        if hasattr(slot_mapping, "copy_"):
            # aclnn 路径：TTK 传 torch 张量并原地消费
            import torch

            slots = torch.arange(bs, dtype=torch.int64, device=slot_mapping.device)
            slots = (slots * num_slots // bs).to(slot_mapping.dtype)
            if bs >= 2:
                slots[-1] = -1
            if bs >= 10:
                slots[bs // 2] = -1
            slot_mapping.copy_(slots.reshape(slot_mapping.shape))
            return (cache, x, slot_mapping)

        slots = np.arange(bs, dtype=np.int64) * num_slots // bs
        if bs >= 2:
            slots[-1] = -1
        if bs >= 10:
            slots[bs // 2] = -1
        slot_mapping[...] = slots.reshape(slot_mapping.shape).astype(slot_mapping.dtype)
        return (cache, x, slot_mapping)

    third_party = {"torch": KvCompressEpilogThirdPartyTorch}
    tolerance = {
        # TTK v3.0.0 的 quant 判据仅支持 int4/int8，uint8 不能声明 quant；
        # legacy int8 与 mode4 packed 输出均按逐字节比对（A2/A3 若需 1 LSB 容差，
        # 在对应 ST CSV 的 precision_tolerances 列显式声明）。
        "uint8": {"standard": "binary_equal"},
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
    }


def int8_selfcheck():
    """SA-09 注入生效负向校验 + int8 golden 位级属性自检（docs/TEST.md §6.2）。

    1) 断言 golden int8 输出的关键位级属性（rope 位型直通 / RNE 平局 / pad=0 /
       scale=bf16(1.0) / amax=0→scale=1.0 / skip-all equals_input）；
    2) 对期望输出做四类错注入变体——pad 非零、scale 少一组、rope 数值往返
       （NaN payload 规范化）、slot 错值——bitwise 比对必须检出差异，否则说明
       注入静默退化或比对无牙（SA-09 门槛防失真）；
    3) 校验 npz 注入链路真实生效（注入后 golden 输出与直接调用一致，且注入
       错值 npz 时输出必须变化）。
    返回 True；任一断言失败抛 AssertionError。用法：python3 golden.py
    """
    _ensure_dtypes()
    checks = []

    def _check(name, cond):
        checks.append((name, bool(cond)))

    # cache (1,4,1,608) 预填 0xFF；x (2,512)
    global _PLATFORM_ARCH22
    _PLATFORM_ARCH22 = True  # 无 NPU 环境自检：强制 arch22 分支（INT8 语义）
    cache = np.full((1, 4, 1, INT8_ROW_BYTES), 0xFF, dtype=np.uint8)
    x_bits = np.zeros((2, INT8_D), dtype=np.uint16)
    # token0 nope 组0 = [127.0, 2.5, 3.5, -2.5, -3.5, 0.5, 1.5, 0...]
    # amax=127 → scale=1.0 精确；其余组全 1.0
    tie = [127.0, 2.5, 3.5, -2.5, -3.5, 0.5, 1.5]
    x_bits[0, : len(tie)] = _f32_to_bf16_bits(np.array(tie, dtype=np.float32))
    x_bits[0, GROUP:INT8_NOPE] = _f32_to_bf16_bits(
        np.full(INT8_NOPE - GROUP, 1.0, dtype=np.float32)
    )
    # token0 rope：-0.0 / +Inf / -Inf / NaN(payload 0x7FC1) / 1.0 / 0...
    x_bits[0, INT8_NOPE:] = np.array(
        [0x8000, 0x7F80, 0xFF80, 0x7FC1, 0x3F80] + [0] * 59, dtype=np.uint16
    )
    # token1：nope 全零（amax=0 → scale=1.0），rope 全 -0.0
    x_bits[1, INT8_NOPE:] = np.uint16(0x8000)
    slot = np.array([0, 2], dtype=np.int64)  # num_slots=4：写行 0、2
    x = x_bits.view(BF16)
    spec = KvCompressEpilogTestSpec
    out = spec.golden(cache, x, slot, quant_mode=1)[0]

    _check(
        "deterministic",
        np.array_equal(out, spec.golden(cache, x, slot, quant_mode=1)[0]),
    )
    rows = out.reshape(-1, INT8_ROW_BYTES)
    row0 = rows[0]
    _check(
        "rope_passthrough",
        np.array_equal(row0[:INT8_ROPE_BYTES].view("<u2"), x_bits[0, INT8_NOPE:]),
    )
    _check("pad18_zero", np.all(row0[INT8_PAD_OFF:INT8_ROW_BYTES] == 0))
    _check(
        "scale_g0_is_bf16_1",
        int(row0[INT8_SCALE_OFF : INT8_SCALE_OFF + 2].view("<u2")[0]) == 0x3F80,
    )
    q0 = row0[INT8_ROPE_BYTES : INT8_ROPE_BYTES + len(tie)].view(np.int8)
    _check("rne_tie_values", list(q0) == [127, 2, 4, -2, -4, 0, 2])
    row2 = rows[2]
    _check(
        "amax0_scale1_all",
        np.all(row2[INT8_SCALE_OFF:INT8_PAD_OFF].view("<u2") == 0x3F80),
    )
    _check(
        "amax0_q_zero",
        np.all(row2[INT8_ROPE_BYTES:INT8_SCALE_OFF].view(np.int8) == 0),
    )
    _check("rope_negzero_bits", np.all(row2[:INT8_ROPE_BYTES].view("<u2") == 0x8000))
    _check(
        "unreferenced_rows_keep", np.all(rows[1] == 0xFF) and np.all(rows[3] == 0xFF)
    )
    _check(
        "skip_all_equals_input",
        np.array_equal(
            spec.golden(cache, x, np.array([-1, -1], dtype=np.int64), quant_mode=1)[0],
            cache,
        ),
    )
    for name, kw in (
        ("reject_d_not_512", {"quant_mode": 1}),
        ("reject_group_not_64", {"quant_mode": 1, "quant_group_size": 128}),
        ("reject_headdim_lt_608", {"quant_mode": 1}),
    ):
        try:
            if name == "reject_d_not_512":
                spec.golden(cache, x[:, :256], slot, **kw)
            elif name == "reject_headdim_lt_608":
                spec.golden(cache[..., :600], x, slot, **kw)
            else:
                spec.golden(cache, x, slot, **kw)
            _check(name, False)
        except ValueError:
            _check(name, True)

    # SA-09 负向：四类错注入变体必须被 bitwise 检出
    neg = out.copy()
    neg.reshape(-1, INT8_ROW_BYTES)[0, INT8_PAD_OFF] = 0x01  # pad 非零
    _check("neg_pad_nonzero_detected", not np.array_equal(neg, out))
    neg = out.copy()
    neg.reshape(-1, INT8_ROW_BYTES)[0, INT8_SCALE_OFF + 12 : INT8_PAD_OFF] = 0
    _check(
        "neg_scale_missing_group_detected", not np.array_equal(neg, out)
    )  # 少第 7 组
    neg = out.copy()
    neg.reshape(-1, INT8_ROW_BYTES)[0, 6:8] = np.array([0x7FC0], dtype="<u2").view(
        np.uint8
    )
    _check(
        "neg_rope_roundtrip_detected", not np.array_equal(neg, out)
    )  # NaN payload 规范化
    out_bad = spec.golden(cache, x, np.array([-1, 2], dtype=np.int64), quant_mode=1)[
        0
    ]  # slot 错注入
    _check("neg_slot_injected_detected", not np.array_equal(out_bad, out))

    # npz 注入链路：注入生效 + 错值 npz 输出必须变化
    import shutil
    import tempfile

    tmpdir = tempfile.mkdtemp(prefix="kce_npz_")
    try:
        case = "wb_int8_selfcheck_demo"
        np.savez(
            os.path.join(tmpdir, case + ".npz"),
            cache=cache,
            x_bits=x_bits,
            slot_mapping=slot,
        )
        set_input_dir(tmpdir)
        c2, x2, s2 = spec.customize_inputs(
            cache.copy(), x.copy(), slot.copy(), testcase_name=case, quant_mode=1
        )
        _check(
            "npz_inject_applied",
            np.array_equal(np.asarray(s2).reshape(-1).astype(np.int64), slot),
        )
        _check(
            "npz_inject_bitexact",
            np.array_equal(spec.golden(c2, x2, s2, quant_mode=1)[0], out),
        )
        np.savez(  # 错值 npz：slot[0] 由 0 改为 -1
            os.path.join(tmpdir, case + ".npz"),
            cache=cache,
            x_bits=x_bits,
            slot_mapping=np.array([-1, 2], dtype=np.int64),
        )
        c3, x3, s3 = spec.customize_inputs(
            cache.copy(), x.copy(), slot.copy(), testcase_name=case, quant_mode=1
        )
        _check(
            "npz_negative_detected",
            not np.array_equal(spec.golden(c3, x3, s3, quant_mode=1)[0], out),
        )
        # 无注入文件时回退确定性 slot（bs=2 → [0, -1]），与注入值不同
        os.remove(os.path.join(tmpdir, case + ".npz"))
        _, _, s4 = spec.customize_inputs(
            cache.copy(), x.copy(), slot.copy(), testcase_name=case, quant_mode=1
        )
        _check(
            "fallback_deterministic_slot",
            np.array_equal(
                np.asarray(s4).reshape(-1).astype(np.int64), np.array([0, -1])
            ),
        )
    finally:
        set_input_dir(None)
        shutil.rmtree(tmpdir, ignore_errors=True)

    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print("int8_selfcheck %-36s %s" % (name, "PASS" if ok else "FAIL"))
    if failed:
        raise AssertionError("int8_selfcheck failed: %s" % ", ".join(failed))
    print("int8_selfcheck all %d checks PASS" % len(checks))
    return True


if __name__ == "__main__":
    int8_selfcheck()
