#!/usr/bin/python3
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

"""
功能正确性 func_rdv 用例集：D=128 180 形状 + D=256 120 形状 = 300 形状

形状维度按基本块取值（m=128, n=512(D=128)/n=256(D=256), D=128/256, VSCALE 组=64）：
每种形状展开 {BNSD, TND} × {非LSE, _LSE 孪生}，共 1200 条；D=256 形状数 >= D=128 的一半。
  S1 取 128 的 ±1 边界与倍数；S2 取 512 的 ±1 边界与倍数；并单独覆盖 64 组的尾组；
  GQA 覆盖非 2 幂的 G；B 覆盖单行/满核/多行；变长覆盖 step/dec/mix/zf/zl/alt；
  另含空批(seqused=0)、S2=1、pScale<1、超长多段累积链；
  QGTKV 族覆盖 causal 且 KV<Q（前 Q-KV 行无可见 key），含无效行数边界、变长混合批、GQA、PA。

两种 layout 共用同一形状表，保证 BNSD 与 TND 的覆盖度逐条对齐；
TND 由 golden 用 seqused 累加出 cu_seqlens（算子要求该入参非空）。

mask_mode：causal(3) 同时覆盖 seqused_kv[i] >= seqused_q[i] 与 KV<Q 两个方向，其余用 0。 另含 PA_BNBD(分页 KV, block_size=512) 形状 x 2 布局 x LSE 孪生。
"""


# ===== seqused 模式助手 =====


def _sq_zf(s, n):
    return [0] + [s] * (n - 1)  # 首 batch=0


def _sq_zl(s, n):
    return [s] * (n - 1) + [0]  # 末 batch=0


def _sq_alt(s, n):
    return [s if i % 2 == 0 else 0 for i in range(n)]  # 交替 0


def _sq_step(n, base=1, step=64):
    return [i * step + base for i in range(n)]  # 递增不定长


def _sq_dec(n, hi=1024, step=64):
    return [max(1, hi - i * step) for i in range(n)]  # 递减不定长


def _sq_mix(s, n):
    return [s] * n if n <= 1 else [1] + [s] * (n - 2) + [1]  # 两头窄中间宽


# ===== 形状表 =====
_SHAPES = []


def _s(name, b, nq, sq_q, sq_kv, nkv=1, pscale=1.0, mask=3):
    _SHAPES.append((name, b, nq, sq_q, sq_kv, nkv, pscale, mask))


def _u(name, b, nq, s1, s2, nkv=1, pscale=1.0, mask=3):
    _s(name, b, nq, [s1] * b, [s2] * b, nkv, pscale, mask)


# ---- 1. 基础冒烟（S1/S2 各取一个块与其 1/4）----
_u("SMOKE_S1_128_S2_128", 1, 1, 128, 128)
_u("SMOKE_S1_128_S2_512", 1, 1, 128, 512)
_u("SMOKE_S1_512_S2_512", 1, 1, 512, 512)
_u("SMOKE_S1_1_S2_1", 1, 1, 1, 1, mask=0)

# ---- 2. S1 边值（m=128 的 ±1 与倍数；S2 取 512 或按需放大以保持因果右对齐）----
for _s1 in (1, 64, 127, 128, 129, 255, 256, 257, 384, 512, 513):
    _s2 = 512 if _s1 <= 512 else 2048
    _u(f"S1E_S1_{_s1}_S2_{_s2}", 1, 1, _s1, _s2)

# ---- 3. S1 边值（S2=1024，长 K 下的 m 分块）----
for _s1 in (1, 127, 128, 129, 256, 512, 1024):
    _u(f"S1E_S1_{_s1}_S2_1024", 1, 1, _s1, 1024)

# ---- 4. S2 边值（S1=256，n=512 的 ±1 与倍数）----
for _s2 in (256, 257, 511, 512, 513, 640, 768, 1023, 1024, 1025):
    _u(f"S2E_S1_256_S2_{_s2}", 1, 1, 256, _s2)

# ---- 5. S2 边值（S1=128，单 m 块下的多 n 块累积）----
for _s2 in (128, 129, 255, 256, 511, 512, 1024):
    _u(f"S2E_S1_128_S2_{_s2}", 1, 1, 128, _s2)

# ---- 6. S1×S2 交叉（mask=0，含 QS>S2 的非因果形态）----
_CROSS_S1 = (1, 127, 128, 129, 256, 384, 512, 1024)
_CROSS_S2 = (1, 63, 64, 65, 255, 256, 511, 512, 513, 1024)
_CROSS_PAIRS = (
    (0, 0),
    (0, 4),
    (0, 8),
    (1, 3),
    (1, 7),
    (2, 0),
    (2, 2),
    (2, 6),
    (3, 1),
    (3, 5),
    (4, 4),
    (4, 8),
    (5, 3),
    (6, 6),
    (7, 1),
    (7, 9),
)
for _i, _j in _CROSS_PAIRS:
    _s1, _s2 = _CROSS_S1[_i], _CROSS_S2[_j]
    _u(f"X_S1_{_s1}_S2_{_s2}", 1, 1, _s1, _s2, mask=0)

# ---- 7. GQA/MHA（折叠头 × 多块；G 含非 2 幂）----
_GQA = ((2, 1), (4, 1), (8, 1), (16, 1), (4, 2), (8, 2), (3, 1), (6, 2), (2, 2), (8, 8))
for _k, (_nq, _nkv) in enumerate(_GQA):
    for _s2 in (512 if _k % 2 == 0 else 1024,):
        _u(
            f"GQA_Nq{_nq}_Nkv{_nkv}_S2_{_s2}",
            1,
            _nq,
            128,
            _s2,
            nkv=_nkv,
            mask=0 if _k % 2 else 3,
        )

# ---- 8. B/行分布（单行→满核→核内多行）----
for _b in (1, 3, 8, 32, 48):
    _u(f"B_{_b}_S1_128_S2_512", _b, 1, 128, 512)

# ---- 9. per-batch 变长 ----
_VARLEN = (
    ("STEP_B4", 4, _sq_step(4)),
    ("DEC_B4", 4, _sq_dec(4)),
    ("MIX_B8", 8, _sq_mix(1024, 8)),
)
for _name, _b, _lens in _VARLEN:
    _s(f"VL_{_name}", _b, 1, _lens, [max(2 * x, x) for x in _lens], mask=3)
    _s(f"VL_{_name}_M0", _b, 1, _lens, _lens, mask=0)

# ---- 10. seqused=0 空批 ----
for _b in (4, 8):
    _s(f"EMPTY_ZF_B{_b}", _b, 1, _sq_zf(512, _b), _sq_zf(512, _b), mask=0)
    if _b == 4:
        _s(f"EMPTY_ZL_B{_b}", _b, 1, _sq_zl(512, _b), _sq_zl(512, _b), mask=0)
        _s(f"EMPTY_ALT_B{_b}", _b, 1, _sq_alt(512, _b), _sq_alt(512, _b), mask=0)

# ---- 11. S2=1 单 key 家族 ----
for _s1 in (1, 128, 256, 512):
    _u(f"S2_ONE_S1_{_s1}", 1, 1, _s1, 1, mask=0)

# ---- 12. pScale(headroom) < 1 ----
for _ps in (0.5, 0.25, 0.0625):
    _u(f"PS_{_ps}_S1_128_S2_512".replace(".", ""), 1, 1, 128, 512, pscale=_ps)
_u("PS_05_S1_129", 1, 1, 129, 512, pscale=0.5)

# ---- 13. 超长多段累积链 ----
for _s1, _s2 in ((128, 2048), (128, 2049), (512, 4096), (128, 8192)):
    _u(f"LONG_S1_{_s1}_S2_{_s2}", 1, 1, _s1, _s2, mask=0)

# ---- 14. 64 组尾组（VSCALE 分组边界；S2 不足 64 时 S1 取 1 以保持因果右对齐）----
for _s2 in (63, 64, 65, 127, 128, 700, 1023):
    _u(f"VSCALE_S2_{_s2}", 1, 1, 64 if _s2 >= 64 else 1, _s2)

# ---- 15. 极端长 S1 ----
for _s1, _s2 in ((2048, 4096), (1024, 1025)):
    _u(f"LONGS1_{_s1}_{_s2}", 1, 1, _s1, _s2, mask=0)

# ---- 16. 确定性伪随机组合（覆盖非对齐的任意形状）----
_lcg = 12345
for _i in range(20):
    _lcg = (_lcg * 1103515245 + 12345) & 0x7FFFFFFF
    _s1 = 1 + (_lcg >> 8) % 2048
    _lcg = (_lcg * 1103515245 + 12345) & 0x7FFFFFFF
    _s2 = _s1 + (_lcg >> 8) % 4096
    _b = 1 + (_lcg >> 20) % 8
    _u(
        f"RND_{_i:02d}_S1_{_s1}_S2_{_s2}_B{_b}",
        _b,
        1,
        _s1,
        _s2,
        mask=0 if _i % 2 else 3,
    )

# ---- 17. 变长 × GQA ----
_s("VL_GQA_G4_STEP_B4", 4, 4, _sq_step(4), [x * 2 for x in _sq_step(4)], nkv=1, mask=3)
_s("VL_MHA_Nq2_B8", 8, 2, _sq_mix(512, 8), _sq_mix(1024, 8), nkv=2, mask=0)


# ---- 18. MHA（N_q == N_kv）× S2 ----
for _h in (2, 4, 8):
    for _s2 in (512, 1024):
        _u(f"MHA_N{_h}_S2_{_s2}", 1, _h, 128, _s2, nkv=_h, mask=0 if _h % 2 else 3)

# ---- 19. S1=384/512 历史交叉点 × 多档 S2 ----
for _s1 in (384, 512):
    for _s2 in (768, 2048):
        if _s2 < _s1:
            continue
        _u(f"X384_512_S1_{_s1}_S2_{_s2}", 1, 1, _s1, _s2)

# ---- 20. pScale × GQA ----
for _ps in (0.5,):
    for _nq, _nkv in ((4, 1), (8, 2)):
        _u(
            f"PS_GQA_{_ps}_Nq{_nq}_Nkv{_nkv}".replace(".", ""),
            1,
            _nq,
            128,
            1024,
            nkv=_nkv,
            pscale=_ps,
        )


# ---- 21. 变长二分诊断（定位“批间长度不同”触发的问题；命名带 DBG）----
_s("DBG_VL_B1_LONG", 1, 1, [65], [130], mask=3)  # 单批、长 65/130（无跨批）
_s("DBG_VL_B2_EQ_TINY", 2, 1, [2, 2], [4, 4], mask=3)  # 两批等长，极小
_s("DBG_VL_B2_HETERO_TINY", 2, 1, [1, 2], [2, 4], mask=3)  # 两批不等长，都在 64 内
_s("DBG_VL_B2_HETERO_REV", 2, 1, [2, 1], [4, 2], mask=3)  # 先长后短
_s("DBG_VL_B2_ONE_TINY", 2, 1, [1, 128], [2, 256], mask=3)  # 一批 1 行、一批满块
_s("DBG_VL_B2_FULL_TINY", 2, 1, [128, 1], [256, 2], mask=3)  # 先满块后 1 行
_s("DBG_VL_B2_CROSS64", 2, 1, [65, 129], [130, 258], mask=3)  # 两批都跨 64 组
_s("DBG_VL_B3_STEP", 3, 1, [1, 65, 129], [2, 130, 258], mask=3)  # 三批递增


# ---- 15. causal 且 KV < Q：前 Q-KV 行无可见 key(覆盖清零/空 LSE 分支)----
# 等长：Q-KV 跨整块、单行、恰好一块等边界；KV 同时取 n=512 的整数倍与非整块
for _q, _kv in (
    (256, 128),
    (512, 256),
    (1024, 512),
    (2048, 1024),
    (4096, 2048),
    (5120, 2048),
    (1024, 1000),
    (777, 513),
    (129, 128),
    (513, 512),
    (1024, 1),
):
    _u(f"QGTKV_S1_{_q}_S2_{_kv}", 1, 1, _q, _kv, mask=3)

# 无效行数边界：Q=1024 时 KV 取 1023 / 896 / 897 / 895 / 1022 / 640(1/128/127/129/2/384 行不可见)
for _kv in (1023, 896, 897, 895, 1022, 640):
    _u(f"QGTKV_INV_S1_1024_S2_{_kv}", 1, 1, 1024, _kv, mask=3)

# 变长混合批：部分 batch Q>KV、部分 Q==KV
_s("QGTKV_VL_B4_MIX", 4, 1, [4096, 1024, 2048, 512], [2048, 1024, 2048, 512], 1, 1.0, 3)

# GQA 与多 batch 行分布
_u("QGTKV_GQA_Nq8_Nkv2_S1_2048_S2_1024", 1, 8, 2048, 1024, nkv=2, mask=3)
_u("QGTKV_B32_S1_256_S2_128", 32, 1, 256, 128)
# ===== 用例展开：形状 × layout × LSE 孪生 =====
_BASE = []


def _a(name, b, nq, sq_q, sq_kv, nkv=1, pscale=1.0, mask=3, layout="BNSD", d=128):
    _BASE.append(
        {
            "name": name,
            "B": b,
            "N_q": nq,
            "N_kv": nkv,
            "D": d,
            "cu_seqlens_q": None,
            "cu_seqlens_kv": None,
            "seqused_q": list(sq_q),
            "seqused_kv": list(sq_kv),
            "enable_pa": False,
            "kv_cache_layout": None,
            "block_size": None,
            "mask_mode": mask,
            "q_scale_layout": "BNSD" if layout == "BNSD" else "TND",
            "p_scale": pscale,
            "enable_lse": False,
            "input_layout": layout,
        }
    )


for _name, _b, _nq, _sq_q, _sq_kv, _nkv, _ps, _mask in _SHAPES:
    _a(_name, _b, _nq, _sq_q, _sq_kv, _nkv, _ps, _mask, "BNSD")
    _a(_name + "_TND", _b, _nq, _sq_q, _sq_kv, _nkv, _ps, _mask, "TND")

# ===== LSE 展开：每用例孪生双版本（非LSE + _LSE），成对相邻 =====
# ===== PA_BNBD(分页 KV, block_size=512) 功能用例 =====
# 与 sparse0/sparse3 正交: mask 只决定可见范围, PA 只决定 KV 物理寻址。
_PA_SHAPES = [
    ("PA_BNBD_B1_QN16_KVN2_QS2048_KVS2048_SP0", 1, 16, [2048], [2048], 2, 0),
    ("PA_BNBD_B1_QN16_KVN2_QS2048_KVS2048_SP3", 1, 16, [2048], [2048], 2, 3),
    ("PA_BNBD_B2_QN8_KVN1_QS4096_KVS4096_SP3", 2, 8, [4096, 2048], [4096, 4096], 1, 3),
    ("PA_BNBD_B1_QN16_KVN2_QS1024_KVS1024_SP0", 1, 16, [1024], [1024], 2, 0),
    ("PA_BNBD_B2_QN8_KVN1_QS2048_KVS8192_SP3", 2, 8, [2048, 1024], [8192, 8192], 1, 3),
    (
        "PA_BNBD_B4_QN4_KVN1_QS2048_KVS2048_SP0",
        4,
        4,
        [2048, 2048, 2048, 2048],
        [2048, 2048, 2048, 2048],
        1,
        0,
    ),
    (
        "PA_BNBD_B2_QN8_KVN1_QS4096_KVS_varlen_SP3",
        2,
        8,
        [4096, 2048],
        [4096, 2048],
        1,
        3,
    ),
    (
        "PA_BNBD_B3_QN8_KVN1_QS_varlen_KVS_varlen_SP3",
        3,
        8,
        [2048, 1024, 3072],
        [3600, 1024, 3200],
        1,
        3,
    ),
    ("PA_BNBD_B1_QN16_KVN2_QS8192_KVS2048_SP0", 1, 16, [8192], [2048], 2, 0, 512),
    ("PA_BNBD_B8_QN8_KVN1_QS2048_KVS2048_SP0", 8, 8, [2048] * 8, [2048] * 8, 1, 0, 512),
    ("PA_BNBD_B1_QN16_KVN2_QS2048_KVS16384_SP3", 1, 16, [2048], [16384], 2, 3, 512),
    ("PA_BNBD_BS1024_B1_QN8_KVN1_QS2048_KVS4096_SP3", 1, 8, [2048], [4096], 1, 3, 1024),
]
for _pi, _t in enumerate(_PA_SHAPES):
    _name, _b, _nq, _sq_q, _sq_kv, _nkv, _mask = _t[:7]
    _bs = _t[7] if len(_t) > 7 else 512
    for _layout in ("BNSD", "TND"):
        _BASE.append(
            {
                "name": _name + ("" if _layout == "BNSD" else "_TND"),
                "B": _b,
                "N_q": _nq,
                "N_kv": _nkv,
                "D": 128,
                "cu_seqlens_q": None,
                "cu_seqlens_kv": None,
                "seqused_q": list(_sq_q),
                "seqused_kv": list(_sq_kv),
                "enable_pa": True,
                "kv_cache_layout": "PA_BNBD",
                "block_size": _bs,
                "pa_shuffle_blocks": _pi % 6 != 0,
                "mask_mode": _mask,
                "q_scale_layout": "BNSD" if _layout == "BNSD" else "TND",
                "p_scale": 1.0,
                "enable_lse": False,
                "input_layout": _layout,
            }
        )

# 打散块表用例(与上面 PA 用例同配置, 保留独立命名便于定位)
_PA_SHUFFLE_SHAPES = [
    (
        "PA_BNBD_SHUF_B2_QN8_KVN1_QS4096_KVS4096_SP0",
        2,
        8,
        [4096, 2048],
        [4096, 4096],
        1,
        0,
        512,
    ),
    (
        "PA_BNBD_SHUF_B3_QN8_KVN1_QS_varlen_KVS_varlen_SP3",
        3,
        8,
        [2048, 1024, 3072],
        [3600, 1024, 3200],
        1,
        3,
        512,
    ),
    (
        "PA_BNBD_SHUF_BS1024_B1_QN8_KVN1_QS2048_KVS4096_SP3",
        1,
        8,
        [2048],
        [4096],
        1,
        3,
        1024,
    ),
]
for _t in _PA_SHUFFLE_SHAPES:
    _name, _b, _nq, _sq_q, _sq_kv, _nkv, _mask, _bs = _t
    for _layout in ("BNSD", "TND"):
        _BASE.append(
            {
                "name": _name + ("" if _layout == "BNSD" else "_TND"),
                "B": _b,
                "N_q": _nq,
                "N_kv": _nkv,
                "D": 128,
                "cu_seqlens_q": None,
                "cu_seqlens_kv": None,
                "seqused_q": list(_sq_q),
                "seqused_kv": list(_sq_kv),
                "enable_pa": True,
                "kv_cache_layout": "PA_BNBD",
                "block_size": _bs,
                "pa_shuffle_blocks": True,
                "mask_mode": _mask,
                "q_scale_layout": "BNSD" if _layout == "BNSD" else "TND",
                "p_scale": 1.0,
                "enable_lse": False,
                "input_layout": _layout,
            }
        )


# ---- PA_BNBD + causal + KV<Q：分页 KV 下的无可见 key 行 ----
_PA_QGTKV = [
    (
        "PA_BNBD_QGTKV_B1_QN16_KVN2_QS4096_KVS2048_SP3",
        1,
        16,
        [4096],
        [2048],
        2,
        3,
        512,
        128,
    ),
    (
        "PA_BNBD_QGTKV_B4_QN8_KVN1_QS_varlen_KVS_varlen_SP3",
        4,
        8,
        [4096, 1024, 2048, 512],
        [2048, 1024, 2048, 512],
        1,
        3,
        512,
        128,
    ),
    (
        "PA_BNBD_QGTKV_B2_QN8_KVN1_QS4096_KVS2048_SP3",
        2,
        8,
        [4096, 2048],
        [2048, 1024],
        1,
        3,
        512,
        256,
    ),
]
for _t in _PA_QGTKV:
    _name, _b, _nq, _sq_q, _sq_kv, _nkv, _mask, _bs, _dd = _t
    for _layout in ("BNSD", "TND"):
        _BASE.append(
            {
                "name": _name + ("" if _layout == "BNSD" else "_TND"),
                "B": _b,
                "N_q": _nq,
                "N_kv": _nkv,
                "D": _dd,
                "cu_seqlens_q": None,
                "cu_seqlens_kv": None,
                "seqused_q": list(_sq_q),
                "seqused_kv": list(_sq_kv),
                "enable_pa": True,
                "kv_cache_layout": "PA_BNBD",
                "block_size": _bs,
                "pa_shuffle_blocks": True,
                "mask_mode": _mask,
                "q_scale_layout": "BNSD" if _layout == "BNSD" else "TND",
                "p_scale": 1.0,
                "enable_lse": False,
                "input_layout": _layout,
            }
        )
# ===== D=256(基本块 128x256)=====
# 覆盖要求: D=256 的形状数不少于 D=128 的一半; 家族与 D=128 对齐(n 的边界按 256 取)
_D256_SHAPES = []


def _d256(name, b, nq, sq_q, sq_kv, nkv=1, pscale=1.0, mask=3):
    _D256_SHAPES.append((name, b, nq, sq_q, sq_kv, nkv, pscale, mask))


def _d256_u(name, b, nq, s1, s2, nkv=1, pscale=1.0, mask=3):
    _d256(name, b, nq, [s1] * b, [s2] * b, nkv, pscale, mask)


# ---- 1. 手工形状(非对齐尾块 / 因果 / 变长)----
_d256("D256_S1_128_S2_160_SP3", 1, 8, [128], [160], 1, mask=3)
_d256("D256_S1_256_S2_512_SP3", 1, 8, [256], [512], 1, mask=3)
_d256("D256_S1_1024_S2_1024_SP0", 1, 8, [1024], [1024], 1, mask=0)
_d256("D256_varlen_B2_SP3", 2, 8, [512, 1024], [768, 1024], 1, mask=3)

# ---- 2. 冒烟 ----
_d256_u("D256_SMOKE_S1_128_S2_256", 1, 1, 128, 256)
_d256_u("D256_SMOKE_S1_128_S2_512", 1, 1, 128, 512)
_d256_u("D256_SMOKE_S1_512_S2_512", 1, 1, 512, 512)
_d256_u("D256_SMOKE_S1_1_S2_1", 1, 1, 1, 1, mask=0)

# ---- 3. S1 边值(n=512 的 ±1 与倍数)----
for _s1 in (1, 64, 127, 128, 129, 255, 256, 257, 384, 512, 513):
    _s2 = 512 if _s1 <= 512 else 2048
    _d256_u(f"D256_S1E_S1_{_s1}_S2_{_s2}", 1, 1, _s1, _s2)

# ---- 4. S1 边值(S2=1024)----
for _s1 in (1, 127, 128, 129, 256, 512, 1024):
    _d256_u(f"D256_S1E_S1_{_s1}_S2_1024", 1, 1, _s1, 1024)

# ---- 5. S2 边值(S1=256, n=256 的 ±1 与倍数)----
for _s2 in (256, 257, 511, 512, 513, 640, 768, 1023, 1024, 1025):
    _d256_u(f"D256_S2E_S1_256_S2_{_s2}", 1, 1, 256, _s2)

# ---- 6. S2 边值(S1=128, 单 m 块多 n 块累积)----
for _s2 in (128, 129, 255, 256, 511, 512, 1024):
    _d256_u(f"D256_S2E_S1_128_S2_{_s2}", 1, 1, 128, _s2)

# ---- 7. S1×S2 交叉(mask=0)----
_D256_CROSS_S1 = (1, 127, 128, 129, 256, 384, 512, 1024)
_D256_CROSS_S2 = (1, 63, 64, 65, 255, 256, 511, 512, 513, 1024)
_D256_CROSS_PAIRS = (
    (0, 0),
    (0, 4),
    (0, 8),
    (1, 3),
    (1, 7),
    (2, 0),
    (2, 2),
    (2, 6),
    (3, 1),
    (3, 5),
    (4, 4),
    (4, 8),
    (5, 3),
    (6, 6),
    (7, 1),
    (7, 9),
)
for _i, _j in _D256_CROSS_PAIRS:
    _d256_u(
        f"D256_X_S1_{_D256_CROSS_S1[_i]}_S2_{_D256_CROSS_S2[_j]}",
        1,
        1,
        _D256_CROSS_S1[_i],
        _D256_CROSS_S2[_j],
        mask=0,
    )

# ---- 8. GQA/MHA(G 含非 2 幂)----
for _k, (_nq, _nkv) in enumerate(
    ((2, 1), (4, 1), (8, 1), (16, 1), (4, 2), (8, 2), (3, 1), (6, 2), (2, 2), (8, 8))
):
    _d256_u(
        f"D256_GQA_Nq{_nq}_Nkv{_nkv}",
        1,
        _nq,
        128,
        512 if _k % 2 == 0 else 1024,
        nkv=_nkv,
        mask=0 if _k % 2 else 3,
    )

# ---- 9. B/行分布 ----
for _b in (1, 3, 8, 32, 48):
    _d256_u(f"D256_B_{_b}_S1_128_S2_512", _b, 1, 128, 512)

# ---- 10. per-batch 变长 ----
for _nm, _b, _lens in (
    ("STEP_B4", 4, _sq_step(4)),
    ("DEC_B4", 4, _sq_dec(4)),
    ("MIX_B8", 8, _sq_mix(1024, 8)),
):
    _d256(f"D256_VL_{_nm}", _b, 1, _lens, [max(2 * x, x) for x in _lens], mask=3)
    _d256(f"D256_VL_{_nm}_M0", _b, 1, _lens, _lens, mask=0)

# ---- 11. seqused=0 空批 ----
for _b in (4, 8):
    _d256(f"D256_EMPTY_ZF_B{_b}", _b, 1, _sq_zf(512, _b), _sq_zf(512, _b), mask=0)
    if _b == 4:
        _d256("D256_EMPTY_ZL_B4", 4, 1, _sq_zl(512, 4), _sq_zl(512, 4), mask=0)
        _d256("D256_EMPTY_ALT_B4", 4, 1, _sq_alt(512, 4), _sq_alt(512, 4), mask=0)

# ---- 12. S2=1 单 key ----
for _s1 in (1, 128, 256, 512):
    _d256_u(f"D256_S2_ONE_S1_{_s1}", 1, 1, _s1, 1, mask=0)

# ---- 13. pScale(headroom) < 1 ----
for _ps in (0.5, 0.25, 0.0625):
    _d256_u(
        f"D256_PS_{str(_ps).replace('.', '')}_S1_128_S2_512", 1, 1, 128, 512, pscale=_ps
    )
_d256_u("D256_PS_05_S1_129", 1, 1, 129, 512, pscale=0.5)

# ---- 14. VSCALE 64 组尾组 ----
for _s2 in (63, 64, 65, 127, 128, 700, 1023):
    _d256_u(f"D256_VSCALE_S2_{_s2}", 1, 1, 64 if _s2 >= 64 else 1, _s2)

# ---- 15. causal 且 KV < Q(D=256)----
for _q, _kv in (
    (512, 256),
    (1024, 512),
    (2048, 1024),
    (4096, 2048),
    (5120, 2560),
    (1024, 768),
    (2047, 1000),
    (1025, 1024),
    (257, 256),
    (1024, 1),
):
    _d256_u(f"D256_QGTKV_S1_{_q}_S2_{_kv}", 1, 1, _q, _kv, mask=3)

for _kv in (1023, 896, 897, 895, 640):
    _d256_u(f"D256_QGTKV_INV_S1_1024_S2_{_kv}", 1, 1, 1024, _kv, mask=3)

# 变长混合批 / GQA / 多 batch 行分布 / pScale<1
_d256(
    "D256_QGTKV_VL_B4_MIX",
    4,
    1,
    [4096, 1024, 2048, 512],
    [2048, 1024, 2048, 512],
    1,
    1.0,
    3,
)
_d256_u("D256_QGTKV_GQA_Nq8_Nkv2_S1_2048_S2_1024", 1, 8, 2048, 1024, nkv=2, mask=3)
_d256_u("D256_QGTKV_B32_S1_256_S2_128", 32, 1, 256, 128)
_d256_u("D256_QGTKV_PS_05_S1_1024_S2_512", 1, 1, 1024, 512, pscale=0.5, mask=3)
_d256_u("D256_QGTKV_PS_025_S1_2048_S2_1024", 1, 1, 2048, 1024, pscale=0.25, mask=3)
for _name, _b, _nq, _sq_q, _sq_kv, _nkv, _ps, _mask in _D256_SHAPES:
    _a(_name, _b, _nq, _sq_q, _sq_kv, _nkv, _ps, _mask, "BNSD", 256)
    _a(_name + "_TND", _b, _nq, _sq_q, _sq_kv, _nkv, _ps, _mask, "TND", 256)

CASES = []
for _c in _BASE:
    CASES.append(_c)
    _twin = dict(_c)
    _twin["name"] = _c["name"] + "_LSE"
    _twin["enable_lse"] = True
    CASES.append(_twin)

# ===== 自校验 =====
_names = [c["name"] for c in CASES]
assert len(_names) == len(set(_names)), "用例重名"
for _c in CASES:
    assert len(_c["seqused_q"]) == _c["B"] == len(_c["seqused_kv"]), _c["name"]
    assert max(_c["seqused_q"]) > 0 and max(_c["seqused_kv"]) > 0, (
        _c["name"] + " 全零批不可构造"
    )
    assert _c["N_q"] % _c["N_kv"] == 0, _c["name"]
    # causal 允许 batch 内 KV < Q(前 Q-KV 行无可见 key), 该分支由 QGTKV 系列覆盖
_n_bnsd = sum(1 for c in CASES if c["input_layout"] == "BNSD")
_n_tnd = sum(1 for c in CASES if c["input_layout"] == "TND")
assert _n_bnsd == _n_tnd, f"两布局用例数不等: {_n_bnsd} vs {_n_tnd}"
assert _n_bnsd >= 300, f"每布局用例数 {_n_bnsd} 过少"
assert 1100 <= len(CASES) <= 1400, f"用例总数 {len(CASES)} 不在 1100~1400"
_d128_shapes = sum(
    1
    for c in CASES
    if c["D"] == 128 and c["input_layout"] == "BNSD" and not c["enable_lse"]
)
_d256_shapes = sum(
    1
    for c in CASES
    if c["D"] == 256 and c["input_layout"] == "BNSD" and not c["enable_lse"]
)
assert _d256_shapes * 2 >= _d128_shapes, (
    f"D256 形状数 {_d256_shapes} 不足 D128({_d128_shapes}) 的一半"
)
_ALLOWED_PS = {1.0, 0.5, 0.25, 0.0625}
assert all(c["p_scale"] in _ALLOWED_PS for c in CASES if c["D"] == 256), (
    "D256 p_scale 非法"
)
assert all(c["mask_mode"] in (0, 3) for c in CASES), "mask_mode 非法"
assert all(
    c["p_scale"] == 1.0 for c in CASES if c["D"] == 256 and "_PS_" not in c["name"]
), "D256 非 PS 家族 p_scale 必须为 1.0"
assert any(c["D"] == 256 for c in CASES) and any(c["D"] == 128 for c in CASES), (
    "D 覆盖缺失"
)
