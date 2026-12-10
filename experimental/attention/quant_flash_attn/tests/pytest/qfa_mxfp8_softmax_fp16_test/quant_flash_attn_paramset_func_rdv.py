#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
功能正确性 func_rdv 用例集（2026-09-27 重建：全维度矩阵，每用例 LSE/非LSE 双版本）

维度矩阵（13 分区，343 基础用例 × 2 = 686 最终用例；含 8 个大 data range 极端动态范围看护）：
  1. 基础冒烟：B1/G1/S1=S2=256 单核基线
  2. S1 边值扫描：分形边界两侧 ±1（32/64/96/128/160/192/224/256/320/384/448/512...），
     覆盖 V0/V1 部分列、actMSizeAlign32 尾、最小 n=32 分形
  3. S2 边值扫描：同上 + 任意值尾块（100/556/832）+ 大值多块（767..2049）
  4. S1×S2 交叉：关键边值 9×11（含 S2=4096 十六块累积链）
  5. GQA/MHA：G=2/3(非2幂)/4/8/16/32 折叠头 + MHA 多 KV 头（Nq=Nkv）
  6. B/bN2 行分布：B=2..32（1 行/核 → 恰满核）+ B48（核内多行）
  7. per-batch 变长（无 0）：step 递增 / mix 两头窄 + 三重变长组合
  8. seq_used=0 空批：q=0/kv=0 × 首尾/交替 × B + 双轴混合 + 非对齐交错
  9. S2=1 边界家族：单 key × GQA/MHA/多批/满核
  10. 交叉组合：S1×G / S2×G / B×G / B×S1 / B×S2（含首批 0 变体）
  11. 大 data range 极端动态范围：R=64（q/k/v ∈ [−64, 64] 真实域；fp8 raw 触到 e4m3
      上界 448），覆盖多 task / 尾 task / GQA / offset——滚动 row max 语义看护，
      固定-k（仅首 task 求 row max）版本在后续 task 出现更大 logits 时会饱和/下溢
  12. 全 1 数据 + 外部 p_scale：全 1 数据（R=0/offset=1）softmax 均匀 → 输出精确全 1；
      p_scale=0.5/2.0 覆盖外部 headroom 因子（rowSum 携带 p 因子，LSE = 基线 + ln(p_scale)）
  13. S1 跨行块边界：>512 的非对齐多行块（513/520/1025 × S2=512/1024），含变长 B2、
      MHA/GQA——补回旧独立 LSE 集曾覆盖的 S1>512 边界形状

LSE 语义（每个基础用例都生成 _LSE 孪生，LSE 规格由 func_rdv 统一覆盖）：
  正常行 k0·ln2 + ln(rowSum)（k0 = 行块恒定 exp 基准，rowSum 与 attention 除数同源）；
  padding 行 0（ClearOutput/InitLseOutputSingleCore 全量预清零）；kv=0 批有效行 -inf
  （WriteLseInf，golden 同值）；q=0 批全行 0。

attention 输出语义：padding 行 0（ClearOutput 预清零）；
  kv=0 批有效行 -inf（DEAL_ZERO 写入，golden 同值）；q=0 批全行 0

seqused 语义：per-batch 列表（长度==B），张量 S1/S2 = max(seqused)；
  kernel 保证：DEAL_ZERO 行清零 + needInitOutput 全量预清零（BNSD 变长 padding 判定）
"""


# ===== seqused 模式助手 =====
def _sq(s, n):
    return [s] * n  # 全等长


def _sq_zf(s, n):
    return [0] + [s] * (n - 1)  # 首 batch=0


def _sq_zl(s, n):
    return [s] * (n - 1) + [0]  # 末 batch=0


def _sq_alt(s, n):
    return [s if i % 2 == 0 else 0 for i in range(n)]  # 交替 0


def _sq_step(n):
    return [i * 64 + 1 for i in range(n)]  # 递增不定长


def _sq_mix(s, n):
    return [s] * n if n <= 1 else [1] + [s] * (n - 2) + [1]  # 两头窄中间宽


_BASE = []


def _a(name, b, nq, sq_q, sq_kv, nkv=1):
    _BASE.append(
        {
            "name": name,
            "B": b,
            "N_q": nq,
            "N_kv": nkv,
            "D": 128,
            "cu_seqlens_q": None,
            "cu_seqlens_kv": None,
            "seqused_q": sq_q,
            "seqused_kv": sq_kv,
            "enable_pa": False,
            "kv_cache_layout": None,
            "block_size": None,
            "mask_mode": 0,
            "q_scale_layout": "BNSD",
            "p_scale": 1.0,
            "enable_lse": False,
        }
    )


# ===== 1. 基础冒烟（bN2 单核：1 行 → 1 核，S1/S2 各一个 base 块）=====
_a("SMOKE_B1", 1, 1, [256], [256])

# ===== 2. S1 边值扫描（KVS256 固定；分形/对齐边界两侧 ±1）=====
_S1_EDGES = [
    1,
    2,
    31,
    32,
    33,
    63,
    64,
    65,
    95,
    96,
    97,
    127,
    128,
    129,
    159,
    160,
    161,
    191,
    192,
    193,
    223,
    224,
    225,
    255,
    256,
    257,
    319,
    320,
    383,
    384,
    385,
    447,
    448,
    511,
    512,
]
for _s1 in _S1_EDGES:
    _a(f"S1_{_s1}", 1, 1, [_s1], [256])

# ===== 3. S2 边值扫描（QS256 固定；含任意值尾块与大值多块）=====
_S2_EDGES = [
    1,
    2,
    31,
    32,
    33,
    63,
    64,
    65,
    95,
    96,
    97,
    100,
    127,
    128,
    129,
    159,
    160,
    191,
    192,
    193,
    223,
    224,
    255,
    256,
    257,
    319,
    320,
    383,
    384,
    385,
    447,
    448,
    511,
    512,
    556,
    832,
    767,
    768,
    769,
    1023,
    1024,
    1025,
    2047,
    2048,
    2049,
]
for _s2 in _S2_EDGES:
    _a(f"S2_{_s2}", 1, 1, [256], [_s2])

# ===== 4. S1×S2 关键边值交叉（含 S2=4096 十六块跨块累积链）=====
_S1X = [1, 32, 64, 128, 192, 256, 320, 384, 512]
_S2X = [1, 64, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096]
for _s1 in _S1X:
    for _s2 in _S2X:
        _a(f"X_S1_{_s1}_S2_{_s2}", 1, 1, [_s1], [_s2])

# ===== 5. GQA/MHA 头维（G = N_q/N_kv；折叠头 realN2 = n2×G, realG=1）=====
for _g in [2, 3, 4, 8, 16, 32]:
    _a(f"G_{_g}", 1, _g, [256], [256])
_a("MHA_Nq2Nkv2", 1, 2, [256], [256], nkv=2)  # 多 KV 头各持 KV（区别于 GQA 共享）
_a("MHA_Nq8Nkv8", 1, 8, [256], [256], nkv=8)

# ===== 6. B/bN2 行分布（行 = B×N_q，跨 32 核切分；B48 = 核内多行）=====
for _b in [2, 3, 4, 8, 16, 32]:
    _a(f"B_{_b}", _b, 1, _sq(256, _b), _sq(256, _b))
_a("B_48", 48, 1, _sq(256, 48), _sq(256, 48))

# ===== 7. per-batch 变长（无 0 值；tensor S1/S2 = max(seqused)）=====
for _b in [2, 3, 8, 32]:
    _a(f"V_Qstep_B{_b}", _b, 1, _sq_step(_b), _sq(256, _b))
    _a(f"V_Kstep_B{_b}", _b, 1, _sq(256, _b), _sq_step(_b))
    _a(f"V_Qmix_B{_b}", _b, 1, _sq_mix(256, _b), _sq(256, _b))
    _a(f"V_Kmix_B{_b}", _b, 1, _sq(256, _b), _sq_mix(256, _b))
_a("V_B2_256x100_832x65", 2, 1, [256, 100], [832, 65])  # 满宽 × 非对齐尾
_a("V_B3_triple", 3, 1, [192, 444, 1], [100, 257, 832])  # 三重变长组合

# ===== 8. seq_used=0 空批（DEAL_ZERO：q=0 行全清 / kv=0 行清零；LSE 孪生验证 -inf/0 语义）=====
for _b in [2, 3, 8, 32]:
    _a(f"Z_Q0first_B{_b}", _b, 1, _sq_zf(256, _b), _sq(256, _b))
    _a(f"Z_K0first_B{_b}", _b, 1, _sq(256, _b), _sq_zf(256, _b))
    _a(f"Z_Q0last_B{_b}", _b, 1, _sq_zl(256, _b), _sq(256, _b))
    _a(f"Z_K0last_B{_b}", _b, 1, _sq(256, _b), _sq_zl(256, _b))
    _a(f"Z_Q0alt_B{_b}", _b, 1, _sq_alt(256, _b), _sq(256, _b))
    _a(f"Z_K0alt_B{_b}", _b, 1, _sq(256, _b), _sq_alt(256, _b))
_a("ZM_Q0K0_B2", 2, 1, [0, 256], [256, 0])  # 双轴：b0 q=0 / b1 kv=0
_a("ZM_B4_cross", 4, 1, [0, 256, 0, 128], [256, 0, 65, 832])  # 双轴交错 + 非对齐变长

# ===== 9. S2=1 边界家族（单 key：k=align64(1)=64 + P 零填充 + softmax 尾行单行链）=====
_a("K1_G4", 1, 4, [256], [1])
_a("K1_G16", 1, 16, [256], [1])
_a("K1_MHA2", 1, 2, [256], [1], nkv=2)
_a("K1_B2", 2, 1, [256, 256], [1, 1])
_a("K1_B3_mix", 3, 1, [256, 256, 256], [1, 256, 1])
_a("K1_B32", 32, 1, _sq(256, 32), _sq(1, 32))

# ===== 10. 交叉组合（维度两两叠加：变长/空批 × 头维/批维）=====
for _s1 in [1, 64, 128, 256, 512]:
    for _g in [2, 4, 8]:
        _a(f"C_S1_{_s1}_G_{_g}", 1, _g, [_s1], [256])
for _s2 in [1, 64, 256, 1024, 4096]:
    for _g in [2, 4, 8]:
        _a(f"C_S2_{_s2}_G_{_g}", 1, _g, [256], [_s2])
for _b in [2, 4, 8, 16]:
    for _g in [2, 4, 8]:
        _a(f"C_B_{_b}_G_{_g}", _b, _g, _sq(256, _b), _sq(256, _b))
for _b in [2, 4, 8]:
    for _s1 in [1, 64, 256, 512]:
        _a(f"C_B_{_b}_S1_{_s1}", _b, 1, _sq(_s1, _b), _sq(256, _b))
for _b in [2, 4]:
    for _s1 in [64, 256]:
        _a(f"C_B_{_b}_S1_{_s1}_0f", _b, 1, _sq_zf(_s1, _b), _sq(256, _b))
for _b in [2, 4, 8]:
    for _s2 in [1, 64, 256, 2048]:
        _a(f"C_B_{_b}_S2_{_s2}", _b, 1, _sq(256, _b), _sq(_s2, _b))
for _b in [2, 4]:
    for _s2 in [64, 256]:
        _a(f"C_B_{_b}_S2_{_s2}_0f", _b, 1, _sq(256, _b), _sq_zf(_s2, _b))

# ===== T. 对齐场景：多 batch + GQA（S1 % 128 == 0, S2 % 512 == 0）=====

_a("T_G2_B2_S2_512", 2, 2, [128, 128], [512, 512])
_a("T_G4_B2_S2_1024", 2, 4, [256, 256], [1024, 1024])
_a("T_MHA2_B2_S2_512", 2, 2, [128, 128], [512, 512], nkv=2)
_a("T_G2_B2_S1_256_S2_2048", 2, 2, [256, 256], [2048, 2048])
_a("T_G16_B2_S2_512", 2, 16, [128, 128], [512, 512])  # G=16, b=2
_a("T_G4_B3_S2_1024", 3, 4, [128, 128, 128], [1024, 1024, 1024])  # G=4, b=3
_a("T_G2_B1_S1_512_S2_4096", 1, 2, [512], [4096])  # 单 batch, S1/S2 都多块


# ===== 11. 大 data range 极端动态范围看护（2026-11-30 新增）=====
# 背景：online row max 版本（commit e79f933ff）按「512 列 S2 task 一个 k 基 + 跨 task
# 滚动 row max」实现；固定-k（仅首 task 扫 row max）版本在后续 task 出现更大 logits 时
# P=2^(x·g−k0) 会超出 e4m3 表示范围（>448 饱和 / <2^-9 丢块），导致输出错行。
# data_range 旋钮控制 fp16 输入真实域幅度：q/k/v ∈ [offset−R, offset+R]（softmax 前
# 反量化值），量化 block scale 自适应（2 的幂），R=64 时部分 64 元素块 raw 顶到 448
# （e4m3 上界），同时经实测不触发 fp16 k 链/P 量化溢出（R=96 起出现 NaN 行，故取 64）。
# 设计意图：
#   - S2=512 单 task（无 k 漂移）→ 验证极端 range 下单 k 基量化/den 口径正确；
#   - S2=2048/8192 → 多 task 跨块滚动 k（固定-k 版本误差随 task 数增大）；
#   - S2=4808 → 尾 task ΣP8 den 路径（对齐 + 非对齐混合）；
#   - S1=1024 → 多行块 × 多 task；
#   - GQA2 → 头折叠下同一 k 链；
#   - S2=65536 → 最长 task 链（128 个 task）；
#   - offset=8 → logits 整体平移的绝对幅度覆盖（softmax 平移不变，压量化网格）。
def _a_dr(name, b, nq, sq_q, sq_kv, rng, nkv=1, offset=0.0):
    _a(name, b, nq, sq_q, sq_kv, nkv=nkv)
    _c = _BASE[-1]
    _c["data_range_q"] = _c["data_range_k"] = _c["data_range_v"] = rng
    if offset:
        _c["data_offset_q"] = _c["data_offset_k"] = _c["data_offset_v"] = offset


_EXTREME_R = 64.0
_a_dr("Datarange_EXTREME_R64_S1_128_S2_512", 1, 1, [128], [512], _EXTREME_R)
_a_dr("Datarange_EXTREME_R64_S1_128_S2_2048", 1, 1, [128], [2048], _EXTREME_R)
_a_dr("Datarange_EXTREME_R64_S1_128_S2_8192", 1, 1, [128], [8192], _EXTREME_R)
_a_dr("Datarange_EXTREME_R64_S1_128_S2_4808", 1, 1, [128], [4808], _EXTREME_R)
_a_dr("Datarange_EXTREME_R64_S1_1024_S2_4096", 1, 1, [1024], [4096], _EXTREME_R)
_a_dr("Datarange_EXTREME_R64_GQA2_S1_128_S2_4096", 1, 2, [128], [4096], _EXTREME_R)
_a_dr("Datarange_EXTREME_R64_S1_128_S2_65536", 1, 1, [128], [65536], _EXTREME_R)
_a_dr(
    "Datarange_EXTREME_R64_OFF8_S1_128_S2_2048",
    1,
    1,
    [128],
    [2048],
    _EXTREME_R,
    offset=8.0,
)


# ===== 12. 全 1 数据 + 外部 p_scale（原独立 LSE 用例集中的特有规格，2026-12-01 并入）=====
# 全 1 数据：q/k/v 恒为 1（R=0/offset=1）→ score 全等 → softmax 均匀 → attention 输出精确全 1，
#   同时 LSE 恒为 ln(S2 有效行数)；p_scale 非 1：外部 headroom 因子在 exp 后乘入 P，
#   rowSum 携带 p 因子（attention 分子分母自消，LSE = 基线 + ln(p_scale)），看护
#   pScale fp32->half 舍入与 ln(p) 通路。
def _a_spec(name, b, nq, sq_q, sq_kv, p_scale=1.0, rng=1.0, offset=0.0, nkv=1):
    _a(name, b, nq, sq_q, sq_kv, nkv=nkv)
    _c = _BASE[-1]
    _c["p_scale"] = p_scale
    _c["data_range_q"] = _c["data_range_k"] = _c["data_range_v"] = rng
    _c["data_range_qr"] = _c["data_range_kr"] = rng
    _c["data_offset_q"] = _c["data_offset_k"] = _c["data_offset_v"] = offset


_a_spec("ONES_S1_128_S2_512", 1, 1, [128], [512], rng=0.0, offset=1.0)
_a_spec("PScale_p0p5_S1_128_S2_2048", 1, 1, [128], [2048], p_scale=0.5)
_a_spec("PScale_p2_S1_128_S2_512", 1, 1, [128], [512], p_scale=2.0)
_a_spec("PScale_p1p5_S1_128_S2_2048", 1, 1, [128], [2048], p_scale=1.5)

# ===== 13. S1 跨行块边界家族（>512 非对齐；补回旧独立 LSE 集的 S1>512 边界，2026-12-01）=====
# 背景：第 2 节 S1 边值扫描止步 512，S1>512 的非对齐多行块（旧 LSE 集的 S1=513/520/1025）
# 在 func_rdv 矩阵中缺失；S1 跨过 512 后行块进入「整块 + 跨块尾行」组合，尾行 padding、
# bN2 行切分与 LSE 行 block 基准（k0 行槽）在跨块尾行上的语义需单独看护：
#   - 513/520：512 行块 + 1/8 行尾（对齐边界 +1 与 520−512=8 的余数）；
#   - 1025：两整行块 + 1 行尾（最小三行块跨度）；
#   - B2 [513,520]：变长跨块行（tensor S1=max=520，b0 尾行 padding 清零）；
#   - MHA（Nq=Nkv=2）/ GQA（G=4）：realN2 轴折叠下同一跨块尾行。
_a("S1X_513_S2_512", 1, 1, [513], [512])
_a("S1X_B2_513_520_S2_512", 2, 1, [513, 520], [512, 512])
_a("S1X_MHA2_1025_S2_1024", 1, 2, [1025], [1024], nkv=2)
_a("S1X_G4_513_S2_512", 1, 4, [513], [512])
_a("S1X_1025_S2_512", 1, 1, [1025], [512])
_a("S1X_520_S2_1024", 1, 1, [520], [1024])

# ===== 用例集：每个基础用例都生成 LSE 孪生（enable_lse=True，名字加 _LSE 后缀）=====
# 成对规则：_LSE 孪生除 name/enable_lse 外与基础用例完全一致（dict 浅拷贝，seqused 列表只读）。
# 基础用例先跑、孪生后跑：孪生未显式声明的 data_range* 继承自最后一个基础用例
# （= 模块默认 1.0/offset 0），与对应基础用例执行时的全局状态一致，输入数据同源。
CASES = list(_BASE)
for _c in _BASE:
    _twin = dict(_c)
    _twin["name"] = _c["name"] + "_LSE"
    _twin["enable_lse"] = True
    CASES.append(_twin)

# ===== 自校验：命名唯一 + seqused 长度 == B + Nq%Nkv + LSE 孪生成对 =====
_names = [c["name"] for c in CASES]
assert len(_names) == len(set(_names)), "用例重名"
assert len(CASES) == 2 * len(_BASE), "LSE 孪生数量不匹配"
for _c in CASES:
    assert len(_c["seqused_q"]) == _c["B"] == len(_c["seqused_kv"]), _c["name"]
    assert max(_c["seqused_q"]) > 0 and max(_c["seqused_kv"]) > 0, (
        _c["name"] + " 全零批不可构造"
    )
    assert _c["N_q"] % _c["N_kv"] == 0, _c["name"]
for _c in CASES:
    _is_twin = _c["name"].endswith("_LSE")
    assert _c["enable_lse"] is _is_twin, _c["name"] + " LSE 标志与命名不一致"
    if _is_twin:
        _base_name = _c["name"][: -len("_LSE")]
        assert any(b["name"] == _base_name for b in _BASE), (
            _c["name"] + " 找不到对应的基础用例"
        )
assert all(any(t["name"] == b["name"] + "_LSE" for t in CASES) for b in _BASE), (
    "存在缺少 LSE 孪生的基础用例"
)
