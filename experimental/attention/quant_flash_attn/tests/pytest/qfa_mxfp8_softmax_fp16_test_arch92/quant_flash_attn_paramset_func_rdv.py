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
功能正确性 func_rdv 用例集：布局 x KV 模式 x 形状 x (mask, LSE) 的均衡矩阵。

矩阵 = 12 组合(BNSD/TND/BSND x 非PA/PA_BNBD/PA_BBND/PA_NZ)
     x 26 形状(D128 13 个 + D256 13 个)
     x 4 变体(mask0/3 x 是否输出 LSE)
每个组合 26x4 = 104 条，合计 1248 条；每种布局 416 条，PA 936 条、非 PA 312 条。

形状按基本块取值：m=128, n=512(D=128)/n=256(D=256)，VSCALE 组=64。
  S1 覆盖 m 的 ±1/倍数与 1；S2 覆盖 n 的 ±1/倍数、<n、>n 与长 K；
  GQA 覆盖 G=2/4/8/10；B 覆盖 1/2/4/8/32/64；变长覆盖均衡/不均衡/空批；
  QGTKV 覆盖 causal 且 KV<Q（前 Q-KV 行无可见 key）；p_scale 覆盖 1/<1/>1 与 448 上限；
  EMPTY 专项覆盖 Q=0 与 KV=0 batch，且 KV=0 用例分别覆盖 max_seqlen_q=-1 与显式值。

不构造表 padding：槽位长度等于 seqused（TND 由 cu_seqlens 差分表达），与 arch35 参考套件一致。
"""

# ===== 形状表 =====
# (name, B, N_q, N_kv, seqused_q, seqused_kv, p_scale[, max_seqlen_q])
_D128_SHAPES = [
    ("SMOKE_S1_128_S2_512", 1, 1, 1, [128], [512], 1.0),
    ("S1E_129_S2_512", 1, 1, 1, [129], [512], 46.0),
    ("S2E_256_S2_513", 1, 1, 1, [256], [513], 109.6),
    ("S2_128_S1_128", 1, 1, 1, [128], [128], 0.5),
    ("GQA8_S1_2048_S2_2048", 1, 8, 1, [2048], [2048], 194.1),
    ("GQA10_S1_5120_S2_5120", 1, 80, 8, [5120], [5120], 289.7),
    (
        "VL_B4_S1_MIX",
        4,
        8,
        2,
        [2048, 1024, 512, 256],
        [4096, 4096, 2048, 2048],
        430.307,
    ),
    ("QGTKV_S1_4096_S2_1024", 1, 1, 1, [4096], [1024], 448.0),
    ("DECODE_S1_128_S2_8192", 1, 16, 2, [128], [8192], 1.0),
    ("B64_S1_256_S2_512", 64, 4, 1, [256] * 64, [512] * 64, 1.0),
    ("MHA8_S1_512_S2_512", 1, 8, 8, [512], [512], 194.1),
    (
        "EMPTY_ZF_S1_512_B8",
        8,
        8,
        1,
        [512, 0, 512, 0, 512, 0, 512, 0],
        [512] * 8,
        1.0,
    ),
    (
        "EMPTY_KV_S1_512_B8",
        8,
        8,
        1,
        [512] * 8,
        [512, 0, 256, 0, 512, 0, 256, 0],
        1.0,
    ),
]

_D256_SHAPES = [
    ("D256_SMOKE_S1_128_S2_256", 1, 1, 1, [128], [256], 1.0),
    ("D256_S1E_129_S2_256", 1, 1, 1, [129], [256], 46.0),
    ("D256_S2E_256_S2_257", 1, 1, 1, [256], [257], 109.6),
    ("D256_S2_128_S1_128", 1, 1, 1, [128], [128], 0.25),
    ("D256_GQA8_S1_2048_S2_2048", 1, 8, 2, [2048], [2048], 194.1),
    ("D256_GQA4_S1_1024_S2_1024_B2", 2, 4, 1, [1024, 1024], [1024, 1024], 289.7),
    (
        "D256_VL_B4_S1_MIX",
        4,
        8,
        2,
        [2048, 1024, 512, 256],
        [4096, 4096, 2048, 2048],
        430.307,
    ),
    ("D256_QGTKV_S1_4096_S2_1024", 1, 1, 1, [4096], [1024], 448.0),
    ("D256_DECODE_S1_128_S2_8192", 1, 16, 2, [128], [8192], 1.0),
    ("D256_B32_S1_256_S2_512", 32, 2, 1, [256] * 32, [512] * 32, 1.0),
    ("D256_MHA4_S1_512_S2_512", 1, 4, 4, [512], [512], 194.1),
    (
        "D256_EMPTY_ZL_S1_512_B4",
        4,
        8,
        1,
        [512, 512, 512, 0],
        [512] * 4,
        1.0,
    ),
    (
        "D256_EMPTY_KV_MAXQ_S1_512_B4",
        4,
        8,
        1,
        [512] * 4,
        [512, 0, 256, 0],
        1.0,
        512,
    ),
]

_SHAPES = [(128, s) for s in _D128_SHAPES] + [(256, s) for s in _D256_SHAPES]

# (layout, kv_cache_layout, tag)
_COMBOS = [
    ("BNSD", None, "NOPA"),
    ("BNSD", "PA_BNBD", "PA_BNBD"),
    ("BNSD", "PA_BBND", "PA_BBND"),
    ("BNSD", "PA_NZ", "PA_NZ"),
    ("TND", None, "NOPA"),
    ("TND", "PA_BNBD", "PA_BNBD"),
    ("TND", "PA_BBND", "PA_BBND"),
    ("TND", "PA_NZ", "PA_NZ"),
    ("BSND", None, "NOPA"),
    ("BSND", "PA_BNBD", "PA_BNBD"),
    ("BSND", "PA_BBND", "PA_BBND"),
    ("BSND", "PA_NZ", "PA_NZ"),
]

# (tag, mask_mode, enable_lse)
_VARIANTS = [
    ("M0", 0, False),
    ("M3", 3, False),
    ("M0_LSE", 0, True),
    ("M3_LSE", 3, True),
]


def _cum_seqlens(lens):
    out = [0]
    for _x in lens:
        out.append(out[-1] + int(_x))
    return out


def _build_case(d, shape, shape_idx, combo, variant):
    name, b, n_q, n_kv, sq_q, sq_kv, p_scale = shape[:7]
    max_seqlen_q = shape[7] if len(shape) > 7 else -1
    layout, pa_layout, pa_tag = combo
    v_tag, mask_mode, enable_lse = variant

    # 槽位长度等于 seqused（TND 由 cu_seqlens 表达），不构造表 padding
    case = {
        "name": f"{name}_{layout}_{pa_tag}_{v_tag}",
        "B": b,
        "N_q": n_q,
        "N_kv": n_kv,
        "D": d,
        "cu_seqlens_q": _cum_seqlens(sq_q) if layout == "TND" else None,
        "cu_seqlens_kv": _cum_seqlens(sq_kv) if layout == "TND" else None,
        "seqused_q": list(sq_q),
        "seqused_kv": list(sq_kv),
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_kv": -1,
        "enable_pa": pa_layout is not None,
        "kv_cache_layout": pa_layout,
        "block_size": 512 if pa_layout is not None else None,
        "pa_shuffle_blocks": pa_layout is not None and shape_idx % 2 == 1,
        "mask_mode": mask_mode,
        "q_scale_layout": layout,
        "p_scale": p_scale,
        "enable_lse": enable_lse,
        "input_layout": layout,
    }
    return case


CASES = []
for _combo in _COMBOS:
    for _shape_idx, (_d, _shape) in enumerate(_SHAPES):
        for _variant in _VARIANTS:
            CASES.append(_build_case(_d, _shape, _shape_idx, _combo, _variant))

# ===== 自校验 =====
_names = [c["name"] for c in CASES]
assert len(_names) == len(set(_names)), "用例重名"
for _c in CASES:
    assert len(_c["seqused_q"]) == _c["B"] == len(_c["seqused_kv"]), _c["name"]
    assert max(_c["seqused_q"]) > 0 and max(_c["seqused_kv"]) > 0, (
        _c["name"] + " 全零批不可构造"
    )
    assert _c["N_q"] % _c["N_kv"] == 0, _c["name"]
    assert _c["mask_mode"] in (0, 3), _c["name"]

_combo_count = {}
for _c in CASES:
    _key = (_c["input_layout"], _c["kv_cache_layout"])
    _combo_count[_key] = _combo_count.get(_key, 0) + 1
for _key, _n in _combo_count.items():
    assert _n == 104, f"组合 {_key} 用例数 {_n} 应为 104"

_n_layout = {}
for _c in CASES:
    _n_layout[_c["input_layout"]] = _n_layout.get(_c["input_layout"], 0) + 1
assert _n_layout == {"BNSD": 416, "TND": 416, "BSND": 416}, _n_layout

_n_pa = sum(1 for _c in CASES if _c["enable_pa"])
assert _n_pa == 936 and len(CASES) - _n_pa == 312, (len(CASES), _n_pa)
assert len(CASES) == 1248, f"用例总数 {len(CASES)} 应为 1248"

for _c in CASES:
    assert _c["max_seqlen_q"] in (-1, max(_c["seqused_q"])), (
        _c["name"] + " max_seqlen_q 应为 -1 或 max(seqused_q)"
    )

_n_lse = sum(1 for _c in CASES if _c["enable_lse"])
assert _n_lse == 624, f"LSE 用例 {_n_lse} 应为 624"

_zero_kv_lse_tnd = [
    _c
    for _c in CASES
    if _c["input_layout"] == "TND"
    and _c["enable_lse"]
    and any(_v == 0 for _v in _c["seqused_kv"])
    and any(_v > 0 for _v in _c["seqused_q"])
]
assert any(_c["max_seqlen_q"] == -1 for _c in _zero_kv_lse_tnd)
assert any(_c["max_seqlen_q"] > 0 for _c in _zero_kv_lse_tnd)
assert any(_c["enable_pa"] for _c in _zero_kv_lse_tnd)
assert any(not _c["enable_pa"] for _c in _zero_kv_lse_tnd)

_ps = {_c["p_scale"] for _c in CASES}
assert {1.0, 0.5, 0.25, 46.0, 109.6, 194.1, 289.7, 430.307, 448.0} <= _ps, _ps

# 显式 cu_seqlens 的 TND 用例：槽位差分等于 seqused（不构造 padding）
for _c in CASES:
    if _c["cu_seqlens_q"] is None:
        continue
    for _key_cu, _key_seq in (
        ("cu_seqlens_q", "seqused_q"),
        ("cu_seqlens_kv", "seqused_kv"),
    ):
        _cu = _c[_key_cu]
        _lens = _c[_key_seq]
        _diffs = [_cu[_i + 1] - _cu[_i] for _i in range(len(_cu) - 1)]
        assert _diffs == list(_lens), _c["name"] + f" {_key_cu} 差分应等于 {_key_seq}"
