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
"""arch92 MxFP8 Softmax FP16（quant_mode=3）用例表 ↔ 算子入参的形状契约。

本模块只做「表格 → 18 个输入 slot 形状 + 属性」的纯 Python 推导，不依赖 torch/NPU，
同时被两处使用，保证两边口径不可能漂移：

  - ``paramset_to_csv_arch92.py``：把 pytest paramset（用例表）转成 ttk CSV；
  - ``impl/inputs.py``：ttk 调算子前按同一份推导校验 CSV slot 形状。

形状严格等于表格：表格给什么 B/N/seqused/D/layout/PA/mask，算子就拿到什么，
不按基本块对齐、不补 padding、不改 D。唯一由表格确定推导的量：

  S1 = max(seqused_q)               BNSD 的 q/dq 序列维（= 表格每批长度的上界）
  S2 = max(seqused_kv)              BNSD 的 k/v/dk/dv 序列维
  Tq = sum(slot_q)                  TND 的 q/dq 第 0 维（cu 差分，含 padding 行）
  Tkv = sum(slot_kv)                TND 的 k/v/dk 第 0 维（cu 差分，含 padding 行）
  Tv = sum(ceil(seqused_kv_b/64))    TND 的 v_descale 第 0 维（按 seqused 紧凑，与 attention 一致）
  blocks = sum(ceil(L_b/Bs))        PA_BNBD 的块数（Bs = block_size）

量化分组（与 kernel / pytest golden 一致）：
  Q/K descale 沿 D 每 32 元素一组 → (..., D//64, 2)，尾轴 2 为相邻两组配对；
  V descale 沿 S 每 32 行一组   → (..., ceil(S/64), D, 2)，同样两两配对。
"""

import math

QUANT_MODE = 3  # A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP16
GROUP_SIZE = 64  # descale 一行覆盖的元素/行数（2 个 32 元素量化组配对）
VSCALE_PACK = 2  # descale 尾轴 2 = 相邻两个量化组（配对打包）
ATTN_MASK_SHAPE = (2048, 2048)  # causal 用例的 attn_mask 占位形状（kernel 不读内容）
METADATA_DYNAMIC_SHAPE = (-1, -1)  # 动态 slot：ttk 视作 None，由 npu_preprocess 物化

# 18 个输入 slot，顺序与 op_host/quant_flash_attn_def.cpp 的 Input() 声明一致
SLOT_NAMES = (
    "q",
    "k",
    "v",
    "q_descale",
    "k_descale",
    "v_descale",
    "block_table",
    "p_scale",
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "seqused_q",
    "seqused_kv",
    "sinks",
    "attn_mask",
    "metadata",
    "v_tail",
    "block_table_tail",
    "seqused_v_tail",
)

SLOT_DTYPES = (
    "float8_e4m3fn",  # q
    "float8_e4m3fn",  # k
    "float8_e4m3fn",  # v
    "float8_e8m0",  # q_descale
    "float8_e8m0",  # k_descale
    "float8_e8m0",  # v_descale
    "int32",  # block_table
    "float32",  # p_scale
    "int32",  # cu_seqlens_q
    "int32",  # cu_seqlens_kv
    "int32",  # seqused_q
    "int32",  # seqused_kv
    "float32",  # sinks
    "int8",  # attn_mask
    "int32",  # metadata
    "bfloat16",  # v_tail
    "int32",  # block_table_tail
    "int32",  # seqused_v_tail
)

PRECISION_TOLERANCES = ((0.0078125, 0.0001, 0.005, 0.005, 10),)
ABSOLUTE_PRECISION = 1e-08


def ceil_div(a, b):
    return -(-int(a) // int(b))


def _slot_lens(case, key, seqused):
    """每 batch slot 长度（含 padding 行）。seqused 缺省时只按 cu_seqlens 差分。"""
    raw = case.get(key)
    if raw is None:
        return None if seqused is None else list(seqused)
    values = [int(x) for x in raw]
    if len(values) < 2 or values[0] != 0:
        raise ValueError(
            f"{case.get('name')}: {key}={values} 必须是长度 B+1 且首项为 0"
        )
    slots = [values[i + 1] - values[i] for i in range(len(values) - 1)]
    if seqused is not None:
        if len(slots) != len(seqused):
            raise ValueError(
                f"{case.get('name')}: {key} 段数 {len(slots)} 与 seqused 长度 {len(seqused)} 不一致"
            )
        for index, (slot, used) in enumerate(zip(slots, seqused)):
            if slot < used:
                raise ValueError(
                    f"{case.get('name')}: {key} 第 {index} 段 slot={slot} < seqused={used}"
                )
    return slots


def normalize_case(case):
    """把一条用例（paramset 的 case dict）归一化成纯标量/列表的几何描述。"""
    B = int(case["B"])
    max_seqlen_q = int(case.get("max_seqlen_q") or 0)
    max_seqlen_kv = int(case.get("max_seqlen_kv") or 0)

    D = int(case["D"])
    if D % GROUP_SIZE != 0:
        raise ValueError(f"{case.get('name')}: D={D} 不是 {GROUP_SIZE} 的整数倍")

    layout = str(case.get("input_layout") or "BNSD").upper()
    if layout not in ("BNSD", "BSND", "TND"):
        raise ValueError(f"{case.get('name')}: 不支持的 input_layout={layout}")

    mask_mode = int(case.get("mask_mode") or 0)
    if mask_mode not in (0, 3):
        raise ValueError(f"{case.get('name')}: 不支持的 mask_mode={mask_mode}")

    enable_pa = bool(case.get("enable_pa", False))
    kv_layout = str(case.get("kv_cache_layout") or "").upper()
    block_size = int(case.get("block_size") or 0)
    if enable_pa:
        if kv_layout not in ("PA_BNBD", "PA_BBND", "PA_NZ"):
            raise ValueError(
                f"{case.get('name')}: PA 只支持 PA_BNBD/PA_BBND/PA_NZ, 得到 {kv_layout}"
            )
        if block_size < 64 or block_size % 64 != 0:
            raise ValueError(
                f"{case.get('name')}: PA block_size={block_size} 必须是 >=64 且为 64 的整数倍"
            )

    layout_kv = kv_layout if enable_pa else layout
    seqused_absent_q = bool(case.get("seqused_q_absent", case.get("seqused_q") is None))
    seqused_absent_kv = bool(
        case.get("seqused_kv_absent", case.get("seqused_kv") is None)
    )

    def _used_lens(side, seqused, max_len, side_layout):
        """seqused 缺省时的每 batch 有效长度，与 host seq_len_checker 规则一致。"""
        if seqused is not None:
            values = [int(x) for x in seqused]
            if len(values) != B:
                raise ValueError(
                    f"{case.get('name')}: {side} 长度 {len(values)} 与 B={B} 不一致"
                )
            return values
        if side_layout == "TND":
            # TND 下 seqused 可选: kernel 回退到 cu_seqlens 差分
            return None
        if max_len > 0:
            return [max_len] * B
        raise ValueError(
            f"{case.get('name')}: layout={side_layout} 下 seqused 缺省时必须给 max_seqlen"
        )

    if enable_pa and seqused_absent_kv:
        raise ValueError(f"{case.get('name')}: PA 场景 seqused_kv 必传")

    seq_q = _used_lens("seqused_q", case.get("seqused_q"), max_seqlen_q, layout)
    seq_kv = _used_lens("seqused_kv", case.get("seqused_kv"), max_seqlen_kv, layout_kv)
    slot_q = _slot_lens(case, "cu_seqlens_q", seq_q)
    slot_kv = _slot_lens(case, "cu_seqlens_kv", seq_kv)
    if layout == "TND":
        if slot_q is None:
            raise ValueError(f"{case.get('name')}: TND 必须给 cu_seqlens_q")
        if seq_q is None:
            seq_q = slot_q
    elif slot_q is None:
        slot_q = seq_q
    if layout_kv == "TND":
        if slot_kv is None:
            raise ValueError(f"{case.get('name')}: layout_kv=TND 必须给 cu_seqlens_kv")
        if seq_kv is None:
            seq_kv = slot_kv
    elif slot_kv is None:
        slot_kv = seq_kv
    if len(slot_q) != B or len(slot_kv) != B:
        raise ValueError(
            f"{case.get('name')}: slot 长度 {len(slot_q)}/{len(slot_kv)} 与 B={B} 不一致"
        )

    softmax_scale = case.get("softmax_scale")
    softmax_scale = (
        1.0 / math.sqrt(D) if softmax_scale is None else float(softmax_scale)
    )

    if layout != "TND" and (slot_q != seq_q or slot_kv != seq_kv):
        raise ValueError(
            f"{case.get('name')}: 非 TND 布局不支持 cu_seqlens 覆盖，请用 S1_table/S2_table"
        )
    S1_table = int(case.get("S1_table") or max(seq_q))
    S2_table = int(case.get("S2_table") or max(seq_kv))
    if layout != "TND" and (S1_table > max(seq_q) or S2_table > max(seq_kv)):
        raise ValueError(
            f"{case.get('name')}: BNSD/BSND/PA 的表 S 必须等于 max(seqused)；"
            "需要输出 padding 行请用 TND cu_seqlens"
        )
    max_seqlen_q = max_seqlen_q if max_seqlen_q > 0 else max(seq_q)
    max_seqlen_kv = max_seqlen_kv if max_seqlen_kv > 0 else max(seq_kv)
    if S1_table < max(seq_q) or S2_table < max(seq_kv):
        raise ValueError(
            f"{case.get('name')}: 表 S 不能小于 max(seqused) "
            f"(S1_table={S1_table}, S2_table={S2_table})"
        )
    if max_seqlen_q < max(seq_q) or max_seqlen_kv < max(seq_kv):
        raise ValueError(
            f"{case.get('name')}: max_seqlen 不能小于 max(seqused) "
            f"(max_seqlen_q={max_seqlen_q}, max_seqlen_kv={max_seqlen_kv})"
        )

    return {
        "name": case.get("name"),
        "B": B,
        "N_q": int(case["N_q"]),
        "N_kv": int(case["N_kv"]),
        "D": D,
        "G": D // GROUP_SIZE,
        "seqused_q": seq_q,
        "seqused_kv": seq_kv,
        "seqused_absent_q": seqused_absent_q,
        "seqused_absent_kv": seqused_absent_kv,
        "S1": max(seq_q),
        "S2": max(seq_kv),
        "S1_table": S1_table,
        "S2_table": S2_table,
        "slot_q": slot_q,
        "slot_kv": slot_kv,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_kv": max_seqlen_kv,
        "Tq": sum(seq_q),
        "Tkv": sum(seq_kv),
        "Tv": sum(ceil_div(x, GROUP_SIZE) for x in seq_kv),
        "Tq_slot": sum(slot_q),
        "Tkv_slot": sum(slot_kv),
        "layout": layout,
        "enable_pa": enable_pa,
        "kv_cache_layout": kv_layout if enable_pa else None,
        "block_size": block_size,
        "pa_shuffle_blocks": bool(case.get("pa_shuffle_blocks", False))
        if enable_pa
        else False,
        "mask_mode": mask_mode,
        "p_scale": 1.0 if case.get("p_scale") is None else float(case["p_scale"]),
        "enable_lse": bool(case.get("enable_lse", False)),
        "softmax_scale": softmax_scale,
    }


def pa_block_counts(geo):
    """每 batch 的 PA 块数与块表列数。"""
    bs = geo["block_size"]
    blocks = [ceil_div(x, bs) for x in geo["seqused_kv"]]
    return blocks, int(sum(blocks)), max(blocks)


def slot_shapes(geo):
    """按几何描述给出 18 个 slot 形状（None = 该 slot 不入参）。"""
    B, N_q, N_kv, D, G = (
        geo["B"],
        geo["N_q"],
        geo["N_kv"],
        geo["D"],
        geo["G"],
    )
    S1, S2 = geo["S1"], geo["S2"]
    tnd = geo["layout"] == "TND"
    bsnd = geo["layout"] == "BSND"
    pair = (VSCALE_PACK,)

    # q / q_descale：Q 跟随 input_layout（TND 用 slot 长度，含 padding 行）
    if tnd:
        q_shape = (geo["Tq_slot"], N_q, D)
        q_descale_shape = (geo["Tq_slot"], N_q, G) + pair
    elif bsnd:
        q_shape = (B, geo["S1_table"], N_q, D)
        q_descale_shape = (B, geo["S1_table"], N_q, G) + pair
    else:
        q_shape = (B, N_q, geo["S1_table"], D)
        q_descale_shape = (B, N_q, geo["S1_table"], G) + pair

    if geo["enable_pa"]:
        _, nblocks, max_blocks = pa_block_counts(geo)
        bs = geo["block_size"]
        pa_layout = geo["kv_cache_layout"]
        if pa_layout == "PA_BBND":
            kv_shape = (nblocks, bs, N_kv, D)
            k_descale_shape = (nblocks, bs, N_kv, G) + pair
            v_descale_shape = (nblocks, bs // GROUP_SIZE, N_kv, D) + pair
        elif pa_layout == "PA_NZ":
            kv_shape = (nblocks, N_kv, D // 32, bs, 32)
            k_descale_shape = (nblocks, N_kv, bs // 16, G, 16) + pair
            v_descale_shape = (
                nblocks,
                N_kv,
                D // 16,
                bs // GROUP_SIZE,
                16,
            ) + pair
        else:
            kv_shape = (nblocks, N_kv, bs, D)
            k_descale_shape = (nblocks, N_kv, bs, G) + pair
            v_descale_shape = (nblocks, N_kv, bs // GROUP_SIZE, D) + pair
        block_table_shape = (B, max_blocks)
        # PA 的 KV 走块表寻址, 不读 cu_seqlens_kv; q 仍是 TND 时算子要求 cu_seqlens_q
        cu_q = (B + 1,) if tnd else None
        cu_kv = None
    else:
        if tnd:
            kv_shape = (geo["Tkv_slot"], N_kv, D)
            k_descale_shape = (geo["Tkv_slot"], N_kv, G) + pair
            v_descale_shape = (geo["Tv"], N_kv, D) + pair
            cu_q = (B + 1,)
            cu_kv = (B + 1,)
        elif bsnd:
            kv_shape = (B, geo["S2_table"], N_kv, D)
            k_descale_shape = (B, geo["S2_table"], N_kv, G) + pair
            v_descale_shape = (
                B,
                ceil_div(geo["S2_table"], GROUP_SIZE),
                N_kv,
                D,
            ) + pair
            cu_q = cu_kv = None
        else:
            kv_shape = (B, N_kv, geo["S2_table"], D)
            k_descale_shape = (B, N_kv, geo["S2_table"], G) + pair
            v_descale_shape = (
                B,
                N_kv,
                ceil_div(geo["S2_table"], GROUP_SIZE),
                D,
            ) + pair
            cu_q = cu_kv = None
        block_table_shape = None

    return [
        q_shape,  # 0 q
        kv_shape,  # 1 k
        kv_shape,  # 2 v
        q_descale_shape,  # 3 q_descale
        k_descale_shape,  # 4 k_descale
        v_descale_shape,  # 5 v_descale
        block_table_shape,  # 6 block_table
        (1,),  # 7 p_scale
        cu_q,  # 8 cu_seqlens_q
        cu_kv,  # 9 cu_seqlens_kv
        None if geo["seqused_absent_q"] else (B,),  # 10 seqused_q
        None if geo["seqused_absent_kv"] else (B,),  # 11 seqused_kv
        None,  # 12 sinks（mode 3 不支持）
        ATTN_MASK_SHAPE if geo["mask_mode"] != 0 else None,  # 13 attn_mask
        METADATA_DYNAMIC_SHAPE,  # 14 metadata（动态槽位）
        None,  # 15 v_tail（mode 3 不支持, 必须为 None）
        None,  # 16 block_table_tail
        None,  # 17 seqused_v_tail
    ]


def csv_attributes(geo):
    """ttk CSV attributes 列；键集合与 attention 侧用例表一致（只有 quant_mode 不同）。"""
    tnd = geo["layout"] == "TND"
    attrs = {
        "precision_tolerances": PRECISION_TOLERANCES,
        "absolute_precision": ABSOLUTE_PRECISION,
        "quant_mode": QUANT_MODE,
        "p_scale_value": geo["p_scale"],
        "cu_seqlens_q_values": _prefix_sum(geo["slot_q"]) if tnd else None,
        "cu_seqlens_kv_values": _prefix_sum(geo["slot_kv"]) if tnd else None,
        "seqused_q_values": (
            None if geo["seqused_absent_q"] else list(geo["seqused_q"])
        ),
        "seqused_kv_values": (
            None if geo["seqused_absent_kv"] else list(geo["seqused_kv"])
        ),
        "softmax_scale": geo["softmax_scale"],
        "mask_mode": geo["mask_mode"],
        "win_left": -1,
        "win_right": -1,
        "max_seqlen_q": (
            geo["max_seqlen_q"] if (tnd or geo["seqused_absent_q"]) else -1
        ),
        "max_seqlen_kv": (
            geo["max_seqlen_kv"] if (tnd or geo["seqused_absent_kv"]) else -1
        ),
        "layout_q": geo["layout"],
        "layout_q_descale": geo["layout"],
        "layout_kv": geo["kv_cache_layout"] or geo["layout"],
        "layout_out": geo["layout"],
        "return_softmax_lse": geo["enable_lse"],
        "N_q": geo["N_q"],
        "N_kv": geo["N_kv"],
        "D": geo["D"],
        "head_dim_v": geo["D"],
        "enable_pa": geo["enable_pa"],
        "kv_cache_layout": geo["kv_cache_layout"],
        "q_scale_layout": geo["layout"],
        "block_size": geo["block_size"] if geo["enable_pa"] else 0,
        "batch_size": geo["B"] if geo["seqused_absent_q"] else None,
    }
    if geo["mask_mode"] != 0:
        attrs["attn_mask_shape"] = ATTN_MASK_SHAPE
        attrs["attn_mask_dtype"] = "int8"
    return attrs


def _prefix_sum(values):
    out = [0]
    for value in values:
        out.append(out[-1] + int(value))
    return out


def check_slots(geo, shapes, where="csv", skip_dynamic=True):
    """校验 CSV 声明的 slot 形状与表格推导一致（不一致即报错，不做任何适配）。

    metadata 是动态槽位：它的行长由设备核数在设备上现算，CSV 只写占位
    ``(-1, -1)``，实际下发可能是 None 或设备上物化的张量，因此跳过严格比对。
    """
    expect = slot_shapes(geo)
    got = list(shapes)
    if len(got) != len(expect):
        raise ValueError(
            f"{geo['name']}: {where} 声明 {len(got)} 个 slot, 期望 {len(expect)} 个"
        )
    dynamic = (SLOT_NAMES.index("metadata"),) if skip_dynamic else ()
    padable = pad_seq_dims(geo)
    for index, (name, exp, act) in enumerate(zip(SLOT_NAMES, expect, got)):
        if index in dynamic:
            continue
        act_t = None if act is None else tuple(int(x) for x in act)
        if exp == act_t:
            continue
        if index in padable and exp is not None and act_t is not None:
            dim = padable[index]
            if len(exp) == len(act_t) and all(
                int(exp[i]) == int(act_t[i]) for i in range(len(exp)) if i != dim
            ):
                if int(act_t[dim]) >= int(exp[dim]):
                    continue  # 表声明更长：合法，数据补零到 slot
        raise ValueError(
            f"{geo['name']}: {where} slot {name} 形状 {act_t} 与表格 {exp} 不一致；"
            "表序列维/PA 页数只允许 >= 表格推导值，其余维必须相等（不允许按块对齐/改 D）"
        )
    return True


def pad_seq_dims(geo):
    """各 slot 的「可松弛维」下标；该维允许比表格推导值更长（表是唯一真值）。

    非 PA：q/k/v/descale 的序列维允许比 max(seqused) 长（decode padding）。
    PA：k/v/descale 的首维是页数，允许比 Σceil(seqused/bs) 多预分配，多出的页不参与计算。
    """
    tnd = geo["layout"] == "TND"
    qk_dim = 0 if tnd else (1 if geo["layout"] == "BSND" else 2)
    dims = {0: qk_dim, 3: qk_dim}  # q / q_descale 跟随 q 布局
    if geo["enable_pa"]:
        dims.update({1: 0, 2: 0, 4: 0, 5: 0})
    else:
        dims.update({1: qk_dim, 2: qk_dim, 4: qk_dim, 5: qk_dim})
    return dims


# -----------------------------------------------------------------------------------------------------------
# 算子实参 → 属性表 → 用例几何
# -----------------------------------------------------------------------------------------------------------
# golden/customize_inputs 的形参（如 layout_q / mask_mode / softmax_scale）按 Python 规则
# 不落在 **kwargs 里，只看 kwargs 会误判“attributes 缺 [layout_q]”。因此先把形参合并回
# 属性表，再由属性表还原几何；两个 hook 共用这一份。
def attrs_from_call(
    kwargs,
    quant_mode,
    mask_mode,
    softmax_scale,
    return_softmax_lse,
    layout_q,
    layout_q_descale,
    layout_kv,
    layout_out,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
):
    """把 hook 形参合并进 CSV 属性表（形参优先于缺省，kwargs 已有的不覆盖）。"""
    attrs = dict(kwargs)
    attrs.setdefault("quant_mode", int(quant_mode))
    attrs.setdefault("mask_mode", int(mask_mode))
    attrs.setdefault("softmax_scale", softmax_scale)
    attrs.setdefault("return_softmax_lse", bool(return_softmax_lse))
    attrs.setdefault("layout_q", layout_q)
    attrs.setdefault("layout_q_descale", layout_q_descale)
    attrs.setdefault("layout_kv", layout_kv)
    attrs.setdefault("layout_out", layout_out)
    attrs.setdefault("max_seqlen_q", max_seqlen_q)
    attrs.setdefault("max_seqlen_kv", max_seqlen_kv)
    attrs.setdefault("enable_pa", str(layout_kv).upper().startswith("PA_"))
    return attrs


def slot_shapes_from_args(slots):
    """从算子实参提取 slot 形状（None 保持 None），供 geo_from_attrs 回退推导。"""
    out = []
    for slot in slots:
        shape = getattr(slot, "shape", None)
        out.append(None if shape is None else tuple(int(x) for x in shape))
    return out


def geo_from_attrs(attrs, where="CSV attributes", slot_shapes=None):
    """按属性表还原用例几何。

    与 attention 主线 assets 口径对齐：seqused_q_values / seqused_kv_values 允许缺省，
    回退顺序为 cu_seqlens 差分 -> max_seqlen -> slot 形状；B / N_q / N_kv / D 缺失时
    也可从 slot 形状推导，避免同一份 CSV 在 mode3 插件下被拒。
    """
    shapes = list(slot_shapes) if slot_shapes is not None else [None] * 18
    layout = str(attrs.get("layout_q") or "").upper()
    kv_raw = attrs.get("kv_cache_layout") or attrs.get("layout_kv") or ""
    kv_layout = str(kv_raw).upper()
    enable_pa = kv_layout.startswith("PA_")
    layout_kv = kv_layout if enable_pa else layout
    cu_q = attrs.get("cu_seqlens_q_values")
    cu_kv = attrs.get("cu_seqlens_kv_values")
    seq_q_raw = attrs.get("seqused_q_values")
    seq_kv_raw = attrs.get("seqused_kv_values")
    max_q = attrs.get("max_seqlen_q")
    max_kv = attrs.get("max_seqlen_kv")

    # B：batch_size -> cu_seqlens_q -> seqused_q -> q slot B 维 -> 1
    if attrs.get("batch_size"):
        B = int(attrs["batch_size"])
    elif cu_q and len(cu_q) >= 2:
        B = len(cu_q) - 1
    elif seq_q_raw:
        B = len(seq_q_raw)
    elif shapes and shapes[0] is not None:
        B = int(shapes[0][0])
    else:
        B = 1

    def _seq_fallback(side, side_layout, pa_side):
        raw = seq_q_raw if side == "q" else seq_kv_raw
        if raw is not None:
            return [int(x) for x in raw], False
        cu = cu_q if side == "q" else cu_kv
        if side_layout == "TND" and cu and len(cu) >= 2:
            return [int(cu[i + 1]) - int(cu[i]) for i in range(len(cu) - 1)], True
        mx = max_q if side == "q" else max_kv
        if mx is not None and int(mx) > 0:
            return [int(mx)] * B, True
        shp = shapes[0] if side == "q" else shapes[1]
        if shp is not None and not pa_side:
            if side_layout == "TND":
                if B == 1:
                    return [int(shp[0])], True
            elif side_layout == "BSND":
                return [int(shp[1])] * B, True
            else:
                return [int(shp[2])] * B, True
        return None, True

    def _positive_or_slot(name, slot_index, axis):
        value = attrs.get(name)
        if value is not None and int(value) > 0:
            return int(value)
        shp = shapes[slot_index] if slot_index < len(shapes) else None
        if shp is not None and -len(shp) <= axis < len(shp):
            return int(shp[axis])
        return value

    q_head_axis = {"BNSD": 1, "BSND": 2, "TND": 1}.get(layout, 1)
    if enable_pa:
        kv_head_axis = 2 if kv_layout == "PA_BBND" else 1
    else:
        kv_head_axis = {"BNSD": 1, "BSND": 2, "TND": 1}.get(layout_kv, 1)
    N_q = _positive_or_slot("N_q", 0, q_head_axis)
    N_kv = _positive_or_slot("N_kv", 1, kv_head_axis)
    D = _positive_or_slot("D", 0, -1)

    seq_q, absent_q = _seq_fallback("q", layout, False)
    seq_kv, absent_kv = _seq_fallback("kv", layout_kv, enable_pa)
    if enable_pa and seq_kv_raw is None and not (max_kv and int(max_kv) > 0):
        raise ValueError(
            f"[{where}] PA 场景 seqused_kv 必传（缺省时需给 max_seqlen_kv 或可推导的 slot 形状）"
        )
    missing = [
        name
        for name, value in (
            ("seqused_q_values", seq_q),
            ("seqused_kv_values", seq_kv),
            ("N_q", N_q),
            ("N_kv", N_kv),
            ("D", D),
            ("layout_q", layout),
        )
        if value is None or value == ""
    ]
    if missing:
        raise ValueError(
            f"[{where}] 缺少 {missing}；请提供 seqused/max_seqlen/slot 形状，或使用 "
            "paramset_to_csv_arch92.py 生成用例。"
        )
    case = {
        "name": attrs.get("testcase_name"),
        "B": B,
        "N_q": N_q,
        "N_kv": N_kv,
        "D": D,
        "seqused_q": seq_q,
        "seqused_kv": seq_kv,
        "seqused_q_absent": absent_q,
        "seqused_kv_absent": absent_kv,
        "input_layout": attrs["layout_q"],
        "enable_pa": bool(enable_pa or attrs.get("enable_pa", False)),
        "kv_cache_layout": attrs.get("kv_cache_layout")
        or (kv_layout if enable_pa else None),
        "block_size": attrs.get("block_size"),
        "mask_mode": attrs.get("mask_mode", 0),
        "p_scale": attrs.get("p_scale_value", 1.0),
        "enable_lse": attrs.get("return_softmax_lse", False),
        "softmax_scale": attrs.get("softmax_scale"),
        "pa_shuffle_blocks": attrs.get("pa_shuffle_blocks", False),
        "max_seqlen_q": attrs.get("max_seqlen_q"),
        "max_seqlen_kv": attrs.get("max_seqlen_kv"),
    }
    if str(case["input_layout"]).upper() == "TND":
        case["cu_seqlens_q"] = attrs.get("cu_seqlens_q_values")
        case["cu_seqlens_kv"] = attrs.get("cu_seqlens_kv_values")
    return normalize_case(case)
