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
"""arch92 MxFP8 Softmax FP16（quant_mode=3）的 ttk 输入生成。

调用链（与 attention/assets/impl/inputs.py 一致）：

    ttk 按 CSV tensor_view_shapes 分配 18 个 slot
      → generate_qfa_arch92_inputs 读 attributes 还原几何（B/N/seqused/layout/PA/mask）
      → 按 seqused 生成 BNSD 数据（量化口径复用 impl/quant_flash_attn_arch92_golden.py）
      → 布局搬运：TND（q/k/v/descale）/ PA_BNBD（k/v/descale + block_table）
      → 原位写 slot（表序列维大于可见区时尾部补零）
      → 写 cu_seqlens / seqused / p_scale / block_table / attn_mask

数据口径与 impl/quant_flash_attn_arch92_golden.py 一致（同 seed / 同量化分组 / 同 e8m0 编码）：
Q/K 沿 D 每 32 元素一组 shared exponent，V 沿 S 每 32 行一组；descale 尾轴 2 为相邻
两组配对（golden 按两列展开成逐组再 ×32）。
"""

import logging
import sys
from pathlib import Path

import numpy
import torch

_IMPL_DIR = Path(__file__).resolve().parent
if str(_IMPL_DIR) not in sys.path:
    sys.path.insert(0, str(_IMPL_DIR))

import quant_flash_attn_arch92_golden as arch92_golden_mod  # noqa: E402
import arch92_sf16_layout as layout  # noqa: E402
import mxfp8_sf16_common as common  # noqa: E402

# attention 的 golden 模块自带 cu_seqlens 感知的 TND/PA 布局转换，直接复用
_ASSETS_DIR = _IMPL_DIR.parent
if str(_ASSETS_DIR) not in sys.path:
    sys.path.insert(0, str(_ASSETS_DIR))
import quant_flash_attn_golden as qfa_layout_mod  # noqa: E402

logger = logging.getLogger(__name__)

PA_BLOCK_SEED = 1234


def _cu_prefix(slot_lens):
    """每 batch slot 长度 -> cu_seqlens（首项 0）。"""
    out = [0]
    for slot in slot_lens:
        out.append(out[-1] + int(slot))
    return out


# ---------------------------------------------------------------------------
# 公共原语（与 attention/assets/impl/inputs.py 同名同职责）
# ---------------------------------------------------------------------------
def _empty_like_slot(slot, dtype):
    """按 CSV slot 形状生成同形空张量占位（slot 缺失时退化为长度 0）。

    用于 PA 空 cache 的透传: 测试脚本不做形状合法性校验，只保证脚本自身
    不下标越界，合法性/报错交给算子侧。
    """
    if slot is None:
        return torch.zeros(0, dtype=dtype)
    return torch.zeros(tuple(slot.shape), dtype=dtype)


def _pad_seq_dim_to_slot(src, slot, layout):
    """序列维小于 CSV slot 时在尾部补零（seqused 之后的行不参与计算）。

    CSV 允许 k/v 的 S 大于 seqused 最大值（decode padding）。布局转换函数按
    max(seqused) 截断，这里补回 slot 长度；仅序列维不同、其余维一致时生效。
    """
    dim = {"TND": 0, "BSND": 1, "BSH": 1, "BNSD": 2}.get((layout or "").upper())
    if dim is None or slot is None or src is None:
        return src
    if len(src.shape) != len(slot.shape):
        return src
    if tuple(src.shape) == tuple(slot.shape):
        return src
    if any(
        int(src.shape[i]) != int(slot.shape[i])
        for i in range(len(src.shape))
        if i != dim
    ):
        return src
    if int(src.shape[dim]) >= int(slot.shape[dim]):
        return src
    pad_shape = list(src.shape)
    pad_shape[dim] = int(slot.shape[dim]) - int(src.shape[dim])
    zeros = torch.zeros(pad_shape, dtype=src.dtype)
    return torch.cat([src, zeros], dim=dim)


def _pad_blocks_to_slot(src, slot):
    """PA 分页 KV 的首维是页数：表多预分配的页在尾部补零（不会被访问）。

    仅首维不同、其余维一致时生效；页数以 CSV slot 为准。
    """
    if src is None or slot is None or len(src.shape) != len(slot.shape):
        return src
    if tuple(src.shape) == tuple(slot.shape):
        return src
    if any(int(src.shape[i]) != int(slot.shape[i]) for i in range(1, len(src.shape))):
        return src
    if int(src.shape[0]) >= int(slot.shape[0]):
        return src
    pad_shape = list(src.shape)
    pad_shape[0] = int(slot.shape[0]) - int(src.shape[0])
    zeros = torch.zeros(pad_shape, dtype=src.dtype)
    return torch.cat([src, zeros], dim=0)


def _inplace_write(slot, source, slot_name):
    """把 source 原位写进 slot；形状不一致直接报错（补零在调用前完成）。"""
    if slot is None:
        if source is not None and int(source.numel()) > 0:
            raise ValueError(
                f"[INPUTS-arch92] {slot_name} 计算得到 {tuple(source.shape)}，但 CSV 未声明该 slot"
            )
        return
    if tuple(slot.shape) != tuple(source.shape):
        raise ValueError(
            f"[INPUTS-arch92] {slot_name} 形状不一致: CSV slot {tuple(slot.shape)} "
            f"!= 计算值 {tuple(source.shape)}；表序列维/PA 页数只允许 >= 表格推导值"
        )
    if isinstance(slot, torch.Tensor):
        if slot.dtype == source.dtype:
            slot.copy_(source)
        elif slot.dtype in (torch.uint8, torch.int8) and source.dtype.itemsize == 1:
            slot.copy_(source.view(torch.uint8).view(slot.dtype))
        else:
            slot.copy_(source.to(slot.dtype))
        return
    array = numpy.asarray(slot)
    if array.dtype.itemsize == 1 and source.dtype.itemsize == 1:
        bits = source.view(torch.uint8).numpy()
        array[...] = bits.view(array.dtype)
    else:
        array[...] = source.numpy().astype(array.dtype, copy=False)


def _write_int32_list(slot, values, slot_name):
    """把 attributes 里的 int 值列表写进 CSV tensor slot（覆盖 ttk 随机生成）。

    空 slot（shape (0,)，无数据）或 values 为 None 时跳过。
    dst 可为 numpy 或 CPU torch tensor（ttk 经 backend.inputs_from_numpy 传入）。

    按 slot 的目标 dtype 写入（不硬编码 int32）——保留 CSV tensor_dtypes。
    正常用例 slot 是 int32；异常用例若把 cu_seqlens/seqused 设为 int8，
    此处用 int8 写（值可能溢出并抛错，或被 AICPU 校验拦截），tensor_dtypes 真正生效。
    """
    if slot is None:
        return
    if values is None:
        return
    # 空 slot（shape (0,)，无数据）→ 跳过，不覆盖（PA 布局下 cu_seqlens/seqused 可能
    # 留空，属性 value 是无意义的残留值）。
    if isinstance(slot, torch.Tensor):
        if slot.numel() == 0:
            return
    elif numpy.asarray(slot).size == 0:
        return
    if isinstance(slot, torch.Tensor):
        arr = torch.as_tensor(list(values), dtype=slot.dtype)
        if tuple(slot.shape) != tuple(arr.shape):
            raise ValueError(
                f"[INPUTS] {slot_name} shape mismatch: CSV slot {tuple(slot.shape)} "
                f"!= attribute value {tuple(arr.shape)} ({values!r}). "
                f"Check Excel shape vs cu_seqlens/seqused value."
            )
        slot.copy_(arr)
    else:
        target_dtype = numpy.asarray(slot).dtype
        arr = numpy.array(list(values), dtype=target_dtype)
        if tuple(slot.shape) != tuple(arr.shape):
            raise ValueError(
                f"[INPUTS] {slot_name} shape mismatch: CSV slot {tuple(slot.shape)} "
                f"!= attribute value {tuple(arr.shape)} ({values!r}). "
                f"Check Excel shape vs cu_seqlens/seqused value."
            )
        slot[...] = arr


def _write_optional_p_scale(p_scale, value):
    """往可选的 p_scale tensor 槽写标量; 槽是 None 时保持 absent。

    p_scale: tensor_view_shapes 里的 p_scale 槽 (None 表示算子不传该输入)
    value:   要写入的标量 (来自 CSV attributes 的 p_scale_value, 缺失时 1.0)
    """
    if p_scale is None:
        return
    if isinstance(value, torch.Tensor):
        value = float(value.item())
    p_scale[...] = float(value)


def _write_causal_mask(slot, mask_mode, mask_shape):
    """mask_mode != 0 时生成上三角 causal mask 写入 attn_mask slot。

    直调 op 后主算子的 attn_mask 直接来自 CSV slot (ttk 随机生成), 需在这里用与
    golden _build_causal_mask 一致的方式重建: triu(ones, diagonal=1)。
    mask_mode == 0 或 slot 为 None 时跳过。
    """
    if mask_mode == 0 or slot is None:
        return
    shape = tuple(int(v) for v in mask_shape) if mask_shape else (2048, 2048)
    causal = torch.triu(torch.ones(shape, dtype=torch.int8), diagonal=1)
    if isinstance(slot, torch.Tensor):
        if tuple(slot.shape) != tuple(causal.shape):
            raise ValueError(
                f"[INPUTS] attn_mask shape mismatch: CSV slot {tuple(slot.shape)} "
                f"!= causal {tuple(causal.shape)}"
            )
        slot.copy_(causal.to(slot.dtype))
    else:
        arr = causal.numpy().astype(numpy.asarray(slot).dtype)
        if tuple(slot.shape) != tuple(arr.shape):
            raise ValueError(
                f"[INPUTS] attn_mask shape mismatch: CSV slot {tuple(slot.shape)} "
                f"!= causal {tuple(arr.shape)}"
            )
        slot[...] = arr


# ---------------------------------------------------------------------------
# 形状契约（mode 3 专用）
# ---------------------------------------------------------------------------
def _slot_shapes(slots):
    return [
        None if slot is None else tuple(int(x) for x in slot.shape) for slot in slots
    ]


def _check_slots(geo, slots):
    """算子入参形状必须与表格契约一致（序列维允许更大）。"""
    layout.check_slots(geo, _slot_shapes(slots), where="算子入参")


def _quantize_bnsd(geo, golden):
    """生成 BNSD 逻辑数据（fp8 + 5D e8m0 descale），seed 与传入的 golden 模块一致。"""
    batch, n_q, n_kv, head_dim = geo["B"], geo["N_q"], geo["N_kv"], geo["D"]
    seq_q, seq_kv = geo["S1"], geo["S2"]

    torch.manual_seed(golden.SEED_Q)
    q_fp16 = (
        torch.rand(batch, n_q, seq_q, head_dim, dtype=torch.float16) * 2 - 1
    ) * 1.0
    torch.manual_seed(golden.SEED_K)
    k_fp16 = (
        torch.rand(batch, n_kv, seq_kv, head_dim, dtype=torch.float16) * 2 - 1
    ) * 1.0
    torch.manual_seed(golden.SEED_V)
    v_fp16 = (
        torch.rand(batch, n_kv, seq_kv, head_dim, dtype=torch.float16) * 2 - 1
    ) * 1.0

    q_scale = golden._get_qk_block_scale(q_fp16.float())
    k_scale = golden._get_qk_block_scale(k_fp16.float())
    v_scale = golden._get_v_block_scale(v_fp16.float())

    q_fp8 = golden._quantize_qk(q_fp16.float(), q_scale)
    k_fp8 = golden._quantize_qk(k_fp16.float(), k_scale)
    v_fp8 = golden._quantize_v(v_fp16.float(), v_scale)

    def _packed_qk(scale, label):
        return golden._pack_qk_scale(
            golden.fp32_to_e8m0fnu(golden.sanitize_e8m0_scale(scale, label))
        )

    def _packed_v(scale, label):
        return golden._pack_v_scale(
            golden.fp32_to_e8m0fnu(golden.sanitize_e8m0_scale(scale, label))
        )

    return {
        "q": q_fp8,
        "k": k_fp8,
        "v": v_fp8,
        "q_descale": _packed_qk(q_scale, "q_scale"),
        "k_descale": _packed_qk(k_scale, "k_scale"),
        "v_descale": _packed_v(v_scale, "v_scale"),
    }


# ---------------------------------------------------------------------------
# quant_mode=3：A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP16
# ---------------------------------------------------------------------------
def generate_qfa_arch92_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dequant_scale_q: torch.Tensor,
    dequant_scale_k: torch.Tensor,
    dequant_scale_v: torch.Tensor,
    quant_mode: int,
    block_table: torch.Tensor,
    p_scale: torch.Tensor,
    cu_seqlens_q_t: torch.Tensor,
    cu_seqlens_kv_t: torch.Tensor,
    seqused_q_t: torch.Tensor,
    seqused_kv_t: torch.Tensor,
    sinks_t: torch.Tensor,
    attn_mask_t: torch.Tensor,
    metadata_t: torch.Tensor,
    v_tail: torch.Tensor = None,
    block_table_tail: torch.Tensor = None,
    seqused_v_tail: torch.Tensor = None,
    softmax_scale: float = 1.0,
    mask_mode: int = 0,
    win_left: int = -1,
    win_right: int = -1,
    max_seqlen_q: int = -1,
    max_seqlen_kv: int = -1,
    layout_q: str = "BNSD",
    layout_q_descale: str = "BNSD",
    layout_kv: str = "BNSD",
    layout_out: str = "BNSD",
    return_softmax_lse: bool = False,
    **kwargs,
) -> None:
    if int(quant_mode) != layout.QUANT_MODE:
        raise ValueError(
            f"[INPUTS-arch92] 该插件只处理 quant_mode={layout.QUANT_MODE}, 收到 {quant_mode}"
        )
    # 形参（layout_q/mask_mode/...）不会落进 kwargs，先合并回属性表再还原几何
    attrs = layout.attrs_from_call(
        kwargs,
        quant_mode=quant_mode,
        mask_mode=mask_mode,
        softmax_scale=softmax_scale,
        return_softmax_lse=return_softmax_lse,
        layout_q=layout_q,
        layout_q_descale=layout_q_descale,
        layout_kv=layout_kv,
        layout_out=layout_out,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
    )
    _slots = [
        q,
        k,
        v,
        dequant_scale_q,
        dequant_scale_k,
        dequant_scale_v,
        block_table,
        p_scale,
        cu_seqlens_q_t,
        cu_seqlens_kv_t,
        seqused_q_t,
        seqused_kv_t,
        sinks_t,
        attn_mask_t,
        metadata_t,
        v_tail,
        block_table_tail,
        seqused_v_tail,
    ]
    geo = layout.geo_from_attrs(
        attrs,
        where="INPUTS-arch92 CSV attributes",
        slot_shapes=layout.slot_shapes_from_args(_slots),
    )
    # CSV 的 layout 属性必须与算子实参一致（否则说明表格/插件口径不一致）
    if (
        str(layout_q).upper() != geo["layout"]
        or str(layout_out).upper() != geo["layout"]
    ):
        raise ValueError(
            f"[INPUTS-arch92] layout_q/layout_out={layout_q}/{layout_out} 与表格 "
            f"{geo['layout']} 不一致"
        )
    if geo["enable_pa"] and str(layout_kv).upper() not in (
        "PA_BNBD",
        "PA_BBND",
        "PA_NZ",
    ):
        raise ValueError(
            f"[INPUTS-arch92] PA 用例的 layout_kv 必须是 PA_BNBD/PA_BBND/PA_NZ, 收到 {layout_kv}"
        )
    _check_slots(
        geo,
        [
            q,
            k,
            v,
            dequant_scale_q,
            dequant_scale_k,
            dequant_scale_v,
            block_table,
            p_scale,
            cu_seqlens_q_t,
            cu_seqlens_kv_t,
            seqused_q_t,
            seqused_kv_t,
            sinks_t,
            attn_mask_t,
            metadata_t,
            v_tail,
            block_table_tail,
            seqused_v_tail,
        ],
    )

    golden = arch92_golden_mod
    data = _quantize_bnsd(geo, golden)
    seq_q, seq_kv = geo["seqused_q"], geo["seqused_kv"]

    final = dict(data)
    block_table_values = None
    if geo["enable_pa"]:
        blocks = [common.ceil_div(x, geo["block_size"]) for x in seq_kv]
        total_blocks = int(sum(blocks))
        table = common.pa_block_table(
            blocks, shuffle=geo["pa_shuffle_blocks"], seed=PA_BLOCK_SEED
        )
        # k/v/descale 的 PA 搬运复用 attention 的 mxfp8_pa_preprocessing（同 BnNBsD 语义），
        # 统一按 fp32 scale 入参、写槽前再编码回 e8m0。
        for key in ("k", "v"):
            final[key] = qfa_layout_mod.mxfp8_pa_preprocessing(
                data[key],
                seq_kv,
                geo["block_size"],
                table,
                is_scale=False,
                kv_layout=geo["kv_cache_layout"],
                total_blocks=total_blocks,
            )
        k_packed = arch92_golden_mod.e8m0_to_fp32(data["k_descale"])
        k_groups = k_packed.reshape(
            k_packed.shape[0], k_packed.shape[1], k_packed.shape[2], -1
        )
        final["k_descale"] = arch92_golden_mod.fp32_to_e8m0fnu(
            qfa_layout_mod.mxfp8_pa_preprocessing(
                k_groups,
                seq_kv,
                geo["block_size"],
                table,
                is_scale=True,
                is_vscale=False,
                kv_layout=geo["kv_cache_layout"],
                total_blocks=total_blocks,
            )
        )
        v_packed = arch92_golden_mod.e8m0_to_fp32(data["v_descale"])
        v_groups = torch.stack([v_packed[..., 0], v_packed[..., 1]], dim=-2)
        v_groups = v_groups.reshape(
            v_packed.shape[0], v_packed.shape[1], -1, v_packed.shape[3]
        )
        final["v_descale"] = arch92_golden_mod.fp32_to_e8m0fnu(
            qfa_layout_mod.mxfp8_pa_preprocessing(
                v_groups,
                seq_kv,
                geo["block_size"],
                table,
                is_scale=True,
                is_vscale=True,
                kv_layout=geo["kv_cache_layout"],
                total_blocks=total_blocks,
                group_size=32,
            )
        )
        # 表多预分配的页：按 CSV slot 首维补零，页数由表决定（与算子按首维取 totalBlockNum 一致）
        final["k"] = _pad_blocks_to_slot(final["k"], k)
        final["v"] = _pad_blocks_to_slot(final["v"], v)
        final["k_descale"] = _pad_blocks_to_slot(final["k_descale"], dequant_scale_k)
        final["v_descale"] = _pad_blocks_to_slot(final["v_descale"], dequant_scale_v)
        if geo["layout"] == "TND":
            cu_q = _cu_prefix(geo["slot_q"])
            final["q"] = qfa_layout_mod.convert_q_bnsd_to_layout(
                data["q"], seq_q, "TND", cu_seqlens=cu_q
            )
            qd = data["q_descale"]
            final["q_descale"] = qfa_layout_mod.convert_q_scale_bnsd_to_layout(
                qd.reshape(qd.shape[0], qd.shape[1], qd.shape[2], -1),
                seq_q,
                "TND",
                cu_seqlens=cu_q,
            )
        elif geo["layout"] == "BSND":
            # Q/Out 为 BSND, KV 仍是分页布局: 只换 Q 与 Q scale 的 N/S 两轴
            final["q"] = data["q"].permute(0, 2, 1, 3).contiguous()
            final["q_descale"] = data["q_descale"].permute(0, 2, 1, 3, 4).contiguous()
        block_table_values = table
    elif geo["layout"] == "TND":
        cu_q = _cu_prefix(geo["slot_q"])
        cu_kv = _cu_prefix(geo["slot_kv"])
        final["q"] = qfa_layout_mod.convert_q_bnsd_to_layout(
            data["q"], seq_q, "TND", cu_seqlens=cu_q
        )
        qd = data["q_descale"]
        final["q_descale"] = qfa_layout_mod.convert_q_scale_bnsd_to_layout(
            qd.reshape(qd.shape[0], qd.shape[1], qd.shape[2], -1),
            seq_q,
            "TND",
            cu_seqlens=cu_q,
        )
        final["k"] = qfa_layout_mod.convert_q_bnsd_to_layout(
            data["k"], seq_kv, "TND", cu_seqlens=cu_kv
        )
        final["v"] = qfa_layout_mod.convert_q_bnsd_to_layout(
            data["v"], seq_kv, "TND", cu_seqlens=cu_kv
        )
        kd = data["k_descale"]
        final["k_descale"] = qfa_layout_mod.convert_k_scale_bnsd_to_layout(
            kd.reshape(kd.shape[0], kd.shape[1], kd.shape[2], -1),
            seq_kv,
            "TND",
            cu_seqlens=cu_kv,
        )
        # 与 attention 一致：V scale 按 seqused 紧凑分行；kernel 的
        # V_SCALE_TND offsetCalculator 用 GetMxVscaleTBase(seqused)。
        final["v_descale"] = common.bnsd_to_tnd_vscale(
            data["v_descale"], seq_kv, pad_odd_group=True
        )
    elif geo["layout"] == "BSND":
        # BSND 与 BNSD 只差 N/S 换序: 数据 4D, 三份 descale 5D 统一交换第 1/2 轴
        final["q"] = data["q"].permute(0, 2, 1, 3).contiguous()
        final["k"] = data["k"].permute(0, 2, 1, 3).contiguous()
        final["v"] = data["v"].permute(0, 2, 1, 3).contiguous()
        for _name in ("q_descale", "k_descale", "v_descale"):
            final[_name] = data[_name].permute(0, 2, 1, 3, 4).contiguous()

    # 布局搬运后按表序列维补零，再原位写 slot
    slots = {
        "q (slot 0)": (q, final["q"]),
        "k (slot 1)": (k, final["k"]),
        "v (slot 2)": (v, final["v"]),
        "q_descale (slot 3)": (dequant_scale_q, final["q_descale"]),
        "k_descale (slot 4)": (dequant_scale_k, final["k_descale"]),
        "v_descale (slot 5)": (dequant_scale_v, final["v_descale"]),
    }
    for slot_name, (slot, source) in slots.items():
        padded = _pad_seq_dim_to_slot(source, slot, geo["layout"])
        _inplace_write(slot, padded, slot_name)

    _write_optional_p_scale(p_scale, geo["p_scale"])
    if block_table is not None and block_table_values is not None:
        _inplace_write(block_table, block_table_values, "block_table (slot 6)")

    _write_int32_list(
        cu_seqlens_q_t, kwargs.get("cu_seqlens_q_values"), "cu_seqlens_q (slot 8)"
    )
    _write_int32_list(
        cu_seqlens_kv_t, kwargs.get("cu_seqlens_kv_values"), "cu_seqlens_kv (slot 9)"
    )
    if seqused_q_t is not None:
        _write_int32_list(seqused_q_t, seq_q, "seqused_q (slot 10)")
    if seqused_kv_t is not None:
        _write_int32_list(seqused_kv_t, seq_kv, "seqused_kv (slot 11)")
    _write_causal_mask(
        attn_mask_t,
        geo["mask_mode"],
        tuple(getattr(attn_mask_t, "shape", (2048, 2048))),
    )

    logger.info(
        "[INPUTS-arch92] %s: layout=%s pa=%s q=%s k=%s v=%s dq=%s dk=%s dv=%s",
        kwargs.get("testcase_name"),
        geo["layout"],
        geo["enable_pa"],
        tuple(q.shape) if q is not None else None,
        tuple(k.shape) if k is not None else None,
        tuple(v.shape) if v is not None else None,
        tuple(dequant_scale_q.shape) if dequant_scale_q is not None else None,
        tuple(dequant_scale_k.shape) if dequant_scale_k is not None else None,
        tuple(dequant_scale_v.shape) if dequant_scale_v is not None else None,
    )
    return None
