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
"""arch92 MxFP8 Softmax FP16（quant_mode=3）的 ttk CPU golden。

算子入参（可能就是 TND / PA_BNBD 布局）先按同一份形状契约逆变换回 BNSD，再交给
``impl/quant_flash_attn_arch92_golden.py`` 的 ``cpu_mxfp8_golden``（位级复现 kernel 的
fp16 softmax 链路），最后把 golden 输出搬回算子的输出布局：

  attn_out: BNSD (B, N, S1, D) / TND (T, N, D)
  lse     : BNSD (B, N, S1)    / TND (N, T)   —— 与 infershape 一致

golden 直接消费 slot 里的真实数据（不按 seed 重造），所以「表格→算子」的形状一旦
被改动，比对立刻体现，而不是被另一份数据掩盖。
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

_ASSETS_DIR = _IMPL_DIR.parent
if str(_ASSETS_DIR) not in sys.path:
    sys.path.insert(0, str(_ASSETS_DIR))
import quant_flash_attn_golden as qfa_layout_mod  # noqa: E402

logger = logging.getLogger(__name__)


def _to_torch_fp8(value):
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.float8_e4m3fn:
            return value
        if value.dtype == torch.uint8:
            return value.view(torch.float8_e4m3fn)
        return value.to(torch.float8_e4m3fn)
    array = numpy.asarray(value)
    if array.dtype == numpy.uint8:
        return torch.from_numpy(array).view(torch.float8_e4m3fn)
    return torch.from_numpy(array.view(numpy.uint8)).view(torch.float8_e4m3fn)


def _to_torch_e8m0(value):
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.float8_e8m0fnu:
            return value
        if value.dtype == torch.uint8:
            return value.view(torch.float8_e8m0fnu)
        if value.dtype in (torch.float32, torch.float64):
            # Promote 模式把 e8m0 抬成 float32：按 log2 反算指数还原编码（255 保留 NaN）
            v = value.detach().to(torch.float32)
            exp = torch.round(torch.log2(v))
            codes = (exp + 127.0).clamp(0.0, 255.0).to(torch.uint8)
            codes = torch.where(torch.isnan(v), torch.full_like(codes, 0xFF), codes)
            return codes.view(torch.float8_e8m0fnu)
        raise ValueError(f"_to_torch_e8m0: 不支持的 torch dtype {value.dtype}")
    array = numpy.asarray(value)
    if array.dtype == numpy.uint8:
        return torch.from_numpy(array).view(torch.float8_e8m0fnu)
    if array.dtype in (numpy.float32, numpy.float64):
        v = array.astype(numpy.float32)
        exp = numpy.rint(numpy.log2(v))
        codes = numpy.clip(exp + 127.0, 0.0, 255.0).astype(numpy.uint8)
        codes = numpy.where(numpy.isnan(v), 255, codes).astype(numpy.uint8)
        return torch.from_numpy(codes).view(torch.float8_e8m0fnu)
    return torch.from_numpy(array.view(numpy.uint8)).view(torch.float8_e8m0fnu)


def _to_torch_int32(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(torch.int32)
    return torch.from_numpy(numpy.asarray(value)).to(torch.int32)


def _to_torch_fp32(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(torch.float32)
    return torch.from_numpy(numpy.asarray(value)).to(torch.float32)


def _pad_seq_dim_to(t, target, dim, fill):
    """把序列维补齐到 CSV slot 长度（padding 行按无效行填充：out=0 / lse=inf）。"""
    if t is None or dim >= t.ndim:
        return t
    target = int(target)
    if int(t.shape[dim]) >= target:
        return t
    pad_shape = list(t.shape)
    pad_shape[dim] = target - int(t.shape[dim])
    if isinstance(fill, torch.Tensor):
        raise NotImplementedError("[GOLDEN-arch92] mode3 不支持 per-head fill（sinks）")
    padder = torch.full(pad_shape, float(fill), dtype=t.dtype)
    return torch.cat([t, padder], dim=dim)


def _cu_prefix(slot_lens):
    """每 batch slot 长度 -> cu_seqlens（首项 0）。"""
    out = [0]
    for slot in slot_lens:
        out.append(out[-1] + int(slot))
    return out


def _lse_pad_fill(sinks_t):
    """TND padding 行 LSE 填充值：无 sink 时为 inf（kernel 的 LSE 初值）。"""
    if sinks_t is not None:
        raise NotImplementedError(
            "[GOLDEN-arch92] mode3 不支持 sinks，无法按 sink[head] 填充 LSE"
        )
    return float("inf")


def _restore_to_bnsd(
    geo, q, k, v, q_descale, k_descale, v_descale, block_table, slot_q, slot_kv
):
    """算子入参（TND / PA_BNBD）→ BNSD 五元组，供 CPU golden 使用。

    TND 按 slot 长度还原（含 padding 行），golden 只计算 seqused 范围内的可见行。
    """
    seq_q, seq_kv = geo["seqused_q"], geo["seqused_kv"]
    s1 = max(slot_q) if geo["layout"] == "TND" else geo["S1"]
    s2 = max(slot_kv) if geo["layout"] == "TND" else geo["S2"]
    block_size = geo["block_size"]

    if geo["enable_pa"]:
        table = _to_torch_int32(block_table)
        if table is None:
            raise ValueError("[GOLDEN-arch92] PA 用例缺少 block_table")
        pa_layout = geo["kv_cache_layout"]
        if pa_layout == "PA_BBND":
            k = k.transpose(1, 2).contiguous()
            v = v.transpose(1, 2).contiguous()
            k_descale = k_descale.transpose(1, 2).contiguous()
            v_descale = v_descale.transpose(1, 2).contiguous()
        elif pa_layout == "PA_NZ":

            def _nz_data_to_bnbd(x):
                bn, n, d1, bs, d0 = x.shape
                return x.permute(0, 1, 3, 2, 4).reshape(bn, n, bs, d1 * d0).contiguous()

            def _nz_kscale_to_bnbd(x):
                bn, n, bs1, g, bs0, pair = x.shape
                return (
                    x.permute(0, 1, 2, 4, 3, 5)
                    .reshape(bn, n, bs1 * bs0, g, pair)
                    .contiguous()
                )

            def _nz_vscale_to_bnbd(x):
                bn, n, d1, g, d0, pair = x.shape
                return (
                    x.permute(0, 1, 3, 2, 4, 5)
                    .reshape(bn, n, g, d1 * d0, pair)
                    .contiguous()
                )

            k = _nz_data_to_bnbd(k)
            v = _nz_data_to_bnbd(v)
            k_descale = _nz_kscale_to_bnbd(k_descale)
            v_descale = _nz_vscale_to_bnbd(v_descale)
        k_b = common.pa_restore(k, block_size, seq_kv, table, seq_out=s2)
        # v_descale 按 seqused 每组 64 行，V 主体只需还原到 max(seqused)
        v_b = common.pa_restore(v, block_size, seq_kv, table, seq_out=max(seq_kv))
        kd_b = common.pa_restore(k_descale, block_size, seq_kv, table, seq_out=s2)
        vd_b = common.pa_descale_restore(
            v_descale, block_size, seq_kv, table, group=layout.GROUP_SIZE
        )
        if geo["layout"] == "TND":
            q_b = common.tnd_to_bnsd(q, slot_q, seq_out=s1)
            qd_b = common.tnd_to_bnsd(q_descale, slot_q, seq_out=s1)
        elif geo["layout"] == "BSND":
            q_b = q.transpose(1, 2).contiguous()
            qd_b = q_descale.transpose(1, 2).contiguous()
        else:
            q_b, qd_b = q, q_descale
        return q_b, k_b, v_b, qd_b, kd_b, vd_b

    if geo["layout"] == "TND":
        return (
            common.tnd_to_bnsd(q, slot_q, seq_out=s1),
            common.tnd_to_bnsd(k, slot_kv, seq_out=s2),
            common.tnd_to_bnsd(v, slot_kv, seq_out=max(seq_kv), valid_lens=seq_kv),
            common.tnd_to_bnsd(q_descale, slot_q, seq_out=s1),
            common.tnd_to_bnsd(k_descale, slot_kv, seq_out=s2),
            common.tnd_vscale_to_bnsd(v_descale, seq_kv, group=layout.GROUP_SIZE),
        )

    if geo["layout"] == "BSND":
        # BSND -> BNSD: 数据 4D 交换 N/S; 三份 descale 5D 交换第 1/2 轴
        return (
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            q_descale.transpose(1, 2).contiguous(),
            k_descale.transpose(1, 2).contiguous(),
            v_descale.transpose(1, 2).contiguous(),
        )

    return q, k, v, q_descale, k_descale, v_descale


def _read_causal_mask(mask, mask_mode, where="GOLDEN-arch92"):
    """读取 attn_mask 张量并校验其与 causal 上三角口径一致（mask_mode!=0 时必需）。"""
    if mask_mode == 0:
        return None
    if mask is None:
        raise ValueError(
            f"[{where}] mask_mode={mask_mode} 但 attn_mask 为空；host 校验要求传入 mask"
        )
    if isinstance(mask, torch.Tensor):
        tensor = mask
    else:
        tensor = torch.from_numpy(numpy.asarray(mask))
    if tensor.dim() < 2:
        raise ValueError(f"[{where}] attn_mask 维度非法: {tuple(tensor.shape)}")
    expected = torch.triu(
        torch.ones(tuple(tensor.shape[-2:]), dtype=torch.int8), diagonal=1
    )
    actual = tensor.reshape(tuple(tensor.shape[-2:])).to(torch.int8)
    if not torch.equal(actual, expected):
        raise ValueError(
            f"[{where}] attn_mask 内容与 causal 上三角不一致；"
            "inputs 应按 _write_causal_mask 写入 triu(ones, diagonal=1)"
        )
    return tensor


def _ttk_switches():
    """读取 TTK 全局 switches（非 TTK 环境返回 None）。"""
    try:
        from ttk.switches import get_global_storage
    except Exception:
        try:
            from ttk.utilities.container_utils import get_global_storage
        except Exception:
            return None
    try:
        return get_global_storage()
    except Exception:  # pylint: disable=broad-except
        return None


def _bench_enabled():
    """CLI 是否显式启用 --compare cross_check。"""
    storage = _ttk_switches()
    if storage is None:
        return False
    try:
        method = getattr(storage, "compare_method", None)
    except Exception:  # pylint: disable=broad-except
        return False
    return method is not None and str(method).lower() == "cross_check"


def _resolve_reference_mode(kwargs):
    """选择 golden 的计算角色: golden(两方) / bench(三方真值) / sectioned(XPU 参考).

    与 attention 的口径一致:
    - `_reference` 由 spec.third_party 入口显式注入;
    - 未显式指定时, golden_mode=Promote 或 cross_check 走 bench:
      goldens 落盘后即三方基准, sectioned 由 XPU 另出, 两者不同源;
    - 其余情况走原两方 golden.
    """
    mode = str(kwargs.get("_reference") or "").strip().lower()
    if mode in ("golden", "bench", "sectioned"):
        return mode
    if str(kwargs.get("golden_mode") or "").strip().lower() == "promote":
        return "bench"
    return "bench" if _bench_enabled() else "golden"


def cpu_qfa_arch92(
    q,
    k,
    v,
    dequant_scale_q,
    dequant_scale_k,
    dequant_scale_v,
    quant_mode,
    block_table,
    p_scale,
    cu_seqlens_q_t,
    cu_seqlens_kv_t,
    seqused_q_t,
    seqused_kv_t,
    sinks_t,
    attn_mask_t,
    metadata_t,
    v_tail=None,
    block_table_tail=None,
    seqused_v_tail=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BNSD",
    layout_q_descale="BNSD",
    layout_kv="BNSD",
    layout_out="BNSD",
    return_softmax_lse=False,
    **kwargs,
):
    if int(quant_mode) != layout.QUANT_MODE:
        raise ValueError(
            f"[GOLDEN-arch92] 该 golden 只处理 quant_mode={layout.QUANT_MODE}, 收到 {quant_mode}"
        )
    reference = _resolve_reference_mode(kwargs)
    # 形参(layout_q/mask_mode/...)不会落进 kwargs, 先合并回属性表再还原几何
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
        where="GOLDEN-arch92 CSV attributes",
        slot_shapes=layout.slot_shapes_from_args(_slots),
    )

    _read_causal_mask(attn_mask_t, geo["mask_mode"])

    slot_q = list(geo["slot_q"])
    slot_kv = list(geo["slot_kv"])
    q_b, k_b, v_b, qd_b, kd_b, vd_b = _restore_to_bnsd(
        geo,
        _to_torch_fp8(q),
        _to_torch_fp8(k),
        _to_torch_fp8(v),
        _to_torch_e8m0(dequant_scale_q),
        _to_torch_e8m0(dequant_scale_k),
        _to_torch_e8m0(dequant_scale_v),
        block_table,
        slot_q,
        slot_kv,
    )

    golden = arch92_golden_mod
    # golden 用模块级全局表达用例几何/精度语义，这里按本用例设置（纯 CPU 调用）
    golden.N_q = geo["N_q"]
    golden.N_kv = geo["N_kv"]
    golden.D = geo["D"]
    golden.SPARSE_MODE = geo["mask_mode"]
    golden.SEQUSED_Q = list(geo["seqused_q"])
    golden.SEQUSED_KV = list(geo["seqused_kv"])
    golden.INPUT_LAYOUT = "BNSD"  # 传入的已是 BNSD（输出布局另行转换）

    p_scale_t = _to_torch_fp32(p_scale)
    if p_scale_t is None:
        p_scale_t = torch.tensor([geo["p_scale"]], dtype=torch.float32)
    else:
        p_scale_t = p_scale_t.reshape(-1)[:1]

    if reference == "bench":
        out_bnsd, lse_bnsd = golden.cpu_mxfp8_bench(
            q_b,
            k_b,
            v_b,
            qd_b,
            kd_b,
            vd_b,
            p_scale_t,
            list(geo["seqused_q"]),
            list(geo["seqused_kv"]),
            softmax_scale=geo["softmax_scale"],
        )
    else:
        out_bnsd, lse_bnsd = golden.cpu_mxfp8_golden(
            q_b,
            k_b,
            v_b,
            qd_b,
            kd_b,
            vd_b,
            p_scale_t,
            list(geo["seqused_q"]),
            list(geo["seqused_kv"]),
            softmax_scale=geo["softmax_scale"],
        )

    if geo["layout"] == "TND":
        cu_q = _cu_prefix(slot_q)
        seq_q = list(geo["seqused_q"])
        # 与 attention 同口径：按 cu_seqlens 偏移摆放有效行，padding 行数据为 0
        attn_out = qfa_layout_mod.convert_q_bnsd_to_layout(
            out_bnsd, seq_q, "TND", cu_seqlens=cu_q
        )
        lse_tnd = qfa_layout_mod.convert_q_bnsd_to_layout(
            lse_bnsd.unsqueeze(-1), seq_q, "TND", cu_seqlens=cu_q
        ).squeeze(-1)  # (T, N)
        lse_tnd = qfa_layout_mod.fill_tnd_padding(
            lse_tnd, seq_q, cu_q, _lse_pad_fill(sinks_t)
        )
        lse_out = lse_tnd.permute(1, 0).contiguous()  # (N, T)
    elif geo["layout"] == "BSND":
        # attn_out 输出 BSND [B,S,N,D]（序列维按 slot S 补齐）; LSE 固定 [B,N,S] 不变
        s_table = int(q.shape[1])
        attn_out = _pad_seq_dim_to(
            out_bnsd.transpose(1, 2).contiguous(), s_table, 1, 0.0
        )
        lse_out = _pad_seq_dim_to(lse_bnsd, s_table, 2, _lse_pad_fill(sinks_t))
    else:
        s_table = int(q.shape[2])
        attn_out = _pad_seq_dim_to(out_bnsd, s_table, 2, 0.0)
        lse_out = _pad_seq_dim_to(lse_bnsd, s_table, 2, _lse_pad_fill(sinks_t))

    if not bool(attrs.get("return_softmax_lse", False)):
        return [attn_out, torch.empty(0, dtype=torch.float32)]
    return [attn_out, lse_out.to(torch.float32)]


def qfa_sectioned_reference(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    quant_mode,
    block_table=None,
    p_scale=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    v_tail=None,
    block_table_tail=None,
    seqused_v_tail=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BNSD",
    layout_q_descale="BNSD",
    layout_kv="BNSD",
    layout_out="BNSD",
    return_softmax_lse=False,
    **kwargs,
):
    """XPU 三方参考入口（third_party）：复用现有两方 golden 逻辑。

    参数名与 torch op schema 一致（远端按名注入）；内部转成 cpu_qfa_arch92 的
    参数名/位置顺序，并显式注入 _reference="sectioned"，由现有 fp16 golden
    路径产出 bf16 主输出 + fp32 LSE 的三方参考结果。
    """
    if int(quant_mode) != layout.QUANT_MODE:
        raise ValueError(
            f"[XPU-arch92] 该参考只处理 quant_mode={layout.QUANT_MODE}, 收到 {quant_mode}"
        )
    common = dict(kwargs)
    common.update(
        {
            "softmax_scale": softmax_scale,
            "mask_mode": mask_mode,
            "win_left": win_left,
            "win_right": win_right,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_kv": max_seqlen_kv,
            "layout_q": layout_q,
            "layout_q_descale": layout_q_descale,
            "layout_kv": layout_kv,
            "layout_out": layout_out,
            "return_softmax_lse": return_softmax_lse,
            "_reference": "sectioned",
        }
    )
    op_args = (
        q,
        k,
        v,
        q_descale,
        k_descale,
        v_descale,
        int(quant_mode),
        block_table,
        p_scale,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        sinks,
        attn_mask,
        metadata,
        v_tail,
        block_table_tail,
        seqused_v_tail,
    )
    result = cpu_qfa_arch92(*op_args, **common)
    result = list(result) if isinstance(result, (list, tuple)) else [result]
    if len(result) == 1:
        # LSE 未开: 空槽占位, 保证 third_party 槽位数与算子输出一致
        result.append(torch.zeros(0, dtype=torch.float32))
    return result
