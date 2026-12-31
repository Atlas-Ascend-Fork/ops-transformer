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
"""HiFP4 decode (quant_mode=10 + layout_q_descale=N2TGD) Flash Attention Golden.

与 prefill (quant_flash_attn_hifp4_golden.py, BNSD) 的差异 — decode 走 TND varlen q + PA KV cache:
  - q 数据:      TND (T, N_q, D) hifloat4 (unpacked 存储, 1 byte/fp4)
  - q_descale:   N2TGD (N_kv, T, G, D/64) fp32 — 32bit 三级量化 scale bitcast,
    内存序 N2-T-G-D (G = N_q/N_kv, q head h = n2*G+g 属于 kv head n2),
    与 mxfp8 N2TGD (N_kv, T, G, D/64, 2) 同构 (HiFP4 每 64 元素一个 32bit
    scale, 无 e8m0 的偶奇 pair 打包)
  - KV cache (layout_kv = PA_BNBD / PA_BBND / PA_NZ, hifloat4 unpacked slot):
      数据: PA_BNBD (Bn, N_kv, Bs, D) / PA_BBND (Bn, Bs, N_kv, D)
            / PA_NZ (Bn, N_kv, D//64, Bs, 64)  [32B 分形 = 64 hif4 元素]
      k_descale (沿 D 每 64 元素一组, 每 token D/64 个 fp32):
            PA_BNBD (Bn, N_kv, Bs, D//64) / PA_BBND (Bn, Bs, N_kv, D//64)
            / PA_NZ (Bn, N_kv, Bs//16, D//64, 16)
            [kernel PA_NZ_K_SCALE: (n2, Bs/16, ceil(D/64), 16), 末维16为token数,
             搬运以2B为单位, 16×2B=32B最小分形: 4B scale拆2个2B半字, 组内前32B为
             16个token的低半字, 后32B为高半字 — ND scale 0x000000c0 在PA_NZ组首
             4B元素为 0x00c000c0 (相邻两token低半字拼接)]
      v_descale (沿 S 每 64 行一组, 每 (d, sg) 一个 fp32):
            PA_BNBD (Bn, N_kv, ceil(Bs/64), D) / PA_BBND (Bn, ceil(Bs/64), N_kv, D)
            / PA_NZ (Bn, N_kv, D//16, ceil(Bs/64), 16)
            [kernel PA_NZ: (n2, D/16, Bsg, 16), 末维16为D维元素数, 同K侧拆分逻辑
             (16×2B小分形, 4B scale拆2B半字, 低半字分形在前)]
  - block_table: (B, max_blocks) int32 (mxfp8 同构: seed=42 randperm 散布)
  - 非 PA (layout_kv=TND) 布局保留: k/v TND (T_kv, N_kv, D), k_descale TND
    (T_kv, N_kv, D/64), v_descale TND varlen-packed (Tg, N_kv, D)
  - 输出: TND (T, N_q, D) bf16; LSE: N-major (N_q, T) (kernel LSE_N2GT)

数值内核为本模块自实现的 _np_pfaattention_act_fp4_new (VALU 精确仿真):
decode 的 S1G 合轴 (realN2=N_kv, realG=G) 是调度优化, m 块内 online softmax
逐行独立, K/V 分块 (S1=128, S2=1024, C1V1=8), 逐 token 数值语义与 prefill
一致; 区别仅在本模块按 batch 实际长度 (varlen) 逐 (b, n) 切片计算。

全局变量由调用方 (impl/golden.py _apply_hifp4_decode_golden_globals) 注入。
"""

import ctypes
import logging
import math
import os as _os
import struct
import sys as _sys
import time as _time

import numpy as np
import torch

np.set_printoptions(
    threshold=np.inf,  # 元素数量无上限，不省略
    edgeitems=np.inf,  # 首尾展示全部数据
    linewidth=64,
    suppress=True,
)

_ASSETS_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _ASSETS_DIR not in _sys.path:
    _sys.path.insert(0, _ASSETS_DIR)

# ==============================================================================
# HiFP4 依赖: VALU (NPU 浮点单元精确仿真) + ml_dtypes (numpy bfloat16)
# ==============================================================================
_HIFP4_VALU_DIR = _os.path.join(_ASSETS_DIR, "..", "..", "pytest_121hif4_new")
_HIFP4_VALU_PKG = _os.path.join(_HIFP4_VALU_DIR, "valuPythonWork")

try:
    import importlib.util as _ilu

    _valu_init = _ilu.spec_from_file_location(
        "valuPythonWork._libvalu", _os.path.join(_HIFP4_VALU_PKG, "__init__.py")
    )
    _valu_mod = _ilu.module_from_spec(_valu_init)
    _valu_init.loader.exec_module(_valu_mod)
    from valuPythonWork import libVALU as _hifp4_valu

    _HIFP4_OP_INFO = _hifp4_valu.OpInfo_t()
    _HIFP4_STATUS = _hifp4_valu.OpStatus_t()
    _HIFP4_OP_INFO_CAST = _hifp4_valu.OpInfo_t()
    _HIFP4_OP_INFO_CAST.roundMode = _hifp4_valu.ROUND_MODE.ROUND_Z_BY_TRUNCATED
    _HIFP4_OP_INFO_CAST.sat_info.ApplySat()
except Exception:
    if _HIFP4_VALU_PKG not in _os.sys.path:
        _os.sys.path.insert(0, _HIFP4_VALU_DIR)
    try:
        from valuPythonWork import libVALU as _hifp4_valu

        _HIFP4_OP_INFO = _hifp4_valu.OpInfo_t()
        _HIFP4_STATUS = _hifp4_valu.OpStatus_t()
        _HIFP4_OP_INFO_CAST = _hifp4_valu.OpInfo_t()
        _HIFP4_OP_INFO_CAST.roundMode = _hifp4_valu.ROUND_MODE.ROUND_Z_BY_TRUNCATED
        _HIFP4_OP_INFO_CAST.sat_info.ApplySat()
    except Exception:
        _hifp4_valu = None
        _HIFP4_OP_INFO = None
        _HIFP4_STATUS = None
        _HIFP4_OP_INFO_CAST = None

try:
    from ml_dtypes import bfloat16 as np_bfloat16
except ImportError:
    np_bfloat16 = np.float32

logger = logging.getLogger(__name__)

# ==============================================================================
# 分阶段耗时统计 (CPU golden 性能分析)
#   HIFP4_GOLDEN_PROFILE=1 时打开, cpu_hifp4_decode_golden 结束时把各阶段
#   累计耗时打到日志 / 文件. HIFP4_GOLDEN_PROFILE_FILE 可指定落盘路径.
# ==============================================================================
_PROFILE_ENABLED = _os.environ.get("HIFP4_GOLDEN_PROFILE") == "1"
_PROFILE_STATS = {}
# 批量 expDif->fp8 快路径开关 (默认开启; HIFP4_EXP_VECTOR=0 回退逐元素 VALU).
_USE_EXP_VECTOR = _os.environ.get("HIFP4_EXP_VECTOR", "1") != "0"
_EXP_BOUNDARY_ULP = int(_os.environ.get("HIFP4_EXP_BOUNDARY_ULP", "2"))


class _ProfileStage:
    """with _ProfileStage("name"): ... 累计该代码块 CPU 耗时。"""

    __slots__ = ("_name", "_t0")

    def __init__(self, name):
        self._name = name
        self._t0 = 0.0

    def __enter__(self):
        if _PROFILE_ENABLED:
            self._t0 = _time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if _PROFILE_ENABLED:
            dt = _time.perf_counter() - self._t0
            _PROFILE_STATS[self._name] = _PROFILE_STATS.get(self._name, 0.0) + dt
        return False


def _profile_reset():
    _PROFILE_STATS.clear()


def _profile_dump(title=""):
    if not _PROFILE_ENABLED or not _PROFILE_STATS:
        return
    total = sum(_PROFILE_STATS.values())
    lines = ["[HIFP4 DECODE GOLDEN PROFILE] %s stage_sum=%.3fs" % (title, total)]
    for name, dt in sorted(_PROFILE_STATS.items(), key=lambda kv: -kv[1]):
        pct = (dt / total * 100.0) if total else 0.0
        lines.append("  %-26s %10.4fs %6.2f%%" % (name, dt, pct))
    report = "\n".join(lines)
    logger.info(report)
    out_path = _os.environ.get("HIFP4_GOLDEN_PROFILE_FILE")
    if out_path:
        try:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(report + "\n")
        except OSError:
            logger.warning("[HIFP4 DECODE GOLDEN PROFILE] failed to write %s", out_path)


# ==============================================================================
# 配置区 — 全部由调用方 (impl/golden.py) 注入
# ==============================================================================
B = None
N_q = None
N_kv = None
D = None

CU_SEQLENS_Q = None
CU_SEQLENS_KV = None
SEQUSED_Q = None
SEQUSED_KV = None
MAX_SEQLEN_Q = None
MAX_SEQLEN_KV = None

SPARSE_MODE = 0
SOFTMAX_SCALE = None
INPUT_LAYOUT = "TND"
Q_SCALE_LAYOUT = "N2TGD"
HIFP4_GROUP_SIZE = 64
ENABLE_LSE = False

# 仿真环境直接从该 .pt 文件加载 metadata (torch.load); 文件路径可自行填写。
# 置空字符串则回退使用主算子 metadata 输入槽。
METADATA_PT_PATH = ""

# csv precision_tolerances / absolute_precision 由 impl/golden.py 暂存
_csv_precision_tolerances = None
_csv_absolute_precision = None


# ==============================================================================
# T 轴偏移辅助 (TND varlen)
# ==============================================================================


def _batch_offsets(seq_lens, cu_seqlens=None):
    """每个 batch 在 T 轴上的 (start, end) 区间。

    cu_seqlens 有效 (长度 >= batch 数 + 1) 时按 cu 偏移放置 (batch 间可有
    padding 间隙, T = cu[-1]); 否则按 seq_lens 紧凑排列 (T = Σ len)。
    与 kernel GetTBase (TND 数据轴) 语义一致。
    """
    offs = []
    if cu_seqlens is not None and len(cu_seqlens) >= len(seq_lens) + 1:
        for b, ln in enumerate(seq_lens):
            offs.append((int(cu_seqlens[b]), int(cu_seqlens[b]) + int(ln)))
    else:
        t = 0
        for ln in seq_lens:
            offs.append((t, t + int(ln)))
            t += int(ln)
    return offs


def _num_scale_groups(seq_len, group_size=64):
    return (int(seq_len) + int(group_size) - 1) // int(group_size)


# ==============================================================================
# 通用 BNSD <-> TND 转换 ((B, N, S, X) <-> (T, N, X))
# 适用于: fp4 数据 (packed, X=D/2) 与 k_descale (X=D/64)
# ==============================================================================


def convert_bnsd_to_tnd(arr_bnsd, seq_lens, cu_seqlens=None):
    """(B, N, S, X) -> (T, N, X)。T = cu[-1] (含 batch 间 padding 间隙) 或 Σ len (紧凑)。"""
    arr_bnsd = np.asarray(arr_bnsd)
    B_, N, _, X = arr_bnsd.shape
    offs = _batch_offsets(seq_lens, cu_seqlens)
    if cu_seqlens is not None and len(cu_seqlens) >= len(seq_lens) + 1:
        T = int(cu_seqlens[-1])
    else:
        T = sum(int(ln) for ln in seq_lens)
    out = np.zeros((T, N, X), dtype=arr_bnsd.dtype)
    for b, (s, e) in enumerate(offs):
        if e > s:
            out[s:e, :, :] = arr_bnsd[b, :, : e - s, :].transpose(1, 0, 2)
    return out


def convert_tnd_to_bnsd(arr_tnd, seq_lens, cu_seqlens=None, s_pad=None):
    """(T, N, X) -> (B, N, S, X)。S = max(s_pad, max len)。"""
    arr_tnd = np.asarray(arr_tnd)
    _, N, X = arr_tnd.shape
    offs = _batch_offsets(seq_lens, cu_seqlens)
    S = int(s_pad) if s_pad else max((e - s for s, e in offs), default=0)
    out = np.zeros((len(seq_lens), N, S, X), dtype=arr_tnd.dtype)
    for b, (s, e) in enumerate(offs):
        if e > s:
            out[b, :, : e - s, :] = arr_tnd[s:e, :, :].transpose(1, 0, 2)
    return out


# ==============================================================================
# Q scale BNSD <-> N2TGD (HiFP4: 每 64 元素一个 32bit scale, 无 pair 打包)
# ==============================================================================


def convert_q_scale_bnsd_to_n2tgd(
    scale_bnsd, seq_lens, cu_seqlens=None, num_kv_heads=None
):
    """(B, N_q, S, Dg) -> (N_kv, T, G, Dg), G = N_q / N_kv。

    内存序 N2-T-G-D, q head h = n2*G + g (GQA: h//G == n2)。
    """
    scale_bnsd = np.asarray(scale_bnsd)
    n2 = int(num_kv_heads if num_kv_heads is not None else N_kv)
    _, N, _, Dg = scale_bnsd.shape
    if N % n2 != 0:
        raise ValueError(f"N_q must be divisible by N_kv, got N_q={N}, N_kv={n2}")
    G = N // n2
    tnd = convert_bnsd_to_tnd(scale_bnsd, seq_lens, cu_seqlens=cu_seqlens)
    T = tnd.shape[0]
    return np.ascontiguousarray(tnd.reshape(T, n2, G, Dg).transpose(1, 0, 2, 3))


def convert_q_scale_n2tgd_to_bnsd(
    scale_n2tgd, seq_lens, cu_seqlens=None, num_kv_heads=None, s_pad=None
):
    """(N_kv, T, G, Dg) -> (B, N_q, S, Dg)。N2TGD 逆转换。"""
    scale_n2tgd = np.asarray(scale_n2tgd)
    n2, T, G, Dg = scale_n2tgd.shape
    tnd = scale_n2tgd.transpose(1, 0, 2, 3).reshape(T, n2 * G, Dg)
    return convert_tnd_to_bnsd(tnd, seq_lens, cu_seqlens=cu_seqlens, s_pad=s_pad)


# ==============================================================================
# V scale BNSD <-> TND varlen-packed
#   BNSD: (B, N_kv, D, Sg)  — 沿 S 每 64 行一组, D 外层 (prefill 同构)
#   TND:  (Tg, N_kv, D)     — Tg = Σ ceil(len_b/64), D 最内维
#   (kernel GetMxVscaleTBase: batch b 的 scale 行基址 = Σ_{i<b} ceil(len_i/64))
# ==============================================================================


def convert_v_scale_bnsd_to_tnd(scale_bnsd, seq_lens, group_size=64):
    """(B, N_kv, D, Sg) -> (Tg, N_kv, D), Tg = Σ ceil(len_b/64)。"""
    scale_bnsd = np.asarray(scale_bnsd)
    B_, N, Dd, _ = scale_bnsd.shape
    sg_per_batch = [_num_scale_groups(ln, group_size) for ln in seq_lens]
    Tg = sum(sg_per_batch)
    out = np.zeros((Tg, N, Dd), dtype=scale_bnsd.dtype)
    base = 0
    for b, sg_b in enumerate(sg_per_batch):
        if sg_b > 0:
            # (N, D, Sg_b) -> (Sg_b, N, D)
            out[base : base + sg_b] = scale_bnsd[b, :, :, :sg_b].transpose(2, 0, 1)
        base += sg_b
    return out


def convert_v_scale_tnd_to_bnsd(scale_tnd, seq_lens, group_size=64):
    """(Tg, N_kv, D) -> (B, N_kv, D, Sg_max), Sg_max = max ceil(len_b/64)。"""
    scale_tnd = np.asarray(scale_tnd)
    Tg, N, Dd = scale_tnd.shape
    sg_per_batch = [_num_scale_groups(ln, group_size) for ln in seq_lens]
    if sum(sg_per_batch) > Tg:
        raise ValueError(
            f"v_descale TND dim0={Tg} < Σceil(len/64)={sum(sg_per_batch)} — "
            "slot 形状与 actual_seq_kv 不一致"
        )
    Sg_max = max(sg_per_batch) if sg_per_batch else 0
    out = np.zeros((len(seq_lens), N, Dd, Sg_max), dtype=scale_tnd.dtype)
    base = 0
    for b, sg_b in enumerate(sg_per_batch):
        if sg_b > 0:
            # (Sg_b, N, D) -> (N, D, Sg_b)
            out[b, :, :, :sg_b] = scale_tnd[base : base + sg_b].transpose(1, 2, 0)
        base += sg_b
    return out


# ==============================================================================
# PA KV cache 布局转换 (BNSD <-> PA_BNBD / PA_BBND / PA_NZ)
#   数据 (packed fp4, X = D/2 字节): BNBD (Bn,N,Bs,X) / BBND (Bn,Bs,N,X)
#     / NZ (Bn,N,X//32,Bs,32) — 32B 分形 = 32 packed 字节 = 64 hif4 元素
#     (unpacked slot 的 NZ 形状: (Bn, N, D//64, Bs, 64))
#   K scale: BNBD (Bn,N,Bs,Dg) / BBND (Bn,Bs,N,Dg) / NZ (Bn,N,Bs//16,Dg,16)
#     — kernel PA_NZ_K_SCALE (n2, Bs/16, ceil(D/64), 16), 末维16为token数
#   V scale: BNBD (Bn,N,ceil(Bs/64),D) / BBND (Bn,ceil(Bs/64),N,D)
#     / NZ (Bn,N,D//16,ceil(Bs/64),16) — kernel PA_NZ (n2, D/16, Bsg, 16)
#   K/V scale PA_NZ 物理排布 (16×2B 小分形): 每16个元素(K:token / V:D元素)的4B
#     scale拆成2个2B半字, 组内前32B=16个元素低半字(16×2B=32B最小分形), 后32B=
#     16个元素高半字; ND scale 0x000000c0 → PA_NZ组首4B元素 0x00c000c0
#   block_table: (B, max_blocks) int32, batch b 的第 blk 块 → 物理块 bt[b, blk]
# ==============================================================================

_PA_LAYOUTS = ("PA_BNBD", "PA_BBND", "PA_NZ")


def _pa_nz_scale_16x2b_forward(arr_bngx, name):
    """(Bn, N, G, X) 4B scale → (Bn, N, G//16, X, 16) PA_NZ 16×2B 小分形排布。

    G 为分形组轴 (K侧=token数Bs, V侧=D元素数), X 为组内另一轴 (K侧=D/64, V侧=Bs/64)。
    每16个元素的4B scale拆成2个2B半字, 组内前32B为16个元素的低半字
    (16×2B=32B最小分形), 后32B为16个元素的高半字 — 搬运以2B为单位,
    与规格文档 k/v_descale PA_NZ 声明一致。
    例: 组内 scale 均为 0x000000c0 时, 组首4B元素 = 0x00c000c0
    (相邻两元素低半字拼接: lo(t0) | lo(t1)<<16)。
    """
    arr = np.ascontiguousarray(arr_bngx)
    Bn, N, g, x = arr.shape
    if g % 16 != 0:
        raise ValueError(f"{name} PA_NZ 组轴 {g} 必须为 16 的倍数 (16×2B 小分形)")
    # 4B → 2×2B 半字, 组轴按16拆分: (Bn,N,G//16,16,X,2) = [bn,n,g16,i16,x,half]
    half = arr.view(np.uint16).reshape(Bn, N, g // 16, 16, x, 2)
    # 内存序 (Bn,N,G//16,X,2,16) = [bn,n,g16,x,half,i16]: 低半字分形在前, 高半字在后
    out16 = np.ascontiguousarray(half.transpose(0, 1, 2, 4, 5, 3))
    return out16.reshape(Bn, N, g // 16, x, 32).view(arr.dtype)


def _pa_nz_scale_16x2b_inverse(arr_bngx16, name):
    """(Bn, N, G//16, X, 16) PA_NZ 16×2B 小分形 → (Bn, N, G, X) ND 4B scale。

    _pa_nz_scale_16x2b_forward 的逆变换: 组内32个2B半字 [低×16][高×16] 按
    (2,16)=[half][i16] 还原, 再将每元素的 lo/hi 半字拼回 4B scale。
    """
    arr = np.ascontiguousarray(arr_bngx16)
    if arr.ndim != 5:
        raise ValueError(f"{name} PA_NZ 期望 5D (Bn,N,G//16,X,16), got {arr.shape}")
    Bn, N, g16, x, inner = arr.shape
    if inner != 16:
        raise ValueError(f"{name} PA_NZ 末维 {inner} 应为 16 (16×2B 小分形)")
    # 4B元素 → 2×2B半字后, 组内32个半字重排为 (2,16)=[half][i16]
    u16 = arr.view(np.uint16).reshape(Bn, N, g16, x, 2, 16)
    # 还原内存序 (Bn,N,G//16,16,X,2) = [bn,n,g16,i16,x,half]
    half = np.ascontiguousarray(u16.transpose(0, 1, 2, 5, 3, 4))
    # (x,half) 并轴后按 4B 回视: f32(s,x) = lo | hi<<16
    return half.reshape(Bn, N, g16 * 16, x * 2).view(arr.dtype)


def _pa_blocks_of(seq_len, block_size):
    return (int(seq_len) + int(block_size) - 1) // int(block_size)


def _pa_scatter_bnsd_to_bnbd(arr_bnsd, seq_lens, block_size, block_table, name):
    """(B, N, S, X) → (Bn, N, Bs, X) 块状 scatter (数据/scale 通用, fill 0)。"""
    arr_bnsd = np.asarray(arr_bnsd)
    B, N, _, X = arr_bnsd.shape
    bt = np.asarray(block_table)
    total_blocks = int(bt.max()) + 1 if bt.size else 0
    out = np.zeros((total_blocks, N, int(block_size), X), dtype=arr_bnsd.dtype)
    for b in range(B):
        ln = int(seq_lens[b]) if b < len(seq_lens) else 0
        for blk in range(_pa_blocks_of(ln, block_size)):
            blockid = int(bt[b, blk])
            off = blk * int(block_size)
            valid = min(int(block_size), ln - off)
            if valid > 0:
                out[blockid, :, :valid] = arr_bnsd[b, :, off : off + valid]
    return out


def _pa_gather_bnbd_to_bnsd(cache_bnbd, seq_lens, block_size, block_table, name):
    """(Bn, N, Bs, X) → (B, N, S, X) 块状 gather, S = max(len_b)。"""
    cache_bnbd = np.asarray(cache_bnbd)
    Bn, N, Bs, X = cache_bnbd.shape
    bt = np.asarray(block_table)
    B = bt.shape[0]
    S = max((int(ln) for ln in seq_lens), default=0)
    out = np.zeros((B, N, S, X), dtype=cache_bnbd.dtype)
    for b in range(B):
        ln = int(seq_lens[b]) if b < len(seq_lens) else 0
        for blk in range(_pa_blocks_of(ln, block_size)):
            blockid = int(bt[b, blk])
            if blockid < 0 or blockid >= Bn:
                raise ValueError(
                    f"{name}: block_table[{b}][{blk}]={blockid} 越界 (Bn={Bn})"
                )
            off = blk * int(block_size)
            valid = min(int(block_size), ln - off)
            if valid > 0:
                out[b, :, off : off + valid] = cache_bnbd[blockid, :, :valid]
    return out


def _pa_data_bnbd_to_layout(cache_bnbd, kv_layout):
    """KV 数据 (Bn,N,Bs,X) → final layout (packed)。"""
    arr = np.asarray(cache_bnbd)
    layout = str(kv_layout or "").upper()
    if layout == "PA_BNBD":
        return arr
    if layout == "PA_BBND":
        return arr.transpose(0, 2, 1, 3)
    if layout == "PA_NZ":
        Bn, N, Bs, X = arr.shape
        if X % 32 != 0:
            raise ValueError(f"PA_NZ 数据 packed 末维 {X} 必须为 32 的倍数 (32B 分形)")
        return arr.reshape(Bn, N, Bs, X // 32, 32).transpose(0, 1, 3, 2, 4)
    raise ValueError(f"Unsupported kv_layout: {kv_layout}")


def _pa_data_layout_to_bnbd(cache, kv_layout, name):
    """KV 数据 final layout (packed) → (Bn,N,Bs,X)。"""
    arr = np.asarray(cache)
    layout = str(kv_layout or "").upper()
    if layout == "PA_BNBD":
        return arr
    if layout == "PA_BBND":
        return arr.transpose(0, 2, 1, 3)
    if layout == "PA_NZ":
        if arr.ndim != 5:
            raise ValueError(
                f"{name} PA_NZ 期望 5D (Bn,N,D//64,Bs,32 packed), got {arr.shape}"
            )
        Bn, N, Df, Bs, inner = arr.shape
        return arr.transpose(0, 1, 3, 2, 4).reshape(Bn, N, Bs, Df * inner)
    raise ValueError(f"Unsupported kv_layout: {kv_layout}")


def convert_kv_bnsd_to_pa(kv_bnsd, seq_lens, block_size, block_table, kv_layout):
    """(B, N_kv, S, D/2 packed) → PA cache (final layout, packed)。"""
    return _pa_data_bnbd_to_layout(
        _pa_scatter_bnsd_to_bnbd(kv_bnsd, seq_lens, block_size, block_table, "kv data"),
        kv_layout,
    )


def convert_kv_pa_to_bnsd(kv_cache, seq_lens, block_size, block_table, kv_layout):
    """PA cache (final layout, packed) → (B, N_kv, S, D/2 packed)。"""
    return _pa_gather_bnbd_to_bnsd(
        _pa_data_layout_to_bnbd(kv_cache, kv_layout, "kv data"),
        seq_lens,
        block_size,
        block_table,
        "kv data",
    )


def _pa_kscale_bnbd_to_layout(cache_bnbd, kv_layout):
    arr = np.asarray(cache_bnbd)
    layout = str(kv_layout or "").upper()
    if layout == "PA_BNBD":
        return arr
    if layout == "PA_BBND":
        return arr.transpose(0, 2, 1, 3)
    if layout == "PA_NZ":
        Bn, N, Bs, Dg = arr.shape
        if Bs % 16 != 0:
            raise ValueError(
                f"PA_NZ k_descale Bs={Bs} 必须为 16 的倍数 (16 token 分形)"
            )
        # (Bn,N,Bs,Dg) -> (Bn,N,Bs//16,Dg,16), 末维16为token数:
        # 每(token, D组)一个4B scale, 搬运以2B为单位, 16个token×2B构成32B最小分形
        # (4B scale拆2B半字, 低半字分形在前 — 组首4B=相邻两token低半字拼接)
        return _pa_nz_scale_16x2b_forward(arr, "k scale")
    raise ValueError(f"Unsupported kv_layout: {kv_layout}")


def _pa_kscale_layout_to_bnbd(cache, kv_layout, name):
    arr = np.asarray(cache)
    layout = str(kv_layout or "").upper()
    if layout == "PA_BNBD":
        return arr
    if layout == "PA_BBND":
        return arr.transpose(0, 2, 1, 3)
    if layout == "PA_NZ":
        if arr.ndim != 5:
            raise ValueError(
                f"{name} PA_NZ 期望 5D (Bn,N,Bs//16,D//64,16), got {arr.shape}"
            )
        # (Bn,N,Bs//16,Dg,16) -> (Bn,N,Bs,Dg): 16×2B小分形逆重排 (2B半字拼回4B scale)
        return _pa_nz_scale_16x2b_inverse(arr, name)
    raise ValueError(f"Unsupported kv_layout: {kv_layout}")


def convert_k_scale_bnsd_to_pa(
    scale_bnsd, seq_lens, block_size, block_table, kv_layout
):
    """(B, N_kv, S, D/64) → PA K scale (final layout)。"""
    return _pa_kscale_bnbd_to_layout(
        _pa_scatter_bnsd_to_bnbd(
            scale_bnsd, seq_lens, block_size, block_table, "k scale"
        ),
        kv_layout,
    )


def convert_k_scale_pa_to_bnsd(cache, seq_lens, block_size, block_table, kv_layout):
    """PA K scale (final layout) → (B, N_kv, S, D/64)。"""
    return _pa_gather_bnbd_to_bnsd(
        _pa_kscale_layout_to_bnbd(cache, kv_layout, "k scale"),
        seq_lens,
        block_size,
        block_table,
        "k scale",
    )


def _pa_vscale_bnbd_to_layout(cache_bnbd, kv_layout):
    arr = np.asarray(cache_bnbd)
    layout = str(kv_layout or "").upper()
    if layout == "PA_BNBD":
        return arr
    if layout == "PA_BBND":
        return arr.transpose(0, 2, 1, 3)
    if layout == "PA_NZ":
        Bn, N, Pbs, Dd = arr.shape
        if Dd % 16 != 0:
            raise ValueError(f"PA_NZ v_descale D={Dd} 必须为 16 的倍数 (16 元素分形)")
        # (Bn,N,Pbs,D) -> (Bn,N,D//16,Pbs,16), 末维16为D维元素数:
        # 与k_descale PA_NZ同一拆分逻辑, 搬运以2B为单位, 16个D元素×2B构成32B
        # 最小分形 (4B scale拆2B半字, 低半字分形在前)
        return _pa_nz_scale_16x2b_forward(arr.transpose(0, 1, 3, 2), "v scale")
    raise ValueError(f"Unsupported kv_layout: {kv_layout}")


def _pa_vscale_layout_to_bnbd(cache, kv_layout, name):
    arr = np.asarray(cache)
    layout = str(kv_layout or "").upper()
    if layout == "PA_BNBD":
        return arr
    if layout == "PA_BBND":
        return arr.transpose(0, 2, 1, 3)
    if layout == "PA_NZ":
        if arr.ndim != 5:
            raise ValueError(
                f"{name} PA_NZ 期望 5D (Bn,N,D//16,Bsg,16), got {arr.shape}"
            )
        # (Bn,N,D//16,Pbs,16) -> (Bn,N,Pbs,D): 16×2B小分形逆重排 (2B半字拼回4B scale)
        return _pa_nz_scale_16x2b_inverse(arr, name).transpose(0, 1, 3, 2)
    raise ValueError(f"Unsupported kv_layout: {kv_layout}")


def convert_v_scale_bnsd_to_pa(
    scale_bnsd, seq_lens, block_size, block_table, kv_layout, group_size=64
):
    """(B, N_kv, D, Sg) → PA V scale (final layout)。

    V scale 沿 S 每 64 行一组: batch b 的第 sg_b 组按 token 块映射到
    pack_bs = ceil(Bs/64) 行的 scale 块 (块数与数据块一致, Bs 为 64 倍数时)。
    """
    scale_bnsd = np.asarray(scale_bnsd)
    B, N, Dd, _ = scale_bnsd.shape
    pack_bs = _num_scale_groups(block_size, group_size)
    sg_per_batch = [_num_scale_groups(ln, group_size) for ln in seq_lens]
    # (B, N, D, Sg) -> (B, N, Sg, D) 再按 token 块 scatter
    transposed = scale_bnsd.transpose(0, 1, 3, 2)
    bt = np.asarray(block_table)
    total_blocks = int(bt.max()) + 1 if bt.size else 0
    out = np.zeros((total_blocks, N, pack_bs, Dd), dtype=scale_bnsd.dtype)
    for b in range(B):
        sg_b = sg_per_batch[b] if b < len(sg_per_batch) else 0
        for blk in range(_pa_blocks_of(sg_b, pack_bs)):
            blockid = int(bt[b, blk])
            off = blk * pack_bs
            valid = min(pack_bs, sg_b - off)
            if valid > 0:
                out[blockid, :, :valid] = transposed[b, :, off : off + valid]
    return _pa_vscale_bnbd_to_layout(out, kv_layout)


def convert_v_scale_pa_to_bnsd(
    cache, seq_lens, block_size, block_table, kv_layout, group_size=64
):
    """PA V scale (final layout) → (B, N_kv, D, Sg_max)。"""
    cache_bnbd = _pa_vscale_layout_to_bnbd(cache, kv_layout, "v scale")
    Bn, N, pack_bs, Dd = cache_bnbd.shape
    if pack_bs != _num_scale_groups(block_size, group_size):
        raise ValueError(
            f"v scale PA 块行数 {pack_bs} != ceil(Bs/64)={_num_scale_groups(block_size, group_size)}"
        )
    bt = np.asarray(block_table)
    B = bt.shape[0]
    sg_per_batch = [_num_scale_groups(ln, group_size) for ln in seq_lens]
    Sg_max = max(sg_per_batch) if sg_per_batch else 0
    gathered = np.zeros((B, N, Sg_max, Dd), dtype=cache_bnbd.dtype)
    for b in range(B):
        sg_b = sg_per_batch[b] if b < len(sg_per_batch) else 0
        for blk in range(_pa_blocks_of(sg_b, pack_bs)):
            blockid = int(bt[b, blk])
            if blockid < 0 or blockid >= Bn:
                raise ValueError(
                    f"v scale: block_table[{b}][{blk}]={blockid} 越界 (Bn={Bn})"
                )
            off = blk * pack_bs
            valid = min(pack_bs, sg_b - off)
            if valid > 0:
                gathered[b, :, off : off + valid] = cache_bnbd[blockid, :, :valid]
    return gathered.transpose(0, 1, 3, 2)


# ==============================================================================
# HiFP4 编解码 + 数值内核 (VALU 精确仿真; 本模块自实现, 不引用 prefill)
# ==============================================================================


def E6M2_bits_to_float(code: int) -> float:
    if code == 0xFF:
        return float("nan")
    exp_storage = int(code >> 2)
    m_val = code & 0x3
    exp = exp_storage - 48
    mantissa = 1.0 + m_val / 4.0
    return mantissa * (2.0**exp)


def _hifp4_split_32bit(combined: int):
    bits16_val = combined >> 16 & 0xFFFF
    bits8_val = combined >> 8 & 0xFF
    e6m2_code = combined & 0xFF
    bits8_list = [(bits8_val >> (7 - i)) & 1 for i in range(8)]
    bits16_list = [(bits16_val >> (15 - i)) & 1 for i in range(16)]
    e6m2_float = E6M2_bits_to_float(e6m2_code)
    return e6m2_float, bits8_list, bits16_list


# e6m2_code(0..255) -> float (与 E6M2_bits_to_float 逐值一致)
_E6M2_LUT = np.array(
    [
        (
            float("nan")
            if c == 0xFF
            else (1.0 + (c & 3) / 4.0) * (2.0 ** ((c >> 2) - 48))
        )
        for c in range(256)
    ],
    dtype=np.float64,
)
_BIT8 = np.arange(8, dtype=np.uint32)
_BIT16 = np.arange(16, dtype=np.uint32)
# de64 ∈ {0,1,2} -> 2**de64 (避免每元素 float64 pow)
_POW2_DE64_LUT = np.array([1.0, 2.0, 4.0], dtype=np.float64)


def HiFP4_To_BF16_reverse_order(in_tensor_hifp4, GHifp4Scale_, G=64):
    """HiFP4 三级 scale 反量化 (numpy 位运算向量化, 逐 bit 等价)。

    原实现对 (Mcnt × Ni) 做双层 Python 循环 + 每次 np.repeat; 这里把 scale
    拆分、位平面展开、指数重排、2**de64 全部用 numpy 广播一次算完。
    """
    a = np.array(in_tensor_hifp4)
    Mi, Ni = a.shape
    Mcnt = int(np.ceil(Mi / G))
    g = np.ascontiguousarray(GHifp4Scale_).view(np.uint32)  # (Mcnt, Ni)
    e6m2 = _E6M2_LUT[g & 0xFF]  # (Mcnt, Ni)
    b8 = (g >> 8) & 0xFF
    b16 = (g >> 16) & 0xFFFF
    # 位平面: LSB-first, 与原实现 GE1_8[i*8+t, j] = bit_t 对应
    e1_8 = ((b8[..., None] >> _BIT8) & 1).reshape(Mcnt, Ni, 8)
    e1_16 = ((b16[..., None] >> _BIT16) & 1).reshape(Mcnt, Ni, 16)
    de64 = np.repeat(e1_8, 8, axis=2) + np.repeat(e1_16, 4, axis=2)  # (Mcnt, Ni, G)
    pow2 = _POW2_DE64_LUT[de64]  # (Mcnt, Ni, G)
    pow2 = pow2.transpose(0, 2, 1)  # (Mcnt, G, Ni)
    ap = np.zeros((Mcnt * G, Ni), dtype=np.float64)
    ap[:Mi] = a.astype(np.float64)
    ap = ap.reshape(Mcnt, G, Ni)
    x_g = (e6m2[:, None, :] * pow2) * ap
    x_pf16 = x_g.reshape(Mcnt * G, Ni)[:Mi]
    return x_pf16.astype(np_bfloat16)


def _hifp4_cvt_fp4_e1m2_to_bfloat16(x):
    Fp4e1m2ToBf16 = {
        "0": 0x0,
        "1": 0x3E80,
        "2": 0x3F00,
        "3": 0x3F40,
        "4": 0x3F80,
        "5": 0x3FA0,
        "6": 0x3FC0,
        "7": 0x3FE0,
        "8": 0x8000,
        "9": 0xBE80,
        "10": 0xBF00,
        "11": 0xBF40,
        "12": 0xBF80,
        "13": 0xBFA0,
        "14": 0xBFC0,
        "15": 0xBFE0,
    }
    x = int(x)
    first_fp4val = x & 0x0F
    second_fp4val = (x >> 4) & 0x0F
    return Fp4e1m2ToBf16[str(first_fp4val)], Fp4e1m2ToBf16[str(second_fp4val)]


# fp4 e1m2 code(0..15) -> bf16 bits -> float32 值 (16 项 LUT, 与
# _hifp4_cvt_fp4_e1m2_to_bfloat16 完全等价)
_FP4_E1M2_TO_BF16_BITS = np.array(
    [
        0x0,
        0x3E80,
        0x3F00,
        0x3F40,
        0x3F80,
        0x3FA0,
        0x3FC0,
        0x3FE0,
        0x8000,
        0xBE80,
        0xBF00,
        0xBF40,
        0xBF80,
        0xBFA0,
        0xBFC0,
        0xBFE0,
    ],
    dtype=np.uint32,
)
_FP4_E1M2_TO_F32 = (_FP4_E1M2_TO_BF16_BITS << 16).view(np.float32)


def _hifp4_fp4_e1m2_tensor_to_bfloat16(in_tensor):
    """packed uint8 (2×fp4/byte) -> float32 (逐 bit 等价的 LUT 向量化实现)。

    低 nibble -> 偶数位, 高 nibble -> 奇数位; 与原逐字节实现逐值相等。
    """
    shape_tensor = in_tensor.shape
    b = np.ascontiguousarray(in_tensor).view(np.uint8).reshape(-1)
    lo = _FP4_E1M2_TO_F32[b & 0x0F]
    hi = _FP4_E1M2_TO_F32[(b >> 4) & 0x0F]
    out = np.empty(b.size * 2, dtype=np.float32)
    out[0::2] = lo
    out[1::2] = hi
    bfloat16_shape = list(shape_tensor)
    bfloat16_shape[-1] = bfloat16_shape[-1] * 2
    return out.reshape(bfloat16_shape)


def _hifp4_hex4_to_fp16(hex_str, big_endian=True):
    raw = bytes.fromhex(hex_str)
    fmt = ">e" if big_endian else "<e"
    return struct.unpack(fmt, raw)[0]


# ==============================================================================
# 批量 expDif -> fp8 (numpy 向量化快路径 + 边界处 VALU 精确回退)
#   VALU expDif 与 fp16(exp(a-b)) 实测最大差 1 ULP; 对落在 fp8 舍入边界
#   ±_EXP_BOUNDARY_ULP 内的元素回退 VALU, 保证 fp8 结果逐 bit 一致.
# ==============================================================================
_FP16_TO_FP8_LUT_CACHE = {}
_FP8_TO_F32_LUT_CACHE = {}


def _get_fp16_to_fp8_lut(fp8_dtype):
    """fp16 位模式(0..65535) -> fp8 code, 进程内只构建一次 (torch 语义一致)."""
    lut = _FP16_TO_FP8_LUT_CACHE.get(fp8_dtype)
    if lut is None:
        bits = np.arange(65536, dtype=np.uint16)
        lut = (
            torch.from_numpy(bits)
            .view(torch.float16)
            .to(fp8_dtype)
            .view(torch.uint8)
            .numpy()
        )
        _FP16_TO_FP8_LUT_CACHE[fp8_dtype] = lut
    return lut


def _get_fp8_to_f32_lut(fp8_dtype):
    lut = _FP8_TO_F32_LUT_CACHE.get(fp8_dtype)
    if lut is None:
        codes = np.arange(256, dtype=np.uint8)
        lut = torch.from_numpy(codes).view(fp8_dtype).to(torch.float32).numpy()
        _FP8_TO_F32_LUT_CACHE[fp8_dtype] = lut
    return lut


def _expdif_to_fp8_batch(s_bits, m_bits, fp8_dtype):
    """(s1,s2) fp16 bits + (s1,1) fp16 bits -> fp8(expDif) 的 float32 数组。

    只保证 fp8 量化后的结果与逐元素 VALU 完全一致 (下游只用 P_drop)。
    """
    with _ProfileStage("expdif_batch_exp"):
        a = s_bits.view(np.float16)
        b = m_bits.view(np.float16)
        d16 = (a - b).astype(np.float16)
        cand = np.exp(d16.astype(np.float64)).astype(np.float16)
        cb = np.ascontiguousarray(cand.view(np.uint16))
        lut = _get_fp16_to_fp8_lut(fp8_dtype)
        code = np.ascontiguousarray(lut[cb])
        k = _EXP_BOUNDARY_ULP
        lo = np.clip(cb.astype(np.int32) - k, 0, 0x7BFF).astype(np.uint16)
        hi = np.clip(cb.astype(np.int32) + k, 0, 0x7BFF).astype(np.uint16)
        finite = np.isfinite(cand) & (cb > 0) & (cb < 0x7C00)
        # exp 下溢到 fp16 0 -> fp8 必为 0, 无需 VALU 回退
        safe = (cb == 0) | (finite & (lut[lo] == code) & (lut[hi] == code))

    nbad = int((~safe).sum())
    if nbad:
        with _ProfileStage("expdif_valu_fallback"):
            idx = np.nonzero(~safe)
            ub = np.empty(nbad, dtype=np.uint16)
            # 复用 fp16_t 对象 (只改 .bin), 避免每元素构造带来的 pybind 开销
            x1 = _hifp4_valu.fp16_t(0)
            x2 = _hifp4_valu.fp16_t(0)
            expdif_fn = _hifp4_valu.base_expDifV0_fp16_to_fp16
            op_info = _HIFP4_OP_INFO
            status = _HIFP4_STATUS
            for n, (ii, jj) in enumerate(zip(idx[0], idx[1])):
                x1.bin = int(s_bits[ii, jj])
                x2.bin = int(m_bits[ii, 0])
                ub[n] = expdif_fn(x1, x2, op_info, status).bin
            code[idx] = lut[ub]

    return _get_fp8_to_f32_lut(fp8_dtype)[code]


def _expdif_to_fp8_scalar(s_bits, m_bits, fp8_dtype):
    """原逐元素 VALU 实现 (HIFP4_EXP_VECTOR=0 时使用 / A-B 对拍参考)。"""
    s1, s2 = s_bits.shape
    P_ik_raw = np.zeros((s1, s2), dtype=np.float16)
    with _ProfileStage("expdif_valu_loop"):
        for ii in range(s1):
            for jj in range(s2):
                expdif = _hifp4_valu.base_expDifV0_fp16_to_fp16(
                    _hifp4_valu.fp16_t(int(s_bits[ii, jj])),
                    _hifp4_valu.fp16_t(int(m_bits[ii, 0])),
                    _HIFP4_OP_INFO,
                    _HIFP4_STATUS,
                )
                P_ik_raw[ii, jj] = _hifp4_hex4_to_fp16(f"{expdif.bin:04x}")
    with _ProfileStage("p_to_fp8_cast"):
        return (
            torch.from_numpy(np.ascontiguousarray(P_ik_raw))
            .to(fp8_dtype)
            .to(torch.float32)
            .numpy()
        )


# AI processor float32 format for quantization parameters: 1 sign + 8 exponent
# + 10 mantissa. Standard IEEE-754 float32 has a 23-bit mantissa; clear its low
# 13 bits before quantization math. HiFP4 32-bit three-level scale tensors are
# bit-packed and must not be masked with this helper.
_AI_FLOAT32_MANTISSA_MASK = np.uint32(0xFFFFE000)


def _hifp4_ai_float32(value):
    """Truncate a float32 value to the AI processor's 1s+8e+10m format."""
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 0:
        bits = arr.view(np.uint32) & _AI_FLOAT32_MANTISSA_MASK
        return bits.view(np.float32).item()
    arr = np.ascontiguousarray(arr)
    return (arr.view(np.uint32) & _AI_FLOAT32_MANTISSA_MASK).view(np.float32)


def _np_pfaattention_act_fp4_new(
    q_tensor,
    k_tensor,
    v_tensor,
    pse_tensor,
    mask_tensor,
    softmax_scale,
    act_seq,
    act_kv_seq,
    preTokens,
    nextTokens,
    pfa_param,
    dequantScale_query_cur,
    k_antiquant_scale_cur,
    v_antiquant_scale_cur,
    dequant_scale1=None,
    dequant_scale2=None,
    quant_scale1=None,
    quant_scale2=None,
    quant_offset2=None,
    p_scale=1.0,
    out_dtype="<class 'numpy.int8'>",
    causal_offset=None,
    return_stats=False,
):
    """VALU 精确仿真 HiFP4 attention 数值内核。

    causal_offset 非 None 时按 RIGHT_DOWN_CAUSAL (mask_mode=3) 掩码, 与 fp8
    golden 的 `causal_mask = k_range > (q_range + delta)` (delta=kv_len-q_len)
    完全等价: q 位置 i 的绝对位置为 kv_len - q_len + i, 允许的 key 位置 j 满足
    j <= i + causal_offset (causal_offset = kv_len - q_len), 掩码位置 score 置
    -inf。整块被 mask 的行 (如 q_len > kv_len 的前若干行) P 置 0, 最终无有效
    key 的行输出 0、lse=+inf, 对齐 fp8 的 all_masked_block / all_masked 语义。
    """
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)
    elif isinstance(softmax_scale, torch.Tensor):
        softmax_scale = float(softmax_scale.item())
    else:
        softmax_scale = float(softmax_scale)
    softmax_scale = _hifp4_ai_float32(softmax_scale)
    G = HIFP4_GROUP_SIZE
    FP8_DT = torch.float8_e4m3fn
    p_scale_val = (
        p_scale.item() if isinstance(p_scale, torch.Tensor) else float(p_scale)
    )
    ln_p_scale = (
        np.float16(math.log(float(np.float16(p_scale_val))))
        if p_scale_val != 1.0
        else np.float16(0.0)
    )
    EPSILON = 1e-20

    Q_BLOCK_SIZE = 64
    K_BLOCK_SIZE = 256
    V_BLOCK_SIZE = 1024
    NUM_C1V1 = 4
    C2_S2_STEP = 256

    qs_begin = 0
    qs_end = q_tensor.shape[2]
    kvs_begin = 0
    kvs_end = k_tensor.shape[2]

    with _ProfileStage("decode_fp4_to_bf16"):
        q_tensor = _hifp4_fp4_e1m2_tensor_to_bfloat16(q_tensor)
        k_tensor = _hifp4_fp4_e1m2_tensor_to_bfloat16(k_tensor)
        v_tensor = _hifp4_fp4_e1m2_tensor_to_bfloat16(v_tensor)
    v_antiquant_scale_cur = v_antiquant_scale_cur.transpose(0, 1, 3, 2)

    S = kvs_end - kvs_begin
    qs = q_tensor.shape[2]
    qd = q_tensor.shape[3]
    vd = v_tensor.shape[3]

    TILES_Q = (qs + Q_BLOCK_SIZE - 1) // Q_BLOCK_SIZE
    TILES_KV = (S + K_BLOCK_SIZE - 1) // K_BLOCK_SIZE
    TILES_V = (S + V_BLOCK_SIZE - 1) // V_BLOCK_SIZE

    with _ProfileStage("dequant_q_reverse"):
        q_tensor[0, 0, :, :] = (
            HiFP4_To_BF16_reverse_order(
                q_tensor[0, 0, :, :].copy().T,
                dequantScale_query_cur[0, 0, :, :].copy().T,
            )
        ).T
    out = np.zeros((qs, qd), dtype=np.float32)
    lse_out = np.zeros((qs,), dtype=np.float32)
    if return_stats:
        # FD 归并需要每段独立的 sum/max, 与 kernel FA 切分核写 workspace 对齐。
        stat_sum = np.zeros((qs,), dtype=np.float32)
        stat_max = np.zeros((qs,), dtype=np.float32)

    for i in range(TILES_Q):
        Sq_start = i * Q_BLOCK_SIZE
        Sq_end = min(Sq_start + Q_BLOCK_SIZE, qs)
        Qi = q_tensor[0, 0, Sq_start:Sq_end, :].astype(np.float32)
        o_i = np.zeros((Sq_end - Sq_start, qd), dtype=np.float32)
        sum_i = np.zeros((Sq_end - Sq_start, 1), dtype=np.float32)
        m_i = np.full((Sq_end - Sq_start, 1), -np.inf, dtype=np.float16)

        for v_idx in range(TILES_V):
            v_start = v_idx * V_BLOCK_SIZE
            v_end = min(v_start + V_BLOCK_SIZE, S)

            vi = v_tensor[:, :, v_start:v_end, :]
            v_dequant_groups = math.ceil((v_end - v_start) / G)
            v_scale_start = v_start // G
            v_scale_end = v_scale_start + v_dequant_groups
            v_antiquant_i = v_antiquant_scale_cur[:, :, v_scale_start:v_scale_end, :]
            with _ProfileStage("dequant_v_reverse"):
                vi_dequant = HiFP4_To_BF16_reverse_order(
                    vi[0, 0].copy(), v_antiquant_i[0, 0].copy()
                )
                vi_dequant = vi_dequant.astype(np.float32)

            P_drops = []
            m_blocks = []
            k_block_sizes = []
            mi = m_i.copy()

            for k in range(NUM_C1V1):
                k_idx = v_idx * NUM_C1V1 + k
                if k_idx >= TILES_KV:
                    break

                k_start = k_idx * K_BLOCK_SIZE
                k_end = min(k_start + K_BLOCK_SIZE, S)
                ki = k_tensor[:, :, k_start:k_end, :].copy()
                k_block_sizes.append(k_end - k_start)

                k_antiquant_i = k_antiquant_scale_cur[:, :, k_start:k_end, :].copy()
                with _ProfileStage("dequant_k_reverse"):
                    ki[0, 0] = (
                        HiFP4_To_BF16_reverse_order(
                            ki[0, 0].copy().T, k_antiquant_i[0, 0].copy().T
                        )
                    ).T
                with _ProfileStage("qk_matmul"):
                    S_ik = np.matmul(Qi, ki[0, 0].astype(np.float32).T)
                    S_ik = S_ik * softmax_scale
                    if causal_offset is not None:
                        row_idx = np.arange(Sq_start, Sq_end)[:, None]
                        col_idx = np.arange(k_start, k_end)[None, :]
                        allowed = col_idx <= row_idx + int(causal_offset)
                        S_ik = np.where(allowed, S_ik, -np.inf)
                    S_ik_fp16 = S_ik.astype(np.float16)

                # print("S_ik_fp16")
                # S_ik_fp16_pad = np.pad(S_ik_fp16, pad_width=((0, 0), (0, 8)), mode="constant")

                # print(S_ik_fp16.shape)
                # for i in range(S_ik_fp16.shape[-2]):
                #     line = [str(l) for l in S_ik_fp16[i]]
                #     print(f'[{", ".join(line)}]')

                # 与 fp8 golden 的 all_masked_block 对齐: 整块被 mask 的行(如
                # RIGHT_DOWN_CAUSAL 下 q_len > kv_len 的前若干行)直接置 P=0,
                # 避免 expDif(-inf, -inf) 产生 NaN 污染 online softmax。
                row_all_masked = np.all(np.isneginf(S_ik_fp16), axis=-1)
                m_block_k = np.max(S_ik_fp16, axis=-1, keepdims=True)
                m_block_k = np.ceil(m_block_k * np.float16(1.4423828125)) * np.float16(
                    0.693359375
                )
                m_block_k = np.maximum(mi, m_block_k)

                m_block_k_p = m_block_k - ln_p_scale

                S_ik_fp16Bin = S_ik_fp16.view(np.uint16)
                m_block_k_fp16Bin = m_block_k_p.astype(np.float16).view(np.uint16)
                s1_size = Sq_end - Sq_start
                s2_size = k_end - k_start
                # 批量 expDif -> fp8 (向量化快路径 + 边界 VALU 回退, 逐 bit 一致)
                if _USE_EXP_VECTOR:
                    if row_all_masked.any():
                        # 全 mask 行 expDif(-inf,-inf) 会出 NaN, 用 (0,0) 占位后清零
                        S_bits_eff = S_ik_fp16Bin.copy()
                        m_bits_eff = m_block_k_fp16Bin.copy()
                        S_bits_eff[row_all_masked, :] = 0
                        m_bits_eff[row_all_masked, 0] = 0
                    else:
                        S_bits_eff = S_ik_fp16Bin
                        m_bits_eff = m_block_k_fp16Bin
                    P_ik_drop = _expdif_to_fp8_batch(S_bits_eff, m_bits_eff, FP8_DT)
                    if row_all_masked.any():
                        P_ik_drop[row_all_masked, :] = 0
                else:
                    P_ik_drop = _expdif_to_fp8_scalar(
                        S_ik_fp16Bin, m_block_k_fp16Bin, FP8_DT
                    )
                    if row_all_masked.any():
                        P_ik_drop[row_all_masked, :] = 0
                # print("P_ik_drop nz")
                # P_ik_drop_pad = np.pad(P_ik_drop, pad_width=((0, 0), (0, 8)), mode="constant")

                # print(P_ik_drop.shape)
                # for j in range(8):
                #     for i in range(1):
                #         frac = P_ik_drop[i:(i+1), j*32:(j+1)*32]
                #         print(f'[{", ".join([str(f) for f in frac[0]])}],')
                P_drops.append(P_ik_drop)
                m_blocks.append(m_block_k.astype(np.float32))
                mi = m_block_k

            m_final = m_blocks[-1]

            if len(P_drops) == NUM_C1V1:
                P_ij_Vj = np.zeros((Sq_end - Sq_start, vd), dtype=np.float32)
                v_offset = 0
                P_big_list = []
                for k in range(len(P_drops)):
                    v_part_size = k_block_sizes[k]
                    V_part = vi_dequant[v_offset : v_offset + v_part_size, :]
                    v_offset += v_part_size
                    m_blocksBin = m_blocks[k].astype(np.float16).view(np.uint16)
                    m_finalBin = m_final.astype(np.float16).view(np.uint16)
                    rescale_k = np.zeros((Sq_end - Sq_start, 1), dtype=np.float16)
                    with _ProfileStage("rescale_k_valu_loop"):
                        for ii in range(m_blocksBin.shape[0]):
                            m_expdif = _hifp4_valu.base_expDifV0_fp16_to_fp16(
                                _hifp4_valu.fp16_t(int(m_blocksBin[ii])),
                                _hifp4_valu.fp16_t(int(m_finalBin[ii])),
                                _HIFP4_OP_INFO,
                                _HIFP4_STATUS,
                            )
                            bf16_r = _hifp4_valu.convertFloat2Float_fp16_to_bf16(
                                m_expdif, _HIFP4_OP_INFO, _HIFP4_STATUS
                            )
                            e8m0_r = _hifp4_valu.convertFloat2Float_bf16_to_e8m0(
                                bf16_r, _HIFP4_OP_INFO_CAST, _HIFP4_STATUS
                            )
                            bf16_back = _hifp4_valu.convertFloat2Float_e8m0_to_bf16(
                                e8m0_r, _HIFP4_OP_INFO, _HIFP4_STATUS
                            )
                            rescale_k[ii] = ctypes.c_float.from_buffer(
                                ctypes.c_uint32(bf16_back.bin << 16)
                            ).value
                    rescale_k = rescale_k.astype(np.float32)
                    with _ProfileStage("pv_matmul"):
                        P_big_list.append(P_drops[k] * rescale_k)
                        P_ij_Vj += np.matmul(P_drops[k] * rescale_k, V_part)
                P_big = np.concatenate(P_big_list, axis=-1)
                s1_size = Sq_end - Sq_start
                m_iBin = m_i.astype(np.float16).view(np.uint16)
                m_finalBin = m_final.astype(np.float16).view(np.uint16)
                rescale_old = np.zeros((s1_size, 1), dtype=np.float16)
                with _ProfileStage("rescale_old_valu_loop"):
                    for ii in range(s1_size):
                        expdif = _hifp4_valu.base_expDifV0_fp16_to_fp16(
                            _hifp4_valu.fp16_t(m_iBin[ii][0]),
                            _hifp4_valu.fp16_t(m_finalBin[ii][0]),
                            _HIFP4_OP_INFO,
                            _HIFP4_STATUS,
                        )
                        rescale_old[ii][0] = _hifp4_hex4_to_fp16(f"{expdif.bin:04x}")
                rescale_old = rescale_old.astype(np.float32)
                with _ProfileStage("accumulate_out"):
                    sum_i = rescale_old * sum_i
                    sum_i += np.sum(P_big, axis=-1, keepdims=True)
                    o_i = rescale_old * o_i + P_ij_Vj

                # print("o_i liao")
                # print(o_i.shape)
                # print(o_i)
                m_i = m_final.copy()
            else:
                P_ij_Vj = np.zeros((Sq_end - Sq_start, vd), dtype=np.float32)
                v_offset = 0
                P_big_list = []
                for k in range(len(P_drops)):
                    v_part_size = k_block_sizes[k]
                    V_part = vi_dequant[v_offset : v_offset + v_part_size, :]
                    v_offset += v_part_size
                    m_blocksBin = m_blocks[k].astype(np.float16).view(np.uint16)
                    m_finalBin = m_final.astype(np.float16).view(np.uint16)
                    rescale_k = np.zeros((Sq_end - Sq_start, 1), dtype=np.float16)
                    with _ProfileStage("rescale_k_valu_loop"):
                        for ii in range(m_blocksBin.shape[0]):
                            m_expdif = _hifp4_valu.base_expDifV0_fp16_to_fp16(
                                _hifp4_valu.fp16_t(int(m_blocksBin[ii])),
                                _hifp4_valu.fp16_t(int(m_finalBin[ii])),
                                _HIFP4_OP_INFO,
                                _HIFP4_STATUS,
                            )
                            bf16_r = _hifp4_valu.convertFloat2Float_fp16_to_bf16(
                                m_expdif, _HIFP4_OP_INFO, _HIFP4_STATUS
                            )
                            e8m0_r = _hifp4_valu.convertFloat2Float_bf16_to_e8m0(
                                bf16_r, _HIFP4_OP_INFO_CAST, _HIFP4_STATUS
                            )
                            bf16_back = _hifp4_valu.convertFloat2Float_e8m0_to_bf16(
                                e8m0_r, _HIFP4_OP_INFO, _HIFP4_STATUS
                            )
                            rescale_k[ii] = ctypes.c_float.from_buffer(
                                ctypes.c_uint32(bf16_back.bin << 16)
                            ).value
                    rescale_k = rescale_k.astype(np.float32)
                    with _ProfileStage("pv_matmul"):
                        P_big_list.append(P_drops[k] * rescale_k)
                        P_ij_Vj += np.matmul(P_drops[k] * rescale_k, V_part)
                P_big = np.concatenate(P_big_list, axis=-1)
                s1_size = Sq_end - Sq_start
                m_iBin = m_i.astype(np.float16).view(np.uint16)
                m_finalBin = m_final.astype(np.float16).view(np.uint16)
                rescale_old = np.zeros((s1_size, 1), dtype=np.float16)
                with _ProfileStage("rescale_old_valu_loop"):
                    for ii in range(s1_size):
                        expdif = _hifp4_valu.base_expDifV0_fp16_to_fp16(
                            _hifp4_valu.fp16_t(m_iBin[ii][0]),
                            _hifp4_valu.fp16_t(m_finalBin[ii][0]),
                            _HIFP4_OP_INFO,
                            _HIFP4_STATUS,
                        )
                        rescale_old[ii][0] = _hifp4_hex4_to_fp16(f"{expdif.bin:04x}")
                rescale_old = rescale_old.astype(np.float32)
                with _ProfileStage("accumulate_out"):
                    sum_i = rescale_old * sum_i
                    sum_i += np.sum(P_big, axis=-1, keepdims=True)
                    o_i = rescale_old * o_i + P_ij_Vj
                # print("o_i liao else")
                # print(o_i.shape)
                # for i in range(1):
                #     oo = [str(o) for o in o_i[i]]
                #     print(f"[{', '.join(oo)}],")
                m_i = m_final.copy()
                # print("m_i liao")
                # print(m_i)

        # 与 fp8 golden 的 all_masked 收尾对齐: 无任何有效 key 的行
        # (RIGHT_DOWN_CAUSAL 下 q 位置 i + (kv-q) < 0) 输出 0、lse=+inf,
        # 而非 0/0 与 -inf+log(0) 产生的 NaN。
        with _ProfileStage("tile_finalize"):
            current_sum = sum_i.flatten()
            current_m = m_i.flatten()
            valid_rows = ~np.isneginf(current_m)
            denom = np.where(current_sum == 0, 1.0, current_sum)
            out_block = o_i / denom[:, None]
            out_block[~valid_rows, :] = 0
            out[Sq_start:Sq_end, :] = out_block
            safe_sum = np.maximum(current_sum, 1e-20)
            block_lse = current_m + np.log(safe_sum)
            block_lse = np.where(valid_rows, block_lse, np.inf)
            lse_out[Sq_start:Sq_end] = block_lse
            if return_stats:
                stat_sum[Sq_start:Sq_end] = current_sum
                stat_max[Sq_start:Sq_end] = current_m

    if return_stats:
        return out, lse_out, stat_sum, stat_max
    out = out.astype(np_bfloat16)
    return out, lse_out


# ==============================================================================
# CPU Golden: HiFP4 decode (TND/N2TGD 输入 → BNSD 逆转换 → 逐 (b,n) 实长计算)
# ==============================================================================


def _bf16_numpy_to_torch(arr):
    """ml_dtypes.bfloat16 numpy → torch bf16 (uint16 位级还原); float32 回退路径
    经 torch 转 bf16 (ml_dtypes 缺失时的降级, 与 prefill golden 一致)。"""
    arr = np.ascontiguousarray(arr)
    if arr.dtype.name == "bfloat16":
        return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(arr).to(torch.bfloat16)


# ==============================================================================
# FD (Flash Decode) 分段对齐
# kernel SectionStreamK 按 (bn, m-block, s2-block) 把 KV 切成多个 core chunk,
# 每个 chunk 独立 online softmax + P fp8 量化, 跨 chunk 在 FD 阶段按 max 重标定
# 合并。golden 必须按同样分段模拟, 才能对齐 P 的 fp8 量化网格 (与 mxfp8 golden
# 的 sectioned 模式一致); metadata 不可用时回退整段(全局)语义。
# ==============================================================================
_FD_SECTION_CACHE = {}


def _fd_load_metadata_pt(path):
    """从指定路径 torch.load metadata .pt; 路径为空/文件不存在时返回 None。"""
    if not path:
        return None
    if not _os.path.isfile(path):
        logger.warning("[FD-Section] metadata .pt 不存在: %s", path)
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception as exc:  # pragma: no cover - 环境相关
        logger.warning("[FD-Section] 加载 metadata .pt 失败 (%s): %s", path, exc)
        return None


def _fd_is_simulation():
    return False


def _fd_derive_cu(seq_list):
    cu = [0]
    acc = 0
    for s in seq_list:
        acc += int(s)
        cu.append(acc)
    return cu


def _fd_generate_metadata_op(actual_seq_q, actual_seq_kv, kv_layout_u):
    """上板: 调用真实 quant_flash_attn_metadata 算子生成 metadata 并保存 .pt。"""
    import torch_npu  # noqa: F401
    from cann_ops_transformer.ops import quant_flash_attn_metadata

    _dev_id = globals().get("DEVICE_ID")
    if _dev_id is not None:
        torch.npu.set_device(int(_dev_id))
    layout_q = str(INPUT_LAYOUT or "TND").upper()
    if layout_q not in ("TND", "BNSD", "BSND"):
        layout_q = "TND"
    layout_kv = str(kv_layout_u or "TND").upper()
    layout_out = str(INPUT_LAYOUT or "TND").upper()
    if layout_out not in ("TND", "BNSD", "BSND"):
        layout_out = "TND"
    cu_q = (
        [int(x) for x in CU_SEQLENS_Q]
        if CU_SEQLENS_Q is not None
        else _fd_derive_cu(actual_seq_q)
    )
    cu_kv = (
        [int(x) for x in CU_SEQLENS_KV]
        if CU_SEQLENS_KV is not None
        else _fd_derive_cu(actual_seq_kv)
    )
    seq_q = (
        [int(x) for x in SEQUSED_Q]
        if SEQUSED_Q is not None
        else [int(x) for x in actual_seq_q]
    )
    seq_kv = (
        [int(x) for x in SEQUSED_KV]
        if SEQUSED_KV is not None
        else [int(x) for x in actual_seq_kv]
    )
    max_sq = (
        int(MAX_SEQLEN_Q)
        if (MAX_SEQLEN_Q is not None and int(MAX_SEQLEN_Q) > 0)
        else max(int(x) for x in actual_seq_q)
    )
    max_skv = (
        int(MAX_SEQLEN_KV)
        if (MAX_SEQLEN_KV is not None and int(MAX_SEQLEN_KV) > 0)
        else max(int(x) for x in actual_seq_kv)
    )

    def _npu_i32(values):
        return torch.tensor(values, dtype=torch.int32).npu().contiguous()

    meta = quant_flash_attn_metadata(
        num_heads_q=int(N_q),
        num_heads_kv=int(N_kv),
        head_dim=int(D),
        quant_mode=10,
        cu_seqlens_q=_npu_i32(cu_q) if layout_q == "TND" else None,
        cu_seqlens_kv=_npu_i32(cu_kv) if layout_kv == "TND" else None,
        seqused_q=_npu_i32(seq_q),
        seqused_kv=_npu_i32(seq_kv),
        mask_mode=int(SPARSE_MODE),
        layout_q=layout_q,
        layout_q_descale=str(Q_SCALE_LAYOUT or "N2TGD").upper(),
        layout_kv=layout_kv,
        layout_out=layout_out,
        max_seqlen_q=max_sq,
        max_seqlen_kv=max_skv,
    )
    torch.npu.synchronize()
    meta_cpu = meta.detach().to("cpu").contiguous()
    if METADATA_PT_PATH:
        parent = _os.path.dirname(_os.path.abspath(METADATA_PT_PATH))
        _os.makedirs(parent, exist_ok=True)
        torch.save(meta_cpu, METADATA_PT_PATH)
        logger.info(
            "[FD-Section] 上板生成 metadata 并保存: %s (shape=%s)",
            METADATA_PT_PATH,
            tuple(meta_cpu.shape),
        )
    return meta_cpu


def _fd_metadata_to_flat(metadata):
    """把主算子 metadata 输入槽 (.pt 加载后的 tensor/ndarray) 展平成 int list。

    仿真环境不调用 metadata 算子; metadata 由主算子输入槽直接提供 (通常来自
    预生成的 .pt/.bin 文件)。空槽或全 0 占位视为不可用, 返回 None。
    """
    if metadata is None:
        return None
    if isinstance(metadata, torch.Tensor):
        if metadata.numel() == 0:
            return None
        flat = metadata.detach().cpu().reshape(-1).tolist()
    elif isinstance(metadata, np.ndarray):
        if metadata.size == 0:
            return None
        flat = metadata.reshape(-1).tolist()
    else:
        flat = np.asarray(metadata).reshape(-1).tolist()
    if len(flat) < 16 or not any(int(v) for v in flat):
        return None
    flat = [int(v) for v in flat]
    # 校验 metadata header, 避免把随机/占位 int32 槽误当分核信息:
    # [sectionNum, isFd, mBase, s2Base, aicNum, ...], aicNum 0 时按 64 解析。
    section_num, m_base, s2_base = flat[0], flat[2], flat[3]
    aic_num = flat[4] if flat[4] > 0 else 64
    if section_num <= 0 or m_base <= 0 or s2_base <= 0:
        return None
    if 16 + section_num * aic_num * 16 > len(flat):
        return None
    return flat


def _fd_calc_s2_block_range(mi, m_base, s2_base, q_len, kv_len, sched_group):
    """复刻 kernel CalcS2Range: 返回 m-block mi 的 (s2Start块, s2End块) 开区间。"""
    if q_len == 0 or kv_len == 0:
        return 0, 0
    if int(SPARSE_MODE) in (0, 5):
        return 0, (kv_len + s2_base - 1) // s2_base
    if int(SPARSE_MODE) != 3:
        raise ValueError(f"golden 分段只支持 mask_mode=0/3, got {SPARSE_MODE}")
    m_size = q_len * sched_group
    m_first = mi * m_base
    if m_first >= m_size:
        return 0, 0
    m_last = min(m_first + m_base, m_size) - 1
    s1_first = m_first // sched_group
    s1_last = m_last // sched_group
    s2_first_tok = s1_first - q_len
    s2_last_tok = s1_last + kv_len - q_len
    if s2_first_tok >= kv_len or s2_last_tok < 0 or s2_last_tok < s2_first_tok:
        return 0, 0
    s2_first_tok = max(0, min(s2_first_tok, kv_len - 1))
    s2_last_tok = max(0, min(s2_last_tok, kv_len - 1))
    return s2_first_tok // s2_base, s2_last_tok // s2_base + 1


def _fd_decode_sections(meta_flat, seqused_q, seqused_kv):
    """解码 metadata FA 区: segments[bn][mi] = [(s2块起, s2块止), ...]。

    hifp4 decode 恒为 N2TGD -> head_num = N_kv (bn = b*N_kv + kv_head),
    m 行 = s1*G + g, sched_group = G。
    """
    META_SIZE = 16
    section_num = int(meta_flat[0])
    m_base = int(meta_flat[2])
    s2_base = int(meta_flat[3])
    aic_num = int(meta_flat[4])
    # 部分预生成 .pt 只写 sectionNum/mBase/s2Base, aicNum 槽位为 0;
    # 与 kernel / print_metadata.py 一致按固定 64 个 AIC core 解析。
    if aic_num <= 0:
        aic_num = 64
    if section_num <= 0 or m_base <= 0 or s2_base <= 0:
        raise ValueError(
            f"invalid metadata header: section={section_num}, mBase={m_base}, "
            f"s2Base={s2_base}, aicNum={aic_num}"
        )
    head_num = int(N_kv)
    sched_group = int(N_q) // head_num
    batch = len(seqused_kv)
    bn_total = batch * head_num
    m_blocks = [
        (int(seqused_q[bi]) * sched_group + m_base - 1) // m_base for bi in range(batch)
    ]
    s2_ranges = []
    for bi in range(batch):
        q_len = int(seqused_q[bi])
        kv_len = int(seqused_kv[bi])
        s2_ranges.append(
            [
                _fd_calc_s2_block_range(mi, m_base, s2_base, q_len, kv_len, sched_group)
                for mi in range(m_blocks[bi])
            ]
        )

    segments = [[[] for _ in range(m_blocks[bn // head_num])] for bn in range(bn_total)]

    def _advance(bn, mi):
        mi += 1
        if mi >= m_blocks[bn // head_num]:
            mi = 0
            bn += 1
        return bn, mi

    for sec in range(section_num):
        for core in range(aic_num):
            base_idx = META_SIZE + (sec * aic_num + core) * META_SIZE
            bn_s, m_s, s2_s, bn_e, m_e, s2_e = (
                int(v) for v in meta_flat[base_idx : base_idx + 6]
            )
            if bn_s == bn_e and m_s == m_e and s2_s == s2_e:
                continue
            bn, mi, s2 = bn_s, m_s, s2_s
            steps = 0
            while (bn, mi, s2) != (bn_e, m_e, s2_e):
                steps += 1
                if steps > 100000000 or bn >= bn_total:
                    raise ValueError("metadata chunk walk 越界")
                if mi >= m_blocks[bn // head_num]:
                    bn, mi = _advance(bn, mi)
                    s2 = 0
                    continue
                s2_start, s2_end = s2_ranges[bn // head_num][mi]
                if s2_end <= s2_start or s2 >= s2_end:
                    bn, mi = _advance(bn, mi)
                    s2 = 0
                    continue
                seg_end = min(s2_e, s2_end) if (bn == bn_e and mi == m_e) else s2_end
                if seg_end > s2:
                    segments[bn][mi].append((s2, seg_end))
                if seg_end >= s2_end:
                    bn, mi = _advance(bn, mi)
                    s2 = 0
                else:
                    s2 = seg_end

    for bi in range(batch):
        for h in range(head_num):
            bn = bi * head_num + h
            for mi in range(m_blocks[bi]):
                s2_start, s2_end = s2_ranges[bi][mi]
                cur = s2_start
                for aa, bb in segments[bn][mi]:
                    if aa != cur:
                        raise ValueError(
                            f"bn={bn} m={mi} 分段不连续: expect {cur}, got {aa}"
                        )
                    cur = bb
                if cur != s2_end:
                    raise ValueError(
                        f"bn={bn} m={mi} 分段覆盖 {cur} != {s2_end} (start={s2_start})"
                    )
    return m_base, s2_base, segments, head_num


def _get_hifp4_fd_section_info(actual_seq_q, actual_seq_kv, kv_layout_u, block_size):
    """从指定路径的 metadata .pt 解码 FD 分段。

    仿真环境不调用 ``quant_flash_attn_metadata``, 也不依赖调用方传入
    metadata_t; 直接 ``torch.load`` 由 ``METADATA_PT_PATH`` 指定的文件。
    """
    del block_size  # 仅用于 cache key 的旧签名参数, 保留兼容
    seq_q = (
        [int(x) for x in actual_seq_q]
        if SEQUSED_Q is None
        else [int(x) for x in SEQUSED_Q]
    )
    seq_kv = (
        [int(x) for x in actual_seq_kv]
        if SEQUSED_KV is None
        else [int(x) for x in SEQUSED_KV]
    )
    # 仿真: 从 METADATA_PT_PATH 指定的 .pt 加载;
    # 上板: 调真实 metadata 算子生成并保存 .pt。
    if _fd_is_simulation():
        meta_tensor = _fd_load_metadata_pt(METADATA_PT_PATH)
    else:
        try:
            meta_tensor = _fd_generate_metadata_op(
                actual_seq_q, actual_seq_kv, kv_layout_u
            )
        except Exception as exc:  # pragma: no cover - 环境相关
            logger.warning("[FD-Section] 上板 metadata 算子失败(%s), 尝试加载 .pt", exc)
            meta_tensor = _fd_load_metadata_pt(METADATA_PT_PATH)
    meta_list = _fd_metadata_to_flat(meta_tensor)
    if meta_list is None:
        logger.warning(
            "[FD-Section] metadata .pt 缺失/为空/非法 (%s), "
            "hifp4 decode golden 回退整段语义",
            METADATA_PT_PATH,
        )
        return None
    # header[1] = isFd: 0 表示该 metadata 未启用 FD, 不做跨核分段/归并,
    # 直接走整段 online softmax 语义 (与主算子 FD 关闭时一致)。
    if int(meta_list[1]) == 0:
        logger.info(
            "[FD-Section] metadata .pt isFd=0 (%s), hifp4 decode 使用整段语义",
            METADATA_PT_PATH,
        )
        return None

    try:
        pt_mtime = _os.path.getmtime(METADATA_PT_PATH) if METADATA_PT_PATH else None
    except OSError:
        pt_mtime = None
    key = (
        tuple(int(x) for x in actual_seq_q),
        tuple(int(x) for x in actual_seq_kv),
        int(N_q),
        int(N_kv),
        int(D),
        int(SPARSE_MODE),
        str(INPUT_LAYOUT),
        str(METADATA_PT_PATH),
        pt_mtime,
        len(meta_list),
        hash(tuple(meta_list)),
    )
    if key in _FD_SECTION_CACHE:
        return _FD_SECTION_CACHE[key]
    info = None
    try:
        info = _fd_decode_sections(meta_list, seq_q, seq_kv)
        split_num = sum(1 for bn_segs in info[2] for segs in bn_segs if len(segs) > 1)
        logger.info(
            "[FD-Section] hifp4 decode 分段: mBase=%d s2Base=%d headNum=%d "
            "跨核分段(bn,m)数=%d",
            info[0],
            info[1],
            info[3],
            split_num,
        )
    except Exception as exc:  # pragma: no cover - 环境相关
        logger.warning(
            "[FD-Section] hifp4 decode 分段获取失败, 回退整段 golden: %s", exc
        )
        info = None
    _FD_SECTION_CACHE[key] = info
    return info


def _fd_run_segments(
    q_seg,
    k_n,
    v_n,
    dq_seg,
    dk_n,
    dv_n,
    segments,
    s2_base,
    skv,
    causal_offset,
    s1_lo,
    actual_seq_q,
    actual_seq_kv,
    pfa_param,
    p_scale,
):
    """对单个 (b, n) 的若干 FD 分段各跑一次数值内核, 再按 FD 语义合并。

    每段独立 online softmax (段内 running max 连续, 与 kernel 一个 core chunk 一致)。
    为与 kernel FA 切分核/归并核逐位对齐, 使用 split 统计量 (sum_i, max_i) 与
    未做 bf16 舍入的 fp32 段内输出 O_i:
      M = max_i(max_i)
      w_i = sum_i * exp(max_i - M)          (kernel ComputeScaleValue)
      O = Σ_i O_i * (w_i / Σ_j w_j)         (kernel ReduceFinalRes)
      lse = M + ln(Σ_i w_i)
    """
    G_size = int(HIFP4_GROUP_SIZE)
    nrows = q_seg.shape[2]
    o_list = []
    sum_list = []
    max_list = []
    for blk_a, blk_b in segments:
        tok_lo = int(blk_a) * s2_base
        tok_hi = min(int(blk_b) * s2_base, int(skv))
        if tok_hi <= tok_lo:
            continue
        grp_lo = tok_lo // G_size
        grp_hi = (tok_hi + G_size - 1) // G_size
        co = None if causal_offset is None else int(causal_offset) + int(s1_lo) - tok_lo
        o_s, _lse_s, sum_s, max_s = _np_pfaattention_act_fp4_new(
            q_seg,
            k_n[:, :, tok_lo:tok_hi, :],
            v_n[:, :, tok_lo:tok_hi, :],
            None,
            None,
            SOFTMAX_SCALE,
            actual_seq_q,
            actual_seq_kv,
            0,
            0,
            pfa_param,
            dq_seg,
            dk_n[:, :, tok_lo:tok_hi, :],
            dv_n[:, :, :, grp_lo:grp_hi],
            None,
            None,
            None,
            None,
            None,
            p_scale=p_scale,
            out_dtype=str(np.int8),
            causal_offset=co,
            return_stats=True,
        )
        o_list.append(np.asarray(o_s, dtype=np.float32))
        sum_list.append(np.asarray(sum_s, dtype=np.float32))
        max_list.append(np.asarray(max_s, dtype=np.float32))
    if not o_list:
        return (
            np.zeros((nrows, int(D)), dtype=np.float32),
            np.full((nrows,), np.inf, dtype=np.float32),
        )
    sum_arr = np.stack(sum_list, axis=0)  # (S, nrows)
    _ps_val = p_scale.item() if hasattr(p_scale, "item") else float(p_scale)
    _ln_ps = (
        np.float16(math.log(float(np.float16(_ps_val))))
        if _ps_val != 1.0
        else np.float16(0.0)
    )
    max_arr = np.stack(
        [(m.astype(np.float16) - _ln_ps).astype(np.float32) for m in max_list], axis=0
    )  # kernel exports shifted max (half)
    valid = np.isfinite(max_arr)  # 全 mask 段 max=-inf -> 不参与
    g_max = np.where(valid, max_arr, -np.inf).max(axis=0)  # (nrows,)
    diff = np.where(valid, max_arr - g_max[None, :], -np.inf).astype(np.float32)
    w = np.where(valid, sum_arr * np.exp(diff), 0.0).astype(np.float32)  # (S, nrows)
    denom = w.sum(axis=0)  # (nrows,)
    safe = denom > 0
    w_norm = np.zeros_like(w)
    if np.any(safe):
        w_norm[:, safe] = w[:, safe] / denom[safe][None, :]
    numer = np.zeros((nrows, int(D)), dtype=np.float32)
    for o_s, wi in zip(o_list, w_norm):
        numer = numer + o_s * wi[:, None]
    o_out = np.zeros((nrows, int(D)), dtype=np.float32)
    lse_out = np.full((nrows,), np.inf, dtype=np.float32)
    if np.any(safe):
        o_out[safe] = numer[safe]
        lse_out[safe] = (g_max[safe] + np.log(denom[safe])).astype(np.float32)
    return o_out, lse_out


def cpu_hifp4_decode_golden(
    q_fp4_tnd,
    k_fp4,
    v_fp4,
    dequant_scale_q,
    k_antiquant_scale,
    v_antiquant_scale,
    actual_seq_q,
    actual_seq_kv,
    p_scale=1.0,
    block_table=None,
    kv_layout="TND",
    block_size=0,
):
    """HiFP4 decode CPU golden。

    入参 (numpy, 布局契约见模块 docstring):
      q_fp4_tnd:           packed uint8 (T, N_q, D/2) — TND
      k_fp4 / v_fp4:       packed uint8 — PA cache (PA_BNBD/PA_BBND/PA_NZ)
                           或 TND (T_kv, N_kv, D/2)
      dequant_scale_q:     fp32 bitcast (N_kv, T, G, D/64) N2TGD
      k_antiquant_scale:   fp32 bitcast — PA K scale 或 TND (T_kv, N_kv, D/64)
      v_antiquant_scale:   fp32 bitcast — PA V scale 或 TND varlen-packed (Tg, N_kv, D)
      block_table:         PA 时必填 (B, max_blocks) int
      kv_layout:           PA_BNBD / PA_BBND / PA_NZ / TND
      block_size:          PA 时必填 (>0)
      METADATA_PT_PATH:    模块级配置, 指定预生成 metadata .pt 的路径
                           (torch.load 读取, 含 header + FA 分核区);
                           缺失/非法时回退整段语义
    返回:
      (out_tnd, lse_nt):
        out_tnd: torch.bfloat16 (T, N_q, D) — T 取 q slot 的 T 维 (NPU
                 infershape 一致), cu 间隙行输出 0
        lse_nt:  numpy.float32 (N_q, T) N-major — 间隙行填 inf (NPU 行为)
    """
    if D is None or int(D) != 128:
        raise ValueError(
            f"HiFP4 decode golden 数值内核假设 D=128 (fp16 softmax scale "
            f"0.08837890625), got D={D}"
        )
    if int(SPARSE_MODE) not in (0, 3):
        raise NotImplementedError(
            f"HiFP4 decode golden 仅支持 mask_mode=0/3, got mask_mode={SPARSE_MODE}"
        )
    if _hifp4_valu is None:
        raise RuntimeError(
            "HiFP4 decode golden 依赖 VALU 库 (valuPythonWork.libVALU), "
            "导入失败 — 检查 pytest_121hif4_new/valuPythonWork 部署"
        )
    N_kv_ = int(N_kv) if N_kv is not None else None
    N_q_ = int(N_q) if N_q is not None else None
    if N_q_ is None or N_kv_ is None:
        raise ValueError(
            f"HiFP4 decode golden 需要注入 N_q/N_kv 全局变量, got N_q={N_q}, N_kv={N_kv}"
        )
    if N_q_ % N_kv_ != 0:
        raise ValueError(f"N_q must be divisible by N_kv, got N_q={N_q_}, N_kv={N_kv_}")
    gqa_group = N_q_ // N_kv_

    _profile_reset()
    actual_seq_q = [int(x) for x in actual_seq_q]
    actual_seq_kv = [int(x) for x in actual_seq_kv]
    G_size = int(HIFP4_GROUP_SIZE)

    # ----- 1. 数据/scale 逆转换 -> BNSD (S = max 实际长度) -----
    # Q 侧恒为 TND/N2TGD; K/V 侧按 kv_layout 分 PA (block_table gather) / TND
    _t_conv0 = _time.perf_counter()
    kv_layout_u = str(kv_layout or "TND").upper()
    if kv_layout_u in _PA_LAYOUTS:
        if block_table is None or int(block_size) <= 0:
            raise ValueError(
                f"HiFP4 decode PA ({kv_layout_u}) 需要 block_table 与 block_size>0, "
                f"got block_table={block_table is not None}, block_size={block_size}"
            )
        bt_np = np.asarray(block_table)
        k_bnsd = convert_kv_pa_to_bnsd(
            k_fp4, actual_seq_kv, block_size, bt_np, kv_layout_u
        )
        v_bnsd = convert_kv_pa_to_bnsd(
            v_fp4, actual_seq_kv, block_size, bt_np, kv_layout_u
        )
        dk_bnsd = convert_k_scale_pa_to_bnsd(
            k_antiquant_scale, actual_seq_kv, block_size, bt_np, kv_layout_u
        )
        dv_bnsd = convert_v_scale_pa_to_bnsd(
            v_antiquant_scale, actual_seq_kv, block_size, bt_np, kv_layout_u
        )
    else:
        k_bnsd = convert_tnd_to_bnsd(k_fp4, actual_seq_kv, cu_seqlens=CU_SEQLENS_KV)
        v_bnsd = convert_tnd_to_bnsd(v_fp4, actual_seq_kv, cu_seqlens=CU_SEQLENS_KV)
        dk_bnsd = convert_tnd_to_bnsd(
            k_antiquant_scale, actual_seq_kv, cu_seqlens=CU_SEQLENS_KV
        )
        dv_bnsd = convert_v_scale_tnd_to_bnsd(
            v_antiquant_scale, actual_seq_kv, group_size=G_size
        )
    q_bnsd = convert_tnd_to_bnsd(q_fp4_tnd, actual_seq_q, cu_seqlens=CU_SEQLENS_Q)
    dq_bnsd = convert_q_scale_n2tgd_to_bnsd(
        dequant_scale_q, actual_seq_q, cu_seqlens=CU_SEQLENS_Q, num_kv_heads=N_kv_
    )
    if _PROFILE_ENABLED:
        _PROFILE_STATS["convert_layouts"] = _PROFILE_STATS.get(
            "convert_layouts", 0.0
        ) + (_time.perf_counter() - _t_conv0)

    B_, N1_, S_q, _ = q_bnsd.shape
    if N1_ != N_q_:
        raise ValueError(f"q TND N 维 {N1_} != N_q={N_q_} — slot 形状与属性不一致")

    # ----- 2. 逐 (b, n) 按实际长度计算 (varlen; GQA 直接映射 kv head) -----
    out = np.zeros((B_, N_q_, S_q, int(D)), dtype=np_bfloat16)
    o_lse = np.zeros((B_, N_q_, S_q), dtype=np.float32)
    pfa_param = {"sparse": int(SPARSE_MODE), "lseflag": False}
    section_info = _get_hifp4_fd_section_info(
        actual_seq_q, actual_seq_kv, kv_layout_u, block_size
    )
    for b in range(B_):
        sq = actual_seq_q[b] if b < len(actual_seq_q) else 0
        skv = actual_seq_kv[b] if b < len(actual_seq_kv) else 0
        if sq <= 0 or skv <= 0:
            continue
        sg_kv = _num_scale_groups(skv, G_size)
        # mask_mode=3 RIGHT_DOWN_CAUSAL: delta = actual_seq_kv - actual_seq_q
        # (与 fp8 golden cpu_fp8_fullquant_golden 的
        #  causal_mask = k_range > (q_range + delta) 一致),
        # q 位置 i 允许 key j <= i + (skv - sq)。
        causal_offset = (skv - sq) if int(SPARSE_MODE) == 3 else None
        for n in range(N_q_):
            kv_head = n // gqa_group
            k_n = k_bnsd[b : b + 1, kv_head : kv_head + 1, :skv, :]
            v_n = v_bnsd[b : b + 1, kv_head : kv_head + 1, :skv, :]
            dk_n = dk_bnsd[b : b + 1, kv_head : kv_head + 1, :skv, :]
            dv_n = dv_bnsd[b : b + 1, kv_head : kv_head + 1, :, :sg_kv]
            q_full = q_bnsd[b : b + 1, n : n + 1, :sq, :]
            dq_full = dq_bnsd[b : b + 1, n : n + 1, :sq, :]
            if section_info is None:
                o, lse = _np_pfaattention_act_fp4_new(
                    q_full,
                    k_n,
                    v_n,
                    None,
                    None,
                    SOFTMAX_SCALE,
                    actual_seq_q,
                    actual_seq_kv,
                    0,
                    0,
                    pfa_param,
                    dq_full,
                    dk_n,
                    dv_n,
                    None,
                    None,
                    None,
                    None,
                    None,
                    p_scale=p_scale,
                    out_dtype=str(np.int8),
                    causal_offset=causal_offset,
                )
                out[b, n, :sq, :] = o
                o_lse[b, n, :sq] = lse
                continue
            m_base, s2_base, segments, head_num = section_info
            bn = b * head_num + kv_head
            segs_per_m = segments[bn]
            g_off = n - kv_head * gqa_group
            for mi, segs in enumerate(segs_per_m):
                # kernel m 行 = s1*G + g; 本 (n, mi) 覆盖的 s1 区间 [s1_lo, s1_hi)
                a_lo = mi * m_base - g_off
                a_hi = (mi + 1) * m_base - g_off
                s1_lo = (a_lo + gqa_group - 1) // gqa_group
                s1_hi = (a_hi + gqa_group - 1) // gqa_group
                s1_lo = max(s1_lo, 0)
                s1_hi = min(s1_hi, sq)
                if s1_lo >= s1_hi:
                    continue
                if not segs:
                    out[b, n, s1_lo:s1_hi, :] = 0
                    o_lse[b, n, s1_lo:s1_hi] = np.inf
                    continue
                o, lse = _fd_run_segments(
                    q_full[:, :, s1_lo:s1_hi, :],
                    k_n,
                    v_n,
                    dq_full[:, :, s1_lo:s1_hi, :],
                    dk_n,
                    dv_n,
                    segs,
                    s2_base,
                    skv,
                    causal_offset,
                    s1_lo,
                    actual_seq_q,
                    actual_seq_kv,
                    pfa_param,
                    p_scale,
                )
                out[b, n, s1_lo:s1_hi, :] = o
                o_lse[b, n, s1_lo:s1_hi] = lse

    # ----- 3. BNSD -> TND 输出 (T 以 q slot 的 T 维为准) -----
    offs_q = _batch_offsets(actual_seq_q, CU_SEQLENS_Q)
    T_q = int(q_fp4_tnd.shape[0])
    if max((e for _, e in offs_q), default=0) > T_q:
        raise ValueError(
            f"q TND T 维 {T_q} < cu_seqlens_q[-1]={max(e for _, e in offs_q)} — "
            "slot 形状与 cu_seqlens_q 不一致"
        )
    out_bf16 = _bf16_numpy_to_torch(out)  # (B, N_q, S_q, D)
    out_tnd = torch.zeros((T_q, N_q_, int(D)), dtype=torch.bfloat16)
    lse_tnd = np.full((T_q, N_q_), float("inf"), dtype=np.float32)
    for b, (s, e) in enumerate(offs_q):
        if e > s:
            out_tnd[s:e] = out_bf16[b, :, : e - s, :].transpose(0, 1)
            lse_tnd[s:e] = o_lse[b, :, : e - s].T
    # NPU LSE 为 N-major (N, T) — kernel LSE_N2GT
    lse_nt = np.ascontiguousarray(lse_tnd.T)

    logger.info(
        "[CPU Golden HiFP4 decode] B=%d, N_q=%d, N_kv=%d, T=%d, kv=%s, kv_layout=%s, out=%s",
        B_,
        N_q_,
        N_kv_,
        T_q,
        tuple(k_bnsd.shape),
        kv_layout_u,
        tuple(out_tnd.shape),
    )
    _profile_dump(
        "B=%d N_q=%d N_kv=%d sq=%s skv=%s D=%d"
        % (B_, N_q_, N_kv_, actual_seq_q, actual_seq_kv, int(D))
    )
    return out_tnd, lse_nt
