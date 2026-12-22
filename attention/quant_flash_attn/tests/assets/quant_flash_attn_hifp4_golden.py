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
"""HiFP4 (quant_mode=10) Flash Attention Golden.

从旧 quant_flash_attn_golden.py 中提取的 HiFP4 专用代码:
  - CPU golden: cpu_hifp4_golden (三阶量化 FP4 E1M2 + 32bit scale)
  - 辅助: _pack_hifloat4_to_uint8
  - FP4 编解码: HiFP4_To_BF16_reverse_order, _hifp4_cvt_* 等

依赖:
  - VALU 库 (valuPythonWork.libVALU): NPU 浮点单元精确仿真, cpu_hifp4_golden 需要
  - ml_dtypes (bfloat16): numpy bfloat16 支持

metadata 生成与主算子调用由框架 (impl/npu_preprocess.py + TTK 直调) 处理,
本模块只提供 CPU golden 参考实现与 FP4 编解码辅助。

全局变量由调用方 (impl/golden.py _apply_hifp4_golden_globals) 在调用前注入。
"""

import ctypes
import logging
import math
import os as _os
import struct
import time as _time

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ==============================================================================
# 分阶段耗时统计 (CPU golden 性能分析)
#   HIFP4_GOLDEN_PROFILE=1 时打开, 结束时把各阶段累计耗时打到日志/文件.
#   HIFP4_GOLDEN_PROFILE_FILE 可指定落盘路径 (默认不落盘).
# ==============================================================================
_PROFILE_ENABLED = _os.environ.get("HIFP4_GOLDEN_PROFILE") == "1"
_PROFILE_STATS = {}
# 批量 expDif->fp8 快路径开关 (默认开启; HIFP4_EXP_VECTOR=0 回退原逐元素实现, 用于 A/B)
_USE_EXP_VECTOR = _os.environ.get("HIFP4_EXP_VECTOR", "1") != "0"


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
    lines = ["[HIFP4 GOLDEN PROFILE] %s stage_sum=%.3fs" % (title, total)]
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
            logger.warning("[HIFP4 GOLDEN PROFILE] failed to write %s", out_path)


# ==============================================================================
# HiFP4 依赖: VALU (NPU 浮点单元精确仿真) + ml_dtypes (numpy bfloat16)
# ==============================================================================
_HIFP4_VALU_DIR = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)), "..", "..", "pytest_121hif4_new"
)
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

# ==============================================================================
# 配置区 — 全部由调用方 (impl/golden.py) 注入
# ==============================================================================
GRAPH_PATH = int(_os.environ.get("GRAPH_PATH", "0"))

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

ENABLE_PA = False
KV_CACHE_LAYOUT = "BnNBsD"
BLOCK_SIZE = 0
SPARSE_MODE = 0
Q_SCALE_LAYOUT = "BNSD"
ENABLE_LSE = False
INPUT_LAYOUT = "BNSD"
IS_CONTIGUOUS = True
DEVICE_ID = 0
SOFTMAX_SCALE = None
HIFP4_GROUP_SIZE = 64
ENABLE_ROPE = False
D_rope = 64

LAYOUT_Q = "BNSD"
LAYOUT_Q_DESCALE = "BNSD"
LAYOUT_KV = "BNSD"
LAYOUT_OUT = "BNSD"

# csv precision_tolerances / absolute_precision 由 impl/golden.py 暂存
_csv_precision_tolerances = None
_csv_absolute_precision = None


# ==============================================================================
# E6M2 / FP4 E1M2 编解码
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


def HiFP4_To_BF16_reverse_order_ref(in_tensor_hifp4, GHifp4Scale_, G=64):
    """原始逐分组实现 (保留作 A/B 位级对拍参考)。"""
    GHifp4Scale = GHifp4Scale_.view(np.int32)
    a = np.array(in_tensor_hifp4)
    Mi = a.shape[0]
    Ni = a.shape[1]
    Mcnt = np.ceil(Mi / G).astype(int)
    GE6M2 = np.zeros((Mcnt, Ni))
    GE1_8 = np.zeros((Mcnt * 8, Ni))
    GE1_16 = np.zeros((Mcnt * 16, Ni))

    for i in range(Mcnt):
        for j in range(Ni):
            e6m2, bits8, bits16 = _hifp4_split_32bit(GHifp4Scale[i][j])
            GE6M2[i, j] = e6m2
            GE1_8[i * 8 : i * 8 + 8, j] = bits8[::-1]
            GE1_16[i * 16 : i * 16 + 16, j] = bits16[::-1]
    x_pf16 = np.zeros((Mi, Ni))
    for i in range(Mcnt):
        for j in range(Ni):
            x = a[i * G : min((i + 1) * G, Mi), j]
            E6M2 = GE6M2[i, j]
            E1_8 = GE1_8[i * 8 : (i + 1) * 8, j]
            DE64_8 = np.repeat(E1_8, 8)
            E1_16 = GE1_16[i * 16 : (i + 1) * 16, j]
            DE64_16 = np.repeat(E1_16, 4)
            de64 = DE64_8 + DE64_16
            grp = E6M2 * (2.0 ** de64[: len(x)]) * x
            x_pf16[i * G : min((i + 1) * G, Mi), j] = grp
    x_pf16 = x_pf16.astype(np_bfloat16)

    return x_pf16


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
    de64 = de64.transpose(0, 2, 1)  # (Mcnt, G, Ni)
    ap = np.zeros((Mcnt * G, Ni), dtype=np.float64)
    ap[:Mi] = a.astype(np.float64)
    ap = ap.reshape(Mcnt, G, Ni)
    x_g = (e6m2[:, None, :] * (2.0**de64)) * ap
    x_pf16 = x_g.reshape(Mcnt * G, Ni)[:Mi]
    return x_pf16.astype(np_bfloat16)


def _hifp4_float_to_hex(f):
    return hex(struct.unpack("<I", struct.pack("<f", f))[0])


def _hifp4_IsRoundOne(sign, man, truncLen):
    roundingTruncLen = 64
    if truncLen >= roundingTruncLen:
        mask0 = 0
    else:
        mask0 = 0x1 << truncLen
    if truncLen > roundingTruncLen:
        mask1 = 0
    else:
        mask1 = 0x1 << (truncLen - 1)
    mask2 = mask1 - 1
    lastBit = (man & mask0) > 0
    truncHighBit = (man & mask1) > 0
    truncLeft = (man & mask2) > 0
    return truncHighBit and (truncLeft or lastBit)


def _hifp4_cvt_bfloat16_to_fp4_e1m2(x):
    sRet = 0
    if x < 0.0:
        sRet = 1
    x_abs = math.fabs(x)
    x = struct.unpack("<I", struct.pack("<f", x_abs))[0]
    x = x >> 16
    ef = x >> 7 & 0xFF
    mf = x & 0x7F
    mLenDelta = 7 - 2
    maxExp = 1
    expBias = 1
    eRet = 0
    mRet = 0
    eNorm = 0
    if ef == 0 and mf != 0:
        eNorm = ef - 127 + 1
    else:
        eNorm = ef - 127
    if (eNorm > (maxExp - expBias)) or (
        (eNorm == (maxExp - expBias)) and ((mf >> mLenDelta) == 0b11)
    ):
        return (sRet << 3) | 0b111
    elif eNorm <= -(expBias):
        eRet = 0
        mf = mf | 0x80
        mLenDelta -= eNorm + expBias - 1
        needRound = _hifp4_IsRoundOne(sRet, mf, mLenDelta)
        mRet = mf >> mLenDelta
        if needRound:
            mRet += 1
    else:
        eRet = eNorm + expBias
        needRound = _hifp4_IsRoundOne(sRet, mf, mLenDelta)
        mRet = mf >> mLenDelta
        if needRound:
            mRet += 1
        if ((mRet & 0b100) != 0) and needRound:
            eRet += 1
            mRet = 0
    if eRet >= 1:
        eRet = 1
    elif eRet == 0 and mRet == 0b100:
        eRet += 1
        mRet = 0
    return ((sRet) << 3) | ((eRet) << 2) | ((mRet) & 3)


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


def _hifp4_bfloat16_tensor_to_fp4_e1m2(in_tensor):
    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    new_in_tensor = in_tensor.reshape(multi_shape)
    out_tensor = np.zeros(multi_shape)
    for i in range(multi_shape):
        out_tensor[i] = _hifp4_cvt_bfloat16_to_fp4_e1m2(new_in_tensor[i])
    out_tensor = out_tensor.astype(np.uint8)
    fp4_shape = list(shape_tensor)
    fp4_shape[-1] = fp4_shape[-1] // 2
    fp4_tensor = np.zeros(multi_shape // 2).astype(np.uint8)
    for i in range(multi_shape // 2):
        fp4_tensor[i] = (out_tensor[i * 2 + 1] << 4) | out_tensor[i * 2]
    fp4_tensor = fp4_tensor.reshape(fp4_shape)
    return fp4_tensor


def _hifp4_fp4_e1m2_tensor_to_bfloat16_ref(in_tensor):
    """原始逐字节实现 (保留作 A/B 位级对拍参考)。"""
    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    in_tensor = in_tensor.reshape(multi_shape)
    bfloat16_shape = list(shape_tensor)
    bfloat16_shape[-1] = bfloat16_shape[-1] * 2
    bfloat16_tensor = np.zeros(multi_shape * 2).astype(np.uint16)
    fp32_tensor = np.zeros(multi_shape * 2).astype(np.float32)
    for i in range(multi_shape):
        bfloat16_tensor[i * 2], bfloat16_tensor[i * 2 + 1] = (
            _hifp4_cvt_fp4_e1m2_to_bfloat16(in_tensor[i])
        )
        fp32_tensor[i * 2] = struct.unpack(
            "!f", struct.pack("!I", bfloat16_tensor[i * 2].item() << 16)
        )[0]
        fp32_tensor[i * 2 + 1] = struct.unpack(
            "!f", struct.pack("!I", bfloat16_tensor[i * 2 + 1].item() << 16)
        )[0]
    fp32_tensor = fp32_tensor.reshape(bfloat16_shape)
    return fp32_tensor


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

    低 nibble -> 偶数位, 高 nibble -> 奇数位; 与 ref 版逐值相等。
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


# ==============================================================================
# 批量 expDif -> fp8 (numpy 向量化快路径 + 边界处 VALU 精确回退)
#   VALU expDif 与 fp16(exp(a-b)) 实测最大差 1 ULP; 对落在 fp8 舍入边界
#   ±_EXP_BOUNDARY_ULP 内的元素回退 VALU, 保证 fp8 结果逐 bit 一致.
# ==============================================================================
_EXP_BOUNDARY_ULP = int(_os.environ.get("HIFP4_EXP_BOUNDARY_ULP", "2"))

_FP16_TO_FP8_LUT_CACHE = {}
_FP8_TO_F32_LUT_CACHE = {}


def _get_fp16_to_fp8_lut(fp8_dtype):
    """fp16 位模式(0..65535) -> fp8 code，进程内只构建一次 (torch 语义一致)."""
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


def _fp16_bits_to_fp8_codes(bits_u16, fp8_dtype):
    return _get_fp16_to_fp8_lut(fp8_dtype)[bits_u16]


def _expdif_to_fp8_batch(s_bits, m_bits, fp8_dtype):
    """(s1,s2) fp16 bits + (s1,1) fp16 bits -> fp8(expDif) 的 float32 数组。

    只保证 fp8 量化后的结果与逐元素 VALU 完全一致 (下游只用 P_drop)。
    """
    s1, s2 = s_bits.shape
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


def hifp4_scale_generate(input_scale, scale_range=(187, 198)):
    pertoken_scale = np.random.randint(
        scale_range[0], scale_range[1], size=input_scale.shape, dtype=np.uint32
    )
    lower_bits_pertoken_scale = pertoken_scale & 0xFF
    pertoken_scale[:] = lower_bits_pertoken_scale
    return pertoken_scale


def _hifp4_hex4_to_fp16(hex_str, big_endian=True):
    raw = bytes.fromhex(hex_str)
    fmt = ">e" if big_endian else "<e"
    return struct.unpack(fmt, raw)[0]


def _hifp4_make_accum_seq(seq_lens):
    result = []
    acc = 0
    for s in seq_lens:
        acc += s
        result.append(acc)
    return result


def _hifp4_trans_bnsd_to_bsh(tensor, shape):
    B = shape[0]
    N = shape[1]
    S = shape[2]
    D = shape[3]
    H = N * D
    return tensor.transpose(0, 2, 1, 3).reshape(B, S, H)


def _hifp4_bsh_to_bnsd(tensor, bsh_shape, headnums, inputLayout="BSH"):
    if inputLayout == "BSH":
        B = bsh_shape[0]
        S = bsh_shape[1]
        H = bsh_shape[2]
        N = headnums
        D = H // N
        return tensor.reshape(B, S, N, int(D / 2)).transpose(0, 2, 1, 3), [B, N, S, D]
    elif inputLayout == "BSND":
        B = bsh_shape[0]
        S = bsh_shape[1]
        N = bsh_shape[2]
        D = bsh_shape[3]
        return tensor.transpose(0, 2, 1, 3), [B, N, S, D]
    elif inputLayout == "TND" or inputLayout == "NTD_TND":
        actSeqLength = [bsh_shape[0]]
        B = len(actSeqLength)
        S = max(actSeqLength)
        N = bsh_shape[1]
        D = bsh_shape[2]
        if inputLayout == "NTD_TND":
            N = bsh_shape[0]
            tensor = tensor.transpose(1, 0, 2)
        new_tensor = np.zeros((B, N, S, D), dtype=tensor.dtype)
        t_start = 0
        for b_index in range(B):
            act_s = actSeqLength[b_index]
            t_end = t_start + act_s
            if act_s == 0:
                continue
            for n_index in range(N):
                new_tensor[b_index, n_index, 0:act_s, :] = tensor[
                    t_start:t_end, n_index, :
                ]
            t_start += act_s
        return new_tensor, [B, N, S, D]
    else:
        return tensor, bsh_shape


def broadcast_kv_np(num_heads, num_kv_heads, kv_tensor):
    factor = num_heads // num_kv_heads
    B, _, S, D_half = kv_tensor.shape
    result = np.zeros((B, num_heads, S, D_half), dtype=kv_tensor.dtype)
    for i in range(num_heads):
        result[:, i : i + 1, :, :] = kv_tensor[:, i // factor : i // factor + 1, :, :]
    return result


def broadcast_kv_scale_4d(num_heads, num_kv_heads, scale_4d):
    factor = num_heads // num_kv_heads
    B, N_kv, *rest = scale_4d.shape
    result = np.zeros((B, num_heads, *rest), dtype=scale_4d.dtype)
    for i in range(num_heads):
        result[:, i : i + 1, ...] = scale_4d[:, i // factor : i // factor + 1, ...]
    return result


# ==============================================================================
# CPU Golden: _np_pfaattention_act_fp4_new + cpu_hifp4_golden
# ==============================================================================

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
):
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
    p_scale_val = _hifp4_ai_float32(p_scale_val)
    ln_p_scale = (
        np.float16(math.log(p_scale_val)) if p_scale_val != 1.0 else np.float16(0.0)
    )
    EPSILON = 1e-20

    Q_BLOCK_SIZE = 128
    K_BLOCK_SIZE = 128
    V_BLOCK_SIZE = 1024
    NUM_C1V1 = 8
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
                    S_ik_fp16 = S_ik.astype(np.float16)
                    m_block_k = np.max(S_ik_fp16, axis=-1, keepdims=True)
                    m_block_k = np.ceil(
                        m_block_k * np.float16(1.4423828125)
                    ) * np.float16(0.693359375)
                    m_block_k = np.maximum(mi, m_block_k)

                m_block_k_p = m_block_k - ln_p_scale

                S_ik_fp16Bin = np.ascontiguousarray(S_ik_fp16.view(np.uint16))
                m_block_k_fp16Bin = np.ascontiguousarray(
                    m_block_k_p.astype(np.float16).view(np.uint16)
                )
                # 批量 expDif -> fp8 (向量化快路径 + 边界 VALU 回退, 结果逐 bit 一致)
                if _USE_EXP_VECTOR:
                    P_ik_drop = _expdif_to_fp8_batch(
                        S_ik_fp16Bin, m_block_k_fp16Bin, FP8_DT
                    )
                else:
                    P_ik_drop = _expdif_to_fp8_scalar(
                        S_ik_fp16Bin, m_block_k_fp16Bin, FP8_DT
                    )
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
                        _fk = _hifp4_valu.convertFloat2Float_fp16_to_bf16
                        _fe = _hifp4_valu.convertFloat2Float_bf16_to_e8m0
                        _fb = _hifp4_valu.convertFloat2Float_e8m0_to_bf16
                        _edf = _hifp4_valu.base_expDifV0_fp16_to_fp16
                        _x1 = _hifp4_valu.fp16_t(0)
                        _x2 = _hifp4_valu.fp16_t(0)
                        _rb = np.zeros(m_blocksBin.shape[0], dtype=np.uint16)
                        for ii in range(m_blocksBin.shape[0]):
                            _x1.bin = int(m_blocksBin[ii])
                            _x2.bin = int(m_finalBin[ii])
                            m_expdif = _edf(_x1, _x2, _HIFP4_OP_INFO, _HIFP4_STATUS)
                            bf16_r = _fk(m_expdif, _HIFP4_OP_INFO, _HIFP4_STATUS)
                            e8m0_r = _fe(bf16_r, _HIFP4_OP_INFO_CAST, _HIFP4_STATUS)
                            bf16_back = _fb(e8m0_r, _HIFP4_OP_INFO, _HIFP4_STATUS)
                            _rb[ii] = bf16_back.bin
                        rescale_k = (
                            (_rb.astype(np.uint32) << 16)
                            .view(np.float32)
                            .astype(np.float16)
                            .astype(np.float32)
                            .reshape(-1, 1)
                        )
                    with _ProfileStage("pv_matmul"):
                        P_big_list.append(P_drops[k] * rescale_k)
                        P_ij_Vj += np.matmul(P_drops[k] * rescale_k, V_part)
                P_big = np.concatenate(P_big_list, axis=-1)
                s1_size = Sq_end - Sq_start
                m_iBin = m_i.astype(np.float16).view(np.uint16)
                m_finalBin = m_final.astype(np.float16).view(np.uint16)
                rescale_old = np.zeros((s1_size, 1), dtype=np.float16)
                with _ProfileStage("rescale_old_valu_loop"):
                    _edf2 = _hifp4_valu.base_expDifV0_fp16_to_fp16
                    _y1 = _hifp4_valu.fp16_t(0)
                    _y2 = _hifp4_valu.fp16_t(0)
                    _ob = np.zeros(s1_size, dtype=np.uint16)
                    for ii in range(s1_size):
                        _y1.bin = int(m_iBin[ii][0])
                        _y2.bin = int(m_finalBin[ii][0])
                        _ob[ii] = _edf2(_y1, _y2, _HIFP4_OP_INFO, _HIFP4_STATUS).bin
                    rescale_old = _ob.view(np.float16).astype(np.float32).reshape(-1, 1)
                with _ProfileStage("accumulate_out"):
                    sum_i = rescale_old * sum_i
                    sum_i += np.sum(P_big, axis=-1, keepdims=True)
                    o_i = rescale_old * o_i + P_ij_Vj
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
                        _fk = _hifp4_valu.convertFloat2Float_fp16_to_bf16
                        _fe = _hifp4_valu.convertFloat2Float_bf16_to_e8m0
                        _fb = _hifp4_valu.convertFloat2Float_e8m0_to_bf16
                        _edf = _hifp4_valu.base_expDifV0_fp16_to_fp16
                        _x1 = _hifp4_valu.fp16_t(0)
                        _x2 = _hifp4_valu.fp16_t(0)
                        _rb = np.zeros(m_blocksBin.shape[0], dtype=np.uint16)
                        for ii in range(m_blocksBin.shape[0]):
                            _x1.bin = int(m_blocksBin[ii])
                            _x2.bin = int(m_finalBin[ii])
                            m_expdif = _edf(_x1, _x2, _HIFP4_OP_INFO, _HIFP4_STATUS)
                            bf16_r = _fk(m_expdif, _HIFP4_OP_INFO, _HIFP4_STATUS)
                            e8m0_r = _fe(bf16_r, _HIFP4_OP_INFO_CAST, _HIFP4_STATUS)
                            bf16_back = _fb(e8m0_r, _HIFP4_OP_INFO, _HIFP4_STATUS)
                            _rb[ii] = bf16_back.bin
                        rescale_k = (
                            (_rb.astype(np.uint32) << 16)
                            .view(np.float32)
                            .astype(np.float16)
                            .astype(np.float32)
                            .reshape(-1, 1)
                        )
                    with _ProfileStage("pv_matmul"):
                        P_big_list.append(P_drops[k] * rescale_k)
                        P_ij_Vj += np.matmul(P_drops[k] * rescale_k, V_part)
                P_big = np.concatenate(P_big_list, axis=-1)
                s1_size = Sq_end - Sq_start
                m_iBin = m_i.astype(np.float16).view(np.uint16)
                m_finalBin = m_final.astype(np.float16).view(np.uint16)
                rescale_old = np.zeros((s1_size, 1), dtype=np.float16)
                with _ProfileStage("rescale_old_valu_loop"):
                    _edf2 = _hifp4_valu.base_expDifV0_fp16_to_fp16
                    _y1 = _hifp4_valu.fp16_t(0)
                    _y2 = _hifp4_valu.fp16_t(0)
                    _ob = np.zeros(s1_size, dtype=np.uint16)
                    for ii in range(s1_size):
                        _y1.bin = int(m_iBin[ii][0])
                        _y2.bin = int(m_finalBin[ii][0])
                        _ob[ii] = _edf2(_y1, _y2, _HIFP4_OP_INFO, _HIFP4_STATUS).bin
                    rescale_old = _ob.view(np.float16).astype(np.float32).reshape(-1, 1)
                with _ProfileStage("accumulate_out"):
                    sum_i = rescale_old * sum_i
                    sum_i += np.sum(P_big, axis=-1, keepdims=True)
                    o_i = rescale_old * o_i + P_ij_Vj
                    m_i = m_final.copy()

        with _ProfileStage("tile_finalize"):
            out[Sq_start:Sq_end, :] = o_i / (sum_i)
            current_sum = sum_i.flatten()
            current_m = m_i.flatten()
            safe_sum = np.maximum(current_sum, 1e-20)
            block_lse = current_m + np.log(current_sum)
            lse_out[Sq_start:Sq_end] = block_lse

    out = out.astype(np_bfloat16)
    return out, lse_out


def cpu_hifp4_golden(
    q_fp4,
    k_fp4,
    v_fp4,
    dequant_scale_q,
    k_antiquant_scale,
    v_antiquant_scale,
    actual_seq_q,
    actual_seq_kv,
    p_scale=1.0,
):
    pfa_param = {"sparse": SPARSE_MODE, "lseflag": False}
    _profile_reset()

    if INPUT_LAYOUT == "BSH":
        q_shape_bsh = [q_fp4.shape[0], q_fp4.shape[1], N_q * D]
        k_shape_bsh = [k_fp4.shape[0], k_fp4.shape[1], N_kv * D]
        v_shape_bsh = [v_fp4.shape[0], v_fp4.shape[1], N_kv * D]
        q_fp4, _ = _hifp4_bsh_to_bnsd(q_fp4, q_shape_bsh, N_q, INPUT_LAYOUT)
        k_fp4, _ = _hifp4_bsh_to_bnsd(k_fp4, k_shape_bsh, N_kv, INPUT_LAYOUT)
        v_fp4, _ = _hifp4_bsh_to_bnsd(v_fp4, v_shape_bsh, N_kv, INPUT_LAYOUT)

    B_, N_q_, Sq, _ = q_fp4.shape

    if N_q_ != N_kv:
        with _ProfileStage("broadcast_kv"):
            k_fp4 = broadcast_kv_np(N_q_, N_kv, k_fp4)
            v_fp4 = broadcast_kv_np(N_q_, N_kv, v_fp4)
            k_antiquant_scale = broadcast_kv_scale_4d(N_q_, N_kv, k_antiquant_scale)
            v_antiquant_scale = broadcast_kv_scale_4d(N_q_, N_kv, v_antiquant_scale)

    out = np.zeros((B_, N_q_, Sq, D), dtype=np_bfloat16)
    o_lse = np.zeros((B_, N_q_, Sq), dtype=np.float32)
    for b in range(B_):
        for n in range(N_q_):
            q_cur = q_fp4[b : b + 1, n : n + 1, :, :]
            k_cur = k_fp4[b : b + 1, n : n + 1, :, :]
            v_cur = v_fp4[b : b + 1, n : n + 1, :, :]
            dq_q = dequant_scale_q[b : b + 1, n : n + 1, :, :]
            dq_k = k_antiquant_scale[b : b + 1, n : n + 1, :, :]
            dq_v = v_antiquant_scale[b : b + 1, n : n + 1, :, :]

            logging.info("[GOLDEN TRACE] _np_pfaattention_act_fp4_new called")
            o, lse = _np_pfaattention_act_fp4_new(
                q_cur,
                k_cur,
                v_cur,
                None,
                None,
                SOFTMAX_SCALE,
                actual_seq_q,
                actual_seq_kv,
                0,
                0,
                pfa_param,
                dq_q,
                dq_k,
                dq_v,
                None,
                None,
                None,
                None,
                None,
                p_scale=p_scale,
                out_dtype=str(np.int8),
            )
            out[b, n, :, :] = o[:, :]
            o_lse[b, n, :] = lse[:]

    if INPUT_LAYOUT == "BSH":
        out = _hifp4_trans_bnsd_to_bsh(out, [B_, N_q_, Sq, D])

    out_uint16 = np.ascontiguousarray(out).view(np.uint16)
    _profile_dump(
        "B=%s N_q=%s N_kv=%s Sq=%s Skv=%s D=%s" % (B_, N_q_, N_kv, Sq, actual_seq_kv, D)
    )
    return torch.from_numpy(out_uint16).view(torch.bfloat16), o_lse


def _pack_hifloat4_to_uint8(arr):
    """hifloat4 (unpacked, 1 byte per fp4, 4-bit code in low nibble) -> packed uint8 (2 fp4 per byte).

    输入若为 hifloat4/float4_e1m2 (en_dtypes, itemsize=1, 1 byte per element):
      shape (..., D), 每字节低 4 bit 为一个 fp4 code
    输出为 packed uint8:
      shape (..., D//2), 每字节高 4 bit = 奇数 index code, 低 4 bit = 偶数 index code
    输入若已是 uint8 (packed) 则原样返回 (向后兼容)。
    """
    arr = np.ascontiguousarray(arr)
    dtype_str = str(arr.dtype)
    if "float4" not in dtype_str and "hifloat4" not in dtype_str:
        return arr
    src_u8 = arr.view(np.uint8)
    packed = ((src_u8[..., 1::2] & 0x0F) << 4) | (src_u8[..., 0::2] & 0x0F)
    return packed.astype(np.uint8)
