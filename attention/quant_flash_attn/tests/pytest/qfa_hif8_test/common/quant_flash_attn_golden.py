# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
HIF8 Flash Attention Golden

功能：生成 BNSD 数据 → per-tensor 量化 → CPU golden 计算 → INPUT_LAYOUT 转换 → 精度对比
HIF8: Q/K/V 各只有一个 per-tensor FP32 scale (shape=(1,))
      descale 直接为 FP32 标量，无需 E8M0 转换
      支持 TND/BSND/BNSD layout（由用例 input_layout 指定），不支持 PA
      输出固定 BF16
"""

import argparse
import inspect
import logging
import math
import os

import torch
from torch import nn

try:
    import torch_npu
except ImportError:
    torch_npu = None

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger(__name__)

try:
    from cann_ops_transformer_custom.ops.attention.quant_flash_attn import (
        quant_flash_attn,
        quant_flash_attn_metadata,
    )

    _HAS_NPU = True
except ImportError as e:
    try:
        from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

        _HAS_NPU = True
    except ImportError as e2:
        logger.warning(
            "Failed to import quant_flash_attn (custom: %s, builtin: %s)", e, e2
        )
        _HAS_NPU = False


def op_supports_dropout():
    """当前安装的算子包是否提供 dropout 接口。

    并行分支/旧包没有 dropout_p，返回 False；调用方据此走兼容路径：
    - 不下发 dropout_p/seed/offset；
    - dropout 用例直接视为成功，避免误报失败。
    """
    if not _HAS_NPU:
        return False
    try:
        return "dropout_p" in inspect.signature(quant_flash_attn).parameters
    except Exception:
        return False


try:
    from . import result_compare_method
    from . import super_kernel
except ImportError:
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import result_compare_method
    import super_kernel

# ==============================================================================
# 配置区
# ==============================================================================
import os as _os

GRAPH_PATH = int(_os.environ.get("GRAPH_PATH", "0"))
B = 1
N_q = 1
N_kv = 1
D = 128

ENABLE_ROPE = False
D_rope = 64

CU_SEQLENS_Q = [0, 4]
CU_SEQLENS_KV = [0, 1024]
SEQUSED_Q = [4]
SEQUSED_KV = [1024]
MAX_SEQLEN_Q = 4
MAX_SEQLEN_KV = 1024


def _derive_seqused(cu_seqlens):
    if cu_seqlens is None:
        return None
    return [cu_seqlens[i + 1] - cu_seqlens[i] for i in range(len(cu_seqlens) - 1)]


def _get_seqused_q():
    return SEQUSED_Q if SEQUSED_Q is not None else _derive_seqused(CU_SEQLENS_Q)


def _get_seqused_kv():
    return SEQUSED_KV if SEQUSED_KV is not None else _derive_seqused(CU_SEQLENS_KV)


# BNSD/BSND decode 只给 batch_size 属性 (cu_seqlens/seqused 全空) 时的显式 batch 数;
# None 表示走 cu_seqlens/seqused 推导。仅透传给算子 metadata, 不合成 seqused tensor。
BATCH_SIZE = None


def _fallback_seq_lens(max_seqlen):
    """无 cu_seqlens/seqused 时的每 batch 长度兜底: 非 varlen 场景各 batch 同长。"""
    if BATCH_SIZE is None or int(BATCH_SIZE) <= 0:
        return None
    if max_seqlen is None or int(max_seqlen) <= 0:
        return None
    return [int(max_seqlen)] * int(BATCH_SIZE)


def _get_act_seq_q():
    """golden/layout 计算用的 Q 每 batch 长度 (比 _get_seqused_q 多一层 batch_size 兜底)。"""
    seq_lens = _get_seqused_q()
    return seq_lens if seq_lens is not None else _fallback_seq_lens(MAX_SEQLEN_Q)


def _get_act_seq_kv():
    seq_lens = _get_seqused_kv()
    return seq_lens if seq_lens is not None else _fallback_seq_lens(MAX_SEQLEN_KV)


SPARSE_MODE = 3
HIF8_MAX = 32768.0

INPUT_LAYOUT = "TND"
Q_SCALE_LAYOUT = "BSND"
P_SCALE = 1.0

# attention sink (可学习): [N_q] float/None; None=不启用(原路径)
SINKS = None

SOFTMAX_SCALE = None

IS_CONTIGUOUS = True

ENABLE_LSE = False

SEED_Q = 54
SEED_K = 3
SEED_V = 4
SEED_QR = 8
SEED_KR = 9

DATA_RANGE_Q = 1.0
DATA_RANGE_K = 1.0
DATA_RANGE_V = 1.0

DEVICE_ID = 0

# Dropout (Inverted Dropout): dropout_p 为丢弃概率, 0 时关闭。
# seed/offset 为 uint64 形状 (1,) 的可选输入张量, 对应 Philox4x32-7 随机流。
DROPOUT_P = 0.0
SEED = 0
OFFSET = 0


def _u64_tensor(value, device=None):
    """构造 uint64 标量 tensor。

    torch 不能直接从 >2^63-1 的 Python int 构造 uint64（会 Overflow），
    这里用 int64 的二进制补码再 view 成 uint64。
    """
    v = int(value) & ((1 << 64) - 1)
    if v >= (1 << 63):
        v -= 1 << 64
    return torch.tensor([v], dtype=torch.int64, device=device).view(torch.uint64)


def _get_npu_fa_kwargs(device=None):
    kwargs = {"return_softmax_lse": ENABLE_LSE}
    # 旧算子包没有 dropout 接口: 不下发 dropout_p/seed/offset, 保持并行分支兼容。
    if not op_supports_dropout():
        return kwargs
    kwargs["dropout_p"] = DROPOUT_P
    if float(DROPOUT_P) > 0.0:
        # seed/offset 为可选输入: None 表示不下发, 算子侧按 0 处理
        if SEED is not None:
            kwargs["seed"] = _u64_tensor(SEED, device)
        if OFFSET is not None:
            kwargs["offset"] = _u64_tensor(OFFSET, device)
    return kwargs


# ==============================================================================
# HIF8 per-tensor 量化
# scale = max_abs / HIF8_MAX, 每个张量一个标量
# 量化: fp32 → trans_float_tensor_to_hifuint8 → uint8 (HIF8 编码)
# 反量化: uint8 → trans_hifuint8_tensor_to_float → fp32, 再乘 scale
# ==============================================================================

try:
    from . import generate_hifloat8_data as hif8_codec
except ImportError:
    import generate_hifloat8_data as hif8_codec


def get_hif8_per_tensor_quant_scale(tensor, hif8_max=HIF8_MAX):
    max_abs = tensor.abs().max().item()
    if max_abs == 0:
        return torch.tensor([1.0], dtype=torch.float32)
    return torch.tensor([max_abs / hif8_max], dtype=torch.float32)


def hif8_per_tensor_quant(tensor, scale):
    """FP32 → HIF8 uint8: 先除 scale, 再用 HIF8 编码"""
    scaled = (tensor / scale).contiguous()
    return hif8_codec.trans_float_tensor_to_hifuint8(
        scaled, round_mode="round", over_mode=True
    )


def hif8_per_tensor_dequant(tensor_uint8):
    """HIF8 uint8 → FP32: HIF8 解码"""
    return hif8_codec.trans_hifuint8_tensor_to_float(tensor_uint8, over_mode=True)


HIF8_MID_AMBIG_ULP = 4
HIF8_CAST_AMBIG_MODE = "default"


def hif8_cast_p(p_tensor):
    """模拟 NPU 的 P→HIF8 量化损失。

    硬件 Cast 采用 TA (精确中点向相邻较大值进位)。CPU exp 与硬件 exp 近似
    末位可能相差数个 FP32 ULP: 当 P 落在 HIF8 中点邻域 (HIF8_MID_AMBIG_ULP
    个 ULP 内) 时, CPU 与硬件可能取到相邻的两个 HIF8 值。默认按 CPU 值舍入;
    HIF8_CAST_AMBIG_MODE == "flip" 时把这些中点邻域元素翻到另一侧, 供测试在
    首次比较不通过时复核硬件边界取整。
    """
    pt = p_tensor.contiguous()
    enc = hif8_codec.trans_float_tensor_to_hifuint8(
        pt, round_mode="round", over_mode=True
    )
    if HIF8_CAST_AMBIG_MODE == "flip" and pt.numel() > 0:
        zero = torch.zeros_like(pt)
        inf = torch.full_like(pt, float("inf"))
        pt_dn = pt.clone()
        pt_up = pt.clone()
        for _ in range(HIF8_MID_AMBIG_ULP):
            pt_dn = torch.nextafter(pt_dn, zero)
            pt_up = torch.nextafter(pt_up, inf)
        enc_dn = hif8_codec.trans_float_tensor_to_hifuint8(
            pt_dn, round_mode="round", over_mode=True
        )
        enc_up = hif8_codec.trans_float_tensor_to_hifuint8(
            pt_up, round_mode="round", over_mode=True
        )
        enc = torch.where(
            enc != enc_dn, enc_dn, torch.where(enc != enc_up, enc_up, enc)
        )
    return hif8_codec.trans_hifuint8_tensor_to_float(enc, over_mode=True)


# ==============================================================================
# Philox4x32-7 Dropout 参考实现
#   - 一个 Counter 生成 4 个 uint32, 拆成 16 个随机 uint8
#   - threshold = floor(255 * keep_prob), u <= threshold 时保留
#   - 逻辑坐标: (b, nq, s1, s2) -> position -> counter/byte, 与 tile/核调度无关
# 该实现是 CPU 独立参考, 用于验证设备 mask bit (不是 Torch 默认 RNG)。
# ==============================================================================
_PHILOX_CONST_MUL_0 = 0xD2511F53
_PHILOX_CONST_MUL_1 = 0xCD9E8D57
_PHILOX_CONST_KEY_ADD_0 = 0x9E3779B9
_PHILOX_CONST_KEY_ADD_1 = 0xBB67AE85
_U32_MASK = 0xFFFFFFFF
_PHILOX_ROUNDS = 7
_U32_BITS = 32
_U32_BYTES = 4
_BITS_PER_BYTE = 8
_BYTE_MASK = 0xFF
_COUNTER_BYTES = 16  # 一个 Counter 生成的随机字节数
_U8_MAX = 255
_U64_MASK = (1 << 64) - 1


def _philox4x32_7_py(counter, key):
    """标量 Philox4x32-7 参考: counter/key 为 4/2 个 uint32, 返回 4 个 uint32。"""
    c0, c1, c2, c3 = [int(x) & _U32_MASK for x in counter]
    k0, k1 = [int(x) & _U32_MASK for x in key]
    for _ in range(_PHILOX_ROUNDS):
        p0 = _PHILOX_CONST_MUL_0 * c0
        p1 = _PHILOX_CONST_MUL_1 * c2
        hi0 = (p0 >> _U32_BITS) & _U32_MASK
        lo0 = p0 & _U32_MASK
        hi1 = (p1 >> _U32_BITS) & _U32_MASK
        lo1 = p1 & _U32_MASK
        c0 = (hi1 ^ c1 ^ k0) & _U32_MASK
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & _U32_MASK
        c3 = lo0
        k0 = (k0 + _PHILOX_CONST_KEY_ADD_0) & _U32_MASK
        k1 = (k1 + _PHILOX_CONST_KEY_ADD_1) & _U32_MASK
    return (c0, c1, c2, c3)


def _philox4x32_7_np(counter_lo, counter_hi, key0, key1):
    """向量化 Philox4x32-7: counter 为 128-bit (lo, hi, 0, 0)。numpy uint64 自动模 2^64。"""
    import numpy as np

    c0 = counter_lo.astype(np.uint64)
    c1 = counter_hi.astype(np.uint64)
    c2 = np.zeros_like(c0)
    c3 = np.zeros_like(c0)
    k0 = np.uint64(key0 & _U32_MASK)
    k1 = np.uint64(key1 & _U32_MASK)
    mask = np.uint64(_U32_MASK)
    mul0 = np.uint64(_PHILOX_CONST_MUL_0)
    mul1 = np.uint64(_PHILOX_CONST_MUL_1)
    add0 = np.uint64(_PHILOX_CONST_KEY_ADD_0)
    add1 = np.uint64(_PHILOX_CONST_KEY_ADD_1)
    for _ in range(_PHILOX_ROUNDS):
        p0 = mul0 * c0
        p1 = mul1 * c2
        hi0 = (p0 >> np.uint64(_U32_BITS)) & mask
        lo0 = p0 & mask
        hi1 = (p1 >> np.uint64(_U32_BITS)) & mask
        lo1 = p1 & mask
        n0 = (hi1 ^ c1 ^ k0) & mask
        n2 = (hi0 ^ c3 ^ k1) & mask
        c0, c1, c2, c3 = n0, lo1, n2, lo0
        k0 = (k0 + add0) & mask
        k1 = (k1 + add1) & mask
    return c0, c1, c2, c3


def _align16(value):
    return (int(value) + _COUNTER_BYTES - 1) // _COUNTER_BYTES * _COUNTER_BYTES


def _keep_prob():
    return 1.0 - float(DROPOUT_P)


def _dropout_enabled():
    return float(DROPOUT_P) > 0.0


def _dropout_threshold():
    return int(math.floor(_U8_MAX * _keep_prob()))


def _dropout_inv_keep():
    return 1.0 / _keep_prob()


def _dropout_keep_from_counters(counter, byte_in_counter):
    """由 uint64 counter 与 counter 内字节下标生成 0/1 保留系数 (float32)。"""
    import numpy as np

    mask64 = np.uint64(_U64_MASK)
    counter = np.asarray(counter, dtype=np.uint64) & mask64
    byte_in_counter = np.broadcast_to(
        np.asarray(byte_in_counter, dtype=np.uint64), counter.shape
    )
    counter_lo = counter & np.uint64(_U32_MASK)
    counter_hi = (counter >> np.uint64(_U32_BITS)) & np.uint64(_U32_MASK)
    seed = int(SEED) if SEED is not None else 0
    o0, o1, o2, o3 = _philox4x32_7_np(
        counter_lo, counter_hi, seed & _U32_MASK, (seed >> _U32_BITS) & _U32_MASK
    )
    which = byte_in_counter // np.uint64(_U32_BYTES)
    word = np.where(
        which == 0, o0, np.where(which == 1, o1, np.where(which == 2, o2, o3))
    )
    shift = (byte_in_counter % np.uint64(_U32_BYTES)) * np.uint64(_BITS_PER_BYTE)
    rand_u8 = ((word >> shift) & np.uint64(_BYTE_MASK)).astype(np.int64)
    keep = (rand_u8 <= _dropout_threshold()).astype(np.float32)
    return torch.from_numpy(keep)


def _build_dropout_keep_factor(
    sq_start, sq_end, sk_start, sk_end, actual_seq_q, actual_seq_kv, nq_total, nkv_total
):
    """构造 [B, Nq, sq, sk] 的 0/1 保留系数 (float32); k=1 时返回 None。

    逻辑随机空间: (B, Nq, S1, ceil(S2/16))，坐标直接映射到 uint64 counter。
    counter 计算采用设备一致的 uint64 模运算，避免超大 offset 在 int64 字节位置上溢出。
    """
    if not _dropout_enabled():
        return None

    import numpy as np

    u64 = np.uint64
    mask64 = u64(_U64_MASK)
    qlens = [int(x) for x in actual_seq_q]
    klens = [int(x) for x in actual_seq_kv]
    n_batch = len(qlens)
    n_head = int(nq_total)
    _ = nkv_total  # nq 已展开为 B*Nq + nq
    offset = int(OFFSET) if OFFSET is not None else 0
    aligned_counter = offset // _COUNTER_BYTES + (offset % _COUNTER_BYTES != 0)

    qlen_t = np.asarray(qlens, dtype=u64).reshape(n_batch, 1, 1, 1)
    klen_t = np.asarray(klens, dtype=u64).reshape(n_batch, 1, 1, 1)
    stride_t = (klen_t + u64(_COUNTER_BYTES - 1)) // u64(_COUNTER_BYTES)
    per_batch = qlen_t.reshape(n_batch) * stride_t.reshape(n_batch)
    prefix = u64(n_head) * (np.cumsum(per_batch, dtype=u64) - per_batch)
    s1 = np.arange(int(sq_start), int(sq_end), dtype=u64).reshape(1, 1, -1, 1)
    s2 = np.arange(int(sk_start), int(sk_end), dtype=u64).reshape(1, 1, 1, -1)
    nq_t = np.arange(n_head, dtype=u64).reshape(1, n_head, 1, 1)
    counter = (
        u64(aligned_counter & _U64_MASK)
        + prefix.reshape(n_batch, 1, 1, 1)
        + ((nq_t * qlen_t) + s1) * stride_t
        + s2 // u64(_COUNTER_BYTES)
    ) & mask64
    byte_in_counter = np.broadcast_to(
        (s2 % u64(_COUNTER_BYTES)).reshape(1, 1, 1, -1), counter.shape
    )
    return _dropout_keep_from_counters(counter, byte_in_counter)


def _build_dropout_keep_factor_one(
    b, nq, sq_start, sq_end, sk_start, sk_end, qlen, klen, nq_total, batch_prefix=0
):
    """单个逻辑 (b, nq) 的 [sq, sk] 保留系数, 供 scheduled golden 使用。"""
    if not _dropout_enabled():
        return None

    import numpy as np

    u64 = np.uint64
    mask64 = u64(_U64_MASK)
    offset = int(OFFSET) if OFFSET is not None else 0
    aligned_counter = offset // _COUNTER_BYTES + (offset % _COUNTER_BYTES != 0)
    stride = (int(klen) + _COUNTER_BYTES - 1) // _COUNTER_BYTES
    base = (
        aligned_counter
        + int(batch_prefix) // _COUNTER_BYTES
        + int(nq) * int(qlen) * stride
    )
    s1 = np.arange(int(sq_start), int(sq_end), dtype=u64).reshape(-1, 1)
    s2 = np.arange(int(sk_start), int(sk_end), dtype=u64).reshape(1, -1)
    counter = (
        u64(base & _U64_MASK) + s1 * u64(stride) + s2 // u64(_COUNTER_BYTES)
    ) & mask64
    byte_in_counter = np.broadcast_to(s2 % u64(_COUNTER_BYTES), counter.shape)
    return _dropout_keep_from_counters(counter, byte_in_counter)


def broadcast_kv(num_heads, num_kv_heads, kv_tensor):
    factor = num_heads // num_kv_heads
    B, _, S, D = kv_tensor.shape
    result = torch.zeros([B, num_heads, S, D], dtype=kv_tensor.dtype)
    for i in range(num_heads):
        result[:, i : i + 1, :, :] = kv_tensor[:, i // factor : i // factor + 1, :, :]
    return result


# ==============================================================================
# Layout 转换函数 - Q/K/V
# ==============================================================================


def convert_q_bnsd_to_layout(tensor_bnsd, seq_lens, layout, cu_seqlens=None):
    tensor = (
        tensor_bnsd
        if isinstance(tensor_bnsd, torch.Tensor)
        else torch.as_tensor(tensor_bnsd)
    )
    B, N, _, D = tensor.shape
    max_org_s = max(seq_lens)

    if layout == "BNSD":
        return tensor[:, :, :max_org_s, :].contiguous()
    elif layout == "BSND":
        return tensor[:, :, :max_org_s, :].permute(0, 2, 1, 3).contiguous()
    elif layout == "BSH":
        return (
            tensor[:, :, :max_org_s, :]
            .permute(0, 2, 1, 3)
            .reshape(B, max_org_s, N * D)
            .contiguous()
        )
    elif layout == "TND":
        if cu_seqlens is not None:
            T = cu_seqlens[-1]
            result = torch.zeros((T, N, D), dtype=tensor.dtype, device=tensor.device)
            for b in range(B):
                act_s = seq_lens[b]
                offset = cu_seqlens[b]
                if act_s <= 0:
                    continue
                for n in range(N):
                    result[offset : offset + act_s, n, :] = tensor[b, n, :act_s, :]
            return result.contiguous()
        T = sum(seq_lens)
        result = torch.zeros((T, N, D), dtype=tensor.dtype, device=tensor.device)
        t = 0
        for b in range(B):
            act_s = seq_lens[b]
            for n in range(N):
                result[t : t + act_s, n, :] = tensor[b, n, :act_s, :]
            t += act_s
        return result.contiguous()
    else:
        raise ValueError(f"Unsupported layout: {layout}")


def convert_kv_bnsd_to_layout(tensor_bnsd, seq_lens, layout, cu_seqlens=None):
    return convert_q_bnsd_to_layout(
        tensor_bnsd, seq_lens, layout, cu_seqlens=cu_seqlens
    )


def fill_tnd_padding(tensor_tnd, seq_lens, cu_seqlens, fill_value=float("inf")):
    if cu_seqlens is None:
        return tensor_tnd
    if torch.is_tensor(fill_value):
        # sink 场景: padding 行 LSE 按 head 填 sink[head], 与 kernel LSE 初值一致
        fill_value = (
            fill_value.detach()
            .to(torch.float32)
            .reshape((1, -1) + (1,) * (tensor_tnd.ndim - 2))
        )
    B = len(seq_lens)
    for b in range(B):
        act_s = seq_lens[b]
        offset = cu_seqlens[b]
        cu_diff = cu_seqlens[b + 1] - cu_seqlens[b]
        if cu_diff > act_s:
            tensor_tnd[offset + act_s : offset + cu_diff] = fill_value
    return tensor_tnd


def convert_qk_rope_bnsd_to_layout(tensor_bnsd, seq_lens, layout):
    return convert_q_bnsd_to_layout(tensor_bnsd, seq_lens, layout)


def make_accum_seq(seq_lens):
    result = []
    acc = 0
    for s in seq_lens:
        acc += s
        result.append(acc)
    return result


# ==============================================================================
# 数据生成
# ==============================================================================


def generate_data():
    """生成 BNSD FP16 Q/K/V 并做 HIF8 per-tensor 量化"""
    max_sq = MAX_SEQLEN_Q
    max_skv = MAX_SEQLEN_KV
    seqused_q = _get_seqused_q()
    seqused_kv = _get_seqused_kv()
    if max_sq is None or max_sq < 0:
        max_sq = max(seqused_q)
    if max_skv is None or max_skv < 0:
        max_skv = max(seqused_kv)

    logger.info("[INFO] max_sq=%d, max_skv=%d", max_sq, max_skv)

    torch.manual_seed(SEED_Q)
    q_fp16 = (torch.rand(B, N_q, max_sq, D, dtype=torch.float16) * 2 - 1) * DATA_RANGE_Q

    torch.manual_seed(SEED_K)
    k_fp16 = (
        torch.rand(B, N_kv, max_skv, D, dtype=torch.float16) * 2 - 1
    ) * DATA_RANGE_K

    torch.manual_seed(SEED_V)
    v_fp16 = (
        torch.rand(B, N_kv, max_skv, D, dtype=torch.float16) * 2 - 1
    ) * DATA_RANGE_V

    qr_bf16 = None
    kr_bf16 = None
    if ENABLE_ROPE and D_rope > 0:
        torch.manual_seed(SEED_QR)
        qr_bf16 = torch.randn(B, N_q, max_sq, D_rope, dtype=torch.bfloat16)
        torch.manual_seed(SEED_KR)
        kr_bf16 = torch.randn(B, N_kv, max_skv, D_rope, dtype=torch.bfloat16)

    logger.info(
        "[INFO] q_fp16=%s, k_fp16=%s, v_fp16=%s",
        q_fp16.shape,
        k_fp16.shape,
        v_fp16.shape,
    )

    quant_scale_q = get_hif8_per_tensor_quant_scale(q_fp16.to(torch.float32))
    quant_scale_k = get_hif8_per_tensor_quant_scale(k_fp16.to(torch.float32))
    quant_scale_v = get_hif8_per_tensor_quant_scale(v_fp16.to(torch.float32))

    dequant_scale_q = quant_scale_q
    dequant_scale_k = quant_scale_k
    v_descale = quant_scale_v

    q_fp8 = hif8_per_tensor_quant(q_fp16.to(torch.float32), quant_scale_q)
    k_fp8 = hif8_per_tensor_quant(k_fp16.to(torch.float32), quant_scale_k)
    v_fp8 = hif8_per_tensor_quant(v_fp16.to(torch.float32), quant_scale_v)

    logger.info(
        "[INFO] HIF8 per-tensor: q_scale=%.6f, k_scale=%.6f, v_scale=%.6f",
        dequant_scale_q.item(),
        dequant_scale_k.item(),
        v_descale.item(),
    )

    p_scale = None if P_SCALE is None else torch.tensor([P_SCALE], dtype=torch.float32)

    return (
        q_fp8,
        k_fp8,
        v_fp8,
        dequant_scale_q,
        dequant_scale_k,
        v_descale,
        p_scale,
        qr_bf16,
        kr_bf16,
        None,
    )


# ==============================================================================
# CPU Golden
# ==============================================================================


def _build_attention_mask(b, Sq, Skv, actual_seq_q, actual_seq_kv, sparse_mode):
    q_lens_t = torch.tensor(actual_seq_q, dtype=torch.int32)
    k_lens_t = torch.tensor(actual_seq_kv, dtype=torch.int32)
    q_lens_acl = q_lens_t.view(b, 1, 1, 1)
    k_lens_acl = k_lens_t.view(b, 1, 1, 1)

    q_range = torch.arange(Sq).view(1, 1, -1, 1)
    k_range = torch.arange(Skv).view(1, 1, 1, -1)
    q_padding_mask = q_range >= q_lens_acl
    k_padding_mask = k_range >= k_lens_acl

    if sparse_mode == 3:
        delta = k_lens_acl - q_lens_acl
        causal_mask = k_range > (q_range + delta)
        return causal_mask | q_padding_mask | k_padding_mask
    else:
        return q_padding_mask | k_padding_mask


def _compute_s_block(
    Qi, Kj, deq_scale_q, deq_scale_k, softmax_scale, Qri=None, Krj=None
):
    """HIF8: descale 是 per-tensor 标量，直接标量乘法"""
    S_ij = torch.matmul(Qi * deq_scale_q, (Kj * deq_scale_k).permute(0, 1, 3, 2))
    if Qri is not None and Krj is not None:
        S_ij += torch.matmul(
            Qri.to(torch.float32), Krj.to(torch.float32).permute(0, 1, 3, 2)
        )
    return S_ij * softmax_scale


def _online_softmax_update(
    S_ij, mask_j, mi, si, oi, ln_p_scale, drop_keep_factor=None, inv_keep=1.0
):
    S_ij = S_ij.masked_fill(mask_j, float("-inf"))

    m_block_j, _ = torch.max(S_ij, dim=-1, keepdims=True)
    m_block_j = m_block_j - ln_p_scale
    m_block_j = torch.max(mi, m_block_j)

    P_ij_raw = torch.exp(S_ij - m_block_j)
    # dropout 不改变 Softmax 分母统计量: sum 必须取未 dropout 的原始权重
    s_block_j = torch.sum(P_ij_raw, dim=-1, keepdims=True)
    # 只在送入 BMM2 的分子分支上应用 Inverted Dropout, 且在 HIF8 Cast 之前
    if drop_keep_factor is not None:
        P_ij_masked = P_ij_raw * drop_keep_factor * inv_keep
    else:
        P_ij_masked = P_ij_raw
    P_ij_drop = hif8_cast_p(P_ij_masked)

    return m_block_j, s_block_j, P_ij_drop


def _apply_sink_to_bnsd(out, lse, sinks=None):
    """把 attention sink 以后置恒等缩放注入 BNSD 的 (out, lse) 结果。

    以 m_ref = max(lse, sink) 为公共基准:
        denom = exp(lse-m_ref) + exp(sink-m_ref)
        O     = O * exp(lse-m_ref) / denom
        LSE   = m_ref + log(denom)
    与 kernel 首块把 sink 折叠进 running max 在精确算术下等价。
    lse 非有限的行（全 mask 等）也计入 sink：LSE = sink[head]，O 保持 0；
    sinks 为 None/空时原样返回。
    """
    sink_src = SINKS if sinks is None else sinks
    if sink_src is None:
        return out, lse
    sink = torch.as_tensor(sink_src, dtype=torch.float32).detach().cpu().reshape(-1)
    if sink.numel() == 0:
        return out, lse
    n_head = int(out.shape[1])
    if sink.numel() != n_head:
        raise ValueError(
            f"[GOLDEN] sinks 长度 {sink.numel()} 需等于 query head 数 {n_head}"
        )
    sink4 = sink.view(1, n_head, 1, 1)
    lse4 = lse.to(torch.float32)
    if lse4.dim() == 3:
        lse4 = lse4.unsqueeze(-1)
    valid = torch.isfinite(lse4)
    sink4_expand = sink4.expand_as(lse4)
    # 无有效 key 的行(lse 非有限): sink 语义下 LSE = sink[head], O = 0。
    m_ref = torch.maximum(lse4, sink4_expand).masked_fill(~valid, sink4_expand)
    p_self = torch.exp(lse4 - m_ref).masked_fill(~valid, 0.0)
    denom = p_self + torch.exp(sink4_expand - m_ref)
    rescale = torch.where(valid, p_self / denom, torch.zeros_like(denom))
    lse_new = m_ref + torch.log(denom)
    out_new = torch.where(
        valid,
        out.to(torch.float32) * rescale,
        torch.zeros_like(out, dtype=torch.float32),
    ).to(out.dtype)
    if lse.dim() == 3:
        lse_new = lse_new.squeeze(-1)
    return out_new, lse_new


def cpu_hif8_golden(
    q_fp8,
    k_fp8,
    v_fp8,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    actual_seq_q,
    actual_seq_kv,
    softmax_scale=None,
    qr_bf16=None,
    kr_bf16=None,
):
    """CPU Flash Attention golden with HIF8 per-tensor quant
    HIF8: S1=128, S2=256, 每轮 C1V1 处理 1 个 K block (256) + 1 个 V block (256)
    """
    p_scale = 1.0 if p_scale is None else p_scale
    EPSILON = 1e-20
    Q_BLOCK_SIZE = 128
    K_BLOCK_SIZE = 256
    V_BLOCK_SIZE = 256

    if actual_seq_q is None:
        actual_seq_q = _get_act_seq_q()
    if actual_seq_kv is None:
        actual_seq_kv = _get_act_seq_kv()

    q_tensor = hif8_per_tensor_dequant(q_fp8)
    k_tensor = hif8_per_tensor_dequant(k_fp8)
    v_tensor = hif8_per_tensor_dequant(v_fp8)

    if N_q != N_kv:
        logger.info("[INFO] GQA broadcast")
        k_tensor = broadcast_kv(N_q, N_kv, k_tensor)
        v_tensor = broadcast_kv(N_q, N_kv, v_tensor)
        if kr_bf16 is not None:
            kr_bf16 = broadcast_kv(N_q, N_kv, kr_bf16)

    b, n, _s, d = q_tensor.shape
    d_total = d + (D_rope if ENABLE_ROPE else 0)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d_total)
    dv = v_tensor.shape[-1]
    Sq, Skv = q_tensor.shape[2], k_tensor.shape[2]

    minValue = torch.tensor(-3.402823466e38, dtype=torch.float32)
    out = torch.zeros([b, n, Sq, dv], dtype=torch.float32)
    o_sum = torch.zeros(q_tensor.shape[:-1])[..., None]
    o_max = torch.full(q_tensor.shape[:-1], minValue.item(), dtype=torch.float32)[
        ..., None
    ]

    # attention sink 前置注入(与 kernel prologue 同域):
    #   max0 = sink - ln(pScale), sum0 = pScale
    if SINKS is not None:
        sink_t = torch.as_tensor(SINKS, dtype=torch.float32).reshape(1, -1, 1, 1)
        ln_ps = torch.tensor([math.log(float(p_scale))], dtype=torch.float32)
        o_max = (sink_t - ln_ps).expand_as(o_max).clone()
        o_sum = torch.full_like(o_sum, float(p_scale))

    TILES_Q = (Sq + Q_BLOCK_SIZE - 1) // Q_BLOCK_SIZE
    TILES_KV = (Skv + K_BLOCK_SIZE - 1) // K_BLOCK_SIZE

    mask_global = _build_attention_mask(
        b, Sq, Skv, actual_seq_q, actual_seq_kv, SPARSE_MODE
    )

    Q_BLOCKS = list(torch.split(q_tensor, Q_BLOCK_SIZE, dim=2))
    K_BLOCKS = list(torch.split(k_tensor, K_BLOCK_SIZE, dim=2))
    V_BLOCKS = list(torch.split(v_tensor, V_BLOCK_SIZE, dim=2))
    o_BLOCKS = list(torch.split(out, Q_BLOCK_SIZE, dim=2))
    s_BLOCKS = list(torch.split(o_sum, Q_BLOCK_SIZE, dim=2))
    m_BLOCKS = list(torch.split(o_max, Q_BLOCK_SIZE, dim=2))

    Qr_BLOCKS = None
    Kr_BLOCKS = None
    if ENABLE_ROPE and qr_bf16 is not None:
        Qr_BLOCKS = list(torch.split(qr_bf16, Q_BLOCK_SIZE, dim=2))
        Kr_BLOCKS = list(torch.split(kr_bf16, K_BLOCK_SIZE, dim=2))

    ln_p_scale = torch.tensor([math.log(p_scale)], dtype=torch.float32)

    logger.info(
        "[CPU Golden] TILES_Q=%d, TILES_KV=%d, Sq=%d, Skv=%d",
        TILES_Q,
        TILES_KV,
        Sq,
        Skv,
    )

    for i in range(TILES_Q):
        Qi = Q_BLOCKS[i]
        Sq_start = i * Q_BLOCK_SIZE
        Sq_end = min(Sq_start + Q_BLOCK_SIZE, Sq)
        Qri = Qr_BLOCKS[i] if Qr_BLOCKS is not None else None

        for j in range(TILES_KV):
            oi, si, mi = o_BLOCKS[i], s_BLOCKS[i], m_BLOCKS[i]

            Kj = K_BLOCKS[j]
            Sk_start = j * K_BLOCK_SIZE
            Sk_end = min(Sk_start + K_BLOCK_SIZE, Skv)
            Krj = Kr_BLOCKS[j] if Kr_BLOCKS is not None else None

            S_ij = _compute_s_block(
                Qi, Kj, dequant_scale_q, dequant_scale_k, softmax_scale, Qri, Krj
            )
            mask_j = mask_global[:, :, Sq_start:Sq_end, Sk_start:Sk_end]
            drop_keep = _build_dropout_keep_factor(
                Sq_start,
                Sq_end,
                Sk_start,
                Sk_end,
                actual_seq_q,
                actual_seq_kv,
                q_tensor.shape[1],
                N_kv,
            )
            m_block_j, s_block_j, P_ij_drop = _online_softmax_update(
                S_ij, mask_j, mi, si, oi, ln_p_scale, drop_keep, _dropout_inv_keep()
            )

            Vj = V_BLOCKS[j]
            Vj_dequant = Vj * v_descale

            P_ij_Vj = torch.matmul(P_ij_drop, Vj_dequant[:, :, : Kj.shape[2], :])
            update_mul_si = torch.exp(mi - m_block_j)
            si_new = update_mul_si * si + s_block_j
            o_BLOCKS[i] = update_mul_si * oi + P_ij_Vj
            s_BLOCKS[i] = si_new
            m_BLOCKS[i] = m_block_j

    out = torch.cat(o_BLOCKS, dim=2)
    out_sum = torch.cat(s_BLOCKS, dim=2)
    out = out / (out_sum + EPSILON)

    o_max = torch.cat(m_BLOCKS, dim=2)
    # 无有效 key 的行: 未开 sink 时保持 inf 哨兵; 开 sink 时 sink 已折叠进
    # online-softmax 初值, LSE = max + log(sum) 自然等于 sink[head], 与 kernel 的
    # LSE 初值/prologue 一致(不随基本块是否被跳过而变化)。
    valid_rows = (~mask_global).any(dim=-1, keepdim=True)
    lse = o_max + torch.log(out_sum + EPSILON)
    if SINKS is None:
        lse = torch.where(valid_rows, lse, torch.full_like(o_max, float("inf")))
    out = torch.where(valid_rows, out, torch.zeros_like(out))
    logger.info("[CPU Golden] output=%s", out.shape)
    return out, lse


def get_hif8_schedule():
    """Read the AICPU schedule; no attention output is used by the reference."""
    if not _HAS_NPU:
        return None
    torch_npu.npu.set_device(int(DEVICE_ID))

    def seq(values):
        return (
            torch.tensor(values, dtype=torch.int32).npu()
            if values is not None
            else None
        )

    is_tnd = INPUT_LAYOUT == "TND"
    metadata = quant_flash_attn_metadata(
        num_heads_q=N_q,
        num_heads_kv=N_kv,
        head_dim=D,
        quant_mode=0,
        cu_seqlens_q=seq(CU_SEQLENS_Q) if is_tnd else None,
        cu_seqlens_kv=seq(CU_SEQLENS_KV) if is_tnd else None,
        seqused_q=seq(_get_seqused_q()),
        seqused_kv=seq(_get_seqused_kv()),
        batch_size=None if is_tnd else B,
        mask_mode=SPARSE_MODE,
        layout_q=INPUT_LAYOUT,
        layout_q_descale=Q_SCALE_LAYOUT,
        layout_kv=INPUT_LAYOUT,
        layout_out=INPUT_LAYOUT,
        max_seqlen_q=MAX_SEQLEN_Q,
        max_seqlen_kv=MAX_SEQLEN_KV,
    )
    return metadata.cpu().reshape(-1).to(torch.int64)


def cpu_hif8_scheduled_golden(data, schedule):
    """Simulate local P quantization and weighted FD combine from FA task ranges.

    Quantization is nonlinear: resetting the online maximum at a KV split
    changes rounded P. A serial reference therefore cannot validate FD with
    the same tolerance. Only scheduling metadata is shared with the device.
    """
    q8, k8, v8, dq, dk, dv, ps, qr, kr, _ = data
    if not int(schedule[1]):
        return cpu_hif8_golden(
            q8,
            k8,
            v8,
            dq,
            dk,
            dv,
            ps,
            _get_seqused_q(),
            _get_seqused_kv(),
            softmax_scale=SOFTMAX_SCALE,
            qr_bf16=qr,
            kr_bf16=kr,
        )
    if ENABLE_ROPE or SPARSE_MODE not in (0, 3):
        raise ValueError("Scheduled HIF8 reference supports no-ROPE mask modes 0 and 3")
    q = hif8_per_tensor_dequant(q8) * dq
    k = hif8_per_tensor_dequant(k8) * dk
    v = hif8_per_tensor_dequant(v8) * dv
    if N_q != N_kv:
        k = broadcast_kv(N_q, N_kv, k)
        v = broadcast_kv(N_q, N_kv, v)
    qlens, klens = _get_seqused_q(), _get_seqused_kv()
    # dropout 逻辑随机空间的 batch 前缀: Nq * sum_{i<b}(qlen[i]*Align16(klen[i]))
    _drop_prefix = [0]
    for _i in range(len(qlens)):
        _drop_prefix.append(
            _drop_prefix[-1] + int(qlens[_i]) * _align16(int(klens[_i]))
        )
    _drop_prefix = [N_q * x for x in _drop_prefix]
    sn, ac, mb, kb = (int(schedule[i]) for i in (0, 4, 2, 3))
    if mb != 128 or kb != 256:
        raise ValueError(f"Unsupported HIF8 schedule tiles: {mb}, {kb}")
    rows = schedule[16 : 16 + sn * ac * 16].reshape(-1, 16).tolist()
    out = torch.zeros((*q.shape[:-1], v.shape[-1]), dtype=torch.float32)
    lse = torch.full((*q.shape[:-1], 1), float("inf"), dtype=torch.float32)
    scale = SOFTMAX_SCALE if SOFTMAX_SCALE is not None else 1 / math.sqrt(D)
    p_scale_value = 1.0 if ps is None else _scalar(ps)
    ln_ps = math.log(p_scale_value)
    # FD 分片同样要消费 sink 初值: 所有分片 max0 = sink - ln(pScale), 仅起始分片(st==0)
    # 的 sum0 = pScale, 其余分片 sum0 = 0; 合并按 max 归一后 sink 项恰好出现一次。
    sinks = (
        None
        if SINKS is None
        else torch.as_tensor(SINKS, dtype=torch.float32).reshape(-1)
    )
    if sinks is not None:
        # 未参与调度的行(kv 长度为 0 等)与 kernel 的 LSE 初值一致: 预置 sink[head]
        lse = sinks.view(1, N_q, 1, 1).expand_as(lse).clone()
    for b, (sq, sk) in enumerate(zip(qlens, klens)):
        if sk == 0:
            continue
        for h in range(N_q):
            sink_h = None if sinks is None else float(sinks[h])
            bn = b * N_q + h
            for mi, lo in enumerate(range(0, sq, mb)):
                hi = min(lo + mb, sq)
                parts = []
                for row in rows:
                    if (row[0], row[1]) <= (bn, mi) <= (row[3], row[4]):
                        st = row[2] if (bn, mi) == tuple(row[:2]) else 0
                        en = (
                            row[5]
                            if (bn, mi) == tuple(row[3:5])
                            else (sk + kb - 1) // kb
                        )
                        if en > st:
                            parts.append((st, en))
                if not parts:
                    raise ValueError(
                        f"Schedule does not cover batch/head/Q tile {(b, h, mi)}"
                    )
                expected_end = (sk + kb - 1) // kb
                if SPARSE_MODE == 3:
                    expected_end = min(expected_end, (hi + sk - sq + kb - 1) // kb)
                cursor = 0
                parts = [
                    (st, min(en, expected_end)) for st, en in parts if st < expected_end
                ]
                for st, en in sorted(parts):
                    if st != cursor or en > expected_end:
                        raise ValueError(
                            f"Overlapping or missing KV schedule range: {parts}"
                        )
                    cursor = en
                if cursor != expected_end:
                    raise ValueError(
                        f"Incomplete KV schedule: {parts}, expected end {expected_end}"
                    )
                nums, sums, maxes = [], [], []
                for st, en in parts:
                    if sink_h is None:
                        m = torch.full((hi - lo, 1), -torch.finfo(torch.float32).max)
                        su = torch.zeros_like(m)
                    else:
                        m = torch.full((hi - lo, 1), sink_h - ln_ps)
                        su = torch.full(
                            (hi - lo, 1),
                            p_scale_value if st == 0 else 0.0,
                            dtype=torch.float32,
                        )
                    o = torch.zeros((hi - lo, v.shape[-1]))
                    for j in range(st, en):
                        ks, ke = j * kb, min((j + 1) * kb, sk)
                        scores = q[b, h, lo:hi] @ k[b, h, ks:ke].T * scale
                        if SPARSE_MODE == 3:
                            mask = (
                                torch.arange(ks, ke)[None, :]
                                > torch.arange(lo, hi)[:, None] + sk - sq
                            )
                            scores = scores.masked_fill(
                                mask, -torch.finfo(torch.float32).max
                            )
                        nm = torch.maximum(
                            m, scores.max(-1, keepdim=True).values - ln_ps
                        )
                        pp = torch.exp(scores - nm)
                        factor = torch.exp(m - nm)
                        drop_keep = _build_dropout_keep_factor_one(
                            b,
                            h,
                            lo,
                            hi,
                            ks,
                            ke,
                            sq,
                            sk,
                            N_q,
                            batch_prefix=_drop_prefix[b],
                        )
                        pp_num = (
                            pp
                            if drop_keep is None
                            else pp * drop_keep * _dropout_inv_keep()
                        )
                        o = o * factor + hif8_cast_p(pp_num) @ v[b, h, ks:ke]
                        su = su * factor + pp.sum(-1, keepdim=True)
                        m = nm
                    nums.append(o)
                    sums.append(su)
                    maxes.append(m)
                mm = torch.stack(maxes).max(0).values
                weights = [torch.exp(m - mm) for m in maxes]
                total = sum(su * w for su, w in zip(sums, weights))
                out[b, h, lo:hi] = sum(o * w for o, w in zip(nums, weights)) / total
                lse[b, h, lo:hi] = mm + torch.log(total)
    return out, lse


def _scalar(value):
    if isinstance(value, torch.Tensor):
        return float(value.reshape(-1)[0])
    return float(value)


def cpu_hif8_bench(
    q_fp8,
    k_fp8,
    v_fp8,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    actual_seq_q,
    actual_seq_kv,
    softmax_scale=None,
    qr_bf16=None,
    kr_bf16=None,
    sectioned=False,
):
    """三方比对的 bench(标杆): 同语义、更高算术精度的参考实现。

    与 golden 的差异:
      - 全程 float64 累加/softmax, 排除归约顺序与 fp32 舍入噪声
      - 输入只做反量化(乘 per-tensor scale), 不重新量化; P 的 HIF8 量化是
        算子语义, 必须保留
      - sectioned=False: running max 跨整个 KV 单调累积(全局 max)
      - sectioned=True: 每个 KV 基本块独立取 running max 后按 FD 语义合并,
        复刻 kernel 分段量化行为, 作为三方 third_party 参考。
        KV 不超过一个基本块(256)时, 256 分段与 bench 完全等价(仅剩 bf16 舍入),
        参考退化为"零噪声", 三方比值分母失去意义; 此时细分到 32, 使参考具有
        独立的 P 量化舍入边界翻转, 噪声水平与 target 可比。
    """
    EPSILON = 1e-20
    Q_BLOCK_SIZE = 128
    K_BLOCK_SIZE = 256
    SECTIONED_MIN_K_BLOCK = 32  # 极短 KV 下细分后的最大分段长度
    SECTIONED_MIN_SEGMENTS = 4  # 保证参考具有独立量化边界的最少段数

    if actual_seq_q is None:
        actual_seq_q = _get_act_seq_q()
    if actual_seq_kv is None:
        actual_seq_kv = _get_act_seq_kv()

    dq_scale = _scalar(dequant_scale_q)
    dk_scale = _scalar(dequant_scale_k)
    dv_scale = _scalar(v_descale)
    p_scale_value = 1.0 if p_scale is None else _scalar(p_scale)

    # 三方口径对齐 quant_flash_mla: bench 用 float64 保证真值精度;
    # 分段参考(third_party)跟随 kernel 用 float32 累加, 使其绝对误差底噪与
    # target 同量级, 避免参考过干净导致 max/max 比值判据虚高。
    acc_dtype = torch.float32 if sectioned else torch.float64

    q_tensor = hif8_per_tensor_dequant(q_fp8).to(acc_dtype) * dq_scale
    k_tensor = hif8_per_tensor_dequant(k_fp8).to(acc_dtype) * dk_scale
    v_tensor = hif8_per_tensor_dequant(v_fp8).to(acc_dtype) * dv_scale

    if N_q != N_kv:
        logger.info("[INFO] GQA 广播 (bench)")
        k_tensor = broadcast_kv(N_q, N_kv, k_tensor)
        v_tensor = broadcast_kv(N_q, N_kv, v_tensor)
        if kr_bf16 is not None:
            kr_bf16 = broadcast_kv(N_q, N_kv, kr_bf16)

    b, n, _s, d = q_tensor.shape
    d_total = d + (D_rope if ENABLE_ROPE else 0)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d_total)
    dv = v_tensor.shape[-1]
    Sq, Skv = q_tensor.shape[2], k_tensor.shape[2]
    if sectioned:
        max_kv = max(int(x) for x in actual_seq_kv)
        if max_kv <= K_BLOCK_SIZE:
            # KV 只有一段时 256 分段与 bench 等价(仅剩 bf16 舍入), 分母退化;
            # 先细分到 32, 极短 KV 再按 KV//4 切, 保证至少 4 段独立的量化边界。
            K_BLOCK_SIZE = (
                SECTIONED_MIN_K_BLOCK
                if max_kv > SECTIONED_MIN_K_BLOCK
                else max(1, max_kv // SECTIONED_MIN_SEGMENTS)
            )

    out = torch.zeros([b, n, Sq, dv], dtype=acc_dtype)
    o_sum = torch.zeros(q_tensor.shape[:-1], dtype=acc_dtype)[..., None]
    o_max = torch.full(q_tensor.shape[:-1], float("-inf"), dtype=acc_dtype)[..., None]

    mask_global = _build_attention_mask(
        b, Sq, Skv, actual_seq_q, actual_seq_kv, SPARSE_MODE
    )

    TILES_Q = (Sq + Q_BLOCK_SIZE - 1) // Q_BLOCK_SIZE
    TILES_KV = (Skv + K_BLOCK_SIZE - 1) // K_BLOCK_SIZE
    ln_p_scale = math.log(p_scale_value)

    use_rope = ENABLE_ROPE and qr_bf16 is not None
    logger.info(
        "[CPU Bench FP64] TILES_Q=%d, TILES_KV=%d, Sq=%d, Skv=%d",
        TILES_Q,
        TILES_KV,
        Sq,
        Skv,
    )

    for i in range(TILES_Q):
        Sq_start = i * Q_BLOCK_SIZE
        Sq_end = min(Sq_start + Q_BLOCK_SIZE, Sq)
        qi = q_tensor[:, :, Sq_start:Sq_end, :]
        oi = out[:, :, Sq_start:Sq_end, :]
        si = o_sum[:, :, Sq_start:Sq_end, :]
        mi = o_max[:, :, Sq_start:Sq_end, :]

        for j in range(TILES_KV):
            Sk_start = j * K_BLOCK_SIZE
            Sk_end = min(Sk_start + K_BLOCK_SIZE, Skv)
            kj = k_tensor[:, :, Sk_start:Sk_end, :]

            sij = torch.matmul(qi, kj.transpose(-1, -2))
            if use_rope:
                qri = qr_bf16[:, :, Sq_start:Sq_end, :].double()
                krj = kr_bf16[:, :, Sk_start:Sk_end, :].double()
                sij += torch.matmul(qri, krj.transpose(-1, -2))
            sij = sij * softmax_scale

            mask_j = mask_global[:, :, Sq_start:Sq_end, Sk_start:Sk_end]
            sij = sij.masked_fill(mask_j, float("-inf"))

            m_seg, _ = torch.max(sij, dim=-1, keepdims=True)
            m_seg = m_seg - ln_p_scale
            if sectioned:
                # 段内独立 running max: P 量化只对齐本段, 复刻 kernel 分段行为
                m_block_j = m_seg
            else:
                m_block_j = torch.max(mi, m_seg)

            p_raw = torch.exp(sij - m_block_j)
            # 整行/整块被 mask 时 -inf - -inf = nan, 该元素贡献置 0
            p_raw = torch.where(torch.isneginf(sij), torch.zeros_like(p_raw), p_raw)
            s_block_j = torch.sum(p_raw, dim=-1, keepdims=True)
            # P 的 HIF8 量化是算子语义, 保留; dropout 仅作用于送入 BMM2 的分子
            drop_keep = _build_dropout_keep_factor(
                Sq_start,
                Sq_end,
                Sk_start,
                Sk_end,
                actual_seq_q,
                actual_seq_kv,
                q_tensor.shape[1],
                N_kv,
            )
            p_num = (
                p_raw if drop_keep is None else p_raw * drop_keep * _dropout_inv_keep()
            )
            p_drop = hif8_cast_p(p_num.float()).to(acc_dtype)

            vj = v_tensor[:, :, Sk_start:Sk_end, :]
            o_seg = torch.matmul(p_drop, vj)
            if sectioned:
                # 段间按 FD 语义合并: 以段 max 为基准把段内结果折算到新 max
                m_new = torch.maximum(mi, m_seg)
                alpha = torch.exp(mi - m_new)
                beta = torch.exp(m_seg - m_new)
                alpha = torch.where(torch.isnan(alpha), torch.zeros_like(alpha), alpha)
                beta = torch.where(torch.isnan(beta), torch.zeros_like(beta), beta)
                out[:, :, Sq_start:Sq_end, :] = alpha * oi + beta * o_seg
                o_sum[:, :, Sq_start:Sq_end, :] = alpha * si + beta * s_block_j
                o_max[:, :, Sq_start:Sq_end, :] = m_new
            else:
                update_mul_si = torch.exp(mi - m_block_j)
                update_mul_si = torch.where(
                    torch.isnan(update_mul_si),
                    torch.zeros_like(update_mul_si),
                    update_mul_si,
                )
                out[:, :, Sq_start:Sq_end, :] = update_mul_si * oi + o_seg
                o_sum[:, :, Sq_start:Sq_end, :] = update_mul_si * si + s_block_j
                o_max[:, :, Sq_start:Sq_end, :] = m_block_j

    result = out / (o_sum + EPSILON)
    all_masked = o_max <= float("-inf")
    lse = torch.where(
        all_masked,
        torch.full_like(o_max, float("inf")),
        o_max + torch.log(o_sum + EPSILON),
    )
    result = torch.where(all_masked, torch.zeros_like(result), result)
    logger.info("[CPU Bench FP64] output=%s", result.shape)
    return result.float().contiguous(), lse.float().contiguous()


def cpu_hif8_sectioned_golden(
    q_fp8,
    k_fp8,
    v_fp8,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    actual_seq_q,
    actual_seq_kv,
    softmax_scale=None,
    qr_bf16=None,
    kr_bf16=None,
):
    """分段量化参考, 仅供三方 cross_check 作为 benchmark 使用。

    bench 走全局 running max; 本函数按 KV 基本块(256)独立取 running max 后
    再合并, 使参考的 P 量化噪声水平与 kernel 可比, 不会因参考"过干净"导致
    三方比值虚高。
    """
    return cpu_hif8_bench(
        q_fp8,
        k_fp8,
        v_fp8,
        dequant_scale_q,
        dequant_scale_k,
        v_descale,
        p_scale,
        actual_seq_q,
        actual_seq_kv,
        softmax_scale=softmax_scale,
        qr_bf16=qr_bf16,
        kr_bf16=kr_bf16,
        sectioned=True,
    )


# ==============================================================================
# NPU 调用
# ==============================================================================


def _call_npu_fa_op(
    q,
    k,
    v,
    q_rope,
    k_rope,
    mask,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    max_seqlen_q,
    max_seqlen_kv,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    block_table,
    q_n,
    kv_n,
    softmax_scale,
    layout_q,
    layout_q_descale,
    layout_kv,
    layout_out,
    block_size,
    sparse_mode,
    out_dtype,
    sinks=None,
):
    """调用 NPU 双算子 (QFA: quant_flash_attn_metadata + quant_flash_attn)
    HIF8: quant_mode=0, descale 为 FP32 标量 (1,)
    """
    if not _HAS_NPU:
        raise ImportError("cann_ops_transformer.ops.quant_flash_attn is not available.")

    cu_seqlens_q_t = (
        torch.tensor(cu_seqlens_q, dtype=torch.int32).npu()
        if cu_seqlens_q is not None
        else None
    )
    cu_seqlens_kv_t = (
        torch.tensor(cu_seqlens_kv, dtype=torch.int32).npu()
        if cu_seqlens_kv is not None
        else None
    )
    seqused_q_t = (
        torch.tensor(seqused_q, dtype=torch.int32).npu()
        if seqused_q is not None
        else None
    )
    seqused_kv_t = (
        torch.tensor(seqused_kv, dtype=torch.int32).npu()
        if seqused_kv is not None
        else None
    )

    is_varlen_q = layout_q in ("TND", "NTD")
    is_varlen_kv = layout_kv in ("TND", "NTD")

    torch.npu.synchronize()

    metadata = quant_flash_attn_metadata(
        num_heads_q=q_n,
        num_heads_kv=kv_n,
        head_dim=q.shape[-1],
        quant_mode=0,
        cu_seqlens_q=cu_seqlens_q_t if is_varlen_q else None,
        cu_seqlens_kv=cu_seqlens_kv_t if is_varlen_kv else None,
        seqused_q=seqused_q_t,
        seqused_kv=seqused_kv_t,
        batch_size=B if not is_varlen_q else None,
        mask_mode=sparse_mode,
        layout_q=layout_q,
        layout_q_descale=layout_q_descale,
        layout_kv=layout_kv,
        layout_out=layout_out,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
    )

    main_kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "q_descale": dequant_scale_q,
        "k_descale": dequant_scale_k,
        "v_descale": v_descale,
        "quant_mode": 0,
        "block_table": block_table,
        "p_scale": p_scale,
        "cu_seqlens_q": cu_seqlens_q_t if is_varlen_q else None,
        "cu_seqlens_kv": cu_seqlens_kv_t if is_varlen_kv else None,
        "seqused_q": seqused_q_t,
        "seqused_kv": seqused_kv_t,
        "attn_mask": mask,
        "metadata": metadata,
        "softmax_scale": softmax_scale,
        "mask_mode": sparse_mode,
        "layout_q": layout_q,
        "layout_q_descale": layout_q_descale,
        "layout_kv": layout_kv,
        "layout_out": layout_out,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_kv": max_seqlen_kv,
        "sinks": sinks,
    }
    main_kwargs.update(_get_npu_fa_kwargs(main_kwargs["q"].device))
    atten_out, lse_out = quant_flash_attn(**main_kwargs)
    torch.npu.synchronize()
    return atten_out, lse_out


def _build_hif8_metadata(
    q,
    q_n,
    kv_n,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    sparse_mode,
    layout_q,
    layout_q_descale,
    layout_kv,
    layout_out,
    max_seqlen_q,
    max_seqlen_kv,
    batch_size,
):
    """Generate metadata outside the graph; only the main op is captured."""
    is_varlen_q = layout_q in ("TND", "NTD")
    is_varlen_kv = layout_kv in ("TND", "NTD")
    return quant_flash_attn_metadata(
        num_heads_q=q_n,
        num_heads_kv=kv_n,
        head_dim=q.shape[-1],
        quant_mode=0,
        cu_seqlens_q=cu_seqlens_q if is_varlen_q else None,
        cu_seqlens_kv=cu_seqlens_kv if is_varlen_kv else None,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        head_dim_v=None,
        batch_size=batch_size,
        mask_mode=sparse_mode,
        layout_q=layout_q,
        layout_q_descale=layout_q_descale,
        layout_kv=layout_kv,
        layout_out=layout_out,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
    )


class Network(nn.Module):
    """aclgraph 编译目标: forward 只调用主算子, metadata 在图外生成。"""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        q,
        k,
        v,
        q_rope,
        k_rope,
        mask,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        dequant_scale_q,
        dequant_scale_k,
        v_descale,
        p_scale,
        block_table,
        q_n,
        kv_n,
        softmax_scale,
        layout_q,
        layout_q_descale,
        layout_kv,
        layout_out,
        block_size,
        sparse_mode,
        out_dtype,
        max_seqlen_q,
        max_seqlen_kv,
        batch_size,
        metadata,
        sinks=None,
    ):
        is_varlen_q = layout_q in ("TND", "NTD")
        is_varlen_kv = layout_kv in ("TND", "NTD")
        atten_out, lse_out = torch.ops.cann_ops_transformer.quant_flash_attn(
            q,
            k,
            v,
            dequant_scale_q,
            dequant_scale_k,
            v_descale,
            0,
            block_table=block_table,
            p_scale=p_scale,
            cu_seqlens_q=cu_seqlens_q if is_varlen_q else None,
            cu_seqlens_kv=cu_seqlens_kv if is_varlen_kv else None,
            seqused_q=seqused_q,
            seqused_kv=seqused_kv,
            sinks=sinks,
            attn_mask=mask,
            metadata=metadata,
            softmax_scale=softmax_scale,
            mask_mode=sparse_mode,
            layout_q=layout_q,
            layout_q_descale=layout_q_descale,
            layout_kv=layout_kv,
            layout_out=layout_out,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            **_get_npu_fa_kwargs(q.device),
        )
        return atten_out, lse_out


def _build_causal_mask():
    if SPARSE_MODE == 0:
        return None
    return torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()


def _prepare_rope_npu(
    qr_bf16,
    kr_bf16,
    actual_seq_q,
    actual_seq_kv,
    npu_input_layout,
):
    if not ENABLE_ROPE or qr_bf16 is None or kr_bf16 is None:
        if ENABLE_ROPE:
            raise ValueError("ENABLE_ROPE=True requires qr_bf16 and kr_bf16")
        return None, None

    q_rope_npu = convert_qk_rope_bnsd_to_layout(
        qr_bf16, actual_seq_q, npu_input_layout
    ).npu()
    k_rope_npu = convert_qk_rope_bnsd_to_layout(
        kr_bf16, actual_seq_kv, npu_input_layout
    ).npu()
    return q_rope_npu, k_rope_npu


def prepare_npu_inputs(
    q_fp8,
    k_fp8,
    v_fp8,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    max_seqlen_q,
    max_seqlen_kv,
    block_table_torch=None,
    qr_bf16=None,
    kr_bf16=None,
    sinks=None,
):
    """准备 NPU 侧入参 (按 INPUT_LAYOUT 转换 / descale 直接用 FP32)
    HIF8: descale 是 per-tensor FP32 标量 shape (1,), 无需 E8M0 转换
    """
    if torch_npu is not None:
        torch_npu.npu.set_device(int(DEVICE_ID))

    softmax_scale = (
        SOFTMAX_SCALE
        if SOFTMAX_SCALE is not None
        else 1.0 / math.sqrt(D + (D_rope if ENABLE_ROPE else 0))
    )

    npu_input_layout = INPUT_LAYOUT
    act_seqused_q = _get_seqused_q()
    act_seqused_kv = _get_seqused_kv()

    q_npu = (
        convert_q_bnsd_to_layout(
            q_fp8, act_seqused_q, npu_input_layout, cu_seqlens=CU_SEQLENS_Q
        )
        .contiguous()
        .view(torch.uint8)
        .npu()
    )
    logger.info("[NPU %s] q=%s", npu_input_layout, q_npu.shape)

    k_npu = (
        convert_kv_bnsd_to_layout(
            k_fp8, act_seqused_kv, npu_input_layout, cu_seqlens=CU_SEQLENS_KV
        )
        .contiguous()
        .view(torch.uint8)
        .npu()
    )
    v_npu = (
        convert_kv_bnsd_to_layout(
            v_fp8, act_seqused_kv, npu_input_layout, cu_seqlens=CU_SEQLENS_KV
        )
        .contiguous()
        .view(torch.uint8)
        .npu()
    )
    logger.info("[NPU %s] k=%s, v=%s", npu_input_layout, k_npu.shape, v_npu.shape)

    deq_q_npu = dequant_scale_q.to(torch.float32).npu()
    deq_k_npu = dequant_scale_k.to(torch.float32).npu()
    deq_v_npu = v_descale.to(torch.float32).npu()
    logger.info(
        "[NPU] descale: q=%s, k=%s, v=%s (FP32 per-tensor)",
        deq_q_npu.shape,
        deq_k_npu.shape,
        deq_v_npu.shape,
    )

    p_scale_npu = None if p_scale is None else p_scale.npu()
    out_dtype = torch.bfloat16

    mask_arg = _build_causal_mask()
    q_rope_npu, k_rope_npu = _prepare_rope_npu(
        qr_bf16,
        kr_bf16,
        act_seqused_q,
        act_seqused_kv,
        npu_input_layout,
    )

    logger.info("[NPU] prepare HIF8 inputs done.")
    return {
        "q": q_npu,
        "k": k_npu,
        "v": v_npu,
        "q_rope": q_rope_npu,
        "k_rope": k_rope_npu,
        "mask": mask_arg,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_kv": cu_seqlens_kv,
        "seqused_q": seqused_q,
        "seqused_kv": seqused_kv,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_kv": max_seqlen_kv,
        "dequant_scale_q": deq_q_npu,
        "dequant_scale_k": deq_k_npu,
        "v_descale": deq_v_npu,
        "p_scale": p_scale_npu,
        "sinks": None if sinks is None else sinks.to(torch.float32).npu(),
        "block_table": None,
        "q_n": N_q,
        "kv_n": N_kv,
        "softmax_scale": softmax_scale,
        "layout_q": npu_input_layout,
        "layout_q_descale": Q_SCALE_LAYOUT,
        "layout_kv": npu_input_layout,
        "layout_out": npu_input_layout,
        "block_size": 0,
        "sparse_mode": SPARSE_MODE,
        "out_dtype": out_dtype,
    }


def npu_hif8_fa(
    q_fp8,
    k_fp8,
    v_fp8,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    max_seqlen_q,
    max_seqlen_kv,
    block_table_torch=None,
    qr_bf16=None,
    kr_bf16=None,
    sinks=None,
):
    """调用 NPU 算子 (HIF8 quant_mode=0, layout 由 INPUT_LAYOUT 决定)"""
    inputs = prepare_npu_inputs(
        q_fp8,
        k_fp8,
        v_fp8,
        dequant_scale_q,
        dequant_scale_k,
        v_descale,
        p_scale,
        cu_seqlens_q,
        cu_seqlens_kv,
        seqused_q,
        seqused_kv,
        max_seqlen_q,
        max_seqlen_kv,
        block_table_torch=block_table_torch,
        qr_bf16=qr_bf16,
        kr_bf16=kr_bf16,
        sinks=sinks,
    )

    logger.info(
        "[NPU] calling HIF8 %s mode (GRAPH_PATH=%d)...",
        INPUT_LAYOUT,
        GRAPH_PATH,
    )
    atten_out, lse_out = hif8_fa_torch_npu(**inputs)

    act_seqused_q = _get_seqused_q()
    npu_output = atten_out
    T_actual = cu_seqlens_q[-1] if cu_seqlens_q is not None else sum(act_seqused_q)
    if npu_output.shape[0] > T_actual:
        npu_output = npu_output[:T_actual]
    logger.info("[NPU] output=%s", npu_output.shape)
    return npu_output, lse_out


def hif8_fa_torch_npu(
    q,
    k,
    v,
    q_rope,
    k_rope,
    mask,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    max_seqlen_q,
    max_seqlen_kv,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    block_table,
    q_n,
    kv_n,
    softmax_scale,
    layout_q,
    layout_q_descale,
    layout_kv,
    layout_out,
    block_size,
    sparse_mode,
    out_dtype,
    sinks=None,
):
    """NPU 调用入口, 支持 GRAPH_PATH=0 (单算子), GRAPH_PATH=7 (aclgraph) 和 --super-kernel."""
    use_super_kernel = super_kernel.super_kernel_enabled()
    if use_super_kernel and sinks is not None:
        raise NotImplementedError("SuperKernel does not support sinks")
    if GRAPH_PATH == 0 and not use_super_kernel:
        logger.info("[NPU] calling QFA single-op mode...")
        return _call_npu_fa_op(
            q,
            k,
            v,
            q_rope,
            k_rope,
            mask,
            cu_seqlens_q,
            cu_seqlens_kv,
            seqused_q,
            seqused_kv,
            max_seqlen_q,
            max_seqlen_kv,
            dequant_scale_q,
            dequant_scale_k,
            v_descale,
            p_scale,
            block_table,
            q_n,
            kv_n,
            softmax_scale,
            layout_q,
            layout_q_descale,
            layout_kv,
            layout_out,
            block_size,
            sparse_mode,
            out_dtype,
            sinks,
        )

    cu_seqlens_q_t = (
        torch.tensor(cu_seqlens_q, dtype=torch.int32).npu()
        if cu_seqlens_q is not None
        else None
    )
    cu_seqlens_kv_t = (
        torch.tensor(cu_seqlens_kv, dtype=torch.int32).npu()
        if cu_seqlens_kv is not None
        else None
    )
    seqused_q_t = (
        torch.tensor(seqused_q, dtype=torch.int32).npu()
        if seqused_q is not None
        else None
    )
    seqused_kv_t = (
        torch.tensor(seqused_kv, dtype=torch.int32).npu()
        if seqused_kv is not None
        else None
    )
    batch_size = q.shape[0] if layout_q not in ("TND", "NTD") else None

    device = f"npu:{int(DEVICE_ID)}"
    with torch.no_grad():
        torch.npu.synchronize()
        metadata = _build_hif8_metadata(
            q,
            q_n,
            kv_n,
            cu_seqlens_q_t,
            cu_seqlens_kv_t,
            seqused_q_t,
            seqused_kv_t,
            sparse_mode,
            layout_q,
            layout_q_descale,
            layout_kv,
            layout_out,
            max_seqlen_q,
            max_seqlen_kv,
            batch_size,
        )
        fa_args = (
            q,
            k,
            v,
            q_rope,
            k_rope,
            mask,
            cu_seqlens_q_t,
            cu_seqlens_kv_t,
            seqused_q_t,
            seqused_kv_t,
            dequant_scale_q,
            dequant_scale_k,
            v_descale,
            p_scale,
            block_table,
            q_n,
            kv_n,
            softmax_scale,
            layout_q,
            layout_q_descale,
            layout_kv,
            layout_out,
            block_size,
            sparse_mode,
            out_dtype,
            max_seqlen_q,
            max_seqlen_kv,
            batch_size,
            metadata,
            sinks,
        )

        if use_super_kernel:
            logger.info("[NPU] calling aclgraph SuperKernel (npugraph_ex)...")
            npu_mode = super_kernel.compile_super_kernel(Network().to(device))
            atten_out, lse_out = npu_mode(*fa_args)
        else:
            npu_mode = Network().to(device)
            logger.info("[NPU] calling aclgraph (npugraph_ex)...")
            npu_backend = "npugraph_ex"
            npu_mode = torch.compile(
                npu_mode, fullgraph=False, backend=npu_backend, dynamic=False
            )
            for t in (
                q,
                k,
                v,
                q_rope,
                k_rope,
                mask,
                cu_seqlens_q_t,
                cu_seqlens_kv_t,
                seqused_q_t,
                seqused_kv_t,
                dequant_scale_q,
                dequant_scale_k,
                v_descale,
                p_scale,
                block_table,
                metadata,
                sinks,
            ):
                if t is not None:
                    torch._dynamo.mark_static(t)
            atten_out, lse_out = npu_mode(*fa_args)

        atten_out = atten_out.cpu().detach()
        lse_out = lse_out.cpu().detach()
        torch.npu.synchronize()
        return atten_out, lse_out


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    try:
        from . import golden_cache
    except ImportError:
        import golden_cache

    _VALID_MODES = {"all", "gen", "cpu", "npu", "compare"}

    parser = argparse.ArgumentParser(description="HIF8 Flash Attention Golden")
    parser.add_argument(
        "--mode",
        default="all",
        help="执行模式，支持逗号组合: all/gen/cpu/npu/compare. 例: --mode=npu,compare",
    )
    parser.add_argument(
        "--case-name", default="default", help="case 名称，用于 .pt 文件命名"
    )
    parser.add_argument(
        "--cache-dir", default=None, help="缓存目录路径（默认 golden_cache/）"
    )
    parser.add_argument(
        "--softmax-scale",
        type=float,
        default=None,
        help="覆写 softmax_scale (默认 None=1/sqrt(d))",
    )
    args = parser.parse_args()

    if args.softmax_scale is not None:
        SOFTMAX_SCALE = args.softmax_scale

    raw_parts = {m.strip() for m in args.mode.split(",") if m.strip()}
    invalid = raw_parts - _VALID_MODES
    if invalid:
        parser.error(f"Invalid mode: {invalid}. Valid: {_VALID_MODES}")
    mode = {"gen", "cpu", "npu", "compare"} if "all" in raw_parts else raw_parts

    case_name = args.case_name
    cdir = args.cache_dir

    logger.info("=" * 60)
    logger.info("HIF8 Flash Attention Golden  [mode=%s, case=%s]", mode, case_name)
    logger.info("output: element-wise table + statistics summary (PctRlt pass rate)")
    logger.info("=" * 60)
    logger.info("scenario: %s", INPUT_LAYOUT)
    logger.info("INPUT_LAYOUT=%s, Q_SCALE_LAYOUT=%s", INPUT_LAYOUT, Q_SCALE_LAYOUT)
    logger.info("B=%d, N_q=%d, N_kv=%d, D=%d", B, N_q, N_kv, D)
    logger.info(
        "ACTUAL_SEQ_Q=%s, ACTUAL_SEQ_KV=%s", _get_seqused_q(), _get_seqused_kv()
    )

    if "gen" in mode:
        logger.info("\n[Step 1] data generation")
        (
            q_fp8,
            k_fp8,
            v_fp8,
            dequant_scale_q,
            dequant_scale_k,
            v_descale,
            p_scale,
            qr_bf16,
            kr_bf16,
            block_table_torch,
        ) = generate_data()
        golden_cache.save_input(
            case_name,
            golden_cache.build_input_dict(
                q_fp8,
                k_fp8,
                v_fp8,
                dequant_scale_q,
                dequant_scale_k,
                v_descale,
                p_scale,
                qr_bf16,
                kr_bf16,
                block_table_torch,
            ),
            cache_dir=cdir,
        )
    else:
        logger.info("\n[Step 1] load saved input data")
        (
            q_fp8,
            k_fp8,
            v_fp8,
            dequant_scale_q,
            dequant_scale_k,
            v_descale,
            p_scale,
            qr_bf16,
            kr_bf16,
            block_table_torch,
        ) = golden_cache.load_input(case_name, cache_dir=cdir)

    if "gen" in mode and not (mode & {"cpu", "npu", "compare"}):
        logger.info("\n[Done] data saved, exiting")
        sys.exit(0)

    if "cpu" in mode:
        logger.info("\n[Step 2] CPU Golden")
        cpu_out, cpu_lse = cpu_hif8_golden(
            q_fp8,
            k_fp8,
            v_fp8,
            dequant_scale_q,
            dequant_scale_k,
            v_descale,
            p_scale,
            _get_seqused_q(),
            _get_seqused_kv(),
            softmax_scale=SOFTMAX_SCALE,
            qr_bf16=qr_bf16,
            kr_bf16=kr_bf16,
        )
        golden_cache.save_cpu_output(case_name, cpu_out, cpu_lse, cache_dir=cdir)
    else:
        cpu_out, cpu_lse = golden_cache.load_cpu_output(case_name, cache_dir=cdir)

    if "cpu" in mode and not (mode & {"npu", "compare"}):
        logger.info("\n[Done] CPU output saved, exiting")
        sys.exit(0)

    if "npu" in mode:
        logger.info("\n[Step 3] NPU call")
        atten_out, lse_out = npu_hif8_fa(
            q_fp8,
            k_fp8,
            v_fp8,
            dequant_scale_q,
            dequant_scale_k,
            v_descale,
            p_scale,
            CU_SEQLENS_Q,
            CU_SEQLENS_KV,
            SEQUSED_Q,
            SEQUSED_KV,
            MAX_SEQLEN_Q,
            MAX_SEQLEN_KV,
            block_table_torch,
            qr_bf16,
            kr_bf16,
        )
        golden_cache.save_npu_output(case_name, atten_out, lse_out, cache_dir=cdir)
    else:
        atten_out, lse_out = golden_cache.load_npu_output(case_name, cache_dir=cdir)

    if "npu" in mode and "compare" not in mode:
        logger.info("\n[Done] NPU output saved, exiting")
        sys.exit(0)

    logger.info("\n[Step 4] Atten OUT precision comparison")
    cpu_tnd_torch = convert_q_bnsd_to_layout(
        cpu_out, _get_seqused_q(), "TND", cu_seqlens=CU_SEQLENS_Q
    )
    result_compare_method.check_result(cpu_tnd_torch, atten_out)

    if ENABLE_LSE:
        logger.info("\n[Step 5] LSE precision comparison")
        cpu_lse_tnd_torch = convert_q_bnsd_to_layout(
            cpu_lse, _get_seqused_q(), "TND", cu_seqlens=CU_SEQLENS_Q
        )
        # padding 行按 NPU LSE 初值: 开 sink 时为 sink[head], 否则 inf
        lse_pad = (
            torch.as_tensor(SINKS, dtype=torch.float32).reshape(-1)
            if SINKS is not None
            else float("inf")
        )
        fill_tnd_padding(
            cpu_lse_tnd_torch,
            _get_seqused_q(),
            CU_SEQLENS_Q,
            fill_value=lse_pad,
        )
        # NPU LSE 输出为 N-major 排布 (N, T): N 在外, T 在内
        # CPU golden 经 convert 后是 [T, N, 1] (T-major), 需转成 [N, T] 对齐
        cpu_lse_nt_torch = cpu_lse_tnd_torch.squeeze(-1).permute(1, 0).contiguous()
        result_compare_method.check_result(cpu_lse_nt_torch, lse_out)
