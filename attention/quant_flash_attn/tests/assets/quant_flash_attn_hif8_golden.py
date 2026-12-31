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

功能：生成 BNSD 数据 → per-tensor 量化 → CPU golden 计算 → TND layout 转换 → 精度对比
HIF8: Q/K/V 各只有一个 per-tensor FP32 scale (shape=(1,))
      descale 直接为 FP32 标量，无需 E8M0 转换
      仅支持 TND layout，不支持 PA
      输出固定 BF16
"""

import logging
import math
import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger(__name__)

try:
    # 优先custom单算子包(18输入schema含v_tail三件套);
    # builtin整包的15输入schema先注册会导致custom注册被拒, 故不可先import builtin.ops
    # (与 pytest 侧 common/quant_flash_attn_golden.py 同款fallback链)
    from cann_ops_transformer_custom.ops.attention.quant_flash_attn import (
        quant_flash_attn,
        quant_flash_attn_metadata,
    )

    _HAS_NPU = True
except ImportError:
    try:
        from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

        _HAS_NPU = True
    except (ImportError, RuntimeError) as e:
        quant_flash_attn = None
        quant_flash_attn_metadata = None
        logging.warning("Failed to import quant_flash_attn (custom / builtin): %s", e)
        _HAS_NPU = False

try:
    from . import generate_hifloat8_data as hif8_codec
except ImportError:
    import generate_hifloat8_data as hif8_codec

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
logger = logging.getLogger(__name__)


# ==============================================================================
# HIF8 per-tensor 量化
# scale = max_abs / HIF8_MAX, 每个张量一个标量
# 量化: fp32 → trans_float_tensor_to_hifuint8 → uint8 (HIF8 编码)
# 反量化: uint8 → trans_hifuint8_tensor_to_float → fp32, 再乘 scale
# ==============================================================================
HIF8_MAX = 32768.0
ENABLE_ROPE = False
FP8_DTYPE = torch.float8_e4m3fn
HIF8_DTYPE = torch.uint8
# attention sink (可学习): [N_q] float/None; None=不启用(原路径)
# 语义与 pytest 侧已验收实现一致: 前置注入 max0 = sink - ln(pScale), sum0 = pScale
SINKS = None

# Dropout (Inverted Dropout): dropout_p 为丢弃概率, 0 时关闭。
# seed/offset 为可选 uint64 张量; 缺省按 0 处理, 与算子侧 nullptr 语义一致。
DROPOUT_P = 0.0
SEED = 0
OFFSET = 0


def get_hif8_per_tensor_quant_scale(tensor, hif8_max=HIF8_MAX):
    # 空 KV（KVS=0 的边界用例）没有元素，max() 会报错；返回 1.0 占位
    if tensor.numel() == 0:
        return torch.tensor([1.0], dtype=torch.float32)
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


def _as_fp32_scale(value):
    """per-tensor descale/p_scale → 1 元素 float32 tensor。

    TTK cross_check 的 Promote 会把 float32 输入槽抬成 float64；逐元素运算
    可自动提升，但 matmul 要求两侧 dtype 一致（P 量化输出恒为 fp32），
    必须在进入 golden 前归一，保持与两方路径相同的计算域。
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to(torch.float32).reshape(-1)[:1]
    return torch.tensor([float(value)], dtype=torch.float32)


# ==============================================================================
# Philox4x32-7 Dropout 参考实现
#   - 一个 Counter 生成 4 个 uint32, 拆成 16 个随机 uint8
#   - threshold = floor(255 * keep_prob), u <= threshold 时保留
#   - 逻辑坐标: (b, nq, s1, s2) -> position -> counter/byte, 与 tile/核调度无关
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
    # The operator accepts a float32 keep probability; round on the host the same
    # way so probabilities near a byte-cutoff boundary do not select adjacent bins.
    import numpy as np

    return np.float32(1.0) - np.float32(DROPOUT_P)


def _dropout_enabled():
    return float(DROPOUT_P) > 0.0


def _dropout_threshold():
    import numpy as np

    # Match host tiling: uint32(float32(255.0f) * float32(1.0f - float32(p))).
    return int(np.float32(_U8_MAX) * np.float32(_keep_prob()))


def _dropout_inv_keep():
    import numpy as np

    return float(np.float32(1.0) / np.float32(_keep_prob()))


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

    逻辑随机空间的坐标直接映射到 uint64 counter。counter 加法采用与设备一致的
    uint64 模运算，避免超大 offset 在 int64 字节位置上溢出。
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
    """TND padding 行填充; fill_value 可为 per-head tensor (sink 场景填 sink[head])。"""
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
    EPSILON = 1e-20
    Q_BLOCK_SIZE = 128
    K_BLOCK_SIZE = 256
    V_BLOCK_SIZE = 256

    # Promote(cross_check) 会把 float32 scale 槽抬成 float64，而 P 量化输出
    # 恒为 fp32，matmul 混 dtype 会直接报错；统一回 fp32 计算域。
    dequant_scale_q = _as_fp32_scale(dequant_scale_q)
    dequant_scale_k = _as_fp32_scale(dequant_scale_k)
    v_descale = _as_fp32_scale(v_descale)

    q_tensor = hif8_per_tensor_dequant(q_fp8)
    k_tensor = hif8_per_tensor_dequant(k_fp8)
    v_tensor = hif8_per_tensor_dequant(v_fp8)
    N_q, N_kv = q_tensor.shape[1], k_tensor.shape[1]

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


def cpu_hif8_scheduled_golden(
    q_fp8,
    k_fp8,
    v_fp8,
    dequant_scale_q,
    dequant_scale_k,
    v_descale,
    p_scale,
    actual_seq_q,
    actual_seq_kv,
    schedule,
    softmax_scale=None,
    sparse_mode=0,
):
    """按 AICPU FA 调度分片复算 HIF8 golden（FD 感知）。

    HIF8 的 P 量化是非线性的：FD 把 KV 切成多段后，每段 online max 从 -inf
    重新起算，`hif8_cast_p(exp(S - m))` 的舍入结果随之变化，串行 golden 的
    max 是全局单调递增的，两者必然对不上。这里直接用设备侧 metadata 的
    FA 任务范围（section x core 的 [bn, m] x [s2_block] 区间）逐段累加，
    再按 exp(m - m_max) 加权合并，与 kernel 的 FD 归约口径一致。

    schedule 为 metadata 展平后的 int32/int64 序列，头部常量见
    quant_flash_attn_metadata.h 的 HEAD_*_INDEX / FA_*_INDEX。
    """
    sched = (
        schedule.detach().cpu().reshape(-1).to(torch.int64)
        if torch.is_tensor(schedule)
        else torch.as_tensor(schedule, dtype=torch.int64)
    )
    if sched.numel() < 16 or not int(sched[1]):
        return None

    q8 = q_fp8.detach().cpu() if torch.is_tensor(q_fp8) else torch.as_tensor(q_fp8)
    k8 = k_fp8.detach().cpu() if torch.is_tensor(k_fp8) else torch.as_tensor(k_fp8)
    v8 = v_fp8.detach().cpu() if torch.is_tensor(v_fp8) else torch.as_tensor(v_fp8)
    dq = _as_fp32_scale(dequant_scale_q)
    dk = _as_fp32_scale(dequant_scale_k)
    dv = _as_fp32_scale(v_descale)

    q = hif8_per_tensor_dequant(q8) * dq
    k = hif8_per_tensor_dequant(k8) * dk
    v = hif8_per_tensor_dequant(v8) * dv

    num_heads_q, num_heads_kv = int(q.shape[1]), int(k.shape[1])
    if num_heads_q != num_heads_kv:
        k = broadcast_kv(num_heads_q, num_heads_kv, k)
        v = broadcast_kv(num_heads_q, num_heads_kv, v)

    d = int(q.shape[-1])
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(d)
    ps_val = float(torch.as_tensor(p_scale).reshape(-1)[0])
    ln_ps = math.log(ps_val)
    sinks = (
        None
        if SINKS is None
        else torch.as_tensor(SINKS, dtype=torch.float32).reshape(-1)
    )

    sn, ac, mb, kb = (int(sched[i]) for i in (0, 4, 2, 3))
    if mb <= 0 or kb <= 0:
        raise ValueError(f"Invalid HIF8 schedule tiles: mBase={mb}, s2Base={kb}")
    rows = sched[16 : 16 + sn * ac * 16].reshape(-1, 16).tolist()

    qlens, klens = list(actual_seq_q), list(actual_seq_kv)
    out = torch.zeros((*q.shape[:-1], v.shape[-1]), dtype=torch.float32)
    lse = torch.full((*q.shape[:-1], 1), float("inf"), dtype=torch.float32)
    if sinks is not None:
        # 未参与调度的行(kv 长度为 0 等)与 kernel 的 LSE 初值一致: 预置 sink[head]
        lse = sinks.view(1, num_heads_q, 1, 1).expand_as(lse).clone()
    fmin = -torch.finfo(torch.float32).max

    for b, (sq, sk) in enumerate(zip(qlens, klens)):
        if sq <= 0 or sk <= 0:
            continue
        for h in range(num_heads_q):
            # attention sink: 每个 head 独立注入 max0 = sink - ln(pScale),
            # sum0 = pScale(仅首段); GQA 下 sink 按 Q head 索引取值。
            sink_h = None if sinks is None else float(sinks[h])
            bn = b * num_heads_q + h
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
                if sparse_mode == 3:
                    expected_end = min(expected_end, (hi + sk - sq + kb - 1) // kb)
                parts = [
                    (st, min(en, expected_end)) for st, en in parts if st < expected_end
                ]
                cursor = 0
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
                        m = torch.full((hi - lo, 1), fmin)
                        su = torch.zeros_like(m)
                    else:
                        m = torch.full((hi - lo, 1), sink_h - ln_ps)
                        su = torch.full(
                            (hi - lo, 1),
                            ps_val if st == 0 else 0.0,
                            dtype=torch.float32,
                        )
                    o = torch.zeros((hi - lo, v.shape[-1]))
                    for j in range(st, en):
                        ks, ke = j * kb, min((j + 1) * kb, sk)
                        scores = q[b, h, lo:hi] @ k[b, h, ks:ke].T * scale
                        if sparse_mode == 3:
                            mask = (
                                torch.arange(ks, ke)[None, :]
                                > torch.arange(lo, hi)[:, None] + sk - sq
                            )
                            scores = scores.masked_fill(mask, fmin)
                        nm = torch.maximum(
                            m, scores.max(-1, keepdim=True).values - ln_ps
                        )
                        pp = torch.exp(scores - nm)
                        factor = torch.exp(m - nm)
                        o = o * factor + hif8_cast_p(pp) @ v[b, h, ks:ke]
                        su = su * factor + pp.sum(-1, keepdim=True)
                        m = nm
                    nums.append(o)
                    sums.append(su)
                    maxes.append(m)
                mm = torch.stack(maxes).max(0).values
                weights = [torch.exp(m - mm) for m in maxes]
                total = sum(su * w for su, w in zip(sums, weights))
                all_masked = mm <= fmin
                out[b, h, lo:hi] = torch.where(
                    all_masked,
                    torch.zeros_like(out[b, h, lo:hi]),
                    sum(o * w for o, w in zip(nums, weights)) / (total + 1e-20),
                )
                lse[b, h, lo:hi] = torch.where(
                    all_masked,
                    torch.full_like(mm, float("inf")),
                    mm + torch.log(total + 1e-20),
                )
    return out, lse


# ==============================================================================
# 三方比对支撑 (cross_check): fp64 bench
# 仅 --compare cross_check 时由 impl/golden.py 调用, 两方回归路径不受影响。
# HIF8 为 per-tensor 量化且 golden 无分核分段语义, 因此不额外提供分段参考
# (compare 侧 third_party 缺省回退 golden)。
# ==============================================================================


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
    sectioned=False,
):
    """三方比对的 bench(标杆): 同语义、更高算术精度的参考实现。

    与 golden 的差异:
      - bench(sectioned=False) 全程 float64 累加/softmax, 排除归约顺序与 fp32
        舍入噪声; 分段参考(sectioned=True)用 float32 累加, 与 kernel 同量级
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

    dq_scale = _scalar(dequant_scale_q)
    dk_scale = _scalar(dequant_scale_k)
    dv_scale = _scalar(v_descale)
    p_scale_value = _scalar(p_scale)

    # 三方口径对齐 quant_flash_mla: bench 用 float64 保证真值精度;
    # 分段参考(third_party)跟随 kernel 用 float32 累加, 使其绝对误差底噪与
    # target 同量级, 避免参考过干净导致 max/max 比值判据虚高。
    acc_dtype = torch.float32 if sectioned else torch.float64

    q_tensor = hif8_per_tensor_dequant(q_fp8).to(acc_dtype) * dq_scale
    k_tensor = hif8_per_tensor_dequant(k_fp8).to(acc_dtype) * dk_scale
    v_tensor = hif8_per_tensor_dequant(v_fp8).to(acc_dtype) * dv_scale
    N_q, N_kv = q_tensor.shape[1], k_tensor.shape[1]

    if N_q != N_kv:
        logger.info("[INFO] GQA broadcast (bench)")
        k_tensor = broadcast_kv(N_q, N_kv, k_tensor)
        v_tensor = broadcast_kv(N_q, N_kv, v_tensor)

    b, n, _s, d = q_tensor.shape
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(d)
    dv = v_tensor.shape[-1]
    Sq, Skv = q_tensor.shape[2], k_tensor.shape[2]
    if sectioned:
        max_kv = max(int(x) for x in actual_seq_kv)
        if max_kv <= K_BLOCK_SIZE:
            # KV 只有一段时 256 分段与 bench 等价(仅剩 bf16 舍入), 分母退化;
            # 先细分到 32, 极短 KV 再按 KV//4 切, 保证至少 4 段独立的量化边界。
            K_BLOCK_SIZE = 32 if max_kv > 32 else max(1, max_kv // 4)

    out = torch.zeros([b, n, Sq, dv], dtype=acc_dtype)
    o_sum = torch.zeros(q_tensor.shape[:-1], dtype=acc_dtype)[..., None]
    o_max = torch.full(q_tensor.shape[:-1], float("-inf"), dtype=acc_dtype)[..., None]

    mask_global = _build_attention_mask(
        b, Sq, Skv, actual_seq_q, actual_seq_kv, SPARSE_MODE
    )

    TILES_Q = (Sq + Q_BLOCK_SIZE - 1) // Q_BLOCK_SIZE
    TILES_KV = (Skv + K_BLOCK_SIZE - 1) // K_BLOCK_SIZE
    ln_p_scale = math.log(p_scale_value)

    # attention sink 前置注入(与主 golden / kernel prologue 同域):
    #   max0 = sink - ln(pScale), sum0 = pScale
    # 三方 bench 必须与 target 同 sink 语义, 否则比值判据失真。
    if SINKS is not None:
        sink_t = torch.as_tensor(SINKS, dtype=acc_dtype).reshape(1, -1, 1, 1)
        o_max = (sink_t - ln_p_scale).expand_as(o_max).clone()
        o_sum = torch.full_like(o_sum, p_scale_value)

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

            sij = torch.matmul(qi, kj.transpose(-1, -2)) * softmax_scale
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
            # P 的 HIF8 量化是算子语义, 保留; dropout 仅作用于 BMM2 分子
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
    # 无有效 key 的行: 未开 sink 时保持 inf 哨兵; 开 sink 时 sink 已折叠进
    # online-softmax 初值, LSE = max + log(sum) 自然等于 sink[head], 与主
    # golden / kernel 一致(不随基本块是否被跳过而变化)。
    valid_rows = (~mask_global).any(dim=-1, keepdim=True)
    lse = o_max + torch.log(o_sum + EPSILON)
    if SINKS is None:
        lse = torch.where(valid_rows, lse, torch.full_like(o_max, float("inf")))
    result = torch.where(valid_rows, result, torch.zeros_like(result))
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
):
    """分段量化参考, 仅供三方 cross_check 作为 third_party 使用。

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
        sectioned=True,
    )


def _build_causal_mask():
    # sparse_mode=0 不需要 mask，其他模式需要上三角 causal mask
    if SPARSE_MODE == 0:
        return None
    return torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()


def prepare_npu_inputs(
    q_fp8,
    k_fp8,
    v_fp8,
    dequant_scale_q,
    dequant_scale_k,
    dequant_scale_v,
    p_scale,
    cu_seqlens_q,
    cu_seqlens_kv,
    seqused_q,
    seqused_kv,
    max_seqlen_q,
    max_seqlen_kv,
    block_table_torch=None,
    input_layout=None,
    cu_seqlens_q_t=None,
    cu_seqlens_kv_t=None,
    seqused_q_t=None,
    seqused_kv_t=None,
):
    """准备 NPU 侧入参

    返回字典的 key 与 _call_npu_fa_op 的形参名一一对应:
      q, k, v, mask,
      cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv, max_seqlen_q, max_seqlen_kv,
      dequant_scale_q, dequant_scale_k, dequant_scale_v, p_scale,
      block_table, q_n, kv_n, softmax_scale,
      layout_q, layout_q_descale, layout_kv, layout_out, block_size, sparse_mode, out_dtype
    其中 cu_seqlens_q/kv、seqused_q/kv 为 python list (或 None), 由 _call_npu_fa_op 负责转 NPU tensor;
    其余 tensor 字段均为已就绪的 NPU tensor.
    """
    _dev_id = globals().get("DEVICE_ID")
    if isinstance(q_fp8, torch.Tensor) and q_fp8.device.type == "npu":
        if q_fp8.device.index is not None:
            _dev_id = q_fp8.device.index
    if _dev_id is not None:
        torch_npu.npu.set_device(int(_dev_id))
    eff_layout = input_layout or INPUT_LAYOUT or "TND"

    softmax_scale = SOFTMAX_SCALE

    q_runtime_layout = Q_SCALE_LAYOUT if Q_SCALE_LAYOUT is not None else "TND"

    q_npu = q_fp8.contiguous().view(HIF8_DTYPE).npu()
    deq_q_npu = dequant_scale_q.npu()
    # p_scale 可选: None 保持 None (算子缺省 1.0), 不构造 1.0 占位
    p_scale_npu = None if p_scale is None else p_scale.npu()

    out_dtype = torch.float16
    mask_arg = _build_causal_mask()

    if ENABLE_PA:
        k_npu = k_fp8.contiguous().view(HIF8_DTYPE).npu()
        v_npu = v_fp8.contiguous().view(HIF8_DTYPE).npu()
        deq_k_npu = dequant_scale_k.npu()
        deq_v_npu = dequant_scale_v.npu()

        if not IS_CONTIGUOUS:
            kv_cache = torch.stack([k_fp8, v_fp8], dim=2)
            kv_cache = kv_cache.npu()
            k_npu = kv_cache[:, :, 0]
            v_npu = kv_cache[:, :, 1]
            logger.info(
                f"[NPU] key is_contiguous={k_npu.is_contiguous()}, value is_contiguous={v_npu.is_contiguous()}"
            )
            fake_kscale_tensor = torch.ones_like(dequant_scale_k)
            fake_vscale_tensor = torch.ones_like(dequant_scale_v)
            double_kscale = torch.stack([dequant_scale_k, fake_kscale_tensor], dim=2)
            double_vscale = torch.stack([dequant_scale_v, fake_vscale_tensor], dim=2)
            double_kscale = double_kscale.npu()
            double_vscale = double_vscale.npu()
            deq_k_npu = double_kscale[:, :, 0]
            deq_v_npu = double_vscale[:, :, 0]
            logger.info(
                f"[NPU] deq_k_scale is_contiguous={deq_k_npu.is_contiguous()}, deq_v_scale is_contiguous={deq_v_npu.is_contiguous()}"
            )

        logger.info("[NPU PA] kv_layout=%s", KV_CACHE_LAYOUT)
        logger.info("[NPU PA] k=%s, v=%s", k_npu.shape, v_npu.shape)
        logger.info("[NPU PA] deq_k=%s, deq_v=%s", deq_k_npu.shape, deq_v_npu.shape)

        block_table_npu = (
            block_table_torch.npu()
            if isinstance(block_table_torch, torch.Tensor)
            else torch.as_tensor(block_table_torch, dtype=torch.int32).npu()
        )

        _pa_layout_kv_map = {"BnNBsD": "PA_BNBD", "PA_NZ": "PA_NZ"}
        pa_layout_kv = _pa_layout_kv_map.get(KV_CACHE_LAYOUT, "PA_BNBD")

        logger.info("[NPU] prepare PA inputs done.")
        return dict(
            q=q_npu,
            k=k_npu,
            v=v_npu,
            mask=mask_arg,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            seqused_q=seqused_q,
            seqused_kv=seqused_kv,
            cu_seqlens_q_t=cu_seqlens_q_t,
            cu_seqlens_kv_t=cu_seqlens_kv_t,
            seqused_q_t=seqused_q_t,
            seqused_kv_t=seqused_kv_t,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            dequant_scale_q=deq_q_npu,
            dequant_scale_k=deq_k_npu,
            dequant_scale_v=deq_v_npu,
            p_scale=p_scale_npu,
            block_table=block_table_npu,
            q_n=N_q,
            kv_n=N_kv,
            softmax_scale=softmax_scale,
            layout_q="TND",
            layout_q_descale=q_runtime_layout,
            layout_kv=pa_layout_kv,
            layout_out="TND",
            block_size=BLOCK_SIZE,
            sparse_mode=SPARSE_MODE,
            out_dtype=out_dtype,
        )

    # 非 PA 模式
    k_npu = k_fp8.contiguous().view(HIF8_DTYPE).npu()
    v_npu = v_fp8.contiguous().view(HIF8_DTYPE).npu()
    deq_k_npu = dequant_scale_k.npu()
    deq_v_npu = dequant_scale_v.npu()
    logger.info("[NPU TND] k=%s, v=%s", k_npu.shape, v_npu.shape)
    logger.info("[NPU TND] deq_k=%s, deq_v=%s", deq_k_npu.shape, deq_v_npu.shape)

    logger.info("[NPU] prepare non-PA inputs done.")
    return dict(
        q=q_npu,
        k=k_npu,
        v=v_npu,
        mask=mask_arg,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        cu_seqlens_q_t=cu_seqlens_q_t,
        cu_seqlens_kv_t=cu_seqlens_kv_t,
        seqused_q_t=seqused_q_t,
        seqused_kv_t=seqused_kv_t,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        dequant_scale_q=deq_q_npu,
        dequant_scale_k=deq_k_npu,
        dequant_scale_v=deq_v_npu,
        p_scale=p_scale_npu,
        block_table=None,
        q_n=N_q,
        kv_n=N_kv,
        softmax_scale=softmax_scale,
        layout_q=eff_layout,
        layout_q_descale=q_runtime_layout,
        layout_kv=eff_layout,
        layout_out=eff_layout,
        block_size=0,
        sparse_mode=SPARSE_MODE,
        out_dtype=out_dtype,
    )
