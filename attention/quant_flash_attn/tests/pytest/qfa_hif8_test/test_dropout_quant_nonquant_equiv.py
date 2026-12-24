#!/usr/bin/python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""验证量化 HIF8 dropout 与非量化 dropout 的逻辑输出一致。

两边虽然 DN 路径的 UB 存储/消费方式不同（非量化: 转置字节 mask；量化: u32 低位位图），
但在相同 seed/offset/keep_prob/逻辑 shape 下：
  1. 逻辑 (b, nq, s1, s2) 的 keep/drop 掩码应完全一致；
  2. 对同一份 softmax P 应用 dropout 后，输出（丢弃位置 0，保留位置 P * (1/keep)）应完全一致。
"""

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch

_TEST_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TEST_DIR.parents[4]
_NONQUANT_DIR = _REPO_ROOT / "attention" / "flash_attention_score" / "tests" / "pytest"

if str(_TEST_DIR) not in sys.path:
    sys.path.insert(0, str(_TEST_DIR))

# flash_attention_score 的 test_utils 顶层依赖 einops，但本用例只使用其 Philox/dropmask 参考函数；
# 环境未安装 einops 时注入最小占位，仅用于满足 import。
if "einops" not in sys.modules:
    try:
        import einops  # noqa: F401
    except ModuleNotFoundError:
        _einops_stub = types.ModuleType("einops")
        _einops_stub.rearrange = lambda tensor, *args, **kwargs: tensor
        sys.modules["einops"] = _einops_stub

from common import quant_flash_attn_golden as quant_golden  # noqa: E402


def _load_nonquant_utils():
    spec = importlib.util.spec_from_file_location(
        "flash_attention_score_test_utils", _NONQUANT_DIR / "test_utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nonquant_golden = _load_nonquant_utils()

_FLASH_ATTN_DROPOUT = (
    _REPO_ROOT / "attention" / "flash_attn" / "tests" / "assets" / "impl" / "dropout.py"
)


def _load_flash_attn_dropout():
    spec = importlib.util.spec_from_file_location(
        "flash_attn_dropout_ref", _FLASH_ATTN_DROPOUT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


flash_attn_dropout = _load_flash_attn_dropout()


def _quant_mask(B, Nq, Nkv, qlens, klens, keep, seed, offset):
    max_sq, max_skv = max(qlens), max(klens)
    quant_golden.DROPOUT_P = 1.0 - keep
    quant_golden.SEED = seed
    quant_golden.OFFSET = offset
    return quant_golden._build_dropout_keep_factor(
        0, max_sq, 0, max_skv, qlens, klens, Nq, Nkv
    ).float()


def _nonquant_mask_fixed(B, Nq, S1, S2, keep, seed, offset):
    return nonquant_golden.gen_dropmask(
        B, Nq, S1, S2, keep_prob=keep, seed=seed, offset=offset
    ).float()


def _nonquant_mask_tnd(Nq, qlens, klens, keep, seed, offset):
    # 对齐 flash_attention_score cpu_impl.tforward_tnd 的 gen_dropmask_tnd 切片逻辑
    qk_size = [q * math.ceil(k / 16) * 16 for q, k in zip(qlens, klens)]
    qk_pointer = [0]
    for v in qk_size:
        qk_pointer.append(qk_pointer[-1] + v)
    flat = nonquant_golden.gen_dropmask_tnd(
        qk_pointer[-1] * Nq, keep_prob=keep, seed=seed, offset=offset
    ).float()
    masks = []
    for b, (q, k) in enumerate(zip(qlens, klens)):
        seg = flat[qk_pointer[b] * Nq : qk_pointer[b + 1] * Nq].reshape(
            Nq, q, math.ceil(k / 16) * 16
        )
        masks.append(seg[:, :, :k])
    return masks


def _apply_dropout(p, mask, keep):
    inv_keep = 1.0 / keep
    return torch.where(mask > 0, p * inv_keep, torch.zeros_like(p))


@pytest.mark.parametrize(
    "B,Nq,Nkv,S1,S2,keep,seed,offset",
    [
        (1, 16, 2, 8, 777, 0.1, 0, 127),  # GQA + S2 非 16 对齐 + 大 offset
        (1, 4, 2, 64, 512, 0.5, 1, 16),  # GQA + offset 16 对齐
        (1, 4, 4, 64, 512, 0.8, 7, 1),  # MHA + offset 非 16 对齐
        (2, 4, 2, 64, 512, 0.5, 3, 0),  # B>1 + GQA + offset=0
        (1, 16, 2, 32, 256, 0.25, 0x123456789ABCDEF0, 17),  # 高位 seed + 非对齐 offset
    ],
)
def test_quant_nonquant_dropout_equal_fixed(B, Nq, Nkv, S1, S2, keep, seed, offset):
    q_mask = _quant_mask(B, Nq, Nkv, [S1] * B, [S2] * B, keep, seed, offset)
    n_mask = _nonquant_mask_fixed(B, Nq, S1, S2, keep, seed, offset)
    assert q_mask.shape == n_mask.shape == (B, Nq, S1, S2)
    assert torch.equal(q_mask, n_mask), "quant/nonquant logical dropout masks differ"

    gen = torch.Generator().manual_seed(20261222)
    p = torch.rand(q_mask.shape, generator=gen, dtype=torch.float32)
    q_out = _apply_dropout(p, q_mask, keep)
    n_out = _apply_dropout(p, n_mask, keep)
    assert torch.equal(q_out, n_out), "dropout outputs differ"
    # 校验 dropout 语义：丢弃位置为 0，保留位置为 P / keep
    assert torch.count_nonzero(q_out[q_mask == 0]) == 0
    kept = q_mask > 0
    assert torch.equal(q_out[kept], p[kept] * (1.0 / keep))


def _philox_bytes16(counters, seed):
    """按 quant HIF8 位图生成所用的 counter 顺序，返回每个 counter 的 16 个随机字节。"""
    import numpy as np

    counters = np.asarray(counters, dtype=np.uint64)
    lo = (counters & np.uint64(0xFFFFFFFF)).reshape(-1)
    hi = ((counters >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).reshape(-1)
    o0, o1, o2, o3 = quant_golden._philox4x32_7_np(
        lo, hi, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF
    )
    words = np.stack([o0, o1, o2, o3], axis=-1).astype(np.uint64)
    shifts = np.array([0, 8, 16, 24], dtype=np.uint64)
    bytes_arr = ((words[..., None] >> shifts) & np.uint64(0xFF)).astype(np.int64)
    return bytes_arr.reshape(counters.shape + (16,))


def _dn_bitmap_mask(B, Nq, Nkv, S1, S2, keep, seed, offset):
    """模拟量化 HIF8 DN 路径的 u32 位图生成：
    counter = base + batch_prefix + nq*S1*stride + s1*stride + group，
    每个 counter 的 16 个字节比较后压缩为同一 bit 位图，bit j -> s2%16 == j。
    """
    import numpy as np

    del Nkv  # 随机空间按展平后的 Nq 编号
    stride = math.ceil(S2 / 16)
    base_counter = math.ceil(offset / 16)
    threshold = math.floor(255 * keep)
    counters = np.zeros((B, Nq, S1, stride), dtype=np.uint64)
    for b in range(B):
        batch_prefix = b * Nq * S1 * stride
        for nq in range(Nq):
            counters[b, nq] = (
                base_counter
                + batch_prefix
                + nq * S1 * stride
                + np.arange(S1, dtype=np.uint64)[:, None] * stride
                + np.arange(stride, dtype=np.uint64)[None, :]
            )
    rand_bytes = _philox_bytes16(counters, seed)
    bits = (rand_bytes <= threshold).astype(np.float32)
    # group=g 时 bit j 对应逻辑列 g*16+j，因此按最后一维展开后直接截取到 S2
    mask = bits.reshape(B, Nq, S1, stride * 16)[..., :S2]
    return torch.from_numpy(mask)


def _flash_attn_mask(B, Nq, Nkv, S1, S2, layout, keep, seed, offset):
    """新版 attention/flash_attn DropoutMask 的逻辑 mask。"""

    def u64(v):
        return torch.tensor([v], dtype=torch.uint64)

    dm = flash_attn_dropout.DropoutMask(
        1.0 - keep, u64(seed), u64(offset), Nq, [S1] * B, [S2] * B, layout, Nkv
    )
    masks = torch.zeros((B, Nq, S1, S2), dtype=torch.float32)
    for b in range(B):
        for h in range(Nq):
            masks[b, h] = torch.from_numpy(dm.mask(b, h, 0, S1, 0, S2)).float()
    return masks


@pytest.mark.parametrize(
    "B,Nq,Nkv,S1,S2,keep,seed,offset",
    [
        (1, 16, 2, 8, 777, 0.1, 0, 127),
        (1, 4, 2, 64, 512, 0.5, 1, 16),
        (1, 4, 4, 64, 512, 0.8, 7, 1),
        (2, 4, 2, 64, 512, 0.5, 3, 0),
    ],
)
def test_dropout_nd_dn_same_internal_row_coords_equal(
    B, Nq, Nkv, S1, S2, keep, seed, offset
):
    """内部行坐标一致时，量化 DN 位图与非量化 ND 字节 mask 的 drop 元素一致。"""
    # 1) 量化 DN 位图（u32 bit per lane/group）与 ND 字节位置口径的逻辑 mask 完全一致
    q_ref = _quant_mask(B, Nq, Nkv, [S1] * B, [S2] * B, keep, seed, offset)
    dn_bitmap = _dn_bitmap_mask(B, Nq, Nkv, S1, S2, keep, seed, offset)
    assert torch.equal(q_ref, dn_bitmap)

    # 2) 新版 flash_attn ND DropoutMask：统一使用 GS1 内部行坐标（BNSD 行序）时，
    #    与量化 DN 位图 / 字节逻辑 mask 完全一致，即使 Nq != Nkv。
    fa_bnsd = _flash_attn_mask(B, Nq, Nkv, S1, S2, "BNSD", keep, seed, offset)
    assert torch.equal(q_ref, fa_bnsd)

    # 3) MHA(G=1) 时 BSND/TND 行序与 GS1 相同，应同样一致
    if Nq == Nkv:
        for layout in ("BSND", "TND"):
            fa_layout = _flash_attn_mask(B, Nq, Nkv, S1, S2, layout, keep, seed, offset)
            assert torch.equal(q_ref, fa_layout)


def test_flash_attn_gqa_bsnd_diff_is_only_row_order():
    """BSND/TND + GQA 的差异来自 S1G 行序；强制同一 GS1 行序后与量化 DN 完全一致。"""
    B, Nq, Nkv, S1, S2, keep, seed, offset = 1, 16, 2, 8, 777, 0.1, 0, 127
    q_ref = _quant_mask(B, Nq, Nkv, [S1] * B, [S2] * B, keep, seed, offset)
    fa_bnsd = _flash_attn_mask(B, Nq, Nkv, S1, S2, "BNSD", keep, seed, offset)
    assert torch.equal(q_ref, fa_bnsd)

    for layout in ("BSND", "TND"):
        fa_bsnd = _flash_attn_mask(B, Nq, Nkv, S1, S2, layout, keep, seed, offset)
        assert not torch.equal(q_ref, fa_bsnd), (
            "预期 GQA+BSND/TND 存在 S1G/GS1 行序差异"
        )


def test_quant_nonquant_dropout_equal_tnd_varlen():
    B, Nq, Nkv = 2, 4, 2
    qlens, klens = [16, 8], [129, 77]
    keep, seed, offset = 0.5, 5, 33
    q_mask = _quant_mask(B, Nq, Nkv, qlens, klens, keep, seed, offset)
    n_masks = _nonquant_mask_tnd(Nq, qlens, klens, keep, seed, offset)

    for b, (qlen, klen) in enumerate(zip(qlens, klens)):
        qm = q_mask[b, :, :qlen, :klen]
        nm = n_masks[b][:, :qlen, :klen]
        assert torch.equal(qm, nm), f"batch {b} quant/nonquant mask differs"
        gen = torch.Generator().manual_seed(20261222 + b)
        p = torch.rand(qm.shape, generator=gen, dtype=torch.float32)
        assert torch.equal(_apply_dropout(p, qm, keep), _apply_dropout(p, nm, keep))
