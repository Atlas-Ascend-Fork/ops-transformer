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

import concurrent.futures

import pytest
import quant_flash_attn_paramset_func_rdv as paramset
import torch

from common import quant_flash_attn_golden as golden
from common import test_runner

pytestmark = pytest.mark.func_rdv

CASES = paramset.CASES
SKIP_CASES = getattr(paramset, "SKIP_CASES", set())
CASE_IDS = [case["name"] for case in CASES]

# 同输入同 seed/offset 连续调用两次须逐 bit 复现 (含 FD 与非 FD 调度)
REPEAT_CASES = [
    dict(case, enable_lse=True)
    for case in CASES
    if case["name"]
    in (
        "DROP_FD_TND_B1_QS64_KVS16385_Nq8_Nkv2_D128_SP0_K05_LSE",
        "DROP_BSND_B2_QS64_KVS512_Nq4_Nkv2_D128_SP3_K05",
    )
]


def _build_parametrize_args():
    args = []
    for case in CASES:
        if case["name"] in SKIP_CASES:
            args.append(
                pytest.param(case, marks=pytest.mark.skip(reason="in SKIP_CASES"))
            )
        else:
            args.append(case)
    return args


@pytest.mark.func_rdv
@pytest.mark.ci
def test_dropout_operator_supported():
    """打包/安装漏掉 dropout 接口时直接失败, 避免 dropout 专项用例被 skip 掩盖。"""
    assert golden.op_supports_dropout(), (
        "installed operator package lacks dropout_p interface; "
        "check torch_extension/custom package installation"
    )


@pytest.mark.func_rdv
@pytest.mark.ci
@pytest.mark.parametrize("params", _build_parametrize_args(), ids=CASE_IDS)
def test_quant_flash_attn_hif8(params, golden_mode, cache_dir):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            test_runner.execute_test, params, golden_mode, cache_dir
        )
        atten_result, lse_result = future.result()
    test_runner.check_results(atten_result, lse_result)


@pytest.mark.func_rdv
@pytest.mark.parametrize(
    "params", REPEAT_CASES, ids=[c["name"] + "_REPEAT" for c in REPEAT_CASES]
)
def test_quant_flash_attn_dropout_repeat(params):
    """同输入同 seed/offset 连续两次 NPU 调用, 输出与 LSE 必须逐 bit 一致。"""
    # 旧算子包无 dropout 能力时显式 skip, 不静默通过
    if not golden.op_supports_dropout():
        pytest.skip("安装的算子包不支持 dropout 接口，跳过 dropout 重复性用例")
    test_runner.apply_params(params)
    (
        q_fp8,
        k_fp8,
        v_fp8,
        deq_q,
        deq_k,
        deq_v,
        p_scale,
        qr_bf16,
        kr_bf16,
        block_table,
    ) = golden.generate_data()

    def _run():
        return golden.npu_hif8_fa(
            q_fp8,
            k_fp8,
            v_fp8,
            deq_q,
            deq_k,
            deq_v,
            p_scale,
            golden.CU_SEQLENS_Q,
            golden.CU_SEQLENS_KV,
            golden.SEQUSED_Q,
            golden.SEQUSED_KV,
            golden.MAX_SEQLEN_Q,
            golden.MAX_SEQLEN_KV,
            block_table,
            qr_bf16,
            kr_bf16,
        )

    out1, lse1 = _run()
    out2, lse2 = _run()
    assert out1.shape == out2.shape and torch.equal(out1, out2), (
        f"{params['name']}: repeated NPU output mismatch"
    )
    assert lse1.shape == lse2.shape and torch.equal(lse1, lse2), (
        f"{params['name']}: repeated NPU LSE mismatch"
    )


# ==============================================================================
# HIF8 Dropout Philox CPU 参考自检 (不需要 NPU)
# - Philox4x32-7 已知向量
# - uint32 -> 4 个 uint8 的低字节到高字节拆解顺序
# - threshold = floor(255*k), u <= threshold 保留
# - 逻辑坐标 (b, nq, s1, s2) -> position -> counter/byte 的手算例子
# ==============================================================================

KEY = (0x12345678, 0x9ABCDEF0)
_BITMAP_LANES = 64
_BITMAP_COLUMNS_PER_GROUP = 16
_U32_MASK = 0xFFFFFFFF
_U32_BITS = 32
_U32_BYTES = 4
_BITS_PER_BYTE = 8
_BYTE_MASK = 0xFF
_BYTE_LEVELS = 256
_U64_MASK = (1 << (_U32_BITS * 2)) - 1
_SIGMA = 6.0
_TOL_EPS = 1e-3


def _bytes_of_uint32(word):
    return [(word >> (_BITS_PER_BYTE * i)) & _BYTE_MASK for i in range(_U32_BYTES)]


def test_philox_known_vector_counter0():
    assert golden._philox4x32_7_py((0, 0, 0, 0), KEY) == (
        0x8F9F1D17,
        0x117206B1,
        0x80E00742,
        0x38A07D98,
    )


def test_philox_known_vector_counter1():
    assert golden._philox4x32_7_py((1, 0, 0, 0), KEY) == (
        0x344D0D35,
        0x6FCFDEB6,
        0xE6F2DC6D,
        0x980263FF,
    )


def test_philox_counter_carry():
    # 低 32 位进位: counter=(0xFFFFFFFF, 0, 0, 0) 与 (0xFFFFFFFF, 1, 0, 0) 不应冲突
    assert golden._philox4x32_7_py(
        (0xFFFFFFFF, 0, 0, 0), KEY
    ) != golden._philox4x32_7_py((0xFFFFFFFF, 1, 0, 0), KEY)


def test_philox_uniform_np_matches_scalar():
    import numpy as np

    lo = np.array([0, 1, 21, 123456], dtype=np.uint64)
    hi = np.array([0, 0, 0, 2], dtype=np.uint64)
    o0, o1, o2, o3 = golden._philox4x32_7_np(lo, hi, KEY[0], KEY[1])
    for i in range(lo.shape[0]):
        scalar = golden._philox4x32_7_py((int(lo[i]), int(hi[i]), 0, 0), KEY)
        assert (
            int(o0[i]),
            int(o1[i]),
            int(o2[i]),
            int(o3[i]),
        ) == scalar


def test_threshold_discretization():
    old = golden.DROPOUT_P
    try:
        golden.DROPOUT_P = 0.5
        assert golden._dropout_threshold() == 127
        golden.DROPOUT_P = 0.8
        # 1 - 0.8 在 IEEE754 下为 0.19999999999999996，255*k 向下取整与设备 uint8 截断一致为 50
        assert golden._dropout_threshold() == 50
        golden.DROPOUT_P = 1e-6
        assert golden._dropout_threshold() == 254
    finally:
        golden.DROPOUT_P = old


def test_byte_mask_known_value_k05():
    # Counter=(0,0,0,0), k=0.5, 逐字节 (低字节到高字节) 判定
    out = golden._philox4x32_7_py((0, 0, 0, 0), KEY)
    bytes_u8 = []
    for word in out:
        bytes_u8.extend(_bytes_of_uint32(word))
    assert bytes_u8 == [
        23,
        29,
        159,
        143,
        177,
        6,
        114,
        17,
        66,
        7,
        224,
        128,
        152,
        125,
        160,
        56,
    ]
    threshold = 127
    mask = [1 if u <= threshold else 0 for u in bytes_u8]
    assert mask == [
        1,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        1,
        0,
        1,
    ]


def test_logical_coordinate_hand_example():
    # (b,nq,s1,s2)=(0,3,1,18) -> position=338 -> counter=21 -> byte_in_counter=2
    old = (golden.DROPOUT_P, golden.SEED, golden.OFFSET)
    try:
        golden.DROPOUT_P = 0.5
        golden.SEED = KEY[0] | (KEY[1] << _U32_BITS)
        golden.OFFSET = 0
        keep = golden._build_dropout_keep_factor_one(
            b=0,
            nq=3,
            sq_start=1,
            sq_end=2,
            sk_start=18,
            sk_end=19,
            qlen=3,
            klen=20,
            nq_total=4,
        )
        out = golden._philox4x32_7_py((21, 0, 0, 0), KEY)
        expected_u8 = _bytes_of_uint32(out[0])[2]
        expected_keep = 1.0 if expected_u8 <= 127 else 0.0
        assert keep.shape == (1, 1)
        assert float(keep[0, 0]) == expected_keep
    finally:
        golden.DROPOUT_P, golden.SEED, golden.OFFSET = old


def test_k1_disables_dropout():
    old = golden.DROPOUT_P
    try:
        golden.DROPOUT_P = 0.0
        assert golden._dropout_enabled() is False
        assert golden._build_dropout_keep_factor_one(0, 0, 0, 4, 0, 8, 4, 8, 1) is None
    finally:
        golden.DROPOUT_P = old


def test_keep_ratio_approximates_probability():
    # 统计性检查 (非主验收): 离散保留率约为 (threshold+1)/256
    import torch

    old = (golden.DROPOUT_P, golden.SEED, golden.OFFSET)
    try:
        golden.DROPOUT_P = 0.5
        golden.SEED = 12345
        golden.OFFSET = 0
        keep = golden._build_dropout_keep_factor_one(
            0, 0, 0, 512, 0, 4096, 512, 4096, 1
        )
        ratio = float(keep.mean())
        p_eff = (golden._dropout_threshold() + 1) / float(_BYTE_LEVELS)
        n = keep.numel()
        tol = _SIGMA * (p_eff * (1.0 - p_eff) / n) ** 0.5 + _TOL_EPS
        assert abs(ratio - p_eff) <= tol
    finally:
        golden.DROPOUT_P, golden.SEED, golden.OFFSET = old


def _device_bitmap_for_lane(counter_base, group, lane, step, key, threshold):
    """复刻设备位图生成: cg=counter_base+group(uint64), 再 + lane*step; 16 bit 打包。"""
    cg = (counter_base + group) & _U64_MASK
    ctr = (cg + lane * step) & _U64_MASK
    words = golden._philox4x32_7_py(
        (ctr & _U32_MASK, (ctr >> _U32_BITS) & _U32_MASK, 0, 0), key
    )
    bmp = 0
    for bit in range(_BITMAP_COLUMNS_PER_GROUP):
        u8 = (
            words[bit // _U32_BYTES] >> (_BITS_PER_BYTE * (bit % _U32_BYTES))
        ) & _BYTE_MASK
        if u8 <= threshold:
            bmp |= 1 << bit
    return bmp


def test_device_counter_carry_base_plus_group():
    # 设备 bug 曾为 uint32(baseLo+group) 丢进位; 新实现用 uint64(counterBase+group)
    base = (1 << _U32_BITS) | 0xFFFFFFF8  # hi=1, lo=0xFFFFFFF8
    group = 8
    cg = base + group
    assert (cg & _U32_MASK) == 0
    assert (cg >> _U32_BITS) == 2  # 进位进入高位
    step = _BITMAP_COLUMNS_PER_GROUP
    for lane in (0, 1, _BITMAP_LANES - 1):
        assert (cg + lane * step) == base + group + lane * step


def test_bitmap_bit_matches_direct_byte():
    # 位图取 bit 与直接随机字节判定一致 (all groups/lanes 抽样)
    old = (golden.DROPOUT_P, golden.SEED, golden.OFFSET)
    try:
        golden.DROPOUT_P = 0.5
        golden.SEED = 0x0123456789ABCDEF
        golden.OFFSET = 0
        key = (golden.SEED & _U32_MASK, (golden.SEED >> _U32_BITS) & _U32_MASK)
        thr = golden._dropout_threshold()
        step = _BITMAP_COLUMNS_PER_GROUP  # 例: Align16(klen)/16, klen=256
        base = 123456789
        for group in range(6):
            for lane in (0, 1, 7, _BITMAP_LANES - 1):
                bmp = _device_bitmap_for_lane(base, group, lane, step, key, thr)
                for bit in range(_BITMAP_COLUMNS_PER_GROUP):
                    pos = (base + group + lane * step) * _BITMAP_COLUMNS_PER_GROUP + bit
                    ctr = pos // _BITMAP_COLUMNS_PER_GROUP
                    u8 = golden._philox4x32_7_py(
                        (ctr & _U32_MASK, (ctr >> _U32_BITS) & _U32_MASK, 0, 0), key
                    )
                    word = u8[(pos % _BITMAP_COLUMNS_PER_GROUP) // _U32_BYTES]
                    direct = (
                        word
                        >> (
                            _BITS_PER_BYTE
                            * (pos % _BITMAP_COLUMNS_PER_GROUP % _U32_BYTES)
                        )
                    ) & _BYTE_MASK
                    keep_direct = 1 if direct <= thr else 0
                    keep_bmp = (bmp >> bit) & 1
                    assert keep_bmp == keep_direct
    finally:
        golden.DROPOUT_P, golden.SEED, golden.OFFSET = old
