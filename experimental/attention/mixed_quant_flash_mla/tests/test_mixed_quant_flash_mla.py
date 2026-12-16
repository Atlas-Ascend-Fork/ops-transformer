#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib
import os

import pytest
import torch
import torch_npu  # noqa: F401 -- registers the NPU backend

from a16c4_cases import cpu_golden, device_call, generate_inputs, qfmla_args


def check_a16c4_output(expected, actual):
    assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
    actual = actual.cpu().float()
    assert torch.isfinite(actual).all()
    match = (
        torch.isclose(actual, expected.float(), rtol=0.015625, atol=0.00025)
        .double()
        .mean()
        .item()
    )
    assert match >= 0.995, f"A16C4 output match ratio {match:.6f} is below 0.995"


# The main operator and FIA use identical inputs for the four matched cases.
CASES = [
    dict(name="single", lengths=[128], queries=[1], heads=1, rope=64),
    dict(
        name="no_rope_codes",
        lengths=[128],
        queries=[1],
        heads=4,
        rope=0,
        all_codes=True,
    ),
    dict(name="empty_kv", lengths=[0, 129], queries=[1, 2], heads=8, rope=0),
    dict(name="all_empty_kv", lengths=[0, 0], queries=[1, 2], heads=8, rope=0),
    dict(
        name="unused_q",
        lengths=[129, 255],
        queries=[3, 2],
        used=[1, 0],
        heads=8,
        rope=64,
    ),
    dict(name="tail_17", lengths=[17], queries=[1], heads=8, rope=64),
    dict(
        name="two_pages",
        lengths=[255],
        queries=[1],
        heads=32,
        rope=64,
        layout="PA_BBND",
    ),
    dict(
        name="rope_only", lengths=[129], queries=[1], heads=16, rope=64, rope_only=True
    ),
    dict(name="odd_rows", lengths=[513], queries=[3], heads=6, rope=0),
    dict(
        name="batched", lengths=[129, 511, 1025], queries=[2, 1, 3], heads=32, rope=64
    ),
    dict(name="long_decode", lengths=[4096], queries=[1], heads=128, rope=64),
    dict(name="batch4_perf", lengths=[1024] * 4, queries=[1] * 4, heads=128, rope=64),
    dict(name="heads32_perf", lengths=[256], queries=[1], heads=32, rope=64),
    dict(
        name="many_tiles",
        lengths=[1024, 1537],
        queries=[16, 13],
        heads=128,
        rope=0,
        layout="PA_BBND",
    ),
    # None denotes the untuned grid, capped by the board capacity.
    *[
        dict(
            name=f"decode_{kv}",
            lengths=[kv],
            queries=[1],
            heads=32,
            rope=64,
            cores=cores,
        )
        for kv, cores in (
            (3584, None),
            (3585, 15),
            (3712, 15),
            (4095, 16),
            (4096, 16),
            (4097, None),
        )
    ],
    *[
        dict(
            name=f"dense_{kv}",
            lengths=[kv],
            queries=[16],
            heads=128,
            rope=64,
            cores=cores,
        )
        for kv, cores in ((128, None), (129, 16), (256, 16), (257, None))
    ],
]

# Tiles at KV=129/257 expose a final physical page to only the last query.
# KV<Q exercises fully masked output rows; batch length 0 keeps empty-KV coverage.
CASES += [
    dict(
        name="causal_single_page",
        lengths=[24],
        queries=[8],
        heads=12,
        rope=64,
        mask_mode=3,
    ),
    dict(
        name="causal_page_tail",
        lengths=[129],
        queries=[8],
        heads=12,
        rope=64,
        mask_mode=3,
    ),
    dict(
        name="causal_fd_page_tail",
        lengths=[257],
        queries=[8],
        heads=12,
        rope=0,
        layout="PA_BBND",
        mask_mode=3,
    ),
    dict(
        name="causal_partial_empty_rows",
        lengths=[3, 0, 257],
        queries=[8, 4, 4],
        heads=12,
        rope=64,
        layout="PA_BBND",
        mask_mode=3,
    ),
    dict(
        name="causal_variable_lengths",
        lengths=[255, 385],
        queries=[3, 8],
        heads=12,
        rope=64,
        mask_mode=3,
    ),
    dict(
        name="causal_effective_q",
        lengths=[1, 130, 259],
        queries=[8, 7, 5],
        used=[3, 0, 4],
        heads=12,
        rope=64,
        mask_mode=3,
    ),
    dict(
        name="causal_m12_decode",
        lengths=[32768],
        queries=[1],
        heads=12,
        rope=64,
        mask_mode=3,
    ),
    dict(
        name="causal_split_m32",
        lengths=[257],
        queries=[2],
        heads=12,
        rope=0,
        mask_mode=3,
        split_m32_check=True,
    ),
    dict(
        name="causal_two_sections",
        lengths=[32768, 32768],
        queries=[8, 8],
        heads=12,
        rope=64,
        softmax_scale=192**-0.5,
        mask_mode=3,
    ),
]

for case in CASES:
    case["name"] = "a16c4_" + case["name"]
    case["quant_mode"] = 3

FIA_CASES = [
    dict(case, name=case["name"] + "_fia", backend="fia")
    for case in CASES
    if case["name"]
    in {"a16c4_single", "a16c4_heads32_perf", "a16c4_long_decode", "a16c4_batch4_perf"}
]


@pytest.fixture(scope="session")
def a16c4_device():
    device = int(os.getenv("MIXED_QFMLA_TEST_DEVICE", "0"))
    if not torch.npu.is_available() or not torch.npu.get_device_name(
        device
    ).lower().startswith("ascend950"):
        pytest.skip("MixedQuantFlashMla requires an Ascend950 device")
    torch.npu.set_device(device)
    return f"npu:{device}"


@pytest.mark.parametrize("case", CASES + FIA_CASES, ids=lambda case: case["name"])
def test_a16c4(case, a16c4_device):
    data = generate_inputs(case)
    expected, expected_lse = cpu_golden(case, data)
    actual, actual_lse = device_call(case, data, a16c4_device)()
    torch.npu.synchronize()
    assert actual_lse.shape == expected_lse.shape and actual_lse.dtype == torch.float32
    check_a16c4_output(expected, actual)
    actual_lse = actual_lse.cpu()
    assert torch.equal(torch.isposinf(actual_lse), torch.isposinf(expected_lse))
    valid = torch.isfinite(expected_lse)
    if case.get("mask_mode") == 3:
        # Check invalid rows explicitly; a global match ratio can hide an isolated bad row.
        masked = torch.isposinf(expected_lse).T
        assert torch.count_nonzero(actual.cpu()[masked]).item() == 0
    torch.testing.assert_close(
        actual_lse[valid], expected_lse[valid], rtol=0, atol=0.002
    )


def test_a16c4_packed_cache_storage_offset(a16c4_device):
    device = a16c4_device
    case = CASES[0]
    api, args = qfmla_args(case, generate_inputs(case), device)
    packed = args["k_cache"]
    # A one-byte Torch storage offset becomes two elements in the ACL FP4 descriptor.
    storage = torch.zeros(packed.numel() + 1, dtype=packed.dtype, device=device)
    view = storage[1:].view_as(packed)
    view.copy_(packed)
    assert view.is_contiguous() and view.storage_offset() == 1
    out, lse = api.mixed_quant_flash_mla(**args)
    shifted_out, shifted_lse = api.mixed_quant_flash_mla(**(args | {"k_cache": view}))
    torch.testing.assert_close(shifted_out, out, rtol=0, atol=0)
    torch.testing.assert_close(shifted_lse, lse, rtol=0, atol=0)


INVALID_CASES = [
    (
        "mode_dtype_mismatch",
        lambda a: {"q": a["q"].to(torch.uint8)},
        "q must be BF16 TND",
    ),
    (
        "unexpected_q_descale",
        lambda a: {"q_descale": a["q"].new_ones((1, 1))},
        "q_descale must be None",
    ),
    (
        "unsupported_quant_mode",
        lambda a: {
            "quant_mode": 0,
            "k_rope": None,
            "q_descale": a["q"].new_ones((1, 1), dtype=torch.float32),
        },
        "Only A16C4 quant_mode=3",
    ),
    ("query_dtype", lambda a: {"q": a["q"].float()}, "q must be BF16 TND"),
    (
        "cache_dtype",
        lambda a: {"k_cache": a["k_cache"].bfloat16()},
        "k_cache must be contiguous rank-4 UINT8",
    ),
    (
        "scale_dtype",
        lambda a: {"k_descale": a["k_descale"].float()},
        "k_descale must be rank-4 BF16",
    ),
    (
        "scale_group_shape",
        lambda a: {"k_descale": a["k_descale"].repeat(1, 1, 1, 2)},
        "16 scales per row",
    ),
    ("missing_rope", lambda a: {"k_rope": None}, "D576 requires k_rope"),
    (
        "rope_shape",
        lambda a: {"k_rope": a["k_rope"][..., :32].contiguous()},
        "k_rope.*D64",
    ),
    (
        "rope_with_D512",
        lambda a: {"q": a["q"][..., :512].contiguous()},
        "D512 requires k_rope=None",
    ),
    ("layout", lambda a: {"layout_kv": "PA_NZ"}, "PA_BNBD or PA_BBND"),
    (
        "metadata_row_capacity",
        lambda a: {"metadata": a["metadata"][:, :16].contiguous()},
        "(?i)metadata row is too small",
    ),
    (
        "negative_infinite_scale",
        lambda a: {"softmax_scale": -float("inf")},
        "softmax scale must be finite and positive",
    ),
    (
        "negative_sentinel_scale",
        lambda a: {"softmax_scale": -1.0},
        "softmax scale must be finite and positive",
    ),
    (
        "cu_seqlens_last_mismatch",
        lambda a: {
            "cu_seqlens_q": torch.tensor(
                [0, 2], dtype=torch.int32, device=a["cu_seqlens_q"].device
            )
        },
        "last element of cu_seqlens_q must equal T",
    ),
    (
        "cu_seqlens_first_nonzero",
        lambda a: {
            "cu_seqlens_q": torch.tensor(
                [1, 1], dtype=torch.int32, device=a["cu_seqlens_q"].device
            )
        },
        "first element of cu_seqlens_q must be 0",
    ),
    (
        "query_heads_not_in_whitelist",
        lambda a: {"q": a["q"].repeat(1, 3, 1).contiguous()},
        "Q_N must be one of",
    ),
    (
        "block_table_dtype",
        lambda a: {"block_table": a["block_table"].long()},
        "block_table must be INT32",
    ),
    (
        "metadata_dtype",
        lambda a: {"metadata": a["metadata"].long()},
        "metadata must be INT32",
    ),
    (
        "k_cache_layout_shape",
        lambda a: {"layout_kv": "PA_BBND"},
        "PA_BBND k_cache shape must be",
    ),
    ("max_query", lambda a: {"max_seqlen_q": 17}, "max_seqlen_q in"),
    ("max_kv_capacity", lambda a: {"max_seqlen_kv": 129}, "page table capacity"),
    (
        "noncontiguous_cache",
        lambda a: {"k_cache": a["k_cache"].repeat(1, 1, 1, 2)[..., ::2]},
        "k_cache must be contiguous",
    ),
]


@pytest.fixture(scope="module")
def valid_a16c4_call(a16c4_device):
    case = CASES[0]
    return qfmla_args(case, generate_inputs(case), a16c4_device)


@pytest.mark.parametrize(
    "name,modify,message", INVALID_CASES, ids=[case[0] for case in INVALID_CASES]
)
def test_a16c4_invalid(name, modify, message, valid_a16c4_call):
    api, args = valid_a16c4_call
    with pytest.raises((RuntimeError, ValueError), match=message):
        api.mixed_quant_flash_mla(**(args | modify(args)))
        torch.npu.synchronize()


def test_a16c4_pair_schedule_reserved_page_table(a16c4_device):
    available = torch.npu.get_device_properties().cube_core_num
    if available != 28:
        pytest.skip("Pair schedule requires 28 AIC")
    case = dict(
        name="pair_reserved",
        lengths=[32768] * 32,
        queries=[8] * 32,
        heads=12,
        rope=64,
        quant_mode=3,
        shared_pages=True,
    )
    data = generate_inputs(case)
    api, args = qfmla_args(case, data, a16c4_device)
    meta = args["metadata"].cpu().flatten()
    assert (int(meta[7]) & 0xFFFFFFFF) == 0xA16C4202  # Pair 调度 magic
    base_out, base_lse = api.mixed_quant_flash_mla(**args)
    # 页表预留 512 列（前 256 列有效）：应仍命中 Pair 调度且输出/LSE 与 256 列页表一致。
    reserved_cols = torch.zeros(
        (32, 256), dtype=torch.int32, device=args["block_table"].device
    )
    wide_block_table = torch.cat([args["block_table"], reserved_cols], dim=1)
    wide_out, wide_lse = api.mixed_quant_flash_mla(
        **(args | {"block_table": wide_block_table})
    )
    torch.testing.assert_close(wide_out, base_out, rtol=0, atol=0)
    torch.testing.assert_close(wide_lse, base_lse, rtol=0, atol=0)


def test_a16c4_public_quant_mode_export(a16c4_device):
    package = os.getenv("MIXED_QFMLA_TEST_PACKAGE", "cann_ops_transformer")
    api = importlib.import_module(package).ops
    quant_mode = api.mixed_quant_flash_mla.QuantMode.A16C4_Q_BF16_KV_FP4_E2M1_PER_BLOCK
    mask_mode = api.mixed_quant_flash_mla.MaskMode.NO_MASK
    assert (
        api.mixed_quant_flash_mla_metadata.QuantMode
        is api.mixed_quant_flash_mla.QuantMode
    )
    assert (
        api.mixed_quant_flash_mla_metadata.MaskMode
        is api.mixed_quant_flash_mla.MaskMode
    )
    case = dict(CASES[0], quant_mode=int(quant_mode), mask_mode=int(mask_mode))
    data = generate_inputs(case)
    _, args = qfmla_args(case, data, a16c4_device)
    out, lse = api.mixed_quant_flash_mla(
        **(args | {"quant_mode": quant_mode, "mask_mode": mask_mode})
    )
    assert out.shape == (1, 1, 512) and lse.shape == (1, 1)


@pytest.mark.parametrize("rope,layout", [(64, "PA_BNBD"), (0, "PA_BBND")])
def test_fia_m12_long_decode_schedule(rope, layout, a16c4_device):
    length = 32 * 1024
    case = dict(
        name="fia_m12_long_decode",
        lengths=[length],
        queries=[1],
        heads=12,
        rope=rope,
        layout=layout,
        quant_mode=3,
    )
    data = generate_inputs(case)
    api, params = qfmla_args(case, data, a16c4_device)
    meta = params["metadata"][0].cpu()
    grid = int(meta[4])
    available = torch.npu.get_device_properties().cube_core_num
    tiles = length // 128
    max_tiles_per_core = (tiles + available - 1) // available
    assert grid == (tiles + max_tiles_per_core - 1) // max_tiles_per_core
    assert meta[:6].tolist() == [1, 1, 64, 128, grid, 2 * grid]
    fa = meta[16 : 16 + 16 * grid].reshape(grid, 16)
    if available == 28:
        assert fa[:-1, 5].tolist() == list(range(10, 191, 10)) + [
            199,
            209,
            218,
            228,
            237,
            247,
        ]
    fd = meta[16 + 16 * grid : 16 + 48 * grid].reshape(2 * grid, 16)
    assert fd[:12, 3:6].tolist() == [[grid, row, 1] for row in range(12)]
    out, lse = api.mixed_quant_flash_mla(**params)
    ref, ref_lse = cpu_golden(case, data)
    check_a16c4_output(ref, out)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=0.002, rtol=0)
