# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise numeric ties on both sides of the MXFP4 TopK window boundaries."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")


TOPK = 16
RETURN_INDICES_VALUES = 2
PAGE_SIZE = 128
QUERY_LEN = 8
QUERY_HEADS = 4
HEAD_DIM = 128
PACKED_DIM = HEAD_DIM // 2
SCALE_GROUPS = HEAD_DIM // 32
# Two E2M1 values per byte. E8M0 exponents are biased by 127.
PACKED_POSITIVE_ONE = 0x22
PACKED_NEGATIVE_ONE = 0xAA
TINY_SCALE = 107
BACKGROUND_SCALE = 140


@pytest.fixture(scope="module")
def msa_v2():
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("MXFP4 requires Ascend 950")
    return pytest.importorskip("cann_ops_transformer").msa_index_score_v2


@pytest.mark.parametrize(
    "pages", [TOPK, TOPK + 1, 127, 128, 256, 257, 2048, 2049, 8192, 8193]
)
@pytest.mark.parametrize(
    "first_negative,last_negative", [(True, False), (False, True), (False, False)]
)
def test_zero_tie_keeps_earliest_columns(msa_v2, pages, first_negative, last_negative):
    device = torch.device("npu", torch.npu.current_device())
    query = torch.full(
        (QUERY_LEN, QUERY_HEADS, PACKED_DIM), PACKED_POSITIVE_ONE, dtype=torch.uint8
    )
    key = torch.full(
        (pages, PAGE_SIZE, 1, PACKED_DIM), PACKED_NEGATIVE_ONE, dtype=torch.uint8
    )
    key[:TOPK].fill_(PACKED_NEGATIVE_ONE if first_negative else PACKED_POSITIVE_ONE)
    key[TOPK : TOPK + 1].fill_(
        PACKED_NEGATIVE_ONE if last_negative else PACKED_POSITIVE_ONE
    )
    # 128 * 2**(-40) rounds to zero in FP16. The remaining pages score -1.
    query_scale = torch.full(
        (QUERY_LEN, QUERY_HEADS, SCALE_GROUPS), TINY_SCALE, dtype=torch.uint8
    )
    key_scale = torch.full(
        (pages, PAGE_SIZE, 1, SCALE_GROUPS), BACKGROUND_SCALE, dtype=torch.uint8
    )
    key_scale[: TOPK + 1].fill_(TINY_SCALE)
    indices, values, counts = msa_v2(
        query.to(device),
        key.to(device),
        torch.zeros(1, dtype=torch.int32, device=device),
        block_table=torch.arange(pages, dtype=torch.int32).view(1, pages).to(device),
        query_scale=query_scale.to(device),
        key_scale=key_scale.to(device),
        actual_seq_qlen=torch.tensor([0, QUERY_LEN], dtype=torch.int32, device=device),
        actual_seq_klen=torch.tensor(
            [pages * PAGE_SIZE], dtype=torch.int32, device=device
        ),
        layout_key="BBND",
        sparse_mode=0,
        init_blocks=0,
        local_blocks=0,
        pool_block_size=PAGE_SIZE,
        compress_factor=1,
        topk=TOPK,
        return_choice=RETURN_INDICES_VALUES,
    )
    expected = torch.arange(TOPK, dtype=torch.int32).expand(
        QUERY_HEADS, QUERY_LEN, TOPK
    )
    assert torch.equal(indices.cpu(), expected)
    assert torch.equal(
        counts.cpu(), torch.full((QUERY_HEADS, QUERY_LEN), TOPK, dtype=torch.int32)
    )
    scores = values.cpu()
    assert torch.equal(scores, torch.zeros(expected.shape))
    assert torch.all(torch.signbit(scores) == first_negative)
