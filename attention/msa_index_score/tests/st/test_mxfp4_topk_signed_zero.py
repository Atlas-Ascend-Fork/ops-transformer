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


@pytest.mark.parametrize(
    "batch,width,heads,q_len,pages,local_blocks",
    [
        (1, 128, QUERY_HEADS, QUERY_LEN, TOPK, 0),
        (1, 128, QUERY_HEADS, QUERY_LEN, TOPK, 1),
        # A wide table with only 80 to 24 live pages leaves some KV shards empty.
        (8, 1040, QUERY_HEADS, QUERY_LEN, 80, 0),
        (8, 1040, QUERY_HEADS, QUERY_LEN, 80, 1),
        (8, 1040, QUERY_HEADS, QUERY_LEN, 1024, 0),
        (8, 1040, QUERY_HEADS, QUERY_LEN, 1024, 1),
        (8, 1280, QUERY_HEADS, QUERY_LEN, 1024, 1),
        (8, 1281, QUERY_HEADS, QUERY_LEN, 1024, 1),
        # Single-shard Decode with spare columns, then one request beyond the rank capacity.
        (32, 2048, QUERY_HEADS, QUERY_LEN, 1024, 1),
        (32, 2048, QUERY_HEADS, QUERY_LEN, 1281, 1),
        (8, 1040, 1, 2049, 1024, 1),
        (8, 1040, 1, 2047, 1024, 1),
        (8, 1344, 1, 2049, 1280, 1),
        (8, 1344, 1, 2049, 1281, 1),
        # At width 1040 the page check fits 29 requests per slice.
        (32, 1040, 1, 513, 1024, 0),
        (32, 1040, 1, 513, 1024, 1),
        # History lengths just below and at the 65536-token streaming threshold.
        (1, 1040, 1, 16384, 639, 1),
        (1, 1040, 1, 16384, 640, 1),
        (1, 1040, 1, 16384, 1024, 0),
        (1, 1040, 1, 16384, 1024, 1),
        # Two retained pages require the generic path even for long Prefill.
        (1, 1040, 1, 16384, 1024, 2),
    ],
)
def test_causal_page_across_signed_zero_ties(
    msa_v2, batch, width, heads, q_len, pages, local_blocks
):
    """Cover Decode rank limits and Prefill rows crossing a causal page boundary."""
    device = torch.device("npu", torch.npu.current_device())
    total_q = batch * q_len
    mask_size = 2048
    pages_per_window = 8
    page_counts = pages - torch.arange(batch, dtype=torch.int32) * pages_per_window
    query = torch.full(
        (total_q, heads, PACKED_DIM), PACKED_POSITIVE_ONE, dtype=torch.uint8
    )
    key = torch.full(
        (pages, PAGE_SIZE, 1, PACKED_DIM), PACKED_NEGATIVE_ONE, dtype=torch.uint8
    )
    # Retained pages and higher-scoring keys displace the last signed-zero ties.
    key[:TOPK:2].fill_(PACKED_POSITIVE_ONE)
    query_scale = torch.full(
        (*query.shape[:-1], SCALE_GROUPS), TINY_SCALE, dtype=torch.uint8
    )
    key_scale = torch.full(
        (*key.shape[:-1], SCALE_GROUPS), BACKGROUND_SCALE, dtype=torch.uint8
    )
    key_scale[:TOPK].fill_(TINY_SCALE)
    table = torch.full((batch, width), -1, dtype=torch.int32)
    table[:, :pages] = torch.arange(pages, dtype=torch.int32)
    if not local_blocks:
        # Place the winning key in the last page, offset by the request index
        # from the first query position in that page.
        tail = key[-batch:].clone()
        requests = torch.arange(batch)
        tail[requests, max(0, PAGE_SIZE - q_len) + requests] = PACKED_POSITIVE_ONE
        table[requests, page_counts.long() - 1] = pages + requests.int()
        key = torch.cat((key, tail))
        key_scale = torch.cat((key_scale, key_scale[-batch:]))
    mask = torch.triu(torch.ones(mask_size, mask_size, dtype=torch.int8), diagonal=1)
    history = page_counts * PAGE_SIZE - q_len
    indices, counts = msa_v2(
        query.to(device),
        key.to(device),
        (history // PAGE_SIZE).to(device),
        block_table=table.to(device),
        query_scale=query_scale.to(device),
        key_scale=key_scale.to(device),
        atten_mask=mask.to(device),
        actual_seq_qlen=(torch.arange(batch + 1, dtype=torch.int32) * q_len).to(device),
        actual_seq_klen=(page_counts * PAGE_SIZE).to(device),
        layout_key="BBND",
        sparse_mode=3,
        init_blocks=0,
        local_blocks=local_blocks,
        pool_block_size=PAGE_SIZE,
        topk=TOPK,
        return_choice=1,
    )
    expected = torch.arange(TOPK, dtype=torch.int32).repeat(total_q, 1)
    positions = history[:, None] + torch.arange(q_len, dtype=torch.int32)
    current = (positions // PAGE_SIZE).reshape(-1, 1)
    if local_blocks:
        expected[:, -local_blocks:] = current + torch.arange(1 - local_blocks, 1)
    else:
        expected[:, -1:] = current
        first_win = max(0, q_len - PAGE_SIZE) + torch.arange(batch)
        hidden = torch.arange(q_len)[None, :] < first_win[:, None]
        expected[hidden.flatten(), -1] = TOPK - 1
    assert torch.equal(indices.cpu(), expected.expand(heads, -1, -1))
    assert torch.equal(
        counts.cpu(), torch.full((heads, total_q), TOPK, dtype=torch.int32)
    )


@pytest.mark.parametrize("local_blocks", [0, 1])
@pytest.mark.parametrize(
    "batch,width,full_pages",
    [
        (8, 1040, TOPK),
        (8, 1040, 1024),
        # On 32 cores the final requests share a second wave of KV shards.
        (33, 128, 127),
        (34, 512, 511),
    ],
)
def test_decode_queries_straddle_window(msa_v2, local_blocks, batch, width, full_pages):
    """Check every request, including the first wave when a short tail is split."""
    device = torch.device("npu", torch.npu.current_device())
    mask_size = 2048
    unit_scale = 127
    rows = batch * QUERY_LEN
    boundary = full_pages * PAGE_SIZE
    # Vary the number of valid tokens on the last page from one to eight.
    lengths = boundary + 1 + torch.arange(batch, dtype=torch.int32) % QUERY_LEN
    history = lengths - QUERY_LEN
    query = torch.full(
        (rows, QUERY_HEADS, PACKED_DIM), PACKED_POSITIVE_ONE, dtype=torch.uint8
    )
    key = torch.full(
        (full_pages + 1, PAGE_SIZE, 1, PACKED_DIM),
        PACKED_NEGATIVE_ONE,
        dtype=torch.uint8,
    )
    key[:TOPK].zero_()
    key[-2, -1].fill_(PACKED_POSITIVE_ONE)
    # This winning key is in the padding for the shortest requests.
    winner = QUERY_LEN // 2
    key[-1, winner].fill_(PACKED_POSITIVE_ONE)
    table = torch.full((batch, width), -1, dtype=torch.int32)
    table[:, : full_pages + 1] = torch.arange(full_pages + 1, dtype=torch.int32)
    mask = torch.triu(torch.ones(mask_size, mask_size, dtype=torch.int8), diagonal=1)
    indices, counts = msa_v2(
        query.to(device),
        key.to(device),
        (history // PAGE_SIZE).to(device),
        block_table=table.to(device),
        query_scale=torch.full(
            (*query.shape[:-1], SCALE_GROUPS), unit_scale, dtype=torch.uint8
        ).to(device),
        key_scale=torch.full(
            (*key.shape[:-1], SCALE_GROUPS), unit_scale, dtype=torch.uint8
        ).to(device),
        atten_mask=mask.to(device),
        actual_seq_qlen=torch.arange(0, rows + 1, QUERY_LEN, dtype=torch.int32).to(
            device
        ),
        actual_seq_klen=lengths.to(device),
        layout_key="BBND",
        sparse_mode=3,
        init_blocks=0,
        local_blocks=local_blocks,
        pool_block_size=PAGE_SIZE,
        topk=TOPK,
        return_choice=1,
    )
    pos = (history[:, None] + torch.arange(QUERY_LEN)).flatten()
    expected = torch.arange(TOPK, dtype=torch.int32).repeat(rows, 1)
    # Once visible, the penultimate page keeps winning even after the boundary.
    previous = pos >= (boundary - PAGE_SIZE if local_blocks else boundary - 1)
    current = pos >= (boundary if local_blocks else boundary + winner)
    expected[previous, -1] = full_pages - 1
    expected[current, -2] = full_pages - 1
    expected[current, -1] = full_pages
    assert torch.equal(indices.cpu(), expected.expand(QUERY_HEADS, -1, -1))
    assert torch.equal(
        counts.cpu(), torch.full((QUERY_HEADS, rows), TOPK, dtype=torch.int32)
    )
