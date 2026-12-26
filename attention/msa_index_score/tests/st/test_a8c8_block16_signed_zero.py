# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device regression for numeric zero ties in the A2/A3 block16 TopK path."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")


@pytest.fixture(scope="module")
def api():
    if not torch.npu.is_available():
        pytest.skip("An Ascend NPU is required")
    if "910" not in torch.npu.get_device_name():
        pytest.skip("This regression covers the A2/A3 A8C8 implementation")
    module = pytest.importorskip("cann_ops_transformer")
    return module.msa_index_score_v2


@pytest.mark.parametrize("layout", ["TND", "BBND", "BNBD"])
@pytest.mark.parametrize("first_scale", [-1.0, 1.0])
@pytest.mark.parametrize("return_choice", [1, 2])
def test_signed_zero_tie_selects_smaller_block(api, layout, first_scale, return_choice):
    device = torch.device("npu", torch.npu.current_device())
    query = torch.zeros((1, 1, 32), dtype=torch.int8, device=device)
    if layout == "TND":
        key = torch.zeros((2, 1, 32), dtype=torch.int8, device=device)
        scales = torch.tensor(
            [[first_scale], [-first_scale]], dtype=torch.float32, device=device
        )
        lengths = [0, 32]
        block_table = None
    else:
        shape = (1, 16, 1, 32) if layout == "BBND" else (1, 1, 16, 32)
        key = torch.zeros(shape, dtype=torch.int8, device=device)
        scales = torch.ones((1, 1, 16), dtype=torch.float32, device=device)
        scales[0, 0, :2] = torch.tensor(
            [first_scale, -first_scale], dtype=torch.float32, device=device
        )
        lengths = [32]
        block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    kwargs = dict(
        block_table=block_table,
        query_scale=torch.ones((1, 1), dtype=torch.float32, device=device),
        key_scale=scales,
        actual_seq_qlen=torch.tensor([0, 1], dtype=torch.int32, device=device),
        actual_seq_klen=torch.tensor(lengths, dtype=torch.int32, device=device),
        layout_key=layout,
        sparse_mode=0,
        init_blocks=0,
        local_blocks=0,
        pool_block_size=16,
        compress_factor=16,
        topk=1,
    )
    start = torch.zeros(1, dtype=torch.int32, device=device)
    score = api(query, key, start, return_choice=0, **kwargs).cpu()
    # C16 and H1 preserve the signs from K scale. These equal numeric scores
    # must select block 0 regardless of which zero has its sign bit set.
    assert score[0, 0, :2].tolist() == [0.0, 0.0]
    assert torch.signbit(score[0, 0, :2]).tolist() == [first_scale < 0, first_scale > 0]
    outputs = api(query, key, start, return_choice=return_choice, **kwargs)
    indices, count = (outputs[0], outputs[-1])
    assert indices.cpu().tolist() == [[[0]]]
    assert count.cpu().tolist() == [[1]]
    if return_choice == 2:
        values = outputs[1].cpu()
        assert values.shape == (1, 1, 1)
        assert values.item() == 0.0
        assert torch.signbit(values).item() == torch.signbit(score[0, 0, 0]).item()


@pytest.mark.parametrize("layout", ["BBND", "BNBD"])
def test_paged_scale_skips_padding(api, layout):
    """Consecutive page IDs must not merge scale loads across a storage gap."""
    device = torch.device("npu", torch.npu.current_device())
    pages, page_size, dim = 2, 16, 32
    page = (page_size, 1) if layout == "BBND" else (1, page_size)
    storage = torch.full((pages, 2, 1, page_size), 8.0, dtype=torch.float32)
    storage[0, 0].fill_(1.0)
    storage[1, 0].fill_(2.0)
    scale = storage.to(device)[:, 0]
    assert not scale.is_contiguous()
    score = api(
        torch.ones((1, 1, dim), dtype=torch.int8, device=device),
        torch.ones((pages, *page, dim), dtype=torch.int8, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        query_scale=torch.ones((1, 1), dtype=torch.float32, device=device),
        key_scale=scale,
        actual_seq_qlen=torch.tensor([0, 1], dtype=torch.int32, device=device),
        actual_seq_klen=torch.tensor(
            [pages * page_size], dtype=torch.int32, device=device
        ),
        layout_key=layout,
        sparse_mode=0,
        init_blocks=0,
        local_blocks=0,
        pool_block_size=page_size,
        compress_factor=1,
        topk=1,
        return_choice=0,
    )
    assert score[0, 0, :pages].cpu().tolist() == [dim, 2 * dim]
