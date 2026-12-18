# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Checks for the packaged Commit Recurrent KDA Torch operator."""

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module", params=["arch35", "arch92"])
def commit_source(request):
    arch = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[5]))
        module = importlib.import_module(
            f"experimental.attention.commit_recurrent_kda.op_dsl.{arch}.commit_recurrent_kda"
        )
    if arch == "arch35":
        return arch, module.cannbotdsl, "dav-3510", module._arch35_launch_blocks
    return arch, module.cannbotdsl, "dav-9201", module._launch_blocks


@pytest.mark.parametrize(
    "device_limit, stream_limit, batch, heads, expected",
    [
        (64, 1, 4, 24, dict(arch35=1, arch92=1)),
        (64, 37, 4, 24, dict(arch35=37, arch92=37)),
        (40, 64, 4, 24, dict(arch35=40, arch92=40)),
        (64, 64, 1, 6, dict(arch35=24, arch92=24)),
        (64, 64, 1, 24, dict(arch35=48, arch92=64)),
        (64, 64, 7, 6, dict(arch35=42, arch92=64)),
        (64, 0, 4, 24, dict(arch35=0, arch92=0)),
        (0, 64, 4, 24, dict(arch35=0, arch92=0)),
    ],
)
def test_vector_quota(
    commit_source, monkeypatch, device_limit, stream_limit, batch, heads, expected
):
    arch, dsl, npu_arch, launch_blocks = commit_source
    expected = expected[arch]
    ref = SimpleNamespace(device=torch.device("privateuseone", 0))
    stream = object()
    npu = SimpleNamespace(
        current_stream=lambda device: stream,
        get_device_properties=lambda device: SimpleNamespace(
            vector_core_num=device_limit
        ),
    )

    def platform_info(**kwargs):
        assert kwargs == {"stream": stream}
        return SimpleNamespace(npu_arch=npu_arch, vector_core_num=stream_limit)

    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(dsl, "get_platform_info", platform_info)
    if expected:
        assert launch_blocks(ref, batch, heads) == expected
    else:
        with pytest.raises(ValueError, match="at least one available AIV"):
            launch_blocks(ref, batch, heads)


@pytest.fixture(scope="module")
def commit_op():
    package = (
        "cann_ops_transformer_custom"
        if importlib.util.find_spec("cann_ops_transformer_custom") is not None
        else "cann_ops_transformer"
    )
    importlib.import_module(f"{package}.ops.attention.commit_recurrent_kda")
    return torch.ops.cann_ops_transformer.commit_recurrent_kda


def _meta_inputs():
    return (
        torch.empty(4, 2, 128, 128, dtype=torch.float32, device="meta"),
        torch.empty(4, 2, 4, 128, dtype=torch.float32, device="meta"),
        torch.empty(4, 2, 4, 128, dtype=torch.float16, device="meta"),
        torch.empty(4, 2, 4, 128, dtype=torch.float32, device="meta"),
        torch.empty(2, dtype=torch.int32, device="meta"),
        torch.empty(2, dtype=torch.int32, device="meta"),
    )


def test_meta_inplace_schema(commit_op):
    assert str(commit_op.default._schema).endswith(
        "(Tensor(a!) checkpoint_state, Tensor replay_u, Tensor replay_k, Tensor replay_decay, "
        "Tensor num_accepted_tokens, Tensor state_indices) -> ()"
    )
    assert commit_op(*_meta_inputs()) is None


def test_meta_rejects_wrong_replay_key_dtype(commit_op):
    state, u, k, decay, accepted, indices = _meta_inputs()
    with pytest.raises(ValueError, match="replay_k must have dtype"):
        commit_op(state, u, k.float(), decay, accepted, indices)


@pytest.fixture(scope="module")
def device(commit_op):
    import cannbotdsl

    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    arch = cannbotdsl.get_platform_info(stream=torch.npu.current_stream()).npu_arch
    if arch not in ("dav-3510", "dav-9201"):
        pytest.skip("arch35 or arch92 NPU required")
    return torch.device("npu", torch.npu.current_device())


def _paged_input(shape, dtype, padding, generator, device):
    blocks, *block_shape = shape
    width = torch.Size(block_shape).numel()
    stride = width + padding
    offset = 64
    storage = torch.randn(offset + blocks * stride, generator=generator).to(dtype)
    layout = torch.empty(block_shape, device="meta").stride()
    cpu_view = storage.as_strided(shape, (stride, *layout), offset)
    npu_storage = storage.to(device)
    npu_view = npu_storage.as_strided(shape, (stride, *layout), offset)
    return storage, cpu_view, npu_storage, npu_view


_COMMIT_CASES = (
    pytest.param(3, 2, 6, 4, (4, 0, 1), id="small"),
    pytest.param(5, 4, 8, 4, (4, 0, 2, 3, 1), id="medium"),
    pytest.param(6, 6, 9, 4, (4, 0, 2, 3, 0, 1), id="large"),
    pytest.param(7, 7, 10, 4, (4, 0, 2, 3, 0, 1, 2), id="large-odd"),
    pytest.param(4, 24, 4, 8, (8, 0, 3, 1), id="real-blocks-eq-batch"),
    pytest.param(4, 24, 6, 8, (0, 0, 0, 0), id="real-all-zero"),
    pytest.param(4, 24, 6, 8, (8, 8, 8, 8), id="real-all-full"),
)


@pytest.mark.parametrize(
    ("batch", "heads", "blocks", "capacity", "counts"), _COMMIT_CASES
)
@pytest.mark.npu
def test_paged_prefix_commit(commit_op, device, batch, heads, blocks, capacity, counts):
    rng = torch.Generator().manual_seed(71)
    checkpoint, state_cpu, checkpoint_npu, state = _paged_input(
        (blocks, heads, 128, 128), torch.float32, 32, rng, device
    )
    records = [
        _paged_input((blocks, heads, capacity, 128), dtype, padding, rng, device)
        for dtype, padding in [
            (torch.float32, 64),
            (torch.float16, 96),
            (torch.float32, 128),
        ]
    ]
    u_cpu, k_cpu, decay_cpu = (record[1] for record in records)
    selected = [0, blocks - 1, *range(1, batch - 1)]
    accepted = torch.tensor(counts, dtype=torch.int32, device=device)
    indices = torch.tensor(selected, dtype=torch.int32, device=device)

    expected = {}
    for block, count in zip(selected, counts):
        if count:
            value = state_cpu[block].double()
            for token in range(count):
                value = value * decay_cpu[block, :, token].double().unsqueeze(
                    -2
                ) + u_cpu[block, :, token].double().unsqueeze(-1) * k_cpu[
                    block, :, token
                ].double().unsqueeze(-2)
            expected[block] = value.float()

    assert (
        commit_op(state, *(record[3] for record in records), accepted, indices) is None
    )
    actual_storage = checkpoint_npu.cpu()
    actual = actual_storage.as_strided(
        state_cpu.shape, state_cpu.stride(), state_cpu.storage_offset()
    )
    for block, value in expected.items():
        torch.testing.assert_close(actual[block], value, rtol=1e-5, atol=1e-5)
        actual[block].copy_(state_cpu[block])
    assert torch.equal(actual_storage, checkpoint)
    for storage, _, npu_storage, _ in records:
        assert torch.equal(npu_storage.cpu(), storage)
    assert accepted.cpu().tolist() == list(counts)
    assert indices.cpu().tolist() == selected


@pytest.mark.parametrize(
    ("counts", "slots", "message"),
    [
        ([1, 1], [0, 0], "state_indices must be distinct"),
        ([1, 1], [0, 4], "state_indices values"),
        ([1, 5], [0, 1], "num_accepted_tokens values"),
    ],
)
@pytest.mark.npu
def test_invalid_controls_are_rejected_before_write(
    commit_op, device, counts, slots, message
):
    *pools, _, _ = _meta_inputs()
    state, u, k, decay = [
        torch.ones(p.shape, dtype=p.dtype, device=device) for p in pools
    ]
    accepted = torch.tensor(counts, dtype=torch.int32, device=device)
    indices = torch.tensor(slots, dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match=message):
        commit_op(state, u, k, decay, accepted, indices)
    assert torch.equal(state.cpu(), torch.ones(state.shape))
