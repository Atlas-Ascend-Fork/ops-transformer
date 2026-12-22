# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import pytest
import torch

from common import (
    assert_binary_equal,
    assert_close,
    make_inputs,
    run,
    set_device,
    synchronize,
)


@pytest.fixture(scope="module", autouse=True)
def npu_device():
    set_device()


def test_layouts_and_bf16_output_determinism():
    inputs = make_inputs(tokens=128)
    reference = run(inputs, layout="BSND")
    repeated = run(inputs, layout="BSND")
    synchronize()
    for index in (0, 3, 4):
        assert torch.equal(reference[index], repeated[index])
    assert_close(reference[1], repeated[1])

    for layout in ("BNSD", "TND", "NTD"):
        actual = run(inputs, layout=layout)
        synchronize()
        for index in (0, 1, 3, 4):
            expected = reference[index]
            if index in (0, 3, 4) and layout in ("TND", "NTD"):
                expected = expected.squeeze(0)
            assert_close(actual[index], expected)


@pytest.mark.parametrize(
    "options,present",
    [
        ({}, {0, 1, 3, 4}),
        ({"return_intermediate_states": True}, {0, 1, 3, 4, 10}),
        ({"disable_recompute": True}, set(range(11))),
    ],
)
def test_optional_output_matrix(options, present):
    outputs = run(make_inputs(tokens=64), **options)
    synchronize()
    for index, output in enumerate(outputs):
        if index == 11:
            assert output is None
        elif index in present:
            assert output is not None, f"output {index} must be materialized"
            assert torch.isfinite(output).all().item()
        else:
            assert output is None, f"output {index} must not be materialized"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [64, 128])
@pytest.mark.parametrize("dim", [16, 32, 48, 64, 80, 96, 112, 128])
def test_padding_is_independent_of_previous_dimension(dtype, chunk_size, dim):
    inputs = make_inputs(tokens=chunk_size + 1, dim=dim, dtype=dtype)
    expected = run(inputs, chunk_size=chunk_size, disable_recompute=True)
    # Reuse device allocations after a different logical D has filled the same
    # physical 128-dimensional kernel buffers.
    run(
        make_inputs(tokens=chunk_size + 1, dim=128, dtype=dtype, seed=731),
        chunk_size=chunk_size,
        disable_recompute=True,
    )
    actual = run(inputs, chunk_size=chunk_size, disable_recompute=True)
    synchronize()
    assert_binary_equal(actual, expected)
    assert actual[0].shape == (1, chunk_size + 1, 2, dim)
    assert actual[1].shape == (1, 2, dim, dim)
    assert actual[3].shape[-1] == chunk_size
    assert actual[4].shape[-1] == chunk_size
    assert actual[10].shape == (1, 2, 2, dim, dim)
    for output in actual[:11]:
        assert torch.isfinite(output).all().item()


def test_bf16_gate_parameters_match_promoted_fp32():
    inputs = make_inputs(tokens=64)
    inputs.a_log = inputs.a_log.to(torch.bfloat16)
    inputs.dt_bias = inputs.dt_bias.to(torch.bfloat16)
    bf16_outputs = run(inputs)

    inputs.a_log = inputs.a_log.float()
    inputs.dt_bias = inputs.dt_bias.float()
    fp32_outputs = run(inputs)
    synchronize()
    for index in (0, 3, 4):
        assert torch.equal(bf16_outputs[index], fp32_outputs[index])
    assert_close(bf16_outputs[1], fp32_outputs[1])


def test_varlen_tail_with_host_cu_seqlens():
    inputs = make_inputs(tokens=65)
    outputs = run(
        inputs,
        layout="NTD",
        cu_seqlens=torch.tensor([0, 64, 65], dtype=torch.int64, device="npu"),
        cu_seqlens_cpu=[0, 64, 65],
    )
    repeated = run(
        inputs,
        layout="NTD",
        cu_seqlens=torch.tensor([0, 64, 65], dtype=torch.int64, device="npu"),
        cu_seqlens_cpu=[0, 64, 65],
    )
    synchronize()
    assert_binary_equal(outputs, repeated)
    assert outputs[0].shape == (65, 2, 128)
    assert outputs[1].shape == (2, 2, 128, 128)


def test_state_v_first_layout_contract():
    inputs = make_inputs(tokens=64)
    initial = torch.randn((1, 2, 128, 128), dtype=torch.float32).npu() * 0.01
    kv_outputs = run(inputs, initial_state=initial, state_v_first=False)
    vk_outputs = run(
        inputs,
        initial_state=initial.transpose(-1, -2).contiguous(),
        state_v_first=True,
    )
    synchronize()
    assert_close(vk_outputs[0], kv_outputs[0])
    assert_close(vk_outputs[1], kv_outputs[1].transpose(-1, -2).contiguous())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [64, 128])
@pytest.mark.parametrize("k_dim,v_dim", [(128, 64), (64, 128), (32, 96)])
def test_unequal_k_and_v_dimensions(dtype, chunk_size, k_dim, v_dim):
    inputs = make_inputs(tokens=chunk_size + 5, dim=k_dim, v_dim=v_dim, dtype=dtype)
    initial = torch.randn((1, 2, k_dim, v_dim), dtype=torch.float32).npu() * 0.01
    kv_outputs = run(
        inputs,
        chunk_size=chunk_size,
        initial_state=initial,
        disable_recompute=True,
        state_v_first=False,
    )
    vk_outputs = run(
        inputs,
        chunk_size=chunk_size,
        initial_state=initial.transpose(-1, -2).contiguous(),
        disable_recompute=True,
        state_v_first=True,
    )
    synchronize()
    assert kv_outputs[0].shape == (1, chunk_size + 5, 2, v_dim)
    assert kv_outputs[1].shape == (1, 2, k_dim, v_dim)
    assert kv_outputs[2].shape == (1, 2, chunk_size + 5, k_dim)
    assert kv_outputs[5].shape == (1, 2, chunk_size + 5, k_dim)
    assert kv_outputs[6].shape == (1, 2, chunk_size + 5, v_dim)
    assert kv_outputs[7].shape == (1, 2, chunk_size + 5, k_dim)
    assert kv_outputs[8].shape == (1, 2, chunk_size + 5, k_dim)
    assert kv_outputs[9].shape == (1, 2, chunk_size + 5, v_dim)
    assert kv_outputs[10].shape == (1, 2, 2, k_dim, v_dim)
    assert vk_outputs[1].shape == (1, 2, v_dim, k_dim)
    assert vk_outputs[10].shape == (1, 2, 2, v_dim, k_dim)
    assert_close(vk_outputs[0], kv_outputs[0])
    assert_close(vk_outputs[1], kv_outputs[1].transpose(-1, -2).contiguous())
    assert_close(vk_outputs[10], kv_outputs[10].transpose(-1, -2).contiguous())
    for output in kv_outputs[:11]:
        assert torch.isfinite(output).all().item()
