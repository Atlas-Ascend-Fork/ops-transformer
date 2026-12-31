# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Numerical stability and segmentation of the FlashKDA TTK reference."""

import pytest

torch = pytest.importorskip("torch")


def test_unit_lower_inverse():
    from attention.flash_kda.tests.assets.impl import golden

    # Powers of this strictly triangular matrix grow before cancelling.
    size = golden.CHUNK_SIZE
    lower = torch.full((2, size, size), 0.8).tril(-1)
    lower[1].zero_()
    inv = golden._invert_unit_lower_triangular_fp32(lower)
    eye = torch.eye(size).expand_as(lower)
    torch.testing.assert_close((eye + lower) @ inv, eye, atol=1e-6, rtol=0)


@pytest.mark.parametrize("layout", ["BSND", "BNSD", "TND"])
@pytest.mark.parametrize("kind", ["cpu_chunk", "npu_chunk"])
def test_public_reference_tiles(monkeypatch, layout, kind):
    from attention.flash_kda.tests.assets.impl import golden, inputs

    lengths = [65, 17]
    packed = layout == "TND"
    gen = torch.Generator().manual_seed(101)
    q, k, v = [
        inputs.to_layout(
            torch.randn(2, 1, 65, 128, generator=gen).bfloat16(), layout, lengths
        )
        for _ in range(3)
    ]
    shape = (82, 1) if packed else (2, 65, 1)
    g = -torch.rand(*shape, 128, generator=gen) * 0.01
    beta = torch.rand(*shape, generator=gen)
    state = torch.randn(2, 1, 128, 128, generator=gen)
    cu = torch.tensor([0, 65, 82], dtype=torch.int32) if packed else None
    used = None if packed else torch.tensor(lengths, dtype=torch.int32)
    tensors = [q, k, v, g, beta, None, state, None, None, cu, used]
    attrs = dict(
        layout=layout,
        inference=True,
        initial_state_mode="random",
        use_gate_in_kernel=False,
        output_final_state=True,
        return_intermediate_states=True,
        cu_seqlens_value=[0, 65, 82] if packed else None,
        seqused_value=None if packed else lengths,
    )
    config = inputs.configuration(tensors, attrs)
    assert config["valid_lengths"] == lengths
    monkeypatch.setattr(golden, "PUBLIC_HEAD_CHUNKS", 1)
    kwargs = dict(arch="arch35", device_mode="cpu")
    full = golden.reference(tensors, config, kind, **kwargs)
    tiled = golden.reference(tensors, config, kind, public_only=True, **kwargs)
    public = golden.materialize_public_outputs(
        full, config, promote_low_precision=kind == "cpu_chunk"
    )
    for expected, actual in zip(public, tiled):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "heads,length,prefix",
    [(16, 8192, 0), (64, 8192, 64), (80, 8191, 0), (80, 8192, 64), (96, 16384, 64)],
)
def test_arch92_xpu_route(heads, length, prefix):
    pytest.importorskip("cannbotdsl")
    from attention.flash_kda.tests.assets.impl import golden

    c = dict(
        batch_size=1,
        nheads_qk=heads,
        nheads_v=heads,
        layout="BNSD",
        seqlens=length,
        enable_grad=True,
        xpu_target=("arch92", 64),
    )
    assert golden._arch92_persistent_heads(c, [None] * 11) == prefix


@pytest.mark.parametrize("inference", [False, True])
def test_arch92_hybrid_reference(inference):
    from attention.flash_kda.tests.assets.impl import golden, inputs

    gen = torch.Generator().manual_seed(101)

    def sample(*shape):
        return torch.randn(*shape, generator=gen).bfloat16()

    # GQA. Use a short forced split so CPU tests exercise both rounding paths.
    q, k = sample(1, 3, 65, 128), sample(1, 3, 65, 128)
    v = sample(1, 12, 65, 128)
    g = sample(1, 65, 12, 128)
    beta = sample(1, 65, 12)
    state = sample(1, 12, 128, 128).float() * 0.05
    x = [
        q,
        k,
        v,
        g,
        beta,
        None,
        state,
        torch.zeros(12),
        torch.zeros(12, 128),
        None,
        None,
    ]
    c = inputs.configuration(
        x,
        dict(
            layout="BNSD",
            inference=inference,
            initial_state_mode="random",
            dt_bias_mode="random",
            lower_bound=-0.06,
            output_final_state=True,
            return_intermediate_states=True,
        ),
    )

    def run(template):
        # An existing ABI5 header takes precedence over the automatic route.
        x[5] = torch.tensor(
            [0x4B444136, 5, 0, 8, 0, 1, 12, 0, 861, template, 0, 8], dtype=torch.int32
        )
        return golden.reference(
            x, c, "npu_chunk", arch="arch92", device_mode="cpu", public_only=True
        )

    staged, persistent, hybrid = map(run, (1, 2, 3))
    assert not torch.equal(staged[1], persistent[1])
    for left, right, actual, axis in zip(persistent, staged, hybrid, (2, 1, 2)):
        expected = torch.cat(
            (left.narrow(axis, 0, 8), right.narrow(axis, 8, 4)), dim=axis
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    if not inference:
        full = golden.reference(x, c, "npu_chunk", arch="arch92", device_mode="cpu")
        # Check the first chunk before low-precision score packing, including GQA.
        qi, ki = q.float(), k.float()
        dot = (qi * ki).sum(-1)
        dot *= (qi.square().sum(-1) + 1e-6).rsqrt()
        dot *= (ki.square().sum(-1) + 1e-6).rsqrt()
        expected = (dot[..., :64] * 128**-0.5).repeat_interleave(4, dim=1)
        scores = full[3][: 12 * 64 * 64].view(1, 12, 64, 64)
        torch.testing.assert_close(
            scores.diagonal(dim1=-2, dim2=-1),
            expected.bfloat16().float(),
            atol=0,
            rtol=0,
        )
