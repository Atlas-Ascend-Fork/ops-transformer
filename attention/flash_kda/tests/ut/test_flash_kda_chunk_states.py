# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public chunk states follow backward eligibility, including during tracing."""

from itertools import product

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cannbotdsl")


@pytest.mark.parametrize("arch", ["arch35", "arch92"])
@pytest.mark.parametrize("returned,disable", list(product((False, True), repeat=2)))
def test_chunk_states(monkeypatch, arch, returned, disable):
    monkeypatch.setenv("FLASH_KDA_ARCH", arch)
    from attention.flash_kda.torch_extension import flash_kda, flash_kda_metadata

    used = torch.empty(1, dtype=torch.int32, device="meta")
    q = torch.empty((1, 4, 3, 128), dtype=torch.bfloat16, device="meta")
    beta = q.new_empty(q.shape[:-1])
    a_log = torch.empty(3, device="meta")
    md = flash_kda_metadata(
        seqused=used,
        batch_size=1,
        nheads_qk=3,
        nheads_v=3,
        seqlens=4,
        layout="BSND",
        enable_grad=True,
    )

    def model(x):
        return flash_kda(
            x,
            q,
            q,
            q,
            beta,
            md,
            A_log=a_log,
            seqused=used,
            layout="BSND",
            output_final_state=True,
            return_intermediate_states=returned,
            disable_recompute=disable,
        )

    def check(outputs, expected):
        out, final, chunks = outputs
        assert out.shape == q.shape
        assert final.shape == (1, 3, 128, 128)
        assert (chunks is not None) == expected
        if expected:
            assert chunks.shape == (1, 1, 3, 128, 128)
            assert chunks.dtype == torch.bfloat16
            assert not chunks.requires_grad

    x = q.clone().requires_grad_()
    with torch.enable_grad():
        check(model(q), returned)
        check(model(x), disable)
    with torch.no_grad():
        check(model(x), returned)
    with torch.inference_mode():
        check(model(q), returned)
        check(torch.compile(model, backend="eager", fullgraph=True)(q), returned)


def test_arch92_capture_owns_identity(monkeypatch):
    from attention.flash_kda.op_dsl.arch92.flash_kda import staged

    cache = {}
    monkeypatch.setattr(staged, "_STAGE1_CONSTANTS_CACHE", cache)
    ref = torch.empty(1)
    eye = torch.eye(16, dtype=torch.float16)
    cold = staged._stage1_constants_for(ref, capture=True).identity16
    assert not cache
    torch.testing.assert_close(cold, eye)
    warm = staged._stage1_constants_for(ref).identity16
    warm.zero_()
    captured = staged._stage1_constants_for(ref, capture=True).identity16
    torch.testing.assert_close(captured, eye)
    assert captured is not cold
    assert staged._stage1_constants_for(ref).identity16 is warm
