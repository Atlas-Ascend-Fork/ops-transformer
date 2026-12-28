# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regression tests for the platform-dependent MhcSinkhorn auxiliary layout."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "mhc_sinkhorn_golden", Path(__file__).parents[1] / "assets" / "golden.py"
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


@pytest.mark.parametrize(
    "env_soc, explicit_soc, tile_size",
    [
        ("Ascend950PR_9579", None, 2),
        ("Ascend950PR_9589", None, 1),
        ("Ascend950PR_9589", "Ascend950PR_9579", 2),
        (None, None, 1),
    ],
)
def test_aclnn_aux_layout_and_mask(
    tmp_path, monkeypatch, env_soc, explicit_soc, tile_size
):
    config = tmp_path / "data" / "platform_config"
    config.mkdir(parents=True)
    for soc, cores in [("Ascend950PR_9579", 56), ("Ascend950PR_9589", 64)]:
        (config / f"{soc}.ini").write_text(
            f"[SoCInfo]\nvector_core_cnt={cores}\n[AICoreSpec]\nub_size=253952\n"
        )
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    if env_soc:
        monkeypatch.setenv("TTK_FULL_SOC_VERSION", env_soc)
    else:
        monkeypatch.delenv("TTK_FULL_SOC_VERSION", raising=False)
    kwargs = {"full_soc_version": explicit_soc} if explicit_soc else {}

    # At T=57 the first tile holds two matrices on 56 AIVs and one on 64 AIVs.
    x = torch.zeros(57, 4, 4)
    x[1, 0, 0] = 2
    spec = golden.AclnnMhcSinkhornTestSpec
    y, norm, sums = spec.golden(
        x,
        1e-6,
        2,
        torch.empty_like(x),
        torch.empty(57 * 4 * 4 * 8),
        torch.empty(57 * 4 * 8),
        short_soc_version="Ascend950",
        **kwargs,
    )
    second_matrix = 8 if tile_size == 2 else 4 * 4 * 8
    torch.testing.assert_close(
        norm[second_matrix : second_matrix + 4], x[1, 0].softmax(-1)
    )

    # Ones in every slot expose both missing and excessive masking, including odd-stage padding.
    markers = torch.ones_like(sums)
    compared = spec.pre_compare(y, norm, markers, y, norm, sums, **kwargs)
    expected = torch.ones(4, 8 * tile_size)
    expected[0] = 0
    expected[2, 4 * tile_size :] = 0
    torch.testing.assert_close(compared[2][: expected.numel()], expected.flatten())
    assert torch.equal(compared[5], sums)
    assert torch.all(markers == 1)
