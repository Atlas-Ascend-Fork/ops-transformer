# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------
"""Exercise the Host binding and the file format used by simulator cases."""

import os

import numpy as np
import pytest
import torch

from flash_attn_metadata_host import flash_attn_metadata


@pytest.mark.skipif(
    not os.getenv("ASCEND_HOME_PATH"), reason="requires the CANN Host SDK"
)
@pytest.mark.parametrize("grad", [False, True])
def test_tnd_metadata_file(monkeypatch, tmp_path, grad):
    monkeypatch.setenv("FLASH_ATTN_METADATA_TARGET", "Ascend950:36:72")
    cu = torch.tensor([0, -1, 128, -1, 384], dtype=torch.int32)[::2]
    kwargs = dict(
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        batch_size=2,
        max_seqlen_q=256,
        max_seqlen_kv=256,
        layout_q="TND",
        layout_kv="TND",
        layout_out="TND",
        mask_mode=3,
        is_grad_enabled=grad,
    )
    result = flash_attn_metadata(8, 2, 128, **kwargs)
    assert result.device.type == "cpu" and result.dtype == torch.int32
    assert result.ndim == 1 and result.is_contiguous()
    assert result[0] > 0 and result[4:6].tolist() == [36, 72]
    assert (result[7].item() > 0) == grad
    path = tmp_path / "metadata.bin"
    result.numpy().astype("<i4", copy=False).tofile(path)
    np.testing.assert_array_equal(np.fromfile(path, dtype="<i4"), result.numpy())


def test_target_required(monkeypatch):
    monkeypatch.delenv("FLASH_ATTN_METADATA_TARGET", raising=False)
    with pytest.raises(ValueError, match="FLASH_ATTN_METADATA_TARGET"):
        flash_attn_metadata(8, 2, 128, batch_size=1)


@pytest.mark.skipif(
    not os.getenv("ASCEND_HOME_PATH"), reason="requires the CANN Host SDK"
)
@pytest.mark.parametrize(
    ("layout", "lengths", "q_arg", "kv_arg"),
    [
        ("TND", [0, 128, 384], "cu_seqlens_q", "cu_seqlens_kv"),
        ("BSND", [128, 256], "seqused_q", "seqused_kv"),
    ],
)
def test_inferred_grad_batch(monkeypatch, layout, lengths, q_arg, kv_arg):
    monkeypatch.setenv("FLASH_ATTN_METADATA_TARGET", "Ascend950:36:72")
    seq = torch.tensor(lengths, dtype=torch.int32)
    kwargs = dict(
        max_seqlen_q=256,
        max_seqlen_kv=256,
        layout_q=layout,
        layout_kv=layout,
        layout_out=layout,
        mask_mode=3,
        is_grad_enabled=True,
    )
    kwargs.update({q_arg: seq, kv_arg: seq})
    expected = flash_attn_metadata(8, 2, 128, batch_size=2, **kwargs)
    assert torch.equal(flash_attn_metadata(8, 2, 128, **kwargs), expected)
    assert torch.equal(
        flash_attn_metadata(8, 2, 128, batch_size=None, **kwargs), expected
    )


def test_explicit_batch_conflicts_with_lengths(monkeypatch):
    monkeypatch.setenv("FLASH_ATTN_METADATA_TARGET", "Ascend950:36:72")
    cu = torch.tensor([0, 128, 384], dtype=torch.int32)
    with pytest.raises(ValueError, match="batch_size=3.*inferred batch size 2"):
        flash_attn_metadata(
            8,
            2,
            128,
            batch_size=3,
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            layout_q="TND",
            layout_kv="TND",
            layout_out="TND",
            is_grad_enabled=True,
        )
