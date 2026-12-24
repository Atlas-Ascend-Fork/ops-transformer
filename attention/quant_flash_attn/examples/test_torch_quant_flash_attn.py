# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run QuantFlashAttn HIF8 with dropout on Ascend 950.

Install the quant_flash_attn custom package and its matching cann_ops_transformer
wheel, source the CANN and custom-package environments, then run this file.
"""

import math

import torch
import torch_npu  # noqa: F401
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata


def make_uint64_scalar(value, device):
    return torch.tensor([value], dtype=torch.int64, device=device).view(torch.uint64)


def main():
    torch.npu.set_device(0)
    device = "npu:0"

    batch, q_length, kv_length = 2, 16, 16
    q_heads, kv_heads, head_dim = 4, 2, 128
    q_tokens = batch * q_length
    kv_tokens = batch * kv_length

    cu_seqlens_q = torch.tensor(
        [0, q_length, q_tokens], dtype=torch.int32, device=device
    )
    cu_seqlens_kv = torch.tensor(
        [0, kv_length, kv_tokens], dtype=torch.int32, device=device
    )

    # HIFLOAT8 1.0 is encoded as uint8 0x08; see the HIF8 encoding spec.
    hif8_one = 8
    q = torch.full((q_tokens, q_heads, head_dim), hif8_one, dtype=torch.uint8).npu()
    k = torch.full((kv_tokens, kv_heads, head_dim), hif8_one, dtype=torch.uint8).npu()
    v = torch.full((kv_tokens, kv_heads, head_dim), hif8_one, dtype=torch.uint8).npu()

    scale = torch.ones((1,), dtype=torch.float32, device=device)
    p_scale = torch.ones((1,), dtype=torch.float32, device=device)
    seed = make_uint64_scalar(1234, device)
    offset = make_uint64_scalar(5678, device)

    layout_q = "TND"
    layout_q_descale = "BSND"
    layout_kv = "TND"
    layout_out = "TND"
    metadata = quant_flash_attn_metadata(
        num_heads_q=q_heads,
        num_heads_kv=kv_heads,
        head_dim=head_dim,
        quant_mode=0,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=q_length,
        max_seqlen_kv=kv_length,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        layout_q=layout_q,
        layout_q_descale=layout_q_descale,
        layout_kv=layout_kv,
        layout_out=layout_out,
    )

    output, lse = quant_flash_attn(
        q,
        k,
        v,
        scale,
        scale,
        scale,
        quant_mode=0,
        p_scale=p_scale,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        metadata=metadata,
        softmax_scale=1.0 / math.sqrt(head_dim),
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        max_seqlen_q=q_length,
        max_seqlen_kv=kv_length,
        layout_q=layout_q,
        layout_q_descale=layout_q_descale,
        layout_kv=layout_kv,
        layout_out=layout_out,
        return_softmax_lse=False,
        dropout_p=0.5,
        seed=seed,
        offset=offset,
    )
    torch.npu.synchronize()

    assert output.shape == (q_tokens, q_heads, head_dim)
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output.float()).all().item()
    print(
        f"QuantFlashAttn HIF8 dropout example passed: "
        f"output={tuple(output.shape)}, lse={tuple(lse.shape)}"
    )


if __name__ == "__main__":
    main()
