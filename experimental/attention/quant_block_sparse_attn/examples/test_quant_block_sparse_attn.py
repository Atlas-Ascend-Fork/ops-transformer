# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""QuantBlockSparseAttn 算子调用示例。

前置条件：按 ../torch_ops_extension/build_and_install.sh 构建并安装
torch_ops_extension（提供 torch.ops.custom.npu_quant_block_sparse_attn 系列）。

运行：python3 test_quant_block_sparse_attn.py
"""

import torch
import torch_npu
import custom_ops  # noqa: F401  副作用导入：注册 torch.ops.custom 系列

torch_npu.npu.set_device(0)
device = torch.device("npu:0")

B, N1, N2 = 1, 1, 1
S1, S2 = 128, 128
D = D_v = 128
pa_block_size = 128  # PA KV Cache 物理 block 大小
sparse_q_block_size = 128  # Query 方向稀疏 block 大小
sparse_kv_block_size = 128  # KV 方向稀疏 block 大小
num_blocks = 1
head_dim = D
layout_q = "TND"
layout_kv = "PA_BNBD"
layout_sparse_indices = "B_N_Qb_Kb"
quant_mode = 1
mask_mode = 0

num_kv_heads = N2
key_segment = num_kv_heads * pa_block_size * head_dim
value_segment = num_kv_heads * pa_block_size * head_dim
k_descale_segment = num_kv_heads * pa_block_size * 4
block_stride = key_segment + value_segment + k_descale_segment
storage = torch.empty(num_blocks * block_stride, dtype=torch.uint8)


def make_kv_views(storage):
    """按 PA_BNBD 布局从同一块存储上切出 key/value/k_descale 三个视图。"""
    key_stride = (block_stride, pa_block_size * head_dim, head_dim, 1)
    k_descale_stride = (block_stride // 4, pa_block_size, 1, 1)

    fp8_storage = storage.view(torch.float8_e4m3fn)
    key = torch.as_strided(
        fp8_storage,
        (num_blocks, num_kv_heads, pa_block_size, head_dim),
        key_stride,
        0,
    )
    value = torch.as_strided(
        fp8_storage,
        (num_blocks, num_kv_heads, pa_block_size, D_v),
        key_stride,
        key_segment,
    )
    fp32_storage = storage.view(torch.float32)
    k_descale = torch.as_strided(
        fp32_storage,
        (num_blocks, num_kv_heads, pa_block_size, 1),
        k_descale_stride,
        (key_segment + value_segment) // 4,
    )
    return key, value, k_descale


key_cpu, value_cpu, k_descale_cpu = make_kv_views(storage)
key_cpu.fill_(1)
value_cpu.fill_(1)
k_descale_cpu.fill_(1.0)
storage = storage.to(device)
key, value, k_descale = make_kv_views(storage)

query = torch.ones((S1, N1, D), dtype=torch.float32).to(torch.float8_e4m3fn).to(device)
q_descale = torch.ones((S1, N1), dtype=torch.float32, device=device)
v_descale = torch.ones((N2,), dtype=torch.float32, device=device)
p_scale = torch.ones((1,), dtype=torch.float32, device=device)
sparse_indices = torch.tensor([[[[0]]]], dtype=torch.int32, device=device)
sparse_seq_len = torch.ones(
    (B, N1, S1 // sparse_q_block_size), dtype=torch.int32, device=device
)
cu_seqlens_q = torch.tensor([0, S1], dtype=torch.int32, device=device)
seqused_kv = torch.tensor([S2], dtype=torch.int32, device=device)
block_table = torch.zeros((B, num_blocks), dtype=torch.int32, device=device)

metadata = torch.ops.custom.npu_quant_block_sparse_attn_metadata(
    sparse_seq_len,
    N1,
    N2,
    head_dim,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=seqused_kv,
    batch_size=B,
    sparse_block_size_q=sparse_q_block_size,
    sparse_block_size_k=sparse_kv_block_size,
    quant_mode=quant_mode,
    mask_mode=mask_mode,
    layout_q=layout_q,
    layout_kv=layout_kv,
    layout_sparse_indices=layout_sparse_indices,
)

attn_out, softmax_lse = torch.ops.custom.npu_quant_block_sparse_attn(
    query,
    key,
    value,
    q_descale,
    k_descale,
    v_descale,
    p_scale,
    sparse_indices,
    sparse_seq_len,
    None,
    1.0 / (D**0.5),
    sparse_q_block_size,
    sparse_kv_block_size,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=seqused_kv,
    block_table=block_table,
    metadata=metadata,
    layout_kv=layout_kv,
    layout_q=layout_q,
    layout_sparse_indices=layout_sparse_indices,
    layout_out="TND",
    quant_mode=quant_mode,
    mask_mode=mask_mode,
    return_softmax_lse=True,
)

torch_npu.npu.synchronize()
print(f"attention_out: shape={tuple(attn_out.shape)}, dtype={attn_out.dtype}")
print(f"softmax_lse: shape={tuple(softmax_lse.shape)}, dtype={softmax_lse.dtype}")
