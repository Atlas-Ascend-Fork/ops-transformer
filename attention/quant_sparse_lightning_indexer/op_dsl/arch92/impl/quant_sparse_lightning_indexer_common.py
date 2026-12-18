# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""QSLI 的静态几何参数、metadata 字段和容量计算。"""

from __future__ import annotations


TILE_M = 32
TILE_N = 512
LOGICAL_D = 128
PACKED_D = LOGICAL_D // 2
N1 = 32
N2 = 1
CANDIDATE_BLOCK_SIZE = 8
CANDIDATE_CAPACITY = 2048
BF16_NEG_INF_BITS = 0xFF80
CANDIDATE_BLOCKS_PER_TILE = TILE_N // CANDIDATE_BLOCK_SIZE
CANDIDATE_BLOCKS_PER_HALF = CANDIDATE_BLOCKS_PER_TILE // 2
STAGING_DEPTH = 4
# Cross-core sync ids 0..4 are reserved by the runtime/Channel lowering.
# Keep the explicit GM staging handshakes in the validated user range.
VECTOR0_READY_ID = 6
TOPK_TRUNK_LEN = 16384
A6_MAX_CUBE_WORKERS = 80
A6_UB_LIMIT_BYTES = 376 * 1024
HALVES_PER_TILE = 2
MAX_PARTIALS_PER_WORKER = 2

# 每个 8-token 候选块：K 为 8×64B，E8M0 scale 为 8×4B。
SCALE_GROUP_SIZE = 32
SCALE_BYTES_PER_TOKEN = LOGICAL_D // SCALE_GROUP_SIZE
KEY_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * PACKED_D
SCALE_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * SCALE_BYTES_PER_TOKEN
PACKED_BLOCK_BYTES = KEY_BLOCK_BYTES + SCALE_BLOCK_BYTES
# 成对 DMA 的源行间隔字段为 39 bit，数值单位为字节。
MAX_COPY_SOURCE_GAP_BYTES = (1 << 39) - 1
# 32 位地址向量路径使用有符号字节偏移，超过范围改用 64 位地址。
MAX_PACKED_ADDRESS32_BYTES = 1 << 31
V0_BUFFER_COUNT = 2
PA_TABLE_CACHE_ENTRIES = 2048  # 页表 UB 缓存项数；更大页表沿用逐项读取路径。
PA_BLOCK_ALIGNMENT = 16
MAX_PA_BLOCK_SIZE = 1024
MAX_MERGE_PARTS = 8  # 单次 TopK 归并可容纳的分片数，不限制实际 LD 分片数。
METADATA_FIELDS = 8
A6_METADATA_ELEMENTS = 2048
A6_LI_RECORD_START = 1
A6_METADATA_AIC_INDEX = 0
A6_METADATA_AIV_INDEX = 1


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def uses_a6_qsli_layout():
    from cannbotdsl.core.toolchain.ascendc import resolve_npu_arch

    return resolve_npu_arch() == "dav-9201"


def validate_a6_ub_budget(topk_capacity, candidate_capacity, *, paged):
    # LI and LD reuse UB after the barrier. Align each buffer independently.
    history = ceil_div(topk_capacity, 256) * 256
    radix_length = ceil_div(history + TOPK_TRUNK_LEN, 128) * 128
    shared = (512, 256, topk_capacity * 4, topk_capacity * 2)
    li = shared + (
        TILE_M * 2 * TILE_N * 2,
        *([CANDIDATE_BLOCKS_PER_HALF * PACKED_BLOCK_BYTES] * V0_BUFFER_COUNT),
        CANDIDATE_CAPACITY * 4,  # PA/TND pair permutation
        N1 * 4,
        N1 * 2,
        TOPK_TRUNK_LEN * 2,
        CANDIDATE_CAPACITY * 4,
        TILE_N * 2,
        radix_length * 2,
        8 * 4,
        (ceil_div(candidate_capacity, 64) * 64 + 64) * 4,)
    if paged:
        li += (CANDIDATE_CAPACITY * 4, CANDIDATE_CAPACITY * 8, PA_TABLE_CACHE_ENTRIES * 4)
    ld_length = ceil_div(min(TOPK_TRUNK_LEN, MAX_MERGE_PARTS * topk_capacity), 128) * 128
    ld = shared + (radix_length * 2, radix_length * 2, ld_length * 4, ld_length * 2)
    for stage, buffers in (("LI", li), ("LD", ld)):
        used = sum(ceil_div(size, 512) * 512 for size in buffers)
        if used > A6_UB_LIMIT_BYTES:
            raise ValueError(
                f"A6 QSLI {stage} requires {used} bytes of UB, limit is {A6_UB_LIMIT_BYTES}")
