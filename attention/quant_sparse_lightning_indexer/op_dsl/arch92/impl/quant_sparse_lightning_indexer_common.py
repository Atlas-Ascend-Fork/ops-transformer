# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""QSLI 的切块参数、分核信息和工作区布局。"""

from __future__ import annotations


TILE_M = 32
TILE_N = 512
LOGICAL_D = 128
PACKED_D = LOGICAL_D // 2
N1 = 32
N2 = 1
CANDIDATE_BLOCK_SIZE = 8
CANDIDATE_CAPACITY = 2048
MAX_TOPK = 8192
TOPK_CAPACITIES = (512, 2048, MAX_TOPK)
MAX_CMP_RATIO = 128
MXFP4_QUANT_MODE = 5
INT32_CAPACITY = 1 << 31  # 非负 int32 值域的开上界。
BF16_NEG_INF_BITS = 0xFF80
CANDIDATE_BLOCKS_PER_TILE = TILE_N // CANDIDATE_BLOCK_SIZE
STAGING_DEPTH = 4
# Cross-core sync ids 0..4 are reserved by the runtime/Channel lowering.
# Keep the explicit GM staging handshakes in the validated user range.
VECTOR0_READY_ID = 6
TOPK_TRUNK_LEN = 16384
A6_MAX_CUBE_WORKERS = 80
MAX_PARTIALS_PER_WORKER = 2

# 每个 8-token 候选块：K 为 8×64B，E8M0 scale 为 8×4B。
SCALE_GROUP_SIZE = 32
SCALE_BYTES_PER_TOKEN = LOGICAL_D // SCALE_GROUP_SIZE
KEY_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * PACKED_D
SCALE_BLOCK_BYTES = CANDIDATE_BLOCK_SIZE * SCALE_BYTES_PER_TOKEN
PACKED_BLOCK_BYTES = KEY_BLOCK_BYTES + SCALE_BLOCK_BYTES
# GM 依次存放中转 K、中转 scale、LD 分片索引和分数。K 和 scale 分别供 Cube 搬入 L1。
STAGING_ROWS = A6_MAX_CUBE_WORKERS * STAGING_DEPTH * TILE_N
STAGING_SCALE_OFFSET = STAGING_ROWS * PACKED_D
PARTIAL_INDEX_OFFSET = STAGING_SCALE_OFFSET + STAGING_ROWS * SCALE_BYTES_PER_TOKEN
INDEX_BYTES = 4
VALUE_BYTES = 2
GATHER_ALIGNMENT = 32
# 32 位地址向量路径使用有符号字节偏移，超过范围改用 64 位地址。
MAX_PACKED_ADDRESS32_BYTES = INT32_CAPACITY
V0_BUFFER_COUNT = 2
QK_BUFFER_COUNT = 2
PA_TABLE_CACHE_ENTRIES = 2048  # 页表 UB 缓存项数；更大页表沿用逐项读取路径。
PA_BLOCK_ALIGNMENT = 16
MAX_PA_BLOCK_SIZE = 1024
MAX_MERGE_PARTS = 8  # 单次 TopK 归并可容纳的分片数，不限制实际 LD 分片数。
METADATA_FIELDS = 8
A6_METADATA_ELEMENTS = 2048
A6_LI_RECORD_START = 1
A6_METADATA_AIC_INDEX = 0
A6_METADATA_AIV_INDEX = 1


def _ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def _get_worker_count(platform):
    """LI 和 LD 共享调度表，每个 Cube 核对应一个 Vector 核。"""
    workers = int(platform.cube_core_num)
    if not 1 <= workers <= A6_MAX_CUBE_WORKERS:
        raise RuntimeError(
            f"Unsupported Cube core count {workers}; LI metadata supports 1..{A6_MAX_CUBE_WORKERS}")
    if int(platform.vector_core_num) != workers:
        raise RuntimeError("A6 QSLI requires one Vector core per Cube core")
    return workers
