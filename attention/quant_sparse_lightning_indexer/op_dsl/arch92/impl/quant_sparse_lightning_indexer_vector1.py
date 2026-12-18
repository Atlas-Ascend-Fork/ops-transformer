# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""候选可见计数、按 head 评分、排序键编码及候选行映射。"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg

from .quant_sparse_lightning_indexer_common import (
    CANDIDATE_BLOCKS_PER_HALF,
    CANDIDATE_BLOCKS_PER_TILE,
    CANDIDATE_BLOCK_SIZE,
    CANDIDATE_CAPACITY,
    N1,
    TILE_N,
    TOPK_TRUNK_LEN,
    ceil_div,)


@cbd.jit
def _encode_score_key(score, valid, mask):
    value = reg.vadd(score, reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask), mask=mask)
    bits = reg.vreinterpret(value, cbd.dtypes.uint16)
    sign = reg.vbitwise_and(bits, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask), mask=mask)
    negative = reg.veqs(sign, 0x8000, mask=mask)
    positive_key = reg.vbitwise_xor(bits, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask), mask=mask)
    negative_key = reg.vbitwise_xor(bits, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask), mask=mask)
    keys = reg.vselect(negative_key, positive_key, cond_mask=negative)
    keys = reg.vselect(
        keys, reg.vdups(0, cbd.dtypes.uint16, mask=mask), cond_mask=reg.veqs(valid, 1, mask=mask))
    return keys


@cbd.jit
def _visible_block_counts(ids, positions, valid_s2, candidate_length, candidate_begin, candidate_end, mask):
    count = reg.vsub(reg.vdups(valid_s2, cbd.dtypes.int32, mask=mask),
                     reg.vmuls(ids, CANDIDATE_BLOCK_SIZE, mask=mask), mask=mask)
    count = reg.vmins(reg.vmaxs(count, 0, mask=mask), CANDIDATE_BLOCK_SIZE, mask=mask)
    count = reg.vselect(
        count,
        reg.vdups(0, cbd.dtypes.int32, mask=mask),
        cond_mask=reg.mask_and(
            reg.vlts(positions, candidate_length, mask=mask),
            reg.mask_and(reg.vges(positions, candidate_begin, mask=mask),
                         reg.vlts(positions, candidate_end, mask=mask), exec_mask=mask),
            exec_mask=mask,),)
    return count


@cbd.jit
def _store_half_scores(score0, score1, pair_swaps, valid, keys, candidate_base, mask_base, score_base, full32,
                       mask16):
    word_lane = reg.varange(0, cbd.dtypes.uint32)
    local_block = reg.vshr(word_lane, 2, mask=full32)
    block0 = reg.vadds(local_block, cbd.dtypes.uint32(candidate_base), mask=full32)
    block1 = reg.vadds(block0, 16, mask=full32)
    perm0 = reg.vbitwise_xor(word_lane, reg.vgather(pair_swaps, block0, mask=full32), mask=full32)
    perm1 = reg.vbitwise_xor(word_lane, reg.vgather(pair_swaps, block1, mask=full32), mask=full32)
    score0 = reg.vreinterpret_lanes(
        reg.vgather_reg(reg.vreinterpret_lanes(score0, cbd.dtypes.uint32), perm0), cbd.dtypes.bfloat16)
    score1 = reg.vreinterpret_lanes(
        reg.vgather_reg(reg.vreinterpret_lanes(score1, cbd.dtypes.uint32), perm1), cbd.dtypes.bfloat16)
    keys0 = _encode_score_key(score0, reg.vload(valid, mask_base), mask16)
    keys1 = _encode_score_key(score1, reg.vload(valid, mask_base + 128), mask16)
    reg.vstore(keys, score_base, keys0, mask16)
    reg.vstore(keys, score_base + 128, keys1, mask16)


class QsliVector1:
    """Compute the one-query QSLI score row and its logical token payload."""

    def __init__(self, n1):
        self.n1 = n1
        self.weight_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((1, N1)))
        self.weight_bf16 = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.bfloat16, cbd.make_layout((N1,)))
        self.key_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, TOPK_TRUNK_LEN)))
        self.valid_counts = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((CANDIDATE_CAPACITY,)))
        self.valid_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((TILE_N,)))

    @cbd.jit
    def load_weights(self, weights, task_query_row):
        cbd.mem_copy(
            self.weight_ub[0:1, 0 : self.n1], weights[task_query_row : task_query_row + 1, 0 : self.n1])
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(self.n1, elem_bits=32)[0]
            value = reg.vcast(reg.vload(self.weight_ub, 0), cbd.dtypes.bfloat16, mask=mask,
                              reg_layout=reg.RegLayout.ZERO)
            packed = reg.vpack(
                reg.vreinterpret_lanes(value, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
            reg.vstore(self.weight_bf16, 0, reg.vreinterpret(packed, cbd.dtypes.bfloat16),
                       reg.update_mask(self.n1, elem_bits=16)[0])
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def score_tile(self, qk_handoff, candidate_tile, workspace_tile, pair_swaps):
        candidate_base = candidate_tile * CANDIDATE_BLOCKS_PER_TILE
        score_base = workspace_tile * TILE_N
        with cbd.vf(mode="simd"):
            full32 = reg.full_mask()
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            half16 = reg.update_mask(64, elem_bits=16)[0]
            one32 = reg.vdups(1, cbd.dtypes.uint32, mask=full32)
            zero32 = reg.vdups(0, cbd.dtypes.uint32, mask=full32)
            for half in cbd.range(TILE_N // 64, unroll=1):
                lane = reg.varange(half * 64, cbd.dtypes.uint32)
                offset = reg.vbitwise_and(
                    lane, reg.vdups(7, cbd.dtypes.uint32, mask=full32), mask=full32)
                counts = reg.vload_broadcast(self.valid_counts,
                                             candidate_tile * CANDIDATE_BLOCKS_PER_TILE + cbd.dtypes.int64(half) * 8,
                                             mode="datablock")
                valid = reg.vselect(one32, zero32, cond_mask=reg.vlt(offset, counts, mask=full32))
                reg.vstore(
                    self.valid_ub, half * 64, reg.vpack(valid, cbd.dtypes.uint16, part="lower"), half16)
            reg.vmem_bar("vst_vld")
            # Share each head weight across all 512 columns; preserve BF16 reduction order.
            score0 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            score1 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            score2 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            score3 = reg.vdups(0.0, cbd.dtypes.bfloat16, mask=mask16)
            for head in cbd.range(cbd.dtypes.int32(self.n1), unroll=1):
                weight = reg.vload_broadcast(self.weight_bf16, head)
                base = head * TILE_N
                q0 = reg.vmaxs(reg.vload(qk_handoff, base), 0.0, mask=mask16)
                q1 = reg.vmaxs(reg.vload(qk_handoff, base + 128), 0.0, mask=mask16)
                q2 = reg.vmaxs(reg.vload(qk_handoff, base + 256), 0.0, mask=mask16)
                q3 = reg.vmaxs(reg.vload(qk_handoff, base + 384), 0.0, mask=mask16)
                score0 = reg.vmadd(q0, weight, score0, mask=mask16)
                score1 = reg.vmadd(q1, weight, score1, mask=mask16)
                score2 = reg.vmadd(q2, weight, score2, mask=mask16)
                score3 = reg.vmadd(q3, weight, score3, mask=mask16)
            _store_half_scores(score0, score1, pair_swaps, self.valid_ub, self.key_ub, candidate_base, 0,
                               score_base, full32, mask16)
            _store_half_scores(score2, score3, pair_swaps, self.valid_ub, self.key_ub,
                               candidate_base + CANDIDATE_BLOCKS_PER_HALF, TILE_N // 2, score_base + TILE_N // 2,
                               full32, mask16)
            reg.vmem_bar("vst_vld")


class QsliPositionMapper:
    """Map compact TopK positions back to sparse logical token indices."""

    def __init__(self, topk, candidate_capacity, output_ub):
        self.topk = topk
        self.candidate_capacity = int(candidate_capacity)
        self.count_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((8,)))
        # Reserve padding for full-register accesses at the end of the row.
        self.candidate_ub = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((self.candidate_capacity,)),
                                       physical_layout=cbd.make_layout((ceil_div(self.candidate_capacity,
                                           64) * 64 + 64,)))
        # Map selected positions in place after each chunk has been loaded.
        self.output_ub = output_ub

    @cbd.jit
    def count_visible(self, candidate_block_indices, query_row, candidate_length, valid_s2, candidate_begin,
                      candidate_end, valid_counts):
        cbd.mem_copy(
            self.candidate_ub,
            cbd.tile_slice(
                candidate_block_indices[query_row:, 0:, 0:], (self.candidate_capacity,), (0,)),)
        with cbd.vf(mode="simd"):
            mask = reg.update_mask(64, elem_bits=32)[0]
            total = reg.vdups(0, cbd.dtypes.int32, mask=mask)
            for chunk in cbd.range(candidate_begin // 64, (candidate_end + 63) // 64, unroll=1):
                ids = reg.vload(self.candidate_ub, chunk * 64)
                count = _visible_block_counts(ids, reg.varange(chunk * 64, cbd.dtypes.int32), valid_s2,
                                              candidate_length, candidate_begin, candidate_end, mask)
                reg.vstore(valid_counts, chunk * 64, count, mask)
                total = reg.vadd(total, count, mask=mask)
            reg.vstore(
                self.count_ub, 0, reg.vreduce_sum(total, mask=mask), reg.update_mask(1, elem_bits=32)[0])
            reg.vmem_bar("vst_vld")
        # Publish now; consume only when local TopK needs the scalar count.
        cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, 0)

    @cbd.jit
    def read_count(self):
        cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, 0)
        return cbd.dtypes.int32(self.count_ub[0])

    @cbd.jit
    def write_logical_indices(self, selected_positions, output_indices, valid_count, output_idx_offset,
                              position_base):
        # count_visible retains this row in private UB through the TopK write.
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask = reg.update_mask(count, elem_bits=32)[0]
                position = reg.vreinterpret(reg.vload(selected_positions, chunk * 64), cbd.dtypes.uint32)
                valid = reg.vlts(reg.varange(chunk * 64, cbd.dtypes.uint32), valid_count, mask=mask)
                # Raw TopK emits -1 positions after valid_count.  Sanitize
                # those lanes before vgather; masking only the final store is
                # too late because uint32(-1) would address beyond candidate_ub.
                position = reg.vselect(reg.vadds(position, position_base, mask=mask),
                                       reg.vdups(0, cbd.dtypes.uint32, mask=mask), cond_mask=valid)
                block_position = reg.vshr(position, 3, mask=mask)
                block_id = reg.vgather(self.candidate_ub, block_position, mask=mask)
                logical_index = reg.vadd(
                    reg.vmuls(block_id, CANDIDATE_BLOCK_SIZE, mask=mask),
                    reg.vreinterpret(
                        reg.vbitwise_and(position,
                                         reg.vdups(CANDIDATE_BLOCK_SIZE - 1, cbd.dtypes.uint32, mask=mask),
                                         mask=mask),
                        cbd.dtypes.int32,),
                    mask=mask,)
                logical_index = reg.vadds(logical_index, output_idx_offset, mask=mask)
                reg.vstore(
                    self.output_ub,
                    chunk * 64,
                    reg.vselect(
                        logical_index, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid),
                    mask,)
            reg.vmem_bar("vst_vld")

        cbd.mem_copy(output_indices, self.output_ub[0:1, 0 : self.topk])
