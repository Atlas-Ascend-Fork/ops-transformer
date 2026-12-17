# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""Merge partial TopK results and Candidate blocks across K shards."""

from __future__ import annotations

import cannbotdsl as cbd
from cannbotdsl.tensor import make_pointer

from .quant_lightning_indexer_v2_common import (METADATA_ROWS, QUERY_TILE_ROWS, STREAM_TOPK_TRUNK_LEN, UINT16_ALL_BITS,
                                                WHOLE_CANDIDATE_TRUNK, WHOLE_TOKEN_TRUNK, _MergeBuffers, _MergeOptions,
                                                _MergeRows)
from .quant_lightning_indexer_v2_metadata_common import METADATA_FIELDS
from .quant_lightning_indexer_v2_topk import QliRadixTopKSelector, QliRadixTopKWorkspace


MAX_SHARDS_PER_MERGE_PASS = 36


class LdTopKSelector(QliRadixTopKSelector):
    advance_ld_output_slots = True

    def __init__(self, topk, workspace, splits, rank=None):
        self.ub_pool = workspace.ub_pool
        super().__init__(topk, workspace, rank=rank)
        self._init_ld_buffers(splits)


# 返回整行排序键覆盖的 K token 数，每个 Candidate 块键覆盖 8 个 token。
@cbd.jit
def _whole_score_limit(score_block: cbd.Constexpr):
    if cbd.const_expr(score_block == 1):
        return WHOLE_TOKEN_TRUNK
    return WHOLE_CANDIDATE_TRUNK * score_block


# K 分片可共享同一 GM 行的不同列时，最终阶段再按有效长度和 Candidate 条件选整行 TopK。
@cbd.jit
def _whole_score_layout(total_q, workspace_rows, work_rows: cbd.Constexpr, tokens, ld_enabled, return_values,
                        output_offset_address, enabled: cbd.Constexpr, score_block: cbd.Constexpr,
                        packed_k: cbd.Constexpr):
    if cbd.const_expr(enabled):
        # Each group has its own row interval, including padding for the two-row DMA.
        return (
            ld_enabled
            and 2 * total_q + work_rows <= workspace_rows
            and (packed_k or tokens <= _whole_score_limit(score_block))
            and return_values == 0
            and output_offset_address == 0
        )
    return False


class LdMergeStage:
    def __init__(self, topk, splits, rank=None):
        # The merge can stage several token shards in the same UB trunk.
        splits = max(splits, min(MAX_SHARDS_PER_MERGE_PASS, 8192 // topk))
        self.topk = topk if rank is None else rank
        self.topk_capacity = topk
        self.dynamic_rank = rank is not None
        self.splits = splits
        self.length = topk * splits
        if self.dynamic_rank:
            self.length = min(STREAM_TOPK_TRUNK_LEN, self.length)
        self._initialize_selector(splits)

    def _initialize_selector(self, splits):
        topk = self.topk_capacity
        rank = self.topk if self.dynamic_rank else None
        self.workspace = QliRadixTopKWorkspace(self.length, topk, merge_only=True)
        self.selector = LdTopKSelector(topk, self.workspace, splits, rank=rank)

    @cbd.jit
    def __call__(self, buffers: _MergeBuffers, rows_config: _MergeRows, options: _MergeOptions):
        partial_indices, partial_bits, indices, bits, metadata = buffers
        rows, fixed_q, cu_seqlens_q, workspace_stride, has_cu, fd = rows_config
        output_offset_address, need_values = options
        if metadata[fd, 0] != 0:
            batch_idx = cbd.dtypes.int64(metadata[fd, 1])
            begin = batch_idx * fixed_q
            if has_cu:
                begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
            marker = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
            offset = cbd.dtypes.int64(metadata[fd, 2])
            if marker >= 0:
                width = cbd.dtypes.int64(QUERY_TILE_ROWS)
                if marker > 0:
                    width = cbd.dtypes.int64(marker)
                offset = offset * width
            row_base = begin + offset
            workspace_begin = cbd.dtypes.int64(metadata[fd, 3])
            part_count = cbd.dtypes.int64(metadata[fd, 4])
            m_begin = cbd.dtypes.int64(metadata[fd, 5])
            m_end = m_begin + cbd.dtypes.int64(metadata[fd, 6])
            for m in cbd.range(m_begin, m_end, unroll=1):
                row = row_base + m
                output_offset = cbd.dtypes.int32(0)
                if output_offset_address != 0:
                    offsets = cbd.make_tensor(
                        make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(output_offset_address), cbd.MemLoc.GM),
                        cbd.make_layout((rows, 1), stride=(1, 1)),
                    )
                    output_offset = offsets[row, 0]
                # The first round starts empty. Later rounds reserve one slot for the carry.
                slots = self.length // self.topk
                rounds = max(1, (part_count + slots - 3) // (slots - 1))
                for pass_idx in cbd.range(rounds, unroll=1):
                    carry = cbd.dtypes.int64((1 if pass_idx > 0 else 0))
                    first = pass_idx * (slots - 1) + carry
                    count = min(part_count - first, slots - carry)
                    ld_idx_write = self.selector.ld_indices.next_write()
                    ld_bits_write = self.selector.ld_bits.next_write()
                    if first > 0:
                        # A depth-one carry slot is sized to the static capacity.
                        # The following partial rows overwrite the unused suffix.
                        cbd.mem_copy(cbd.from_tensor(ld_idx_write, layout=cbd.make_layout((1, self.topk_capacity))),
                                     self.selector.output_idx_stage.next_read())
                        cbd.mem_copy(cbd.from_tensor(ld_bits_write, layout=cbd.make_layout((1, self.topk_capacity))),
                                     self.selector.output_value_bits_stage.next_read())
                    if self.topk % 16 == 0:
                        # Parts for one query form a strided matrix of complete TopK rows.
                        source_row = (workspace_begin + first) * workspace_stride + m
                        src_layout = cbd.make_layout((count, self.topk), stride=(workspace_stride * self.topk, 1))
                        dst_layout = cbd.make_layout((count, self.topk), stride=(self.topk, 1))
                        cbd.mem_copy(cbd.from_tensor(ld_idx_write[0:, carry * self.topk :], layout=dst_layout),
                                     cbd.from_tensor(partial_indices[source_row:, 0:], layout=src_layout))
                        cbd.mem_copy(cbd.from_tensor(ld_bits_write[0:, carry * self.topk :], layout=dst_layout),
                                     cbd.from_tensor(partial_bits[source_row:, 0:], layout=src_layout))
                    else:
                        for part in cbd.range(0, count, unroll=1):
                            source_row = (
                                workspace_begin + first + part
                            ) * workspace_stride + m
                            # Packed row offsets are not DMA aligned; keep these copies on the scalar unit.
                            for element in cbd.range(self.topk, unroll=1):
                                destination = (part + carry) * self.topk + element
                                ld_idx_write[0, destination] = partial_indices[
                                    source_row, element
                                ]
                                ld_bits_write[0, destination] = partial_bits[
                                    source_row, element
                                ]
                    offset = cbd.dtypes.int32(output_offset if first + count == part_count else 0)
                    # Intermediate rounds emit into the UB output stages only;
                    # the final round drains to GM, so no GM write-read ordering
                    # is needed between rounds.
                    self.selector.merge_ld(
                        partial_indices,
                        partial_bits,
                        indices[row : row + 1, 0 : self.topk],
                        bits[row : row + 1, 0 : self.topk],
                        (count + carry) * self.topk,
                        offset,
                        True,
                        cbd.dtypes.int64(need_values if first + count == part_count else 1),
                        cbd.dtypes.int64((1 if first + count == part_count else 0)),
                    )


# Candidate LD selectors keep their independent 16K merge scratch layout.
CANDIDATE_LD_TRUNK_LEN = 16384


class CandidateQliRadixTopKSelector(QliRadixTopKSelector):
    """Select candidate blocks using 16K chunks and the candidate radix histogram."""

    def __init__(self, topk: int, workspace: QliRadixTopKWorkspace, rank=None):
        super().__init__(topk, workspace, trunk_len=CANDIDATE_LD_TRUNK_LEN, rank=rank)

    # 读取最终阈值，按大于和等于阈值两轮收集候选块索引。
    @cbd.jit
    def _candidate_collect_indices(self, sort_key, valid_len, tmp_idx, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            high_target = cbd.reg.vreinterpret_lanes(cbd.reg.vload_broadcast(high_target_carrier, 0, width="b16"),
                                                     cbd.dtypes.uint16)
            low_target = cbd.reg.vload_broadcast(tmp_idx, 0)
            kth = cbd.reg.vbitwise_or(cbd.reg.vshl(high_target, 8, mask=full16), low_target, mask=full16)
            self._collect_threshold_indices_vf(sort_key, valid_len, tmp_idx, kth)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _prepare_candidate_low_scan_vf(self, valid_len, histogram, tmp_idx, high_target_carrier):
        full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
        lane0 = cbd.reg.update_mask(1, elem_bits=16)[0]
        zero16 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        one16 = cbd.reg.vdups(1, cbd.dtypes.uint16, mask=full16)
        bottom_k = valid_len - self.topk + 1
        high_target = cbd.reg.vreinterpret_lanes(cbd.reg.vload_broadcast(high_target_carrier, 0, width="b16"),
                                                 cbd.dtypes.uint16)
        high_target8 = cbd.reg.vreinterpret_lanes(cbd.reg.vload_broadcast(high_target_carrier, 0, width="b8"),
                                                  cbd.dtypes.uint8)
        prev = cbd.reg.vsub(high_target, one16, mask=full16)
        is_zero = cbd.reg.veqs(high_target, 0, mask=full16)
        prev = cbd.reg.vselect(zero16, prev, cond_mask=is_zero)
        prev_count = zero16
        for base in cbd.range_constexpr(0, 256, 128):
            hv = cbd.reg.vload(histogram, base)
            idx = cbd.reg.varange(base, cbd.dtypes.uint16)
            at_prev = cbd.reg.veq(idx, prev, mask=full16)
            picked = cbd.reg.vselect(hv, zero16, cond_mask=at_prev)
            prev_count = cbd.reg.vadd(prev_count, cbd.reg.vreduce_max(picked, mask=full16), mask=full16)
        prev_count = cbd.reg.vselect(zero16, prev_count, cond_mask=is_zero)
        next_k = cbd.reg.vsub(cbd.reg.vdups(bottom_k, cbd.dtypes.uint16, mask=full16), prev_count, mask=full16)
        cbd.reg.vstore(tmp_idx, 0, next_k, lane0)
        return (full16, high_target8)

    @cbd.jit
    def _candidate_high_threshold(self, valid_len, histogram, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            lane0 = cbd.reg.update_mask(1, elem_bits=16)[0]
            bottom_k = valid_len - self.topk + 1
            all_ones = cbd.reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
            hist0 = cbd.reg.vload(histogram, 0)
            hist1 = cbd.reg.vload(histogram, 128)
            candidate0 = cbd.reg.vselect(cbd.reg.varange(0, cbd.dtypes.uint16), all_ones,
                                         cond_mask=cbd.reg.vges(hist0, bottom_k, mask=full16))
            candidate1 = cbd.reg.vselect(cbd.reg.varange(128, cbd.dtypes.uint16), all_ones,
                                         cond_mask=cbd.reg.vges(hist1, bottom_k, mask=full16))
            high_target = cbd.reg.vmin(cbd.reg.vreduce_min(candidate0, mask=full16),
                                       cbd.reg.vreduce_min(candidate1, mask=full16), mask=lane0)
            cbd.reg.vstore(
                high_target_carrier,
                0,
                cbd.reg.vreinterpret(cbd.reg.vunpack(high_target, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32),
                cbd.reg.update_mask(1, elem_bits=32)[0],
            )
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _candidate_low_threshold(self, tmp_idx, histogram):
        with cbd.vf(mode="simd"):
            full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            lane0 = cbd.reg.update_mask(1, elem_bits=16)[0]
            next_k = cbd.reg.vload_broadcast(tmp_idx, 0)
            all_ones = cbd.reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
            hist0 = cbd.reg.vload(histogram, 0)
            hist1 = cbd.reg.vload(histogram, 128)
            candidate0 = cbd.reg.vselect(cbd.reg.varange(0, cbd.dtypes.uint16), all_ones,
                                         cond_mask=cbd.reg.vge(hist0, next_k, mask=full16))
            candidate1 = cbd.reg.vselect(cbd.reg.varange(128, cbd.dtypes.uint16), all_ones,
                                         cond_mask=cbd.reg.vge(hist1, next_k, mask=full16))
            low_target = cbd.reg.vmin(cbd.reg.vreduce_min(candidate0, mask=full16),
                                      cbd.reg.vreduce_min(candidate1, mask=full16), mask=lane0)
            cbd.reg.vstore(tmp_idx, 0, low_target, lane0)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _prepare_trunk_keys(self, gm_keys, history, merge, source_offset, history_prefix, length):
        copied = ((length + 127) // 128) * 128
        merge_slot = merge.next_write()
        cbd.mem_copy(cbd.from_tensor(merge_slot[0:, history_prefix:], layout=cbd.make_layout((1, copied))),
                     gm_keys[0:1, source_offset : source_offset + copied])
        with cbd.vf(mode="simd"):
            mask = cbd.reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range(history_prefix // 128, unroll=1):
                cbd.reg.vstore(merge_slot, chunk * 128, cbd.reg.vload(history, chunk * 128), mask)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _find_indices(self, sort_key, valid_len, tmp_idx):
        # Candidate LD uses two histogram accumulators; the base selector works entirely in registers.
        histogram = self.workspace.histogram
        high_target_carrier = self.workspace.high_target_carrier
        with cbd.vf(mode="simd"):
            full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            h0a = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            h1a = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            h0b = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            h1b = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range(0, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = cbd.reg.update_mask(valid_count, elem_bits=8)[0]
                _, high = cbd.reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                h0a = cbd.reg.vhistogram_accumulate(h0a, high, mask=mask8, bin=0)
                h1a = cbd.reg.vhistogram_accumulate(h1a, high, mask=mask8, bin=1)
            for chunk in cbd.range(1, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = cbd.reg.update_mask(valid_count, elem_bits=8)[0]
                _, high = cbd.reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                h0b = cbd.reg.vhistogram_accumulate(h0b, high, mask=mask8, bin=0)
                h1b = cbd.reg.vhistogram_accumulate(h1b, high, mask=mask8, bin=1)
            histogram_low_reg = cbd.reg.vadd(h0a, h0b, mask=full16)
            histogram_high_reg = cbd.reg.vadd(h1a, h1b, mask=full16)
            cbd.reg.vstore(histogram, 0, histogram_low_reg, full16)
            cbd.reg.vstore(histogram, 128, histogram_high_reg, full16)
            cbd.reg.vmem_bar("vst_vld")

        self._candidate_high_threshold(valid_len, histogram, high_target_carrier)

        with cbd.vf(mode="simd"):
            full16, high_target8 = self._prepare_candidate_low_scan_vf(valid_len, histogram, tmp_idx,
                                                                       high_target_carrier)

            l0a = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l1a = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l0b = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l1b = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range(0, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = cbd.reg.update_mask(valid_count, elem_bits=8)[0]
                low, high = cbd.reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                eq_high = cbd.reg.veq(high, high_target8, mask=mask8)
                l0a = cbd.reg.vhistogram_accumulate(l0a, low, mask=eq_high, bin=0)
                l1a = cbd.reg.vhistogram_accumulate(l1a, low, mask=eq_high, bin=1)
            for chunk in cbd.range(1, (valid_len + 255) // 256, 2, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = cbd.reg.update_mask(valid_count, elem_bits=8)[0]
                low, high = cbd.reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                eq_high = cbd.reg.veq(high, high_target8, mask=mask8)
                l0b = cbd.reg.vhistogram_accumulate(l0b, low, mask=eq_high, bin=0)
                l1b = cbd.reg.vhistogram_accumulate(l1b, low, mask=eq_high, bin=1)
            l0 = cbd.reg.vadd(l0a, l0b, mask=full16)
            l1 = cbd.reg.vadd(l1a, l1b, mask=full16)
            cbd.reg.vstore(histogram, 0, l0, full16)
            cbd.reg.vstore(histogram, 128, l1, full16)
            cbd.reg.vmem_bar("vst_vld")

        self._candidate_low_threshold(tmp_idx, histogram)

        self._candidate_collect_indices(sort_key, valid_len, tmp_idx, high_target_carrier)

    @cbd.jit
    def select_row(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count, gm_sparse_indices: cbd.Tensor,
                   gm_selected_value_bits: cbd.Tensor, index_base, need_values=1):
        single_trunk = total_tokens >= self.topk and total_tokens <= self.trunk_len
        if need_values == 0 and single_trunk:
            merge_key = self.workspace.merge_key
            self._prepare_trunk_keys(gm_sort_key, self.workspace.history_key, merge_key, cbd.dtypes.int64(0),
                                     cbd.dtypes.int64(0), total_tokens)
            self._find_indices(merge_key.next_read(), total_tokens, self.workspace.tmp_idx)
            out = self.output_idx_stage.next_write()
            tmp = self.workspace.tmp_idx
            with cbd.vf(mode="simd"):
                self._emit_indices_only_vf(tmp, out, output_valid_count, index_base)
                cbd.reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        elif need_values != 0 and single_trunk:
            self._select_row_single_trunk(gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices,
                                          gm_selected_value_bits, index_base)
        else:
            self._select_row_by_trunks(gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices,
                                       gm_selected_value_bits, index_base)


class CandidateLdTopKSelector(CandidateQliRadixTopKSelector):
    advance_ld_output_slots = False

    def __init__(self, topk, workspace, splits, rank=None):
        self.ub_pool = workspace.ub_pool
        super().__init__(topk, workspace, rank=rank)
        self._init_ld_buffers(splits)


class CandidateLdMergeStage(LdMergeStage):
    def _initialize_selector(self, splits):
        topk = self.topk_capacity
        rank = self.topk if self.dynamic_rank else None
        self.workspace = QliRadixTopKWorkspace(CANDIDATE_LD_TRUNK_LEN, topk, merge_only=True)
        self.selector = CandidateLdTopKSelector(topk, self.workspace, splits, rank=rank)
