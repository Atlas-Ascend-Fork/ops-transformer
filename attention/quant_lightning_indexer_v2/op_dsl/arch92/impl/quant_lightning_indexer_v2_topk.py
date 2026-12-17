# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""Shared radix selection and TopK row writers."""

from __future__ import annotations

import inspect
from typing import NamedTuple

import cannbotdsl as cbd

from .quant_lightning_indexer_v2_common import (CACHED_TOPK_COUNT, DMA_TOPK_SELECT_TOPK, METADATA_ROWS,
                                                PIPELINED_HISTOGRAM_UB_OFFSET, QK_ROW_BYTES, QUERY_TILE_ROWS,
                                                STREAM_TOPK_TRUNK_LEN, TOPK_HISTOGRAM_UB_OFFSET, UB_ALIGNMENT_BYTES,
                                                UINT16_ALL_BITS, _MergeRows, _QliSequences, _RunnerConfig, _UbPool,
                                                _decode_bf16_sort_key, _encode_bf16_sort_key, _ub_buffer,
                                                _ub_ring_buffer, ceil_div)
from .quant_lightning_indexer_v2_metadata_common import METADATA_FIELDS


# Support both the split cursor/selection API and the fused masked store.
if "mask" in inspect.signature(cbd.reg.vsqueeze_and_storeunalign_init).parameters:
    _begin_compaction = cbd.reg.vstore_unalign_begin

    def _store_compacted(dst, offset, value, cursor, *, mask):
        selected = cbd.reg.vsqueeze_and_storeunalign_init(value, mask=mask)
        cbd.reg.vsqueeze_and_storeunalign(dst, offset, selected, cursor)
else:
    _begin_compaction = cbd.reg.vsqueeze_and_storeunalign_init
    _store_compacted = cbd.reg.vsqueeze_and_storeunalign


BF16_NEG_INF_BITS = 0xFF80


TOPK_TARGET_UB_OFFSET = TOPK_HISTOGRAM_UB_OFFSET + 512


PIPELINED_TOPK_TRUNK_LEN = 26624
CANDIDATE_HISTOGRAM_UB_OFFSET = 114 * 1024


class TopKPlan(NamedTuple):
    trunk_len: int
    capacity: int
    pipelined: bool
    histogram: tuple[int, int]
    dma_enabled: bool


def make_topk_plan(config: _RunnerConfig, dynamic_topk: bool) -> TopKPlan:
    """Choose UB partitions and available selectors before lowering the device kernel."""
    topk = config.topk
    candidate = config.candidate_enabled
    capacity = max(topk, config.candidate_topk if candidate else 1)
    pipelined = not candidate and topk == CACHED_TOPK_COUNT and not dynamic_topk
    dma_enabled = topk == DMA_TOPK_SELECT_TOPK and (pipelined or candidate)
    trunk_len = PIPELINED_TOPK_TRUNK_LEN if pipelined else STREAM_TOPK_TRUNK_LEN
    hist_start = PIPELINED_HISTOGRAM_UB_OFFSET if pipelined else CANDIDATE_HISTOGRAM_UB_OFFSET
    hist_end = hist_start + QUERY_TILE_ROWS * QK_ROW_BYTES
    if candidate:
        # The 8K sparse history shares UB with independent Candidate output stages.
        if ceil_div(topk, 256) * 256 == 8192:
            trunk_len = STREAM_TOPK_TRUNK_LEN // 2
        # Use a single radix pass only when the history and both output stages fit around the live histogram.
        history = ceil_div(capacity, 256) * 256
        history_bytes = 2 * history * (2 + 4)
        output_bytes = (topk + config.candidate_topk) * (2 + 4) + 4 * UB_ALIGNMENT_BYTES
        available = min(hist_start, TOPK_HISTOGRAM_UB_OFFSET - hist_end - history_bytes - output_bytes)
        if 2 * (history + 2 * STREAM_TOPK_TRUNK_LEN) <= available:
            trunk_len = 2 * STREAM_TOPK_TRUNK_LEN
    return TopKPlan(trunk_len, capacity, pipelined, (hist_start, hist_end), dma_enabled)


class QliRadixTopKWorkspace:
    """UB scratch shared by sequential Sparse and Candidate TopK stages."""

    def __init__(self, max_trunk_len: int, max_topk: int, pipelined: bool = False, live_histogram=None,
                 merge_only=False):
        self.ub_pool = _UbPool()
        if live_histogram is not None:
            self.ub_pool.regions.append(live_histogram)
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.pipelined = bool(pipelined)
        self.topk_pad = ceil_div(self.max_topk, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + self.max_trunk_len, 128) * 128
        self._allocate_buffers(merge_only)

    def _allocate_buffers(self, merge_only=False):
        if self.pipelined:
            self.current_trunk = _ub_ring_buffer(self.ub_pool, (1, self.max_trunk_len), cbd.dtypes.uint16, depth=1,
                                                 addr=4 * self.merge_len_pad)
        self.merge_key = _ub_ring_buffer(self.ub_pool, (1, self.merge_len_pad), cbd.dtypes.uint16,
                                         depth=2 if self.pipelined else 1, addr=0)
        self._allocate_index_scratch(merge_only)
        if not merge_only:
            self.history_idx = _ub_buffer(self.ub_pool, (2, self.topk_pad), cbd.dtypes.int32)
            self.next_idx = self.history_idx

    def _allocate_index_scratch(self, merge_only=False):
        self.tmp_idx = _ub_buffer(self.ub_pool, (self.merge_len_pad,), cbd.dtypes.uint16)
        self.histogram = _ub_buffer(self.ub_pool, (256,), cbd.dtypes.uint16, addr=TOPK_HISTOGRAM_UB_OFFSET)
        self.high_target_carrier = _ub_buffer(self.ub_pool, (64,), cbd.dtypes.int32, addr=TOPK_TARGET_UB_OFFSET)
        if not merge_only:
            self.history_key = _ub_buffer(self.ub_pool, (2, self.topk_pad), cbd.dtypes.uint16)
            self.next_history_key = self.history_key


class QliDirectRowWriter:
    """Write empty rows and visible prefixes with the selector's existing output slots."""

    @cbd.jit
    def write_empty_indices(self, gm_indices: cbd.Tensor):
        """Fill the entire public index row with the invalid index."""
        idx_write = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask32 = cbd.reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                cbd.reg.vstore(idx_write, chunk * 64, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
            cbd.reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def write_empty(self, gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor):
        """Store the public empty-TopK representation without scanning GM."""
        idx_write = self.output_idx_stage.next_write()
        val_write = self.output_value_bits_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = cbd.reg.update_mask(count, elem_bits=32)[0]
                mask16 = cbd.reg.mask_and(cbd.reg.update_mask(count, elem_bits=16)[0],
                                          cbd.reg.update_mask(64, elem_bits=16)[0],
                                          exec_mask=cbd.reg.update_mask(64, elem_bits=16)[0])
                cbd.reg.vstore(idx_write, chunk * 64, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
                cbd.reg.vstore(val_write, chunk * 64, cbd.reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                               mask16)
            cbd.reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def write_index_prefix(self, gm_indices, valid_count, index_base):
        out = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask = cbd.reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                rank = cbd.reg.varange(chunk * 64, cbd.dtypes.int32)
                valid = cbd.reg.vlts(rank, valid_count, mask=mask)
                indices = cbd.reg.vadds(rank, index_base, mask=mask)
                cbd.reg.vstore(
                    out,
                    chunk * 64,
                    cbd.reg.vselect(indices, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid),
                    mask,
                )
            cbd.reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def write_prefix(self, gm_keys, count, output_indices, output_bits, index_base, need_values):
        """Every visible token is selected. Copy its value directly for LD or value output."""
        output = self.output_idx_stage.next_write()
        if need_values:
            values = self.output_value_bits_stage.next_write()
            if count > 0:
                cbd.mem_copy(values[0:1, 0:count], gm_keys[0:1, 0:count])
            with cbd.vf(mode="simd"):
                for chunk in cbd.range((self.topk + 127) // 128, unroll=1):
                    mask = cbd.reg.update_mask(self.topk - chunk * 128, elem_bits=16)[0]
                    valid = cbd.reg.vlts(cbd.reg.varange(chunk * 128, cbd.dtypes.uint16), count, mask=mask)
                    keys = cbd.reg.vload(values, chunk * 128)
                    bits = _decode_bf16_sort_key(keys, mask)
                    cbd.reg.vstore(
                        values,
                        chunk * 128,
                        cbd.reg.vselect(bits, cbd.reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask),
                                        cond_mask=valid),
                        mask,
                    )
                cbd.reg.vmem_bar("vst_vld")
            cbd.mem_copy(
                output_bits,
                cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))),
            )
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask = cbd.reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                rank = cbd.reg.varange(chunk * 64, cbd.dtypes.int32)
                cbd.reg.vstore(
                    output,
                    chunk * 64,
                    cbd.reg.vselect(cbd.reg.vadds(rank, index_base, mask=mask),
                                    cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask),
                                    cond_mask=cbd.reg.vlts(rank, count, mask=mask)),
                    mask,
                )
            cbd.reg.vmem_bar("vst_vld")
        cbd.mem_copy(output_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))


class QliRadixTopKSelector(QliDirectRowWriter):
    """Select TopK within one AIV, merging each score chunk into the row's TopK history."""

    def __init__(self, topk: int, workspace: QliRadixTopKWorkspace, trunk_len=None, rank=None):
        if workspace is None:
            # Whole-row LD needs only the score, position and index slots.
            self.topk = topk if rank is None else rank
            pool = _UbPool()
            self.scores = _ub_ring_buffer(pool, (1, trunk_len), cbd.dtypes.uint16)
            self.positions = _ub_buffer(pool, (trunk_len,), cbd.dtypes.uint16)
            self.output_idx_stage = _ub_ring_buffer(pool, (1, topk), cbd.dtypes.int32)
            return
        self.ub_pool = workspace.ub_pool
        self.topk = topk if rank is None else rank
        self.topk_capacity = int(topk)
        self.dynamic_rank = rank is not None
        if self.topk_capacity <= 0:
            raise ValueError("ASC raw TopK requires positive topk")
        # The ASC VF works in fixed 16K trunks.  The number of complete trunks
        # and the final tail length are runtime values so one compiled kernel
        # can serve every supported S2.
        self.trunk_len = workspace.max_trunk_len if trunk_len is None else trunk_len
        # ASC reserves history in 256-element units before the next trunk.
        self.topk_pad = ceil_div(self.topk_capacity, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + self.trunk_len, 128) * 128
        self.workspace = workspace
        self.pipelined = bool(getattr(workspace, "pipelined", False))
        if (
            self.trunk_len > workspace.max_trunk_len
            or self.topk_capacity > workspace.max_topk
            or self.merge_len_pad > workspace.merge_len_pad
        ):
            raise ValueError("TopK selector exceeds the shared UB workspace")
        # Final V->MTE3 stages are selector-owned so Sparse and Candidate can
        # share computational scratch without racing each other's GM writes.
        self.output_idx_stage = _ub_ring_buffer(self.ub_pool, (1, self.topk_capacity), cbd.dtypes.int32, depth=1)
        self.output_value_bits_stage = _ub_ring_buffer(self.ub_pool, (1, self.topk_capacity), cbd.dtypes.uint16,
                                                       depth=1)

    @cbd.jit
    def _select_whole_indices(self, scores, visible, output):
        if visible <= self.topk:
            self.write_index_prefix(output, visible, cbd.dtypes.int32(0))
        else:
            padded = (visible + 127) // 128 * 128
            cbd.mem_copy(self.scores.next_write()[0:1, :padded], scores[0:1, :padded])
            values = self.scores.next_read()
            out = self.output_idx_stage.next_write()
            with cbd.vf(mode="simd"):
                h0, h1 = self._high_byte_histogram_vf(values, visible)
                self._select_from_prefix_hist_vf(values, visible, self.positions, h0, h1)
                cbd.reg.vmem_bar("vst_vld")
                self._emit_indices_only_vf(self.positions, out, visible, cbd.dtypes.int32(0))
                cbd.reg.vmem_bar("vst_vld")
            cbd.mem_copy(output,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def process_whole_row(self, scores, output, metadata, rows: _MergeRows, seq: _QliSequences, used_k, mask_mode,
                          ratio, block_size: cbd.Constexpr):
        fd = rows.fd_row
        if metadata[fd, 0] != 0:
            group_row = cbd.dtypes.int64(metadata[fd, 2])
            marker = metadata[METADATA_ROWS - 1, METADATA_FIELDS - 1]
            if marker >= 0:
                width = cbd.dtypes.int64(QUERY_TILE_ROWS)
                if marker > 0:
                    width = cbd.dtypes.int64(marker)
                group_row = group_row * width
            batch = cbd.dtypes.int64(metadata[fd, 1])
            q_base = batch * rows.fixed_q
            used_q = cbd.dtypes.int64(rows.fixed_q)
            if rows.has_cu:
                q_base = cbd.dtypes.int64(rows.cu_seqlens_q[batch])
                used_q = cbd.dtypes.int64(rows.cu_seqlens_q[batch + 1]) - q_base
            if seq.seqused_q.shape[0] > 0:
                used_q = cbd.dtypes.int64(seq.seqused_q[batch])
            residual = cbd.dtypes.int64(0)
            if mask_mode == 3 and ratio != 1:
                residual = cbd.dtypes.int64(seq.cmp_residual_k[batch])
            first = cbd.dtypes.int64(metadata[fd, 5])
            for row in cbd.range(first, first + cbd.dtypes.int64(metadata[fd, 6]), unroll=1):
                visible_tokens = used_k
                if mask_mode == 3:
                    causal_end = (
                        used_k * ratio + residual - used_q + group_row + row + 1
                    ) // ratio
                    visible_tokens = max(cbd.dtypes.int64(0), min(used_k, causal_end))
                visible = (visible_tokens + block_size - 1) // block_size
                score_row = 2 * (q_base + group_row) + row
                dst = q_base + group_row + row
                self._select_whole_indices(scores[score_row:, 0:], visible, output[dst : dst + 1, : self.topk])

    @cbd.jit
    def _ranked_output_vf(self, keys, pos32, chunk, mask16, mask32, index_base, output_valid_count):
        value_bits = _decode_bf16_sort_key(keys, mask16)
        valid32 = cbd.reg.vlts(cbd.reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask32)
        valid16 = cbd.reg.vlts(cbd.reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count, mask=mask16)
        indices = cbd.reg.vselect(cbd.reg.vadds(cbd.reg.vreinterpret(pos32, cbd.dtypes.int32), index_base, mask=mask32),
                                  cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32), cond_mask=valid32)
        value_bits = cbd.reg.vselect(value_bits, cbd.reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                                     cond_mask=valid16)
        return (indices, value_bits)

    @cbd.jit
    def _collect_threshold_indices_vf(self, sort_key, valid_len, tmp_idx, kth):
        ureg = _begin_compaction(tmp_idx)
        valid_chunk_count = (valid_len + 127) // 128
        for chunk in cbd.range(valid_chunk_count, unroll=1):
            valid_count = valid_len - chunk * 128
            mask16 = cbd.reg.update_mask(valid_count, elem_bits=16)[0]
            keys = cbd.reg.vload(sort_key, chunk * 128)
            idx = cbd.reg.varange(chunk * 128, cbd.dtypes.uint16)
            _store_compacted(tmp_idx, 0, idx, ureg, mask=cbd.reg.vgt(keys, kth, mask=mask16))
        for chunk in cbd.range(valid_chunk_count, unroll=1):
            valid_count = valid_len - chunk * 128
            mask16 = cbd.reg.update_mask(valid_count, elem_bits=16)[0]
            keys = cbd.reg.vload(sort_key, chunk * 128)
            idx = cbd.reg.varange(chunk * 128, cbd.dtypes.uint16)
            _store_compacted(tmp_idx, 0, idx, ureg, mask=cbd.reg.veq(keys, kth, mask=mask16))
        cbd.reg.vsqueeze_and_storeunalign_finalize(tmp_idx, 0, ureg)

    @cbd.jit
    def _emit_indices_only_vf(self, tmp, out, output_valid_count, index_base):
        for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
            mask = cbd.reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
            positions = cbd.reg.vunpack(cbd.reg.vload(tmp, chunk * 64), cbd.dtypes.uint32, part="lower")
            indices = cbd.reg.vadds(cbd.reg.vreinterpret(positions, cbd.dtypes.int32), index_base, mask=mask)
            valid = cbd.reg.vlts(cbd.reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask)
            cbd.reg.vstore(out, chunk * 64,
                           cbd.reg.vselect(indices, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid),
                           mask)

    @cbd.jit
    def merge_ld(self, partial_indices, partial_bits, gm_sparse_indices, gm_selected_value_bits, valid_length,
                 output_offset=0, preloaded=False, need_values=1, emit_gm=1):
        trunk_read, ld_idx_read, ld_bits_read = self._prepare_ld_merge(partial_indices, partial_bits, valid_length,
                                                                       preloaded)
        if cbd.const_expr(self.advance_ld_output_slots):
            self.output_idx_stage.next_write()
            self.output_value_bits_stage.next_write()
        if need_values != 0:
            self._emit_ld_values(trunk_read, ld_idx_read, ld_bits_read, output_offset, gm_sparse_indices,
                                 gm_selected_value_bits, emit_gm)
        else:
            self._emit_ld_indices(trunk_read, ld_idx_read, output_offset, gm_sparse_indices, emit_gm)

    @cbd.jit
    def _prepare_ld_merge(self, partial_indices, partial_bits, valid_length, preloaded):
        if not preloaded:
            cbd.mem_copy(cbd.from_tensor(self.ld_indices.next_write(), layout=cbd.make_layout((1, valid_length))),
                         partial_indices[0:1, 0:valid_length])
            cbd.mem_copy(cbd.from_tensor(self.ld_bits.next_write(), layout=cbd.make_layout((1, valid_length))),
                         partial_bits[0:1, 0:valid_length])
        current_trunk = self.workspace.merge_key
        trunk_write = current_trunk.next_write()
        ld_idx_read = self.ld_indices.next_read()
        ld_bits_read = self.ld_bits.next_read()
        with cbd.vf(mode="simd"):
            mask16 = cbd.reg.update_mask(64, elem_bits=16)[0]
            mask32 = cbd.reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((valid_length + 63) // 64, unroll=1):
                count = min(64, valid_length - chunk * 64)
                mask16 = cbd.reg.update_mask(count, elem_bits=16)[0]
                mask32 = cbd.reg.update_mask(count, elem_bits=32)[0]
                bits = cbd.reg.vload(ld_bits_read, chunk * 64)
                indices = cbd.reg.vload(ld_idx_read, chunk * 64)
                keys = _encode_bf16_sort_key(bits, mask16)
                valid32 = cbd.reg.vselect(cbd.reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                          cbd.reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                          cond_mask=cbd.reg.vges(indices, 0, mask=mask32))
                valid16 = cbd.reg.vpack(cbd.reg.vreinterpret(valid32, cbd.dtypes.uint32), cbd.dtypes.uint16,
                                        part="lower")
                keys = cbd.reg.vselect(keys, cbd.reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                       cond_mask=cbd.reg.veqs(valid16, 1, mask=mask16))
                cbd.reg.vstore(trunk_write, chunk * 64, keys, mask16)
            cbd.reg.vmem_bar("vst_vld")
        trunk_read = current_trunk.next_read()
        self._find_indices(trunk_read, valid_length, self.workspace.tmp_idx)
        return (trunk_read, ld_idx_read, ld_bits_read)

    @cbd.jit
    def _emit_ld_values(self, current_trunk, ld_indices, ld_bits, output_offset, gm_sparse_indices,
                        gm_selected_value_bits, emit_gm=1):
        output_idx_stage = self.output_idx_stage.next_write()
        out_value_bits = self.output_value_bits_stage.next_write()
        output_valid_count = cbd.dtypes.int32(self.topk)
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = cbd.reg.update_mask(count, elem_bits=32)[0]
                mask16 = cbd.reg.mask_and(cbd.reg.update_mask(count, elem_bits=16)[0],
                                          cbd.reg.update_mask(64, elem_bits=16)[0],
                                          exec_mask=cbd.reg.update_mask(64, elem_bits=16)[0])
                positions = cbd.reg.vunpack(cbd.reg.vload(self.workspace.tmp_idx, chunk * 64), cbd.dtypes.uint32,
                                            part="lower")
                indices = cbd.reg.vgather(ld_indices, cbd.reg.vreinterpret(positions, cbd.dtypes.uint32), mask=mask32)
                positions16 = cbd.reg.vload(self.workspace.tmp_idx, chunk * 64)
                keys = cbd.reg.vgather(current_trunk, positions16, mask=mask16)
                value_bits = cbd.reg.vgather(ld_bits, positions16, mask=mask16)
                cbd.reg.vlts(cbd.reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask32)
                cbd.reg.vlts(cbd.reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count, mask=mask16)
                key_valid16 = cbd.reg.vselect(cbd.reg.vdups(1, cbd.dtypes.uint16, mask=mask16),
                                              cbd.reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                              cond_mask=cbd.reg.vges(keys, 1, mask=mask16))
                key_valid32 = cbd.reg.vunpack(key_valid16, cbd.dtypes.uint32, part="lower")
                indices = cbd.reg.vselect(indices, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                          cond_mask=cbd.reg.veqs(key_valid32, 1, mask=mask32))
                valid_flags32 = cbd.reg.vselect(cbd.reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                                cbd.reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                                cond_mask=cbd.reg.vges(indices, 0, mask=mask32))
                valid_flags16 = cbd.reg.vpack(cbd.reg.vreinterpret(valid_flags32, cbd.dtypes.uint32), cbd.dtypes.uint16,
                                              part="lower")
                indices = cbd.reg.vselect(indices, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                          cond_mask=cbd.reg.vges(indices, 0, mask=mask32))
                value_bits = cbd.reg.vselect(value_bits,
                                             cbd.reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                                             cond_mask=cbd.reg.veqs(valid_flags16, 1, mask=mask16))
                indices = cbd.reg.vselect(cbd.reg.vadds(indices, output_offset, mask=mask32),
                                          cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                          cond_mask=cbd.reg.veqs(valid_flags32, 1, mask=mask32))
                cbd.reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
                cbd.reg.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            cbd.reg.vmem_bar("vst_vld")
        if emit_gm != 0:
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
            cbd.mem_copy(
                gm_selected_value_bits,
                cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))),
            )

    @cbd.jit
    def _emit_ld_indices(self, current_trunk, ld_indices, output_offset, gm_sparse_indices, emit_gm=1):
        output_idx_stage = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = cbd.reg.update_mask(count, elem_bits=32)[0]
                mask16 = cbd.reg.mask_and(cbd.reg.update_mask(count, elem_bits=16)[0],
                                          cbd.reg.update_mask(64, elem_bits=16)[0],
                                          exec_mask=cbd.reg.update_mask(64, elem_bits=16)[0])
                positions16 = cbd.reg.vload(self.workspace.tmp_idx, chunk * 64)
                positions32 = cbd.reg.vunpack(positions16, cbd.dtypes.uint32, part="lower")
                indices = cbd.reg.vgather(ld_indices, positions32, mask=mask32)
                keys = cbd.reg.vgather(current_trunk, positions16, mask=mask16)
                valid16 = cbd.reg.vselect(cbd.reg.vdups(1, cbd.dtypes.uint16, mask=mask16),
                                          cbd.reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                          cond_mask=cbd.reg.vges(keys, 1, mask=mask16))
                valid32 = cbd.reg.vunpack(valid16, cbd.dtypes.uint32, part="lower")
                indices = cbd.reg.vselect(cbd.reg.vadds(indices, output_offset, mask=mask32),
                                          cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                          cond_mask=cbd.reg.veqs(valid32, 1, mask=mask32))
                cbd.reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
            cbd.reg.vmem_bar("vst_vld")
        if emit_gm != 0:
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    def _init_ld_buffers(self, splits):
        self.ld_length = int(splits) * self.topk_capacity
        if cbd.const_expr(self.dynamic_rank):
            self.ld_length = min(STREAM_TOPK_TRUNK_LEN, self.ld_length)
        storage_length = ceil_div(self.ld_length, 128) * 128
        self.ld_indices = _ub_ring_buffer(self.ub_pool, (1, storage_length), cbd.dtypes.int32, depth=1)
        self.ld_bits = _ub_ring_buffer(self.ub_pool, (1, storage_length), cbd.dtypes.uint16, depth=1)

    @cbd.jit
    def _select_from_prefix_hist_vf(self, sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg,
                                    threshold_out=None):
        high, high8, rank = self._find_high_target_bin_vf(valid_len, histogram_low_reg, histogram_high_reg)
        low0, low1 = self._low_byte_histogram_vf(sort_key, valid_len, high8)
        kth = self._find_kth_key_vf(high, rank, low0, low1)
        if cbd.const_expr(threshold_out is not None):
            cbd.reg.vstore(threshold_out, 0, kth, cbd.reg.update_mask(1, elem_bits=16)[0])
        self._collect_threshold_indices_vf(sort_key, valid_len, tmp_idx, kth)
        cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _find_high_target_bin_vf(self, valid_len, histogram_low_reg, histogram_high_reg):
        full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
        cbd.reg.update_mask(1, elem_bits=16)[0]
        bottom_k = valid_len - self.topk + 1
        all_ones = cbd.reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
        hist0 = histogram_low_reg
        hist1 = histogram_high_reg
        candidate0 = cbd.reg.vselect(cbd.reg.varange(0, cbd.dtypes.uint16), all_ones,
                                     cond_mask=cbd.reg.vges(hist0, bottom_k, mask=full16))
        candidate1 = cbd.reg.vselect(cbd.reg.varange(128, cbd.dtypes.uint16), all_ones,
                                     cond_mask=cbd.reg.vges(hist1, bottom_k, mask=full16))
        high_target = cbd.reg.vreduce_min(cbd.reg.vmin(candidate0, candidate1, mask=full16), mask=full16)
        full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
        cbd.reg.update_mask(1, elem_bits=16)[0]
        zero16 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        one16 = cbd.reg.vdups(1, cbd.dtypes.uint16, mask=full16)
        bottom_k = valid_len - self.topk + 1
        high_target = cbd.reg.vdup(high_target, mask=full16)
        high_target8 = cbd.reg.vreinterpret_lanes(
            cbd.reg.vbitwise_or(high_target, cbd.reg.vshl(high_target, 8, mask=full16), mask=full16),
            cbd.dtypes.uint8,
        )
        prev = cbd.reg.vsub(high_target, one16, mask=full16)
        is_zero = cbd.reg.veqs(high_target, 0, mask=full16)
        prev = cbd.reg.vselect(zero16, prev, cond_mask=is_zero)
        prev_lane = cbd.reg.vbitwise_and(prev, cbd.reg.vdups(127, cbd.dtypes.uint16, mask=full16), mask=full16)
        prev0 = cbd.reg.vgather_reg(histogram_low_reg, prev_lane)
        prev1 = cbd.reg.vgather_reg(histogram_high_reg, prev_lane)
        prev_count = cbd.reg.vselect(prev0, prev1, cond_mask=cbd.reg.vlts(prev, 128, mask=full16))
        prev_count = cbd.reg.vselect(zero16, prev_count, cond_mask=is_zero)
        next_k = cbd.reg.vsub(cbd.reg.vdups(bottom_k, cbd.dtypes.uint16, mask=full16), prev_count, mask=full16)
        next_k_register = cbd.reg.vdup(next_k, mask=full16)
        return high_target, high_target8, next_k_register

    @cbd.jit
    def _low_byte_histogram_vf(self, sort_key, valid_len, high_target8):
        full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
        l0c0 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c0 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l0c1 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c1 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l0c2 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c2 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l0c3 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        l1c3 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        full8 = cbd.reg.update_mask(256, elem_bits=8)[0]
        for block in cbd.range(valid_len // 1024, unroll=1):
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
            eq_high = cbd.reg.veq(high, high_target8, mask=full8)
            l0c0 = cbd.reg.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
            l1c0 = cbd.reg.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
            eq_high = cbd.reg.veq(high, high_target8, mask=full8)
            l0c1 = cbd.reg.vhistogram_accumulate(l0c1, low, mask=eq_high, bin=0)
            l1c1 = cbd.reg.vhistogram_accumulate(l1c1, low, mask=eq_high, bin=1)
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
            eq_high = cbd.reg.veq(high, high_target8, mask=full8)
            l0c2 = cbd.reg.vhistogram_accumulate(l0c2, low, mask=eq_high, bin=0)
            l1c2 = cbd.reg.vhistogram_accumulate(l1c2, low, mask=eq_high, bin=1)
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
            eq_high = cbd.reg.veq(high, high_target8, mask=full8)
            l0c3 = cbd.reg.vhistogram_accumulate(l0c3, low, mask=eq_high, bin=0)
            l1c3 = cbd.reg.vhistogram_accumulate(l1c3, low, mask=eq_high, bin=1)
        for chunk in cbd.range(
            valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1
        ):
            mask8 = cbd.reg.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
            low, high = cbd.reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
            eq_high = cbd.reg.veq(high, high_target8, mask=mask8)
            l0c0 = cbd.reg.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
            l1c0 = cbd.reg.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
        l0 = cbd.reg.vadd(l0c0, l0c1, mask=full16)
        l0 = cbd.reg.vadd(l0, l0c2, mask=full16)
        l0 = cbd.reg.vadd(l0, l0c3, mask=full16)
        l1 = cbd.reg.vadd(l1c0, l1c1, mask=full16)
        l1 = cbd.reg.vadd(l1, l1c2, mask=full16)
        l1 = cbd.reg.vadd(l1, l1c3, mask=full16)
        return l0, l1

    @cbd.jit
    def _find_kth_key_vf(self, high_target, next_k_register, l0, l1):
        full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
        cbd.reg.update_mask(1, elem_bits=16)[0]
        next_k = next_k_register
        all_ones = cbd.reg.vdups(UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
        hist0 = l0
        hist1 = l1
        candidate0 = cbd.reg.vselect(cbd.reg.varange(0, cbd.dtypes.uint16), all_ones,
                                     cond_mask=cbd.reg.vge(hist0, next_k, mask=full16))
        candidate1 = cbd.reg.vselect(cbd.reg.varange(128, cbd.dtypes.uint16), all_ones,
                                     cond_mask=cbd.reg.vge(hist1, next_k, mask=full16))
        low_target = cbd.reg.vreduce_min(cbd.reg.vmin(candidate0, candidate1, mask=full16), mask=full16)
        full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
        low_target = cbd.reg.vdup(low_target, mask=full16)
        kth = cbd.reg.vbitwise_or(cbd.reg.vshl(high_target, 8, mask=full16), low_target, mask=full16)
        return kth

    @cbd.jit
    def _high_byte_histogram_vf(self, sort_key, valid_len):
        full16 = cbd.reg.update_mask(128, elem_bits=16)[0]
        h0c0 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c0 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c1 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c1 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c2 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c2 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c3 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c3 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        full8 = cbd.reg.update_mask(256, elem_bits=8)[0]
        for block in cbd.range(valid_len // 1024, unroll=1):
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
            h0c0 = cbd.reg.vhistogram_accumulate(h0c0, high, mask=full8, bin=0)
            h1c0 = cbd.reg.vhistogram_accumulate(h1c0, high, mask=full8, bin=1)
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
            h0c1 = cbd.reg.vhistogram_accumulate(h0c1, high, mask=full8, bin=0)
            h1c1 = cbd.reg.vhistogram_accumulate(h1c1, high, mask=full8, bin=1)
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
            h0c2 = cbd.reg.vhistogram_accumulate(h0c2, high, mask=full8, bin=0)
            h1c2 = cbd.reg.vhistogram_accumulate(h1c2, high, mask=full8, bin=1)
            low, high = cbd.reg.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
            h0c3 = cbd.reg.vhistogram_accumulate(h0c3, high, mask=full8, bin=0)
            h1c3 = cbd.reg.vhistogram_accumulate(h1c3, high, mask=full8, bin=1)
        for chunk in cbd.range(
            valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1
        ):
            mask8 = cbd.reg.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
            low, high = cbd.reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
            h0c0 = cbd.reg.vhistogram_accumulate(h0c0, high, mask=mask8, bin=0)
            h1c0 = cbd.reg.vhistogram_accumulate(h1c0, high, mask=mask8, bin=1)
        histogram_low_reg = cbd.reg.vadd(h0c0, h0c1, mask=full16)
        histogram_low_reg = cbd.reg.vadd(histogram_low_reg, h0c2, mask=full16)
        histogram_low_reg = cbd.reg.vadd(histogram_low_reg, h0c3, mask=full16)
        histogram_high_reg = cbd.reg.vadd(h1c0, h1c1, mask=full16)
        histogram_high_reg = cbd.reg.vadd(histogram_high_reg, h1c2, mask=full16)
        histogram_high_reg = cbd.reg.vadd(histogram_high_reg, h1c3, mask=full16)
        return (histogram_low_reg, histogram_high_reg)

    @cbd.jit
    def _prepare_trunk_keys(self, gm_keys, history, merge, source_offset, history_prefix, length):
        copied = ((length + 127) // 128) * 128
        if cbd.const_expr(not self.pipelined):
            merge_slot = merge.next_write()
            cbd.mem_copy(cbd.from_tensor(merge_slot[0:, history_prefix:], layout=cbd.make_layout((1, copied))),
                         gm_keys[0:1, source_offset : source_offset + copied])
            with cbd.vf(mode="simd"):
                mask = cbd.reg.update_mask(128, elem_bits=16)[0]
                for chunk in cbd.range(history_prefix // 128, unroll=1):
                    cbd.reg.vstore(merge_slot, chunk * 128, cbd.reg.vload(history, chunk * 128), mask)
                cbd.reg.vmem_bar("vst_vld")
        elif history_prefix == 0:
            # Common case: no retained history -> load the trunk straight into
            # the double-buffered merge RingBuffer (async, no extra V copy).
            cbd.mem_copy(cbd.from_tensor(merge.next_write(), layout=cbd.make_layout((1, copied))),
                         gm_keys[0:1, source_offset : source_offset + copied])
        else:
            cbd.mem_copy(
                cbd.from_tensor(self.workspace.current_trunk.next_write(), layout=cbd.make_layout((1, copied))),
                gm_keys[0:1, source_offset : source_offset + copied],
            )
            current_trunk = self.workspace.current_trunk.next_read()
            merge_key = merge.next_write()
            with cbd.vf(mode="simd"):
                mask16 = cbd.reg.update_mask(128, elem_bits=16)[0]
                for chunk in cbd.range((history_prefix + 127) // 128, unroll=1):
                    offset = chunk * 128
                    cbd.reg.vstore(merge_key, offset, cbd.reg.vload(history, offset), mask16)
                current_chunk_count = (length + 127) // 128
                zero = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=mask16)
                for chunk in cbd.range(current_chunk_count, unroll=1):
                    source_offset = chunk * 128
                    count = length - source_offset
                    current_mask = cbd.reg.update_mask(count, elem_bits=16)[0]
                    selected = cbd.reg.vselect(cbd.reg.vload(current_trunk, source_offset), zero,
                                               cond_mask=current_mask)
                    cbd.reg.vstore(merge_key, history_prefix + source_offset, selected, mask16)
                for chunk in cbd.range(
                    current_chunk_count, (copied + 127) // 128, unroll=1
                ):
                    cbd.reg.vstore(merge_key, history_prefix + chunk * 128, zero, mask16)
                cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _find_indices(self, sort_key, valid_len, tmp_idx):
        with cbd.vf(mode="simd"):
            self.find_indices_vf(sort_key, valid_len, tmp_idx)

    @cbd.jit
    def find_indices_vf(self, sort_key, valid_len, tmp_idx, threshold_out=None):
        histogram_low_reg, histogram_high_reg = self._high_byte_histogram_vf(sort_key, valid_len)
        self._select_from_prefix_hist_vf(sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg,
                                         threshold_out)

    @cbd.jit
    def _update_trunk_topk(self, sort_key, valid_len, history_prefix, current_global_base, tmp_idx, history_idx_in,
                           history_idx_out, next_history_key):
        """Run one ASC radix pass over one trunk or history+trunk."""
        self._find_indices(sort_key, valid_len, tmp_idx)

        with cbd.vf(mode="simd"):
            # ASC FindValueOutputVFImpl keeps the compacted positions as
            # uint16 and gathers 128 values per iteration.  Do not reuse the
            # uint16->uint32 unpack used by FindRealIndexVFImpl below: that
            # unpack exposes only 64 lanes and breaks value/index pairing
            # once history is merged with another trunk.
            for chunk in cbd.range((self.topk + 127) // 128, unroll=1):
                count = self.topk - chunk * 128
                mask16 = cbd.reg.update_mask(count, elem_bits=16)[0]
                pos16 = cbd.reg.vload(tmp_idx, chunk * 128)
                selected_key = cbd.reg.vgather(sort_key, pos16, mask=mask16)
                cbd.reg.vstore(next_history_key, chunk * 128, selected_key, mask16)

            # ASC FindRealIndexVFImpl loads the same compacted positions with
            # DIST_UNPACK_B16, yielding 64 uint32 lanes for history/current
            # index mapping.  Keep this separate from the value gather above.
            cbd.reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = cbd.reg.update_mask(count, elem_bits=32)[0]
                pos16 = cbd.reg.vload(tmp_idx, chunk * 64)
                pos32 = cbd.reg.vunpack(pos16, cbd.dtypes.uint32, part="lower")
                is_current = cbd.reg.vges(pos32, history_prefix, mask=mask32)
                is_history = cbd.reg.vlts(pos32, history_prefix, mask=mask32)
                old_idx = cbd.reg.vgather(history_idx_in, pos32, mask=is_history)
                current_idx = cbd.reg.vadds(cbd.reg.vreinterpret(pos32, cbd.dtypes.int32),
                                            current_global_base - history_prefix, mask=mask32)
                global_idx = cbd.reg.vselect(current_idx, old_idx, cond_mask=is_current)
                cbd.reg.vstore(history_idx_out, chunk * 64, global_idx, mask32)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def select_candidate_row(self, gm_sort_key, total_tokens, valid_count, gm_indices, gm_values, index_base,
                             need_values):
        if need_values == 0 and valid_count <= self.topk:
            self.write_index_prefix(gm_indices, valid_count, index_base)
        else:
            self.select_row(gm_sort_key, total_tokens, valid_count, gm_indices, gm_values, index_base, need_values)

    @cbd.jit
    def select_row(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count, gm_sparse_indices: cbd.Tensor,
                   gm_selected_value_bits: cbd.Tensor, index_base, need_values=1):
        if output_valid_count <= self.topk:
            self.write_prefix(gm_sort_key, output_valid_count, gm_sparse_indices, gm_selected_value_bits, index_base,
                              need_values)
        elif (
            need_values == 0
            and total_tokens >= self.topk
            and total_tokens <= self.trunk_len
        ):
            merge_key = self.workspace.merge_key
            self._prepare_trunk_keys(gm_sort_key, self.workspace.history_key, merge_key, cbd.dtypes.int64(0),
                                     cbd.dtypes.int64(0), total_tokens)
            merge_read = merge_key.next_read()
            self._find_indices(merge_read, total_tokens, self.workspace.tmp_idx)
            out = self.output_idx_stage.next_write()
            tmp = self.workspace.tmp_idx
            with cbd.vf(mode="simd"):
                self._emit_indices_only_vf(tmp, out, output_valid_count, index_base)
                cbd.reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        elif (
            need_values != 0
            and total_tokens >= self.topk
            and total_tokens <= self.trunk_len
        ):
            self._select_row_single_trunk(gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices,
                                          gm_selected_value_bits, index_base)
        else:
            self._select_row_by_trunks(gm_sort_key, total_tokens, output_valid_count, gm_sparse_indices,
                                       gm_selected_value_bits, index_base)

    @cbd.jit
    def _select_row_single_trunk(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count,
                                 gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor, index_base):
        """PV-C8 port: single-trunk fast path WITH values.

        When the entire input fits in one trunk (total_tokens <= 16384) and
        this is the first (and only) pass, history stays empty: skip its
        zero-init, skip the next_history_key/next_idx round-trip, and gather
        value bits directly from merge_key at the squeeze positions.
        Mathematically identical to _select_row_by_trunks for this case because
        history_prefix == 0 makes the position mapping an identity.
        """
        merge_key = self.workspace.merge_key
        tmp_idx = self.workspace.tmp_idx
        self._prepare_trunk_keys(gm_sort_key, self.workspace.history_key, merge_key, cbd.dtypes.int64(0),
                                 cbd.dtypes.int64(0), total_tokens)
        merge_read = merge_key.next_read()
        self._find_indices(merge_read, total_tokens, tmp_idx)
        out_idx = self.output_idx_stage.next_write()
        out_val = self.output_value_bits_stage.next_write()
        self._emit_single_trunk(index_base, merge_read, out_idx, out_val, output_valid_count, tmp_idx)
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _select_row_by_trunks(self, gm_sort_key: cbd.Tensor, total_tokens, output_valid_count,
                              gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor, index_base):
        # Rank masks use uint16 lanes; clamp the count before narrowing.
        if output_valid_count > self.topk:
            output_valid_count = self.topk
        merge_key = self.workspace.merge_key
        tmp_idx = self.workspace.tmp_idx
        history_key_storage = cbd.from_tensor(self.workspace.history_key, layout=cbd.make_layout((2, self.topk_pad)))
        history_key = history_key_storage
        next_history_key = self.workspace.next_history_key
        history_idx_storage = cbd.from_tensor(self.workspace.history_idx, layout=cbd.make_layout((2, self.topk_pad)))
        history_idx = history_idx_storage
        next_idx = self.workspace.next_idx
        output_idx_stage = self.output_idx_stage.next_write()
        out_value_bits = self.output_value_bits_stage.next_write()

        # Finite signed BF16 scores have positive sortable keys; zero marks
        # invalid tokens and empty history slots.
        with cbd.vf(mode="simd"):
            init_mask16 = cbd.reg.update_mask(128, elem_bits=16)[0]
            init_mask32 = cbd.reg.update_mask(64, elem_bits=32)[0]
            zero16 = cbd.reg.vdups(0, cbd.dtypes.uint16, mask=init_mask16)
            zero32 = cbd.reg.vdups(0, cbd.dtypes.int32, mask=init_mask32)
            for chunk in cbd.range(ceil_div(self.topk_pad * 2, 128), unroll=1):
                cbd.reg.vstore(history_key, chunk * 128, zero16, init_mask16)
            for chunk in cbd.range(ceil_div(self.topk_pad * 2, 64), unroll=1):
                cbd.reg.vstore(history_idx, chunk * 64, zero32, init_mask32)
            cbd.reg.vmem_bar("vst_vld")

        full_trunk_count = total_tokens // self.trunk_len
        tail_len = total_tokens % self.trunk_len
        for pass_idx in cbd.range(full_trunk_count, unroll=1):
            parity = pass_idx % 2
            history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (parity, 0))
            next_history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (1 - parity, 0))
            history_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (parity, 0))
            next_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (1 - parity, 0))
            trunk_offset = pass_idx * self.trunk_len
            history_prefix = cbd.dtypes.int64((0 if pass_idx == 0 else self.topk_pad))
            self._prepare_trunk_keys(gm_sort_key, history_key, merge_key, trunk_offset, history_prefix, self.trunk_len)
            self._update_trunk_topk(merge_key.next_read(), history_prefix + self.trunk_len, history_prefix,
                                    trunk_offset, tmp_idx, history_idx, next_idx, next_history_key)

        if tail_len > 0:
            parity = full_trunk_count % 2
            history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (parity, 0))
            next_history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (1 - parity, 0))
            history_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (parity, 0))
            next_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (1 - parity, 0))
            tail_offset = full_trunk_count * self.trunk_len
            history_prefix = cbd.dtypes.int64(self.topk_pad)
            if full_trunk_count == 0 and tail_len >= self.topk:
                history_prefix = cbd.dtypes.int64(0)
            self._prepare_trunk_keys(gm_sort_key, history_key, merge_key, tail_offset, history_prefix, tail_len)
            self._update_trunk_topk(merge_key.next_read(), history_prefix + tail_len, history_prefix, tail_offset,
                                    tmp_idx, history_idx, next_idx, next_history_key)

        final_slot = (full_trunk_count + cbd.dtypes.int64((1 if tail_len > 0 else 0))) % 2
        final_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (final_slot, 0))
        history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (final_slot, 0))
        self._emit_selected_values(final_idx, history_key, index_base, out_value_bits, output_idx_stage,
                                   output_valid_count)
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _emit_single_trunk(self, index_base, merge_read, out_idx, out_val, output_valid_count, tmp_idx):
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = cbd.reg.update_mask(count, elem_bits=32)[0]
                mask16 = cbd.reg.update_mask(count, elem_bits=16)[0]
                pos16 = cbd.reg.vload(tmp_idx, chunk * 64)
                pos32 = cbd.reg.vunpack(pos16, cbd.dtypes.uint32, part="lower")
                keys = cbd.reg.vgather(merge_read, pos16, mask=mask16)
                indices, value_bits = self._ranked_output_vf(keys, pos32, chunk, mask16, mask32, index_base,
                                                             output_valid_count)
                cbd.reg.vstore(out_idx, chunk * 64, indices, mask32)
                cbd.reg.vstore(out_val, chunk * 64, value_bits, mask16)
            cbd.reg.vmem_bar("vst_vld")

    @cbd.jit
    def _emit_selected_values(self, final_idx, history_key, index_base, out_value_bits, output_idx_stage,
                              output_valid_count):
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = cbd.reg.update_mask(count, elem_bits=32)[0]
                mask16 = cbd.reg.mask_and(cbd.reg.update_mask(count, elem_bits=16)[0],
                                          cbd.reg.update_mask(64, elem_bits=16)[0],
                                          exec_mask=cbd.reg.update_mask(64, elem_bits=16)[0])
                indices = cbd.reg.vadds(cbd.reg.vload(final_idx, chunk * 64), index_base, mask=mask32)
                keys = cbd.reg.vload(history_key, chunk * 64)
                value_bits = _decode_bf16_sort_key(keys, mask16)
                valid_rank32 = cbd.reg.vlts(cbd.reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count,
                                            mask=mask32)
                valid_rank16 = cbd.reg.vlts(cbd.reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count,
                                            mask=mask16)
                indices = cbd.reg.vselect(indices, cbd.reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                          cond_mask=valid_rank32)
                value_bits = cbd.reg.vselect(value_bits,
                                             cbd.reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                                             cond_mask=valid_rank16)
                cbd.reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
                cbd.reg.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            cbd.reg.vmem_bar("vst_vld")
