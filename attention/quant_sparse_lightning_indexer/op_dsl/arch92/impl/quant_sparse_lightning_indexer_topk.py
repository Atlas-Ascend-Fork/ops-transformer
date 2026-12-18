# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""局部 Radix TopK、LD 分轮归并和输出行初始化。"""

from __future__ import annotations

from typing import NamedTuple
import cannbotdsl as cbd
import cannbotdsl.reg as reg

from .quant_sparse_lightning_indexer_common import (
    BF16_NEG_INF_BITS,
    MAX_MERGE_PARTS,
    TOPK_TRUNK_LEN,
    ceil_div,
)


class LdMergeBuffers(NamedTuple):
    partial_indices: object
    partial_bits: object
    indices: object
    bits: object
    metadata: object


class LdMergeRows(NamedTuple):
    rows: object
    workers: object
    ld_start: object
    cu_seqlens_q: object
    query_tile_rows: object
    batch_count: object


class LdMergeOptions(NamedTuple):
    has_cu: object
    output_offset_address: object


class QsliMergeTopKWorkspace:
    """UB scratch shared by sequential Sparse and Candidate TopK stages."""

    def __init__(self, max_trunk_len: int, max_topk: int):
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.topk_pad = ceil_div(self.max_topk, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + self.max_trunk_len, 128) * 128
        self.merge_key = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, self.merge_len_pad)))
        self.tmp_idx = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((self.merge_len_pad,)))
        self.histogram = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((256,)))
        self.high_target_carrier = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((64,)))


class QsliRadixTopKSelector:
    """QSLI-local uint16 radix selector used by local TopK and LD merge."""

    def __init__(self, rank, topk_capacity: int, workspace: QsliMergeTopKWorkspace):
        self.topk = rank
        if topk_capacity <= 0:
            raise ValueError("ASC raw TopK requires positive topk")
        # The ASC VF works in fixed 16K trunks.  The number of complete trunks
        # and the final tail length are runtime values so one compiled kernel
        # can serve every supported S2.
        self.trunk_len = TOPK_TRUNK_LEN
        # ASC reserves history in 256-element units before the next trunk.
        self.topk_pad = ceil_div(topk_capacity, 256) * 256
        self.merge_len_pad = ceil_div(self.topk_pad + TOPK_TRUNK_LEN, 128) * 128
        self.workspace = workspace
        if (
            TOPK_TRUNK_LEN > workspace.max_trunk_len
            or topk_capacity > workspace.max_topk
            or self.merge_len_pad > workspace.merge_len_pad):
            raise ValueError("TopK selector exceeds the shared UB workspace")
        # Final V->MTE3 stages are selector-owned so Sparse and Candidate can
        # share computational scratch without racing each other's GM writes.
        self.output_idx_stage = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, topk_capacity)))
        self.output_value_bits_stage = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, topk_capacity)))

    @cbd.jit
    def _find_radix_positions(self, sort_key, valid_len, tmp_idx, histogram, high_target_carrier):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            # 统计排序键高八位的直方图。
            histogram_low_reg = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            histogram_high_reg = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range((valid_len + 255) // 256, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                _, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                histogram_low_reg = reg.vhistogram_accumulate(histogram_low_reg, high, mask=mask8, bin=0)
                histogram_high_reg = reg.vhistogram_accumulate(
                    histogram_high_reg, high, mask=mask8, bin=1)
            reg.vstore(histogram, 0, histogram_low_reg, full16)
            reg.vstore(histogram, 128, histogram_high_reg, full16)
            reg.vmem_bar("vst_vld")

            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            # 定位第 K 名所在的高字节桶。
            bottom_k = valid_len - self.topk + 1
            all_ones = reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=full16)
            hist0 = reg.vload(histogram, 0)
            hist1 = reg.vload(histogram, 128)
            candidate0 = reg.vselect(reg.varange(0, cbd.dtypes.uint16), all_ones,
                                     cond_mask=reg.vges(hist0, bottom_k, mask=full16))
            candidate1 = reg.vselect(reg.varange(128, cbd.dtypes.uint16), all_ones,
                                     cond_mask=reg.vges(hist1, bottom_k, mask=full16))
            high_target = reg.vmin(reg.vreduce_min(candidate0, mask=full16),
                                   reg.vreduce_min(candidate1, mask=full16), mask=lane0)
            reg.vstore(
                high_target_carrier,
                0,
                reg.vreinterpret(
                    reg.vunpack(high_target, cbd.dtypes.uint32, part="lower"), cbd.dtypes.int32),
                reg.update_mask(1, elem_bits=32)[0],)
            reg.vmem_bar("vst_vld")

        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            zero16 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            one16 = reg.vdups(1, cbd.dtypes.uint16, mask=full16)
            bottom_k = valid_len - self.topk + 1
            high_target = reg.vreinterpret_lanes(
                reg.vload_broadcast(high_target_carrier, 0, width="b16"), cbd.dtypes.uint16)
            high_target8 = reg.vreinterpret_lanes(
                reg.vload_broadcast(high_target_carrier, 0, width="b8"), cbd.dtypes.uint8)
            # 在命中的高字节桶内统计低八位。
            prev = reg.vsub(high_target, one16, mask=full16)
            is_zero = reg.veqs(high_target, 0, mask=full16)
            prev = reg.vselect(zero16, prev, cond_mask=is_zero)
            prev_count = zero16
            for base in cbd.range_constexpr(0, 256, 128):
                hv = reg.vload(histogram, base)
                idx = reg.varange(base, cbd.dtypes.uint16)
                at_prev = reg.veq(idx, prev, mask=full16)
                picked = reg.vselect(hv, zero16, cond_mask=at_prev)
                prev_count = reg.vadd(prev_count, reg.vreduce_max(picked, mask=full16), mask=full16)
            prev_count = reg.vselect(zero16, prev_count, cond_mask=is_zero)
            next_k = reg.vsub(
                reg.vdups(bottom_k, cbd.dtypes.uint16, mask=full16), prev_count, mask=full16)
            reg.vstore(tmp_idx, 0, next_k, lane0)

            l0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            l1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range((valid_len + 255) // 256, unroll=1):
                valid_count = valid_len - chunk * 256
                mask8 = reg.update_mask(valid_count, elem_bits=8)[0]
                low, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
                eq_high = reg.veq(high, high_target8, mask=mask8)
                l0 = reg.vhistogram_accumulate(l0, low, mask=eq_high, bin=0)
                l1 = reg.vhistogram_accumulate(l1, low, mask=eq_high, bin=1)
            reg.vstore(histogram, 0, l0, full16)
            reg.vstore(histogram, 128, l1, full16)
            reg.vmem_bar("vst_vld")

        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            lane0 = reg.update_mask(1, elem_bits=16)[0]
            next_k = reg.vload_broadcast(tmp_idx, 0)
            all_ones = reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=full16)
            # 定位低字节阈值，组成完整排序键。
            hist0 = reg.vload(histogram, 0)
            hist1 = reg.vload(histogram, 128)
            candidate0 = reg.vselect(reg.varange(0, cbd.dtypes.uint16), all_ones,
                                     cond_mask=reg.vge(hist0, next_k, mask=full16))
            candidate1 = reg.vselect(reg.varange(128, cbd.dtypes.uint16), all_ones,
                                     cond_mask=reg.vge(hist1, next_k, mask=full16))
            low_target = reg.vmin(reg.vreduce_min(candidate0, mask=full16),
                                  reg.vreduce_min(candidate1, mask=full16), mask=lane0)
            reg.vstore(tmp_idx, 0, low_target, lane0)
            reg.vmem_bar("vst_vld")

            full16 = reg.update_mask(128, elem_bits=16)[0]
            high_target = reg.vreinterpret_lanes(
                reg.vload_broadcast(high_target_carrier, 0, width="b16"), cbd.dtypes.uint16)
            low_target = reg.vload_broadcast(tmp_idx, 0)
            kth = reg.vbitwise_or(reg.vshl(high_target, 8, mask=full16), low_target, mask=full16)
            ureg = reg.vsqueeze_and_storeunalign_init(tmp_idx)
            valid_chunk_count = (valid_len + 127) // 128
            for chunk in cbd.range(valid_chunk_count, unroll=1):
                valid_count = valid_len - chunk * 128
                mask16 = reg.update_mask(valid_count, elem_bits=16)[0]
                keys = reg.vload(sort_key, chunk * 128)
                idx = reg.varange(chunk * 128, cbd.dtypes.uint16)
                reg.vsqueeze_and_storeunalign(
                    tmp_idx, 0, idx, ureg, mask=reg.vgt(keys, kth, mask=mask16))
            for chunk in cbd.range(valid_chunk_count, unroll=1):
                valid_count = valid_len - chunk * 128
                mask16 = reg.update_mask(valid_count, elem_bits=16)[0]
                keys = reg.vload(sort_key, chunk * 128)
                idx = reg.varange(chunk * 128, cbd.dtypes.uint16)
                reg.vsqueeze_and_storeunalign(
                    tmp_idx, 0, idx, ureg, mask=reg.veq(keys, kth, mask=mask16))
            reg.vsqueeze_and_storeunalign_finalize(tmp_idx, 0, ureg)
            reg.vmem_bar("vst_vld")


class LdTopKSelector(QsliRadixTopKSelector):
    def __init__(self, rank, topk_capacity):
        workspace = QsliMergeTopKWorkspace(TOPK_TRUNK_LEN, topk_capacity)
        super().__init__(rank, topk_capacity, workspace)
        self.ld_length = min(TOPK_TRUNK_LEN, MAX_MERGE_PARTS * topk_capacity)
        storage_length = ceil_div(self.ld_length, 128) * 128
        self.ld_indices = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, storage_length)))
        self.ld_bits = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((1, storage_length)))

    @cbd.jit
    def merge_ld(self, partial_indices, partial_bits, gm_sparse_indices, gm_selected_value_bits, valid_length,
                 output_offset=0, preloaded=False, write_output=True):
        if not preloaded:
            cbd.mem_copy(cbd.from_tensor(self.ld_indices, layout=cbd.make_layout((1, valid_length))),
                         partial_indices[0:1, 0:valid_length])
            cbd.mem_copy(cbd.from_tensor(self.ld_bits, layout=cbd.make_layout((1, valid_length))),
                         partial_bits[0:1, 0:valid_length])
        current_trunk = self.workspace.merge_key
        with cbd.vf(mode="simd"):
            mask16 = reg.update_mask(64, elem_bits=16)[0]
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            # Preserve the final partial vector when TopK is smaller than 64.
            for chunk in cbd.range((valid_length + 63) // 64, unroll=1):
                count = min(64, valid_length - chunk * 64)
                mask16 = reg.update_mask(count, elem_bits=16)[0]
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                bits = reg.vload(self.ld_bits, chunk * 64)
                indices = reg.vload(self.ld_indices, chunk * 64)
                positive_key = reg.vbitwise_xor(
                    bits, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16)
                negative_key = reg.vbitwise_xor(
                    bits, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask16), mask=mask16)
                negative = reg.veqs(
                    reg.vbitwise_and(
                        bits, reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask16), mask=mask16),
                    0x8000,
                    mask=mask16,)
                keys = reg.vselect(negative_key, positive_key, cond_mask=negative)
                valid32 = reg.vselect(reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                      reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.vges(indices, 0, mask=mask32))
                valid16 = reg.vpack(
                    reg.vreinterpret(valid32, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                keys = reg.vselect(keys, reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                   cond_mask=reg.veqs(valid16, 1, mask=mask16))
                reg.vstore(current_trunk, chunk * 64, keys, mask16)
            reg.vmem_bar("vst_vld")
        self._find_radix_positions(current_trunk, valid_length, self.workspace.tmp_idx, self.workspace.histogram,
                                   self.workspace.high_target_carrier)
        output_idx_stage = self.output_idx_stage
        out_value_bits = self.output_value_bits_stage
        output_valid_count = cbd.dtypes.int32(self.topk)
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                positions = reg.vunpack(
                    reg.vload(self.workspace.tmp_idx, chunk * 64), cbd.dtypes.uint32, part="lower")
                indices = reg.vgather(
                    self.ld_indices, reg.vreinterpret(positions, cbd.dtypes.uint32), mask=mask32)
                positions16 = reg.vload(self.workspace.tmp_idx, chunk * 64)
                keys = reg.vgather(current_trunk, positions16, mask=mask16)
                value_bits = reg.vgather(self.ld_bits, positions16, mask=mask16)
                _valid_rank32 = reg.vlts(
                    reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask32)
                _valid_rank16 = reg.vlts(
                    reg.varange(chunk * 64, cbd.dtypes.uint16), output_valid_count, mask=mask16)
                key_valid16 = reg.vselect(reg.vdups(1, cbd.dtypes.uint16, mask=mask16),
                                          reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                          cond_mask=reg.vges(keys, 1, mask=mask16))
                key_valid32 = reg.vunpack(key_valid16, cbd.dtypes.uint32, part="lower")
                indices = reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.veqs(key_valid32, 1, mask=mask32))
                valid_flags32 = reg.vselect(reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                            reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                            cond_mask=reg.vges(indices, 0, mask=mask32))
                valid_flags16 = reg.vpack(
                    reg.vreinterpret(valid_flags32, cbd.dtypes.uint32), cbd.dtypes.uint16, part="lower")
                indices = reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.vges(indices, 0, mask=mask32))
                value_bits = reg.vselect(value_bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                                         cond_mask=reg.veqs(valid_flags16, 1, mask=mask16))
                indices = reg.vselect(reg.vadds(indices, output_offset, mask=mask32),
                                      reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.veqs(valid_flags32, 1, mask=mask32))
                reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
                reg.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            reg.vmem_bar("vst_vld")
        if write_output:
            cbd.mem_copy(gm_sparse_indices, output_idx_stage[0:1, 0 : self.topk])
            cbd.mem_copy(gm_selected_value_bits, out_value_bits[0:1, 0 : self.topk])

    @cbd.jit
    def process_ld_topk(self, buffers, rows, options):
        partial_indices, partial_bits, indices, bits, metadata = buffers
        rows, workers, ld_start, cu_seqlens_q, query_tile_rows, batch_count = rows
        has_cu, output_offset_address = options
        vector_idx = cbd.dtypes.int64(cbd.get_block_idx())
        ld_record_idx = ld_start + vector_idx
        if vector_idx < workers and metadata[ld_record_idx, 0] != 0:
            batch_idx = cbd.dtypes.int64(metadata[ld_record_idx, 1])
            query_begin = cbd.dtypes.int64(0)
            if has_cu:
                query_begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
            else:
                query_begin = batch_idx * (rows // batch_count)
            row_base = query_begin + cbd.dtypes.int64(metadata[ld_record_idx, 2]) * query_tile_rows
            workspace_begin = cbd.dtypes.int64(metadata[ld_record_idx, 3])
            part_count = cbd.dtypes.int64(metadata[ld_record_idx, 4])
            m_begin = cbd.dtypes.int64(metadata[ld_record_idx, 5])
            m_end = m_begin + cbd.dtypes.int64(metadata[ld_record_idx, 6])
            for m in cbd.range(m_begin, m_end, unroll=1):
                row = row_base + m
                output_offset = cbd.dtypes.int32(0)
                if output_offset_address != 0:
                    offsets = cbd.make_tensor(
                        cbd.tensor.make_pointer(
                            cbd.dtypes.int32, cbd.dtypes.int64(output_offset_address), cbd.MemLoc.GM),
                        cbd.make_layout((rows, 1), stride=(1, 1)),)
                    output_offset = offsets[row, 0]
                round_parts = min(MAX_MERGE_PARTS, TOPK_TRUNK_LEN // self.topk) - 1
                aligned = self.topk % 16 == 0
                for first in cbd.range(0, part_count, round_parts, unroll=1):
                    count = min(part_count - first, round_parts)
                    carry = cbd.dtypes.int64((1 if first > 0 else 0))
                    cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.MTE2, 5)
                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.MTE2, 5)
                    if first > 0:
                        if not aligned:
                            # Carry remains in UB until the final merge round.
                            cbd.mem_copy(cbd.from_tensor(self.ld_indices, layout=cbd.make_layout((1, self.topk))),
                                         self.output_idx_stage[0:1, 0 : self.topk])
                            cbd.mem_copy(cbd.from_tensor(self.ld_bits, layout=cbd.make_layout((1, self.topk))),
                                         self.output_value_bits_stage[0:1, 0 : self.topk])
                        else:
                            cbd.mem_copy(cbd.from_tensor(self.ld_indices, layout=cbd.make_layout((1, self.topk))),
                                         indices[row : row + 1, 0 : self.topk])
                            cbd.mem_copy(cbd.from_tensor(self.ld_bits, layout=cbd.make_layout((1, self.topk))),
                                         bits[row : row + 1, 0 : self.topk])
                    for part in cbd.range(0, count, unroll=1):
                        source_row = (workspace_begin + first + part) * query_tile_rows + m
                        if not aligned:
                            # Packed row offsets are not DMA aligned; keep these copies on the scalar unit.
                            for element in cbd.range(self.topk, unroll=1):
                                destination = (part + carry) * self.topk + element
                                self.ld_indices[0, destination] = partial_indices[source_row, element]
                                self.ld_bits[0, destination] = partial_bits[source_row, element]
                        else:
                            cbd.mem_copy(
                                self.ld_indices[
                                    0:1, (part + carry) * self.topk : (part + carry + 1) * self.topk],
                                partial_indices[source_row : source_row + 1, 0 : self.topk],)
                            cbd.mem_copy(
                                self.ld_bits[
                                    0:1, (part + carry) * self.topk : (part + carry + 1) * self.topk],
                                partial_bits[source_row : source_row + 1, 0 : self.topk],)
                    cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE2, cbd.PIPE.V, 5)
                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE2, cbd.PIPE.V, 5)
                    offset = cbd.dtypes.int32((output_offset if first + count == part_count else 0))
                    self.merge_ld(partial_indices, partial_bits, indices[row : row + 1, 0 : self.topk],
                                  bits[row : row + 1, 0 : self.topk], (count + carry) * self.topk, offset, True,
                                  first + count == part_count if not aligned else True)
                    cbd.ops.sync.vec_sync_notify(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 5)
                    cbd.ops.sync.vec_sync_wait(cbd.PIPE.MTE3, cbd.PIPE.MTE2, 5)


class QsliLocalTopKWorkspace:
    """Only radix scratch is needed for QSLI's single candidate trunk."""

    def __init__(self, max_trunk_len, max_topk):
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.merge_len_pad = ceil_div(ceil_div(self.max_topk, 256) * 256 + self.max_trunk_len, 128) * 128
        self.tmp_idx = cbd.Buffer(
            cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((self.merge_len_pad,)))
        self.histogram = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint16, cbd.make_layout((256,)))
        self.high_target_carrier = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((64,)))


class QsliLocalTopKSelector(QsliRadixTopKSelector):
    """QSLI scores fit one 16K trunk; select directly from the producer UB."""

    @cbd.jit
    def select_local_positions(self, keys, total_tokens, output_valid_count, gm_bits, need_values):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            zero = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range(total_tokens // 128, (self.topk + 127) // 128, unroll=1):
                reg.vstore(keys, chunk * 128, zero, full16)
            reg.vmem_bar("vst_vld")
        self._find_radix_positions(keys, max(total_tokens, self.topk), self.workspace.tmp_idx,
                                   self.workspace.histogram, self.workspace.high_target_carrier)
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                positions = reg.vunpack(
                    reg.vload(self.workspace.tmp_idx, chunk * 64), cbd.dtypes.uint32, part="lower")
                valid = reg.vlts(
                    reg.varange(chunk * 64, cbd.dtypes.uint32), output_valid_count, mask=mask)
                reg.vstore(
                    self.output_idx_stage,
                    chunk * 64,
                    reg.vselect(reg.vreinterpret(positions, cbd.dtypes.int32),
                                reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid),
                    mask,)
            reg.vmem_bar("vst_vld")
        if need_values != 0:
            with cbd.vf(mode="simd"):
                for chunk in cbd.range((self.topk + 127) // 128, unroll=1):
                    mask = reg.update_mask(self.topk - chunk * 128, elem_bits=16)[0]
                    pos = reg.vload(self.workspace.tmp_idx, chunk * 128)
                    selected = reg.vgather(keys, pos, mask=mask)
                    sign = reg.vdups(0x8000, cbd.dtypes.uint16, mask=mask)
                    positive = reg.veq(reg.vbitwise_and(selected, sign, mask=mask), sign, mask=mask)
                    bits = reg.vselect(
                        reg.vbitwise_xor(selected, sign, mask=mask),
                        reg.vbitwise_xor(
                            selected, reg.vdups(0xFFFF, cbd.dtypes.uint16, mask=mask), mask=mask),
                        cond_mask=positive,)
                    valid = reg.vlts(
                        reg.varange(chunk * 128, cbd.dtypes.uint16), output_valid_count, mask=mask)
                    reg.vstore(
                        self.output_value_bits_stage,
                        chunk * 128,
                        reg.vselect(bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask),
                                    cond_mask=valid),
                        mask,)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(gm_bits, self.output_value_bits_stage[0:1, 0 : self.topk])


class QsliOutputWriter:
    """Initialize public rows inside the fused kernel."""

    def __init__(self, public_topk, index_ub, value_ub):
        self.public_topk = public_topk
        self.index_ub = index_ub
        self.value_ub = value_ub

    @cbd.jit
    def initialize(self, sparse_indices, sparse_value_bits, query_row):
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.public_topk + 63) // 64, unroll=1):
                count = self.public_topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                reg.vstore(
                    self.index_ub, chunk * 64, reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
                reg.vstore(self.value_ub, chunk * 64, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                           mask16)
            reg.vmem_bar("vst_vld")

        cbd.mem_copy(sparse_indices[query_row : query_row + 1, 0 : self.public_topk],
                     self.index_ub[0:1, 0 : self.public_topk])
        cbd.mem_copy(sparse_value_bits[query_row : query_row + 1, 0 : self.public_topk],
                     self.value_ub[0:1, 0 : self.public_topk])
