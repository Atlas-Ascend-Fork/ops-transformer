# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off
"""QLIv2 token 和 Candidate 的分片选位与跨核归并。"""

from __future__ import annotations

import cannbotdsl as cbd
import cannbotdsl.reg as reg

from . import quant_lightning_indexer_v2_common as qlicommon


TOPK_TRUNK_LEN = 26624
VEC_TILE = 128
BF16_NEG_INF_BITS = 0xFF80
TOPK_SELECT_POOL_CAPACITY = 18432
TOPK_SELECT_COMPACT_LIMIT = 2048
PAGE_MAP_CAPACITY = 1024
TOPK_SELECT_PAGE_SIZE = 4096
TOPK_SELECT_PAGE_BITS = TOPK_SELECT_PAGE_SIZE.bit_length() - 1


assert TOPK_SELECT_PAGE_SIZE == 1 << TOPK_SELECT_PAGE_BITS
POOL_ALIGNMENT_ELEMENTS = VEC_TILE


@cbd.jit
def _load_positions_vf(positions, offset):
    unpacked = reg.vload_unpack(positions, offset, unpack_mode=reg.UnpackMode.B16_TO_B32)
    return reg.vreinterpret(unpacked, cbd.dtypes.uint32)


@cbd.jit
def _decode_bf16_sort_key(keys, mask):
    flip = reg.vselect(reg.vdups(qlicommon.BF16_SIGN_BIT, cbd.dtypes.uint16, mask=mask),
                       reg.vdups(qlicommon.UINT16_ALL_BITS, cbd.dtypes.uint16, mask=mask),
                       cond_mask=reg.vges(keys, qlicommon.BF16_SIGN_BIT, mask=mask))
    return reg.vbitwise_xor(keys, flip, mask=mask)


@cbd.jit
def build_cv_topk_workspace(topk, candidate_topk, candidate_enabled, double_buffered):
    """根据历史 TopK 和结果暂存的容量选择单段长度。"""
    topk_trunk_len = TOPK_TRUNK_LEN if double_buffered else qlicommon.RADIX_TRUNK_LEN
    if cbd.const_expr(candidate_enabled):
        # 两组历史结果与输出槽常驻，剩余空间平分给 uint16 合并键和位置。
        history = qlicommon.ceil_div(max(topk, candidate_topk), 256) * 256
        history_bytes = 2 * history * (2 + 4)
        output_bytes = (topk + candidate_topk) * (2 + 4) + 4 * qlicommon.UB_ALIGNMENT_BYTES
        available = (qlicommon.UB_CAPACITY_BYTES - history_bytes - output_bytes) // 4 - history
        if cbd.const_expr(available >= 2 * qlicommon.RADIX_TRUNK_LEN):
            topk_trunk_len = 2 * qlicommon.RADIX_TRUNK_LEN
        elif cbd.const_expr(available < qlicommon.RADIX_TRUNK_LEN):
            topk_trunk_len = qlicommon.RADIX_TRUNK_LEN // 2
    return QliRadixTopKWorkspace(topk_trunk_len, max(topk, candidate_topk if candidate_enabled else 1),
                                 double_buffered=double_buffered)


class QliRadixTopKWorkspace:
    """UB scratch shared by sequential Sparse and Candidate TopK stages."""

    def __init__(self, max_trunk_len: int, max_topk: int, double_buffered: bool = False, merge_only=False):
        self.max_trunk_len = int(max_trunk_len)
        self.max_topk = int(max_topk)
        self.double_buffered = bool(double_buffered)
        self.topk_pad = qlicommon.ceil_div(self.max_topk, 256) * 256
        self.merge_len_pad = qlicommon.ceil_div(self.topk_pad + self.max_trunk_len, 128) * 128
        self.ub = qlicommon.UbWorkspace()
        self.score_end = 0
        self.weight_slots = 0
        self._allocate_buffers(merge_only)

    def _allocate_buffers(self, merge_only=False):
        self.merge_key = self.ub.ring((1, self.merge_len_pad), cbd.dtypes.uint16,
                                         depth=2 if self.double_buffered else 1)
        self._allocate_index_scratch(merge_only)
        if not merge_only:
            self.history_idx = self.ub.buffer((2, self.topk_pad), cbd.dtypes.int32)
            self.next_idx = self.history_idx

    def _allocate_index_scratch(self, merge_only=False):
        self.tmp_idx = self.ub.buffer((self.merge_len_pad,), cbd.dtypes.uint16)
        if not merge_only:
            self.history_key = self.ub.buffer((2, self.topk_pad), cbd.dtypes.uint16)
            self.next_history_key = self.history_key


class QliDirectRowWriter:
    """按现有索引和分数槽直接写空行或可见前缀。"""

    @cbd.jit
    def store_empty_indices(self, gm_indices: cbd.Tensor):
        """Fill the entire public index row with the invalid index."""
        idx_write = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                mask32 = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                reg.vstore(idx_write, chunk * 64, reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def store_empty_row(self, gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor):
        """Store the public empty-TopK representation without scanning GM."""
        idx_write = self.output_idx_stage.next_write()
        val_write = self.output_value_bits_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                reg.vstore(idx_write, chunk * 64, reg.vdups(-1, cbd.dtypes.int32, mask=mask32), mask32)
                reg.vstore(val_write, chunk * 64, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16), mask16)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def store_index_prefix(self, gm_indices, valid_count, index_base):
        out = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=4):
                mask = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
                rank = reg.varange(chunk * 64, cbd.dtypes.int32)
                valid = reg.vlts(rank, valid_count, mask=mask)
                indices = reg.vadds(rank, index_base, mask=mask)
                reg.vstore(out, chunk * 64,
                           reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask), cond_mask=valid), mask)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _emit_visible_prefix(self, gm_keys, count, output_indices, output_bits, index_base, need_values):
        """Every visible token is selected. Copy its value directly for LD or value output."""
        if need_values:
            values = self.output_value_bits_stage.next_write()
            if count > 0:
                cbd.mem_copy(values[0:1, 0:count], gm_keys[0:1, 0:count])
            with cbd.vf(mode="simd"):
                for chunk in cbd.range((self.topk + 127) // 128, unroll=1):
                    mask = reg.update_mask(self.topk - chunk * 128, elem_bits=16)[0]
                    valid = reg.vlts(reg.varange(chunk * 128, cbd.dtypes.uint16), count, mask=mask)
                    keys = reg.vload(values, chunk * 128)
                    bits = _decode_bf16_sort_key(keys, mask)
                    reg.vstore(values, chunk * 128,
                               reg.vselect(bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16,
                                                           mask=mask), cond_mask=valid),
                               mask)
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(output_bits,
                         cbd.from_tensor(self.output_value_bits_stage.next_read(),
                                         layout=cbd.make_layout((1, self.topk))))
        self.store_index_prefix(output_indices, count, index_base)


@cbd.jit
def _find_high_byte_threshold_vf(histogram_low_reg, histogram_high_reg, bottom_k):
    full16 = reg.update_mask(128, elem_bits=16)[0]
    all_ones = reg.vdups(qlicommon.UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
    candidate0 = reg.vselect(reg.varange(0, cbd.dtypes.uint16), all_ones,
                             cond_mask=reg.vges(histogram_low_reg, bottom_k, mask=full16))
    candidate1 = reg.vselect(reg.varange(128, cbd.dtypes.uint16), all_ones,
                             cond_mask=reg.vges(histogram_high_reg, bottom_k, mask=full16))
    high_target = reg.vreduce_min(reg.vmin(candidate0, candidate1, mask=full16), mask=full16)
    full16 = reg.update_mask(128, elem_bits=16)[0]
    zero16 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    one16 = reg.vdups(1, cbd.dtypes.uint16, mask=full16)
    high_target = reg.vdup(high_target, mask=full16)
    high_target8 = reg.vreinterpret_lanes(reg.vbitwise_or(high_target, reg.vshl(high_target, 8,
                                                                                mask=full16), mask=full16),
                                          cbd.dtypes.uint8)
    prev = reg.vsub(high_target, one16, mask=full16)
    is_zero = reg.veqs(high_target, 0, mask=full16)
    prev = reg.vselect(zero16, prev, cond_mask=is_zero)
    prev_lane = reg.vbitwise_and(prev, reg.vdups(127, cbd.dtypes.uint16, mask=full16), mask=full16)
    prev0 = reg.vgather_reg(histogram_low_reg, prev_lane)
    prev1 = reg.vgather_reg(histogram_high_reg, prev_lane)
    prev_count = reg.vselect(prev0, prev1, cond_mask=reg.vlts(prev, 128, mask=full16))
    prev_count = reg.vselect(zero16, prev_count, cond_mask=is_zero)
    next_k = reg.vsub(reg.vdups(bottom_k, cbd.dtypes.uint16, mask=full16), prev_count, mask=full16)
    next_k_register = reg.vdup(next_k, mask=full16)
    return high_target, high_target8, next_k_register, full16


@cbd.jit
def _scan_low_histogram_vf(sort_key, valid_len, high_target8, full16):
    l0c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    l1c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    l0c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    l1c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    l0c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    l1c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    l0c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    l1c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
    full8 = reg.update_mask(256, elem_bits=8)[0]
    for block in cbd.range(valid_len // 1024, unroll=1):
        low, high = reg.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
        eq_high = reg.veq(high, high_target8, mask=full8)
        l0c0 = reg.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
        l1c0 = reg.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
        low, high = reg.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
        eq_high = reg.veq(high, high_target8, mask=full8)
        l0c1 = reg.vhistogram_accumulate(l0c1, low, mask=eq_high, bin=0)
        l1c1 = reg.vhistogram_accumulate(l1c1, low, mask=eq_high, bin=1)
        low, high = reg.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
        eq_high = reg.veq(high, high_target8, mask=full8)
        l0c2 = reg.vhistogram_accumulate(l0c2, low, mask=eq_high, bin=0)
        l1c2 = reg.vhistogram_accumulate(l1c2, low, mask=eq_high, bin=1)
        low, high = reg.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
        eq_high = reg.veq(high, high_target8, mask=full8)
        l0c3 = reg.vhistogram_accumulate(l0c3, low, mask=eq_high, bin=0)
        l1c3 = reg.vhistogram_accumulate(l1c3, low, mask=eq_high, bin=1)
    for chunk in cbd.range(valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1):
        mask8 = reg.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
        low, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
        eq_high = reg.veq(high, high_target8, mask=mask8)
        l0c0 = reg.vhistogram_accumulate(l0c0, low, mask=eq_high, bin=0)
        l1c0 = reg.vhistogram_accumulate(l1c0, low, mask=eq_high, bin=1)
    l0 = reg.vadd(l0c0, l0c1, mask=full16)
    l0 = reg.vadd(l0, l0c2, mask=full16)
    l0 = reg.vadd(l0, l0c3, mask=full16)
    l1 = reg.vadd(l1c0, l1c1, mask=full16)
    l1 = reg.vadd(l1, l1c2, mask=full16)
    l1 = reg.vadd(l1, l1c3, mask=full16)
    return l0, l1


@cbd.jit
def _find_low_byte_threshold_vf(high_target, l0, l1, next_k):
    full16 = reg.update_mask(128, elem_bits=16)[0]
    all_ones = reg.vdups(qlicommon.UINT16_ALL_BITS, cbd.dtypes.uint16, mask=full16)
    candidate0 = reg.vselect(reg.varange(0, cbd.dtypes.uint16), all_ones, cond_mask=reg.vge(l0, next_k, mask=full16))
    candidate1 = reg.vselect(reg.varange(128, cbd.dtypes.uint16), all_ones,
                             cond_mask=reg.vge(l1, next_k, mask=full16))
    low_target = reg.vreduce_min(reg.vmin(candidate0, candidate1, mask=full16), mask=full16)
    full16 = reg.update_mask(128, elem_bits=16)[0]
    low_target = reg.vdup(low_target, mask=full16)
    kth = reg.vbitwise_or(reg.vshl(high_target, 8, mask=full16), low_target, mask=full16)
    return kth


class QliRadixTopK(QliDirectRowWriter):
    """按行执行 Radix 选位，超出单段容量时逐段归并。"""

    def __init__(self, topk: int, workspace: QliRadixTopKWorkspace, trunk_len=None, rank=None, output_depth=1):
        self.single_trunk_only = False
        self.topk = topk if rank is None else rank
        self.topk_capacity = int(topk)
        self.dynamic_rank = rank is not None
        if self.topk_capacity <= 0:
            raise ValueError("TopK requires positive topk")
        # 单段容量在编译期确定，实际段数和尾段长度在运行时计算。
        self.trunk_len = workspace.max_trunk_len if trunk_len is None else trunk_len
        # ASC reserves history in 256-element units before the next trunk.
        self.topk_pad = qlicommon.ceil_div(self.topk_capacity, 256) * 256
        self.merge_len_pad = qlicommon.ceil_div(self.topk_pad + self.trunk_len, 128) * 128
        self.workspace = workspace
        self.double_buffered = workspace.double_buffered
        if (
            self.trunk_len > workspace.max_trunk_len
            or self.topk_capacity > workspace.max_topk
            or self.merge_len_pad > workspace.merge_len_pad):
            raise ValueError("TopK selector exceeds the shared UB workspace")
        # Token 和 Candidate 共享计算区，输出环独立，避免覆盖尚未搬出的数据。
        self.ub = workspace.ub
        self.output_idx_stage = self.ub.ring((1, self.topk_capacity), cbd.dtypes.int32, depth=output_depth)
        # 输出槽覆盖整条向量读宽，搬出仍只写实际元素数。
        value_elements = qlicommon.ceil_div(self.topk_capacity, VEC_TILE) * VEC_TILE
        if workspace.score_end:
            self.ub.end = max(self.ub.end, workspace.score_end)
            value_elements = max(value_elements, workspace.weight_slots)
        self.output_value_bits_stage = self.ub.ring((1, value_elements), cbd.dtypes.uint16, depth=output_depth)

    @cbd.jit
    def _collect_threshold_indices_vf(self, sort_key, valid_len, tmp_idx, kth):
        ureg = reg.vsqueeze_and_storeunalign_init(tmp_idx)
        valid_chunk_count = (valid_len + 127) // 128
        for chunk in cbd.range(valid_chunk_count, unroll=4):
            valid_count = valid_len - chunk * 128
            mask16 = reg.update_mask(valid_count, elem_bits=16)[0]
            keys = reg.vload(sort_key, chunk * 128)
            idx = reg.varange(chunk * 128, cbd.dtypes.uint16)
            reg.vsqueeze_and_storeunalign(tmp_idx, 0, idx, ureg, mask=reg.vgt(keys, kth, mask=mask16))
        for chunk in cbd.range(valid_chunk_count, unroll=4):
            valid_count = valid_len - chunk * 128
            mask16 = reg.update_mask(valid_count, elem_bits=16)[0]
            keys = reg.vload(sort_key, chunk * 128)
            idx = reg.varange(chunk * 128, cbd.dtypes.uint16)
            reg.vsqueeze_and_storeunalign(tmp_idx, 0, idx, ureg, mask=reg.veq(keys, kth, mask=mask16))
        reg.vsqueeze_and_storeunalign_finalize(tmp_idx, 0, ureg)

    @cbd.jit
    def _emit_indices_only_vf(self, tmp, out, index_base):
        # 可见前缀已单独写出，进入选位后前 TopK 个位置均有效。
        for chunk in cbd.range((self.topk + 63) // 64, unroll=4):
            mask = reg.update_mask(self.topk - chunk * 64, elem_bits=32)[0]
            positions = _load_positions_vf(tmp, chunk * 64)
            indices = reg.vadds(reg.vreinterpret(positions, cbd.dtypes.int32), index_base, mask=mask)
            reg.vstore(out, chunk * 64, indices, mask)

    @cbd.jit
    def _select_from_high_histogram_vf(self, sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg,
                                       threshold_out=None):
        # 高字节筛出区间，仅在命中区间内统计低字节。最后先收大于阈值的索引，再按原序补齐相等项。
        high_target, high_target8, next_k, full16 = _find_high_byte_threshold_vf(histogram_low_reg, histogram_high_reg,
                                                                                 valid_len - self.topk + 1)
        low0, low1 = _scan_low_histogram_vf(sort_key, valid_len, high_target8, full16)
        kth = _find_low_byte_threshold_vf(high_target, low0, low1, next_k)
        if cbd.const_expr(threshold_out is not None):
            reg.vstore(threshold_out, 0, kth, reg.update_mask(1, elem_bits=16)[0])
        self._collect_threshold_indices_vf(sort_key, valid_len, tmp_idx, kth)
        reg.vmem_bar("vst_vld")

    @cbd.jit
    def _scan_high_histogram_vf(self, sort_key, valid_len):
        full16 = reg.update_mask(128, elem_bits=16)[0]
        h0c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c0 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c1 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c2 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h0c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        h1c3 = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
        full8 = reg.update_mask(256, elem_bits=8)[0]
        for block in cbd.range(valid_len // 1024, unroll=1):
            _, high = reg.vload_deinterleave(sort_key, block * 1024 + 0, width="b8")
            h0c0 = reg.vhistogram_accumulate(h0c0, high, mask=full8, bin=0)
            h1c0 = reg.vhistogram_accumulate(h1c0, high, mask=full8, bin=1)
            _, high = reg.vload_deinterleave(sort_key, block * 1024 + 256, width="b8")
            h0c1 = reg.vhistogram_accumulate(h0c1, high, mask=full8, bin=0)
            h1c1 = reg.vhistogram_accumulate(h1c1, high, mask=full8, bin=1)
            _, high = reg.vload_deinterleave(sort_key, block * 1024 + 512, width="b8")
            h0c2 = reg.vhistogram_accumulate(h0c2, high, mask=full8, bin=0)
            h1c2 = reg.vhistogram_accumulate(h1c2, high, mask=full8, bin=1)
            _, high = reg.vload_deinterleave(sort_key, block * 1024 + 768, width="b8")
            h0c3 = reg.vhistogram_accumulate(h0c3, high, mask=full8, bin=0)
            h1c3 = reg.vhistogram_accumulate(h1c3, high, mask=full8, bin=1)
        for chunk in cbd.range(valid_len // 1024 * 4, (valid_len + 255) // 256, unroll=1):
            mask8 = reg.update_mask(valid_len - chunk * 256, elem_bits=8)[0]
            _, high = reg.vload_deinterleave(sort_key, chunk * 256, width="b8")
            h0c0 = reg.vhistogram_accumulate(h0c0, high, mask=mask8, bin=0)
            h1c0 = reg.vhistogram_accumulate(h1c0, high, mask=mask8, bin=1)
        histogram_low_reg = reg.vadd(h0c0, h0c1, mask=full16)
        histogram_low_reg = reg.vadd(histogram_low_reg, h0c2, mask=full16)
        histogram_low_reg = reg.vadd(histogram_low_reg, h0c3, mask=full16)
        histogram_high_reg = reg.vadd(h1c0, h1c1, mask=full16)
        histogram_high_reg = reg.vadd(histogram_high_reg, h1c2, mask=full16)
        histogram_high_reg = reg.vadd(histogram_high_reg, h1c3, mask=full16)
        return (histogram_low_reg, histogram_high_reg)

    @cbd.jit
    def _prepare_trunk_keys(self, gm_keys, history, merge, source_offset, history_prefix, length):
        copied = ((length + 127) // 128) * 128
        # 新键直搬到历史键之后，首段没有历史前缀。
        merge_slot = merge.next_write()
        cbd.mem_copy(cbd.from_tensor(merge_slot[0:, history_prefix:], layout=cbd.make_layout((1, copied))),
                     gm_keys[0:1, source_offset : source_offset + copied])
        if history_prefix != 0:
            with cbd.vf(mode="simd"):
                mask = reg.update_mask(128, elem_bits=16)[0]
                for chunk in cbd.range(history_prefix // 128, unroll=1):
                    reg.vstore(merge_slot, chunk * 128, reg.vload(history, chunk * 128), mask)
                reg.vmem_bar("vst_vld")

    @cbd.jit
    def _find_indices(self, sort_key, valid_len, tmp_idx, threshold_out=None):
        with cbd.vf(mode="simd"):
            self._find_indices_vf(sort_key, valid_len, tmp_idx, threshold_out)

    @cbd.jit
    def _find_indices_vf(self, sort_key, valid_len, tmp_idx, threshold_out=None):
        histogram_low_reg, histogram_high_reg = self._scan_high_histogram_vf(sort_key, valid_len)
        self._select_from_high_histogram_vf(sort_key, valid_len, tmp_idx, histogram_low_reg, histogram_high_reg,
                                            threshold_out)

    @cbd.jit
    def _gather_selected_indices_vf(self, sort_key, valid_len, history_prefix, current_global_base, tmp_idx,
                                    history_idx_in, history_idx_out, next_history_key):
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
                mask16 = reg.update_mask(count, elem_bits=16)[0]
                pos16 = reg.vload(tmp_idx, chunk * 128)
                selected_key = reg.vgather(sort_key, pos16, mask=mask16)
                reg.vstore(next_history_key, chunk * 128, selected_key, mask16)

            # ASC FindRealIndexVFImpl loads the same compacted positions with
            # DIST_UNPACK_B16, yielding 64 uint32 lanes for history/current
            # index mapping.  Keep this separate from the value gather above.
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                pos16 = reg.vload(tmp_idx, chunk * 64)
                pos32 = reg.vunpack(pos16, cbd.dtypes.uint32, part="lower")
                is_current = reg.vges(pos32, history_prefix, mask=mask32)
                is_history = reg.vlts(pos32, history_prefix, mask=mask32)
                old_idx = reg.vgather(history_idx_in, pos32, mask=is_history)
                current_idx = reg.vadds(reg.vreinterpret(pos32, cbd.dtypes.int32), current_global_base - history_prefix,
                                        mask=mask32)
                global_idx = reg.vselect(current_idx, old_idx, cond_mask=is_current)
                reg.vstore(history_idx_out, chunk * 64, global_idx, mask32)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def process_topk(self, gm_keys, workspace_row, valid_s2, gm_indices, gm_bits, index_base, need_values,
                     merge_mode):
        self.select_topk_from_keys(gm_keys[workspace_row:, 0:], valid_s2, gm_indices, gm_bits,
                                   index_base, need_values)

    @cbd.jit
    def select_topk_from_keys(self, gm_sort_key: cbd.Tensor, visible, gm_sparse_indices: cbd.Tensor,
                              gm_selected_value_bits: cbd.Tensor, index_base, need_values):
        # Token 和候选块均只读取行内有效前缀。
        total_tokens = cbd.dtypes.int64(visible)
        if visible <= self.topk:
            self._emit_visible_prefix(gm_sort_key, visible, gm_sparse_indices, gm_selected_value_bits, index_base,
                                      need_values)
        elif total_tokens <= self.trunk_len:
            # 单段直接搬入最终槽，按需写出分数。
            self._select_single_trunk_from_gm(gm_sort_key, total_tokens, gm_sparse_indices,
                                              gm_selected_value_bits, index_base, need_values)
        elif cbd.const_expr(not self.single_trunk_only):
            # 多 trunk 逐段读键，每轮归并历史 TopK 和本段新键。
            self._select_multiple_trunks(gm_sort_key, total_tokens, gm_sparse_indices, gm_selected_value_bits,
                                         index_base)

    @cbd.jit
    def _select_single_trunk_from_gm(self, gm_sort_key, total_tokens, gm_sparse_indices,
                                     gm_selected_value_bits, index_base, need_values):
        merge_key = self.workspace.merge_key
        tmp_idx = self.workspace.tmp_idx
        cbd.mem_copy(cbd.from_tensor(merge_key.next_write(), layout=cbd.make_layout((1, total_tokens))),
                     gm_sort_key[0:1, 0:total_tokens])
        merge_read = merge_key.next_read()
        out = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            self._find_indices_vf(merge_read, total_tokens, tmp_idx)
            self._emit_indices_only_vf(tmp_idx, out, index_base)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        if need_values != 0:
            self._store_selected_bits(merge_read, tmp_idx, gm_selected_value_bits)

    @cbd.jit
    def _store_selected_bits(self, keys, positions, output):
        """位置已选定，按 128 个 BF16 一组取回分数。"""
        bits = self.output_value_bits_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 127) // 128, unroll=2):
                mask = reg.update_mask(self.topk - chunk * 128, elem_bits=16)[0]
                selected = reg.vgather(keys, reg.vload(positions, chunk * 128), mask=mask)
                reg.vstore(bits, chunk * 128, _decode_bf16_sort_key(selected, mask), mask)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(output,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _select_multiple_trunks(self, gm_sort_key: cbd.Tensor, total_tokens,
                                gm_sparse_indices: cbd.Tensor, gm_selected_value_bits: cbd.Tensor, index_base):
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
            init_mask16 = reg.update_mask(128, elem_bits=16)[0]
            init_mask32 = reg.update_mask(64, elem_bits=32)[0]
            zero16 = reg.vdups(0, cbd.dtypes.uint16, mask=init_mask16)
            zero32 = reg.vdups(0, cbd.dtypes.int32, mask=init_mask32)
            for chunk in cbd.range(qlicommon.ceil_div(self.topk_pad * 2, 128), unroll=1):
                reg.vstore(history_key, chunk * 128, zero16, init_mask16)
            for chunk in cbd.range(qlicommon.ceil_div(self.topk_pad * 2, 64), unroll=1):
                reg.vstore(history_idx, chunk * 64, zero32, init_mask32)
            reg.vmem_bar("vst_vld")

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
            self._gather_selected_indices_vf(merge_key.next_read(), history_prefix + self.trunk_len, history_prefix,
                                             trunk_offset, tmp_idx, history_idx, next_idx, next_history_key)

        if tail_len > 0:
            parity = full_trunk_count % 2
            history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (parity, 0))
            next_history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (1 - parity, 0))
            history_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (parity, 0))
            next_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (1 - parity, 0))
            tail_offset = full_trunk_count * self.trunk_len
            history_prefix = cbd.dtypes.int64(self.topk_pad)
            self._prepare_trunk_keys(gm_sort_key, history_key, merge_key, tail_offset, history_prefix, tail_len)
            self._gather_selected_indices_vf(merge_key.next_read(), history_prefix + tail_len, history_prefix,
                                             tail_offset, tmp_idx, history_idx, next_idx, next_history_key)

        final_slot = (full_trunk_count + cbd.dtypes.int64((1 if tail_len > 0 else 0))) % 2
        final_idx = cbd.tile_slice(history_idx_storage, (1, self.topk_pad), (final_slot, 0))
        history_key = cbd.tile_slice(history_key_storage, (1, self.topk_pad), (final_slot, 0))
        self._emit_selected_values(final_idx, history_key, index_base, out_value_bits, output_idx_stage)
        cbd.mem_copy(gm_sparse_indices,
                     cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
        cbd.mem_copy(gm_selected_value_bits,
                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _emit_selected_values(self, final_idx, history_key, index_base, out_value_bits, output_idx_stage):
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.mask_and(reg.update_mask(count, elem_bits=16)[0], reg.update_mask(64, elem_bits=16)[0],
                                      exec_mask=reg.update_mask(64, elem_bits=16)[0])
                indices = reg.vadds(reg.vload(final_idx, chunk * 64), index_base, mask=mask32)
                keys = reg.vload(history_key, chunk * 64)
                value_bits = _decode_bf16_sort_key(keys, mask16)
                reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
                reg.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            reg.vmem_bar("vst_vld")


class LdTopKSelector(QliRadixTopK):
    """Token 和 Candidate 分时复用相同的 LD 归并流程。"""

    def __init__(self, topk, splits, rank=None):
        # 在单段容量内尽量容纳更多分片，减少需要携带上轮结果的轮数。
        splits = max(splits, min(qlicommon.MAX_CUBE_WORKERS, qlicommon.RADIX_TRUNK_LEN // topk))
        self.length = topk * splits
        if rank is not None:
            self.length = min(qlicommon.RADIX_TRUNK_LEN, self.length)
        workspace = QliRadixTopKWorkspace(self.length, topk, merge_only=True)
        super().__init__(topk, workspace, rank=rank)
        self.length = qlicommon.ceil_div(self.length, 128) * 128
        self.ld_indices = self.ub.ring((1, self.length), cbd.dtypes.int32)
        self.ld_bits = self.ub.ring((1, self.length), cbd.dtypes.uint16)

    @cbd.jit
    def process_ld_topk(self, buffers: qlicommon.MergeBuffers, rows_config: qlicommon.MergeRows,
                        options: qlicommon.MergeOptions):
        partial_indices, partial_bits, indices, bits, metadata = buffers
        rows, fixed_q, cu_seqlens_q, workspace_stride, has_cu = rows_config
        output_offset_address, need_values = options
        fd = cbd.dtypes.int64(qlicommon.LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id())
        if metadata[fd, 0] != 0:
            batch_idx = cbd.dtypes.int64(metadata[fd, 1])
            begin = batch_idx * fixed_q
            if has_cu:
                begin = cbd.dtypes.int64(cu_seqlens_q[batch_idx])
            marker = metadata[qlicommon.METADATA_ROWS - 1, qlicommon.QUERY_WIDTH_FIELD]
            offset = cbd.dtypes.int64(metadata[fd, 2])
            if marker >= 0:
                width = cbd.dtypes.int64(qlicommon.QUERY_TILE_ROWS)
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
                        cbd.tensor.make_pointer(cbd.dtypes.int32, cbd.dtypes.int64(output_offset_address),
                                                cbd.MemLoc.GM),
                        cbd.make_layout((rows, 1), stride=(1, 1)))
                    output_offset = offsets[row, 0]
                # 每轮只对齐上一轮的保留区。新分片在 UB 中连续放置。
                aligned = (self.topk + 15) // 16 * 16
                slots = (self.length - (aligned - self.topk)) // self.topk
                rounds = max(1, (part_count + slots - 3) // (slots - 1))
                for pass_idx in cbd.range(rounds, unroll=1):
                    carry = cbd.dtypes.int64((1 if pass_idx > 0 else 0))
                    first = pass_idx * (slots - 1) + carry
                    count = min(part_count - first, slots - carry)
                    ld_idx_write = self.ld_indices.next_write()
                    ld_bits_write = self.ld_bits.next_write()
                    prefix = carry * aligned
                    if first > 0:
                        # A depth-one carry slot is sized to the static capacity.
                        # The following partial rows overwrite the unused suffix.
                        cbd.mem_copy(cbd.from_tensor(ld_idx_write, layout=cbd.make_layout((1, self.topk_capacity))),
                                     self.output_idx_stage.next_read())
                        carry_layout = cbd.make_layout((1, self.topk_capacity))
                        cbd.mem_copy(cbd.from_tensor(ld_bits_write, layout=carry_layout),
                                     cbd.from_tensor(self.output_value_bits_stage.next_read(), layout=carry_layout))
                        # 索引为 -1 时，归并不会选中此处的对齐空位。
                        for gap in cbd.range(self.topk, aligned, unroll=1):
                            ld_idx_write[0, gap] = cbd.dtypes.int32(-1)
                            ld_bits_write[0, gap] = cbd.dtypes.uint16(BF16_NEG_INF_BITS)
                    source_row = (workspace_begin + first) * workspace_stride + m
                    src_layout = cbd.make_layout((count, self.topk), stride=(workspace_stride * self.topk, 1))
                    dst_layout = cbd.make_layout((count, self.topk))
                    cbd.mem_copy(cbd.from_tensor(ld_idx_write[0:, prefix :], layout=dst_layout),
                                 cbd.from_tensor(partial_indices[source_row:, 0:], layout=src_layout))
                    cbd.mem_copy(cbd.from_tensor(ld_bits_write[0:, prefix :], layout=dst_layout),
                                 cbd.from_tensor(partial_bits[source_row:, 0:], layout=src_layout))
                    offset = cbd.dtypes.int32((output_offset if first + count == part_count else 0))
                    # Intermediate rounds emit into the UB output stages only;
                    # the final round drains to GM, so no GM write-read ordering
                    # is needed between rounds.
                    self._merge_ld(indices[row : row + 1, 0 : self.topk], bits[row : row + 1, 0 : self.topk],
                                   prefix + count * self.topk, offset,
                                   cbd.dtypes.int64((need_values if first + count == part_count else 1)),
                                   cbd.dtypes.int64((1 if first + count == part_count else 0)))

    @cbd.jit
    def _merge_ld(self, indices, bits, valid_length, output_offset, need_values, emit_gm):
        trunk, ld_indices, ld_bits = self._prepare_ld_merge(valid_length)
        if need_values != 0:
            self._emit_ld_values(trunk, ld_indices, ld_bits, output_offset, indices, bits, emit_gm)
        else:
            self._emit_ld_indices(ld_indices, output_offset, indices, emit_gm)

    @cbd.jit
    def _prepare_ld_merge(self, valid_length):
        current_trunk = self.workspace.merge_key
        trunk_write = current_trunk.next_write()
        ld_idx_read = self.ld_indices.next_read()
        ld_bits_read = self.ld_bits.next_read()
        with cbd.vf(mode="simd"):
            # LD 索引为非负数或 -1。取每个 int32 的高半字，按同一组 128 个分数检查符号位。
            for chunk in cbd.range((valid_length + 127) // 128, unroll=4):
                offset = chunk * 128
                mask = reg.update_mask(valid_length - offset, elem_bits=16)[0]
                _, high = reg.vload_deinterleave(ld_idx_read, offset, width="b16")
                keys = qlicommon.encode_bf16_sort_key(reg.vload(ld_bits_read, offset), mask)
                valid = reg.vges(reg.vreinterpret(high, cbd.dtypes.int16), 0, mask=mask)
                keys = reg.vselect(keys, reg.vdups(0, cbd.dtypes.uint16, mask=mask), cond_mask=valid)
                reg.vstore(trunk_write, offset, keys, mask)
            reg.vmem_bar("vst_vld")
            self._find_indices_vf(trunk_write, valid_length, self.workspace.tmp_idx)
        trunk_read = current_trunk.next_read()
        return (trunk_read, ld_idx_read, ld_bits_read)

    @cbd.jit
    def _emit_ld_values(self, current_trunk, ld_indices, ld_bits, output_offset, gm_sparse_indices,
                        gm_selected_value_bits, emit_gm):
        output_idx_stage = self.output_idx_stage.next_write()
        out_value_bits = self.output_value_bits_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=1):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                mask16 = reg.update_mask(min(count, 64), elem_bits=16)[0]
                positions16 = reg.vload(self.workspace.tmp_idx, chunk * 64)
                positions = reg.vunpack(positions16, cbd.dtypes.uint32, part="lower")
                indices = reg.vgather(ld_indices, reg.vreinterpret(positions, cbd.dtypes.uint32), mask=mask32)
                keys = reg.vgather(current_trunk, positions16, mask=mask16)
                value_bits = reg.vgather(ld_bits, positions16, mask=mask16)
                key_valid16 = reg.vselect(reg.vdups(1, cbd.dtypes.uint16, mask=mask16),
                                          reg.vdups(0, cbd.dtypes.uint16, mask=mask16),
                                          cond_mask=reg.vges(keys, 1, mask=mask16))
                key_valid32 = reg.vunpack(key_valid16, cbd.dtypes.uint32, part="lower")
                indices = reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.veqs(key_valid32, 1, mask=mask32))
                valid_flags32 = reg.vselect(reg.vdups(1, cbd.dtypes.int32, mask=mask32),
                                            reg.vdups(0, cbd.dtypes.int32, mask=mask32),
                                            cond_mask=reg.vges(indices, 0, mask=mask32))
                valid_flags16 = reg.vpack(reg.vreinterpret(valid_flags32, cbd.dtypes.uint32), cbd.dtypes.uint16,
                                          part="lower")
                value_bits = reg.vselect(value_bits, reg.vdups(BF16_NEG_INF_BITS, cbd.dtypes.uint16, mask=mask16),
                                         cond_mask=reg.veqs(valid_flags16, 1, mask=mask16))
                indices = reg.vselect(reg.vadds(indices, output_offset, mask=mask32),
                                      reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.veqs(valid_flags32, 1, mask=mask32))
                reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
                reg.vstore(out_value_bits, chunk * 64, value_bits, mask16)
            reg.vmem_bar("vst_vld")
        if emit_gm != 0:
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))
            values = self.output_value_bits_stage.next_read()
            cbd.mem_copy(gm_selected_value_bits, cbd.from_tensor(values, layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def _emit_ld_indices(self, ld_indices, output_offset, gm_sparse_indices, emit_gm):
        output_idx_stage = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((self.topk + 63) // 64, unroll=4):
                count = self.topk - chunk * 64
                mask32 = reg.update_mask(count, elem_bits=32)[0]
                positions32 = _load_positions_vf(self.workspace.tmp_idx, chunk * 64)
                indices = reg.vgather(ld_indices, positions32, mask=mask32)
                # 局部无效位置已写 -1，只有有效索引才加输出偏移。
                indices = reg.vselect(reg.vadds(indices, output_offset, mask=mask32),
                                      reg.vdups(-1, cbd.dtypes.int32, mask=mask32),
                                      cond_mask=reg.vges(indices, 0, mask=mask32))
                reg.vstore(output_idx_stage, chunk * 64, indices, mask32)
            reg.vmem_bar("vst_vld")
        if emit_gm != 0:
            cbd.mem_copy(gm_sparse_indices,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))


# Candidate scores use one entry per eight K tokens.
WHOLE_CANDIDATE_TRUNK = 32768


# 返回可保存在同一段工作区的 token 数，Candidate 块键每项覆盖 8 个 token。
@cbd.jit
def whole_score_limit(score_block: cbd.Constexpr):
    if cbd.const_expr(score_block == 1):
        return qlicommon.WHOLE_TOKEN_TRUNK
    return WHOLE_CANDIDATE_TRUNK * score_block


# 判断各分片能否把排序键写入同一行，由最终选择阶段按有效长度取 TopK。
def supports_whole_scores(topk, candidate_topk):
    return topk <= qlicommon.WHOLE_SCORE_MAX_TOPK and candidate_topk <= qlicommon.WHOLE_SCORE_MAX_TOPK


@cbd.jit
def whole_score_layout(total_q, workspace_rows, work_rows: cbd.Constexpr, tokens, metadata, return_values,
                        output_offset_address, enabled: cbd.Constexpr, score_block: cbd.Constexpr,
                        packed_k: cbd.Constexpr):
    if cbd.const_expr(enabled):
        # Each group has its own row interval, including padding for the two-row DMA.
        return (
            metadata[qlicommon.LD_RECORD_START, 0] != 0
            and 2 * total_q + work_rows <= workspace_rows
            and (packed_k or tokens <= whole_score_limit(score_block))
            and return_values == 0
            and output_offset_address == 0)
    return False


class _WholeRowTopKWorkspace(QliDirectRowWriter):
    """Select indices from one contiguous, bounded row after the K workers finish."""

    _collect_threshold_indices_vf = QliRadixTopK._collect_threshold_indices_vf
    _emit_indices_only_vf = QliRadixTopK._emit_indices_only_vf
    _select_from_high_histogram_vf = QliRadixTopK._select_from_high_histogram_vf
    _scan_high_histogram_vf = QliRadixTopK._scan_high_histogram_vf

    def __init__(self, topk, trunk_len, rank=None):
        self.topk = topk if rank is None else rank
        self.ub = qlicommon.UbWorkspace()
        self.scores = self.ub.ring((1, trunk_len), cbd.dtypes.uint16)
        self.positions = self.ub.buffer((trunk_len,), cbd.dtypes.uint16)
        self.output_idx_stage = self.ub.ring((1, topk), cbd.dtypes.int32)

    @cbd.jit
    def _select_whole_row(self, scores, visible, output):
        if visible <= self.topk:
            self.store_index_prefix(output, visible, cbd.dtypes.int32(0))
        else:
            padded = (visible + 127) // 128 * 128
            cbd.mem_copy(self.scores.next_write()[0:1, :padded], scores[0:1, :padded])
            values = self.scores.next_read()
            out = self.output_idx_stage.next_write()
            with cbd.vf(mode="simd"):
                h0, h1 = self._scan_high_histogram_vf(values, visible)
                self._select_from_high_histogram_vf(values, visible, self.positions, h0, h1)
                self._emit_indices_only_vf(self.positions, out, cbd.dtypes.int32(0))
                reg.vmem_bar("vst_vld")
            cbd.mem_copy(output,
                         cbd.from_tensor(self.output_idx_stage.next_read(), layout=cbd.make_layout((1, self.topk))))

    @cbd.jit
    def select_rows(self, scores, output, metadata, rows: qlicommon.MergeRows, seq: qlicommon.QliSequences, used_k,
                    mask_mode, ratio, block_size: cbd.Constexpr):
        fd = cbd.dtypes.int64(qlicommon.LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id())
        if metadata[fd, 0] != 0:
            group_row = cbd.dtypes.int64(metadata[fd, 2])
            marker = metadata[qlicommon.METADATA_ROWS - 1, qlicommon.QUERY_WIDTH_FIELD]
            if marker >= 0:
                width = cbd.dtypes.int64(qlicommon.QUERY_TILE_ROWS)
                if marker > 0:
                    width = cbd.dtypes.int64(marker)
                group_row = group_row * width
            batch = cbd.dtypes.int64(metadata[fd, 1])
            used_q = cbd.dtypes.int64(rows.fixed_q)
            q_base = batch * used_q
            if rows.has_cu:
                q_base = cbd.dtypes.int64(rows.cu_seqlens_q[batch])
                used_q = cbd.dtypes.int64(rows.cu_seqlens_q[batch + 1]) - q_base
            if seq.seqused_q.shape[0] > 0:
                used_q = cbd.dtypes.int64(seq.seqused_q[batch])
            residual = cbd.dtypes.int64(0)
            if mask_mode == qlicommon.CAUSAL_MASK and ratio != 1:
                residual = cbd.dtypes.int64(seq.cmp_residual_k[batch])
            first = cbd.dtypes.int64(metadata[fd, 5])
            for row in cbd.range(first, first + cbd.dtypes.int64(metadata[fd, 6]), unroll=1):
                visible_tokens = used_k
                if mask_mode == qlicommon.CAUSAL_MASK:
                    causal_end = (
                        used_k * ratio + residual - used_q + group_row + row + 1) // ratio
                    visible_tokens = max(cbd.dtypes.int64(0), min(used_k, causal_end))
                visible = (visible_tokens + block_size - 1) // block_size
                score_row = 2 * (q_base + group_row) + row
                dst = q_base + group_row + row
                self._select_whole_row(scores[score_row:, 0:], visible, output[dst : dst + 1, : self.topk])


class QliTopKSelect(QliRadixTopK):
    """长行分页筛选候选池，短行和候选池内的精确选位复用 Radix。"""

    def __init__(self, topk, workspace, candidate_enabled, rank=None):
        # 分页与 Radix 互斥，先复用计算区，再将共用输出槽分配在分页双缓冲之后。
        self.ub = qlicommon.UbWorkspace()
        self._allocate_select_buffers(topk)
        self.ub.end = max(self.ub.end, workspace.ub.end)
        workspace.ub = self.ub
        # 两种选位共用相同的输出环，切换时由框架跟踪每个槽的 V 写入和 MTE3 读出。
        super().__init__(topk, workspace, rank=rank, output_depth=2)
        self.candidate_enabled = candidate_enabled
        # 固定 K=512 且无 Candidate 时，跨段的 LD 分片也可直接分页筛选。
        self.single_trunk_only = self.double_buffered
        if topk == qlicommon.TOPK_SELECT_K:
            self.select_min_tokens = self.trunk_len + 1 if self.double_buffered else qlicommon.TOPK_SELECT_MIN_S2
        else:
            self.select_min_tokens = (qlicommon.TOPK_SELECT_CANDIDATE_MIN_S2 if candidate_enabled
                                      else qlicommon.TOPK_SELECT_LARGE_MIN_S2)

    def _allocate_select_buffers(self, topk):
        # Keep the ping-pong loads while limiting the larger rank's UB footprint.
        self.batch_pages = 3 if topk > qlicommon.TOPK_SELECT_K else 4
        self.pool_capacity = (
            16384 if topk > qlicommon.TOPK_SELECT_K else TOPK_SELECT_POOL_CAPACITY)
        assert topk + self.batch_pages * TOPK_SELECT_PAGE_SIZE <= self.pool_capacity
        self.values = self.ub.buffer((self.pool_capacity,), cbd.dtypes.uint16)
        self.global_indices = self.ub.buffer((self.pool_capacity,), cbd.dtypes.int32)
        self.page_map = self.ub.buffer((PAGE_MAP_CAPACITY,), cbd.dtypes.int32)
        # 筛选命中位置和精确选位分时使用同一段 UB。
        self.positions = self.ub.buffer((self.pool_capacity,), cbd.dtypes.uint16)
        self.selected_values = self.ub.buffer((topk,), cbd.dtypes.uint16)
        self.selected_global_indices = self.ub.buffer((topk,), cbd.dtypes.int32)
        self.threshold = self.ub.buffer((16,), cbd.dtypes.uint16)
        self.input_slots = self.ub.ring((1, self.batch_pages * TOPK_SELECT_PAGE_SIZE), cbd.dtypes.uint16, depth=2)

    # 将筛选命中值及其原始位置追加到候选池。
    @cbd.jit
    def _append(self, source, global_base, selected_count, target):
        with cbd.vf(mode="simd"):
            full16 = reg.update_mask(128, elem_bits=16)[0]
            zero = reg.vdups(0, cbd.dtypes.uint16, mask=full16)
            for chunk in cbd.range((selected_count + 127) // 128, unroll=1):
                mask = reg.update_mask(selected_count - chunk * 128, elem_bits=16)[0]
                positions = reg.vload(self.positions, chunk * 128)
                values = reg.vgather(source, positions, mask=mask)
                reg.vstore(self.values, target + chunk * 128, reg.vselect(values, zero, cond_mask=mask), full16)
            full32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range((selected_count + 127) // 128 * 2, unroll=1):
                mask = reg.update_mask(selected_count - chunk * 64, elem_bits=32)[0]
                positions = _load_positions_vf(self.positions, chunk * 64)
                indices = reg.vadds(reg.vreinterpret(positions, cbd.dtypes.int32), global_base, mask=mask)
                reg.vstore(self.global_indices, target + chunk * 64,
                           reg.vselect(indices, reg.vdups(-1, cbd.dtypes.int32, mask=full32), cond_mask=mask), full32)
            reg.vmem_bar("vst_vld")

    # 将逻辑页号映射到伪随机访问的物理页号。
    @cbd.jit
    def _physical_page(self, logical_page, length, seed0, seed1):
        """TopKSelect's page permutation; seed is derived from this query's input."""
        num_pages = (
            length + TOPK_SELECT_PAGE_SIZE - 1) // TOPK_SELECT_PAGE_SIZE
        start = logical_page * TOPK_SELECT_PAGE_SIZE
        count = length - start
        if count > TOPK_SELECT_PAGE_SIZE:
            count = cbd.dtypes.int64(TOPK_SELECT_PAGE_SIZE)
        if num_pages > 2:
            if logical_page == 1:
                start = (length - TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
                count = length - start
            elif logical_page == num_pages - 1:
                start = (num_pages - 2) * TOPK_SELECT_PAGE_SIZE
                tail_start = (length - TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
                count = tail_start - start
            else:
                size = cbd.dtypes.uint32(num_pages - 2)
                value = cbd.dtypes.uint32(logical_page)
                if logical_page >= 2:
                    value = cbd.dtypes.uint32(logical_page - 1)
                if num_pages > 256:
                    value = (value + seed0) % size
                else:
                    value = (value * cbd.dtypes.uint32(65537) + seed0) % size
                if value <= seed1:
                    value = seed1 - value
                else:
                    value = size + seed1 - value
                page = cbd.dtypes.uint32(0)
                if num_pages > 256:
                    page = (value + seed1) % size
                else:
                    page = (value * cbd.dtypes.uint32(65521) + seed1) % size
                start = cbd.dtypes.int64(page) * TOPK_SELECT_PAGE_SIZE
                count = cbd.dtypes.int64(TOPK_SELECT_PAGE_SIZE)
        return (start, count)

    # 在 VF 内计算页号映射所需的取模。
    @cbd.jit
    def _mod_pages_vf(self, value, size, mask):
        denominator = reg.vdups(size, cbd.dtypes.uint32, mask=mask)
        value_f = reg.vcast(reg.vreinterpret(value, cbd.dtypes.int32), cbd.dtypes.float32, mask=mask)
        denominator_f = reg.vcast(reg.vreinterpret(denominator, cbd.dtypes.int32), cbd.dtypes.float32, mask=mask)
        quotient_i = reg.vcast(reg.vdiv(value_f, denominator_f, mask=mask, precision_mode=True), cbd.dtypes.int32,
                               mask=mask, rounding="rz")
        quotient = reg.vreinterpret(quotient_i, cbd.dtypes.uint32)
        product = reg.vmul(quotient, denominator, mask=mask)
        remainder = reg.vsub(value, product, mask=mask)
        remainder = reg.vselect(reg.vadd(remainder, denominator, mask=mask), remainder,
                                cond_mask=reg.vgt(product, value, mask=mask))
        remainder = reg.vselect(reg.vsub(remainder, denominator, mask=mask), remainder,
                                cond_mask=reg.vge(remainder, denominator, mask=mask))
        return remainder

    @cbd.jit
    def _page_offsets_vf(self, logical, length, num_pages, seed0, seed1, mask):
        offsets = reg.vmuls(logical, TOPK_SELECT_PAGE_SIZE, mask=mask)
        if num_pages > 2:
            value = reg.vselect(logical, reg.vadds(logical, 4294967295, mask=mask),
                                cond_mask=reg.veqs(logical, 0, mask=mask))
            if num_pages > 256:
                value = reg.vadds(value, seed0, mask=mask)
            else:
                value = reg.vadds(reg.vmuls(value, 65537, mask=mask), seed0, mask=mask)
            value = self._mod_pages_vf(value, cbd.dtypes.uint32(num_pages - 2), mask)
            pivot = reg.vdups(seed1, cbd.dtypes.uint32, mask=mask)
            reflected = reg.vsub(pivot, value, mask=mask)
            value = reg.vselect(reflected, reg.vadds(reflected, cbd.dtypes.uint32(num_pages - 2), mask=mask),
                                cond_mask=reg.vge(pivot, value, mask=mask))
            if num_pages > 256:
                value = reg.vadds(value, seed1, mask=mask)
            else:
                value = reg.vadds(reg.vmuls(value, 65521, mask=mask), seed1, mask=mask)
            value = self._mod_pages_vf(value, cbd.dtypes.uint32(num_pages - 2), mask)
            offsets = reg.vmuls(value, TOPK_SELECT_PAGE_SIZE, mask=mask)
            offsets = reg.vselect(
                reg.vdups(cbd.dtypes.uint32((length - TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128), cbd.dtypes.uint32,
                          mask=mask),
                offsets,
                cond_mask=reg.veqs(logical, 1, mask=mask))
            offsets = reg.vselect(reg.vdups(cbd.dtypes.uint32((num_pages - 2) * TOPK_SELECT_PAGE_SIZE),
                                            cbd.dtypes.uint32, mask=mask),
                                  offsets, cond_mask=reg.veqs(logical, cbd.dtypes.uint32(num_pages - 1), mask=mask))
        return offsets

    @cbd.jit
    def _init_page_map(self, length, seed0, seed1):
        num_pages = (
            length + TOPK_SELECT_PAGE_SIZE - 1) // TOPK_SELECT_PAGE_SIZE
        with cbd.vf(mode="simd"):
            for chunk in cbd.range((min(num_pages, PAGE_MAP_CAPACITY) + 63) // 64, unroll=1):
                mask = reg.update_mask(min(num_pages, PAGE_MAP_CAPACITY) - chunk * 64, elem_bits=32)[0]
                logical = reg.varange(chunk * 64, cbd.dtypes.uint32)
                offsets = self._page_offsets_vf(logical, length, num_pages, seed0, seed1, mask)
                reg.vstore(self.page_map, chunk * 64, reg.vreinterpret(offsets, cbd.dtypes.int32), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _load_pages(self, gm_keys, row, logical_begin, page_limit, length, seed0, seed1):
        """Pack physical pages into one double-buffered scan block."""
        slot = self.input_slots.next_write()
        num_pages = (
            length + TOPK_SELECT_PAGE_SIZE - 1) // TOPK_SELECT_PAGE_SIZE
        for page in cbd.range(page_limit, unroll=1):
            logical_page = logical_begin + page
            if logical_page < num_pages:
                offset = cbd.dtypes.int64(0)
                if logical_page < PAGE_MAP_CAPACITY:
                    offset = cbd.dtypes.int64(self.page_map[logical_page])
                else:
                    offset, _page_count = self._physical_page(logical_page, length, seed0, seed1)
                count = cbd.dtypes.int64(TOPK_SELECT_PAGE_SIZE)
                if logical_page == 1:
                    count = (
                        length - (length - TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128)
                elif logical_page == num_pages - 1:
                    count = (length - TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128 - (
                        num_pages - 2) * TOPK_SELECT_PAGE_SIZE
                if count == TOPK_SELECT_PAGE_SIZE:
                    cbd.mem_copy(cbd.tile_slice(slot, (1, TOPK_SELECT_PAGE_SIZE), (0, page)),
                                 cbd.tile_slice(gm_keys[row : row + 1, offset:], (1, TOPK_SELECT_PAGE_SIZE),
                                                (0, 0)))
                else:
                    start = page * TOPK_SELECT_PAGE_SIZE
                    cbd.mem_copy(slot[0:1, start : start + count], gm_keys[row : row + 1, offset : offset + count])

    @cbd.jit
    def _seed_pool(self, source, count):
        # 初始两页的槽内位置等于逻辑位置，只写出入选的键和位置。
        with cbd.vf(mode="simd"):
            self._find_indices_vf(source, count, self.positions, self.threshold)
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range(self.topk_capacity // 128, unroll=1):
                pos = reg.vload(self.positions, chunk * 128)
                reg.vstore(self.values, chunk * 128, reg.vgather(source, pos, mask=mask16), mask16)
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range(self.topk_capacity // 64, unroll=1):
                pos = _load_positions_vf(self.positions, chunk * 64)
                reg.vstore(self.global_indices, chunk * 64, reg.vreinterpret(pos, cbd.dtypes.int32), mask32)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _compact_pool(self, count):
        with cbd.vf(mode="simd"):
            self._find_indices_vf(self.values, count, self.positions, self.threshold)
            mask16 = reg.update_mask(128, elem_bits=16)[0]
            for chunk in cbd.range(self.topk_capacity // 128, unroll=1):
                positions = reg.vload(self.positions, chunk * 128)
                reg.vstore(self.selected_values, chunk * 128, reg.vgather(self.values, positions, mask=mask16), mask16)
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range(self.topk_capacity // 64, unroll=1):
                positions = _load_positions_vf(self.positions, chunk * 64)
                reg.vstore(self.selected_global_indices, chunk * 64,
                           reg.vgather(self.global_indices, positions, mask=mask32), mask32)
            reg.vmem_bar("vst_vld")
            for chunk in cbd.range(self.topk_capacity // 128, unroll=1):
                reg.vstore(self.values, chunk * 128, reg.vload(self.selected_values, chunk * 128), mask16)
            for chunk in cbd.range(self.topk_capacity // 64, unroll=1):
                reg.vstore(self.global_indices, chunk * 64, reg.vload(self.selected_global_indices, chunk * 64), mask32)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _write_topk_result(self, count, gm_indices, index_base, gm_bits, need_values, length, seed0, seed1):
        out = self.output_idx_stage.next_write()
        with cbd.vf(mode="simd"):
            self._find_indices_vf(self.values, count, self.positions)
            mask32 = reg.update_mask(64, elem_bits=32)[0]
            for chunk in cbd.range(self.topk_capacity // 64, unroll=1):
                positions = _load_positions_vf(self.positions, chunk * 64)
                virtual = reg.vgather(self.global_indices, positions, mask=mask32)
                page = reg.vshr(reg.vreinterpret(virtual, cbd.dtypes.uint32), TOPK_SELECT_PAGE_BITS, mask=mask32)
                within = reg.vbitwise_and(virtual,
                                          reg.vdups(TOPK_SELECT_PAGE_SIZE - 1, cbd.dtypes.int32, mask=mask32),
                                          mask=mask32)
                num_pages = (
                    length + TOPK_SELECT_PAGE_SIZE - 1) // TOPK_SELECT_PAGE_SIZE
                page_offset = reg.vdups(0, cbd.dtypes.int32, mask=mask32)
                if num_pages <= PAGE_MAP_CAPACITY:
                    page_offset = reg.vgather(self.page_map, page, mask=mask32)
                else:
                    page_offset = reg.vreinterpret(self._page_offsets_vf(page, length, num_pages, seed0, seed1, mask32),
                                                   cbd.dtypes.int32)
                physical = reg.vadd(page_offset, within, mask=mask32)
                reg.vstore(out, chunk * 64, reg.vadds(physical, index_base, mask=mask32), mask32)
            reg.vmem_bar("vst_vld")
        cbd.mem_copy(gm_indices, self.output_idx_stage.next_read())
        if need_values != 0:
            self._store_selected_bits(self.values, self.positions, gm_bits)

    @cbd.jit
    def _filter_batch(self, source, count):
        # 每批至多 batch_pages 个非空页，命中位置可一次压入 positions。
        with cbd.vf(mode="simd"):
            threshold = reg.vload_broadcast(self.threshold, 0)
            cursor = reg.vsqueeze_and_storeunalign_init(self.positions)
            for chunk in cbd.range((count + 127) // 128, unroll=4):
                mask = reg.update_mask(count - chunk * 128, elem_bits=16)[0]
                keep = reg.vgt(reg.vload(source, chunk * 128), threshold, mask=mask)
                positions = reg.varange(chunk * 128, cbd.dtypes.uint16)
                reg.vsqueeze_and_storeunalign(self.positions, 0, positions, cursor, mask=keep)
            reg.vsqueeze_and_storeunalign_finalize(self.positions, 0, cursor)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _build_candidate_pool(self, gm_keys, length, row):
        num_pages = (
            length + TOPK_SELECT_PAGE_SIZE - 1) // TOPK_SELECT_PAGE_SIZE
        low = cbd.dtypes.uint32(gm_keys[row, 0])
        high = cbd.dtypes.uint32(gm_keys[row, 1])
        seed0 = (low ^ cbd.dtypes.uint32(length)) % cbd.dtypes.uint32(65536)
        seed1 = (
            (high ^ cbd.dtypes.uint32(length) // cbd.dtypes.uint32(65536))
            % cbd.dtypes.uint32(65536)
            % cbd.dtypes.uint32(max(num_pages - 2, 1)))
        self._init_page_map(length, seed0, seed1)
        self._load_pages(gm_keys, row, 0, 2, length, seed0, seed1)
        source = self.input_slots.next_read()
        count1 = length - (length - TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128
        self._seed_pool(source, TOPK_SELECT_PAGE_SIZE + count1)
        pool_used_elements = cbd.dtypes.int64(self.topk_capacity)
        stable_pages = num_pages - 2
        batch_pages = self.batch_pages
        batches = (stable_pages + batch_pages - 1) // batch_pages
        first_pages = min(stable_pages, batch_pages)
        self._load_pages(gm_keys, row, 2, first_pages, length, seed0, seed1)
        for block in cbd.range(batches, unroll=1):
            logical_begin = 2 + block * batch_pages
            source = self.input_slots.next_read()
            next_begin = logical_begin + batch_pages
            compact_limit = TOPK_SELECT_COMPACT_LIMIT
            if next_begin < num_pages:
                # 下一批只预留实际页数，尾批不满时无需提前压缩候选池。
                next_pages = min(num_pages - next_begin, batch_pages)
                compact_limit = self.pool_capacity - next_pages * TOPK_SELECT_PAGE_SIZE
                self._load_pages(gm_keys, row, next_begin, next_pages, length, seed0, seed1)
            pages = num_pages - logical_begin
            if pages > batch_pages:
                pages = cbd.dtypes.int64(batch_pages)
            count = pages * TOPK_SELECT_PAGE_SIZE
            if logical_begin + pages == num_pages:
                tail = (length - TOPK_SELECT_PAGE_SIZE + 127) // 128 * 128 - (
                    num_pages - 2) * TOPK_SELECT_PAGE_SIZE
                count = (pages - 1) * TOPK_SELECT_PAGE_SIZE + tail
            self._filter_batch(source, count)
            # 压缩计数存于 AR，标量读取前等待本批向量筛选完成。
            cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, event_id=0)
            cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, event_id=0)
            selected_count = cbd.dtypes.int64(cbd.get_squeeze_status()) // 2
            self._append(source, logical_begin * TOPK_SELECT_PAGE_SIZE, selected_count, pool_used_elements)
            pool_used_elements += (
                (selected_count + POOL_ALIGNMENT_ELEMENTS - 1)
                // POOL_ALIGNMENT_ELEMENTS
                * POOL_ALIGNMENT_ELEMENTS)
            if pool_used_elements > compact_limit and block + 1 < batches:
                self._compact_pool(pool_used_elements)
                pool_used_elements = cbd.dtypes.int64(self.topk_capacity)
        return pool_used_elements, seed0, seed1

    @cbd.jit
    def _use_topk_select(self, merge_mode, valid_s2):
        # 动态 K 只有在实际值等于编译容量时才能使用定长候选池。
        allow_select = merge_mode == 0 or (self.double_buffered and merge_mode == 1)
        return self.topk == self.topk_capacity and allow_select and valid_s2 >= self.select_min_tokens

    @cbd.jit
    def process_topk(self, gm_keys, workspace_row, valid_s2, gm_indices, gm_bits, index_base, need_values,
                     merge_mode):
        # 在分支内转换长度，避免 64 位临时值跨越选路和同步。
        if self._use_topk_select(merge_mode, valid_s2):
            qlicommon.wait_vector_read()
            if cbd.is_aiv():
                length = cbd.dtypes.int64(valid_s2)
                count, seed0, seed1 = self._build_candidate_pool(gm_keys, length, workspace_row)
                self._write_topk_result(count, gm_indices, index_base, gm_bits, need_values, length, seed0, seed1)
            if cbd.const_expr(self.candidate_enabled):
                qlicommon.wait_vector_read()
        else:
            self.select_topk_from_keys(gm_keys[workspace_row:, 0:], valid_s2,
                                       gm_indices, gm_bits, index_base, need_values)


class QliLd:
    """跨核选位。整行分数可用时直接选位，否则归并各分片的局部 TopK。"""

    def __init__(self, topk_capacity, candidate_enabled, candidate_topk, split_count, rank=None):
        self.topk_capacity = topk_capacity
        self.candidate_enabled = candidate_enabled
        self.candidate_topk = candidate_topk
        self.split_count = split_count
        self.rank = rank

    @cbd.jit
    def process_tokens(self, keys, buffers: qlicommon.MergeBuffers, rows: qlicommon.MergeRows,
                       sequences: qlicommon.QliSequences, options: qlicommon.MergeOptions, tokens, whole_scores,
                       mask_mode, cmp_ratio):
        metadata = buffers.metadata
        native_rows = metadata[qlicommon.METADATA_ROWS - 1, qlicommon.QUERY_WIDTH_FIELD] < 0
        whole_row_fits = whole_scores and tokens <= qlicommon.WHOLE_TOKEN_TRUNK
        if whole_row_fits and (not self.candidate_enabled or native_rows):
            selector = _WholeRowTopKWorkspace(self.topk_capacity, qlicommon.WHOLE_TOKEN_TRUNK, rank=self.rank)
            selector.select_rows(keys, buffers.indices, metadata, rows, sequences, tokens, mask_mode, cmp_ratio, 1)
        else:
            merger = LdTopKSelector(self.topk_capacity, self.split_count, rank=self.rank)
            merger.process_ld_topk(buffers, rows, options)

    @cbd.jit
    def process_candidates(self, keys, buffers: qlicommon.MergeBuffers, rows: qlicommon.MergeRows,
                           sequences: qlicommon.QliSequences, tokens, whole_scores, mask_mode, cmp_ratio):
        metadata = buffers.metadata
        fd = qlicommon.LD_RECORD_START + cbd.get_block_idx() * 2 + cbd.get_subblock_id()
        block_size = qlicommon.CANDIDATE_BLOCK_SIZE
        if metadata[fd, 0] != 0 and tokens > self.candidate_topk * block_size:
            if whole_scores and tokens <= WHOLE_CANDIDATE_TRUNK * block_size:
                selector = _WholeRowTopKWorkspace(self.candidate_topk, WHOLE_CANDIDATE_TRUNK)
                selector.select_rows(keys, buffers.indices, metadata, rows, sequences, tokens, mask_mode, cmp_ratio,
                                     block_size)
            else:
                merger = LdTopKSelector(self.candidate_topk, self.split_count)
                merger.process_ld_topk(buffers, rows, qlicommon.MergeOptions(output_offset_address=0, need_values=0))
