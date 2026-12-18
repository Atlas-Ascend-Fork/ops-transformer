# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Arch92 sparse flash MLA for 1–128 query heads, scheduled in groups of up to 64."""

import math
from collections import namedtuple
from dataclasses import dataclass, replace as dataclass_replace
from pathlib import Path

import cannbotdsl as cbd
import cannbotdsl.reg as reg
import torch


__all__ = ["sparse_flash_mla"]


# fmt: off
if __package__:
    from . import sparse_flash_mla_checks as checks
    from . import sparse_flash_mla_host as host_config
    from .sparse_flash_mla_compile_env import _compilation_environment
else:
    # Some OpKit releases load the entry point directly from its filename.
    from runpy import run_path
    from types import SimpleNamespace

    directory = Path(__file__).resolve().parent
    checks = SimpleNamespace(**run_path(str(directory / "sparse_flash_mla_checks.py")))
    host_config = SimpleNamespace(**run_path(str(directory / "sparse_flash_mla_host.py")))
    _compilation_environment = run_path(str(directory / "sparse_flash_mla_compile_env.py"))[
        "_compilation_environment"]

_HEAD_DIM = checks._HEAD_DIM
_BASE_TILE_SIZE = checks._BASE_TILE_SIZE
_QUERY_HEAD_TILE_SIZE = checks._QUERY_HEAD_TILE_SIZE
_BSND_RANK = checks._BSND_RANK
_MASK_CAUSAL = checks._MASK_CAUSAL
_MASK_SLIDING_WINDOW = checks._MASK_SLIDING_WINDOW
_PA_INPUT_ELEMS = host_config._PA_INPUT_ELEMS
_PA_OUTPUT_ELEMS = host_config._PA_OUTPUT_ELEMS


_BITS_PER_BYTE = 8
_F32_BITS = 32
_F16_BITS = 16
_I32_BITS = 32
_VECTOR_REGISTER_BITS = 2048
_F16_BYTES = _F16_BITS // _BITS_PER_BYTE
_F32_BYTES = _F32_BITS // _BITS_PER_BYTE
_GATHER_TILE_ROWS = 16
# A 2048-bit vector holds 64 float32 values.
_FP32_VECTOR_LENGTH = _VECTOR_REGISTER_BITS // _F32_BITS
# Fixed 16-bit specialization and Cube/NZ tile dimensions.
_SMALL_QUERY_HEAD_TILE_SIZE = _QUERY_HEAD_TILE_SIZE // 2
_NZ_ROW = 16
_NZ_FACE = _NZ_ROW * _NZ_ROW
# Reuse 16 zero rows for the empty-query writeback.
_ZERO_ATTENTION_HEADS = 16
_UB_VIEW_ALIGNMENT_BYTES = 32
_FP16_VECTOR_LENGTH = _VECTOR_REGISTER_BITS // _F16_BITS
_KV_ROWS_PER_HALF = _BASE_TILE_SIZE // 2
_GATHER_PAIRS = _GATHER_TILE_ROWS // 2
_RESULT_HALF_COLS = _HEAD_DIM // 2
_Q_WIDE_COLS = 3 * _BASE_TILE_SIZE
_KV_SLOT_ELEMS = _KV_ROWS_PER_HALF * _HEAD_DIM
_KV_RING_DEPTH = 3
_HCA_SHORT_CMP_ROWS = _NZ_ROW
_HCA_WIDE_CMP_ROWS = 2 * _NZ_ROW
# Two 144 x 112 BF16 slots take 63 KiB of the 64 KiB L0B.
_HCA_PACKED_D_SLICE = 112
_HCA_PACKED_SCORE_STRIDE = _BASE_TILE_SIZE + _FP32_VECTOR_LENGTH
_L0A_RING_DEPTH = 4
_L0B_SLOTS = 4
_D_F32_TILES = _HEAD_DIM // _FP32_VECTOR_LENGTH
_WIDE_F32_TILES = _Q_WIDE_COLS // _FP32_VECTOR_LENGTH
# Physical memory arenas for this kernel; their used ranges are checked below.
_UB_RESERVED_BYTES = 3 * 256  # Keep three vector registers of headroom in every main pipeline plan.
_UB_ARENA_BYTES = 384 * 1024  # Physical UB per AIV on arch92, including rings and staging.
_INT32_LIMIT = 1 << 31
# Index load at tick 0; gather at 1; softmax at 3; output update at 4.
# Five delay-line slots retain all in-flight tiles, including the drain tick.
_VEC0_PIPELINE_DELAY = 1
_VEC1_PIPELINE_DELAY = 3
_VEC2_PIPELINE_DELAY = 4
_PIPELINE_SLOTS = _VEC2_PIPELINE_DELAY + 1
_F32_NEG_INF_BITS = 0xFF800000
_F32_POS_INF_BITS = 0x7F800000
_F32_MIN = -3.4028234663852886e38
# Host tensor ranks and public mask-mode codes.
_BATCH_MODE_SINGLE = 0
_BATCH_MODE_BSND = 1
_BATCH_MODE_TND = 2
_KV_MODE_LINEAR = 0
_KV_MODE_PA = 1
_METADATA_STRIDE = 9
_FD_METADATA_SIZE = 8
_FD_PART_CAPACITY = 72
# ORI and CMP round independently, so a row may need a 33rd group.
_BATCH_CROSS_SLOTS = 33
_BATCH_INTRA_SLOTS = 2
_BATCH_LANDING_ROWS = 2
_METADATA_ALIGNMENT = 1024
_VECTORS_PER_BLOCK = 1
_METADATA_LAST_BATCH = 4
_METADATA_LAST_QUERY = 5
# Storage alignment and device instruction options.
_KV_COPY_L2_CACHE_CONTROL = 4
_MMAD_FINAL_UNIT_FLAG = 3
# PA byte-offset prepass owns UB before the attention pipeline is allocated.
# The three fixed regions are reused by ORI and CMP, then released by rewind.
_PA_SYNC_ID = 9
_PA_READY_SYNC_ID = 10
# MQSMLA capacities, unchanged: 164 KiB input + 90 KiB output = 254 KiB.
_PA_DEPTH = 2
_PA_SHIFT_PAGE_BITS = 7
_PA_SHIFT_PAGE_ROWS = 1 << _PA_SHIFT_PAGE_BITS
_PA_DMA_STRIDE_MAX = (1 << 39) - 1


def _pa_input_view(slot, begin, count):
    return cbd.from_tensor(slot, layout=cbd.make_layout((1, _PA_INPUT_ELEMS)))[0:1, begin : begin + count]


_STORAGE_DTYPE_LABELS = {torch.bfloat16: "bf16", torch.float16: "fp16"}
_DSL_DTYPE_BY_LABEL = {"bf16": cbd.dtypes.bfloat16, "fp16": cbd.dtypes.float16}
_BATCH_MODE_BY_LABEL = {"single": _BATCH_MODE_SINGLE, "bsnd": _BATCH_MODE_BSND, "tnd": _BATCH_MODE_TND}
_KV_MODE_BY_LABEL = {"linear": _KV_MODE_LINEAR, "pa": _KV_MODE_PA}


def _storage_dtype_label(dtype):
    try:
        return _STORAGE_DTYPE_LABELS[dtype]
    except KeyError as error:
        raise ValueError("FP16/BF16 query and KV dtypes are required") from error


# These records group existing arguments during DSL tracing. They do not
# change the flat kernel ABI or allocate buffers on the device.
_QuerySchedule = namedtuple("_QuerySchedule", "metadata_gm seqused_q_gm cu_seqlens_q")
_TaskPosition = namedtuple("_TaskPosition", "metadata_task_idx fd_end")
_QueryKvSpan = namedtuple(
    "_QueryKvSpan",
    "ori_kv_base_row cmp_kv_base_row ori_kv_length cmp_kv_length ori_kv_start_row ori_valid_kv_length "
    "cmp_valid_kv_length ori_tiles tiles")
_KvLengths = namedtuple(
    "_KvLengths", "ori_topk_length_gm cmp_topk_length_gm seqused_ori_kv_gm seqused_cmp_kv_gm cmp_residual_kv_gm")
_KvPrefixes = namedtuple("_KvPrefixes", "cu_seqlens_ori_kv cu_seqlens_cmp_kv")
_QueryPosition = namedtuple("_QueryPosition", "query_row_idx batch_idx query_seq_idx valid_query_count")
_MetadataTask = namedtuple(
    "_MetadataTask",
    "metadata_task_idx query_row_idx batch_idx ori_kv_base_row cmp_kv_base_row ori_kv_length cmp_kv_length "
    "ori_kv_start_row ori_valid_kv_length cmp_valid_kv_length ori_tile_count kv_tile_count found")
_TaskRange = namedtuple("_TaskRange", "metadata_task_idx metadata_task_count fd_start fd_end")
_ScheduleMode = namedtuple("_ScheduleMode", "dense_kv use_metadata packed_hca")
_QueryPacking = namedtuple("_QueryPacking", "merge_short_cmp whole_queries")
_TileOptions = namedtuple(
    "_TileOptions", "striped_csa paired_stripes hca_cmp_rows cmp_tile_rows allow_head_pairs")
_PagedCacheView = namedtuple(
    "_PagedCacheView", "tensor page_size stride_rows table_width stride_elems vectorizable")
_PageTile = namedtuple("_PageTile", "batch_idx kv_half_idx chunk valid_kv_length stream_kv_tile_idx")
_SoftmaxTile = namedtuple("_SoftmaxTile", "active_query_idx kv_tile_idx scale is_first_tile is_full_kv_tile")
_SoftmaxBounds = namedtuple("_SoftmaxBounds", "valid_tile_kv_rows active_heads block_start")
_PageBuffers = namedtuple("_PageBuffers", "sp lens bt out")
_PageRegion = namedtuple("_PageRegion", "nr width cols col0")
_PageStreams = namedtuple("_PageStreams", "ori_idx cmp_idx ori_ws cmp_ws bt_ori bt_cmp")
_ScoreTile = namedtuple(
    "_ScoreTile", "active_query_idx query_row_idx kv_tile_idx stream_kv_tile_idx kv_len kv_tile_count")
_ScoreBuffers = namedtuple("_ScoreBuffers", "bmm1_res_ub vec1_res_ub bmm2_a_l1")
_OutputTile = namedtuple(
    "_OutputTile", "active_query_idx query_row_idx kv_tile_idx d_half_idx kv_tile_count valid_head_count")
_OutputBuffers = namedtuple("_OutputBuffers", "attention_acc_ub bmm2_res_ub attention_out_ub")
_KvStreams = namedtuple(
    "_KvStreams",
    "ori_kv_gm cmp_kv_gm ori_sparse_indices_gm cmp_sparse_indices_gm ori_block_table_gm cmp_block_table_gm "
    "ori_kv_byte_offsets_gm cmp_kv_byte_offsets_gm")
_Outputs = namedtuple("_Outputs", "attention_out_gm softmax_lse_gm")
_PipelinePosition = namedtuple("_PipelinePosition", "pipeline_tick active_query_idx query_row_idx kv_tile_idx")
_TileCounts = namedtuple(
    "_TileCounts", "ori_valid_kv_length cmp_valid_kv_length ori_tile_count kv_tile_count prior_query_tile_count")
_KvRegion = namedtuple(
    "_KvRegion", "batch_idx ori_kv_base_row cmp_kv_base_row ori_kv_length cmp_kv_length ori_kv_start_row")
_PipelineBuffers = namedtuple("_PipelineBuffers", "kv_lower_rows_l1_write kv_upper_rows_l1_write indices_read")
_KvSource = namedtuple("_KvSource", "kv_gm sparse_indices_gm block_table_gm kv_byte_offsets_gm")
_KvPosition = namedtuple("_KvPosition", "query_row_idx batch_idx kv_base_row global_tile")
_KvFragment = namedtuple("_KvFragment", "kv_len valid_kv_length stream_kv_tile_idx")
_KvDestinations = namedtuple("_KvDestinations", "kv_lower_rows_l1_write kv_upper_rows_l1_write")
_PageLayout = namedtuple("_PageLayout", "sparse_index_stride page_size page_stride_rows block_table_width")
_KvPair = namedtuple("_KvPair", "ori_kv_gm cmp_kv_gm")
_KvBases = namedtuple("_KvBases", "ori_base cmp_base ori_begin")
_CubeTile = namedtuple("_CubeTile", "query_row tile ori_tiles ori_length cmp_length")
_CmpHalves = namedtuple("_CmpHalves", "next_cmp_lower next_cmp_upper")
_PageTables = namedtuple("_PageTables", "ori_block_table_gm cmp_block_table_gm")
_CubeSources = namedtuple("_CubeSources", "ori_kv_gm cmp_kv_gm ori_block_table_gm cmp_block_table_gm")


@cbd.jit
def scalar_select(condition, yes, no):
    return cbd.dtypes.int64(yes) if condition else cbd.dtypes.int64(no)


def view_nz(tensor, rows, cols):
    return cbd.from_tensor(tensor, layout=cbd.make_layout((rows, cols)), data_format="nz")


def get_nz_column_tile(tensor, rows, column_tile, columns=_FP32_VECTOR_LENGTH):
    matrix = view_nz(tensor, rows, math.prod(tensor.shape) // rows)
    return cbd.tile_slice(matrix, (rows, columns), (0, column_tile))


def get_bmm1_operand_half(tensor, rows, row_group_idx):
    # QK joins two NZ row groups in one operand buffer.
    return cbd.from_tensor(
        tensor, layout=cbd.make_layout((rows, _FP32_VECTOR_LENGTH)),
        offset=row_group_idx * rows * _NZ_ROW * _F16_BYTES,
        physical_layout=cbd.make_layout(
            (_FP32_VECTOR_LENGTH // _NZ_ROW, (rows + _NZ_ROW - 1) // _NZ_ROW, _NZ_ROW, _NZ_ROW),
            stride=tensor.physical_layout.stride))


def get_q_l0a_rows(tensor, rows, row_start, columns=_FP32_VECTOR_LENGTH):
    # D16 planes retain the pitch of the complete aligned-M L0A.
    return cbd.from_tensor(
        tensor, layout=cbd.make_layout((rows, columns)), offset=row_start * _NZ_ROW * _F16_BYTES,
        physical_layout=cbd.make_layout(
            (columns // _NZ_ROW, (rows + _NZ_ROW - 1) // _NZ_ROW, _NZ_ROW, _NZ_ROW),
            stride=tensor.physical_layout.stride))


def get_bmm1_tail_operand(tensor, rows, aligned_rows, row_start, columns):
    # The load packs each NZ column at tail pitch.
    return cbd.from_tensor(
        tensor, layout=cbd.make_layout((rows, columns)), offset=row_start * _NZ_ROW * _F16_BYTES,
        physical_layout=cbd.make_layout(
            (columns // _NZ_ROW, (rows + _NZ_ROW - 1) // _NZ_ROW, _NZ_ROW, _NZ_ROW),
            stride=(aligned_rows * _NZ_ROW, _NZ_FACE, _NZ_ROW, 1)))


def get_bmm2_operand_half(tensor, kv_row_group_idx):
    return cbd.from_tensor(
        tensor, layout=cbd.make_layout((_FP32_VECTOR_LENGTH, _KV_ROWS_PER_HALF)),
        offset=kv_row_group_idx * _FP32_VECTOR_LENGTH * _KV_ROWS_PER_HALF * _F16_BYTES, data_format="nz")


def view_padded_nz_columns(tensor, columns, rows, row_capacity):
    return tensor.view(columns // _NZ_ROW, row_capacity * _NZ_ROW)[None, 0 : rows * _NZ_ROW]


def allocate_buffer(spaces, loc, element_count, dtype, address, shape=None, cross_depth=0):
    del spaces, address
    tensor_shape = shape or (element_count,)
    if cross_depth:
        return cbd.RingBuffer(loc, dtype, cbd.make_layout(tensor_shape), depth=cross_depth, data_format="nd")
    return cbd.Buffer(loc, dtype, cbd.make_layout(tensor_shape), data_format="nd")


def build_ub_buffer_plan(storage, qk_depth, index_depth, local_pa_cmp, batch_capable):
    """Account for the main phase only. PA prepass and FD use separate rewind epochs."""
    dtype = storage.dtype
    head_count = _QUERY_HEAD_TILE_SIZE
    heads = storage.aligned_head_count
    fields = [
        ("bmm1_res_ub_ring", heads * storage.score_stride, cbd.dtypes.float32),
        ("vec1_res_ub", (heads + 1) * storage.kv_tile_rows, dtype),
        ("sinks_ub", head_count, cbd.dtypes.float32),
        ("softmax_max_ub", 2 * _FP32_VECTOR_LENGTH, cbd.dtypes.float32),
        ("softmax_sum_ub", 2 * _FP32_VECTOR_LENGTH, cbd.dtypes.float32),
        ("softmax_rescale_ub", 2 * 2 * _FP32_VECTOR_LENGTH, cbd.dtypes.float32),
        ("block_max_ub", 2 * _FP32_VECTOR_LENGTH, cbd.dtypes.float32),
        ("block_rescale_ub", 2 * 2 * _FP32_VECTOR_LENGTH, cbd.dtypes.float32),
        ("zero_attention_out_ub", storage.zero_output_heads * _HEAD_DIM, dtype),
        ("zero_softmax_lse_ub", head_count, cbd.dtypes.float32)]
    if _VEC2_PIPELINE_DELAY - _VEC1_PIPELINE_DELAY != 1:
        raise ValueError("The two softmax snapshots require a one-tick V1 to V2 distance")
    offset = 0
    plan = {}
    for name, count, field_dtype in fields:
        plan[name] = (offset, count, field_dtype)
        depth = qk_depth if name == "bmm1_res_ub_ring" else 1
        offset += depth * count * (field_dtype.width // _BITS_PER_BYTE)
    # Each PV ring holds both the accumulator and the incoming partial.
    offset += 2 * heads * _HEAD_DIM * _F32_BYTES
    if not storage.contiguous_dense:
        offset += (storage.gather_rows + storage.gather_nz_pitch) * _HEAD_DIM * _F16_BYTES
        if local_pa_cmp:
            offset += (_BASE_TILE_SIZE + _KV_ROWS_PER_HALF) * 4 + _BASE_TILE_SIZE * 8
        else:
            offset += index_depth * _BASE_TILE_SIZE * 4
    if batch_capable:
        # Shared specializations reserve this even when the run-time level is zero.
        offset += (_BATCH_LANDING_ROWS * storage.result_cols + 2 * _FP32_VECTOR_LENGTH) * _F32_BYTES
    storage.main_ub_bytes = offset
    limit = _UB_ARENA_BYTES - _UB_RESERVED_BYTES
    if offset > limit:
        raise ValueError(f"Main pipeline needs {offset} UB bytes, available {limit} after reserve")
    return plan


class HighPerfSmlaStorage:
    # Shared physical buffer layout.

    """Own the L1 and UB rings shared by the Cube and Vector stages for a single launch."""

    def __init__(
        self, dtype, matmul_d_slice, cube_loads_ori, contiguous_dense, packed_hca, fast_csa,
        hca_cmp_rows=_HCA_SHORT_CMP_ROWS, long_cmp=False, local_pa_cmp=False, cube_loads_pa=False,
        query_head_tile_size=_QUERY_HEAD_TILE_SIZE, batch_capable=True):
        # PA prepass storage was reclaimed at the phase boundary.  Keep all
        # main-pipeline storage allocator-owned so onchip_rewind remains legal.
        spaces = {}
        self.query_head_tile_size = query_head_tile_size
        self.aligned_head_count = (query_head_tile_size + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        self.dtype = dtype
        self.matmul_d_slice = matmul_d_slice
        self.contiguous_dense = contiguous_dense
        self.packed_hca = packed_hca
        self.gather_rows = 32 if fast_csa or local_pa_cmp else _GATHER_TILE_ROWS
        self.gather_nz_pitch = self.gather_rows + 1
        self.zero_output_heads = 4 if fast_csa else _ZERO_ATTENTION_HEADS
        if local_pa_cmp:
            self.zero_output_heads = 1
        self.full_pv_result = contiguous_dense or fast_csa or cube_loads_pa
        # On direct PA, V1 owns the QK landing until both softmax passes finish.
        self.reuse_scaled_scores = contiguous_dense or fast_csa or cube_loads_pa or local_pa_cmp
        self.hca_cmp_rows = hca_cmp_rows
        self.kv_tile_rows = _BASE_TILE_SIZE + hca_cmp_rows if packed_hca else _BASE_TILE_SIZE
        self.score_stride = _HCA_PACKED_SCORE_STRIDE if packed_hca and hca_cmp_rows else _BASE_TILE_SIZE
        self.result_cols = _HEAD_DIM if self.full_pv_result else _RESULT_HALF_COLS
        qk_depth = 2 if contiguous_dense and (not packed_hca or long_cmp) else 1
        index_depth = 3 if cube_loads_ori else 2
        self.ub_buffer_plan = build_ub_buffer_plan(self, qk_depth, index_depth, local_pa_cmp, batch_capable)
        for name, (address, element_count, field_dtype) in self.ub_buffer_plan.items():
            qk_ring = name == "bmm1_res_ub_ring"
            setattr(
                self, name,
                allocate_buffer(
                    spaces, cbd.MemLoc.UB, element_count, field_dtype, address,
                    (self.aligned_head_count, self.score_stride) if qk_ring else None,
                    cross_depth=qk_depth if qk_ring else 0))
        # Match MQSMLA: each 256-column result half owns an independent,
        # row-contiguous protocol slot.  The first/second row groups are the
        # accumulator/partial result for the same D half.
        self.bmm2_res_ub_rings = [
            cbd.RingBuffer(
                cbd.MemLoc.UB, cbd.dtypes.float32,
                cbd.make_layout((2 * self.aligned_head_count, self.result_cols)), depth=1, data_format="nd")
            for _ in range(_HEAD_DIM // self.result_cols)]
        if not contiguous_dense:
            self.kv_in_ub = cbd.Buffer(cbd.MemLoc.UB, dtype, cbd.make_layout((self.gather_rows * _HEAD_DIM,)))
            self.kv_out_ub = cbd.Buffer(
                cbd.MemLoc.UB, dtype, cbd.make_layout((self.gather_nz_pitch * _HEAD_DIM,)))
            if not local_pa_cmp:
                self.sparse_indices_ub_ring = cbd.RingBuffer(
                    cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((_BASE_TILE_SIZE,)),
                    depth=index_depth, data_format="nd")
        if contiguous_dense:
            # Long HCA spends the second Q slot on a KV lookahead.
            self.dense_query_l1_ring = cbd.RingBuffer(
                cbd.MemLoc.L1, dtype, cbd.make_layout((self.aligned_head_count, _HEAD_DIM)),
                depth=1 if long_cmp else 2, data_format="nz")
            # 64 KiB of Q, three 128 KiB KV slots, and two 16 KiB P slots.
            self.dense_kv_l1_ring = cbd.RingBuffer(
                cbd.MemLoc.L1, dtype, cbd.make_layout((self.kv_tile_rows, _HEAD_DIM)),
                depth=3 if long_cmp else 2, data_format="nz")
        if not contiguous_dense:
            # Restore fixed half-tile Q groups around the KV/P storage.
            # Logical head counts remain independent of the AIV subblock split.
            self.q_front_heads = min(query_head_tile_size, _SMALL_QUERY_HEAD_TILE_SIZE)
            self.q_back_heads = max(query_head_tile_size - _SMALL_QUERY_HEAD_TILE_SIZE, 0)
            self.query_front_l1_ring = cbd.RingBuffer(
                cbd.MemLoc.L1, dtype, cbd.make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _Q_WIDE_COLS)),
                data_format="nz", depth=2)
            self.query_front_l1_tail = cbd.Buffer(
                cbd.MemLoc.L1, dtype, cbd.make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _BASE_TILE_SIZE)),
                data_format="nz")
            # Direct PA has two live tiles (the next QK and the pending PV).
            # Revisit the same L1 slot on alternating ORI and CMP tiles.
            cmp_ring_depth = 2 if cube_loads_pa else _KV_RING_DEPTH - int(cube_loads_ori)
            kv_layout = cbd.make_layout((_KV_SLOT_ELEMS,))
            self.kv_l1_rings = [
                cbd.RingBuffer(cbd.MemLoc.L1, dtype, kv_layout, depth=cmp_ring_depth, data_format="nd")]
            if cube_loads_ori:
                self.ori_lower_l1 = cbd.Buffer(cbd.MemLoc.L1, dtype, kv_layout, data_format="nd")
        # Keep P and its padding in a fixed 16 KiB region for every M.
        p_padding_bytes = (_QUERY_HEAD_TILE_SIZE - self.aligned_head_count) * _BASE_TILE_SIZE
        if p_padding_bytes:
            self.p_l1_padding_before = cbd.Buffer(
                cbd.MemLoc.L1, cbd.dtypes.uint8, cbd.make_layout((p_padding_bytes,)), data_format="nd")
        self.bmm2_a_l1_ring = cbd.RingBuffer(
            cbd.MemLoc.L1, dtype, cbd.make_layout((self.aligned_head_count * self.kv_tile_rows,)),
            depth=2 if contiguous_dense else 1, data_format="nd")
        if p_padding_bytes:
            self.p_l1_padding_after = cbd.Buffer(
                cbd.MemLoc.L1, cbd.dtypes.uint8, cbd.make_layout((p_padding_bytes,)), data_format="nd")
        if not contiguous_dense:
            self.kv_l1_rings.append(
                cbd.RingBuffer(cbd.MemLoc.L1, dtype, kv_layout, depth=cmp_ring_depth, data_format="nd"))
            if cube_loads_ori:
                self.ori_upper_l1 = cbd.Buffer(cbd.MemLoc.L1, dtype, kv_layout, data_format="nd")
            self.query_back_l1_ring = cbd.RingBuffer(
                cbd.MemLoc.L1, dtype, cbd.make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _Q_WIDE_COLS)),
                data_format="nz", depth=2)
            self.query_back_l1_tail = cbd.Buffer(
                cbd.MemLoc.L1, dtype, cbd.make_layout((_SMALL_QUERY_HEAD_TILE_SIZE, _BASE_TILE_SIZE)),
                data_format="nz")
        self.l0a_ring = cbd.RingBuffer(
            cbd.MemLoc.L0A, dtype, cbd.make_layout((query_head_tile_size, self.kv_tile_rows)),
            depth=2 if long_cmp else 3 if packed_hca else _L0A_RING_DEPTH,
            physical_layout=cbd.make_layout(
                (self.kv_tile_rows // _NZ_ROW, self.aligned_head_count // _NZ_ROW, _NZ_ROW, _NZ_ROW),
                stride=(self.aligned_head_count * _NZ_ROW, _NZ_FACE, _NZ_ROW, 1)),
            data_format="nz")
        self.l0b_ring = cbd.RingBuffer(
            cbd.MemLoc.L0B, self.dtype, cbd.make_layout((self.kv_tile_rows, matmul_d_slice)),
            depth=2 if long_cmp else _L0B_SLOTS * _FP32_VECTOR_LENGTH // matmul_d_slice,
            physical_layout=cbd.make_layout(
                (matmul_d_slice // _NZ_ROW, self.kv_tile_rows // _NZ_ROW, _NZ_ROW, _NZ_ROW),
                stride=(self.kv_tile_rows * _NZ_ROW, _NZ_FACE, _NZ_ROW, 1)),
            data_format="nz")
        self.bmm2_res_l0c_ring = cbd.RingBuffer(
            cbd.MemLoc.L0C, cbd.dtypes.float32,
            cbd.make_layout((self.query_head_tile_size, _HEAD_DIM if self.full_pv_result else matmul_d_slice)),
            depth=1 if self.full_pv_result else _HEAD_DIM // matmul_d_slice, data_format="nz")
        self.bmm1_res_l0c = cbd.Buffer(
            cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((self.query_head_tile_size, self.kv_tile_rows)),
            data_format="nz")
        self.cross_core_rings = {name: getattr(self, name) for name in ("bmm1_res_ub_ring", "bmm2_a_l1_ring")}

    def get_next_bmm1_res_ub(self, is_write):
        channel = self.cross_core_rings["bmm1_res_ub_ring"]
        return channel.next_write() if is_write else channel.next_read()

    def get_next_kv_l1_buffers(self, is_write):
        if is_write:
            return (self.kv_l1_rings[0].next_write(), self.kv_l1_rings[1].next_write())
        return (self.kv_l1_rings[0].next_read(), self.kv_l1_rings[1].next_read())

    def get_next_bmm2_res_ub_buffers(self, is_write):
        is_first_tile = (
            self.bmm2_res_ub_rings[0].next_write() if is_write else self.bmm2_res_ub_rings[0].next_read())
        if self.full_pv_result:
            acc = cbd.tile_slice(is_first_tile, (self.query_head_tile_size, _HEAD_DIM), (0, 0))
            pv = cbd.tile_slice(is_first_tile, (self.query_head_tile_size, _HEAD_DIM), (1, 0))
            return acc, pv, acc, pv
        second = self.bmm2_res_ub_rings[1].next_write() if is_write else self.bmm2_res_ub_rings[1].next_read()
        return (
            cbd.tile_slice(is_first_tile, (self.query_head_tile_size, _RESULT_HALF_COLS), (0, 0)),
            cbd.tile_slice(is_first_tile, (self.query_head_tile_size, _RESULT_HALF_COLS), (1, 0)),
            cbd.tile_slice(second, (self.query_head_tile_size, _RESULT_HALF_COLS), (0, 0)),
            cbd.tile_slice(second, (self.query_head_tile_size, _RESULT_HALF_COLS), (1, 0)))


class HighPerfSmlaVec0Indices:
    """Stage sparse rows in UB and publish their NZ representation to the matching L1 half."""

    def __init__(self, buffer_storage, batch_mode):
        self.buffer_storage = buffer_storage
        self.batch_mode = batch_mode

    @cbd.jit
    def init_vec0_buffers(self):
        # VF gather initialization: zero each local 16-bit gather slot.
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=_F16_BITS)
            zero_reg = reg.vdups(0.0, self.buffer_storage.dtype, mask=mask)
            for i in range(self.buffer_storage.gather_rows * _HEAD_DIM // _FP16_VECTOR_LENGTH):
                reg.vstore(self.buffer_storage.kv_in_ub, i * _FP16_VECTOR_LENGTH, zero_reg, mask)

    @cbd.jit
    def copy_in_sparse_indices(
        self, indices, query_row_idx, kv_tile_idx, valid_kv_length, sparse_index_stride, prior_query_tile_count,
        global_tile, target):
        kv_index_start = kv_tile_idx * _BASE_TILE_SIZE
        remaining_kv_indices = valid_kv_length - kv_index_start
        valid_index_count = scalar_select(
            remaining_kv_indices > 0,
            scalar_select(remaining_kv_indices < _BASE_TILE_SIZE, remaining_kv_indices, _BASE_TILE_SIZE), 0)
        if valid_index_count > 0:
            index_row = indices[query_row_idx * sparse_index_stride :,].view(sparse_index_stride)
            cbd.mem_copy(
                target[0:valid_index_count,], index_row[kv_index_start : kv_index_start + valid_index_count,])

    @cbd.jit
    def copy_in_sparse_kv(
        self, kv_gm, kv_base_row, global_tile, kv_half_idx, kv_len, chunk, valid_kv_length, stream_kv_tile_idx,
        kv_indices):
        valid_segment_kv_rows = scalar_select(valid_kv_length < kv_len, valid_kv_length, kv_len)
        remaining_kv_indices = valid_segment_kv_rows - stream_kv_tile_idx * _BASE_TILE_SIZE
        valid_tile_kv_rows = scalar_select(
            remaining_kv_indices > 0,
            scalar_select(remaining_kv_indices < _BASE_TILE_SIZE, remaining_kv_indices, _BASE_TILE_SIZE), 0)
        kv_row_start = kv_half_idx * _KV_ROWS_PER_HALF + chunk * _GATHER_TILE_ROWS
        if valid_tile_kv_rows >= kv_row_start + _GATHER_TILE_ROWS:
            self.copy_in_kv_rows(kv_gm, kv_base_row, kv_indices, kv_row_start, valid_tile_kv_rows, True)
        else:
            self.copy_in_kv_rows(kv_gm, kv_base_row, kv_indices, kv_row_start, valid_tile_kv_rows, False)

    @cbd.jit
    def copy_in_kv_rows(
        self, kv_gm, kv_base_row, kv_indices, kv_row_start, valid_tile_kv_rows, is_full_gather_chunk):
        pair_count = self.buffer_storage.gather_rows // 2
        if cbd.const_expr(not is_full_gather_chunk):
            remaining = valid_tile_kv_rows - kv_row_start
            pair_count = max(0, min((self.buffer_storage.gather_rows // 2), (remaining + 1) // 2))
        # Empty fragments need no GM reads. Vec0 still publishes every L1 slot.
        for i in range(pair_count):
            # Each gather pair copies two adjacent destination KV rows.
            kv_row = kv_row_start + i * 2
            if cbd.const_expr(is_full_gather_chunk):
                first_index = cbd.dtypes.int64(cbd.dtypes.uint32(kv_indices[kv_row]))
                second_index = cbd.dtypes.int64(cbd.dtypes.uint32(kv_indices[kv_row + 1]))
                if cbd.const_expr(self.batch_mode == _BATCH_MODE_SINGLE):
                    first_kv_row = first_index
                    second_kv_row = second_index
                else:
                    first_kv_row = kv_base_row + first_index
                    second_kv_row = kv_base_row + second_index
                lower_kv_row = scalar_select(first_kv_row < second_kv_row, first_kv_row, second_kv_row)
                higher_kv_row = scalar_select(first_kv_row < second_kv_row, second_kv_row, first_kv_row)
                src = kv_gm.view(cbd.dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM, _HEAD_DIM)
                dst = self.buffer_storage.kv_in_ub.view(self.buffer_storage.gather_rows, _HEAD_DIM)
                cbd.mem_copy(
                    cbd.tile_slice(dst, (2, _HEAD_DIM), (i, 0)),
                    (
                        cbd.tile_slice(src, (1, _HEAD_DIM), (lower_kv_row, 0)).view(1, _HEAD_DIM),
                        cbd.tile_slice(src, (1, _HEAD_DIM), (higher_kv_row, 0)).view(1, _HEAD_DIM)),
                    options=cbd.copy_options(l2_cache_ctl=1))
            else:
                first_kv_index = cbd.dtypes.int32(-1)
                second_kv_index = cbd.dtypes.int32(-1)
                if kv_row < valid_tile_kv_rows:
                    first_kv_index = kv_indices[kv_row]
                if kv_row + 1 < valid_tile_kv_rows:
                    second_kv_index = kv_indices[kv_row + 1]
                if first_kv_index >= 0 and second_kv_index >= 0:
                    first_index = cbd.dtypes.int64(cbd.dtypes.uint32(first_kv_index))
                    second_index = cbd.dtypes.int64(cbd.dtypes.uint32(second_kv_index))
                    if cbd.const_expr(self.batch_mode == _BATCH_MODE_SINGLE):
                        first_kv_row = first_index
                        second_kv_row = second_index
                    else:
                        first_kv_row = kv_base_row + first_index
                        second_kv_row = kv_base_row + second_index
                    lower_kv_row = scalar_select(first_kv_row < second_kv_row, first_kv_row, second_kv_row)
                    higher_kv_row = scalar_select(first_kv_row < second_kv_row, second_kv_row, first_kv_row)
                    src = kv_gm.view(cbd.dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM, _HEAD_DIM)
                    dst = self.buffer_storage.kv_in_ub.view(self.buffer_storage.gather_rows, _HEAD_DIM)
                    cbd.mem_copy(
                        cbd.tile_slice(dst, (2, _HEAD_DIM), (i, 0)),
                        (
                            cbd.tile_slice(src, (1, _HEAD_DIM), (lower_kv_row, 0)).view(1, _HEAD_DIM),
                            cbd.tile_slice(src, (1, _HEAD_DIM), (higher_kv_row, 0)).view(1, _HEAD_DIM)),
                        options=cbd.copy_options(l2_cache_ctl=1))
                elif first_kv_index >= 0 or second_kv_index >= 0:
                    valid_kv_index = scalar_select(first_kv_index >= 0, first_kv_index, second_kv_index)
                    if not cbd.const_expr(self.batch_mode == _BATCH_MODE_SINGLE):
                        valid_kv_index = kv_base_row + valid_kv_index
                    cbd.mem_copy(
                        cbd.tile_slice(
                            self.buffer_storage.kv_in_ub.view(self.buffer_storage.gather_rows, _HEAD_DIM),
                            (1, _HEAD_DIM), (2 * i, 0)),
                        cbd.tile_slice(
                            kv_gm.view(cbd.dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM, _HEAD_DIM),
                            (1, _HEAD_DIM), (valid_kv_index, 0)),
                        options=cbd.copy_options(l2_cache_ctl=1))

    @cbd.jit
    def pa_scalar_element_offset(
        self, logical_row, block_table, batch_idx, page_size, block_table_width,
        page_stride_elements: cbd.Constexpr[int]):
        # An offset-mode sparse side already supplies physical token numbers.
        # Its table is omitted from address translation; continuous sides keep their table.
        offset = cbd.dtypes.int64(-1)
        if logical_row >= 0:
            page = logical_row // page_size
            if block_table_width > 0:
                page = cbd.dtypes.int64(block_table[batch_idx * block_table_width + page])
            offset = page * cbd.dtypes.int64(page_stride_elements) + (logical_row % page_size) * _HEAD_DIM
        return offset

    @cbd.jit
    def copy_in_pa_scalar_sparse_kv(
        self, kv_gm, sparse_indices_gm, block_table_gm, query_row_idx, page_tile, sparse_index_stride,
        page_size, page_stride_elements: cbd.Constexpr[int], block_table_width):
        batch_idx, kv_half_idx, chunk, valid_kv_length, stream_kv_tile_idx = page_tile
        fragment_start = (
            stream_kv_tile_idx * _BASE_TILE_SIZE + kv_half_idx * _KV_ROWS_PER_HALF + chunk * _GATHER_TILE_ROWS)
        dst = self.buffer_storage.kv_in_ub.view(_GATHER_TILE_ROWS, _HEAD_DIM)
        for pair in range(_GATHER_PAIRS):
            first = cbd.dtypes.int64(-1)
            second = cbd.dtypes.int64(-1)
            index = fragment_start + pair * 2
            if index < valid_kv_length:
                logical = cbd.dtypes.int64(sparse_indices_gm[query_row_idx * sparse_index_stride + index])
                first = self.pa_scalar_element_offset(
                    logical, block_table_gm, batch_idx, page_size, block_table_width, page_stride_elements)
            if index + 1 < valid_kv_length:
                logical = cbd.dtypes.int64(sparse_indices_gm[query_row_idx * sparse_index_stride + index + 1])
                second = self.pa_scalar_element_offset(
                    logical, block_table_gm, batch_idx, page_size, block_table_width, page_stride_elements)
            # The physical page order can change when a batch is repacked.
            # Keep each sparse token in its logical slot, including duplicate tokens.
            if first >= 0:
                cbd.mem_copy(
                    cbd.tile_slice(dst, (1, _HEAD_DIM), (pair * 2, 0)),
                    kv_gm[first : first + _HEAD_DIM,].view(1, _HEAD_DIM),
                    options=cbd.copy_options(l2_cache_ctl=1))
            if second >= 0:
                cbd.mem_copy(
                    cbd.tile_slice(dst, (1, _HEAD_DIM), (pair * 2 + 1, 0)),
                    kv_gm[second : second + _HEAD_DIM,].view(1, _HEAD_DIM),
                    options=cbd.copy_options(l2_cache_ctl=1))

    @cbd.jit
    def copy_in_pa_scalar_dense_kv(
        self, kv_gm, block_table_gm, page_tile, ori_kv_start_row, page_size,
        page_stride_elements: cbd.Constexpr[int], block_table_width):
        batch_idx, kv_half_idx, chunk, valid_kv_length, stream_kv_tile_idx = page_tile
        fragment_start = (
            stream_kv_tile_idx * _BASE_TILE_SIZE + kv_half_idx * _KV_ROWS_PER_HALF + chunk * _GATHER_TILE_ROWS)
        remaining = valid_kv_length - fragment_start
        valid_rows = scalar_select(
            remaining > 0, scalar_select(remaining < _GATHER_TILE_ROWS, remaining, _GATHER_TILE_ROWS), 0)
        copied = cbd.dtypes.int64(0)
        dst = self.buffer_storage.kv_in_ub.view(_GATHER_TILE_ROWS, _HEAD_DIM)
        while copied < valid_rows:
            logical = ori_kv_start_row + fragment_start + copied
            offset = self.pa_scalar_element_offset(
                logical, block_table_gm, batch_idx, page_size, block_table_width, page_stride_elements)
            page_rows = page_size - logical % page_size
            copy_rows = scalar_select(page_rows < valid_rows - copied, page_rows, valid_rows - copied)
            cbd.mem_copy(
                dst[copied : copied + copy_rows, None],
                kv_gm[offset : offset + copy_rows * _HEAD_DIM,].view(copy_rows, _HEAD_DIM),
                options=cbd.copy_options(l2_cache_ctl=1))
            copied = copied + copy_rows

    @cbd.jit
    def copy_in_dense_kv(
        self, kv_gm, kv_base_row, kv_half_idx, kv_len, chunk, valid_kv_length, stream_kv_tile_idx,
        ori_kv_start_row):
        valid_segment_rows = scalar_select(valid_kv_length < kv_len, valid_kv_length, kv_len)
        subblock_start = (
            stream_kv_tile_idx * _BASE_TILE_SIZE + kv_half_idx * _KV_ROWS_PER_HALF + chunk * _GATHER_TILE_ROWS)
        remaining = valid_segment_rows - subblock_start
        valid_rows = scalar_select(
            remaining > 0, scalar_select(remaining < _GATHER_TILE_ROWS, remaining, _GATHER_TILE_ROWS), 0)
        if valid_rows > 0:
            source_start = kv_base_row + ori_kv_start_row + subblock_start
            source = kv_gm.view(cbd.dtypes.uint64(math.prod(kv_gm.shape)) // _HEAD_DIM, _HEAD_DIM)[
                source_start : source_start + valid_rows, 0:_HEAD_DIM]
            cbd.mem_copy(
                self.buffer_storage.kv_in_ub.view(_GATHER_TILE_ROWS, _HEAD_DIM)[0:valid_rows, 0:_HEAD_DIM],
                source, options=cbd.copy_options(l2_cache_ctl=1))

    @cbd.jit
    def convert_kv_nd_to_nz_full(self):
        source = self.buffer_storage.kv_in_ub
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=_F16_BITS)
            for kv_row in range(self.buffer_storage.gather_rows):
                for quarter in cbd.range_constexpr(_HEAD_DIM // _FP16_VECTOR_LENGTH):
                    value = reg.vload(source, kv_row * _HEAD_DIM + quarter * _FP16_VECTOR_LENGTH)
                    reg.vstore_strided(
                        self.buffer_storage.kv_out_ub,
                        quarter * (self.buffer_storage.gather_nz_pitch * _BASE_TILE_SIZE) + kv_row * _NZ_ROW,
                        value, mask, block_stride=self.buffer_storage.gather_nz_pitch, repeat_stride=0)

    @cbd.jit
    def convert_kv_nd_to_nz_tail(self, valid_rows):
        source = self.buffer_storage.kv_in_ub
        padded_rows = (valid_rows + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        # VF layout conversion: restage gathered KV rows into the padded NZ fragment.
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=_F16_BITS)
            for kv_row in cbd.range(
                cbd.dtypes.int32(0), cbd.dtypes.int32(valid_rows), cbd.dtypes.int32(1), unroll=1):
                for quarter in cbd.range_constexpr(_HEAD_DIM // _FP16_VECTOR_LENGTH):
                    value = reg.vload(source, kv_row * _HEAD_DIM + quarter * _FP16_VECTOR_LENGTH)
                    reg.vstore_strided(
                        self.buffer_storage.kv_out_ub,
                        quarter * (self.buffer_storage.gather_nz_pitch * _BASE_TILE_SIZE) + kv_row * _NZ_ROW,
                        value, mask, block_stride=self.buffer_storage.gather_nz_pitch, repeat_stride=0)
            zero = reg.vdups(0.0, self.buffer_storage.dtype, mask=mask)
            for kv_row in cbd.range(
                cbd.dtypes.int32(valid_rows), cbd.dtypes.int32(padded_rows), cbd.dtypes.int32(1), unroll=1):
                for quarter in cbd.range_constexpr(_HEAD_DIM // _FP16_VECTOR_LENGTH):
                    reg.vstore_strided(
                        self.buffer_storage.kv_out_ub,
                        quarter * (self.buffer_storage.gather_nz_pitch * _BASE_TILE_SIZE) + kv_row * _NZ_ROW,
                        zero, mask, block_stride=self.buffer_storage.gather_nz_pitch, repeat_stride=0)


class HighPerfSmlaVector:
    """Maintain online softmax state per head and merge PV contributions before writing outputs."""

    def __init__(self, buffer_storage, batch_consistency):
        self.batch_consistency = batch_consistency
        self.buffer_storage = buffer_storage
        self.query_head_tile_size = buffer_storage.query_head_tile_size

    @cbd.jit
    def init_no_sink_buffer(self):
        # No sink GM access: initialize every logical head, including padding,
        # in the AIV-owned UB buffer before the common softmax path consumes it.
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(self.query_head_tile_size, elem_bits=_F32_BITS)
            negative_inf = reg.vreinterpret(
                reg.vdups(_F32_NEG_INF_BITS, cbd.dtypes.uint32, mask=mask), cbd.dtypes.float32)
            reg.vstore(self.buffer_storage.sinks_ub, 0, negative_inf, mask)

    @cbd.jit
    def init_empty_output_buffers(self, return_softmax_lse):
        active_heads = self.query_head_tile_size
        with cbd.vf(mode="simd"):
            mask_fp16 = reg.full_mask(elem_bits=_F16_BITS)
            zero_reg = reg.vdups(0.0, self.buffer_storage.dtype, mask=mask_fp16)
            for i in cbd.range(
                cbd.dtypes.int32(0),
                cbd.dtypes.int32(self.buffer_storage.zero_output_heads * (_HEAD_DIM // _FP16_VECTOR_LENGTH)),
                cbd.dtypes.int32(1), unroll=1):
                reg.vstore(
                    self.buffer_storage.zero_attention_out_ub, i * _FP16_VECTOR_LENGTH, zero_reg, mask_fp16)
            if return_softmax_lse:
                lse_mask, _ = reg.update_mask(active_heads, elem_bits=_F32_BITS)
                empty_lse = reg.vdups(0.0, cbd.dtypes.float32, mask=lse_mask)
                reg.vstore(self.buffer_storage.zero_softmax_lse_ub, 0, empty_lse, lse_mask)
        # These ordinary UB buffers are tracked by automatic buffer synchronization.

    @cbd.jit
    def copy_out_empty_query(
        self, attention_out_gm, softmax_lse_gm, const_info, query_row_idx, head_start, valid_head_count):
        if valid_head_count > 0:
            first_head = cbd.dtypes.int64(query_row_idx) * const_info.num_heads_q + head_start
            output_start = first_head * _HEAD_DIM
            for head_offset in range(0, valid_head_count, self.buffer_storage.zero_output_heads):
                head_count = min(self.buffer_storage.zero_output_heads, valid_head_count - head_offset)
                start = output_start + head_offset * _HEAD_DIM
                end = start + head_count * _HEAD_DIM
                cbd.mem_copy(
                    attention_out_gm[start:end,],
                    self.buffer_storage.zero_attention_out_ub[0 : head_count * _HEAD_DIM,],
                    options=cbd.copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL))
            if const_info.return_softmax_lse:
                lse_stop = first_head + cbd.dtypes.int64(valid_head_count)
                cbd.mem_copy(
                    softmax_lse_gm[first_head:lse_stop,],
                    self.buffer_storage.zero_softmax_lse_ub[0:valid_head_count,])

    @cbd.jit
    def compute_vec1_softmax(
        self, softmax_tile, bmm1_res_ub, vec1_res_ub, softmax_bounds, continuation=0,
        extended_kv_tile: cbd.Constexpr[bool] = False, short_kv_tile: cbd.Constexpr[bool] = False):
        """Update per-head maxima and sums from QK and pack the masked probabilities in NZ order for PV."""
        active_query_idx, kv_tile_idx, scale, is_first_tile, is_full_kv_tile = softmax_tile
        valid_tile_kv_rows, active_heads, block_start = softmax_bounds
        extra_rows = max(0, valid_tile_kv_rows - _BASE_TILE_SIZE)
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=_F32_BITS)
            mask_fp16 = reg.full_mask(elem_bits=_F16_BITS)
            # One FP32 lane per head covers the full 64-head tile.
            one_lane, _ = reg.update_mask(1, elem_bits=_F32_BITS)
            softmax_state_offset = active_query_idx % 2 * _FP32_VECTOR_LENGTH
            if cbd.const_expr(is_first_tile):
                sink_reg = reg.vload(self.buffer_storage.sinks_ub)
                no_sink = reg.vreinterpret(reg.vdups(_F32_NEG_INF_BITS, cbd.dtypes.uint32), cbd.dtypes.float32)
                continued = reg.vges(reg.vdups(cbd.dtypes.int32(continuation), cbd.dtypes.int32), 1, mask=mask)
                sink_reg = reg.vselect(no_sink, sink_reg, cond_mask=continued)
                neg_inf = reg.veqs(reg.vreinterpret(sink_reg, cbd.dtypes.uint32), _F32_NEG_INF_BITS, mask=mask)
                # Preserve +inf so online softmax matches the upstream golden.

                scaled_sink_reg = reg.vdups(
                    _F32_MIN, cbd.dtypes.float32, mask=neg_inf, mode="merging", merge=sink_reg)
                # Only -inf needs a finite sentinel and zero initial mass.
                # For +inf, exp(old_max - new_max) propagates NaN as upstream.

                reg.vstore(self.buffer_storage.softmax_max_ub, softmax_state_offset, scaled_sink_reg, mask)
                initial_sum = reg.vdups(1.0, cbd.dtypes.float32)
                initial_sum = reg.vdups(0.0, cbd.dtypes.float32, mask=neg_inf, mode="merging", merge=initial_sum)
                reg.vstore(self.buffer_storage.softmax_sum_ub, softmax_state_offset, initial_sum, mask)
                # Order these state stores before the following state loads.
                reg.vmem_bar("vst_vld")
            old_max = reg.vload(self.buffer_storage.softmax_max_ub, softmax_state_offset)
            reg.vmem_bar("vld_vst")
            old_sum = reg.vload(self.buffer_storage.softmax_sum_ub, softmax_state_offset)
            if cbd.const_expr(self.batch_consistency and not is_first_tile):
                # Start each new reduction group without the previous mass or sink.
                reset = reg.vges(reg.vdups(cbd.dtypes.int32(block_start), cbd.dtypes.int32), 1, mask=mask)
                old_max = reg.vselect(reg.vdups(_F32_MIN, cbd.dtypes.float32), old_max, cond_mask=reset)
                old_sum = reg.vselect(reg.vdups(0.0, cbd.dtypes.float32), old_sum, cond_mask=reset)
                reg.vstore(self.buffer_storage.softmax_max_ub, softmax_state_offset, old_max, mask)
                reg.vmem_bar("vst_vld")

            if cbd.const_expr(self.buffer_storage.reuse_scaled_scores):
                previous_max = reg.vload(self.buffer_storage.softmax_max_ub, softmax_state_offset)
                reg.vmem_bar("vld_vst")
            neg_inf_reg = reg.vreinterpret(reg.vdups(_F32_NEG_INF_BITS, cbd.dtypes.uint32), cbd.dtypes.float32)
            if cbd.const_expr(short_kv_tile):
                short_valid, _ = reg.update_mask(valid_tile_kv_rows, elem_bits=_F32_BITS)
            elif cbd.const_expr(not is_full_kv_tile):
                even_index_reg = reg.vmuls(reg.varange(0, cbd.dtypes.int32), 2, mask=mask)
                odd_index_reg = reg.vadds(even_index_reg, 1, mask=mask)
                invalid_even = reg.vges(even_index_reg, cbd.dtypes.int32(valid_tile_kv_rows), mask=mask)
                invalid_odd = reg.vges(odd_index_reg, cbd.dtypes.int32(valid_tile_kv_rows), mask=mask)
            p_store_mask = mask_fp16
            if cbd.const_expr(not is_full_kv_tile):
                p_store_mask, _ = reg.update_mask(
                    min((valid_tile_kv_rows + 15) // 16 * 16, _BASE_TILE_SIZE), elem_bits=16)
            extra_p_mask, _ = reg.update_mask(
                min(self.buffer_storage.hca_cmp_rows, _FP32_VECTOR_LENGTH), elem_bits=16)
            zero = reg.vdups(0.0, cbd.dtypes.float32)
            max_cursor = reg.vsqueeze_and_storeunalign_init(self.buffer_storage.softmax_max_ub)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cbd.range(
                cbd.dtypes.int32(0), cbd.dtypes.int32(active_heads), cbd.dtypes.int32(1), unroll=1):
                if cbd.const_expr(short_kv_tile):
                    offset = query_head_row * self.buffer_storage.score_stride
                    scores = reg.vmuls(reg.vload(bmm1_res_ub, offset), scale, mask=mask)
                    scores = reg.vselect(scores, neg_inf_reg, cond_mask=short_valid)
                    reg.vstore(bmm1_res_ub, offset, scores, mask)
                    row_max_reg = reg.vreduce_max(scores, mask=mask)
                else:
                    score_even_reg, score_odd_reg = reg.vload_deinterleave(
                        bmm1_res_ub, query_head_row * self.buffer_storage.score_stride)
                    score_even_reg = reg.vmuls(score_even_reg, scale, mask=mask)
                    score_odd_reg = reg.vmuls(score_odd_reg, scale, mask=mask)
                    if cbd.const_expr(not is_full_kv_tile):
                        score_even_reg = reg.vselect(neg_inf_reg, score_even_reg, cond_mask=invalid_even)
                        score_odd_reg = reg.vselect(neg_inf_reg, score_odd_reg, cond_mask=invalid_odd)
                    if cbd.const_expr(self.buffer_storage.reuse_scaled_scores):
                        reg.vstore_interleave(
                            bmm1_res_ub, query_head_row * self.buffer_storage.score_stride, score_even_reg,
                            score_odd_reg)
                        row_max_reg = reg.vreduce_max(
                            reg.vmax(score_even_reg, score_odd_reg, mask=mask), mask=mask)
                    else:
                        row_max_reg = reg.vmax(
                            reg.vreduce_max(score_even_reg, mask=mask),
                            reg.vreduce_max(score_odd_reg, mask=mask), mask=mask)
                if cbd.const_expr(extended_kv_tile):
                    for side in cbd.range_constexpr((self.buffer_storage.hca_cmp_rows + 63) // 64):
                        column = _BASE_TILE_SIZE + side * _FP32_VECTOR_LENGTH
                        extra_valid, _ = reg.update_mask(
                            max(0, extra_rows - side * _FP32_VECTOR_LENGTH), elem_bits=32)
                        score_cmp = reg.vload(
                            bmm1_res_ub, query_head_row * self.buffer_storage.score_stride + column)
                        score_cmp = reg.vmuls(score_cmp, scale, mask=mask)
                        score_cmp = reg.vselect(score_cmp, neg_inf_reg, cond_mask=extra_valid)
                        row_max_reg = reg.vmax(row_max_reg, reg.vreduce_max(score_cmp, mask=mask), mask=mask)
                if cbd.const_expr(not self.buffer_storage.reuse_scaled_scores):
                    row_max_reg = reg.vdup(row_max_reg, mask=mask)
                    prior_max_reg = reg.vload_broadcast(
                        self.buffer_storage.softmax_max_ub, softmax_state_offset + query_head_row)
                    row_max_reg = reg.vmax(row_max_reg, prior_max_reg, mask=mask)
                reg.vsqueeze_and_storeunalign(
                    self.buffer_storage.softmax_max_ub, softmax_state_offset, row_max_reg, max_cursor,
                    mask=one_lane)
            reg.vsqueeze_and_storeunalign_finalize(
                self.buffer_storage.softmax_max_ub, softmax_state_offset, max_cursor)
            reg.vmem_bar("vst_vld")
            if cbd.const_expr(self.buffer_storage.reuse_scaled_scores):
                row_maxima = reg.vload(self.buffer_storage.softmax_max_ub, softmax_state_offset)
                row_maxima = reg.vmax(row_maxima, previous_max, mask=mask)
                reg.vmem_bar("vld_vst")
                reg.vstore(self.buffer_storage.softmax_max_ub, softmax_state_offset, row_maxima, mask)
                reg.vmem_bar("vst_vld")
            sum_cursor = reg.vsqueeze_and_storeunalign_init(self.buffer_storage.softmax_sum_ub)
            for query_head_row in cbd.range(
                cbd.dtypes.int32(0), cbd.dtypes.int32(active_heads), cbd.dtypes.int32(1), unroll=1):
                if cbd.const_expr(short_kv_tile):
                    row_max_reg = reg.vload_broadcast(
                        self.buffer_storage.softmax_max_ub, softmax_state_offset + query_head_row)
                    offset = query_head_row * self.buffer_storage.score_stride
                    scores = reg.vload(bmm1_res_ub, offset)
                    exponentials = reg.vexp_sub(scores, row_max_reg, mask=mask)
                    exponentials = reg.vselect(exponentials, zero, cond_mask=short_valid)
                    row_sum_reg = reg.vreduce_sum(exponentials, mask=mask)
                else:
                    score_even_reg, score_odd_reg = reg.vload_deinterleave(
                        bmm1_res_ub, query_head_row * self.buffer_storage.score_stride)
                    if cbd.const_expr(not self.buffer_storage.reuse_scaled_scores):
                        score_even_reg = reg.vmuls(score_even_reg, scale, mask=mask)
                        score_odd_reg = reg.vmuls(score_odd_reg, scale, mask=mask)
                        if cbd.const_expr(not is_full_kv_tile):
                            score_even_reg = reg.vselect(neg_inf_reg, score_even_reg, cond_mask=invalid_even)
                            score_odd_reg = reg.vselect(neg_inf_reg, score_odd_reg, cond_mask=invalid_odd)
                    row_max_reg = reg.vload_broadcast(
                        self.buffer_storage.softmax_max_ub, softmax_state_offset + query_head_row)
                    exp_even_reg = reg.vexp_sub(score_even_reg, row_max_reg, mask=mask)
                    exp_odd_reg = reg.vexp_sub(score_odd_reg, row_max_reg, mask=mask)
                    if cbd.const_expr(not is_full_kv_tile):
                        exp_even_reg = reg.vselect(zero, exp_even_reg, cond_mask=invalid_even)
                        exp_odd_reg = reg.vselect(zero, exp_odd_reg, cond_mask=invalid_odd)
                    row_sum_reg = reg.vadd(
                        reg.vreduce_sum(exp_even_reg, mask=mask), reg.vreduce_sum(exp_odd_reg, mask=mask),
                        mask=mask)
                if cbd.const_expr(extended_kv_tile):
                    for side in cbd.range_constexpr((self.buffer_storage.hca_cmp_rows + 63) // 64):
                        column = _BASE_TILE_SIZE + side * _FP32_VECTOR_LENGTH
                        extra_valid, _ = reg.update_mask(
                            max(0, extra_rows - side * _FP32_VECTOR_LENGTH), elem_bits=32)
                        score_cmp = reg.vload(
                            bmm1_res_ub, query_head_row * self.buffer_storage.score_stride + column)
                        score_cmp = reg.vmuls(score_cmp, scale, mask=mask)
                        exp_cmp = reg.vexp_sub(score_cmp, row_max_reg, mask=mask)
                        exp_cmp = reg.vselect(exp_cmp, zero, cond_mask=extra_valid)
                        row_sum_reg = reg.vadd(row_sum_reg, reg.vreduce_sum(exp_cmp, mask=mask), mask=mask)
                        cmp_half = reg.vcast(exp_cmp, self.buffer_storage.dtype, mask=mask, rounding="rn")
                        packed_cmp, unused = reg.vdeinterleave(cmp_half, cmp_half)
                        reg.vstore_strided(
                            vec1_res_ub, (self.query_head_tile_size + 1) * column + query_head_row * _NZ_ROW,
                            packed_cmp, extra_p_mask, block_stride=self.query_head_tile_size + 1,
                            repeat_stride=0)
                if cbd.const_expr(not self.buffer_storage.reuse_scaled_scores):
                    row_sum_reg = reg.vdup(row_sum_reg, mask=mask)
                reg.vsqueeze_and_storeunalign(
                    self.buffer_storage.softmax_sum_ub, softmax_state_offset, row_sum_reg, sum_cursor,
                    mask=one_lane)
                if cbd.const_expr(short_kv_tile):
                    packed = reg.vcast(exponentials, self.buffer_storage.dtype, mask=mask, rounding="rn")
                    packed_p_reg, unused = reg.vdeinterleave(packed, packed)
                elif cbd.const_expr(self.buffer_storage.dtype == cbd.dtypes.float16):
                    # Interleave the FP32 token lanes first. Two even-lane
                    # narrowing conversions then pack into one register.
                    low, high = reg.vinterleave(exp_even_reg, exp_odd_reg)
                    low_half = reg.vcast(low, cbd.dtypes.float16, mask=mask, rounding="rn")
                    high_half = reg.vcast(high, cbd.dtypes.float16, mask=mask, rounding="rn")
                    packed_p_reg, unused = reg.vdeinterleave(low_half, high_half)
                else:
                    p_even_reg = reg.vcast(
                        exp_even_reg, self.buffer_storage.dtype, mask=mask, rounding="rn",
                        reg_layout=reg.RegLayout.ZERO)
                    p_odd_reg = reg.vcast(
                        exp_odd_reg, self.buffer_storage.dtype, mask=mask, rounding="rn",
                        reg_layout=reg.RegLayout.ONE)
                    packed_p_reg = reg.vadd(p_even_reg, p_odd_reg, mask=mask_fp16)
                reg.vstore_strided(
                    vec1_res_ub, query_head_row * _NZ_ROW, packed_p_reg, p_store_mask,
                    block_stride=self.query_head_tile_size + 1, repeat_stride=0)
            reg.vsqueeze_and_storeunalign_finalize(
                self.buffer_storage.softmax_sum_ub, softmax_state_offset, sum_cursor)
            reg.vmem_bar("vst_vld")
            row_max_reg = reg.vload(self.buffer_storage.softmax_max_ub, softmax_state_offset)
            tile_sum = reg.vload(self.buffer_storage.softmax_sum_ub, softmax_state_offset)
            rescale_factor_reg = reg.vexp_sub(old_max, row_max_reg, mask=mask)
            reg.vstore(
                self.buffer_storage.softmax_rescale_ub,
                active_query_idx % 2 * _BASE_TILE_SIZE + kv_tile_idx % 2 * _FP32_VECTOR_LENGTH,
                rescale_factor_reg, mask)
            row_sum_reg = reg.vmadd(old_sum, rescale_factor_reg, tile_sum, mask=mask)
            reg.vstore(self.buffer_storage.softmax_sum_ub, softmax_state_offset, row_sum_reg, mask)

    @cbd.jit
    def finalize_vec1_softmax_state(
        self, active_query_idx, scale, return_softmax_lse, partial: cbd.Constexpr[bool] = False):
        # VF softmax finalization: compact per-head state and optionally produce LSE.
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=_F32_BITS)
            softmax_state_offset = active_query_idx % 2 * _FP32_VECTOR_LENGTH
            softmax_max_reg = reg.vload(self.buffer_storage.softmax_max_ub, softmax_state_offset)
            softmax_sum_reg = reg.vload(self.buffer_storage.softmax_sum_ub, softmax_state_offset)
            empty_row_mask = reg.veqs(softmax_max_reg, _F32_MIN, mask=mask)
            pos_inf_reg = reg.vreinterpret(reg.vdups(_F32_POS_INF_BITS, cbd.dtypes.uint32), cbd.dtypes.float32)
            if return_softmax_lse and not partial:
                softmax_lse_reg = reg.vadd(reg.vlog(softmax_sum_reg, mask=mask), softmax_max_reg, mask=mask)
                softmax_lse_reg = reg.vselect(pos_inf_reg, softmax_lse_reg, cond_mask=empty_row_mask)
                # Preserve the online result, including NaN for a +inf sink.
                # Empty-KV queries use the separate zero-output fast path.

                reg.vstore(self.buffer_storage.softmax_max_ub, softmax_state_offset, softmax_lse_reg, mask)
            softmax_sum_reg = reg.vselect(pos_inf_reg, softmax_sum_reg, cond_mask=empty_row_mask)
            reg.vstore(self.buffer_storage.softmax_sum_ub, softmax_state_offset, softmax_sum_reg, mask)

    @cbd.jit
    def compute_vec2_attention_out(
        self, active_query_idx, kv_tile_idx, is_first_tile, is_last_tile, attention_acc_ub, bmm2_res_ub,
        attention_out_ub, active_heads, partial: cbd.Constexpr[bool] = False):
        # VF output update: accumulate PV tiles, then normalize and pack the final result.
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=_F32_BITS)
            for query_head_row in cbd.range(
                cbd.dtypes.int32(0), cbd.dtypes.int32(active_heads), cbd.dtypes.int32(1), unroll=1):
                rescale_factor_reg = reg.vdups(1.0, cbd.dtypes.float32)
                inv_softmax_sum_reg = reg.vdups(1.0, cbd.dtypes.float32)
                if cbd.const_expr(not is_first_tile):
                    rescale_factor_reg = reg.vload_broadcast(
                        self.buffer_storage.softmax_rescale_ub, active_query_idx % 2 * _BASE_TILE_SIZE
                        + kv_tile_idx % 2 * _FP32_VECTOR_LENGTH
                        + query_head_row)
                if cbd.const_expr(is_last_tile):
                    inv_softmax_sum_reg = reg.vdiv(
                        reg.vdups(1.0, cbd.dtypes.float32),
                        reg.vload_broadcast(
                            self.buffer_storage.softmax_sum_ub,
                            active_query_idx % 2 * _FP32_VECTOR_LENGTH + query_head_row),
                        mask=mask)
                for d_vector_tile in cbd.range_constexpr(self.buffer_storage.result_cols // _FP32_VECTOR_LENGTH):
                    output_element_offset = (
                        query_head_row * self.buffer_storage.result_cols + d_vector_tile * _FP32_VECTOR_LENGTH)
                    if cbd.const_expr(is_first_tile):
                        output_reg = reg.vload(attention_acc_ub, output_element_offset)
                    else:
                        output_reg = reg.vload(bmm2_res_ub, output_element_offset)
                        rescaled_previous_output_reg = reg.vmul(
                            reg.vload(attention_acc_ub, output_element_offset), rescale_factor_reg, mask=mask)
                        output_reg = reg.vadd(rescaled_previous_output_reg, output_reg, mask=mask)
                    if cbd.const_expr(is_last_tile):
                        output_reg = reg.vmul(output_reg, inv_softmax_sum_reg, mask=mask)
                        if cbd.const_expr(partial):
                            reg.vstore(attention_acc_ub, output_element_offset, output_reg, mask)
                        else:
                            packed_output_reg = reg.vcast(
                                output_reg, self.buffer_storage.dtype, mask=mask, rounding="rn")
                            reg.vstore_pack(
                                attention_out_ub,
                                query_head_row * (self.buffer_storage.result_cols * _F32_BYTES // _F16_BYTES)
                                + d_vector_tile * _FP32_VECTOR_LENGTH, packed_output_reg, mask,
                                pack_mode="b32_to_b16")
                    else:
                        reg.vstore(attention_acc_ub, output_element_offset, output_reg, mask)

    @cbd.jit
    def stage_partial_ms(
        self, fd_slot, active_query_idx, h0, valid_head_count, workspace, num_heads_q, cube_core_count):
        if valid_head_count > 0:
            stats_heads = scalar_select(num_heads_q > 64, 128, 64)
            stats_base = 2 * cube_core_count * num_heads_q * _HEAD_DIM + fd_slot * (2 * stats_heads)
            state_base = active_query_idx % 2 * _FP32_VECTOR_LENGTH
            cbd.mem_copy(
                workspace[stats_base + h0 : stats_base + h0 + valid_head_count,],
                self.buffer_storage.softmax_max_ub[state_base : state_base + valid_head_count,])
            cbd.mem_copy(
                workspace[stats_base + stats_heads + h0 : stats_base + stats_heads + h0 + valid_head_count,],
                self.buffer_storage.softmax_sum_ub[state_base : state_base + valid_head_count,])

    @cbd.jit
    def stage_partial_o(
        self, fd_slot, h0, valid_head_count, d_half_idx, attention_acc_ub, workspace, num_heads_q):
        if valid_head_count > 0:
            base = (fd_slot * num_heads_q + h0) * _HEAD_DIM
            columns = self.buffer_storage.result_cols
            cbd.mem_copy(
                workspace[base : base + valid_head_count * _HEAD_DIM,].view(valid_head_count, _HEAD_DIM)[
                    0:valid_head_count, d_half_idx * columns : (d_half_idx + 1) * columns],
                attention_acc_ub[0:valid_head_count, 0:columns])

    def setup_fd_reduce_buffers(self):
        # FD merge storage is allocated only after the global publication
        # barrier and UB rewind, matching the former reducer's lifetime.
        self.stats = cbd.RingBuffer(
            cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((_FD_PART_CAPACITY, 128)), depth=1)
        self.landing = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((16, 512)), depth=2)
        self.acc = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((16, 512)))
        self.out = cbd.Buffer(cbd.MemLoc.UB, self.buffer_storage.dtype, cbd.make_layout((16, 512)))
        self.maximum = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((64,)))
        self.total = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((64,)))
        self.weights = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((_FD_PART_CAPACITY, 64)))
        self.lse = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((64,)))

    @cbd.jit
    def _fd_init_acc(self, heads):
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(heads, elem_bits=32)
            reg.vstore(self.maximum, 0, reg.vdups(_F32_MIN, cbd.dtypes.float32), mask)
            reg.vstore(self.total, 0, reg.vdups(0.0, cbd.dtypes.float32), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _fd_acc_max_save(self, stats, part, heads):
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(heads, elem_bits=32)
            value = reg.vload(stats, part * 128)
            reg.vstore(self.maximum, 0, reg.vmax(reg.vload(self.maximum), value, mask=mask), mask)
            reg.vstore(self.weights, part * 64, value, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _fd_acc_sum(self, stats, part, heads):
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(heads, elem_bits=32)
            maximum = reg.vload(self.weights, part * 64)
            empty = reg.veqs(maximum, _F32_MIN, mask=mask)
            weight = reg.vmul(
                reg.vexp_sub(maximum, reg.vload(self.maximum), mask=mask), reg.vload(stats, part * 128 + 64),
                mask=mask)
            weight = reg.vselect(reg.vdups(0.0, cbd.dtypes.float32), weight, cond_mask=empty)
            reg.vstore(self.total, 0, reg.vadd(reg.vload(self.total), weight, mask=mask), mask)
            reg.vstore(self.weights, part * 64, weight, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _fd_acc_full(self, landing, part, heads, first: cbd.Constexpr[bool]):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            for row in range(heads):
                denominator = reg.vload_broadcast(self.total, row)
                empty = reg.veqs(denominator, 0.0, mask=mask)
                denominator = reg.vselect(reg.vdups(1.0, cbd.dtypes.float32), denominator, cond_mask=empty)
                weight = reg.vdiv(reg.vload_broadcast(self.weights, part * 64 + row), denominator, mask=mask)
                for col in cbd.range_constexpr(8):
                    offset = row * 512 + col * 64
                    value = reg.vmul(reg.vload(landing, offset), weight, mask=mask)
                    if cbd.const_expr(not first):
                        value = reg.vadd(reg.vload(self.acc, offset), value, mask=mask)
                    reg.vstore(self.acc, offset, value, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _fd_finalize_output(self, heads, return_softmax_lse):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            for row in range(heads):
                for col in cbd.range_constexpr(8):
                    offset = row * 512 + col * 64
                    packed = reg.vcast(
                        reg.vload(self.acc, offset), self.buffer_storage.dtype, mask=mask, rounding="rn")
                    reg.vstore_pack(self.out, offset, packed, mask, pack_mode="b32_to_b16")
            if return_softmax_lse:
                rows, _ = reg.update_mask(heads, elem_bits=32)
                value = reg.vadd(reg.vlog(reg.vload(self.total), mask=rows), reg.vload(self.maximum), mask=rows)
                empty = reg.veqs(reg.vload(self.total), 0.0, mask=rows)
                inf = reg.vreinterpret(reg.vdups(_F32_POS_INF_BITS, cbd.dtypes.uint32), cbd.dtypes.float32)
                reg.vstore(self.lse, 0, reg.vselect(inf, value, cond_mask=empty), rows)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _fd_seed_pairwise(self, landing, stats, heads):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            rows, _ = reg.update_mask(heads, elem_bits=32)
            reg.vstore(self.maximum, 0, reg.vload(stats, 0), rows)
            reg.vstore(self.total, 0, reg.vload(stats, 64), rows)
            for row in range(heads):
                for col in cbd.range_constexpr(8):
                    offset = row * 512 + col * 64
                    reg.vstore(self.acc, offset, reg.vload(landing, offset), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def merge_group_stats(self, maximum, total_ub, weights, stats, offset, heads):
        """Reduce the left state and the next normalized group to (LSE, 1)."""
        with cbd.vf(mode="simd"):
            rows, _ = reg.update_mask(heads, elem_bits=32)
            old_max = reg.vload(maximum)
            old_sum = reg.vload(total_ub)
            next_max = reg.vload(stats, offset)
            next_sum = reg.vload(stats, offset + 64)
            peak = reg.vmax(old_max, next_max, mask=rows)
            old_weight = reg.vmul(reg.vexp_sub(old_max, peak, mask=rows), old_sum, mask=rows)
            next_weight = reg.vmul(reg.vexp_sub(next_max, peak, mask=rows), next_sum, mask=rows)
            zero = reg.vdups(0.0, cbd.dtypes.float32)
            old_weight = reg.vselect(zero, old_weight, cond_mask=reg.veqs(old_max, _F32_MIN, mask=rows))
            next_weight = reg.vselect(zero, next_weight, cond_mask=reg.veqs(next_max, _F32_MIN, mask=rows))
            total = reg.vadd(old_weight, next_weight, mask=rows)
            empty = reg.veqs(total, 0.0, mask=rows)
            one = reg.vdups(1.0, cbd.dtypes.float32)
            denominator = reg.vselect(one, total, cond_mask=empty)
            reg.vstore(weights, 0, reg.vdiv(old_weight, denominator, mask=rows), rows)
            reg.vstore(weights, 64, reg.vdiv(next_weight, denominator, mask=rows), rows)
            merge_lse = reg.vadd(peak, reg.vlog(denominator, mask=rows), mask=rows)
            reg.vstore(maximum, 0, merge_lse, rows)
            reg.vstore(total_ub, 0, reg.vselect(zero, one, cond_mask=empty), rows)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _fd_fold_pair(self, landing, stats, part, heads):
        self.merge_group_stats(self.maximum, self.total, self.weights, stats, part * 128, heads)
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            reg.vmem_bar("vst_vld")
            for row in range(heads):
                prev_weight = reg.vload_broadcast(self.weights, row)
                curr_weight = reg.vload_broadcast(self.weights, 64 + row)
                for col in cbd.range_constexpr(8):
                    offset = row * 512 + col * 64
                    left = reg.vmul(reg.vload(self.acc, offset), prev_weight, mask=mask)
                    right = reg.vmul(reg.vload(landing, offset), curr_weight, mask=mask)
                    reg.vstore(self.acc, offset, reg.vadd(left, right, mask=mask), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def _fd_load_partial(self, workspace, slot, columns, h0, heads):
        base = (slot * columns + h0) * 512
        landing = self.landing.next_write()
        cbd.mem_copy(landing[0:heads, 0:512], workspace[base : base + heads * 512,].view(heads, 512))
        return self.landing.next_read()

    @cbd.jit
    def _fd_merge_parts(self, workspace, stats, slot0, columns, h0, heads, parts):
        self._fd_init_acc(heads)
        for part in range(parts):
            self._fd_acc_max_save(stats, part, heads)
        for part in range(parts):
            self._fd_acc_sum(stats, part, heads)
        landing = self._fd_load_partial(workspace, slot0, columns, h0, heads)
        self._fd_acc_full(landing, cbd.dtypes.int64(0), heads, True)
        for part in range(1, parts):
            landing = self._fd_load_partial(workspace, slot0 + part, columns, h0, heads)
            self._fd_acc_full(landing, part, heads, False)

    @cbd.jit
    def fd_reduce(self, workspace, output, lse, info, query, slot0, parts, head0, head_count):
        """Merge the workspace partitions assigned to this block after all partial results are visible."""
        stats_heads = scalar_select(info.num_heads_q > 64, 128, 64)
        stats_stride = 2 * stats_heads
        slots = 2 * cbd.dtypes.int64(info.cube_core_count)
        if cbd.const_expr(self.batch_consistency):
            slots = _BATCH_CROSS_SLOTS * logical_core_count(info)
        stats_base = slots * info.num_heads_q * _HEAD_DIM + slot0 * stats_stride
        # Arbitrary metadata head starts land at UB offset zero, preserving DMA alignment.
        for offset in range(0, head_count, 16):
            heads = min(cbd.dtypes.int64(16), head_count - offset)
            h0 = head0 + offset
            target = self.stats.next_write()
            source = workspace[stats_base : stats_base + parts * stats_stride,].view(parts, stats_stride)
            cbd.mem_copy(target[0:parts, 0:heads], source[0:parts, h0 : h0 + heads])
            cbd.mem_copy(
                target[0:parts, 64 : 64 + heads], source[0:parts, stats_heads + h0 : stats_heads + h0 + heads])
            stats = self.stats.next_read()
            if cbd.const_expr(self.batch_consistency):
                if parts > 2:
                    landing = self._fd_load_partial(workspace, slot0, info.num_heads_q, h0, heads)
                    self._fd_seed_pairwise(landing, stats, heads)
                    for part in range(1, parts):
                        landing = self._fd_load_partial(workspace, slot0 + part, info.num_heads_q, h0, heads)
                        self._fd_fold_pair(landing, stats, part, heads)
                else:
                    self._fd_merge_parts(workspace, stats, slot0, info.num_heads_q, h0, heads, parts)
            else:
                self._fd_merge_parts(workspace, stats, slot0, info.num_heads_q, h0, heads, parts)
            self._fd_finalize_output(heads, info.return_softmax_lse)
            base = (query * info.num_heads_q + h0) * 512
            cbd.mem_copy(output[base : base + heads * 512,].view(heads, 512), self.out[0:heads, 0:512])
            if info.return_softmax_lse:
                base = query * info.num_heads_q + h0
                cbd.mem_copy(lse[base : base + heads,], self.lse[0:heads,])


class HighPerfSmlaMatmul:
    """Consume L1 tiles in QK then PV order and publish partial results to Vector."""

    def __init__(self, buffer_storage, cube_loads_kv):
        self.cube_loads_kv = cube_loads_kv
        (self.buffer_storage, self.query_head_tile_size) = (buffer_storage, buffer_storage.query_head_tile_size)

    @cbd.jit
    def copy_q_gm_to_l1(
        self, q, query_row_idx, active_query_idx, num_heads_q, head_start, head_count, load_d_tail):
        query_heads = q[query_row_idx * num_heads_q * _HEAD_DIM :,].view(num_heads_q, _HEAD_DIM)
        if cbd.const_expr(self.buffer_storage.contiguous_dense):
            tile = self.buffer_storage.dense_query_l1_ring.next_write()
            cbd.mem_copy(
                tile[0:head_count, None], query_heads[head_start : head_start + head_count, None],
                options=cbd.copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL))
            return tile
        d_column_start = 0
        d_column_count = _Q_WIDE_COLS
        if cbd.const_expr(load_d_tail):
            front = self.buffer_storage.query_front_l1_tail
            back = self.buffer_storage.query_back_l1_tail
            d_column_start = _Q_WIDE_COLS
            d_column_count = _BASE_TILE_SIZE
        else:
            # Advance both groups once per query; return the bound pair so that
            # next-query prefetch cannot change the current query's slot.
            front = self.buffer_storage.query_front_l1_ring.next_write()
            back = self.buffer_storage.query_back_l1_ring.next_write()
        front_heads = min(head_count, 32)
        back_heads = max(head_count - 32, 0)
        cbd.mem_copy(
            front[0:front_heads, 0:d_column_count],
            query_heads[head_start : head_start + front_heads, d_column_start : d_column_start + d_column_count],
            options=cbd.copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL))
        if back_heads > 0:
            cbd.mem_copy(
                back[0:back_heads, 0:d_column_count],
                query_heads[
                    head_start + 32 : head_start + 32 + back_heads,
                    d_column_start : d_column_start + d_column_count],
                options=cbd.copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL))
        return front, back

    @cbd.jit
    def iterate_bmm1(self, active_query_idx, kv_lower_rows_l1, kv_upper_rows_l1, query_heads_l1_wide):
        cbd.ops.cube.set_mmad_direction("m")
        # Eight D-axis slices are accumulated into one QK score tile.
        for d_tile in cbd.range_constexpr(_D_F32_TILES):
            l0_a = self.buffer_storage.l0a_ring.next_write()
            if cbd.const_expr(d_tile < _WIDE_F32_TILES):
                front, back = query_heads_l1_wide
                q_column_tile = d_tile
            else:
                front = self.buffer_storage.query_front_l1_tail
                back = self.buffer_storage.query_back_l1_tail
                q_column_tile = d_tile - _WIDE_F32_TILES
            front_heads = self.buffer_storage.q_front_heads
            back_heads = self.buffer_storage.q_back_heads
            cbd.mem_copy(
                get_q_l0a_rows(l0_a, front_heads, 0),
                get_nz_column_tile(front, 32, q_column_tile)[0:front_heads, 0:64])
            if cbd.const_expr(back_heads > 0):
                cbd.mem_copy(
                    get_q_l0a_rows(l0_a, back_heads, 32),
                    get_nz_column_tile(back, 32, q_column_tile)[0:back_heads, 0:64])
            l0_b = self.buffer_storage.l0b_ring.next_write()
            cbd.mem_copy(
                get_bmm1_operand_half(l0_b, _BASE_TILE_SIZE, 0),
                get_nz_column_tile(kv_lower_rows_l1, _BASE_TILE_SIZE, d_tile))
            cbd.mem_copy(
                get_bmm1_operand_half(l0_b, _BASE_TILE_SIZE, 1),
                get_nz_column_tile(kv_upper_rows_l1, _BASE_TILE_SIZE, d_tile))
            cbd.matmul(
                self.buffer_storage.bmm1_res_l0c, view_nz(l0_a, self.query_head_tile_size, _FP32_VECTOR_LENGTH),
                view_nz(l0_b, _BASE_TILE_SIZE, _FP32_VECTOR_LENGTH), init=d_tile == 0,
                unit_flag=_MMAD_FINAL_UNIT_FLAG if d_tile == _D_F32_TILES - 1 else 2)

    @cbd.jit
    def copy_bmm1_res_l0c_to_ub(self, bmm1_res_ub):
        bmm1_res_l0c_view = self.buffer_storage.bmm1_res_l0c
        cbd.mem_copy(bmm1_res_ub, bmm1_res_l0c_view, options=cbd.copy_options(unit_flag=_MMAD_FINAL_UNIT_FLAG))

    @cbd.jit
    def iterate_bmm2(
        self, kv_tile_idx, kv_lower_rows_l1, kv_upper_rows_l1, bmm2_a_l1, attention_acc_lower_d_ub,
        bmm2_res_lower_d_ub, attention_acc_upper_d_ub, bmm2_res_upper_d_ub):
        cbd.ops.cube.set_mmad_direction("n")
        l0_a = self.buffer_storage.l0a_ring.next_write()
        for d_tile in cbd.range_constexpr(_D_F32_TILES):
            l0_b = self.buffer_storage.l0b_ring.next_write()
            cbd.mem_copy(
                get_bmm2_operand_half(l0_b, 0),
                get_nz_column_tile(kv_lower_rows_l1, _KV_ROWS_PER_HALF, d_tile).permute(1, 0))
            cbd.mem_copy(
                get_bmm2_operand_half(l0_b, 1),
                get_nz_column_tile(kv_upper_rows_l1, _KV_ROWS_PER_HALF, d_tile).permute(1, 0))
            if cbd.const_expr(d_tile == 0):
                cbd.mem_copy(
                    view_nz(l0_a, self.query_head_tile_size, _BASE_TILE_SIZE),
                    view_nz(bmm2_a_l1, self.query_head_tile_size, _BASE_TILE_SIZE))
            pv_partial_l0c = self.buffer_storage.bmm2_res_l0c_ring.next_write()
            cbd.matmul(
                pv_partial_l0c, view_nz(l0_a, self.query_head_tile_size, _BASE_TILE_SIZE),
                view_nz(l0_b, _FP32_VECTOR_LENGTH, _BASE_TILE_SIZE), init=True, unit_flag=3)
            if cbd.const_expr(d_tile >= _D_F32_TILES // 2):
                acc_target, pv_target = (attention_acc_upper_d_ub, bmm2_res_upper_d_ub)
            else:
                acc_target, pv_target = (attention_acc_lower_d_ub, bmm2_res_lower_d_ub)
            if kv_tile_idx == 0:
                target = cbd.tile_slice(
                    acc_target, (self.query_head_tile_size, _FP32_VECTOR_LENGTH), (0, d_tile % _L0B_SLOTS))
                cbd.mem_copy(target, pv_partial_l0c, options=cbd.copy_options(unit_flag=3))
            else:
                target = cbd.tile_slice(
                    pv_target, (self.query_head_tile_size, _FP32_VECTOR_LENGTH), (0, d_tile % _L0B_SLOTS))
                cbd.mem_copy(target, pv_partial_l0c, options=cbd.copy_options(unit_flag=3))

    @cbd.jit
    def iterate_bmm2_dense(self, kv_tile_idx, aligned_rows, kv_l1, p_l1, acc_ub, pv_ub):
        cbd.ops.cube.set_mmad_direction("n")
        columns = self.buffer_storage.matmul_d_slice
        l0_a = self.buffer_storage.l0a_ring.next_write()
        cbd.mem_copy(
            view_nz(l0_a, self.query_head_tile_size, aligned_rows),
            view_nz(p_l1, self.query_head_tile_size, aligned_rows))
        result = self.buffer_storage.bmm2_res_l0c_ring.next_write()
        for d_tile in cbd.range_constexpr((_HEAD_DIM + columns - 1) // columns):
            column_start = d_tile * columns
            width = min(columns, _HEAD_DIM - column_start)
            l0_b = self.buffer_storage.l0b_ring.next_write()
            cbd.mem_copy(
                view_nz(l0_b, width, aligned_rows),
                view_nz(kv_l1, self.buffer_storage.kv_tile_rows, _HEAD_DIM)[
                    0:aligned_rows, column_start : column_start + width].permute(1, 0))
            cbd.matmul(
                cbd.from_tensor(
                    result, layout=cbd.make_layout((self.query_head_tile_size, width)),
                    offset=column_start * self.query_head_tile_size * _F32_BYTES, data_format="nz"),
                view_nz(l0_a, self.query_head_tile_size, aligned_rows), view_nz(l0_b, width, aligned_rows),
                init=True, unit_flag=0)
        # Write all output columns once. The first tile lands in the accumulator.
        if kv_tile_idx == 0:
            cbd.mem_copy(acc_ub, result)
        else:
            cbd.mem_copy(pv_ub, result)

    @cbd.jit
    def iterate_bmm2_tail(
        self, kv_tile_idx, aligned_rows, kv_lower_rows_l1, kv_upper_rows_l1, bmm2_a_l1,
        attention_acc_lower_d_ub, bmm2_res_lower_d_ub, attention_acc_upper_d_ub, bmm2_res_upper_d_ub):
        cbd.ops.cube.set_mmad_direction("n")
        lower = scalar_select(aligned_rows < 64, aligned_rows, 64)
        upper = scalar_select(aligned_rows > 64, aligned_rows - 64, 0)
        copy_upper = upper > 0
        if cbd.const_expr(not self.cube_loads_kv):
            copy_upper = True
        l0_a = self.buffer_storage.l0a_ring.next_write()
        columns = self.buffer_storage.matmul_d_slice
        if cbd.const_expr(self.buffer_storage.full_pv_result):
            full_result = self.buffer_storage.bmm2_res_l0c_ring.next_write()
        for d_tile in cbd.range_constexpr(_HEAD_DIM // columns):
            l0_b = self.buffer_storage.l0b_ring.next_write()
            if cbd.const_expr(self.buffer_storage.contiguous_dense):
                cbd.mem_copy(
                    view_nz(l0_b, columns, aligned_rows),
                    get_nz_column_tile(kv_lower_rows_l1, self.buffer_storage.kv_tile_rows, d_tile, columns)[
                        0:aligned_rows, 0:columns].permute(1, 0))
            else:
                cbd.mem_copy(
                    view_nz(l0_b, columns, lower),
                    get_nz_column_tile(kv_lower_rows_l1, 64, d_tile, columns)[0:lower, 0:columns].permute(1, 0))
                if copy_upper:
                    # Preserve one upper-ring transaction; a dummy K group is never
                    # consumed by MMAD when aligned_rows <= 64.
                    upper_copy_rows = scalar_select(upper > 0, upper, 16)
                    cbd.mem_copy(
                        cbd.from_tensor(
                            l0_b, layout=cbd.make_layout((columns, upper_copy_rows)),
                            offset=columns * _KV_ROWS_PER_HALF * _F16_BYTES, data_format="nz"),
                        get_nz_column_tile(kv_upper_rows_l1, 64, d_tile, columns)[
                            0:upper_copy_rows, 0:columns].permute(1, 0))
            if cbd.const_expr(d_tile == 0):
                cbd.mem_copy(
                    view_nz(l0_a, self.query_head_tile_size, aligned_rows),
                    view_nz(bmm2_a_l1, self.query_head_tile_size, aligned_rows))
            if cbd.const_expr(self.buffer_storage.full_pv_result):
                output_tile = cbd.from_tensor(
                    full_result, layout=cbd.make_layout((self.query_head_tile_size, columns)),
                    offset=d_tile * columns * self.query_head_tile_size * _F32_BYTES, data_format="nz")
                cbd.matmul(
                    output_tile, view_nz(l0_a, self.query_head_tile_size, aligned_rows),
                    view_nz(l0_b, columns, aligned_rows), init=True, unit_flag=0)
            else:
                pv_partial_l0c = self.buffer_storage.bmm2_res_l0c_ring.next_write()
                pv_partial_l0c = cbd.matmul(
                    pv_partial_l0c, view_nz(l0_a, self.query_head_tile_size, aligned_rows),
                    view_nz(l0_b, columns, aligned_rows), init=True, unit_flag=3)
                if cbd.const_expr(d_tile >= _RESULT_HALF_COLS // columns):
                    acc_target, pv_target = (attention_acc_upper_d_ub, bmm2_res_upper_d_ub)
                else:
                    acc_target, pv_target = (attention_acc_lower_d_ub, bmm2_res_lower_d_ub)
                if kv_tile_idx == 0:
                    target = cbd.tile_slice(
                        acc_target, (self.query_head_tile_size, columns),
                        (0, d_tile % (_RESULT_HALF_COLS // columns)))
                    cbd.mem_copy(target, pv_partial_l0c, options=cbd.copy_options(unit_flag=3))
                else:
                    target = cbd.tile_slice(
                        pv_target, (self.query_head_tile_size, columns),
                        (0, d_tile % (_RESULT_HALF_COLS // columns)))
                    cbd.mem_copy(target, pv_partial_l0c, options=cbd.copy_options(unit_flag=3))
        if cbd.const_expr(self.buffer_storage.full_pv_result):
            if kv_tile_idx == 0:
                cbd.mem_copy(attention_acc_lower_d_ub, full_result)
            else:
                cbd.mem_copy(bmm2_res_lower_d_ub, full_result)

    @cbd.jit
    def iterate_bmm1_tail(
        self, active_query_idx, kv_lower_rows_l1, kv_upper_rows_l1, query_heads_l1_wide, aligned_rows, valid_rows):
        cbd.ops.cube.set_mmad_direction("m")
        lower = scalar_select(aligned_rows < 64, aligned_rows, 64)
        upper = scalar_select(aligned_rows > 64, aligned_rows - 64, 0)
        copy_upper = upper > 0
        if cbd.const_expr(not self.cube_loads_kv):
            copy_upper = True
        score = view_nz(self.buffer_storage.bmm1_res_l0c, self.query_head_tile_size, valid_rows)
        columns = self.buffer_storage.matmul_d_slice
        d_tiles = (_HEAD_DIM + columns - 1) // columns
        wide_tiles = _Q_WIDE_COLS // columns
        for d_tile in cbd.range_constexpr(d_tiles):
            column_start = d_tile * columns
            width = min(columns, _HEAD_DIM - column_start)
            l0_a = self.buffer_storage.l0a_ring.next_write()
            if cbd.const_expr(self.buffer_storage.contiguous_dense):
                cbd.mem_copy(
                    view_nz(l0_a, self.query_head_tile_size, width),
                    view_nz(query_heads_l1_wide, self.query_head_tile_size, _HEAD_DIM)[
                        None, column_start : column_start + width])
            else:
                if cbd.const_expr(d_tile < wide_tiles):
                    front, back = query_heads_l1_wide
                    q_column_tile = d_tile
                else:
                    front = self.buffer_storage.query_front_l1_tail
                    back = self.buffer_storage.query_back_l1_tail
                    q_column_tile = d_tile - wide_tiles
                front_heads = self.buffer_storage.q_front_heads
                back_heads = self.buffer_storage.q_back_heads
                cbd.mem_copy(
                    get_q_l0a_rows(l0_a, front_heads, 0, columns),
                    get_nz_column_tile(front, 32, q_column_tile, columns)[0:front_heads, 0:columns])
                if cbd.const_expr(back_heads > 0):
                    cbd.mem_copy(
                        get_q_l0a_rows(l0_a, back_heads, 32, columns),
                        get_nz_column_tile(back, 32, q_column_tile, columns)[0:back_heads, 0:columns])
            l0_b = self.buffer_storage.l0b_ring.next_write()
            if cbd.const_expr(self.buffer_storage.contiguous_dense):
                cbd.mem_copy(
                    get_bmm1_tail_operand(l0_b, aligned_rows, aligned_rows, 0, width),
                    view_nz(kv_lower_rows_l1, self.buffer_storage.kv_tile_rows, _HEAD_DIM)[
                        0:aligned_rows, column_start : column_start + width])
            else:
                cbd.mem_copy(
                    get_bmm1_tail_operand(l0_b, lower, aligned_rows, 0, columns),
                    get_nz_column_tile(kv_lower_rows_l1, 64, d_tile, columns)[0:lower, 0:columns])
                if copy_upper:
                    # The Vector publishes both slots for every tile. Consume the upper ring even
                    # when R <= 64; its 16-row dummy load lands beyond the live L0B extent.
                    upper_copy_rows = scalar_select(upper > 0, upper, 16)
                    upper_row_start = scalar_select(upper > 0, 64, aligned_rows * (columns // _NZ_ROW))
                    cbd.mem_copy(
                        get_bmm1_tail_operand(l0_b, upper_copy_rows, aligned_rows, upper_row_start, columns),
                        get_nz_column_tile(kv_upper_rows_l1, 64, d_tile, columns)[0:upper_copy_rows, 0:columns])
            score = cbd.matmul(
                score, view_nz(l0_a, self.query_head_tile_size, width), view_nz(l0_b, valid_rows, width),
                init=d_tile == 0, unit_flag=_MMAD_FINAL_UNIT_FLAG if d_tile == d_tiles - 1 else 2)

        return score


@cbd.datastruct
class HighPerfSmlaConstInfo:
    """Runtime dimensions, masks and workspace strides shared by the two core types."""

    # Runtime scalar parameters passed to the kernel.
    query_row_count: cbd.dtypes.int32
    ori_kv_capacity: cbd.dtypes.int32
    cmp_kv_capacity: cbd.dtypes.int32
    cmp_sparse_index_width: cbd.dtypes.int32
    has_cmp_topk_length: cbd.dtypes.int32
    num_heads_q: cbd.dtypes.int32
    whole_queries: cbd.dtypes.int32
    serial_group: cbd.dtypes.int32
    has_sink: cbd.dtypes.int32
    return_softmax_lse: cbd.dtypes.int32
    ori_sparse_index_width: cbd.dtypes.int32
    ori_win_left: cbd.dtypes.int32
    ori_win_right: cbd.dtypes.int32
    has_ori_topk_length: cbd.dtypes.int32
    has_seqused_ori_kv: cbd.dtypes.int32
    has_seqused_cmp_kv: cbd.dtypes.int32
    has_cmp: cbd.dtypes.int32
    batch_mode: cbd.dtypes.int32
    batch_count: cbd.dtypes.int32
    query_rows_per_batch: cbd.dtypes.int32
    cube_core_count: cbd.dtypes.int32
    has_seqused_q: cbd.dtypes.int32
    ori_mask_mode: cbd.dtypes.int32
    cmp_mask_mode: cbd.dtypes.int32
    cmp_ratio: cbd.dtypes.int32
    is_ori_dense: cbd.dtypes.int32
    kv_mode: cbd.dtypes.int32
    ori_page_size: cbd.dtypes.int32
    cmp_page_size: cbd.dtypes.int32
    ori_page_stride_rows: cbd.dtypes.int32
    cmp_page_stride_rows: cbd.dtypes.int32
    ori_page_stride_elems: cbd.dtypes.int64
    cmp_page_stride_elems: cbd.dtypes.int64
    ori_page_stride_byte_low: cbd.dtypes.uint32
    ori_page_stride_byte_high: cbd.dtypes.uint32
    cmp_page_stride_byte_low: cbd.dtypes.uint32
    cmp_page_stride_byte_high: cbd.dtypes.uint32
    ori_block_table_width: cbd.dtypes.int32
    cmp_block_table_width: cbd.dtypes.int32
    pa_group_rows: cbd.dtypes.int32
    pa_ori_window: cbd.dtypes.int32
    pa_cmp_window: cbd.dtypes.int32
    ori_page_size_reciprocal: cbd.dtypes.uint32
    cmp_page_size_reciprocal: cbd.dtypes.uint32
    ori_page_size_log2: cbd.dtypes.int32
    cmp_page_size_log2: cbd.dtypes.int32
    ori_page_size_is_power_of_two: cbd.dtypes.int32
    cmp_page_size_is_power_of_two: cbd.dtypes.int32
    softmax_scale: cbd.dtypes.float32


@cbd.jit
def _whole_query_bounds(info):
    """Return contiguous row cuts. Paired blocks share cuts, an odd trailing block owns no rows."""
    block = cbd.dtypes.int64(cbd.get_block_idx())
    owners = cbd.dtypes.int64(info.cube_core_count)
    if info.num_heads_q > _QUERY_HEAD_TILE_SIZE and owners > 1:
        block = block // 2
        owners = owners // 2
    rows = cbd.dtypes.int64(info.query_row_count)
    first = min(block, owners) * rows // owners
    stop = min(block + 1, owners) * rows // owners
    return first, stop


@cbd.jit
def get_dense_task_context(
    seqused_q_gm, cu_seqlens_q, const_info, task_idx, contiguous: cbd.Constexpr[bool] = False,
    paired_stripes: cbd.Constexpr[bool] = False, allow_head_pairs: cbd.Constexpr[bool] = False):
    """Map a dense task to a query row and its batch-relative position before applying the mask."""
    if cbd.const_expr(contiguous):
        row = (
            cbd.dtypes.int64(cbd.get_block_idx()) * const_info.query_row_count // const_info.cube_core_count
            + task_idx)
    elif cbd.const_expr(paired_stripes):
        row = cbd.dtypes.int64(cbd.get_block_idx() // 2) + task_idx * (const_info.cube_core_count // 2)
    else:
        core = cbd.dtypes.int64(cbd.get_block_idx())
        cores = cbd.dtypes.int64(const_info.cube_core_count)
        if cbd.const_expr(allow_head_pairs):
            pair = const_info.num_heads_q > _QUERY_HEAD_TILE_SIZE
            core = scalar_select(pair, core // 2, core)
            cores = scalar_select(pair, cores // 2, cores)
        row = core + task_idx * cores
    return _query_context_for_row(seqused_q_gm, cu_seqlens_q, const_info, row)


@cbd.jit
def _query_context_for_row(seqused_q_gm, cu_seqlens_q, const_info, row):
    """Resolve a physical row using the TND prefix or fixed BSND stride, including empty batches."""
    batch = cbd.dtypes.int64(0)
    begin = cbd.dtypes.int64(0)
    length = cbd.dtypes.int64(const_info.query_rows_per_batch)
    if const_info.batch_mode == _BATCH_MODE_TND:
        batch = (row * const_info.batch_count) // const_info.query_row_count
        begin = cbd.dtypes.int64(cu_seqlens_q[batch])
        end = cbd.dtypes.int64(cu_seqlens_q[batch + 1])
        if row < begin or row >= end:
            low = cbd.dtypes.int64(0)
            high = cbd.dtypes.int64(const_info.batch_count) - 1
            while low < high:
                middle = (low + high) // 2
                if cu_seqlens_q[middle + 1] <= row:
                    low = middle + 1
                else:
                    high = middle
            batch = low
            begin = cbd.dtypes.int64(cu_seqlens_q[batch])
            end = cbd.dtypes.int64(cu_seqlens_q[batch + 1])
        length = end - begin
    else:
        batch = row // length
        begin = batch * length
    if const_info.has_seqused_q != 0:
        length = cbd.dtypes.int64(seqused_q_gm[batch])
    return row, batch, row - begin, length, cbd.dtypes.int64(1)


@cbd.jit
def get_dense_task_count(
    const_info, contiguous: cbd.Constexpr[bool] = False, paired_stripes: cbd.Constexpr[bool] = False,
    allow_head_pairs: cbd.Constexpr[bool] = False):
    if cbd.const_expr(contiguous):
        block = cbd.dtypes.int64(cbd.get_block_idx())
        rows = cbd.dtypes.int64(const_info.query_row_count)
        cores = cbd.dtypes.int64(const_info.cube_core_count)
        return (block + 1) * rows // cores - block * rows // cores
    if cbd.const_expr(paired_stripes):
        pairs = cbd.dtypes.int64(const_info.cube_core_count // 2)
        left = max(cbd.dtypes.int64(0), cbd.dtypes.int64(const_info.query_row_count) - cbd.get_block_idx() // 2)
        return (left + pairs - 1) // pairs
    core = cbd.dtypes.int64(cbd.get_block_idx())
    cores = cbd.dtypes.int64(const_info.cube_core_count)
    if cbd.const_expr(allow_head_pairs):
        pair = const_info.num_heads_q > _QUERY_HEAD_TILE_SIZE
        core = scalar_select(pair, core // 2, core)
        cores = scalar_select(pair, cores // 2, cores)
    remaining = max(cbd.dtypes.int64(0), cbd.dtypes.int64(const_info.query_row_count) - core)
    return (remaining + cores - 1) // cores


@cbd.jit
def get_metadata_task_count(
    metadata_gm, cu_seqlens_q, const_info, fd_end, use_metadata: cbd.Constexpr[bool],
    packed_hca: cbd.Constexpr[bool] = False, whole_queries=0, striped_csa: cbd.Constexpr[bool] = False,
    paired_stripes: cbd.Constexpr[bool] = False, allow_head_pairs: cbd.Constexpr[bool] = False):
    if cbd.const_expr((packed_hca or striped_csa) and use_metadata):
        total = cbd.dtypes.int64(0)
        if whole_queries != 0:
            total = get_dense_task_count(const_info, not striped_csa, allow_head_pairs=striped_csa)
        else:
            total = get_fa_task_count(metadata_gm, cu_seqlens_q, const_info, fd_end)
        return total
    if cbd.const_expr(use_metadata):
        return get_fa_task_count(metadata_gm, cu_seqlens_q, const_info, fd_end)
    return get_dense_task_count(const_info, paired_stripes=paired_stripes, allow_head_pairs=allow_head_pairs)


@cbd.jit
def get_fa_task_count(metadata_gm, cu_seqlens_q, const_info, fd_end):
    base = cbd.get_block_idx() * _METADATA_STRIDE
    count = cbd.dtypes.int64(0)
    if const_info.whole_queries != 0:
        first, stop = _whole_query_bounds(const_info)
        count = stop - first
    elif cbd.dtypes.int32(metadata_gm[base]) != 0:
        first_batch = cbd.dtypes.int64(metadata_gm[base + 1])
        first_query = cbd.dtypes.int64(metadata_gm[base + 2])
        last_batch = cbd.dtypes.int64(metadata_gm[base + _METADATA_LAST_BATCH])
        last_query = cbd.dtypes.int64(metadata_gm[base + _METADATA_LAST_QUERY])
        last_query = last_query + scalar_select(fd_end > 0, 1, 0)
        # The exclusive end can be the (B, 0) sentinel.
        batch_stop = scalar_select(last_batch < const_info.batch_count, last_batch + 1, const_info.batch_count)
        for batch_idx in range(first_batch, batch_stop):
            q_length = cbd.dtypes.int64(const_info.query_rows_per_batch)
            if const_info.batch_mode == _BATCH_MODE_TND:
                q_length = cbd.dtypes.int64(cu_seqlens_q[batch_idx + 1] - cu_seqlens_q[batch_idx])
            begin = scalar_select(batch_idx == first_batch, first_query, 0)
            end = scalar_select(batch_idx == last_batch, last_query, q_length)
            count = count + scalar_select(end > begin, end - begin, 0)
    return count


@cbd.jit
def get_metadata_task_context(
    query_schedule, const_info, task_position, use_metadata: cbd.Constexpr[bool],
    packed_hca: cbd.Constexpr[bool] = False, whole_queries=0, striped_csa: cbd.Constexpr[bool] = False,
    paired_stripes: cbd.Constexpr[bool] = False, allow_head_pairs: cbd.Constexpr[bool] = False):
    """Resolve the query coordinates using the same scheduling policy on Cube and Vector."""
    metadata_gm, seqused_q_gm, cu_seqlens_q = query_schedule
    metadata_task_idx, fd_end = task_position
    if cbd.const_expr((packed_hca or striped_csa) and use_metadata):
        row = cbd.dtypes.int64(0)
        batch = cbd.dtypes.int64(0)
        query_pos = cbd.dtypes.int64(0)
        valid_q = cbd.dtypes.int64(0)
        found = cbd.dtypes.int64(0)
        if whole_queries != 0:
            row, batch, query_pos, valid_q, found = get_dense_task_context(
                seqused_q_gm, cu_seqlens_q, const_info, metadata_task_idx, not striped_csa,
                allow_head_pairs=striped_csa)
        else:
            row, batch, query_pos, valid_q, found = get_fa_task_context(
                metadata_gm, seqused_q_gm, cu_seqlens_q, const_info, metadata_task_idx, fd_end)
        return row, batch, query_pos, valid_q, found
    if cbd.const_expr(use_metadata):
        return get_fa_task_context(metadata_gm, seqused_q_gm, cu_seqlens_q, const_info, metadata_task_idx, fd_end)
    return get_dense_task_context(
        seqused_q_gm, cu_seqlens_q, const_info, metadata_task_idx, paired_stripes=paired_stripes,
        allow_head_pairs=allow_head_pairs)


@cbd.jit
def get_fa_task_context(metadata_gm, seqused_q_gm, cu_seqlens_q, const_info, metadata_task_idx, fd_end):
    """Resolve a metadata task with a checked prefix estimate and binary search."""
    base = cbd.get_block_idx() * _METADATA_STRIDE
    query_row_idx = cbd.dtypes.int64(0)
    batch_result = cbd.dtypes.int64(0)
    query_pos_result = cbd.dtypes.int64(0)
    valid_q_result = cbd.dtypes.int64(0)
    found = cbd.dtypes.int64(0)
    if const_info.whole_queries != 0:
        first, stop = _whole_query_bounds(const_info)
        if metadata_task_idx >= 0 and first + metadata_task_idx < stop:
            query_row_idx, batch_result, query_pos_result, valid_q_result, found = _query_context_for_row(
                seqused_q_gm, cu_seqlens_q, const_info, first + metadata_task_idx)
    elif cbd.dtypes.int32(metadata_gm[base]) != 0:
        first_batch = cbd.dtypes.int64(metadata_gm[base + 1])
        first_query = cbd.dtypes.int64(metadata_gm[base + 2])
        last_batch = cbd.dtypes.int64(metadata_gm[base + _METADATA_LAST_BATCH])
        last_query = cbd.dtypes.int64(metadata_gm[base + _METADATA_LAST_QUERY])
        last_query = last_query + scalar_select(fd_end > 0, 1, 0)
        if const_info.batch_mode == _BATCH_MODE_TND:
            range_start = cbd.dtypes.int64(cu_seqlens_q[first_batch]) + first_query
            range_end = cbd.dtypes.int64(cu_seqlens_q[const_info.batch_count])
            if last_batch < const_info.batch_count:
                last_base = cbd.dtypes.int64(cu_seqlens_q[last_batch])
                last_length = cbd.dtypes.int64(cu_seqlens_q[last_batch + 1]) - last_base
                range_end = last_base + scalar_select(last_query < last_length, last_query, last_length)
            candidate_row = range_start + metadata_task_idx
            if metadata_task_idx >= 0:
                if candidate_row < range_end:
                    final_batch = scalar_select(
                        last_batch < const_info.batch_count, last_batch,
                        cbd.dtypes.int64(const_info.batch_count) - 1)
                    selected_batch = first_batch
                    selected_base = cbd.dtypes.int64(cu_seqlens_q[first_batch])
                    selected_end = cbd.dtypes.int64(cu_seqlens_q[first_batch + 1])
                    if first_batch < final_batch:
                        prefix_start = cbd.dtypes.int64(cu_seqlens_q[0])
                        prefix_end = cbd.dtypes.int64(cu_seqlens_q[const_info.batch_count])
                        average_span = (prefix_end - prefix_start) // const_info.batch_count
                        average_span = scalar_select(average_span > 0, average_span, 1)
                        guess = (candidate_row - prefix_start) // average_span
                        guess = scalar_select(guess < first_batch, first_batch, guess)
                        guess = scalar_select(guess > final_batch, final_batch, guess)
                        selected_batch = guess
                        selected_base = cbd.dtypes.int64(cu_seqlens_q[guess])
                        selected_end = cbd.dtypes.int64(cu_seqlens_q[guess + 1])
                        if candidate_row < selected_base or candidate_row >= selected_end:
                            low = first_batch
                            high = final_batch
                            while low < high:
                                middle = (low + high) // 2
                                middle_end = cbd.dtypes.int64(cu_seqlens_q[middle + 1])
                                if middle_end <= candidate_row:
                                    low = middle + 1
                                else:
                                    high = middle
                            selected_batch = low
                            selected_base = cbd.dtypes.int64(cu_seqlens_q[low])
                            selected_end = cbd.dtypes.int64(cu_seqlens_q[low + 1])
                    query_row_idx = candidate_row
                    batch_result = selected_batch
                    query_pos_result = candidate_row - selected_base
                    valid_q_result = selected_end - selected_base
                    if const_info.has_seqused_q != 0:
                        valid_q_result = cbd.dtypes.int64(seqused_q_gm[selected_batch])
                    found = cbd.dtypes.int64(1)
        else:
            rows_per_batch = cbd.dtypes.int64(const_info.query_rows_per_batch)
            range_start = first_batch * rows_per_batch + first_query
            range_end = last_batch * rows_per_batch + scalar_select(
                last_query < rows_per_batch, last_query, rows_per_batch)
            candidate_row = range_start + metadata_task_idx
            if metadata_task_idx >= 0:
                if candidate_row < range_end:
                    selected_batch = candidate_row // rows_per_batch
                    query_row_idx = candidate_row
                    batch_result = selected_batch
                    query_pos_result = candidate_row - selected_batch * rows_per_batch
                    valid_q_result = rows_per_batch
                    if const_info.has_seqused_q != 0:
                        valid_q_result = cbd.dtypes.int64(seqused_q_gm[selected_batch])
                    found = cbd.dtypes.int64(1)
    return query_row_idx, batch_result, query_pos_result, valid_q_result, found


@cbd.jit
def get_batch_kv_context(cu_seqlens_ori_kv, cu_seqlens_cmp_kv, const_info, batch_idx):
    ori_kv_base_row = batch_idx * const_info.ori_kv_capacity
    cmp_kv_base_row = batch_idx * const_info.cmp_kv_capacity
    ori_kv_length = cbd.dtypes.int64(const_info.ori_kv_capacity)
    cmp_kv_length = cbd.dtypes.int64(const_info.cmp_kv_capacity)
    if const_info.kv_mode == _KV_MODE_PA:
        # PA batches share physical storage.  The page-table row selects the
        # logical batch, so no linear KV prefix is applied.
        ori_kv_base_row = cbd.dtypes.int64(0)
        cmp_kv_base_row = cbd.dtypes.int64(0)
    elif const_info.batch_mode == _BATCH_MODE_TND:
        ori_kv_base_row = cbd.dtypes.int64(cu_seqlens_ori_kv[batch_idx])
        ori_kv_length = cbd.dtypes.int64(cu_seqlens_ori_kv[batch_idx + 1]) - ori_kv_base_row
        if const_info.has_cmp != 0:
            cmp_kv_base_row = cbd.dtypes.int64(cu_seqlens_cmp_kv[batch_idx])
            cmp_kv_length = cbd.dtypes.int64(cu_seqlens_cmp_kv[batch_idx + 1]) - cmp_kv_base_row
    if const_info.has_cmp == 0:
        cmp_kv_base_row = cbd.dtypes.int64(0)
        cmp_kv_length = cbd.dtypes.int64(0)
    return ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length


@cbd.jit
def calc_sparse_query_kv_lengths(
    kv_lengths, kv_prefixes, const_info, query_position, dense_kv: cbd.Constexpr[bool] = False,
    cmp_tile_rows: cbd.Constexpr[int] = _BASE_TILE_SIZE, concatenate: cbd.Constexpr[bool] = False):
    """Compute visible ORI and CMP spans before counting tiles for the current query."""
    ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm, cmp_residual_kv_gm = kv_lengths
    cu_seqlens_ori_kv, cu_seqlens_cmp_kv = kv_prefixes
    query_row_idx, batch_idx, query_seq_idx, valid_query_count = query_position
    ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length = get_batch_kv_context(
        cu_seqlens_ori_kv, cu_seqlens_cmp_kv, const_info, batch_idx)
    ori_effective = ori_kv_length
    if const_info.has_seqused_ori_kv != 0:
        requested_ori = cbd.dtypes.int64(seqused_ori_kv_gm[batch_idx])
        ori_effective = scalar_select(
            requested_ori > 0, scalar_select(requested_ori < ori_kv_length, requested_ori, ori_kv_length), 0)
    cmp_effective = cmp_kv_length
    if const_info.has_cmp != 0 and const_info.has_seqused_cmp_kv != 0:
        requested_cmp_kv = cbd.dtypes.int64(seqused_cmp_kv_gm[batch_idx])
        cmp_effective = scalar_select(
            requested_cmp_kv > 0,
            scalar_select(requested_cmp_kv < cmp_kv_length, requested_cmp_kv, cmp_kv_length), 0)

    ori_kv_start_row = cbd.dtypes.int64(0)
    ori_end = ori_effective
    if const_info.ori_mask_mode == _MASK_CAUSAL:
        ori_end = ori_effective - valid_query_count + query_seq_idx + 1
        ori_end = scalar_select(ori_end > 0, scalar_select(ori_end < ori_effective, ori_end, ori_effective), 0)
    if const_info.ori_mask_mode == _MASK_SLIDING_WINDOW:
        if const_info.ori_win_left >= 0:
            ori_kv_start_row = ori_effective - valid_query_count + query_seq_idx - const_info.ori_win_left
            ori_kv_start_row = scalar_select(
                ori_kv_start_row > 0,
                scalar_select(ori_kv_start_row < ori_effective, ori_kv_start_row, ori_effective), 0)
        if const_info.ori_win_right >= 0:
            ori_end = ori_effective - valid_query_count + query_seq_idx + const_info.ori_win_right + 1
            ori_end = scalar_select(
                ori_end > 0, scalar_select(ori_end < ori_effective, ori_end, ori_effective), 0)
    ori_valid_kv_length = scalar_select(ori_end > ori_kv_start_row, ori_end - ori_kv_start_row, 0)
    if const_info.is_ori_dense == 0:
        ori_valid_kv_length = scalar_select(
            ori_valid_kv_length < const_info.ori_sparse_index_width, ori_valid_kv_length,
            const_info.ori_sparse_index_width)
        if const_info.has_ori_topk_length != 0:
            requested = cbd.dtypes.int64(ori_topk_length_gm[query_row_idx])
            ori_valid_kv_length = scalar_select(
                requested > 0, scalar_select(ori_valid_kv_length < requested, ori_valid_kv_length, requested), 0)

    cmp_valid_kv_length = cbd.dtypes.int64(0)
    if const_info.has_cmp != 0:
        cmp_limit = cmp_effective
        if const_info.cmp_mask_mode == _MASK_CAUSAL:
            restored = cmp_effective * const_info.cmp_ratio
            if const_info.cmp_ratio != 1:
                restored = restored + cbd.dtypes.int64(cmp_residual_kv_gm[batch_idx])
            cmp_limit = (restored - valid_query_count + query_seq_idx + 1) // const_info.cmp_ratio
            cmp_limit = scalar_select(
                cmp_limit > 0, scalar_select(cmp_limit < cmp_effective, cmp_limit, cmp_effective), 0)
        if cbd.const_expr(dense_kv):
            cmp_valid_kv_length = cmp_limit
        else:
            cmp_valid_kv_length = scalar_select(
                cmp_limit < const_info.cmp_sparse_index_width, cmp_limit, const_info.cmp_sparse_index_width)
            if const_info.has_cmp_topk_length != 0:
                requested_cmp = cbd.dtypes.int64(cmp_topk_length_gm[query_row_idx])
                cmp_valid_kv_length = scalar_select(
                    requested_cmp > 0,
                    scalar_select(cmp_valid_kv_length < requested_cmp, cmp_valid_kv_length, requested_cmp), 0)
    ori_tiles = (ori_valid_kv_length + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE
    tiles = ori_tiles + (cmp_valid_kv_length + cmp_tile_rows - 1) // cmp_tile_rows
    if cbd.const_expr(concatenate):
        tiles = (ori_valid_kv_length + cmp_valid_kv_length + cmp_tile_rows - 1) // cmp_tile_rows
    return _QueryKvSpan(
        ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length, ori_kv_start_row, ori_valid_kv_length,
        cmp_valid_kv_length, ori_tiles, tiles)


@cbd.jit
def can_pack_short_cmp(merge_short_cmp, ori_length, cmp_length, capacity):
    return merge_short_cmp != 0 and ori_length == _BASE_TILE_SIZE and cmp_length > 0 and cmp_length <= capacity


@cbd.jit
def get_next_nonempty_metadata_task(
    kv_lengths, query_schedule, kv_prefixes, const_info, task_range, schedule_mode, query_packing, tile_options):
    """Advance past empty queries and return the next tile range clipped to this block."""
    ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm, cmp_residual_kv_gm = kv_lengths
    metadata_gm, seqused_q_gm, cu_seqlens_q = query_schedule
    cu_seqlens_ori_kv, cu_seqlens_cmp_kv = kv_prefixes
    metadata_task_idx, metadata_task_count, fd_start, fd_end = task_range
    dense_kv, use_metadata, packed_hca = schedule_mode
    merge_short_cmp, whole_queries = query_packing
    striped_csa, paired_stripes, hca_cmp_rows, cmp_tile_rows, allow_head_pairs = tile_options
    query_row_idx = cbd.dtypes.int64(0)
    batch_idx = cbd.dtypes.int64(0)
    ori_kv_base_row = cbd.dtypes.int64(0)
    cmp_kv_base_row = cbd.dtypes.int64(0)
    ori_kv_length = cbd.dtypes.int64(0)
    cmp_kv_length = cbd.dtypes.int64(0)
    ori_kv_start_row = cbd.dtypes.int64(0)
    ori_valid_kv_length = cbd.dtypes.int64(0)
    cmp_valid_kv_length = cbd.dtypes.int64(0)
    ori_tile_count = cbd.dtypes.int64(0)
    kv_tile_count = cbd.dtypes.int64(0)
    found = cbd.dtypes.int64(0)
    scan = scalar_select(metadata_task_idx < metadata_task_count, 1, 0)
    while scan != 0:
        query_row_idx, batch_idx, query_seq_idx, valid_query_count, context_found = get_metadata_task_context(
            _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q), const_info,
            _TaskPosition(metadata_task_idx, fd_end), use_metadata, packed_hca, whole_queries, striped_csa,
            paired_stripes, allow_head_pairs)
        if context_found != 0 and query_seq_idx < valid_query_count:
            (
                ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length, ori_kv_start_row,
                ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count, kv_tile_count) = calc_sparse_query_kv_lengths(
                _KvLengths(
                    ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                    cmp_residual_kv_gm),
                _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), const_info,
                _QueryPosition(query_row_idx, batch_idx, query_seq_idx, valid_query_count), dense_kv,
                cmp_tile_rows, packed_hca and hca_cmp_rows == 0)
        if cbd.const_expr(packed_hca):
            if can_pack_short_cmp(merge_short_cmp, ori_valid_kv_length, cmp_valid_kv_length, hca_cmp_rows):
                starts_inside_query = metadata_task_idx == 0 and fd_start > 0
                ends_inside_query = metadata_task_idx + 1 == metadata_task_count and fd_end > 0
                if not starts_inside_query and not ends_inside_query:
                    kv_tile_count = cbd.dtypes.int64(1)
        segment_begin = scalar_select(metadata_task_idx == 0, fd_start, 0)
        segment_end = kv_tile_count
        if metadata_task_idx + 1 == metadata_task_count and fd_end > 0:
            segment_end = min(segment_end, fd_end)
        kv_tile_count = max(cbd.dtypes.int64(0), segment_end - segment_begin)
        found = scalar_select(kv_tile_count > 0, 1, 0)
        if found == 0:
            metadata_task_idx = metadata_task_idx + 1
        scan = scalar_select(metadata_task_idx < metadata_task_count, scalar_select(found == 0, 1, 0), 0)
    return _MetadataTask(
        metadata_task_idx, query_row_idx, batch_idx, ori_kv_base_row, cmp_kv_base_row, ori_kv_length,
        cmp_kv_length, ori_kv_start_row, ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count,
        kv_tile_count, found)


@cbd.jit
def logical_core_count(info):
    return scalar_select(info.num_heads_q > _QUERY_HEAD_TILE_SIZE, max(1, info.cube_core_count // 2),
                         info.cube_core_count)


@cbd.jit
def reduction_group_tiles(ori, cmp):
    return max(1, (ori + cmp + 4095) // 4096)


@cbd.jit
def group_boundary_to_tile(group, ori, cmp):
    # The last ORI group can be short. CMP restarts at the next tile, without padding.
    width = reduction_group_tiles(ori, cmp)
    ori_tiles = (ori + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE
    cmp_tiles = (cmp + _BASE_TILE_SIZE - 1) // _BASE_TILE_SIZE
    ori_groups = (ori_tiles + width - 1) // width
    return min(group * width, ori_tiles) + min(max(0, group - ori_groups) * width, cmp_tiles)


@cbd.kernel
class SparseN64Kernel:
    # Coordinates Cube and Vector stages.

    """Schedule up to 64 heads per block. Paired blocks share query bounds but own disjoint heads."""

    def __init__(
        self, query_head_tile_size, dtype, batch_mode, kv_mode, is_ori_dense, pa_scalar=False,
        pa_offset_narrow=None, dense_kv=False, cube_loads_pa=False, use_metadata=True, batch_consistency=False,
        split_g_pa=False, single_tile_swa=False, paired_stripes=False, wider_hca=False, long_hca=False,
        local_pa_cmp=False):
        self.local_pa_cmp = local_pa_cmp
        self.use_fd = use_metadata and not single_tile_swa
        self.batch_consistency = batch_consistency
        self.single_tile_swa = single_tile_swa
        self.split_g_pa = split_g_pa
        self.paired_stripes = paired_stripes
        self.query_head_tile_size = query_head_tile_size
        self.dtype = dtype
        self.batch_mode = batch_mode
        self.kv_mode = kv_mode
        self.is_ori_dense = is_ori_dense
        self.pa_scalar = pa_scalar
        self.pa_offset_narrow = pa_offset_narrow
        self.dense_kv = dense_kv
        self.use_metadata = use_metadata
        self.cube_loads_pa = cube_loads_pa
        self.cube_loads_kv = dense_kv and (kv_mode == _KV_MODE_LINEAR or cube_loads_pa)
        self.cube_loads_ori = is_ori_dense and not dense_kv
        self.contiguous_dense = dense_kv and kv_mode == _KV_MODE_LINEAR
        self.long_hca = long_hca
        self.packed_hca = (
            self.contiguous_dense and (batch_mode == _BATCH_MODE_TND or long_hca) and dtype == cbd.dtypes.bfloat16)
        self.wider_hca = wider_hca
        self.hca_cmp_rows = (
            0 if long_hca or single_tile_swa else _HCA_WIDE_CMP_ROWS if wider_hca else _HCA_SHORT_CMP_ROWS)
        self.cmp_tile_rows = _BASE_TILE_SIZE
        self.fast_csa = (
            self.cube_loads_ori
            and kv_mode == _KV_MODE_LINEAR
            and batch_mode == _BATCH_MODE_TND
            and dtype == cbd.dtypes.bfloat16)
        # Keep the paged gather and split-D PV protocol. Only the task
        # partition is shared with linear CSA for a sufficiently deep queue.
        self.stripe_queries = self.fast_csa or self.local_pa_cmp
        # Two CMP slots are sufficient when Softmax has already consumed the
        # earlier CMP tile before Vec0 reaches the slot for its next write.
        self.vec0_delay = _VEC0_PIPELINE_DELAY + int(self.cube_loads_ori)

    def __call__(
        self, q: cbd.Tensor, ori_kv_gm: cbd.Tensor, cmp_kv_gm: cbd.Tensor, ori_sparse_indices_gm: cbd.Tensor,
        cmp_sparse_indices_gm: cbd.Tensor, ori_block_table_gm: cbd.Tensor, cmp_block_table_gm: cbd.Tensor,
        ori_kv_byte_offsets_gm: cbd.Tensor, cmp_kv_byte_offsets_gm: cbd.Tensor, ori_topk_length_gm: cbd.Tensor,
        cmp_topk_length_gm: cbd.Tensor, seqused_ori_kv_gm: cbd.Tensor, seqused_cmp_kv_gm: cbd.Tensor,
        cmp_residual_kv_gm: cbd.Tensor, metadata_gm: cbd.Tensor, seqused_q_gm: cbd.Tensor,
        cu_seqlens_q: cbd.Tensor, cu_seqlens_ori_kv: cbd.Tensor, cu_seqlens_cmp_kv: cbd.Tensor,
        sinks_gm: cbd.Tensor, attention_out_gm: cbd.Tensor, softmax_lse_gm: cbd.Tensor,
        const_info: HighPerfSmlaConstInfo, fd_workspace_gm: cbd.Tensor):
        """Select the head group, run the Cube or Vector pipeline, then synchronize for any FD reduction."""
        heads = cbd.dtypes.int64(const_info.num_heads_q)
        split_g = heads > _QUERY_HEAD_TILE_SIZE
        second_head_group = split_g and (cbd.get_block_idx() % 2 == 1 or const_info.serial_group != 0)
        midpoint = (heads + 1) // 2
        self.head_start = scalar_select(second_head_group, midpoint, cbd.dtypes.int64(0))
        first_group_count = scalar_select(split_g, midpoint, heads)
        self.head_count = scalar_select(second_head_group, heads - midpoint, first_group_count)
        self.merge_short_cmp = cbd.dtypes.int32(0)
        self.whole_hca_queries = cbd.dtypes.int32(0)
        if cbd.const_expr(self.stripe_queries and not self.batch_consistency):
            eligible = cbd.dtypes.int32(1)
            if cbd.const_expr(self.local_pa_cmp):
                pairs = max(cbd.dtypes.int32(1), const_info.cube_core_count // 2)
                eligible = cbd.dtypes.int32(
                    (
                        const_info.query_row_count >= 4 * const_info.cube_core_count
                        or (
                            split_g
                            and const_info.query_row_count >= const_info.cube_core_count
                            and const_info.query_row_count % pairs == 0))
                    and const_info.has_cmp_topk_length == 0
                    and const_info.cmp_sparse_index_width <= 4 * _BASE_TILE_SIZE)
            # Striped head pairs need two physical blocks. Serial groups use the whole-row cuts.
            if split_g and const_info.cube_core_count % 2 != 0:
                eligible = cbd.dtypes.int32(0)
            self.whole_hca_queries = cbd.dtypes.int32(
                eligible != 0
                and const_info.has_cmp != 0
                and const_info.num_heads_q >= _QUERY_HEAD_TILE_SIZE
                and const_info.query_row_count >= const_info.cube_core_count
                and const_info.ori_mask_mode == _MASK_SLIDING_WINDOW
                and const_info.cmp_mask_mode == _MASK_CAUSAL
                and const_info.ori_win_right == 0
                and const_info.ori_win_left >= 0
                and const_info.ori_win_left < _BASE_TILE_SIZE)
        if cbd.const_expr(self.packed_hca and not self.batch_consistency):
            self.merge_short_cmp = cbd.dtypes.int32(const_info.cmp_ratio == 128)
            # Keep complete queries together in contiguous stripes so each
            # Cube can reuse overlapping ORI windows in its two L1 slots.
            self.whole_hca_queries = cbd.dtypes.int32(
                self.merge_short_cmp != 0
                and const_info.num_heads_q == _QUERY_HEAD_TILE_SIZE
                and const_info.has_cmp != 0
                and const_info.ori_mask_mode == 4
                and const_info.cmp_mask_mode == 3
                and const_info.ori_win_right == 0
                and const_info.ori_win_left >= 0
                and const_info.ori_win_left < _BASE_TILE_SIZE
                and const_info.cmp_kv_capacity <= const_info.batch_count * self.hca_cmp_rows)
        self.fd_start = cbd.dtypes.int64(0)
        self.fd_end = cbd.dtypes.int64(0)
        self.fd_first_row = cbd.dtypes.int64(-1)
        self.fd_last_row = cbd.dtypes.int64(-1)
        self.fd_first_slot = cbd.dtypes.int64(0)
        self.fd_query_rows = cbd.dtypes.int64(const_info.query_row_count)
        if cbd.const_expr(self.split_g_pa):
            self.pa_address_base = cbd.dtypes.int64(cbd.get_block_idx() % 2) * (
                self.fd_query_rows + 2 * cbd.dtypes.int64(const_info.cube_core_count))
        if cbd.const_expr(self.use_fd):
            start, end, slot = cbd.dtypes.int64(0), cbd.dtypes.int64(0), cbd.dtypes.int64(0)
            first_row, last_row = cbd.dtypes.int64(-1), cbd.dtypes.int64(-1)
            if const_info.whole_queries == 0 and self.whole_hca_queries == 0:
                if cbd.dtypes.int32(metadata_gm[cbd.get_block_idx() * _METADATA_STRIDE]) != 0:
                    start, end, slot, first_row, last_row = self.load_fa_range(metadata_gm, cu_seqlens_q, const_info)
                    if cbd.const_expr(not self.batch_consistency):
                        # Ordinary FA publishes at most one partial for each boundary.
                        extra = end > 0 and (start == 0 or first_row != last_row)
                        required = scalar_select(start > 0, 1, 0) + scalar_select(extra, 1, 0)
                        if slot < 0 or slot + required > 2 * const_info.cube_core_count:
                            slot = cbd.dtypes.int64(-2)
            if cbd.const_expr(self.batch_consistency):
                if start > 0 or end > 0:
                    lengths = _KvLengths(
                        ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                        cmp_residual_kv_gm)
                    prefixes = _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv)
                    if start > 0:
                        start = self.group_cut(start, first_row, seqused_q_gm, cu_seqlens_q, const_info,
                                               lengths, prefixes)
                    if end > 0:
                        end = self.group_cut(end, last_row, seqused_q_gm, cu_seqlens_q, const_info,
                                             lengths, prefixes)
            self.fd_start = start
            self.fd_end = end
            self.fd_first_slot = slot
            self.fd_first_row = first_row
            self.fd_last_row = last_row
        self.fd_workspace = fd_workspace_gm
        if cbd.const_expr(self.kv_mode == _KV_MODE_PA and not self.pa_scalar and not self.local_pa_cmp):
            self.init_pa_offset_buffers(const_info)
            if cbd.is_aic():
                cbd.cube_sync_intra_wait(cbd.PIPE.MTE1, _PA_SYNC_ID)
                cbd.cube_sync_intra_arrive(cbd.PIPE.MTE1, _PA_READY_SYNC_ID)
            else:
                self.calc_pa_offsets(
                    _PageStreams(
                        ori_sparse_indices_gm, cmp_sparse_indices_gm, ori_kv_byte_offsets_gm,
                        cmp_kv_byte_offsets_gm, ori_block_table_gm, cmp_block_table_gm),
                    _KvLengths(
                        ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                        cmp_residual_kv_gm),
                    _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q),
                    _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), const_info)
            # The AIV store and the AIC relay are complete here. Reclaim the
            # allocator-owned PA arena before declaring main-pipeline storage.
            cbd.onchip_rewind(reset_sync_id=False)
        self.init_main_pipeline_buffers()
        if cbd.is_aic():
            self.process_cube(
                q, _CubeSources(ori_kv_gm, cmp_kv_gm, ori_block_table_gm, cmp_block_table_gm),
                _KvLengths(
                    ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                    cmp_residual_kv_gm),
                _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q),
                _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), const_info)
        else:
            self.process_vector(
                _KvStreams(
                    ori_kv_gm, cmp_kv_gm, ori_sparse_indices_gm, cmp_sparse_indices_gm, ori_block_table_gm,
                    cmp_block_table_gm, ori_kv_byte_offsets_gm, cmp_kv_byte_offsets_gm),
                _KvLengths(
                    ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                    cmp_residual_kv_gm),
                _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q),
                _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), sinks_gm, attention_out_gm, softmax_lse_gm,
                const_info)
        # FD entries are packed from index zero by the metadata producer.
        # All launched cores, including inactive FA cores, observe this gate.
        if cbd.const_expr(self.use_fd):
            fd_metadata_start = const_info.cube_core_count * _METADATA_STRIDE
            native_fd = const_info.whole_queries == 0 and self.whole_hca_queries == 0
            if native_fd and cbd.dtypes.int32(metadata_gm[fd_metadata_start]) != 0:
                # FD reads partial rows written by other blocks. Finish all producers before UB reuse.
                cbd.global_sync_all()
                cbd.onchip_rewind(reset_sync_id=False)
                self.vector_block.setup_fd_reduce_buffers()
                if not cbd.is_aic():
                    fd_base = fd_metadata_start + cbd.get_block_idx() * _FD_METADATA_SIZE
                    if cbd.dtypes.int32(metadata_gm[fd_base]) != 0:
                        self.reduce_fd_record(
                            metadata_gm, fd_base, cu_seqlens_q, const_info, fd_workspace_gm,
                            attention_out_gm, softmax_lse_gm)

    @cbd.jit
    def reduce_fd_record(self, metadata, base, cu_q, info, workspace, output, lse):
        batch = cbd.dtypes.int64(metadata[base + 1])
        row = cbd.dtypes.int64(metadata[base + 2])
        slot = cbd.dtypes.int64(metadata[base + 3])
        parts = cbd.dtypes.int64(metadata[base + 4])
        first = cbd.dtypes.int64(metadata[base + 5])
        count = cbd.dtypes.int64(metadata[base + 6])
        capacity = 2 * cbd.dtypes.int64(info.cube_core_count)
        if cbd.const_expr(self.batch_consistency):
            capacity = _BATCH_CROSS_SLOTS * logical_core_count(info)
        valid_slots = slot >= 0 and parts > 0 and parts <= _FD_PART_CAPACITY and slot + parts <= capacity
        valid_heads = first >= 0 and count > 0 and first + count <= info.num_heads_q
        # Check the batch before dereferencing its TND prefix. An invalid FD entry must
        # never address the adjacent intra-core staging area or the next output row.
        if valid_slots and valid_heads and batch >= 0 and batch < info.batch_count:
            start = batch * info.query_rows_per_batch
            stop = start + info.query_rows_per_batch
            if info.batch_mode == _BATCH_MODE_TND:
                start = cbd.dtypes.int64(cu_q[batch])
                stop = cbd.dtypes.int64(cu_q[batch + 1])
            if row >= 0 and start >= 0 and start + row < stop and stop <= info.query_row_count:
                self.vector_block.fd_reduce(workspace, output, lse, info, start + row, slot, parts, first, count)

    @cbd.jit
    def group_cut(self, group, row, used_q, cu_q, info, lengths, prefixes):
        physical, batch, pos, valid, found = _query_context_for_row(used_q, cu_q, info, row)
        span = calc_sparse_query_kv_lengths(
            lengths, prefixes, info, _QueryPosition(physical, batch, pos, valid), self.dense_kv)
        return group_boundary_to_tile(group, span.ori_valid_kv_length, span.cmp_valid_kv_length)

    @cbd.jit
    def clear_sparse_tail(self, metadata, info, attention_out, softmax_lse):
        """Only the last active FA record per head group owns the unscheduled suffix."""
        # Level 3 emits a contiguous prefix of records (an empty record for all-zero
        # lengths). Split heads use consecutive pairs with identical query bounds.
        step = scalar_select(info.num_heads_q > _QUERY_HEAD_TILE_SIZE, 2, 1)
        following = cbd.get_block_idx() + step
        last = cbd.dtypes.int32(1)
        if following < info.cube_core_count:
            last = cbd.dtypes.int32(metadata[following * _METADATA_STRIDE] == 0)
        # Inactive records retain fd_last_row == -1. A nonzero S2 end includes
        # that row in the FD reduction, so the suffix starts one row later.
        if last != 0 and self.fd_last_row >= 0:
            begin = self.fd_last_row + scalar_select(self.fd_end > 0, 1, 0)
            for row in range(begin, info.query_row_count):
                self.vector_block.copy_out_empty_query(
                    attention_out, softmax_lse, info, row, self.head_start, self.head_count)

    @cbd.jit
    def load_fa_range(self, metadata_gm, cu_seqlens_q, const_info):
        """Read the block's query and S2 bounds before advancing either pipeline."""
        base = cbd.get_block_idx() * _METADATA_STRIDE
        start = cbd.dtypes.int64(metadata_gm[base + 3])
        end = cbd.dtypes.int64(metadata_gm[base + 6])
        slot = cbd.dtypes.int64(metadata_gm[base + 7])
        first_b = cbd.dtypes.int64(metadata_gm[base + 1])
        last_b = cbd.dtypes.int64(metadata_gm[base + 4])
        first_row = first_b * const_info.query_rows_per_batch + cbd.dtypes.int64(metadata_gm[base + 2])
        last_row = last_b * const_info.query_rows_per_batch + cbd.dtypes.int64(metadata_gm[base + 5])
        if cbd.const_expr(self.batch_mode == _BATCH_MODE_TND):
            first_row = cbd.dtypes.int64(cu_seqlens_q[first_b]) + cbd.dtypes.int64(metadata_gm[base + 2])
            last_row = cbd.dtypes.int64(cu_seqlens_q[last_b]) + cbd.dtypes.int64(metadata_gm[base + 5])
        return start, end, slot, first_row, last_row

    @cbd.jit
    def fd_slot_for_row(self, query_row):
        if cbd.const_expr(not self.use_fd):
            return cbd.dtypes.int64(-1)
        slot = cbd.dtypes.int64(-1)
        if query_row == self.fd_first_row and self.fd_start > 0:
            slot = self.fd_first_slot
        elif query_row == self.fd_last_row and self.fd_end > 0:
            slot = self.fd_first_slot + scalar_select(self.fd_start > 0, 1, 0)
        return slot

    @cbd.jit
    def fd_address_row(self, query_row):
        address_row = query_row
        slot = self.fd_slot_for_row(query_row)
        if slot >= 0:
            address_row = self.fd_query_rows + slot
        if cbd.const_expr(self.split_g_pa):
            address_row = address_row + self.pa_address_base
        return address_row

    @cbd.jit
    def init_main_pipeline_buffers(self):
        # PA prepass UB is dead and rewound before these long-lived buffers exist.
        # Widen the dense Cube work while retaining the original L0B/L0C capacity.
        matmul_d_slice = _BASE_TILE_SIZE if self.cube_loads_kv else _FP32_VECTOR_LENGTH
        if cbd.const_expr(self.fast_csa or self.local_pa_cmp):
            matmul_d_slice = _BASE_TILE_SIZE
        if cbd.const_expr(self.packed_hca):
            # Two 160 x 96 BF16 slots fit L0B.
            matmul_d_slice = 96 if cbd.const_expr(self.wider_hca) else _HCA_PACKED_D_SLICE
        if cbd.const_expr(self.long_hca or self.single_tile_swa):
            # Each 128 x 128 BF16 operand consumes 32 KiB.
            matmul_d_slice = _BASE_TILE_SIZE
        self.buffer_storage = HighPerfSmlaStorage(
            self.dtype, matmul_d_slice, self.cube_loads_ori, self.contiguous_dense, self.packed_hca,
            self.fast_csa, self.hca_cmp_rows, self.long_hca, self.local_pa_cmp, self.cube_loads_pa,
            self.query_head_tile_size, batch_capable=self.batch_consistency)
        self.cube_block = HighPerfSmlaMatmul(self.buffer_storage, self.cube_loads_kv)
        self.vec0_block = HighPerfSmlaVec0Indices(self.buffer_storage, self.batch_mode)
        self.vector_block = HighPerfSmlaVector(self.buffer_storage, self.batch_consistency)
        if cbd.const_expr(self.batch_consistency):
            self.batch_landing = cbd.Buffer(
                cbd.MemLoc.UB, cbd.dtypes.float32,
                cbd.make_layout((_BATCH_LANDING_ROWS, self.buffer_storage.result_cols)))
            self.batch_weights = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((128,)))
            self.batch_slot = cbd.Array(cbd.dtypes.int64, 1)
            self.batch_slot[0] = self.fd_first_slot
            self.intra_started = cbd.Array(cbd.dtypes.int64, 1)
            self.intra_started[0] = cbd.dtypes.int64(0)
        if cbd.const_expr(self.local_pa_cmp):
            self.local_cmp_indices = cbd.Buffer(
                cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((_BASE_TILE_SIZE,)))
            self.local_cmp_pages = cbd.Buffer(
                cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((_KV_ROWS_PER_HALF,)))
            self.local_cmp_offsets = cbd.Buffer(
                cbd.MemLoc.UB, cbd.dtypes.int64, cbd.make_layout((_BASE_TILE_SIZE,)))
            self.local_cmp_batch = cbd.Array(cbd.dtypes.int64, 1, init=[-1])
        self.run_info_delay_clock = cbd.Array(cbd.dtypes.int64, 1, init=[0])
        self.run_info_delay_active_query_idx = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_query_row_idx = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_kv_tile_idx = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_valid_kv_length = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_block_start = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_kv_tile_count = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_prior_query_tile_count = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_stream_kv_tile_idx = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_batch_idx = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_ori_kv_base_row = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_cmp_kv_base_row = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_ori_kv_length = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_cmp_kv_length = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_ori_kv_start_row = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)
        self.run_info_delay_is_cmp = cbd.Array(cbd.dtypes.int64, _PIPELINE_SLOTS)

    @cbd.jit
    def init_pa_offset_buffers(self, const_info):
        """Allocate the temporary page-table and offset rings used before attention."""
        if cbd.const_expr(self.is_ori_dense):
            self.pa_k1 = cbd.dtypes.int32(0)
            self.pa_b1 = cbd.dtypes.int32(0)
        else:
            self.pa_k1 = const_info.ori_sparse_index_width
            self.pa_b1 = const_info.ori_block_table_width
        self.pa_k2 = const_info.cmp_sparse_index_width
        self.pa_b2 = const_info.cmp_block_table_width
        self.pa_narrow, self.pa_rows = self.pa_offset_narrow, const_info.pa_group_rows
        self.pa_t1 = (self.pa_k1 + 127) // 128 * 128
        self.pa_t2 = (self.pa_k2 + 127) // 128 * 128
        self.pa_w1, self.pa_w2 = const_info.pa_ori_window, const_info.pa_cmp_window
        self.pa_bt1 = scalar_select(self.pa_k1 > 0, max(64, (self.pa_b1 + 7) // 8 * 8), 0)
        self.pa_bt2 = scalar_select(self.pa_k2 > 0, max(64, (self.pa_b2 + 7) // 8 * 8), 0)
        self.pa_i1 = self.pa_bt1 + self.pa_bt2
        self.pa_i2 = self.pa_i1 + (self.pa_rows * self.pa_w1 + 7) // 8 * 8
        self.pa_l1 = self.pa_i2 + (self.pa_rows * self.pa_w2 + 7) // 8 * 8
        self.pa_l2 = self.pa_l1 + 24
        self.pa_out_cols = (self.pa_w1 + 127) // 128 * 128 + (self.pa_w2 + 127) // 128 * 128
        self.pa_input_ring = cbd.RingBuffer(
            cbd.MemLoc.UB, cbd.dtypes.int32, cbd.make_layout((1, _PA_INPUT_ELEMS)), depth=_PA_DEPTH)
        self.pa_output_ring = cbd.RingBuffer(
            cbd.MemLoc.UB, cbd.dtypes.int64, cbd.make_layout((1, _PA_OUTPUT_ELEMS)), depth=_PA_DEPTH)

    @cbd.jit
    def pa_group_context(self, task, end):
        qr, batch, qp, valid_q, found = get_fa_task_context(
            self.pa_metadata, self.pa_seqused_q, self.pa_cu_q, self.pa_info, task, self.fd_end)
        batch_end = (batch + 1) * self.pa_info.query_rows_per_batch
        if cbd.const_expr(self.batch_mode == _BATCH_MODE_TND):
            batch_end = cbd.dtypes.int64(self.pa_cu_q[batch + 1])
        nr = min(cbd.dtypes.int64(self.pa_rows), min(end - task, batch_end - qr))
        if self.fd_start > 0 or self.fd_end > 0:
            nr = cbd.dtypes.int64(1)
        return qr, batch, nr

    @cbd.jit
    def pa_load_group(self, task, end, col1=0, col2=0):
        first, batch, nr = self.pa_group_context(task, end)
        slot = self.pa_input_ring.next_write()
        if self.pa_k1 != 0:
            cbd.mem_copy(
                cbd.from_tensor(_pa_input_view(slot, 0, self.pa_bt1), layout=cbd.make_layout((1, self.pa_b1))),
                self.pa_bt_ori[batch * self.pa_b1 : (batch + 1) * self.pa_b1,].view(1, self.pa_b1))
        if self.pa_k2 != 0:
            cbd.mem_copy(
                cbd.from_tensor(
                    _pa_input_view(slot, self.pa_bt1, self.pa_bt2), layout=cbd.make_layout((1, self.pa_b2))),
                self.pa_bt_cmp[batch * self.pa_b2 : (batch + 1) * self.pa_b2,].view(1, self.pa_b2))
        # Restore the E38 full-window bulk GM-to-UB transfer.
        if self.pa_w1 == self.pa_k1 and self.pa_k1 != 0:
            cbd.mem_copy(
                cbd.from_tensor(
                    _pa_input_view(slot, self.pa_i1, self.pa_rows * self.pa_w1),
                    layout=cbd.make_layout((1, nr * self.pa_k1))),
                self.pa_idx_ori[first * self.pa_k1 : (first + nr) * self.pa_k1,].view(1, nr * self.pa_k1))
        if self.pa_w2 == self.pa_k2 and self.pa_k2 != 0:
            cbd.mem_copy(
                cbd.from_tensor(
                    _pa_input_view(slot, self.pa_i2, self.pa_rows * self.pa_w2),
                    layout=cbd.make_layout((1, nr * self.pa_k2))),
                self.pa_idx_cmp[first * self.pa_k2 : (first + nr) * self.pa_k2,].view(1, nr * self.pa_k2))
        if cbd.const_expr(self.is_ori_dense):
            self.pa_load_group_rows(slot, task, nr, col1, col2, True)
        elif self.pa_w1 == self.pa_k1 and self.pa_w2 == self.pa_k2:
            # The full-window indices were already loaded as one group.
            self.pa_load_group_rows(slot, task, nr, col1, col2, False)
        else:
            self.pa_load_group_rows(slot, task, nr, col1, col2, True)
        return nr

    @cbd.jit
    def pa_load_group_rows(self, slot, task, nr, col1, col2, copy_windows: cbd.Constexpr[bool]):
        lens1 = _pa_input_view(slot, self.pa_l1, 24)
        lens2 = _pa_input_view(slot, self.pa_l2, 24)
        for row in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(nr), cbd.dtypes.int32(1), unroll=1):
            qr, bi, qp, valid_q, found = get_fa_task_context(
                self.pa_metadata, self.pa_seqused_q, self.pa_cu_q, self.pa_info, task + row, self.fd_end)
            ov, cv = cbd.dtypes.int64(0), cbd.dtypes.int64(0)
            if found != 0 and qp < valid_q:
                ob, cb, ol, cl, begin, ov, cv, ot, kt = calc_sparse_query_kv_lengths(
                    _KvLengths(
                        self.pa_len_ori, self.pa_len_cmp, self.pa_used_ori, self.pa_used_cmp, self.pa_residual),
                    _KvPrefixes(self.pa_cu_ori, self.pa_cu_cmp), self.pa_info,
                    _QueryPosition(qr, bi, qp, valid_q))
            n1 = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(self.pa_w1), ov - col1))
            n2 = max(cbd.dtypes.int64(0), min(cbd.dtypes.int64(self.pa_w2), cv - col2))
            # Native scalar UB stores stage effective (mask/window-clamped)
            # lengths, rather than incorrectly using raw topk_length alone.
            lens1[0, row] = cbd.dtypes.int32(n1)
            lens2[0, row] = cbd.dtypes.int32(n2)
            if cbd.const_expr(copy_windows):
                if self.pa_w1 != self.pa_k1:
                    count = min(cbd.dtypes.int64(self.pa_w1), cbd.dtypes.int64(self.pa_k1) - col1)
                    if n1 > 0:
                        cbd.mem_copy(
                            cbd.from_tensor(
                                _pa_input_view(slot, self.pa_i1 + row * self.pa_w1, self.pa_w1),
                                layout=cbd.make_layout((1, count))),
                            self.pa_idx_ori[qr * self.pa_k1 + col1 : qr * self.pa_k1 + col1 + count,].view(
                                1, count))
                if self.pa_w2 != self.pa_k2:
                    count = min(cbd.dtypes.int64(self.pa_w2), cbd.dtypes.int64(self.pa_k2) - col2)
                    if n2 > 0:
                        cbd.mem_copy(
                            cbd.from_tensor(
                                _pa_input_view(slot, self.pa_i2 + row * self.pa_w2, self.pa_w2),
                                layout=cbd.make_layout((1, count))),
                            self.pa_idx_cmp[qr * self.pa_k2 + col2 : qr * self.pa_k2 + col2 + count,].view(
                                1, count))

    @cbd.jit
    def pa_store_byte_offsets(self, out, offset, page, in_page, stride_low, stride_high, mask, narrow):
        page = reg.vreinterpret(page, cbd.dtypes.uint32)
        row_offset = reg.vmuls(in_page, _HEAD_DIM * _F16_BYTES, mask=mask)
        if cbd.const_expr(narrow):
            low = reg.vadd(reg.vmul(page, stride_low, mask=mask), row_offset, mask=mask)
            reg.vstore(out, offset, low, mask)
        else:
            low, high = reg.vmull(page, stride_low, cbd.dtypes.uint32, mask=mask)
            carry, low = reg.vaddco(low, row_offset, mask=mask)
            unused, high = reg.vaddc(high, reg.vmul(page, stride_high, mask=mask), carry, mask=mask)
            reg.vstore_interleave(out, offset * 2, low, high)

    @cbd.jit
    def pa_compute_side(
        self, page_buffers, page_region, page_size, reciprocal, page_stride_low, page_stride_high, narrow):
        sp, lens, bt, out = page_buffers
        nr, width, cols, col0 = page_region
        mask = reg.full_mask(elem_bits=32)
        lane = reg.varange(0, cbd.dtypes.uint32)
        stride_low = reg.vdups(page_stride_low, cbd.dtypes.uint32)
        stride_high = reg.vdups(page_stride_high, cbd.dtypes.uint32)
        use_page_shift = False
        if cbd.const_expr(not self.is_ori_dense):
            use_page_shift = page_size == _PA_SHIFT_PAGE_ROWS
        for row in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(nr), cbd.dtypes.int32(1), unroll=1):
            length = reg.vload_broadcast(lens, row)
            active = reg.vgts(length, 0, mask=mask)
            last = reg.vreinterpret(reg.vadds(reg.vmaxs(length, 1, mask=mask), -1, mask=mask), cbd.dtypes.uint32)
            for chunk in cbd.range(
                cbd.dtypes.int32(0), cbd.dtypes.int32((width + 127) // 128 * 2), cbd.dtypes.int32(1), unroll=1):
                column = reg.vmin(reg.vadds(lane, chunk * 64, mask=mask), last, mask=mask)
                source = reg.vadds(column, row * width, mask=mask)
                raw = reg.vgather(sp, source, mask=active)
                logical = reg.vreinterpret(reg.vmaxs(raw, 0, mask=mask), cbd.dtypes.uint32)
                page = logical
                in_page = reg.vdups(0, cbd.dtypes.uint32, mask=mask)
                if use_page_shift:
                    page = reg.vshr(logical, _PA_SHIFT_PAGE_BITS, mask=mask)
                    in_page = reg.vbitwise_and(
                        logical, reg.vdups(_PA_SHIFT_PAGE_ROWS - 1, cbd.dtypes.uint32), mask=mask)
                elif page_size != 1:
                    unused, page = reg.vmull(
                        logical, reg.vdups(reciprocal, cbd.dtypes.uint32), cbd.dtypes.uint32, mask=mask)
                    product = reg.vmuls(page, page_size, mask=mask)
                    page = reg.vselect(
                        reg.vsub(page, reg.vdups(1, cbd.dtypes.uint32), mask=mask), page,
                        cond_mask=reg.vgt(product, logical, mask=mask))
                    in_page = reg.vsub(logical, reg.vmuls(page, page_size, mask=mask), mask=mask)
                physical = reg.vgather(bt, page, mask=active)
                self.pa_store_byte_offsets(
                    out, row * cols + col0 + chunk * 64, physical, in_page, stride_low, stride_high, mask, narrow)

    @cbd.jit
    def pa_compute_store_group(self, task, end, col1=0, col2=0):
        first, batch, nr = self.pa_group_context(task, end)
        slot = self.pa_input_ring.next_read()
        out = self.pa_output_ring.next_write()
        words = cbd.from_tensor(out, dtype=cbd.dtypes.uint32, layout=cbd.make_layout((1, _PA_OUTPUT_ELEMS * 2)))
        ori_stride_low = self.pa_info.ori_page_stride_byte_low
        ori_stride_high = self.pa_info.ori_page_stride_byte_high
        cmp_stride_low = self.pa_info.cmp_page_stride_byte_low
        cmp_stride_high = self.pa_info.cmp_page_stride_byte_high
        ori_page = self.pa_info.ori_page_size
        cmp_page = self.pa_info.cmp_page_size
        ori_recip = self.pa_info.ori_page_size_reciprocal
        cmp_recip = self.pa_info.cmp_page_size_reciprocal
        # View construction emits make_coord. Keep it outside the VF region when
        # PA widths and input offsets are runtime values.
        ori_indices = _pa_input_view(slot, self.pa_i1, self.pa_rows * self.pa_w1)
        ori_lengths = _pa_input_view(slot, self.pa_l1, 24)
        ori_blocks = _pa_input_view(slot, 0, self.pa_bt1)
        cmp_indices = _pa_input_view(slot, self.pa_i2, self.pa_rows * self.pa_w2)
        cmp_lengths = _pa_input_view(slot, self.pa_l2, 24)
        cmp_blocks = _pa_input_view(slot, self.pa_bt1, self.pa_bt2)
        with cbd.vf(mode="simd"):
            if self.pa_k1 != 0:
                self.pa_compute_side(
                    _PageBuffers(ori_indices, ori_lengths, ori_blocks, words),
                    _PageRegion(nr, self.pa_w1, self.pa_out_cols, 0), ori_page, ori_recip, ori_stride_low,
                    ori_stride_high, self.pa_narrow)
            if self.pa_k2 != 0:
                self.pa_compute_side(
                    _PageBuffers(cmp_indices, cmp_lengths, cmp_blocks, words),
                    _PageRegion(nr, self.pa_w2, self.pa_out_cols, (self.pa_w1 + 127) // 128 * 128), cmp_page,
                    cmp_recip, cmp_stride_low, cmp_stride_high, self.pa_narrow)
        ready = self.pa_output_ring.next_read()
        dtype = cbd.dtypes.uint32 if cbd.const_expr(self.pa_narrow) else cbd.dtypes.int64
        tab = self.pa_workspace.view(dtype).view(
            self.pa_workspace.shape[0] // (1 if self.pa_narrow else 2) // (self.pa_t1 + self.pa_t2),
            self.pa_t1 + self.pa_t2)
        source = cbd.from_tensor(ready, dtype=dtype, layout=cbd.make_layout((nr, self.pa_out_cols)))
        first_address = self.fd_address_row(first)
        if self.pa_w1 == self.pa_k1 and self.pa_w2 == self.pa_k2:
            cbd.mem_copy(tab[first_address : first_address + nr, 0 : self.pa_t1 + self.pa_t2], source)
        else:
            if self.pa_k1 != 0:
                count = min(
                    cbd.dtypes.int64((self.pa_w1 + 127) // 128 * 128), cbd.dtypes.int64(self.pa_t1) - col1)
                if count > 0:
                    cbd.mem_copy(
                        tab[first_address : first_address + nr, col1 : col1 + count], source[0:nr, 0:count])
            if self.pa_k2 != 0:
                start = (self.pa_w1 + 127) // 128 * 128
                count = min(
                    cbd.dtypes.int64((self.pa_w2 + 127) // 128 * 128), cbd.dtypes.int64(self.pa_t2) - col2)
                if count > 0:
                    cbd.mem_copy(
                        tab[first_address : first_address + nr, self.pa_t1 + col2 : self.pa_t1 + col2 + count],
                        source[0:nr, start : start + count])
        return nr

    @cbd.jit
    def calc_pa_offsets(self, page_streams, kv_lengths, query_schedule, kv_prefixes, info):
        """Translate both streams into byte offsets and signal Cube after MTE3 publishes the final window."""
        ori_idx, cmp_idx, ori_ws, cmp_ws, bt_ori, bt_cmp = page_streams
        len_ori, len_cmp, used_ori, used_cmp, residual = kv_lengths
        metadata, used_q, cu_q = query_schedule
        cu_ori, cu_cmp = kv_prefixes
        self.pa_idx_ori, self.pa_idx_cmp = ori_idx, cmp_idx
        self.pa_bt_ori, self.pa_bt_cmp = bt_ori, bt_cmp
        self.pa_len_ori, self.pa_len_cmp = len_ori, len_cmp
        self.pa_used_ori, self.pa_used_cmp = used_ori, used_cmp
        self.pa_residual, self.pa_metadata = residual, metadata
        self.pa_seqused_q, self.pa_cu_q = used_q, cu_q
        self.pa_cu_ori, self.pa_cu_cmp = cu_ori, cu_cmp
        self.pa_info, self.pa_workspace = info, ori_ws
        total = get_fa_task_count(metadata, cu_q, info, self.fd_end)
        end = total
        current = cbd.dtypes.int64(0)
        # One producer/consumer sequence lets the compiler verify ring events
        # for both full rows and windowed rows with runtime window widths.
        while current < end:
            first, batch, nr = self.pa_group_context(current, end)
            col1, col2 = cbd.dtypes.int64(0), cbd.dtypes.int64(0)
            while col1 < self.pa_k1 or col2 < self.pa_k2:
                self.pa_load_group(current, current + nr, col1, col2)
                self.pa_compute_store_group(current, current + nr, col1, col2)
                col1 = col1 + self.pa_w1
                col2 = col2 + self.pa_w2
            current = current + nr
        cbd.vec_sync_intra_arrive(cbd.PIPE.MTE3, _PA_SYNC_ID)
        cbd.vec_sync_intra_wait(cbd.PIPE.S, _PA_READY_SYNC_ID)

    @cbd.jit
    def pa_load_pair(self, workspace, address_row, column, narrow):
        cols = self.pa_t1 + self.pa_t2
        a0, a1 = cbd.dtypes.int64(0), cbd.dtypes.int64(0)
        if cbd.const_expr(narrow):
            tab = workspace.view(cbd.dtypes.uint32).view(workspace.shape[0] // cols, cols)
            pairs = tab.view(cbd.dtypes.uint64).view(tab.shape[0], cols // 2)
            # Tail clamping is done by the caller. It can make the first column
            # odd, so use the packed load only for aligned consecutive pairs.
            packed = pairs[address_row, column // 2]
            a0 = cbd.dtypes.int64(cbd.dtypes.uint32(packed))
            a1 = cbd.dtypes.int64(packed // cbd.dtypes.uint64(4294967296))
        else:
            tab = workspace.view(cbd.dtypes.int64).view(workspace.shape[0] // 2 // cols, cols)
            a0, a1 = tab[address_row, column], tab[address_row, column + 1]
        return a0, a1

    @cbd.jit
    def copy_in_pa_offsets(
        self, kv, workspace, query, half, chunk, valid_length, tile, is_cmp: cbd.Constexpr[bool]):
        cols = self.pa_t1 + self.pa_t2
        col_base = self.pa_t1 if cbd.const_expr(is_cmp) else 0
        row_bytes = _HEAD_DIM * _F16_BYTES
        kv_bytes = kv.view(cbd.dtypes.uint8).view(kv.shape[0] * _F16_BYTES)
        dst = self.buffer_storage.kv_in_ub.view(cbd.dtypes.uint8).view(_GATHER_TILE_ROWS, row_bytes)
        first = tile * _BASE_TILE_SIZE + half * _KV_ROWS_PER_HALF + chunk * _GATHER_TILE_ROWS
        address_row = self.fd_address_row(query)
        if cbd.const_expr(not self.is_ori_dense):
            if first + _GATHER_TILE_ROWS <= valid_length:
                for group in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(4), cbd.dtypes.int32(1), unroll=1):
                    for lane in cbd.range_constexpr(2):
                        pair = group * 2 + lane
                        column = first + pair * 2
                        a0, a1 = self.pa_load_pair(workspace, address_row, col_base + column, self.pa_narrow)
                        lower, higher = min(a0, a1), max(a0, a1)
                        gap = cbd.dtypes.uint64(higher - lower - row_bytes)
                        if a0 <= a1 and gap <= _PA_DMA_STRIDE_MAX:
                            cbd.mem_copy(
                                cbd.tile_slice(dst, (2, row_bytes), (pair, 0)),
                                (
                                    kv_bytes[lower : lower + row_bytes,].view(1, row_bytes),
                                    kv_bytes[higher : higher + row_bytes,].view(1, row_bytes)),
                                options=cbd.copy_options(l2_cache_ctl=1))
                        else:
                            cbd.mem_copy(
                                cbd.tile_slice(dst, (1, row_bytes), (pair * 2, 0)),
                                kv_bytes[a0 : a0 + row_bytes,].view(1, row_bytes),
                                options=cbd.copy_options(l2_cache_ctl=1))
                            cbd.mem_copy(
                                cbd.tile_slice(dst, (1, row_bytes), (pair * 2 + 1, 0)),
                                kv_bytes[a1 : a1 + row_bytes,].view(1, row_bytes),
                                options=cbd.copy_options(l2_cache_ctl=1))
            else:
                for group in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(4), cbd.dtypes.int32(1), unroll=1):
                    for lane in cbd.range_constexpr(2):
                        pair = group * 2 + lane
                        column = first + pair * 2
                        if column < valid_length:
                            a0, a1 = cbd.dtypes.int64(0), cbd.dtypes.int64(0)
                            if column + 1 < valid_length:
                                a0, a1 = self.pa_load_pair(
                                    workspace, address_row, col_base + column, self.pa_narrow)
                            else:
                                dtype = cbd.dtypes.uint32 if cbd.const_expr(self.pa_narrow) else cbd.dtypes.int64
                                tab = workspace.view(dtype).view(
                                    workspace.shape[0] // (1 if self.pa_narrow else 2) // cols, cols)
                                a0 = cbd.dtypes.int64(tab[address_row, col_base + column])
                                a1 = a0
                            lower, higher = min(a0, a1), max(a0, a1)
                            gap = cbd.dtypes.uint64(higher - lower - row_bytes)
                            if a0 <= a1 and gap <= _PA_DMA_STRIDE_MAX and column + 1 < valid_length:
                                cbd.mem_copy(
                                    cbd.tile_slice(dst, (2, row_bytes), (pair, 0)),
                                    (
                                        kv_bytes[lower : lower + row_bytes,].view(1, row_bytes),
                                        kv_bytes[higher : higher + row_bytes,].view(1, row_bytes)),
                                    options=cbd.copy_options(l2_cache_ctl=1))
                            else:
                                cbd.mem_copy(
                                    cbd.tile_slice(dst, (1, row_bytes), (pair * 2, 0)),
                                    kv_bytes[a0 : a0 + row_bytes,].view(1, row_bytes),
                                    options=cbd.copy_options(l2_cache_ctl=1))
                                cbd.mem_copy(
                                    cbd.tile_slice(dst, (1, row_bytes), (pair * 2 + 1, 0)),
                                    kv_bytes[a1 : a1 + row_bytes,].view(1, row_bytes),
                                    options=cbd.copy_options(l2_cache_ctl=1))
        else:
            for group in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(4), cbd.dtypes.int32(1), unroll=1):
                for lane in cbd.range_constexpr(2):
                    pair = group * 2 + lane
                    column = first + pair * 2
                    if column < valid_length:
                        a0, a1 = cbd.dtypes.int64(0), cbd.dtypes.int64(0)
                        if column + 1 < valid_length:
                            a0, a1 = self.pa_load_pair(workspace, address_row, col_base + column, self.pa_narrow)
                        else:
                            dtype = cbd.dtypes.uint32 if cbd.const_expr(self.pa_narrow) else cbd.dtypes.int64
                            tab = workspace.view(dtype).view(
                                workspace.shape[0] // (1 if self.pa_narrow else 2) // cols, cols)
                            a0 = cbd.dtypes.int64(tab[address_row, col_base + column])
                            a1 = a0
                        lower, higher = min(a0, a1), max(a0, a1)
                        gap = cbd.dtypes.uint64(higher - lower - row_bytes)
                        if a0 <= a1 and gap <= _PA_DMA_STRIDE_MAX and column + 1 < valid_length:
                            cbd.mem_copy(
                                cbd.tile_slice(dst, (2, row_bytes), (pair, 0)),
                                (
                                    kv_bytes[lower : lower + row_bytes,].view(1, row_bytes),
                                    kv_bytes[higher : higher + row_bytes,].view(1, row_bytes)),
                                options=cbd.copy_options(l2_cache_ctl=1))
                        else:
                            cbd.mem_copy(
                                cbd.tile_slice(dst, (1, row_bytes), (pair * 2, 0)),
                                kv_bytes[a0 : a0 + row_bytes,].view(1, row_bytes),
                                options=cbd.copy_options(l2_cache_ctl=1))
                            cbd.mem_copy(
                                cbd.tile_slice(dst, (1, row_bytes), (pair * 2 + 1, 0)),
                                kv_bytes[a1 : a1 + row_bytes,].view(1, row_bytes),
                                options=cbd.copy_options(l2_cache_ctl=1))

    @cbd.jit
    def process_vec1(
        self, softmax_lse_gm, const_info, score_tile, valid_head_count, score_buffers, valid_kv_length,
        block_start):
        """Consume QK scores, update the online statistics and publish probabilities for Cube."""
        active_query_idx, query_row_idx, kv_tile_idx, stream_kv_tile_idx, kv_len, kv_tile_count = score_tile
        bmm1_res_ub, vec1_res_ub, bmm2_a_l1 = score_buffers
        fd_slot = self.fd_slot_for_row(query_row_idx)
        continuation = scalar_select(query_row_idx == self.fd_first_row and self.fd_start > 0, 1, 0)
        valid_segment_kv_rows = scalar_select(valid_kv_length < kv_len, valid_kv_length, kv_len)
        remaining_kv_rows = valid_segment_kv_rows - stream_kv_tile_idx * _BASE_TILE_SIZE
        valid_tile_kv_rows = scalar_select(
            remaining_kv_rows > 0,
            scalar_select(remaining_kv_rows < _BASE_TILE_SIZE, remaining_kv_rows, _BASE_TILE_SIZE), 0)
        if cbd.const_expr(self.packed_hca):
            valid_tile_kv_rows = valid_kv_length
        if cbd.const_expr(self.packed_hca and not self.long_hca and not self.single_tile_swa):
            if valid_tile_kv_rows > _BASE_TILE_SIZE:
                # Only the rows after the first 128 need masking.
                if cbd.const_expr(self.long_hca):
                    if kv_tile_idx > 0:
                        self.vector_block.compute_vec1_softmax(
                            _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, False, True),
                            bmm1_res_ub, vec1_res_ub,
                            _SoftmaxBounds(
                                valid_tile_kv_rows, valid_head_count, block_start),
                            continuation, True)
                    else:
                        self.vector_block.compute_vec1_softmax(
                            _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, True, True),
                            bmm1_res_ub, vec1_res_ub,
                            _SoftmaxBounds(
                                valid_tile_kv_rows, valid_head_count, block_start),
                            continuation, True)
                else:
                    self.vector_block.compute_vec1_softmax(
                        _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, True, True),
                        bmm1_res_ub, vec1_res_ub,
                        _SoftmaxBounds(
                            valid_tile_kv_rows, valid_head_count, block_start),
                        continuation, True)
            else:
                self.run_standard_vec1(
                    active_query_idx, kv_tile_idx, const_info, bmm1_res_ub, vec1_res_ub, valid_tile_kv_rows,
                    valid_head_count, block_start, continuation)
        else:
            self.run_standard_vec1(
                active_query_idx, kv_tile_idx, const_info, bmm1_res_ub, vec1_res_ub, valid_tile_kv_rows,
                valid_head_count, block_start, continuation)
        aligned_rows = (valid_tile_kv_rows + 15) // 16 * 16
        # The single Vector writes all head rows into the same NZ tile.
        source = view_padded_nz_columns(
            vec1_res_ub, aligned_rows, self.buffer_storage.query_head_tile_size,
            self.buffer_storage.query_head_tile_size + 1)
        target = bmm2_a_l1.view(
            self.buffer_storage.kv_tile_rows // _NZ_ROW, self.buffer_storage.aligned_head_count * _NZ_ROW)[
            0 : aligned_rows // _NZ_ROW, None]
        cbd.mem_copy(target, source)
        if cbd.const_expr(not self.batch_consistency):
            if kv_tile_idx + 1 == kv_tile_count:
                if fd_slot >= 0:
                    self.vector_block.finalize_vec1_softmax_state(
                        active_query_idx, const_info.softmax_scale, const_info.return_softmax_lse, True)
                    self.vector_block.stage_partial_ms(
                        fd_slot, active_query_idx, self.head_start, valid_head_count, self.fd_workspace,
                        const_info.num_heads_q, const_info.cube_core_count)
                else:
                    self.vector_block.finalize_vec1_softmax_state(
                        active_query_idx, const_info.softmax_scale, const_info.return_softmax_lse, False)
                if fd_slot < 0:
                    if const_info.return_softmax_lse:
                        first_head = query_row_idx * const_info.num_heads_q + self.head_start
                        cbd.mem_copy(
                            softmax_lse_gm[first_head : first_head + valid_head_count,],
                            self.buffer_storage.softmax_max_ub[
                                active_query_idx % 2 * _FP32_VECTOR_LENGTH : (
                                    active_query_idx % 2 * _FP32_VECTOR_LENGTH)
                                + valid_head_count,])

    @cbd.jit
    def run_standard_vec1(
        self, active_query_idx, kv_tile_idx, const_info, bmm1_res_ub, vec1_res_ub, valid_tile_kv_rows,
        valid_head_count, block_start, continuation):
        # Keep deterministic PA reductions in the original lane order.
        if cbd.const_expr(self.fast_csa or self.long_hca or (self.cube_loads_pa and not self.batch_consistency)):
            if valid_tile_kv_rows <= _FP32_VECTOR_LENGTH:
                if kv_tile_idx == 0:
                    self.vector_block.compute_vec1_softmax(
                        _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, True, False),
                        bmm1_res_ub, vec1_res_ub,
                        _SoftmaxBounds(
                            valid_tile_kv_rows, valid_head_count, block_start),
                        continuation, False, True)
                else:
                    self.vector_block.compute_vec1_softmax(
                        _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, False, False),
                        bmm1_res_ub, vec1_res_ub,
                        _SoftmaxBounds(
                            valid_tile_kv_rows, valid_head_count, block_start),
                        continuation, False, True)
            else:
                self.run_long_vec1(
                    active_query_idx, kv_tile_idx, const_info, bmm1_res_ub, vec1_res_ub, valid_tile_kv_rows,
                    valid_head_count, block_start, continuation)
        else:
            self.run_long_vec1(
                active_query_idx, kv_tile_idx, const_info, bmm1_res_ub, vec1_res_ub, valid_tile_kv_rows,
                valid_head_count, block_start, continuation)

    @cbd.jit
    def run_long_vec1(
        self, active_query_idx, kv_tile_idx, const_info, bmm1_res_ub, vec1_res_ub, valid_tile_kv_rows,
        valid_head_count, block_start, continuation):
        if valid_tile_kv_rows == _BASE_TILE_SIZE:
            if kv_tile_idx == 0:
                self.vector_block.compute_vec1_softmax(
                    _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, True, True),
                    bmm1_res_ub, vec1_res_ub,
                    _SoftmaxBounds(
                        valid_tile_kv_rows, valid_head_count, block_start),
                    continuation)
            else:
                self.vector_block.compute_vec1_softmax(
                    _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, False, True),
                    bmm1_res_ub, vec1_res_ub,
                    _SoftmaxBounds(
                        valid_tile_kv_rows, valid_head_count, block_start),
                    continuation)
        elif kv_tile_idx == 0:
            self.vector_block.compute_vec1_softmax(
                _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, True, False), bmm1_res_ub,
                vec1_res_ub,
                _SoftmaxBounds(valid_tile_kv_rows, valid_head_count, block_start),
                continuation)
        else:
            self.vector_block.compute_vec1_softmax(
                _SoftmaxTile(active_query_idx, kv_tile_idx, const_info.softmax_scale, False, False),
                bmm1_res_ub, vec1_res_ub,
                _SoftmaxBounds(valid_tile_kv_rows, valid_head_count, block_start),
                continuation)

    @cbd.jit
    def snapshot_group(self, active, offset):
        # At tick t V1 snapshots tile t-3 before V2 consumes t-4 from the opposite parity.
        # The slot cannot be reused until t+2. Empty rows do not tick, drain only consumes
        # valid slots. Per-query rescale alternates by active row and then by tile, so
        # consecutive tiles (including a row transition) never overwrite the V2 reader.
        # block_max_ub holds a single V2-owned (max, sum) pair, not a pair of live queries.
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            reg.vmem_bar("vst_vld")
            peak = reg.vload(self.buffer_storage.softmax_max_ub, active % 2 * 64)
            mass = reg.vload(self.buffer_storage.softmax_sum_ub, active % 2 * 64)
            reg.vstore(self.buffer_storage.block_rescale_ub, offset, peak, mask)
            reg.vstore(self.buffer_storage.block_rescale_ub, offset + 64, mass, mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def update_batch_pv(self, buffers, tile, first, last, offset):
        acc, pv, out = buffers
        active, row, index, half, count, heads = tile
        cols = self.buffer_storage.result_cols
        # Cube writes tile zero to acc and subsequent tiles to pv. Keep one
        # unconditional VF consumer of the ring, including the final drain tick.
        scale_base = active % 2 * 128 + index % 2 * 64
        use_pv = cbd.dtypes.int32(index > 0)
        reset = cbd.dtypes.int32(first)
        finish = cbd.dtypes.int32(last)
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            incoming = reg.vges(reg.vdups(use_pv, cbd.dtypes.int32), 1, mask=mask)
            restart = reg.vges(reg.vdups(reset, cbd.dtypes.int32), 1, mask=mask)
            normalize = reg.vges(reg.vdups(finish, cbd.dtypes.int32), 1, mask=mask)
            one = reg.vdups(1.0, cbd.dtypes.float32)
            for h in range(heads):
                scale = reg.vload_broadcast(self.buffer_storage.softmax_rescale_ub, scale_base + h)
                mass = reg.vload_broadcast(self.buffer_storage.block_rescale_ub, offset + 64 + h)
                safe = reg.vselect(one, mass, cond_mask=reg.veqs(mass, 0.0, mask=mask))
                divisor = reg.vselect(safe, one, cond_mask=normalize)
                for c in cbd.range_constexpr(cols // 64):
                    pos = h * cols + c * 64
                    previous = reg.vload(acc, pos)
                    current = reg.vload(pv, pos)
                    merged = reg.vadd(reg.vmul(previous, scale, mask=mask), current, mask=mask)
                    updated = reg.vselect(current, merged, cond_mask=restart)
                    value = reg.vselect(updated, previous, cond_mask=incoming)
                    reg.vstore(acc, pos, reg.vdiv(value, divisor, mask=mask), mask)
            reg.vmem_bar("vst_vld")

    @cbd.jit
    def merge_batch_pv(self, acc, base, heads, half):
        cols = self.buffer_storage.result_cols
        for h in range(0, heads, _BATCH_LANDING_ROWS):
            live = min(heads - h, _BATCH_LANDING_ROWS)
            start = base + h * _HEAD_DIM
            src = self.fd_workspace[start : start + live * _HEAD_DIM,].view(live, _HEAD_DIM)
            cbd.mem_copy(self.batch_landing[0:live, 0:cols], src[0:live, half * cols : (half + 1) * cols])
            with cbd.vf(mode="simd"):
                mask = reg.full_mask(elem_bits=32)
                for r in range(live):
                    prev_weight = reg.vload_broadcast(self.batch_weights, h + r)
                    curr_weight = reg.vload_broadcast(self.batch_weights, 64 + h + r)
                    for c in cbd.range_constexpr(cols // 64):
                        pos = (h + r) * cols + c * 64
                        prev = reg.vload(self.batch_landing, r * cols + c * 64)
                        left = reg.vmul(prev, prev_weight, mask=mask)
                        right = reg.vmul(reg.vload(acc, pos), curr_weight, mask=mask)
                        reg.vstore(acc, pos, reg.vadd(left, right, mask=mask), mask)
                reg.vmem_bar("vst_vld")

    @cbd.jit
    def store_batch_pv(self, output, buffers, base, heads, half):
        acc, pv, out = buffers
        cols = self.buffer_storage.result_cols
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            for h in range(heads):
                for c in cbd.range_constexpr(cols // 64):
                    value = reg.vload(acc, h * cols + c * 64)
                    packed = reg.vcast(value, self.dtype, mask=mask, rounding="rn")
                    reg.vstore_pack(out, h * cols * 2 + c * 64, packed, mask, pack_mode="b32_to_b16")
            reg.vmem_bar("vst_vld")
        target = output[base : base + heads * _HEAD_DIM,].view(heads, _HEAD_DIM)
        cbd.mem_copy(target[0:heads, half * cols : (half + 1) * cols], out[0:heads, 0:cols])

    @cbd.jit
    def process_batch_output(self, outputs, info, tile, lower, upper, first, next_first, offset):
        output, lse = outputs
        active, row, index, half, count, heads = tile
        end = index + 1 == count
        last = scalar_select(end, 1, next_first)
        self.update_batch_pv(lower, tile, first, last, offset)
        if cbd.const_expr(not self.buffer_storage.full_pv_result):
            self.update_batch_pv(upper, tile, first, last, offset)
        if last != 0 and heads > 0:
            continuing = row == self.fd_first_row and self.fd_start > 0
            split = continuing or (row == self.fd_last_row and self.fd_end > 0)
            cores = logical_core_count(info)
            core = cbd.dtypes.int64(cbd.get_block_idx())
            owner = scalar_select(info.num_heads_q > 64, core // 2, core)
            scratch = owner * 2 + active % 2
            stats_heads = scalar_select(info.num_heads_q > 64, 128, 64)
            cross = cores * _BATCH_CROSS_SLOTS
            intra_base = cross * (info.num_heads_q * _HEAD_DIM + 2 * stats_heads)
            intra = intra_base + (scratch * info.num_heads_q + self.head_start) * _HEAD_DIM
            maximum = self.buffer_storage.block_max_ub[0:64,]
            total = self.buffer_storage.block_max_ub[64:128,]
            stats = self.buffer_storage.block_rescale_ub
            # Only the first owner folds its prefix locally. Every subsequent group has a separate FD slot.
            if continuing or index == 0 or self.intra_started[0] == 0:
                with cbd.vf(mode="simd"):
                    mask, _ = reg.update_mask(heads, elem_bits=32)
                    reg.vstore(maximum, 0, reg.vload(stats, offset), mask)
                    reg.vstore(total, 0, reg.vload(stats, offset + 64), mask)
                    reg.vmem_bar("vst_vld")
            else:
                self.vector_block.merge_group_stats(maximum, total, self.batch_weights, stats, offset, heads)
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                self.merge_batch_pv(lower.attention_acc_ub, intra, heads, 0)
                if cbd.const_expr(not self.buffer_storage.full_pv_result):
                    self.merge_batch_pv(upper.attention_acc_ub, intra, heads, 1)
                # The next consumer can be a packing VF or a GM workspace store.
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
            self.intra_started[0] = scalar_select(end, cbd.dtypes.int64(0), cbd.dtypes.int64(1))
            if end and not split:
                start = row * info.num_heads_q + self.head_start
                self.store_batch_pv(output, lower, start * _HEAD_DIM, heads, 0)
                if cbd.const_expr(not self.buffer_storage.full_pv_result):
                    self.store_batch_pv(output, upper, start * _HEAD_DIM, heads, 1)
                if info.return_softmax_lse:
                    with cbd.vf(mode="simd"):
                        mask, _ = reg.update_mask(heads, elem_bits=32)
                        mass = reg.vload(total)
                        value = reg.vadd(reg.vload(maximum), reg.vlog(mass, mask=mask), mask=mask)
                        inf = reg.vreinterpret(reg.vdups(_F32_POS_INF_BITS, cbd.dtypes.uint32), cbd.dtypes.float32)
                        reg.vstore(maximum, 0, reg.vselect(inf, value, cond_mask=reg.veqs(mass, 0.0, mask=mask)), mask)
                        reg.vmem_bar("vst_vld")
                    cbd.mem_copy(lse[start : start + heads,], maximum[0:heads,])
            else:
                base = intra
                publish = continuing or end
                slot = self.batch_slot[0]
                valid_slot = slot >= 0 and slot < cross
                if publish and valid_slot:
                    self.batch_slot[0] = slot + 1
                    base = (slot * info.num_heads_q + self.head_start) * _HEAD_DIM
                    dst = cross * info.num_heads_q * _HEAD_DIM + slot * 2 * stats_heads + self.head_start
                    cbd.mem_copy(self.fd_workspace[dst : dst + heads,], maximum[0:heads,])
                    cbd.mem_copy(self.fd_workspace[dst + stats_heads : dst + stats_heads + heads,], total[0:heads,])
                # Invalid cross slots never address another owner's space. The
                # unconditional ring consumer can only spill to its private intra slot.
                target = self.fd_workspace[base : base + heads * _HEAD_DIM,].view(heads, _HEAD_DIM)
                cols = self.buffer_storage.result_cols
                cbd.mem_copy(target[0:heads, 0:cols], lower.attention_acc_ub[0:heads, 0:cols])
                if cbd.const_expr(not self.buffer_storage.full_pv_result):
                    cbd.mem_copy(target[0:heads, cols:_HEAD_DIM], upper.attention_acc_ub[0:heads, 0:cols])

    @cbd.jit
    def compute_vec2_output(
        self, active_query_idx, kv_tile_idx, first, last, acc, pv, out, fd_slot, valid_head_count):
        if fd_slot >= 0:
            self.vector_block.compute_vec2_attention_out(
                active_query_idx, kv_tile_idx, first, last, acc, pv, out, valid_head_count,
                True)
        else:
            self.vector_block.compute_vec2_attention_out(
                active_query_idx, kv_tile_idx, first, last, acc, pv, out, valid_head_count,
                False)

    @cbd.jit
    def process_vec2(self, attention_out_gm, const_info, output_tile, output_buffers):
        """Rescale the accumulated PV result for this head group before merging the current tile."""
        active_query_idx, query_row_idx, kv_tile_idx, d_half_idx, kv_tile_count, valid_head_count = output_tile
        attention_acc_ub, bmm2_res_ub, attention_out_ub = output_buffers
        fd_slot = self.fd_slot_for_row(query_row_idx)
        is_last_tile = kv_tile_idx + 1 == kv_tile_count
        if kv_tile_idx == 0:
            # VF first-tile store: read and write the first FP32 lane of the PV accumulator.
            with cbd.vf(mode="simd"):
                first_element, _ = reg.update_mask(1, elem_bits=_F32_BITS)
                value = reg.vload(attention_acc_ub, 0)
                reg.vstore(attention_acc_ub, 0, value, first_element)
        if kv_tile_idx == 0:
            if is_last_tile:
                self.compute_vec2_output(
                    active_query_idx, kv_tile_idx, True, True, attention_acc_ub, bmm2_res_ub, attention_out_ub,
                    fd_slot, valid_head_count)
        elif is_last_tile:
            self.compute_vec2_output(
                active_query_idx, kv_tile_idx, False, True, attention_acc_ub, bmm2_res_ub, attention_out_ub,
                fd_slot, valid_head_count)
        else:
            self.compute_vec2_output(
                active_query_idx, kv_tile_idx, False, False, attention_acc_ub, bmm2_res_ub, attention_out_ub,
                fd_slot, valid_head_count)
        if is_last_tile and fd_slot >= 0:
            self.vector_block.stage_partial_o(
                fd_slot, self.head_start, valid_head_count, d_half_idx, attention_acc_ub, self.fd_workspace,
                const_info.num_heads_q)
        if fd_slot < 0:
            if is_last_tile:
                if valid_head_count > 0:
                    cbd.mem_copy(
                        attention_out_gm[
                            cbd.dtypes.int64(query_row_idx) * const_info.num_heads_q * _HEAD_DIM :,].view(
                            const_info.num_heads_q, _HEAD_DIM)[
                            self.head_start : self.head_start + valid_head_count,
                            d_half_idx * self.buffer_storage.result_cols : (d_half_idx + 1)
                            * self.buffer_storage.result_cols],
                        attention_out_ub[0:valid_head_count, 0 : self.buffer_storage.result_cols],
                        options=cbd.copy_options(l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL))

    @cbd.jit
    def process_vector_step(
        self, kv_streams, outputs, const_info, pipeline_position, tile_counts, kv_region, valid_head_count,
        pipeline_buffers):
        """Advance the staggered gather, softmax and output stages using the tile positions for this tick."""
        (
            ori_kv_gm, cmp_kv_gm, ori_sparse_indices_gm, cmp_sparse_indices_gm, ori_block_table_gm,
            cmp_block_table_gm, ori_kv_byte_offsets_gm, cmp_kv_byte_offsets_gm) = kv_streams
        attention_out_gm, softmax_lse_gm = outputs
        pipeline_tick, active_query_idx, query_row_idx, kv_tile_idx = pipeline_position
        ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count, kv_tile_count, prior_query_tile_count = (
            tile_counts)
        batch_idx, ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length, ori_kv_start_row = kv_region
        kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read = pipeline_buffers
        logical_tile_idx = kv_tile_idx + scalar_select(query_row_idx == self.fd_first_row, self.fd_start, 0)
        is_cmp = logical_tile_idx >= ori_tile_count
        stream_kv_tile_idx = scalar_select(is_cmp, logical_tile_idx - ori_tile_count, logical_tile_idx)
        valid_len = scalar_select(is_cmp, cmp_valid_kv_length, ori_valid_kv_length)
        if cbd.const_expr(self.packed_hca):
            valid_len = self.tile_kv_rows(
                query_row_idx, kv_tile_idx, ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count)
        run_info_delay_slot = cbd.dtypes.uint64(self.run_info_delay_clock[0]) % _PIPELINE_SLOTS
        self.run_info_delay_active_query_idx[run_info_delay_slot] = cbd.dtypes.int64(
            cbd.dtypes.int64(active_query_idx))
        self.run_info_delay_query_row_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(query_row_idx))
        self.run_info_delay_kv_tile_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(kv_tile_idx))
        self.run_info_delay_valid_kv_length[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(valid_len))
        if cbd.const_expr(self.batch_consistency):
            # Native deterministic reduction divides the combined length into
            # 32 groups, rounds the group size up to 128, and cuts each KV side separately.
            group_tiles = reduction_group_tiles(ori_valid_kv_length, cmp_valid_kv_length)
            self.run_info_delay_block_start[run_info_delay_slot] = scalar_select(
                stream_kv_tile_idx % group_tiles == 0, cbd.dtypes.int64(1), cbd.dtypes.int64(0))
        self.run_info_delay_kv_tile_count[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(kv_tile_count))
        self.run_info_delay_stream_kv_tile_idx[run_info_delay_slot] = cbd.dtypes.int64(
            cbd.dtypes.int64(stream_kv_tile_idx))
        if cbd.const_expr(not self.cube_loads_kv):
            self.run_info_delay_prior_query_tile_count[run_info_delay_slot] = cbd.dtypes.int64(
                cbd.dtypes.int64(prior_query_tile_count))
            self.run_info_delay_batch_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(batch_idx))
            self.run_info_delay_ori_kv_base_row[run_info_delay_slot] = cbd.dtypes.int64(
                cbd.dtypes.int64(ori_kv_base_row))
            self.run_info_delay_cmp_kv_base_row[run_info_delay_slot] = cbd.dtypes.int64(
                cbd.dtypes.int64(cmp_kv_base_row))
            self.run_info_delay_ori_kv_length[run_info_delay_slot] = cbd.dtypes.int64(
                cbd.dtypes.int64(ori_kv_length))
            self.run_info_delay_cmp_kv_length[run_info_delay_slot] = cbd.dtypes.int64(
                cbd.dtypes.int64(cmp_kv_length))
            self.run_info_delay_ori_kv_start_row[run_info_delay_slot] = cbd.dtypes.int64(
                cbd.dtypes.int64(ori_kv_start_row))
            self.run_info_delay_is_cmp[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(is_cmp))
        (attention_acc_lower_d_ub, bmm2_res_lower_d_ub, attention_acc_upper_d_ub, bmm2_res_upper_d_ub) = (
            self.buffer_storage.get_next_bmm2_res_ub_buffers(False))
        attention_out_lower_d_ub = cbd.from_tensor(
            bmm2_res_lower_d_ub, dtype=self.buffer_storage.dtype,
            layout=cbd.make_layout(
                (self.buffer_storage.query_head_tile_size, self.buffer_storage.result_cols),
                stride=(self.buffer_storage.result_cols * _F32_BYTES // _F16_BYTES, 1)))
        if cbd.const_expr(self.buffer_storage.full_pv_result):
            attention_out_upper_d_ub = attention_out_lower_d_ub
        else:
            attention_out_upper_d_ub = cbd.from_tensor(
                bmm2_res_upper_d_ub, dtype=self.buffer_storage.dtype,
                layout=cbd.make_layout(
                    (self.buffer_storage.query_head_tile_size, _RESULT_HALF_COLS),
                    stride=(_RESULT_HALF_COLS * _F32_BYTES // _F16_BYTES, 1)))
        if kv_tile_idx >= 0:
            if cbd.const_expr(self.kv_mode == _KV_MODE_LINEAR and not self.dense_kv):
                indices_write = self.buffer_storage.sparse_indices_ub_ring.next_write()
                if is_cmp:
                    self.vec0_block.copy_in_sparse_indices(
                        cmp_sparse_indices_gm, query_row_idx, stream_kv_tile_idx, valid_len,
                        const_info.cmp_sparse_index_width, prior_query_tile_count, kv_tile_idx, indices_write)
                elif cbd.const_expr(not self.is_ori_dense):
                    self.vec0_block.copy_in_sparse_indices(
                        ori_sparse_indices_gm, query_row_idx, stream_kv_tile_idx, valid_len,
                        const_info.ori_sparse_index_width, prior_query_tile_count, kv_tile_idx, indices_write)
        if cbd.const_expr(not self.cube_loads_kv):
            vec0_run_info_slot = (
                cbd.dtypes.uint64(self.run_info_delay_clock[0] + _PIPELINE_SLOTS - self.vec0_delay)
                % _PIPELINE_SLOTS)
            self.run_info_delay_active_query_idx[vec0_run_info_slot]
            vec0_run_info_query_row_idx = self.run_info_delay_query_row_idx[vec0_run_info_slot]
            vec0_run_info_kv_tile_idx = self.run_info_delay_kv_tile_idx[vec0_run_info_slot]
            vec0_run_info_valid_kv_length = self.run_info_delay_valid_kv_length[vec0_run_info_slot]
            self.run_info_delay_kv_tile_count[vec0_run_info_slot]
            vec0_run_info_prior_query_tile_count = self.run_info_delay_prior_query_tile_count[vec0_run_info_slot]
            vec0_run_info_stream_kv_tile_idx = self.run_info_delay_stream_kv_tile_idx[vec0_run_info_slot]
            vec0_run_info_batch_idx = self.run_info_delay_batch_idx[vec0_run_info_slot]
            vec0_run_info_ori_kv_base_row = self.run_info_delay_ori_kv_base_row[vec0_run_info_slot]
            vec0_run_info_cmp_kv_base_row = self.run_info_delay_cmp_kv_base_row[vec0_run_info_slot]
            vec0_run_info_ori_kv_length = self.run_info_delay_ori_kv_length[vec0_run_info_slot]
            vec0_run_info_cmp_kv_length = self.run_info_delay_cmp_kv_length[vec0_run_info_slot]
            vec0_run_info_ori_kv_start_row = self.run_info_delay_ori_kv_start_row[vec0_run_info_slot]
            vec0_run_info_is_cmp = self.run_info_delay_is_cmp[vec0_run_info_slot]
        vec1_run_info_slot = (
            cbd.dtypes.uint64(self.run_info_delay_clock[0] + _PIPELINE_SLOTS - _VEC1_PIPELINE_DELAY)
            % _PIPELINE_SLOTS)
        vec1_run_info_active_query_idx = self.run_info_delay_active_query_idx[vec1_run_info_slot]
        vec1_run_info_query_row_idx = self.run_info_delay_query_row_idx[vec1_run_info_slot]
        vec1_run_info_kv_tile_idx = self.run_info_delay_kv_tile_idx[vec1_run_info_slot]
        vec1_run_info_valid_kv_length = self.run_info_delay_valid_kv_length[vec1_run_info_slot]
        vec1_run_info_kv_tile_count = self.run_info_delay_kv_tile_count[vec1_run_info_slot]
        vec1_run_info_stream_kv_tile_idx = self.run_info_delay_stream_kv_tile_idx[vec1_run_info_slot]
        if cbd.const_expr(self.cube_loads_kv):
            softmax_kv_len = vec1_run_info_valid_kv_length
        else:
            self.run_info_delay_prior_query_tile_count[vec1_run_info_slot]
            self.run_info_delay_batch_idx[vec1_run_info_slot]
            self.run_info_delay_ori_kv_base_row[vec1_run_info_slot]
            self.run_info_delay_cmp_kv_base_row[vec1_run_info_slot]
            vec1_run_info_ori_kv_length = self.run_info_delay_ori_kv_length[vec1_run_info_slot]
            vec1_run_info_cmp_kv_length = self.run_info_delay_cmp_kv_length[vec1_run_info_slot]
            self.run_info_delay_ori_kv_start_row[vec1_run_info_slot]
            vec1_run_info_is_cmp = self.run_info_delay_is_cmp[vec1_run_info_slot]
            softmax_kv_len = scalar_select(
                vec1_run_info_is_cmp, vec1_run_info_cmp_kv_length, vec1_run_info_ori_kv_length)
        vec2_run_info_slot = (
            cbd.dtypes.uint64(self.run_info_delay_clock[0] + _PIPELINE_SLOTS - _VEC2_PIPELINE_DELAY)
            % _PIPELINE_SLOTS)
        vec2_run_info_active_query_idx = self.run_info_delay_active_query_idx[vec2_run_info_slot]
        vec2_run_info_query_row_idx = self.run_info_delay_query_row_idx[vec2_run_info_slot]
        vec2_run_info_kv_tile_idx = self.run_info_delay_kv_tile_idx[vec2_run_info_slot]
        self.run_info_delay_valid_kv_length[vec2_run_info_slot]
        vec2_run_info_kv_tile_count = self.run_info_delay_kv_tile_count[vec2_run_info_slot]
        self.run_info_delay_prior_query_tile_count[vec2_run_info_slot]
        self.run_info_delay_stream_kv_tile_idx[vec2_run_info_slot]
        self.run_info_delay_batch_idx[vec2_run_info_slot]
        self.run_info_delay_ori_kv_base_row[vec2_run_info_slot]
        self.run_info_delay_cmp_kv_base_row[vec2_run_info_slot]
        self.run_info_delay_ori_kv_length[vec2_run_info_slot]
        self.run_info_delay_cmp_kv_length[vec2_run_info_slot]
        self.run_info_delay_ori_kv_start_row[vec2_run_info_slot]
        self.run_info_delay_is_cmp[vec2_run_info_slot]
        if cbd.const_expr(not self.cube_loads_kv):
            if pipeline_tick >= self.vec0_delay and vec0_run_info_kv_tile_idx >= 0:
                if vec0_run_info_is_cmp:
                    self.process_vec0(
                        _KvSource(cmp_kv_gm, cmp_sparse_indices_gm, cmp_block_table_gm, cmp_kv_byte_offsets_gm),
                        _KvPosition(
                            vec0_run_info_query_row_idx, vec0_run_info_batch_idx, vec0_run_info_cmp_kv_base_row,
                            vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx),
                        0,
                        _KvFragment(
                            vec0_run_info_cmp_kv_length, vec0_run_info_valid_kv_length,
                            vec0_run_info_stream_kv_tile_idx),
                        _KvDestinations(kv_lower_rows_l1_write, kv_upper_rows_l1_write), cbd.dtypes.int64(0),
                        _PageLayout(
                            const_info.cmp_sparse_index_width, const_info.cmp_page_size,
                            const_info.cmp_page_stride_rows, const_info.cmp_block_table_width),
                        indices_read, page_stride_elements=const_info.cmp_page_stride_elems, pa_is_cmp=True)
                elif cbd.const_expr(not self.cube_loads_ori):
                    self.process_vec0(
                        _KvSource(ori_kv_gm, ori_sparse_indices_gm, ori_block_table_gm, ori_kv_byte_offsets_gm),
                        _KvPosition(
                            vec0_run_info_query_row_idx, vec0_run_info_batch_idx, vec0_run_info_ori_kv_base_row,
                            vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx),
                        0,
                        _KvFragment(
                            vec0_run_info_ori_kv_length, vec0_run_info_valid_kv_length,
                            vec0_run_info_stream_kv_tile_idx),
                        _KvDestinations(kv_lower_rows_l1_write, kv_upper_rows_l1_write),
                        vec0_run_info_ori_kv_start_row,
                        _PageLayout(
                            const_info.ori_sparse_index_width, const_info.ori_page_size,
                            const_info.ori_page_stride_rows, const_info.ori_block_table_width),
                        indices_read, page_stride_elements=const_info.ori_page_stride_elems)
        if pipeline_tick >= _VEC1_PIPELINE_DELAY and vec1_run_info_kv_tile_idx >= 0:
            bmm1_res_ub_read = self.buffer_storage.get_next_bmm1_res_ub(False)
            vec1_res_ub = self.buffer_storage.vec1_res_ub
            bmm2_a_l1_write = self.buffer_storage.cross_core_rings["bmm2_a_l1_ring"].next_write()
            self.process_vec1(
                softmax_lse_gm, const_info,
                _ScoreTile(
                    vec1_run_info_active_query_idx, vec1_run_info_query_row_idx, vec1_run_info_kv_tile_idx,
                    vec1_run_info_stream_kv_tile_idx, softmax_kv_len, vec1_run_info_kv_tile_count),
                valid_head_count, _ScoreBuffers(bmm1_res_ub_read, vec1_res_ub, bmm2_a_l1_write),
                vec1_run_info_valid_kv_length, self.run_info_delay_block_start[vec1_run_info_slot])
            if cbd.const_expr(self.batch_consistency):
                self.snapshot_group(vec1_run_info_active_query_idx, pipeline_tick % 2 * 128)
        if cbd.const_expr(not self.cube_loads_kv):
            if pipeline_tick >= self.vec0_delay and vec0_run_info_kv_tile_idx >= 0:
                if vec0_run_info_is_cmp:
                    self.process_vec0(
                        _KvSource(cmp_kv_gm, cmp_sparse_indices_gm, cmp_block_table_gm, cmp_kv_byte_offsets_gm),
                        _KvPosition(
                            vec0_run_info_query_row_idx, vec0_run_info_batch_idx, vec0_run_info_cmp_kv_base_row,
                            vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx),
                        1,
                        _KvFragment(
                            vec0_run_info_cmp_kv_length, vec0_run_info_valid_kv_length,
                            vec0_run_info_stream_kv_tile_idx),
                        _KvDestinations(kv_lower_rows_l1_write, kv_upper_rows_l1_write), cbd.dtypes.int64(0),
                        _PageLayout(
                            const_info.cmp_sparse_index_width, const_info.cmp_page_size,
                            const_info.cmp_page_stride_rows, const_info.cmp_block_table_width),
                        indices_read, page_stride_elements=const_info.cmp_page_stride_elems, pa_is_cmp=True)
                elif cbd.const_expr(not self.cube_loads_ori):
                    self.process_vec0(
                        _KvSource(ori_kv_gm, ori_sparse_indices_gm, ori_block_table_gm, ori_kv_byte_offsets_gm),
                        _KvPosition(
                            vec0_run_info_query_row_idx, vec0_run_info_batch_idx, vec0_run_info_ori_kv_base_row,
                            vec0_run_info_prior_query_tile_count + vec0_run_info_kv_tile_idx),
                        1,
                        _KvFragment(
                            vec0_run_info_ori_kv_length, vec0_run_info_valid_kv_length,
                            vec0_run_info_stream_kv_tile_idx),
                        _KvDestinations(kv_lower_rows_l1_write, kv_upper_rows_l1_write),
                        vec0_run_info_ori_kv_start_row,
                        _PageLayout(
                            const_info.ori_sparse_index_width, const_info.ori_page_size,
                            const_info.ori_page_stride_rows, const_info.ori_block_table_width),
                        indices_read, page_stride_elements=const_info.ori_page_stride_elems)
        if pipeline_tick >= _VEC2_PIPELINE_DELAY and vec2_run_info_kv_tile_idx >= 0:
            if cbd.const_expr(self.batch_consistency):
                group_first = self.run_info_delay_block_start[vec2_run_info_slot]
                group_last = self.run_info_delay_block_start[vec1_run_info_slot]
                self.process_batch_output(
                    _Outputs(attention_out_gm, softmax_lse_gm), const_info,
                    _OutputTile(vec2_run_info_active_query_idx, vec2_run_info_query_row_idx,
                                vec2_run_info_kv_tile_idx, 0, vec2_run_info_kv_tile_count, valid_head_count),
                    _OutputBuffers(attention_acc_lower_d_ub, bmm2_res_lower_d_ub, attention_out_lower_d_ub),
                    _OutputBuffers(attention_acc_upper_d_ub, bmm2_res_upper_d_ub, attention_out_upper_d_ub),
                    group_first, group_last, (pipeline_tick + 1) % 2 * 128)
            else:
                self.process_vec2(
                    attention_out_gm, const_info,
                    _OutputTile(
                        vec2_run_info_active_query_idx, vec2_run_info_query_row_idx, vec2_run_info_kv_tile_idx, 0,
                        vec2_run_info_kv_tile_count, valid_head_count),
                    _OutputBuffers(attention_acc_lower_d_ub, bmm2_res_lower_d_ub, attention_out_lower_d_ub))
                if cbd.const_expr(not self.buffer_storage.full_pv_result):
                    self.process_vec2(
                        attention_out_gm, const_info,
                        _OutputTile(
                            vec2_run_info_active_query_idx, vec2_run_info_query_row_idx, vec2_run_info_kv_tile_idx,
                            1, vec2_run_info_kv_tile_count, valid_head_count),
                        _OutputBuffers(attention_acc_upper_d_ub, bmm2_res_upper_d_ub, attention_out_upper_d_ub))
        if cbd.const_expr(not self.cube_loads_kv):
            if pipeline_tick >= self.vec0_delay and vec0_run_info_kv_tile_idx >= 0:
                if not cbd.const_expr(self.cube_loads_ori) or vec0_run_info_is_cmp:
                    kv_lower_rows_l1_write, kv_upper_rows_l1_write = self.buffer_storage.get_next_kv_l1_buffers(
                        True)
                if cbd.const_expr(self.kv_mode == _KV_MODE_LINEAR and not self.dense_kv):
                    indices_read = self.buffer_storage.sparse_indices_ub_ring.next_read()
        self.run_info_delay_clock[0] = self.run_info_delay_clock[0] + 1
        return (kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read)

    @cbd.jit
    def stage_csa_fragment(self, kv_gm, kv_base, kv_half, rows, chunk, indices, target_l1):
        first = kv_half * _KV_ROWS_PER_HALF + chunk * self.buffer_storage.gather_rows
        count = max(0, min(self.buffer_storage.gather_rows, rows - first))
        if count == self.buffer_storage.gather_rows:
            self.vec0_block.copy_in_kv_rows(kv_gm, kv_base, indices, first, rows, True)
            self.vec0_block.convert_kv_nd_to_nz_full()
        elif count > 0:
            self.vec0_block.copy_in_kv_rows(kv_gm, kv_base, indices, first, rows, False)
            self.vec0_block.convert_kv_nd_to_nz_tail(count)
        # Cube still selects the upper slot for a short tile. A completely
        # inactive half must publish once, but its data is outside the live K.
        published = scalar_select(count > 0, (count + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW, 1)
        source = view_padded_nz_columns(
            self.buffer_storage.kv_out_ub, _HEAD_DIM, published, self.buffer_storage.gather_nz_pitch)
        target = cbd.from_tensor(
            target_l1,
            layout=cbd.make_layout(
                (_HEAD_DIM // _NZ_ROW, published * _NZ_ROW), stride=(_KV_ROWS_PER_HALF * _NZ_ROW, 1)),
            offset=chunk * self.buffer_storage.gather_rows * _NZ_ROW * _F16_BYTES, data_format="nd")
        cbd.mem_copy(target, source)

    @cbd.jit
    def process_active_csa_vec0(self, kv_gm, kv_base, kv_half, kv_len, valid_kv_length, tile, indices, target_l1):
        remaining = min(valid_kv_length, kv_len) - tile * _BASE_TILE_SIZE
        rows = max(0, min(_BASE_TILE_SIZE, remaining))
        live = max(0, min(_KV_ROWS_PER_HALF, rows - kv_half * _KV_ROWS_PER_HALF))
        chunks = (live + self.buffer_storage.gather_rows - 1) // self.buffer_storage.gather_rows
        # Every selected ring version has a write on the loop-entry path.
        self.stage_csa_fragment(kv_gm, kv_base, kv_half, rows, 0, indices, target_l1)
        for chunk in range(1, chunks):
            self.stage_csa_fragment(kv_gm, kv_base, kv_half, rows, chunk, indices, target_l1)

    @cbd.jit
    def prepare_local_cmp_offsets(self, indices, table, query, batch, first, live, width, pages, stride):
        row = query * width + first
        cbd.mem_copy(self.local_cmp_indices[0:live,], indices[row : row + live,])
        if batch != self.local_cmp_batch[0]:
            begin = batch * pages
            cbd.mem_copy(self.local_cmp_pages[0:pages,], table[begin : begin + pages,])
            self.local_cmp_batch[0] = batch
        words = self.local_cmp_offsets.view(cbd.dtypes.uint32)
        stride_bytes = cbd.dtypes.uint32(stride * _F16_BYTES)
        with cbd.vf(mode="simd"):
            full = reg.full_mask(elem_bits=_I32_BITS)
            for half in cbd.range_constexpr(2):
                lane = half * _KV_ROWS_PER_HALF
                active, _ = reg.update_mask(cbd.dtypes.int32(max(0, live - lane)), elem_bits=_I32_BITS)
                zero = reg.vdups(0, cbd.dtypes.uint32, mask=full)
                tokens = reg.vreinterpret(
                    reg.vmaxs(reg.vload(self.local_cmp_indices, lane), 0, mask=full), cbd.dtypes.uint32)
                tokens = reg.vselect(tokens, zero, cond_mask=active)
                page = reg.vshr(tokens, 6, mask=full)
                within = reg.vbitwise_and(tokens, reg.vdups(63, cbd.dtypes.uint32, mask=full), mask=full)
                physical = reg.vreinterpret(reg.vgather(self.local_cmp_pages, page, mask=full), cbd.dtypes.uint32)
                address = reg.vadd(
                    reg.vmuls(physical, stride_bytes, mask=full),
                    reg.vmuls(within, _HEAD_DIM * _F16_BYTES, mask=full), mask=full)
                address = reg.vselect(address, zero, cond_mask=active)
                reg.vstore_interleave(words, lane * 2, address, zero)

    @cbd.jit
    def copy_local_cmp_fragment(self, kv, chunk, live):
        rows = self.buffer_storage.gather_rows
        start = chunk * rows
        if start < live:
            row_bytes = _HEAD_DIM * _F16_BYTES
            cbd.gather_gm2ub(
                self.buffer_storage.kv_in_ub.view(cbd.dtypes.uint8), kv.view(cbd.dtypes.uint8),
                self.local_cmp_offsets[start : start + rows,], offset_num=rows, burst_len=row_bytes,
                dst_stride=row_bytes, l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL)

    @cbd.jit
    def process_vec0(
        self, kv_source, kv_position, kv_half_idx: cbd.Constexpr[int], kv_fragment, kv_destinations,
        ori_kv_start_row, page_layout, indices_read, page_stride_elements: cbd.Constexpr[int] = 0,
        pa_is_cmp: cbd.Constexpr[bool] = False):
        """Populate one L1 half using the selected sparse, paged or contiguous KV source."""
        kv_gm, sparse_indices_gm, block_table_gm, kv_byte_offsets_gm = kv_source
        query_row_idx, batch_idx, kv_base_row, global_tile = kv_position
        kv_len, valid_kv_length, stream_kv_tile_idx = kv_fragment
        kv_lower_rows_l1_write, kv_upper_rows_l1_write = kv_destinations
        sparse_index_stride, page_size, page_stride_rows, block_table_width = page_layout
        if cbd.const_expr(self.fast_csa and pa_is_cmp):
            if cbd.const_expr(kv_half_idx == 0):
                target = kv_lower_rows_l1_write
            else:
                target = kv_upper_rows_l1_write
            self.process_active_csa_vec0(
                kv_gm, kv_base_row, kv_half_idx, kv_len, valid_kv_length, stream_kv_tile_idx, indices_read, target)
            return
        is_full_vec0_tile = valid_kv_length - stream_kv_tile_idx * _BASE_TILE_SIZE >= _BASE_TILE_SIZE
        if cbd.const_expr(self.local_pa_cmp):
            first = stream_kv_tile_idx * _BASE_TILE_SIZE
            local_live = max(0, min(_BASE_TILE_SIZE, valid_kv_length - first))
            if cbd.const_expr(kv_half_idx == 0):
                if local_live > 0:
                    self.prepare_local_cmp_offsets(
                        sparse_indices_gm, block_table_gm, query_row_idx, batch_idx, first, local_live,
                        sparse_index_stride, block_table_width, page_stride_elements)
        rows_per_fragment = self.buffer_storage.gather_rows
        for chunk in cbd.range_constexpr(_KV_ROWS_PER_HALF // rows_per_fragment):
            if cbd.const_expr(self.local_pa_cmp):
                self.copy_local_cmp_fragment(
                    kv_gm, chunk + kv_half_idx * (_KV_ROWS_PER_HALF // rows_per_fragment), local_live)
            elif cbd.const_expr(self.kv_mode == _KV_MODE_PA):
                if cbd.const_expr(self.dense_kv or (self.is_ori_dense and not pa_is_cmp)):
                    self.vec0_block.copy_in_pa_scalar_dense_kv(
                        kv_gm, block_table_gm,
                        _PageTile(batch_idx, kv_half_idx, chunk, valid_kv_length, stream_kv_tile_idx),
                        ori_kv_start_row, page_size, page_stride_elements, block_table_width)
                elif cbd.const_expr(not self.pa_scalar):
                    self.copy_in_pa_offsets(
                        kv_gm, kv_byte_offsets_gm, query_row_idx, kv_half_idx, chunk, valid_kv_length,
                        stream_kv_tile_idx, pa_is_cmp)
                else:
                    self.vec0_block.copy_in_pa_scalar_sparse_kv(
                        kv_gm, sparse_indices_gm, block_table_gm, query_row_idx,
                        _PageTile(batch_idx, kv_half_idx, chunk, valid_kv_length, stream_kv_tile_idx),
                        sparse_index_stride, page_size, page_stride_elements, block_table_width)
            elif cbd.const_expr(self.dense_kv or (self.is_ori_dense and not pa_is_cmp)):
                self.vec0_block.copy_in_dense_kv(
                    kv_gm, kv_base_row, kv_half_idx, kv_len, chunk, valid_kv_length, stream_kv_tile_idx,
                    ori_kv_start_row)
            else:
                self.vec0_block.copy_in_sparse_kv(
                    kv_gm, kv_base_row, global_tile, kv_half_idx, kv_len, chunk, valid_kv_length,
                    stream_kv_tile_idx, indices_read)
            if is_full_vec0_tile:
                # Complete tiles retain the original constant16-row VF, with no tail clamps.
                self.vec0_block.convert_kv_nd_to_nz_full()
            else:
                fragment_rows = (
                    valid_kv_length
                    - stream_kv_tile_idx * _BASE_TILE_SIZE
                    - kv_half_idx * _KV_ROWS_PER_HALF
                    - chunk * rows_per_fragment)
                fragment_rows = scalar_select(fragment_rows > 0, min(fragment_rows, rows_per_fragment), 0)
                self.vec0_block.convert_kv_nd_to_nz_tail(fragment_rows)
            source = view_padded_nz_columns(
                self.buffer_storage.kv_out_ub, _HEAD_DIM, rows_per_fragment, self.buffer_storage.gather_nz_pitch)
            # One Vector publishes both L1 slots. Each batch owns 64 KV rows.
            if cbd.const_expr(kv_half_idx == 0):
                target_l1 = kv_lower_rows_l1_write
            else:
                target_l1 = kv_upper_rows_l1_write
            target = cbd.tile_slice(target_l1.view(32, 1024), (32, rows_per_fragment * _NZ_ROW), (0, chunk))
            cbd.mem_copy(target, source)

    @cbd.jit
    def process_vector(
        self, kv_streams, kv_lengths, query_schedule, kv_prefixes, sinks_gm, attention_out_gm, softmax_lse_gm,
        const_info):
        """Follow the metadata query order and drain pending Vector stages at the end of the assigned range."""
        (
            ori_kv_gm, cmp_kv_gm, ori_sparse_indices_gm, cmp_sparse_indices_gm, ori_block_table_gm,
            cmp_block_table_gm, ori_kv_byte_offsets_gm, cmp_kv_byte_offsets_gm) = kv_streams
        ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm, cmp_residual_kv_gm = (
            kv_lengths)
        metadata_gm, seqused_q_gm, cu_seqlens_q = query_schedule
        cu_seqlens_ori_kv, cu_seqlens_cmp_kv = kv_prefixes
        valid_head_count = self.head_count
        self.vector_block.init_no_sink_buffer()
        if const_info.has_sink:
            cbd.mem_copy(
                self.buffer_storage.sinks_ub[0:valid_head_count,],
                sinks_gm[self.head_start : self.head_start + valid_head_count,])
        self.vector_block.init_empty_output_buffers(const_info.return_softmax_lse)
        if cbd.const_expr(self.batch_consistency and self.use_fd and not self.is_ori_dense):
            if const_info.whole_queries == 0 and const_info.has_ori_topk_length:
                self.clear_sparse_tail(metadata_gm, const_info, attention_out_gm, softmax_lse_gm)
        if cbd.const_expr(self.local_pa_cmp):
            with cbd.vf(mode="simd"):
                mask = reg.full_mask(elem_bits=_I32_BITS)
                zero = reg.vdups(0, cbd.dtypes.int32, mask=mask)
                reg.vstore(self.local_cmp_indices, 0, zero, mask)
                reg.vstore(self.local_cmp_indices, _KV_ROWS_PER_HALF, zero, mask)
        if cbd.const_expr(not self.cube_loads_kv):
            self.vec0_block.init_vec0_buffers()
        # Preserve the original zero-filled history without changing any stage.
        # A full turn leaves the write slot unchanged and avoids negative taps.
        for _ in cbd.range_constexpr(_PIPELINE_SLOTS):
            run_info_delay_slot = cbd.dtypes.uint64(self.run_info_delay_clock[0]) % _PIPELINE_SLOTS
            self.run_info_delay_active_query_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_query_row_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_kv_tile_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_valid_kv_length[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_block_start[run_info_delay_slot] = cbd.dtypes.int64(0)
            self.run_info_delay_kv_tile_count[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_prior_query_tile_count[run_info_delay_slot] = cbd.dtypes.int64(
                cbd.dtypes.int64(0))
            self.run_info_delay_stream_kv_tile_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_batch_idx[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_ori_kv_base_row[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_cmp_kv_base_row[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_ori_kv_length[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_cmp_kv_length[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_ori_kv_start_row[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_is_cmp[run_info_delay_slot] = cbd.dtypes.int64(cbd.dtypes.int64(0))
            self.run_info_delay_clock[0] = self.run_info_delay_clock[0] + 1
        active_query_idx = cbd.dtypes.int64(0)
        metadata_task_count = get_metadata_task_count(
            metadata_gm, cu_seqlens_q, const_info, self.fd_end, self.use_metadata, self.packed_hca,
            self.whole_hca_queries, self.stripe_queries, self.paired_stripes, self.long_hca)
        metadata_task_idx = cbd.dtypes.int64(0)
        query_row_idx = cbd.dtypes.int64(0)
        prior_query_tile_count = cbd.dtypes.int64(0)
        pipeline_tick = cbd.dtypes.int64(0)
        active_query_count = cbd.dtypes.int64(0)
        if cbd.const_expr(self.contiguous_dense or self.local_pa_cmp):
            indices_read = ori_sparse_indices_gm
        else:
            indices_read = self.buffer_storage.sparse_indices_ub_ring.next_read()
        if cbd.const_expr(self.cube_loads_kv):
            kv_lower_rows_l1_write = attention_out_gm
            kv_upper_rows_l1_write = attention_out_gm
        else:
            kv_lower_rows_l1_write = self.buffer_storage.kv_l1_rings[0].next_write()
            kv_upper_rows_l1_write = self.buffer_storage.kv_l1_rings[1].next_write()
        # One final iteration drains pending Vector stages after this metadata range.
        for _ in range(metadata_task_count + 1):
            is_draining = metadata_task_idx >= metadata_task_count
            ori_valid_kv_length = cbd.dtypes.int64(0)
            cmp_valid_kv_length = cbd.dtypes.int64(0)
            ori_tile_count = cbd.dtypes.int64(0)
            kv_tile_count = cbd.dtypes.int64(0)
            batch_idx = cbd.dtypes.int64(0)
            ori_kv_base_row = cbd.dtypes.int64(0)
            cmp_kv_base_row = cbd.dtypes.int64(0)
            ori_kv_length = cbd.dtypes.int64(0)
            cmp_kv_length = cbd.dtypes.int64(0)
            ori_kv_start_row = cbd.dtypes.int64(0)
            # Empty rows do not advance the delay line.  If this core processed
            # any nonempty row, a fixed five ticks are therefore required to flush
            # Gather, Softmax, and Update after all assigned rows have been visited.
            steps = scalar_select(active_query_count > 0, cbd.dtypes.int64(_PIPELINE_SLOTS), cbd.dtypes.int64(0))
            is_empty_query = cbd.dtypes.int64(0)
            if not is_draining:
                (query_row_idx, batch_idx, query_seq_idx, valid_query_count, _context_found) = (
                    get_metadata_task_context(
                        _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q), const_info,
                        _TaskPosition(metadata_task_idx, self.fd_end), self.use_metadata, self.packed_hca,
                        self.whole_hca_queries, self.stripe_queries, self.paired_stripes, self.long_hca))
                if _context_found != 0 and query_seq_idx < valid_query_count:
                    (
                        ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length, ori_kv_start_row,
                        ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count,
                        kv_tile_count) = calc_sparse_query_kv_lengths(
                        _KvLengths(
                            ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                            cmp_residual_kv_gm),
                        _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), const_info,
                        _QueryPosition(query_row_idx, batch_idx, query_seq_idx, valid_query_count),
                        self.dense_kv, self.cmp_tile_rows, self.long_hca)
                if cbd.const_expr(self.packed_hca):
                    if self.fd_slot_for_row(query_row_idx) < 0 and can_pack_short_cmp(
                        self.merge_short_cmp, ori_valid_kv_length, cmp_valid_kv_length, self.hca_cmp_rows):
                        kv_tile_count = cbd.dtypes.int64(1)
                is_empty_query = scalar_select(
                    ori_valid_kv_length == 0,
                    scalar_select(cmp_valid_kv_length == 0, cbd.dtypes.int64(1), cbd.dtypes.int64(0)),
                    cbd.dtypes.int64(0))
                if ori_valid_kv_length == 0 and cmp_valid_kv_length == 0:
                    self.vector_block.copy_out_empty_query(
                        attention_out_gm, softmax_lse_gm, const_info, query_row_idx, self.head_start,
                        valid_head_count)
                segment_begin = scalar_select(metadata_task_idx == 0, self.fd_start, 0)
                segment_end = kv_tile_count
                if metadata_task_idx + 1 == metadata_task_count and self.fd_end > 0:
                    segment_end = min(segment_end, self.fd_end)
                kv_tile_count = max(cbd.dtypes.int64(0), segment_end - segment_begin)
                steps = kv_tile_count
            for step in range(steps):
                kv_tile_idx = scalar_select(is_draining, -1, step)
                kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read = self.process_vector_step(
                    _KvStreams(
                        ori_kv_gm, cmp_kv_gm, ori_sparse_indices_gm, cmp_sparse_indices_gm, ori_block_table_gm,
                        cmp_block_table_gm, ori_kv_byte_offsets_gm, cmp_kv_byte_offsets_gm),
                    _Outputs(attention_out_gm, softmax_lse_gm), const_info,
                    _PipelinePosition(pipeline_tick, active_query_idx, query_row_idx, kv_tile_idx),
                    _TileCounts(
                        ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count, kv_tile_count,
                        prior_query_tile_count),
                    _KvRegion(
                        batch_idx, ori_kv_base_row, cmp_kv_base_row, ori_kv_length, cmp_kv_length,
                        ori_kv_start_row),
                    valid_head_count,
                    _PipelineBuffers(kv_lower_rows_l1_write, kv_upper_rows_l1_write, indices_read))
                pipeline_tick = pipeline_tick + 1
            if not is_draining:
                prior_query_tile_count = prior_query_tile_count + kv_tile_count
                active_query_id = scalar_select(is_empty_query == 0, cbd.dtypes.int64(1), cbd.dtypes.int64(0))
                active_query_idx = active_query_idx + active_query_id
                active_query_count = active_query_count + active_query_id
            metadata_task_idx = metadata_task_idx + 1

    @cbd.jit
    def process_bmm1(self, active_query_idx, lower, upper, query_heads_l1, rows, is_ori):
        if cbd.const_expr(self.cube_loads_ori):
            if is_ori:
                self.process_bmm1_impl(
                    active_query_idx, self.buffer_storage.ori_lower_l1, self.buffer_storage.ori_upper_l1,
                    query_heads_l1, rows)
            else:
                self.process_bmm1_impl(active_query_idx, lower, upper, query_heads_l1, rows)
        else:
            self.process_bmm1_impl(active_query_idx, lower, upper, query_heads_l1, rows)

    @cbd.jit
    def process_bmm1_impl(self, active_query_idx, kv_lower_rows_l1, kv_upper_rows_l1, query_heads_l1_wide, rows):
        aligned_rows = (rows + 15) // 16 * 16
        score = self.cube_block.iterate_bmm1_tail(
            active_query_idx, kv_lower_rows_l1, kv_upper_rows_l1, query_heads_l1_wide, aligned_rows, rows)
        target = self.buffer_storage.get_next_bmm1_res_ub(True)
        cbd.mem_copy(
            target[0 : self.buffer_storage.query_head_tile_size, 0:rows], score,
            options=cbd.copy_options(unit_flag=3))

    @cbd.jit
    def process_bmm2(self, kv_tile_idx, lower, upper, rows, is_ori):
        if cbd.const_expr(self.cube_loads_ori):
            if is_ori:
                self.process_bmm2_impl(
                    kv_tile_idx, self.buffer_storage.ori_lower_l1, self.buffer_storage.ori_upper_l1, rows)
            else:
                self.process_bmm2_impl(kv_tile_idx, lower, upper, rows)
        else:
            self.process_bmm2_impl(kv_tile_idx, lower, upper, rows)

    @cbd.jit
    def process_bmm2_impl(self, kv_tile_idx, kv_lower_rows_l1, kv_upper_rows_l1, rows):
        bmm2_a_l1 = self.buffer_storage.cross_core_rings["bmm2_a_l1_ring"].next_read()
        (attention_acc_lower_d_ub, bmm2_res_lower_d_ub, attention_acc_upper_d_ub, bmm2_res_upper_d_ub) = (
            self.buffer_storage.get_next_bmm2_res_ub_buffers(True))
        if cbd.const_expr(self.contiguous_dense):
            self.cube_block.iterate_bmm2_dense(
                kv_tile_idx, (rows + 15) // 16 * 16, kv_lower_rows_l1, bmm2_a_l1, attention_acc_lower_d_ub,
                bmm2_res_lower_d_ub)
        else:
            self.cube_block.iterate_bmm2_tail(
                kv_tile_idx, (rows + 15) // 16 * 16, kv_lower_rows_l1, kv_upper_rows_l1, bmm2_a_l1,
                attention_acc_lower_d_ub, bmm2_res_lower_d_ub, attention_acc_upper_d_ub, bmm2_res_upper_d_ub)

    @cbd.jit
    def zero_kv_mmad_tail(self, half, valid_rows, capacity=_KV_ROWS_PER_HALF):
        # PV consumes an integral K16 even for a partial GM-to-L1 copy. A
        # zero probability still propagates a NaN from an unwritten V row.
        remainder = valid_rows % _NZ_ROW
        if remainder != 0:
            padding = _NZ_ROW - remainder
            # Each D16 plane is 64 rows deep. One DMA block is one D16 row.
            cbd.ops.memcpy.cube_fill_l1_zero(
                half, offset_elems=valid_rows * _NZ_ROW, repeat=_HEAD_DIM // _NZ_ROW, blk_num=padding,
                dst_gap=capacity - padding)

    @cbd.jit
    def copy_dense_kv_to_l1(self, kv_gm, first_row, rows, lower, upper):
        if cbd.const_expr(self.contiguous_dense):
            source = kv_gm.view(cbd.dtypes.uint64(kv_gm.shape[0]) // _HEAD_DIM, _HEAD_DIM)
            cbd.mem_copy(
                lower[0:rows, None], source[first_row : first_row + rows, None],
                options=cbd.copy_options(l2_cache_ctl=1))
            self.zero_kv_mmad_tail(lower, rows, self.buffer_storage.kv_tile_rows)
            return
        lower_rows = min(rows, _KV_ROWS_PER_HALF)
        upper_rows = rows - lower_rows
        source = kv_gm.view(cbd.dtypes.uint64(kv_gm.shape[0]) // _HEAD_DIM, _HEAD_DIM)
        cbd.mem_copy(
            view_nz(lower, _KV_ROWS_PER_HALF, _HEAD_DIM)[0:lower_rows, None],
            source[first_row : first_row + lower_rows, None], options=cbd.copy_options(l2_cache_ctl=1))
        self.zero_kv_mmad_tail(lower, lower_rows)
        if upper_rows > 0:
            upper_first = first_row + _KV_ROWS_PER_HALF
            cbd.mem_copy(
                view_nz(upper, _KV_ROWS_PER_HALF, _HEAD_DIM)[0:upper_rows, None],
                source[upper_first : upper_first + upper_rows, None], options=cbd.copy_options(l2_cache_ctl=1))

            self.zero_kv_mmad_tail(upper, upper_rows)

    @cbd.jit
    def copy_rolling_ori_to_l1(self, ori_gm, first_row, batch, slot, lower, upper, rows):
        """Refill shifted rows only when consecutive windows belong to the same batch."""
        # QK and PV consume the same row order. A full ORI tile may therefore
        # keep a circular row order while each of the two Cube L1 slots ages.
        previous = self.rolling_first[slot]
        origin = self.rolling_origin[slot]
        previous_batch = self.rolling_batch[slot]
        self.rolling_first[slot] = cbd.dtypes.int64(-1)
        if rows == _BASE_TILE_SIZE:
            delta = first_row - previous
            same_batch = previous >= 0 and previous_batch == batch
            if same_batch and delta > 0 and delta <= 8:
                source = ori_gm.view(cbd.dtypes.uint64(ori_gm.shape[0]) // _HEAD_DIM, _HEAD_DIM)
                refill = previous + _BASE_TILE_SIZE
                cursor = (refill - origin) % _BASE_TILE_SIZE
                count = min(delta, _BASE_TILE_SIZE - cursor)
                cbd.mem_copy(
                    lower[cursor : cursor + count, None], source[refill : refill + count, None],
                    options=cbd.copy_options(l2_cache_ctl=1))
                if count < delta:
                    remain = delta - count
                    cbd.mem_copy(
                        lower[0:remain, None], source[refill + count : refill + delta, None],
                        options=cbd.copy_options(l2_cache_ctl=1))
            else:
                self.copy_dense_kv_to_l1(ori_gm, first_row, rows, lower, upper)
                origin = first_row
            self.rolling_first[slot] = first_row
            self.rolling_origin[slot] = origin
            self.rolling_batch[slot] = batch
        else:
            self.copy_dense_kv_to_l1(ori_gm, first_row, rows, lower, upper)

    @cbd.jit
    def copy_pa_kv_half_to_l1(self, kv_gm, block_table, table_base, page_size, page_stride, first_row, rows, dst):
        target = view_nz(dst, _KV_ROWS_PER_HALF, _HEAD_DIM)
        copied = cbd.dtypes.int64(0)
        while copied < rows:
            logical = first_row + copied
            in_page = logical % page_size
            page = cbd.dtypes.int64(block_table[table_base + logical // page_size])
            count = min(rows - copied, page_size - in_page)
            offset = page * page_stride + in_page * _HEAD_DIM
            cbd.mem_copy(
                target[copied : copied + count, None],
                kv_gm[offset : offset + count * _HEAD_DIM,].view(count, _HEAD_DIM),
                options=cbd.copy_options(
                    l2_cache_ctl=_KV_COPY_L2_CACHE_CONTROL
                    if self.cube_loads_pa and not self.single_tile_swa
                    else 1))
            copied = copied + count
        self.zero_kv_mmad_tail(dst, rows)

    @cbd.jit
    def copy_pa_kv_to_l1(
        self, kv_gm, block_table, batch, page_size, page_stride, block_table_width, first_row, rows, lower, upper):
        table_base = batch * cbd.dtypes.int64(block_table_width)
        page_size = cbd.dtypes.int64(page_size)
        lower_rows = min(rows, _KV_ROWS_PER_HALF)
        self.copy_pa_kv_half_to_l1(
            kv_gm, block_table, table_base, page_size, page_stride, first_row, lower_rows, lower)
        if rows > _KV_ROWS_PER_HALF:
            self.copy_pa_kv_half_to_l1(
                kv_gm, block_table, table_base, page_size, page_stride, first_row + _KV_ROWS_PER_HALF,
                rows - _KV_ROWS_PER_HALF, upper)

    @cbd.jit
    def copy_pa_window_to_l1(self, kv_gm, block_table, batch, first, rows, slot, lower, upper, const_info):
        """Resolve logical page boundaries before copying a sliding window to L1."""
        # A full, unmasked tile may retain its circular row order: QK and PV
        # see the same permutation. Partial tiles must keep logical row order.
        previous = self.pa_first[slot]
        origin = self.pa_origin[slot]
        delta = first - previous
        reuse = (
            previous >= 0
            and self.pa_batch[slot] == batch
            and rows == _BASE_TILE_SIZE
            and delta > 0
            and delta <= 8
            and const_info.ori_mask_mode == _MASK_SLIDING_WINDOW)
        if cbd.const_expr(self.batch_consistency):
            # A wrapped PA window would permute the deterministic reduction order.
            self.copy_pa_kv_to_l1(
                kv_gm, block_table, batch, const_info.ori_page_size, const_info.ori_page_stride_elems,
                const_info.ori_block_table_width, first, rows, lower, upper)
            self.pa_origin[slot] = first
        elif reuse:
            # Refill only the evicted rows, including a half-tile or ring wrap.
            size = cbd.dtypes.int64(const_info.ori_page_size)
            table = batch * cbd.dtypes.int64(const_info.ori_block_table_width)
            for i in range(delta):
                logical = previous + _BASE_TILE_SIZE + i
                pos = (logical - origin) % _BASE_TILE_SIZE
                page = cbd.dtypes.int64(block_table[table + logical // size])
                start = page * const_info.ori_page_stride_elems + (logical % size) * _HEAD_DIM
                row = pos % _KV_ROWS_PER_HALF
                if pos < _KV_ROWS_PER_HALF:
                    cbd.mem_copy(
                        view_nz(lower, _KV_ROWS_PER_HALF, _HEAD_DIM)[row : row + 1, None],
                        kv_gm[start : start + _HEAD_DIM].view(1, _HEAD_DIM),
                        options=cbd.copy_options(
                            l2_cache_ctl=1 if self.single_tile_swa else _KV_COPY_L2_CACHE_CONTROL))
                else:
                    cbd.mem_copy(
                        view_nz(upper, _KV_ROWS_PER_HALF, _HEAD_DIM)[row : row + 1, None],
                        kv_gm[start : start + _HEAD_DIM].view(1, _HEAD_DIM),
                        options=cbd.copy_options(
                            l2_cache_ctl=1 if self.single_tile_swa else _KV_COPY_L2_CACHE_CONTROL))
        else:
            self.copy_pa_kv_to_l1(
                kv_gm, block_table, batch, const_info.ori_page_size, const_info.ori_page_stride_elems,
                const_info.ori_block_table_width, first, rows, lower, upper)
            self.pa_origin[slot] = first
        self.pa_first[slot] = scalar_select(rows == _BASE_TILE_SIZE, first, cbd.dtypes.int64(-1))
        self.pa_batch[slot] = batch
        self.pa_cmp_length[slot] = cbd.dtypes.int64(0)

    @cbd.jit
    def cube_kv_l1(self, kv_pair, kv_bases, cube_tile, cmp_halves, page_tables, batch, const_info):
        """Select the ORI or CMP tile and return both L1 halves for the current Cube operation."""
        ori_kv_gm, cmp_kv_gm = kv_pair
        ori_base, cmp_base, ori_begin = kv_bases
        query_row, tile, ori_tiles, ori_length, cmp_length = cube_tile
        next_cmp_lower, next_cmp_upper = cmp_halves
        ori_block_table_gm, cmp_block_table_gm = page_tables
        slot = cbd.dtypes.uint64(0)
        if cbd.const_expr(self.cube_loads_kv):
            if cbd.const_expr(self.contiguous_dense):
                lower = self.buffer_storage.dense_kv_l1_ring.next_write()
                upper = lower
                if cbd.const_expr(self.packed_hca):
                    slot = cbd.dtypes.uint64(self.rolling_clock[0]) % 2
                    self.rolling_clock[0] = self.rolling_clock[0] + 1
            else:
                lower, upper = self.buffer_storage.get_next_kv_l1_buffers(True)
                if cbd.const_expr(self.cube_loads_pa):
                    slot = cbd.dtypes.uint64(self.pa_clock[0]) % 2
                    self.pa_clock[0] = self.pa_clock[0] + 1
            if cbd.const_expr(self.use_metadata):
                tile = self.logical_kv_tile(query_row, tile)
            if tile < ori_tiles:
                offset = tile * _BASE_TILE_SIZE
                rows = min(ori_length - offset, _BASE_TILE_SIZE)
                if cbd.const_expr(self.cube_loads_pa):
                    self.copy_pa_window_to_l1(
                        ori_kv_gm, ori_block_table_gm, batch, ori_begin + offset, rows, slot, lower, upper,
                        const_info)
                else:
                    if cbd.const_expr(self.packed_hca):
                        if cbd.const_expr(self.single_tile_swa):
                            self.copy_rolling_ori_to_l1(
                                ori_kv_gm, ori_base + ori_begin + offset, batch, slot, lower, upper, rows)
                        elif self.merge_short_cmp != 0 and const_info.ori_mask_mode == 4:
                            self.copy_rolling_ori_to_l1(
                                ori_kv_gm, ori_base + ori_begin + offset, batch, slot, lower, upper, rows)
                        else:
                            self.copy_dense_kv_to_l1(ori_kv_gm, ori_base + ori_begin + offset, rows, lower, upper)
                    else:
                        self.copy_dense_kv_to_l1(ori_kv_gm, ori_base + ori_begin + offset, rows, lower, upper)
                    if cbd.const_expr(self.packed_hca):
                        if (
                            tile == 0
                            and self.fd_slot_for_row(query_row) < 0
                            and can_pack_short_cmp(
                                self.merge_short_cmp, ori_length, cmp_length, self.hca_cmp_rows)):
                            same_prefix = False
                            if cbd.const_expr(self.wider_hca and not self.long_hca):
                                same_prefix = (
                                    self.cached_cmp_base[slot] == cmp_base
                                    and self.cached_cmp_length[slot] == cmp_length)
                            if not same_prefix:
                                cmp = cmp_kv_gm.view(
                                    cbd.dtypes.uint64(cmp_kv_gm.shape[0]) // _HEAD_DIM, _HEAD_DIM)
                                cbd.mem_copy(
                                    lower[_BASE_TILE_SIZE : _BASE_TILE_SIZE + cmp_length, None],
                                    cmp[cmp_base : cmp_base + cmp_length, None],
                                    options=cbd.copy_options(l2_cache_ctl=1))
                                self.zero_kv_mmad_tail(
                                    lower, _BASE_TILE_SIZE + cmp_length, self.buffer_storage.kv_tile_rows)
                                if cbd.const_expr(self.wider_hca and not self.long_hca):
                                    self.cached_cmp_base[slot] = cmp_base
                                    self.cached_cmp_length[slot] = cmp_length
            else:
                if cbd.const_expr(self.packed_hca):
                    # CMP-only tiles reuse this slot for a different KV view.
                    self.rolling_first[slot] = cbd.dtypes.int64(-1)
                    if cbd.const_expr(self.wider_hca and not self.long_hca):
                        self.cached_cmp_length[slot] = cbd.dtypes.int64(0)
                offset = (tile - ori_tiles) * self.cmp_tile_rows
                rows = min(cmp_length - offset, self.cmp_tile_rows)
                if cbd.const_expr(self.cube_loads_pa):
                    # Only the exact first CMP prefix, including its zero tail,
                    # can be retained. Any other tile invalidates that prefix.
                    if offset != 0 or self.pa_batch[slot] != batch or self.pa_cmp_length[slot] != rows:
                        self.copy_pa_kv_to_l1(
                            cmp_kv_gm, cmp_block_table_gm, batch, const_info.cmp_page_size,
                            const_info.cmp_page_stride_elems, const_info.cmp_block_table_width, offset, rows,
                            lower, upper)
                    self.pa_first[slot] = cbd.dtypes.int64(-1)
                    self.pa_batch[slot] = batch
                    self.pa_cmp_length[slot] = scalar_select(offset == 0, rows, cbd.dtypes.int64(0))
                else:
                    self.copy_dense_kv_to_l1(cmp_kv_gm, cmp_base + offset, rows, lower, upper)
            return lower, upper, next_cmp_lower, next_cmp_upper
        if cbd.const_expr(self.cube_loads_ori):
            # The Cube-only ORI buffer never becomes a CMP ring alias.
            lower, upper = next_cmp_lower, next_cmp_upper
            logical_tile = self.logical_kv_tile(query_row, tile)
            if logical_tile < ori_tiles:
                offset = logical_tile * _BASE_TILE_SIZE
                rows = min(ori_length - offset, _BASE_TILE_SIZE)
                ori_lower = self.buffer_storage.ori_lower_l1
                ori_upper = self.buffer_storage.ori_upper_l1
                if cbd.const_expr(self.kv_mode == _KV_MODE_PA):
                    self.copy_pa_kv_to_l1(
                        ori_kv_gm, ori_block_table_gm, batch, const_info.ori_page_size,
                        const_info.ori_page_stride_elems, const_info.ori_block_table_width, ori_begin + offset,
                        rows, ori_lower, ori_upper)
                else:
                    self.copy_dense_kv_to_l1(ori_kv_gm, ori_base + ori_begin + offset, rows, ori_lower, ori_upper)
            else:
                next_cmp_lower, next_cmp_upper = self.buffer_storage.get_next_kv_l1_buffers(False)
            return lower, upper, next_cmp_lower, next_cmp_upper
        lower, upper = self.buffer_storage.get_next_kv_l1_buffers(False)
        return lower, upper, next_cmp_lower, next_cmp_upper

    @cbd.jit
    def logical_kv_tile(self, row, tile):
        if cbd.const_expr(not self.use_fd):
            return tile
        return tile + scalar_select(row == self.fd_first_row, self.fd_start, 0)

    @cbd.jit
    def load_long_tile(self, target, ori, cmp, first_ori, first_cmp, ori_rows, tile, rows):
        # Form a contiguous tile in the logical ORI || CMP sequence.
        split = _HEAD_DIM
        start = tile * self.cmp_tile_rows
        front = min(rows, max(0, ori_rows - start))
        if front > 0:
            source_ori = ori.view(cbd.dtypes.uint64(ori.shape[0]) // _HEAD_DIM, _HEAD_DIM)
            offset_ori = first_ori + start
            cbd.mem_copy(
                target[0:front, None], source_ori[offset_ori : offset_ori + front, None],
                options=cbd.copy_options(l2_cache_ctl=1))
        if rows > front:
            source_cmp = cmp.view(cbd.dtypes.uint64(cmp.shape[0]) // _HEAD_DIM, _HEAD_DIM)
            offset_cmp = first_cmp + start + front - ori_rows
            cbd.mem_copy(
                target[front:rows, None], source_cmp[offset_cmp : offset_cmp + rows - front, None],
                options=cbd.copy_options(l2_cache_ctl=1))
        remainder = rows % _NZ_ROW
        if remainder != 0:
            padding = _NZ_ROW - remainder
            cbd.ops.memcpy.cube_fill_l1_zero(
                target, offset_elems=rows * _NZ_ROW, repeat=split // _NZ_ROW, blk_num=padding,
                dst_gap=self.cmp_tile_rows - padding)

    @cbd.jit
    def long_qk(self, q_l1, kv_l1, rows):
        cbd.ops.cube.set_mmad_direction("m")
        storage = self.buffer_storage
        width = storage.matmul_d_slice
        heads = self.query_head_tile_size
        aligned = (rows + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        score = view_nz(storage.bmm1_res_l0c, heads, rows)
        for part in cbd.range_constexpr(_HEAD_DIM // width):
            q_col = part * width
            kv_col = part * width
            a = storage.l0a_ring.next_write()
            b = storage.l0b_ring.next_write()
            cbd.mem_copy(view_nz(a, heads, width), q_l1[None, q_col : q_col + width])
            cbd.mem_copy(
                get_bmm1_tail_operand(b, aligned, aligned, 0, width), kv_l1[0:aligned, kv_col : kv_col + width])
            score = cbd.matmul(
                score, view_nz(a, heads, width), view_nz(b, rows, width), init=q_col == 0, unit_flag=0)
        dst = storage.get_next_bmm1_res_ub(True)
        cbd.mem_copy(dst[0:heads, 0:rows], score)

    @cbd.jit
    def long_pv(self, tile, rows, kv):
        cbd.ops.cube.set_mmad_direction("n")
        storage = self.buffer_storage
        p = storage.cross_core_rings["bmm2_a_l1_ring"].next_read()
        width = storage.matmul_d_slice
        heads = self.query_head_tile_size
        aligned = (rows + _NZ_ROW - 1) // _NZ_ROW * _NZ_ROW
        a = storage.l0a_ring.next_write()
        cbd.mem_copy(view_nz(a, heads, aligned), view_nz(p, heads, aligned))
        result = storage.bmm2_res_l0c_ring.next_write()
        for part in cbd.range_constexpr(_HEAD_DIM // width):
            col = part * width
            b = storage.l0b_ring.next_write()
            cbd.mem_copy(view_nz(b, width, aligned), kv[0:aligned, col : col + width].permute(1, 0))
            cbd.matmul(
                cbd.from_tensor(
                    result, layout=cbd.make_layout((heads, width)), offset=col * heads * _F32_BYTES,
                    data_format="nz"),
                view_nz(a, heads, aligned), view_nz(b, width, aligned), init=True, unit_flag=0)
        # Claim the Vector landing slot only when the result is ready.
        acc, pv, acc_alias, pv_alias = storage.get_next_bmm2_res_ub_buffers(True)
        if tile == 0:
            cbd.mem_copy(acc, result)
        else:
            cbd.mem_copy(pv, result)

    @cbd.jit
    def long_query(self, q_l1, ori, cmp, first_ori, first_cmp, ori_rows, cmp_rows, tiles):
        total = ori_rows + cmp_rows
        rows = min(total, self.cmp_tile_rows)
        current = self.buffer_storage.dense_kv_l1_ring.next_write()
        self.load_long_tile(current, ori, cmp, first_ori, first_cmp, ori_rows, 0, rows)
        nxt = self.buffer_storage.dense_kv_l1_ring.next_write()
        live = min(self.cmp_tile_rows, total - self.cmp_tile_rows)
        if tiles > 1:
            self.load_long_tile(nxt, ori, cmp, first_ori, first_cmp, ori_rows, 1, live)
        self.long_qk(q_l1, current, rows)
        for tile in range(tiles - 1):
            future = self.buffer_storage.dense_kv_l1_ring.next_write()
            count = min(self.cmp_tile_rows, total - (tile + 2) * self.cmp_tile_rows)
            if tile + 2 < tiles:
                self.load_long_tile(future, ori, cmp, first_ori, first_cmp, ori_rows, tile + 2, count)
            self.long_qk(q_l1, nxt, live)
            self.long_pv(tile, rows, current)
            current = nxt
            rows = live
            nxt = future
            live = count
        self.long_pv(tiles - 1, rows, current)

    @cbd.jit
    def process_cube(self, q, cube_sources, kv_lengths, query_schedule, kv_prefixes, const_info):
        """Issue QK and PV in metadata order, fetching dense rows directly into the assigned L1 slots."""
        ori_kv_gm, cmp_kv_gm, ori_block_table_gm, cmp_block_table_gm = cube_sources
        ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm, cmp_residual_kv_gm = (
            kv_lengths)
        metadata_gm, seqused_q_gm, cu_seqlens_q = query_schedule
        cu_seqlens_ori_kv, cu_seqlens_cmp_kv = kv_prefixes
        if cbd.const_expr(self.cube_loads_pa):
            self.pa_clock = cbd.Array(cbd.dtypes.int64, 1, init=[0])
            self.pa_batch = cbd.Array(cbd.dtypes.int64, 2, init=[-1, -1])
            self.pa_first = cbd.Array(cbd.dtypes.int64, 2, init=[-1, -1])
            self.pa_origin = cbd.Array(cbd.dtypes.int64, 2, init=[0, 0])
            self.pa_cmp_length = cbd.Array(cbd.dtypes.int64, 2, init=[0, 0])
        if cbd.const_expr(self.packed_hca):
            self.rolling_clock = cbd.Array(cbd.dtypes.int64, 1, init=[0])
            self.rolling_first = cbd.Array(cbd.dtypes.int64, 2, init=[-1, -1])
            self.rolling_origin = cbd.Array(cbd.dtypes.int64, 2, init=[0, 0])
            self.rolling_batch = cbd.Array(cbd.dtypes.int64, 2, init=[-1, -1])
            if cbd.const_expr(self.wider_hca and not self.long_hca):
                self.cached_cmp_base = cbd.Array(cbd.dtypes.int64, 2, init=[-1, -1])
                self.cached_cmp_length = cbd.Array(cbd.dtypes.int64, 2, init=[0, 0])
        metadata_task_count = get_metadata_task_count(
            metadata_gm, cu_seqlens_q, const_info, self.fd_end, self.use_metadata, self.packed_hca,
            self.whole_hca_queries, self.stripe_queries, self.paired_stripes, self.long_hca)
        metadata_task_idx = cbd.dtypes.int64(0)
        active_query_idx = cbd.dtypes.int64(0)
        if cbd.const_expr(self.long_hca):
            while metadata_task_idx < metadata_task_count:
                (
                    metadata_task_idx, query_row_idx, batch_idx, ori_base, cmp_base, _ori_kv_len, _cmp_kv_len,
                    ori_begin, ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count, kv_tile_count,
                    found) = get_next_nonempty_metadata_task(
                    _KvLengths(
                        ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                        cmp_residual_kv_gm),
                    _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q),
                    _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), const_info,
                    _TaskRange(metadata_task_idx, metadata_task_count, self.fd_start, self.fd_end),
                    _ScheduleMode(self.dense_kv, self.use_metadata, self.packed_hca),
                    _QueryPacking(self.merge_short_cmp, self.whole_hca_queries),
                    _TileOptions(
                        self.stripe_queries, self.paired_stripes, self.hca_cmp_rows, self.cmp_tile_rows,
                        self.long_hca))
                if found != 0:
                    query_l1 = self.cube_block.copy_q_gm_to_l1(
                        q, query_row_idx, active_query_idx, const_info.num_heads_q, self.head_start,
                        self.head_count, False)
                    self.long_query(
                        query_l1, ori_kv_gm, cmp_kv_gm, ori_base + ori_begin, cmp_base, ori_valid_kv_length,
                        cmp_valid_kv_length, kv_tile_count)
                    active_query_idx = active_query_idx + 1
                metadata_task_idx = metadata_task_idx + 1
            return
        (
            metadata_task_idx, query_row_idx, batch_idx, ori_base, cmp_base, _ori_kv_len, _cmp_kv_len,
            ori_begin, ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count, kv_tile_count,
            found) = get_next_nonempty_metadata_task(
            _KvLengths(
                ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm, cmp_residual_kv_gm),
            _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q),
            _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), const_info,
            _TaskRange(metadata_task_idx, metadata_task_count, self.fd_start, self.fd_end),
            _ScheduleMode(self.dense_kv, self.use_metadata, self.packed_hca),
            _QueryPacking(self.merge_short_cmp, self.whole_hca_queries),
            _TileOptions(
                self.stripe_queries, self.paired_stripes, self.hca_cmp_rows, self.cmp_tile_rows, self.long_hca))
        if found != 0:
            if cbd.const_expr(self.cube_loads_ori):
                next_cmp_lower, next_cmp_upper = self.buffer_storage.get_next_kv_l1_buffers(False)
            else:
                next_cmp_lower, next_cmp_upper = ori_kv_gm, ori_kv_gm
            current_q = self.cube_block.copy_q_gm_to_l1(
                q, query_row_idx, active_query_idx, const_info.num_heads_q, self.head_start, self.head_count,
                False)
            if cbd.const_expr(not self.contiguous_dense):
                self.cube_block.copy_q_gm_to_l1(
                    q, query_row_idx, active_query_idx, const_info.num_heads_q, self.head_start,
                    self.head_count, True)
            (kv_lower_rows_l1, kv_upper_rows_l1, next_cmp_lower, next_cmp_upper) = self.cube_kv_l1(
                _KvPair(ori_kv_gm, cmp_kv_gm), _KvBases(ori_base, cmp_base, ori_begin),
                _CubeTile(query_row_idx, 0, ori_tile_count, ori_valid_kv_length, cmp_valid_kv_length),
                _CmpHalves(next_cmp_lower, next_cmp_upper), _PageTables(ori_block_table_gm, cmp_block_table_gm),
                batch_idx, const_info)
            self.process_bmm1(
                active_query_idx, kv_lower_rows_l1, kv_upper_rows_l1, current_q,
                self.tile_kv_rows(query_row_idx, 0, ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count),
                self.logical_kv_tile(query_row_idx, 0) < ori_tile_count)
            has_current_query = cbd.dtypes.int64(1)
            while has_current_query != 0:
                next_q = current_q
                next_task_idx = metadata_task_idx + 1
                next_kv_tile_count = cbd.dtypes.int64(0)
                (
                    next_task_idx, next_query_row_idx, next_batch_idx, _next_ori_base, _next_cmp_base,
                    _next_ori_kv_len, _next_cmp_kv_len, _next_ori_begin, _next_ori_length, _next_cmp_length,
                    _next_ori_tile_count, next_kv_tile_count, next_found) = get_next_nonempty_metadata_task(
                    _KvLengths(
                        ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm,
                        cmp_residual_kv_gm),
                    _QuerySchedule(metadata_gm, seqused_q_gm, cu_seqlens_q),
                    _KvPrefixes(cu_seqlens_ori_kv, cu_seqlens_cmp_kv), const_info,
                    _TaskRange(next_task_idx, metadata_task_count, self.fd_start, self.fd_end),
                    _ScheduleMode(self.dense_kv, self.use_metadata, self.packed_hca),
                    _QueryPacking(self.merge_short_cmp, self.whole_hca_queries),
                    _TileOptions(
                        self.stripe_queries, self.paired_stripes, self.hca_cmp_rows, self.cmp_tile_rows,
                        self.long_hca))
                if next_found != 0:
                    # Prefetch the next query's first three D tiles while this query runs.
                    next_q = self.cube_block.copy_q_gm_to_l1(
                        q, next_query_row_idx, active_query_idx + 1, const_info.num_heads_q, self.head_start,
                        self.head_count, False)
                for kv_tile_idx in range(kv_tile_count - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (kv_lower_rows_l1, kv_upper_rows_l1)
                    prev_rows = self.tile_kv_rows(
                        query_row_idx, kv_tile_idx, ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count)
                    early_pv = cbd.dtypes.int64(0)
                    if cbd.const_expr(self.long_hca):
                        self.process_bmm2(
                            kv_tile_idx, previous_kv_lower_rows_l1, previous_kv_upper_rows_l1, prev_rows,
                            self.logical_kv_tile(query_row_idx, kv_tile_idx) < ori_tile_count)
                        early_pv = cbd.dtypes.int64(1)
                    if cbd.const_expr(self.cube_loads_ori):
                        early_pv = cbd.dtypes.int64(
                            self.logical_kv_tile(query_row_idx, kv_tile_idx + 1) < ori_tile_count)
                        if early_pv != 0:
                            self.process_bmm2(
                                kv_tile_idx, previous_kv_lower_rows_l1, previous_kv_upper_rows_l1, prev_rows,
                                self.logical_kv_tile(query_row_idx, kv_tile_idx) < ori_tile_count)
                    (kv_lower_rows_l1, kv_upper_rows_l1, next_cmp_lower, next_cmp_upper) = self.cube_kv_l1(
                        _KvPair(ori_kv_gm, cmp_kv_gm), _KvBases(ori_base, cmp_base, ori_begin),
                        _CubeTile(
                            query_row_idx, kv_tile_idx + 1, ori_tile_count, ori_valid_kv_length,
                            cmp_valid_kv_length),
                        _CmpHalves(next_cmp_lower, next_cmp_upper),
                        _PageTables(ori_block_table_gm, cmp_block_table_gm), batch_idx, const_info)
                    self.process_bmm1(
                        active_query_idx, kv_lower_rows_l1, kv_upper_rows_l1, current_q,
                        self.tile_kv_rows(
                            query_row_idx, kv_tile_idx + 1, ori_valid_kv_length, cmp_valid_kv_length,
                            ori_tile_count),
                        self.logical_kv_tile(query_row_idx, kv_tile_idx + 1) < ori_tile_count)
                    if early_pv == 0:
                        self.process_bmm2(
                            kv_tile_idx, previous_kv_lower_rows_l1, previous_kv_upper_rows_l1, prev_rows,
                            self.logical_kv_tile(query_row_idx, kv_tile_idx) < ori_tile_count)
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (kv_lower_rows_l1, kv_upper_rows_l1)
                last_tile = kv_tile_count - 1
                prev_rows = self.tile_kv_rows(
                    query_row_idx, last_tile, ori_valid_kv_length, cmp_valid_kv_length, ori_tile_count)
                early_pv = cbd.dtypes.int64(0)
                if cbd.const_expr(self.long_hca):
                    self.process_bmm2(
                        last_tile, previous_kv_lower_rows_l1, previous_kv_upper_rows_l1, prev_rows,
                        self.logical_kv_tile(query_row_idx, last_tile) < ori_tile_count)
                    early_pv = cbd.dtypes.int64(1)
                if cbd.const_expr(self.cube_loads_ori):
                    if next_found != 0:
                        early_pv = cbd.dtypes.int64(
                            self.logical_kv_tile(query_row_idx, last_tile) < ori_tile_count
                            and self.logical_kv_tile(next_query_row_idx, 0) < _next_ori_tile_count)
                    if early_pv != 0:
                        self.process_bmm2(
                            last_tile, previous_kv_lower_rows_l1, previous_kv_upper_rows_l1, prev_rows,
                            self.logical_kv_tile(query_row_idx, last_tile) < ori_tile_count)
                if next_found != 0:
                    if cbd.const_expr(not self.contiguous_dense):
                        self.cube_block.copy_q_gm_to_l1(
                            q, next_query_row_idx, active_query_idx + 1, const_info.num_heads_q,
                            self.head_start, self.head_count, True)
                    (kv_lower_rows_l1, kv_upper_rows_l1, next_cmp_lower, next_cmp_upper) = self.cube_kv_l1(
                        _KvPair(ori_kv_gm, cmp_kv_gm),
                        _KvBases(_next_ori_base, _next_cmp_base, _next_ori_begin),
                        _CubeTile(
                            next_query_row_idx, 0, _next_ori_tile_count, _next_ori_length, _next_cmp_length),
                        _CmpHalves(next_cmp_lower, next_cmp_upper),
                        _PageTables(ori_block_table_gm, cmp_block_table_gm), next_batch_idx, const_info)
                    self.process_bmm1(
                        active_query_idx + 1, kv_lower_rows_l1, kv_upper_rows_l1, next_q,
                        self.tile_kv_rows(
                            next_query_row_idx, 0, _next_ori_length, _next_cmp_length, _next_ori_tile_count),
                        self.logical_kv_tile(next_query_row_idx, 0) < _next_ori_tile_count)
                if early_pv == 0:
                    self.process_bmm2(
                        last_tile, previous_kv_lower_rows_l1, previous_kv_upper_rows_l1, prev_rows,
                        self.logical_kv_tile(query_row_idx, last_tile) < ori_tile_count)
                batch_idx = next_batch_idx
                ori_base = _next_ori_base
                cmp_base = _next_cmp_base
                ori_begin = _next_ori_begin
                ori_valid_kv_length = _next_ori_length
                cmp_valid_kv_length = _next_cmp_length
                ori_tile_count = _next_ori_tile_count
                kv_tile_count = next_kv_tile_count
                query_row_idx = next_query_row_idx
                metadata_task_idx = next_task_idx
                current_q = next_q
                active_query_idx = active_query_idx + 1
                has_current_query = next_found

    @cbd.jit
    def tile_kv_rows(self, row, tile, ori_length, cmp_length, ori_tiles):
        if cbd.const_expr(self.long_hca):
            return min(self.cmp_tile_rows, ori_length + cmp_length - tile * self.cmp_tile_rows)
        logical_tile = self.logical_kv_tile(row, tile)
        cmp = logical_tile >= ori_tiles
        stream_tile = scalar_select(cmp, logical_tile - ori_tiles, logical_tile)
        tile_rows = scalar_select(cmp, self.cmp_tile_rows, _BASE_TILE_SIZE)
        remaining = scalar_select(cmp, cmp_length, ori_length) - stream_tile * tile_rows
        rows = min(remaining, tile_rows)
        if cbd.const_expr(self.packed_hca):
            if (
                logical_tile == 0
                and self.fd_slot_for_row(row) < 0
                and can_pack_short_cmp(self.merge_short_cmp, ori_length, cmp_length, self.hca_cmp_rows)):
                rows += cmp_length
        return rows


_SHORT_LSE = 4
_PREFIX_TOKENS = 4
_PREFIX_LANES = 64
_PREFIX_TILE = _PREFIX_LANES * _HEAD_DIM


@cbd.kernel
class _ShortPrefixLse:
    """Refine narrow sparse rows on AIV. One lane owns one head throughout the FP32 reduction."""

    def __init__(self, dtype):
        self.dtype = dtype

    @cbd.jit
    def _prefix_count(self, indices, row, width, visible):
        """Count a valid prefix, stopping at a negative sentinel or the first ineligible fifth key."""
        end = min(visible, cbd.dtypes.int64(_PREFIX_TOKENS + 1))
        count = cbd.dtypes.int64(0)
        for i in range(end):
            if count == i and indices[row * width + i] >= 0:
                count = count + 1
        return count

    @cbd.jit
    def _load_keys(self, kv, indices, table, row, batch, first, count, base, info, cmp: cbd.Constexpr[bool]):
        """Resolve logical or physical indices with the original KV page stride and batch prefix."""
        width = info.cmp_sparse_index_width if cbd.const_expr(cmp) else info.ori_sparse_index_width
        page_size = info.cmp_page_size if cbd.const_expr(cmp) else info.ori_page_size
        stride = info.cmp_page_stride_elems if cbd.const_expr(cmp) else info.ori_page_stride_elems
        pages = info.cmp_block_table_width if cbd.const_expr(cmp) else info.ori_block_table_width
        for i in range(count):
            token = cbd.dtypes.int64(indices[row * width + i])
            src = (base + token) * _HEAD_DIM
            if info.kv_mode == _KV_MODE_PA:
                page = token // page_size
                if pages != 0:
                    page = max(cbd.dtypes.int64(0), cbd.dtypes.int64(table[batch * pages + page]))
                src = page * stride + token % page_size * _HEAD_DIM
            dst = (first + i) * _HEAD_DIM
            cbd.mem_copy(self.key[dst : dst + _HEAD_DIM,], kv[src : src + _HEAD_DIM,])

    @cbd.jit
    def _expand(self, dst, src, rows):
        with cbd.vf(mode="simd"):
            mask = reg.full_mask(elem_bits=32)
            for i in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(rows * 8), cbd.dtypes.int32(1), unroll=1):
                off = i * _PREFIX_LANES
                data = reg.vload_unpack(src, off, unpack_mode=reg.UnpackMode.B16_TO_B32)
                reg.vstore(dst, off, reg.vcast(data, cbd.dtypes.float32, mask=mask), mask)

    @cbd.jit
    def _product(self, key, column, offsets, mask):
        columns = reg.vadds(offsets, column, mask=mask)
        q = reg.vgather(self.q32, columns, mask=mask)
        k = reg.vload_broadcast(self.k32, key * _HEAD_DIM + column)
        return reg.vmul(q, k, mask=mask)

    @cbd.jit
    def _dot(self, key, count, mask):
        """Use four or eight column stripes. A singleton starts with a four-term scalar prologue."""
        offsets = reg.vmuls(reg.varange(0, cbd.dtypes.uint32), _HEAD_DIM, mask=mask)
        a = self._product(key, 0, offsets, mask)
        b = self._product(key, 1, offsets, mask)
        c = self._product(key, 2, offsets, mask)
        d = self._product(key, 3, offsets, mask)
        zero = reg.vdups(0.0, cbd.dtypes.float32)
        if count == 1:
            a = reg.vadd(reg.vadd(reg.vadd(a, b, mask=mask), c, mask=mask), d, mask=mask)
            b, c, d = zero, zero, zero
        if count == 2 or count == 3:
            e, f, g, h = zero, zero, zero, zero
            for j in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(512), cbd.dtypes.int32(8), unroll=1):
                if j != 0:
                    a = reg.vadd(a, self._product(key, j, offsets, mask), mask=mask)
                    b = reg.vadd(b, self._product(key, j + 1, offsets, mask), mask=mask)
                    c = reg.vadd(c, self._product(key, j + 2, offsets, mask), mask=mask)
                    d = reg.vadd(d, self._product(key, j + 3, offsets, mask), mask=mask)
                e = reg.vadd(e, self._product(key, j + 4, offsets, mask), mask=mask)
                f = reg.vadd(f, self._product(key, j + 5, offsets, mask), mask=mask)
                g = reg.vadd(g, self._product(key, j + 6, offsets, mask), mask=mask)
                h = reg.vadd(h, self._product(key, j + 7, offsets, mask), mask=mask)
            a, b = reg.vadd(a, e, mask=mask), reg.vadd(b, f, mask=mask)
            c, d = reg.vadd(c, g, mask=mask), reg.vadd(d, h, mask=mask)
        else:
            for j in cbd.range(cbd.dtypes.int32(4), cbd.dtypes.int32(512), cbd.dtypes.int32(4), unroll=1):
                a = reg.vadd(a, self._product(key, j, offsets, mask), mask=mask)
                b = reg.vadd(b, self._product(key, j + 1, offsets, mask), mask=mask)
                c = reg.vadd(c, self._product(key, j + 2, offsets, mask), mask=mask)
                d = reg.vadd(d, self._product(key, j + 3, offsets, mask), mask=mask)
        dot = reg.vadd(reg.vadd(a, c, mask=mask), reg.vadd(b, d, mask=mask), mask=mask)
        # Guard near cancellation with a compensated sum of the same FP32 products.
        total, error, bound = zero, zero, zero
        for j in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(512), cbd.dtypes.int32(1), unroll=1):
            x = self._product(key, j, offsets, mask)
            abs_x = reg.vabs(x, mask=mask)
            bound = reg.vadd(bound, abs_x, mask=mask)
            larger = reg.vge(reg.vabs(total, mask=mask), abs_x, mask=mask)
            hi = reg.vselect(total, x, cond_mask=larger)
            lo = reg.vselect(x, total, cond_mask=larger)
            total = reg.vadd(total, x, mask=mask)
            error = reg.vadd(error, reg.vadd(reg.vsub(hi, total, mask=mask), lo, mask=mask), mask=mask)
        small = reg.vle(reg.vabs(dot, mask=mask), reg.vmuls(bound, 512.0 / 8388608.0, mask=mask), mask=mask)
        return reg.vselect(reg.vadd(total, error, mask=mask), dot, cond_mask=small)

    @cbd.jit
    def _pair_lse(self, peak, other, value, mask):
        """Avoid cancellation for close scores using log(2) + log(cosh(gap/2))."""
        gap = reg.vabs(reg.vsub(peak, other, mask=mask), mask=mask)
        d = reg.vmuls(reg.vmins(gap, 0.5, mask=mask), 0.5, mask=mask)
        z = reg.vmul(d, d, mask=mask)
        poly = reg.vadds(reg.vmuls(z, 31.0 / 14175.0, mask=mask), -17.0 / 2520.0, mask=mask)
        poly = reg.vadds(reg.vmul(z, poly, mask=mask), 1.0 / 45.0, mask=mask)
        poly = reg.vadds(reg.vmul(z, poly, mask=mask), -1.0 / 12.0, mask=mask)
        poly = reg.vadds(reg.vmul(z, poly, mask=mask), 0.5, mask=mask)
        center = reg.vsub(reg.vadds(peak, 0.6931471805599453, mask=mask), d, mask=mask)
        stable = reg.vadd(center, reg.vmul(z, poly, mask=mask), mask=mask)
        return reg.vselect(stable, value, cond_mask=reg.vles(gap, 0.5, mask=mask))

    @cbd.jit
    def _reduce(self, count, heads, scale, has_sink):
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(heads, elem_bits=32)
            for i in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(count), cbd.dtypes.int32(1), unroll=1):
                score = reg.vmuls(self._dot(i, count, mask), scale, mask=mask)
                reg.vstore(self.logits, i * _PREFIX_LANES, score, mask)
        with cbd.vf(mode="simd"):
            mask, _ = reg.update_mask(heads, elem_bits=32)
            peak = reg.vload(self.logits, 0)
            bottom = peak
            for i in cbd.range(cbd.dtypes.int32(1), cbd.dtypes.int32(count), cbd.dtypes.int32(1), unroll=1):
                score = reg.vload(self.logits, i * _PREFIX_LANES)
                peak = reg.vmax(peak, score, mask=mask)
                bottom = reg.vmin(bottom, score, mask=mask)
            if has_sink != 0:
                sink = reg.vload(self.sink, 0)
                peak = reg.vmax(peak, sink, mask=mask)
                bottom = reg.vmin(bottom, sink, mask=mask)
            total = reg.vdups(0.0, cbd.dtypes.float32)
            for i in cbd.range(cbd.dtypes.int32(0), cbd.dtypes.int32(count), cbd.dtypes.int32(1), unroll=1):
                score = reg.vload(self.logits, i * _PREFIX_LANES)
                total = reg.vadd(total, reg.vexp_sub(score, peak, mask=mask), mask=mask)
            if has_sink != 0:
                total = reg.vadd(total, reg.vexp_sub(reg.vload(self.sink, 0), peak, mask=mask), mask=mask)
            value = reg.vadd(peak, reg.vlog(total, mask=mask), mask=mask)
            if count + has_sink == 2:
                value = self._pair_lse(peak, bottom, value, mask)
            reg.vstore(self.result, 0, value, mask)

    def __call__(
        self, q: cbd.Tensor, ori: cbd.Tensor, cmp: cbd.Tensor, oi: cbd.Tensor, ci: cbd.Tensor,
        ot: cbd.Tensor, ct: cbd.Tensor, olen: cbd.Tensor, clen: cbd.Tensor, ou: cbd.Tensor, cu: cbd.Tensor,
        residual: cbd.Tensor, used_q: cbd.Tensor, q_prefix: cbd.Tensor, op: cbd.Tensor, cp: cbd.Tensor,
        sinks: cbd.Tensor, lse: cbd.Tensor, info: HighPerfSmlaConstInfo):
        """Select valid keys with the main kernel's mask rules. Only overwrite rows of length one to four."""
        self.query = cbd.Buffer(cbd.MemLoc.UB, self.dtype, cbd.make_layout((_PREFIX_TILE,)))
        self.key = cbd.Buffer(cbd.MemLoc.UB, self.dtype, cbd.make_layout((_PREFIX_TOKENS * _HEAD_DIM,)))
        self.q32 = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((_PREFIX_TILE,)))
        self.k32 = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((_PREFIX_TOKENS * _HEAD_DIM,)))
        self.logits = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((_PREFIX_TOKENS * _PREFIX_LANES,)))
        self.sink = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((_PREFIX_LANES,)))
        self.result = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, cbd.make_layout((_PREFIX_LANES,)))
        for row in range(cbd.dtypes.int64(cbd.get_block_idx()), cbd.dtypes.int64(info.query_row_count),
                         cbd.dtypes.int64(cbd.get_block_num())):
            qr, batch, pos, length, found = _query_context_for_row(used_q, q_prefix, info, row)
            if pos < length:
                ob, cb, ol, cl, begin, ov, cv, otile, tiles = calc_sparse_query_kv_lengths(
                    _KvLengths(olen, clen, ou, cu, residual), _KvPrefixes(op, cp), info,
                    _QueryPosition(qr, batch, pos, length))
                no = self._prefix_count(oi, row, info.ori_sparse_index_width, ov)
                nc = self._prefix_count(ci, row, info.cmp_sparse_index_width, cv)
                count = no + nc
                if count > 0 and count <= _PREFIX_TOKENS:
                    self._load_keys(ori, oi, ot, row, batch, cbd.dtypes.int64(0), no, ob, info, False)
                    self._load_keys(cmp, ci, ct, row, batch, no, nc, cb, info, True)
                    self._expand(self.k32, self.key, count)
                    for start in range(0, info.num_heads_q, _PREFIX_LANES):
                        heads = min(cbd.dtypes.int32(_PREFIX_LANES), info.num_heads_q - start)
                        base = row * info.num_heads_q + start
                        size = heads * _HEAD_DIM
                        offset = base * _HEAD_DIM
                        cbd.mem_copy(self.query[0:size,], q[offset : offset + size,])
                        if info.has_sink != 0:
                            cbd.mem_copy(self.sink[0:heads,], sinks[start : start + heads,])
                        self._expand(self.q32, self.query, heads)
                        self._reduce(cbd.dtypes.int32(count), heads, info.softmax_scale, info.has_sink)
                        cbd.mem_copy(lse[base : base + heads,], self.result[0:heads,])


class HighPerfSparseFlashMlaLauncher:
    """Bind the flat tensor ABI and specialize the mixed Cube/Vector kernel for the selected layout."""

    def __init__(self, dtype):
        self.dtype = dtype

    @cbd.host
    def run(
        self, q: cbd.Tensor, ori_kv_gm: cbd.Tensor, cmp_kv_gm: cbd.Tensor, ori_sparse_indices_gm: cbd.Tensor,
        cmp_sparse_indices_gm: cbd.Tensor, ori_block_table_gm: cbd.Tensor, cmp_block_table_gm: cbd.Tensor,
        ori_kv_byte_offsets_gm: cbd.Tensor, cmp_kv_byte_offsets_gm: cbd.Tensor, ori_topk_length_gm: cbd.Tensor,
        cmp_topk_length_gm: cbd.Tensor, seqused_ori_kv_gm: cbd.Tensor, seqused_cmp_kv_gm: cbd.Tensor,
        cmp_residual_kv_gm: cbd.Tensor, metadata_gm: cbd.Tensor, seqused_q_gm: cbd.Tensor,
        cu_seqlens_q: cbd.Tensor, cu_seqlens_ori_kv: cbd.Tensor, cu_seqlens_cmp_kv: cbd.Tensor,
        sinks_gm: cbd.Tensor, attention_out_gm: cbd.Tensor, softmax_lse_gm: cbd.Tensor,
        const_info: HighPerfSmlaConstInfo, blocks: cbd.dtypes.int32, launch_mode: cbd.dtypes.int32,
        fd_workspace_gm: cbd.Tensor, batch_mode: cbd.Constexpr[int], kv_mode: cbd.Constexpr[int],
        is_ori_dense: cbd.Constexpr[bool], pa_scalar: cbd.Constexpr[bool],
        pa_offset_narrow: cbd.Constexpr[bool | None], batch_consistency: cbd.Constexpr[bool],
        dense_fd: cbd.Constexpr[bool], split_g_pa: cbd.Constexpr[bool], single_tile_swa: cbd.Constexpr[bool],
        wider_hca: cbd.Constexpr[bool], long_hca: cbd.Constexpr[bool], local_pa_cmp: cbd.Constexpr[bool]):
        """Bind runtime block counts separately from static specialization flags and launch the mixed kernel."""
        kernel_args = (
            q, ori_kv_gm, cmp_kv_gm, ori_sparse_indices_gm, cmp_sparse_indices_gm, ori_block_table_gm,
            cmp_block_table_gm, ori_kv_byte_offsets_gm, cmp_kv_byte_offsets_gm, ori_topk_length_gm,
            cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm, cmp_residual_kv_gm, metadata_gm,
            seqused_q_gm, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, sinks_gm, attention_out_gm,
            softmax_lse_gm, const_info, fd_workspace_gm)
        if cbd.const_expr(dense_fd):
            split_dense = SparseN64Kernel(
                _QUERY_HEAD_TILE_SIZE, self.dtype, batch_mode, kv_mode, True, pa_scalar, None, dense_kv=True,
                cube_loads_pa=pa_scalar, single_tile_swa=single_tile_swa, wider_hca=wider_hca,
                long_hca=long_hca, use_metadata=not long_hca, batch_consistency=batch_consistency)
            if cbd.const_expr(single_tile_swa and kv_mode == _KV_MODE_LINEAR):
                # Share the SWA host specialization. The smaller MMA M reduces
                # unused QK/PV rows while retaining the 128-token rolling window.
                if launch_mode <= _NZ_ROW:
                    narrow = SparseN64Kernel(
                        _NZ_ROW, self.dtype, batch_mode, kv_mode, True, pa_scalar, None, dense_kv=True,
                        single_tile_swa=True)
                    narrow[blocks](*kernel_args)
                elif launch_mode <= _SMALL_QUERY_HEAD_TILE_SIZE:
                    small = SparseN64Kernel(
                        _SMALL_QUERY_HEAD_TILE_SIZE, self.dtype, batch_mode, kv_mode, True, pa_scalar, None,
                        dense_kv=True, single_tile_swa=True)
                    small[blocks](*kernel_args)
                else:
                    split_dense[blocks](*kernel_args)
            else:
                split_dense[blocks](*kernel_args)
        else:
            sparse = SparseN64Kernel(
                _QUERY_HEAD_TILE_SIZE, self.dtype, batch_mode, kv_mode, is_ori_dense, pa_scalar,
                pa_offset_narrow, batch_consistency=batch_consistency, split_g_pa=split_g_pa,
                local_pa_cmp=local_pa_cmp)
            if cbd.const_expr(is_ori_dense and (kv_mode == _KV_MODE_LINEAR or pa_scalar)):
                if launch_mode == 1:
                    dense = SparseN64Kernel(
                        _QUERY_HEAD_TILE_SIZE, self.dtype, batch_mode, kv_mode, True, pa_scalar, None,
                        dense_kv=True, cube_loads_pa=pa_scalar, use_metadata=False,
                        batch_consistency=batch_consistency)
                    dense[blocks](*kernel_args)
                else:
                    if cbd.const_expr(
                        not batch_consistency and self.dtype == cbd.dtypes.bfloat16
                        and batch_mode == _BATCH_MODE_TND and kv_mode == _KV_MODE_LINEAR):
                        if launch_mode == 2:
                            striped = SparseN64Kernel(
                                _QUERY_HEAD_TILE_SIZE, self.dtype, batch_mode, kv_mode, is_ori_dense, pa_scalar,
                                pa_offset_narrow, use_metadata=False)
                            striped[blocks](*kernel_args)
                        elif launch_mode == 3:
                            paired = SparseN64Kernel(
                                _QUERY_HEAD_TILE_SIZE, self.dtype, batch_mode, kv_mode, is_ori_dense, pa_scalar,
                                pa_offset_narrow, use_metadata=False, paired_stripes=True)
                            paired[blocks](*kernel_args)
                        else:
                            sparse[blocks](*kernel_args)
                    else:
                        sparse[blocks](*kernel_args)
            else:
                sparse[blocks](*kernel_args)
            if cbd.const_expr(not is_ori_dense):
                if launch_mode == _SHORT_LSE:
                    refine = _ShortPrefixLse(self.dtype)
                    refine[blocks](
                        q, ori_kv_gm, cmp_kv_gm, ori_sparse_indices_gm, cmp_sparse_indices_gm, ori_block_table_gm,
                        cmp_block_table_gm, ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm,
                        seqused_cmp_kv_gm, cmp_residual_kv_gm, seqused_q_gm, cu_seqlens_q, cu_seqlens_ori_kv,
                        cu_seqlens_cmp_kv, sinks_gm, softmax_lse_gm, const_info)


def _sparse_n64_tensor_specs(storage_dtype):
    """Describe tensors in launch order, allowing an empty LSE output when it is disabled."""
    tensor_types = (
        ("q_numel", storage_dtype), ("ori_kv_numel", storage_dtype), ("cmp_numel", storage_dtype),
        ("ori_index_numel", cbd.dtypes.int32), ("cmp_index_numel", cbd.dtypes.int32),
        ("ori_block_table_numel", cbd.dtypes.int32), ("cmp_block_table_numel", cbd.dtypes.int32),
        ("ori_physical_numel", cbd.dtypes.int32), ("cmp_physical_numel", cbd.dtypes.int32),
        ("ori_length_numel", cbd.dtypes.int32), ("cmp_length_numel", cbd.dtypes.int32),
        ("ori_seqused_numel", cbd.dtypes.int32), ("cmp_seqused_numel", cbd.dtypes.int32),
        ("residual_numel", cbd.dtypes.int32), ("metadata_numel", cbd.dtypes.int32),
        ("q_length_numel", cbd.dtypes.int32), ("cu_q_numel", cbd.dtypes.int32),
        ("cu_ori_kv_numel", cbd.dtypes.int32), ("cu_cmp_kv_numel", cbd.dtypes.int32),
        ("sink_numel", cbd.dtypes.float32), ("out_numel", storage_dtype), ("lse_numel", cbd.dtypes.float32),
        ("fd_workspace_numel", cbd.dtypes.float32))
    specs = [
        cbd.TensorSpec((cbd.Dim(name, min=0 if name == "lse_numel" else 1),), dtype)
        for name, dtype in tensor_types]
    return specs


@dataclass(frozen=True)
class _N64Variant:
    pa_scalar: bool = False
    pa_offset_narrow: bool | None = None
    dense_fd: bool = False
    batch_consistency: bool = False
    split_g_pa: bool = False
    single_tile_swa: bool = False
    wider_hca: bool = False
    long_hca: bool = False
    local_pa_cmp: bool = False


def _compile_sparse_n64_variant(storage_dtype, batch_mode, kv_mode, is_ori_dense, variant: _N64Variant):
    """Use the same tensor specification and launcher for runtime cache misses and AOT export."""
    specs = _sparse_n64_tensor_specs(storage_dtype)
    # AOT symbols include explicit constexpr arguments, but exclude launcher instance attributes.
    return cbd.compile(
        HighPerfSparseFlashMlaLauncher(storage_dtype).run,
        *specs[:-1], HighPerfSmlaConstInfo, cbd.dtypes.int32, cbd.dtypes.int32, specs[-1], batch_mode, kv_mode,
        is_ori_dense, variant.pa_scalar, variant.pa_offset_narrow, variant.batch_consistency, variant.dense_fd,
        variant.split_g_pa, variant.single_tile_swa, variant.wider_hca, variant.long_hca, variant.local_pa_cmp)


@cbd.aot.compile_cache
def _compile_sparse_n64(dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow, batch_consistency=False):
    storage_dtype = _DSL_DTYPE_BY_LABEL[dtype]
    batch_mode_value = _BATCH_MODE_BY_LABEL[batch_mode]
    pa_scalar = kv_mode == "pa_scalar"
    kv_mode_value = _KV_MODE_BY_LABEL["pa" if pa_scalar else kv_mode]
    with _compilation_environment():
        return _compile_sparse_n64_variant(
            storage_dtype, batch_mode_value, kv_mode_value, is_ori_dense,
            _N64Variant(
                pa_scalar=pa_scalar, pa_offset_narrow=pa_narrow if kv_mode == "pa" else None,
                batch_consistency=batch_consistency))


@cbd.aot.compile_cache
def _compile_split_g_pa_n64(dtype, batch_mode, is_ori_dense, pa_narrow):
    with _compilation_environment():
        return _compile_sparse_n64_variant(
            _DSL_DTYPE_BY_LABEL[dtype], _BATCH_MODE_BY_LABEL[batch_mode], _KV_MODE_PA, is_ori_dense,
            _N64Variant(pa_offset_narrow=pa_narrow, split_g_pa=True))


@cbd.aot.compile_cache
def _compile_local_pa_cmp_n64():
    with _compilation_environment():
        return _compile_sparse_n64_variant(
            cbd.dtypes.bfloat16, _BATCH_MODE_TND, _KV_MODE_PA, True,
            _N64Variant(pa_offset_narrow=True, local_pa_cmp=True))


def _get_compiled_sparse_n64(
    dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow, split_g_pa=False, local_pa_cmp=False):
    if local_pa_cmp:
        return _compile_local_pa_cmp_n64()
    if kv_mode == "pa" and not isinstance(pa_narrow, bool):
        raise ValueError("PA vector route requires byte-offset configuration")
    if split_g_pa:
        return _compile_split_g_pa_n64(dtype, batch_mode, is_ori_dense, pa_narrow)
    return _compile_sparse_n64(dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow if kv_mode == "pa" else False)


@cbd.aot.compile_cache
def _get_compiled_dense_fd_n64(
    dtype, batch_mode, kv_mode, single_tile_swa=False, wider_hca=False, long_hca=False, batch_consistency=False):
    pa_scalar = kv_mode == "pa_scalar"
    with _compilation_environment():
        return _compile_sparse_n64_variant(
            _DSL_DTYPE_BY_LABEL[dtype], _BATCH_MODE_BY_LABEL[batch_mode],
            _KV_MODE_BY_LABEL["pa" if pa_scalar else kv_mode], True,
            _N64Variant(
                pa_scalar=pa_scalar, dense_fd=True, single_tile_swa=single_tile_swa, wider_hca=wider_hca,
                long_hca=long_hca, batch_consistency=batch_consistency))


def _prepare_pa_arguments(call, layout, storage, prepared, params):
    outputs = prepared.outputs or (
        torch.empty_like(prepared.query, memory_format=torch.contiguous_format),
        torch.empty(prepared.lse_shape, dtype=torch.float32, device=prepared.query.device))
    if prepared.query.shape[0] == 0:
        return (), outputs, None
    lengths = _prepare_n64_length_descriptors(call, prepared)
    scratch = _prepare_n64_scratch(call, prepared)
    # Both arguments alias one combined MQ table. Wide uses two i32 words per
    # element; typed device views preserve the existing launcher argument ABI.
    address_rows = prepared.query.shape[0] + 2 * prepared.cube_core_count
    if prepared.query.shape[1] > _QUERY_HEAD_TILE_SIZE:
        # Paired blocks prepare the same queries concurrently in separate tables.
        address_rows *= 2
    width = host_config._align_width(params.ori_topk, _BASE_TILE_SIZE)
    width += host_config._align_width(params.cmp_topk, _BASE_TILE_SIZE)
    words = address_rows * width * (1 if params.narrow else 2)
    workspace = torch.empty(words, dtype=torch.int32, device=prepared.query.device)
    scratch = dataclass_replace(scratch, ori_kv_byte_offsets_gm=workspace, cmp_kv_byte_offsets_gm=workspace)
    info = _build_n64_runtime_constants(call, layout, storage, prepared, params)
    arguments = _pack_n64_kernel_arguments(call, prepared, storage, lengths, scratch, outputs, info)
    specialization = (
        _storage_dtype_label(prepared.query.dtype), layout.batch_mode, "pa", bool(call.is_ori_dense),
        params.narrow)
    return arguments, outputs, specialization


def _pa_division_params(page_size):
    if page_size <= 0:
        return 0, 0, 0
    is_power_of_two = page_size & (page_size - 1) == 0
    return (
        0 if page_size == 1 else ((1 << 32) + page_size - 1) // page_size,
        page_size.bit_length() - 1 if is_power_of_two else 0, int(is_power_of_two))


@dataclass(frozen=True)
class SparseN64Cache:
    tensor: object
    rows: int
    page_size: int = 0
    stride_rows: int = 0
    table_width: int = 0
    stride_elems: int = 0
    vectorizable: bool = True


@dataclass(frozen=True)
class SparseN64Storage:
    ori: SparseN64Cache
    cmp: SparseN64Cache
    pa_scalar: bool = False


@dataclass(frozen=True)
class SparseN64Prepared:
    query: torch.Tensor
    ori_indices: torch.Tensor
    cmp_indices: object
    ori_topk_length: object
    cmp_topk_length: object
    lse_shape: tuple
    cube_core_count: int
    whole_queries: bool = False
    serial_group: int = 0
    outputs: tuple = ()


@dataclass(frozen=True)
class SparseN64Lengths:
    ori_topk_length_gm: torch.Tensor
    cmp_topk_length_gm: torch.Tensor
    seqused_ori_kv_gm: torch.Tensor
    seqused_cmp_kv_gm: torch.Tensor


@dataclass(frozen=True)
class SparseN64Scratch:
    ori_table: torch.Tensor
    cmp_table: torch.Tensor
    ori_kv_byte_offsets_gm: torch.Tensor
    cmp_kv_byte_offsets_gm: torch.Tensor
    cmp_residual_kv_gm: torch.Tensor
    metadata_tensor: torch.Tensor
    seqused_q_gm: torch.Tensor
    cu_q: torch.Tensor
    cu_ori_kv: torch.Tensor
    cu_cmp_kv: torch.Tensor
    sinks_gm: torch.Tensor
    fd_workspace_gm: torch.Tensor


def _prepare_n64_pa_cache(query, kv, table, seqused, batch_count, name):
    tensor, page_size, stride, width, stride_elems, vectorizable = _prepare_pa_kv(
        query, kv, table, batch_count, seqused, name)
    return SparseN64Cache(tensor, page_size * width, page_size, stride, width, stride_elems, vectorizable)


def _prepare_n64_linear_cache(query, kv, layout, name):
    checks._validate_sparse_kv(query, kv, layout.rank, layout.batch_count, name)
    rows = kv.shape[1] if layout.rank == _BSND_RANK else kv.shape[0]
    return SparseN64Cache(kv.reshape(-1, 1, _HEAD_DIM), rows)


def _prepare_n64_storage(call, layout):
    for indices in (call.ori_sparse_indices, call.cmp_sparse_indices):
        if indices is not None:
            checks._require(indices.shape[-1] < _INT32_LIMIT, "Sparse width exceeds the int32 ABI")
    if call.pa_mode:
        ori = _prepare_n64_pa_cache(
            call.q, call.ori_kv, call.ori_block_table, call.seqused_ori_kv, layout.batch_count, "ORI KV")
        if call.has_cmp:
            cmp = _prepare_n64_pa_cache(
                call.q, call.cmp_kv, call.cmp_block_table, call.seqused_cmp_kv, layout.batch_count, "CMP KV")
        else:
            checks._require(call.cmp_block_table is None, "CMP block table requires CMP KV")
            cmp = SparseN64Cache(None, 0)
    else:
        checks._require(
            call.ori_block_table is None and call.cmp_block_table is None, "Block tables require PA KV layout")
        ori = _prepare_n64_linear_cache(call.q, call.ori_kv, layout, "ORI KV")
        cmp = (
            _prepare_n64_linear_cache(call.q, call.cmp_kv, layout, "CMP KV")
            if call.has_cmp
            else SparseN64Cache(None, 0))
    return SparseN64Storage(ori, cmp, False)


def _reshape_optional_length(tensor):
    return None if tensor is None else tensor.reshape(-1)


def _get_available_core_counts(device):
    # Meta tensors carry no NPU index. Use the current device in shape-only execution.
    if device is None or torch.device(device).type != "npu":
        device = torch.device("npu")
    try:
        limits = torch.npu.get_stream_limit(torch.npu.current_stream(device))
    except (AttributeError, RuntimeError):
        # Older runtimes can report only the physical core counts.
        limits = {}
    cubes = limits.get("cube_core_num", 0)
    vectors = limits.get("vector_core_num", 0)
    if cubes > 0 and vectors > 0:
        return cubes, vectors
    properties = torch.npu.get_device_properties(device)
    return (
        cubes if cubes > 0 else properties.cube_core_num,
        vectors if vectors > 0 else properties.vector_core_num)


def _metadata_layout(cubes, vectors):
    """Mirror GetSmlaBlockNum and GetSmlaMetadataSize for this MIX kernel."""
    checks._require(cubes > 0 and vectors > 0, "Available Cube and vector counts must be positive")
    vector_blocks = vectors if vectors < _VECTORS_PER_BLOCK else vectors // _VECTORS_PER_BLOCK
    words = cubes * _METADATA_STRIDE + vectors * _FD_METADATA_SIZE
    aligned_words = (words + _METADATA_ALIGNMENT - 1) // _METADATA_ALIGNMENT * _METADATA_ALIGNMENT
    return min(cubes, vector_blocks), aligned_words


def _prepare_n64_call_descriptors(call, layout, core_counts=None):
    if core_counts is None:
        core_counts = _get_available_core_counts(call.q.device)
    cube_core_count, required_words = _metadata_layout(*core_counts)
    checks._require(
        call.metadata.numel() >= required_words, f"metadata requires at least {required_words} int32 elements")
    query_row_count = call.q.numel() // (call.q.shape[-2] * _HEAD_DIM)
    ori_k = 1 if call.is_ori_dense else call.ori_sparse_indices.shape[-1]
    ori_sparse_indices_gm = (
        torch.empty((query_row_count, 1, 1), dtype=torch.int32, device=call.q.device)
        if call.is_ori_dense
        else call.ori_sparse_indices.reshape(query_row_count, 1, ori_k))
    cmp_sparse_indices_gm = (
        None
        if call.cmp_sparse_indices is None
        else call.cmp_sparse_indices.reshape(query_row_count, 1, call.cmp_sparse_indices.shape[-1]))
    lse_shape = (
        (1, query_row_count, call.q.shape[-2])
        if call.layout_q == "TND"
        else (layout.batch_count, 1, layout.query_rows_per_batch, call.q.shape[-2]))
    return SparseN64Prepared(
        query=call.q.reshape(query_row_count, call.q.shape[-2], _HEAD_DIM), ori_indices=ori_sparse_indices_gm,
        cmp_indices=cmp_sparse_indices_gm, ori_topk_length=_reshape_optional_length(call.ori_topk_length),
        cmp_topk_length=_reshape_optional_length(call.cmp_topk_length),
        lse_shape=lse_shape if call.return_softmax_lse else (0,), cube_core_count=cube_core_count)


def _prepare_n64_length_descriptors(call, prepared):
    ori_topk_length_gm = (
        prepared.ori_topk_length
        if prepared.ori_topk_length is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device))
    cmp_topk_length_gm = (
        prepared.cmp_topk_length
        if prepared.cmp_topk_length is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device))
    seqused_ori_kv_gm = (
        call.seqused_ori_kv
        if call.seqused_ori_kv is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device))
    seqused_cmp_kv_gm = (
        call.seqused_cmp_kv
        if call.seqused_cmp_kv is not None
        else torch.empty(1, dtype=torch.int32, device=prepared.query.device))
    return SparseN64Lengths(ori_topk_length_gm, cmp_topk_length_gm, seqused_ori_kv_gm, seqused_cmp_kv_gm)


def _fd_workspace_slots(call, prepared):
    if not call.batch_consistency:
        return 2 * prepared.cube_core_count
    cores = prepared.cube_core_count
    if prepared.query.shape[1] > _QUERY_HEAD_TILE_SIZE:
        cores = max(1, cores // 2)
    return (_BATCH_CROSS_SLOTS + _BATCH_INTRA_SLOTS) * cores


def _prepare_n64_scratch(call, prepared):
    empty_int32 = torch.empty(1, dtype=torch.int32, device=prepared.query.device)
    ori_table = call.ori_block_table if call.ori_block_table is not None else empty_int32
    cmp_table = (
        (call.cmp_block_table if call.has_cmp else call.ori_block_table)
        if (call.cmp_block_table if call.has_cmp else call.ori_block_table) is not None
        else empty_int32)
    ori_kv_byte_offsets_gm, cmp_kv_byte_offsets_gm = empty_int32, empty_int32
    cmp_residual_kv_gm = call.cmp_residual_kv if call.cmp_residual_kv is not None else empty_int32
    seqused_q_gm = call.seqused_q if call.seqused_q is not None else empty_int32
    cu_q = call.cu_seqlens_q if call.cu_seqlens_q is not None else empty_int32
    cu_ori_kv = call.cu_seqlens_ori_kv if call.cu_seqlens_ori_kv is not None else empty_int32
    cu_cmp_kv = call.cu_seqlens_cmp_kv if call.cu_seqlens_cmp_kv is not None else empty_int32
    sinks_gm = (
        call.sinks
        if call.sinks is not None
        else torch.empty(1, dtype=torch.float32, device=prepared.query.device))
    return SparseN64Scratch(
        ori_table=ori_table, cmp_table=cmp_table, ori_kv_byte_offsets_gm=ori_kv_byte_offsets_gm,
        cmp_kv_byte_offsets_gm=cmp_kv_byte_offsets_gm, cmp_residual_kv_gm=cmp_residual_kv_gm,
        metadata_tensor=call.metadata, seqused_q_gm=seqused_q_gm, cu_q=cu_q, cu_ori_kv=cu_ori_kv,
        cu_cmp_kv=cu_cmp_kv, sinks_gm=sinks_gm,
        fd_workspace_gm=torch.empty(
            _fd_workspace_slots(call, prepared)
            * (prepared.query.shape[1] * _HEAD_DIM + (256 if prepared.query.shape[1] > 64 else 128)),
            dtype=torch.float32, device=prepared.query.device))


def _build_n64_runtime_constants(call, layout, storage, prepared, pa_params=None):
    ori_reciprocal, ori_shift, ori_pow2 = _pa_division_params(storage.ori.page_size)
    cmp_reciprocal, cmp_shift, cmp_pow2 = _pa_division_params(storage.cmp.page_size)
    const_info = HighPerfSmlaConstInfo(
        query_row_count=prepared.query.shape[0], ori_kv_capacity=storage.ori.rows,
        whole_queries=int(prepared.whole_queries), serial_group=prepared.serial_group,
        cmp_kv_capacity=storage.cmp.rows if call.has_cmp else 0,
        cmp_sparse_index_width=(prepared.cmp_indices.shape[2] if prepared.cmp_indices is not None else 0),
        has_cmp_topk_length=int(prepared.cmp_topk_length is not None), num_heads_q=prepared.query.shape[1],
        has_sink=int(call.sinks is not None),
        return_softmax_lse=int(call.return_softmax_lse), ori_sparse_index_width=prepared.ori_indices.shape[2],
        ori_win_left=call.ori_win_left, ori_win_right=call.ori_win_right,
        has_ori_topk_length=int(prepared.ori_topk_length is not None),
        has_seqused_ori_kv=int(call.seqused_ori_kv is not None),
        has_seqused_cmp_kv=int(call.seqused_cmp_kv is not None), has_cmp=int(call.has_cmp),
        batch_mode=_BATCH_MODE_BY_LABEL[layout.batch_mode], batch_count=layout.batch_count,
        query_rows_per_batch=(
            prepared.query.shape[0] if layout.batch_count == 1 else layout.query_rows_per_batch),
        cube_core_count=prepared.cube_core_count, has_seqused_q=int(call.seqused_q is not None),
        ori_mask_mode=call.ori_mask_mode, cmp_mask_mode=call.cmp_mask_mode, cmp_ratio=call.cmp_ratio,
        is_ori_dense=int(call.is_ori_dense), kv_mode=_KV_MODE_BY_LABEL[("pa" if call.pa_mode else "linear")],
        ori_page_size=storage.ori.page_size, cmp_page_size=storage.cmp.page_size if call.has_cmp else 0,
        ori_page_stride_rows=storage.ori.stride_rows,
        cmp_page_stride_rows=storage.cmp.stride_rows if call.has_cmp else 0,
        ori_page_stride_elems=storage.ori.stride_elems,
        cmp_page_stride_elems=storage.cmp.stride_elems if call.has_cmp else 0,
        ori_page_stride_byte_low=(storage.ori.stride_elems * 2) & 0xFFFFFFFF,
        ori_page_stride_byte_high=(storage.ori.stride_elems * 2) >> 32,
        cmp_page_stride_byte_low=((storage.cmp.stride_elems * 2) & 0xFFFFFFFF) if call.has_cmp else 0,
        cmp_page_stride_byte_high=((storage.cmp.stride_elems * 2) >> 32) if call.has_cmp else 0,
        ori_block_table_width=0
        if call.topk_value_mode == 2 and not call.is_ori_dense
        else storage.ori.table_width,
        cmp_block_table_width=storage.cmp.table_width if call.has_cmp and call.topk_value_mode == 1 else 0,
        pa_group_rows=pa_params.rows if pa_params else 0,
        pa_ori_window=pa_params.ori_window if pa_params else 0,
        pa_cmp_window=pa_params.cmp_window if pa_params else 0, ori_page_size_reciprocal=ori_reciprocal,
        cmp_page_size_reciprocal=cmp_reciprocal if call.has_cmp else 0, ori_page_size_log2=ori_shift,
        cmp_page_size_log2=cmp_shift if call.has_cmp else 0, ori_page_size_is_power_of_two=ori_pow2,
        cmp_page_size_is_power_of_two=cmp_pow2 if call.has_cmp else 0, softmax_scale=call.softmax_scale)
    return const_info


def _uses_causal_cmp_window(call):
    return (
        call.ori_mask_mode == _MASK_SLIDING_WINDOW
        and call.cmp_mask_mode == _MASK_CAUSAL
        and call.ori_win_right == 0
        and 0 <= call.ori_win_left < _BASE_TILE_SIZE)


def _linear_csa_launch_mode(call, prepared):
    if call.dense_kv or call.batch_consistency or call.pa_mode:
        return 0
    if not call.is_ori_dense or not call.has_cmp or call.layout_q != "TND":
        return 0
    if call.layout_kv != "TND" or prepared.query.dtype != torch.bfloat16:
        return 0
    if prepared.query.shape[1] < _QUERY_HEAD_TILE_SIZE or prepared.query.shape[0] < prepared.cube_core_count:
        return 0
    if not _uses_causal_cmp_window(call):
        return 0
    # The shape and mask constraints match the existing query striping.
    if prepared.query.shape[1] == _QUERY_HEAD_TILE_SIZE:
        return 2
    if prepared.cube_core_count >= 2 and prepared.cube_core_count % 2 == 0:
        return 3
    return 0


def _needs_prefix_lse(call, prepared, storage):
    """Limit the Vector epilogue to narrow ORI prefixes and the last serial launch."""
    if not call.return_softmax_lse or call.is_ori_dense or not call.q.numel():
        return False
    if not call.ori_kv.numel() or (call.has_cmp and not call.cmp_kv.numel()):
        return False
    if prepared.cube_core_count == 1 and prepared.query.shape[1] > _QUERY_HEAD_TILE_SIZE:
        if not prepared.serial_group:
            return False
    bound = min(storage.ori.rows, call.ori_sparse_indices.shape[-1])
    if call.ori_mask_mode == _MASK_SLIDING_WINDOW and min(call.ori_win_left, call.ori_win_right) >= 0:
        bound = min(bound, call.ori_win_left + call.ori_win_right + 1)
    return bound <= _PREFIX_TOKENS


def _pack_n64_kernel_arguments(
    call, prepared, storage, lengths, scratch, outputs, const_info, dense_fd=False, csa_launch=0):
    cmp_kv_gm = storage.cmp.tensor if call.has_cmp else storage.ori.tensor
    cmp_sparse_indices_gm = prepared.cmp_indices if prepared.cmp_indices is not None else prepared.ori_indices
    # The dense entry does not use sparse dispatch. Pass the query head count
    # in its existing runtime scalar so @host does not read a kernel datastruct.
    launch_mode = prepared.query.shape[1] if dense_fd else (csa_launch or int(call.dense_kv))
    if _needs_prefix_lse(call, prepared, storage):
        launch_mode = _SHORT_LSE
    arguments = (
        prepared.query.view(-1), storage.ori.tensor.reshape(-1), cmp_kv_gm.reshape(-1),
        prepared.ori_indices.view(-1), cmp_sparse_indices_gm.view(-1), scratch.ori_table.view(-1),
        scratch.cmp_table.view(-1), scratch.ori_kv_byte_offsets_gm, scratch.cmp_kv_byte_offsets_gm,
        lengths.ori_topk_length_gm, lengths.cmp_topk_length_gm, lengths.seqused_ori_kv_gm,
        lengths.seqused_cmp_kv_gm, scratch.cmp_residual_kv_gm, scratch.metadata_tensor, scratch.seqused_q_gm,
        scratch.cu_q.reshape(-1), scratch.cu_ori_kv.reshape(-1), scratch.cu_cmp_kv.reshape(-1),
        scratch.sinks_gm, *(tensor.reshape(-1) for tensor in outputs), const_info, prepared.cube_core_count
        if dense_fd or (call.metadata is not None and not call.dense_kv)
        else min(prepared.query.shape[0], prepared.cube_core_count), launch_mode, scratch.fd_workspace_gm)
    return arguments


def _prepare_kernel_arguments(call, layout, storage, prepared, dense_fd=False):
    """Bind runtime scheduling fields to the existing dense or sparse specialization."""
    if call.pa_mode:
        if not call.dense_kv and call.topk_value_mode == 1 and not call.batch_consistency:
            params, _ = host_config._pa_configuration(call, storage, prepared, _BASE_TILE_SIZE)
            if params:
                return _prepare_pa_arguments(call, layout, storage, prepared, params)
        storage = dataclass_replace(storage, pa_scalar=True)
    dtype_label = _storage_dtype_label(prepared.query.dtype)
    outputs = prepared.outputs or (
        torch.empty_like(prepared.query, memory_format=torch.contiguous_format),
        torch.empty(prepared.lse_shape, dtype=torch.float32, device=prepared.query.device))
    if prepared.query.shape[0] == 0:
        return (), outputs, None
    lengths = _prepare_n64_length_descriptors(call, prepared)
    scratch = _prepare_n64_scratch(call, prepared)
    const_info = _build_n64_runtime_constants(call, layout, storage, prepared)
    csa_launch = _linear_csa_launch_mode(call, prepared)
    arguments = _pack_n64_kernel_arguments(
        call, prepared, storage, lengths, scratch, outputs, const_info, dense_fd, csa_launch)
    specialization = (
        dtype_label,
        # A single TND batch uses the same Cube/Vector geometry. Keep its
        # runtime row accounting in const_info and share the compiled striping.
        "tnd" if csa_launch else layout.batch_mode, "pa_scalar" if storage.pa_scalar else "linear",
        bool(call.is_ori_dense), False)
    return arguments, outputs, specialization


def _prepare_pa_kv(query, kv, block_table, batch_count, seqused, name):
    """Validate the page geometry and expose the original storage with its physical stride."""
    checks._require(isinstance(kv, torch.Tensor), f"{name} must be a Tensor")
    checks._require(
        kv.dtype == query.dtype and kv.device == query.device, f"{name} has an invalid dtype or device")
    checks._require(
        kv.ndim == _BSND_RANK and kv.shape[0] > 0 and kv.shape[1] > 0 and tuple(kv.shape[-2:]) == (1, _HEAD_DIM),
        f"{name} PA shape must be [blocks, page_size, 1, {_HEAD_DIM}]")
    checks._require(
        kv.stride(-1) == 1 and kv.stride(-2) == _HEAD_DIM and kv.stride(1) == _HEAD_DIM,
        f"{name} PA inner rows must be contiguous")
    page_size = kv.shape[1]
    checks._require(page_size <= 1024, f"{name} PA page size must be <= 1024")
    page_stride_elements = kv.stride(0)
    checks._require(
        page_stride_elements >= page_size * _HEAD_DIM, f"{name} PA page stride is smaller than page size")
    checks._validate_tensor(block_table, torch.int32, query.device, f"{name} block table")
    checks._require(
        block_table.ndim == 2 and block_table.shape[0] == batch_count and block_table.shape[1] > 0,
        f"{name} block table must be INT32 [B, max_pages]")
    checks._require(
        block_table.shape[1] * page_size < _INT32_LIMIT, f"{name} PA logical capacity exceeds the int32 ABI")
    if seqused is not None:
        checks._validate_seqused_kv(seqused, batch_count, query, f"{name} seqused KV")
    storage_elements = (kv.shape[0] - 1) * page_stride_elements + page_size * _HEAD_DIM
    checks._require(storage_elements < 2**63, f"{name} PA storage exceeds int64 addressing")
    buffer_storage = kv.as_strided((storage_elements,), (1,))
    return _PagedCacheView(buffer_storage, page_size, 0, block_table.shape[1], page_stride_elements, True)


def sparse_flash_mla(
    q, *, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None, ori_block_table=None,
    cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None,
    seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None,
    sinks=None, metadata=None, softmax_scale=1.0, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0,
    ori_win_left=-1, ori_win_right=-1, layout_q="BSND", layout_kv="BSND", topk_value_mode=1,
    return_softmax_lse=False, _core_counts=None):
    """Compute attention and optional LSE for dense or sparse ORI/CMP streams.

    Metadata must describe the current stream's core allocation. A query with
    more than 64 heads uses paired blocks or two launches on a single block.
    The returned LSE tensor is empty when return_softmax_lse is false.
    """
    call = checks.SparseN64Call(
        q=q, ori_kv=ori_kv, cmp_kv=cmp_kv, ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices, ori_block_table=ori_block_table, cmp_block_table=cmp_block_table,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_ori_kv=cu_seqlens_ori_kv, cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
        seqused_q=seqused_q, seqused_ori_kv=seqused_ori_kv, seqused_cmp_kv=seqused_cmp_kv,
        cmp_residual_kv=cmp_residual_kv, ori_topk_length=ori_topk_length, cmp_topk_length=cmp_topk_length,
        sinks=sinks, metadata=metadata, softmax_scale=softmax_scale, cmp_ratio=cmp_ratio,
        ori_mask_mode=ori_mask_mode, cmp_mask_mode=cmp_mask_mode, ori_win_left=ori_win_left,
        ori_win_right=ori_win_right, layout_q=layout_q, layout_kv=layout_kv, topk_value_mode=topk_value_mode,
        return_softmax_lse=return_softmax_lse, batch_consistency=torch.npu._get_deterministic_level() == 3)
    counts = _core_counts if _core_counts is not None else _get_available_core_counts(q.device)
    rank = checks._validate_n64_query(call)
    checks._validate_n64_modes(call)
    checks._validate_n64_sparse_selection(call, rank)
    layout = checks._validate_n64_layout(call, rank)
    checks._validate_n64_lengths(call, layout)
    storage = _prepare_n64_storage(call, layout)
    return _run_n64(call, layout, storage, counts)


def _can_stage_deterministic_groups(call, storage, blocks):
    """Level 3 metadata already maps every participating group to a staging slot."""
    # Metadata must be generated for the same inputs and level. Its ABI has no level tag.
    # The FA writer and FD reader enforce their slot capacities on device, also during graph replay.
    return call.batch_consistency and call.metadata is not None and 0 < blocks <= _FD_PART_CAPACITY


def _can_use_long_hca(call, prepared, layout, storage, specialization, split_g):
    if specialization[0] != "bf16" or specialization[2] != "linear" or specialization[1] not in ("single", "tnd"):
        return False
    if split_g and prepared.cube_core_count % 2:
        return False
    if call.layout_q != "TND" or call.layout_kv != "TND":
        return False
    if not call.has_cmp or call.batch_consistency or call.cmp_ratio <= 1:
        return False
    return (
        _uses_causal_cmp_window(call)
        and storage.cmp.rows > layout.batch_count * _HCA_WIDE_CMP_ROWS
        and prepared.query.shape[0] >= prepared.cube_core_count)


def _can_use_wider_hca(call, layout, storage, specialization):
    if specialization[:3] != ("bf16", "tnd", "linear"):
        return False
    if not call.has_cmp or call.batch_consistency or call.cmp_ratio != 128:
        return False
    return (
        _uses_causal_cmp_window(call)
        and layout.batch_count * _HCA_SHORT_CMP_ROWS < storage.cmp.rows <= layout.batch_count * _HCA_WIDE_CMP_ROWS)


def _can_use_local_pa_cmp(call, prepared, storage, specialization, split_g):
    if specialization != ("bf16", "tnd", "pa", True, True) or not call.has_cmp or call.batch_consistency:
        return False
    if split_g and prepared.cube_core_count % 2:
        return False
    if storage.cmp.page_size != 64 or storage.cmp.table_width > _KV_ROWS_PER_HALF:
        return False
    return (
        storage.cmp.tensor.data_ptr() % _UB_VIEW_ALIGNMENT_BYTES == 0
        and storage.cmp.stride_elems * _F16_BYTES % _UB_VIEW_ALIGNMENT_BYTES == 0)


def _run_n64(call, layout, storage, counts):
    """Select native FD or whole-row ownership without materializing a replacement metadata tensor."""
    prepared = _prepare_n64_call_descriptors(call, layout, counts)
    split_g = prepared.query.shape[1] > _QUERY_HEAD_TILE_SIZE
    native_deterministic_fd = _can_stage_deterministic_groups(call, storage, prepared.cube_core_count)
    # Zero-scaled logits are equal. With sinks, only the first FD segment
    # would quantize P relative to the sink. Use the same reference for all KV.
    whole_for_sink = not call.batch_consistency and call.sinks is not None and call.softmax_scale == 0.0
    # FP16 partition-local P rounding precedes FP32 FD merge. Keep the
    # ordinary FP16 reduction on one core per query/head group.
    whole_fp16 = not call.batch_consistency and call.q.dtype == torch.float16
    requires_whole_query = (not call.dense_kv or split_g) and (
        (call.batch_consistency and not native_deterministic_fd) or prepared.cube_core_count > _FD_PART_CAPACITY)
    # Level 3 covers the contiguous FA prefix and explicitly clears the unscheduled suffix.
    owns_empty_rows = not call.batch_consistency and not call.is_ori_dense and call.ori_topk_length is not None
    serial = split_g and prepared.cube_core_count == 1
    whole = whole_for_sink or whole_fp16 or requires_whole_query
    prepared = dataclass_replace(prepared, whole_queries=whole or owns_empty_rows or serial)
    # Ordinary FA records describe 128-row S2 tiles. Level 3 uses reduction
    # groups and a different FD workspace protocol.
    dense_fd = call.dense_kv and (
        split_g
        or (
            (not call.batch_consistency or native_deterministic_fd)
            and prepared.cube_core_count <= _FD_PART_CAPACITY))
    outputs = _launch_group(call, layout, storage, prepared, dense_fd)
    if serial:
        # Keep Q, sinks and output strides at the original head count. The
        # second launch advances the kernel head offset, without a device copy.
        second = dataclass_replace(prepared, serial_group=1, outputs=outputs)
        _launch_group(call, layout, storage, second, dense_fd)
    return outputs[0].view(call.q.shape), outputs[1]


def _launch_group(call, layout, storage, prepared, dense_fd):
    """Dispatch one full grid or a serial head group into shared output storage."""
    split_g = prepared.query.shape[1] > _QUERY_HEAD_TILE_SIZE
    arguments, outputs, specialization = _prepare_kernel_arguments(call, layout, storage, prepared, dense_fd)
    if specialization is not None:
        if dense_fd:
            single_tile_swa = (
                specialization[0] == "bf16"
                and call.layout_q == "TND"
                and specialization[1] in ("single", "tnd")
                and specialization[2] in ("linear", "pa_scalar")
                and (not split_g or prepared.cube_core_count % 2 == 0)
                and not call.has_cmp
                and not call.batch_consistency
                and call.ori_mask_mode == _MASK_SLIDING_WINDOW
                and call.ori_win_right == 0
                and 0 <= call.ori_win_left < _BASE_TILE_SIZE)
            if single_tile_swa:
                # A sliding window fitting one tile requires no S2 reduction.
                # TND row bounds and the actual head count remain runtime data.
                _get_compiled_dense_fd_n64("bf16", "tnd", specialization[2], True)(*arguments)
            elif _can_use_long_hca(call, prepared, layout, storage, specialization, split_g):
                _get_compiled_dense_fd_n64(*specialization[:3], False, False, True)(*arguments)
            elif _can_use_wider_hca(call, layout, storage, specialization):
                _get_compiled_dense_fd_n64(*specialization[:3], False, True)(*arguments)
            else:
                _get_compiled_dense_fd_n64(
                    *specialization[:3], batch_consistency=call.batch_consistency)(*arguments)
        elif call.batch_consistency:
            _compile_sparse_n64(*specialization, batch_consistency=True)(*arguments)
        elif _can_use_local_pa_cmp(call, prepared, storage, specialization, split_g):
            # The PA indices are private to the vector core, including head pairs.
            _get_compiled_sparse_n64(*specialization, False, True)(*arguments)
        elif split_g and specialization[2] == "pa":
            _get_compiled_sparse_n64(*specialization, True)(*arguments)
        else:
            _get_compiled_sparse_n64(*specialization)(*arguments)
    return outputs


@cbd.aot.export("sparse_flash_mla_n64")
def export_smla_n64():
    """Collect static variants through the runtime factories. Core counts remain launch arguments."""
    _compile_local_pa_cmp_n64()
    for specialization in host_config._smla_n64_precompile_variants():
        _compile_sparse_n64(*specialization)
        dtype, batch_mode, kv_mode, is_ori_dense, pa_narrow = specialization
        if kv_mode == "pa":
            _compile_split_g_pa_n64(dtype, batch_mode, is_ori_dense, pa_narrow)
        else:
            # Level 3 uses linear or scalar PA. Vector PA and its split-G variants are ordinary only.
            _compile_sparse_n64(*specialization, batch_consistency=True)
    for dtype in _DSL_DTYPE_BY_LABEL:
        for batch_mode in _BATCH_MODE_BY_LABEL:
            for kv_mode in ("linear", "pa_scalar"):
                _get_compiled_dense_fd_n64(dtype, batch_mode, kv_mode)
                _get_compiled_dense_fd_n64(dtype, batch_mode, kv_mode, batch_consistency=True)
    _get_compiled_dense_fd_n64("bf16", "tnd", "linear", True)
    _get_compiled_dense_fd_n64("bf16", "tnd", "linear", False, True)
    for batch_mode in ("single", "tnd"):
        _get_compiled_dense_fd_n64("bf16", batch_mode, "linear", False, False, True)
    _get_compiled_dense_fd_n64("bf16", "tnd", "pa_scalar", True)
# fmt: on
