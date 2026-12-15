# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host selection of sparse N64 compiler specializations and PA workspace geometry."""

import os
from itertools import product
from typing import NamedTuple


_PA_INPUT_ELEMS = 20992
_PA_OUTPUT_ELEMS = 5760
_PA_ROWS_NARROW = 18
_PA_ROWS_WIDE = 9


# fmt: off
class _PaConfiguration(NamedTuple):
    """Logical index widths, address representation and UB window dimensions."""

    ori_topk: int
    cmp_topk: int
    narrow: bool
    rows: int
    ori_window: int
    cmp_window: int


def _align_width(width, tile):
    return (width + tile - 1) // tile * tile


def _pa_packed_table_elements(ori_topk, cmp_topk, ori_table_width, cmp_table_width):
    return (max(64, (ori_table_width + 7) // 8 * 8) if ori_topk else 0) + (
        max(64, (cmp_table_width + 7) // 8 * 8) if cmp_topk else 0)


def _pa_window_configuration(ori_topk, cmp_topk, table_elements, output_elements, narrow, tile):
    aligned_ori_width = _align_width(ori_topk, tile)
    aligned_cmp_width = _align_width(cmp_topk, tile)
    rows = min(
        _PA_ROWS_NARROW if narrow else _PA_ROWS_WIDE,
        (_PA_INPUT_ELEMS - table_elements - 64) // (ori_topk + cmp_topk),
        output_elements // (aligned_ori_width + aligned_cmp_width))
    ori_window, cmp_window = ori_topk, cmp_topk
    if rows < 1:
        rows = 1
        sides = bool(ori_topk) + bool(cmp_topk)
        width = min((_PA_INPUT_ELEMS - table_elements - 64) // sides, output_elements // sides) // tile * tile
        ori_window, cmp_window = min(ori_topk, width), min(cmp_topk, width)
    return rows, ori_window, cmp_window


def _pa_sparse_widths(call, storage, prepared):
    ori_topk = 0 if call.is_ori_dense else prepared.ori_indices.shape[-1]
    cmp_topk = prepared.cmp_indices.shape[-1] if call.has_cmp else 0
    ori_table_width = storage.ori.table_width if ori_topk else 0
    cmp_table_width = storage.cmp.table_width if cmp_topk else 0
    return ori_topk, cmp_topk, ori_table_width, cmp_table_width


def _pa_uses_narrow_offsets(call):
    sizes = [
        ((kv.shape[0] - 1) * kv.stride(0) + kv.shape[1] * kv.shape[-1]) * kv.element_size()
        for kv in (call.ori_kv, call.cmp_kv)
        if kv is not None]
    narrow = max(sizes) <= 1 << 32
    # Diagnostic widening uses the same u64 production implementation, never a
    # separate arithmetic substitute. Auto remains the public experiment default.
    if os.environ.get("SMLA_PA_OFFSET_WIDTH", "auto") == "64":
        narrow = False
    return narrow


def _pa_configuration(call, storage, prepared, tile):
    """Choose byte-offset width and workspace windows for the supplied page tables."""
    ori_topk, cmp_topk, ori_table_width, cmp_table_width = _pa_sparse_widths(call, storage, prepared)
    table_elements = _pa_packed_table_elements(ori_topk, cmp_topk, ori_table_width, cmp_table_width)
    if table_elements + 64 + tile * bool(ori_topk) + tile * bool(cmp_topk) > _PA_INPUT_ELEMS:
        return None, "packed_page_tables_exceed_fixed_PA_slot"
    narrow = _pa_uses_narrow_offsets(call)
    output_elements = _PA_OUTPUT_ELEMS * (2 if narrow else 1)
    rows, ori_window, cmp_window = _pa_window_configuration(
        ori_topk, cmp_topk, table_elements, output_elements, narrow, tile)
    if any(w <= 0 for k, w in ((ori_topk, ori_window), (cmp_topk, cmp_window)) if k):
        return None, "no_positive_index_window"
    packed = table_elements + ((rows * ori_window + 7) // 8 * 8) + ((rows * cmp_window + 7) // 8 * 8) + 48
    output = rows * (_align_width(ori_window, tile) + _align_width(cmp_window, tile))
    if packed > _PA_INPUT_ELEMS or output > output_elements:
        return None, "byte_offset_slot_capacity"
    return _PaConfiguration(ori_topk, cmp_topk, narrow, rows, ori_window, cmp_window), None


def _smla_n64_precompile_variants():
    """Yield finite compile keys; runtime LSE/sinks/page size/stride are absent."""
    for dtype, batch_mode, dense, kv_mode in product(
        ("bf16", "fp16"), ("single", "bsnd", "tnd"), (False, True), ("linear", "pa_scalar")):
        yield dtype, batch_mode, kv_mode, dense, False
    for dtype, batch_mode, dense, narrow in product(
        ("bf16", "fp16"), ("single", "bsnd", "tnd"), (False, True), (True, False)):
        yield dtype, batch_mode, "pa", dense, narrow
# fmt: on
