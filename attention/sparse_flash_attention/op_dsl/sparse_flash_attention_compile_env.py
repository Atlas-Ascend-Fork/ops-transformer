# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile-time selections and PA configuration for sparse flash attention."""

import os
import threading
from contextlib import contextmanager

import cannbotdsl as cbd


_ADDR_VEC_OVERRIDE = None
_Q_DTYPE_OVERRIDE = None
_PA_NARROW_OVERRIDE = True
_PA_INPUT_ELEMS = 20992
_PA_OUTPUT_BYTES = 46080
_PA_OUTPUT_ELEMS = _PA_OUTPUT_BYTES // 8
_PA_OUTPUT_WORDS = _PA_OUTPUT_BYTES // 4
_PA_WINDOW_ALIGNMENT = 128
_PA_BLOCK_TABLE_MIN_WIDTH = 64
_PA_INDEX_ALIGNMENT = 8
_PA_LENGTH_REGION_ELEMS = 24
_PA_INPUT_RESERVE_ELEMS = 64
_PA_ROW_CAP_NARROW = 18
_PA_ROW_CAP_WIDE = 9
_PA_ADDRESS_BYTES_NARROW = 4
_PA_ADDRESS_BYTES_WIDE = 8
WORD_BASE = 1 << 32

_COMPILED_KERNEL_LOCK = threading.Lock()


def _q_storage_dtype():
    """ASC Q_T governs Q, dequantized KV, P and the final output."""
    return cbd.dtypes.float16 if _Q_DTYPE_OVERRIDE == "float16" else cbd.dtypes.bfloat16


def _addr_vec_mode():
    return _ADDR_VEC_OVERRIDE or "off"


def _pa_narrow_enabled():
    return _PA_NARROW_OVERRIDE


def _pa_address_bytes(pa_narrow):
    """Return bytes per PA physical-offset entry for the selected address width."""
    return _PA_ADDRESS_BYTES_NARROW if pa_narrow else _PA_ADDRESS_BYTES_WIDE


def _pa_address_dtype(pa_narrow):
    """Return the DSL dtype used for PA physical-offset tables and staging output."""
    return cbd.dtypes.uint32 if pa_narrow else cbd.dtypes.int64


def _align_up(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


def _addr_tab_w(num_indices):
    return _align_up(num_indices, _PA_WINDOW_ALIGNMENT)


def _pa_block_table_width(num_blocks):
    return max(_PA_BLOCK_TABLE_MIN_WIDTH, _align_up(num_blocks, _PA_INDEX_ALIGNMENT))


@cbd.jit
def _device_pa_block_table_width(num_blocks):
    """Device-side twin of _pa_block_table_width for dynamic Tensor shape values."""
    return max(_PA_BLOCK_TABLE_MIN_WIDTH, _align_up(num_blocks, _PA_INDEX_ALIGNMENT))


def _pa_index_region_width(pa_rows, pa_window):
    return _align_up(pa_rows * pa_window, _PA_INDEX_ALIGNMENT)


def _pa_packed_width(block_table_width, pa_rows, pa_window):
    return (
        block_table_width
        + _pa_index_region_width(pa_rows, pa_window)
        + _PA_LENGTH_REGION_ELEMS
    )


def _pa_window_cols(window_size):
    return _align_up(window_size, _PA_WINDOW_ALIGNMENT)


def _forced_pa_window(default_window):
    window = os.environ.get("SFA_PA_WINDOW", "0")
    try:
        forced_window = int(window)
    except ValueError as exc:
        raise ValueError(
            "SFA_PA_WINDOW must be 0 or a positive multiple of "
            f"{_PA_WINDOW_ALIGNMENT}, got {window!r}"
        ) from exc
    if forced_window:
        if forced_window % _PA_WINDOW_ALIGNMENT or forced_window <= 0:
            raise ValueError(
                "SFA_PA_WINDOW must be 0 or a positive multiple of "
                f"{_PA_WINDOW_ALIGNMENT}, got {forced_window}"
            )
        return min(default_window, forced_window)
    return default_window


def _validate_pa_capacity(block_table_width, pa_rows, pa_window, address_bytes):
    packed = _pa_packed_width(block_table_width, pa_rows, pa_window)
    output_bytes = pa_rows * _addr_tab_w(pa_window) * address_bytes
    if packed > _PA_INPUT_ELEMS or output_bytes > _PA_OUTPUT_BYTES:
        raise ValueError(
            f"SFA PA staging requires at most {_PA_INPUT_ELEMS} input elements and "
            f"{_PA_OUTPUT_BYTES} output bytes, got {packed} elements and {output_bytes} bytes"
        )


def _pa_configuration(key, block_table, sparse_indices):
    top_k = sparse_indices.shape[-1]
    block_table_width = _pa_block_table_width(block_table.shape[1])
    key_span_bytes = (
        (key.shape[0] - 1) * key.stride(0) + key.shape[1] * key.shape[-1]
    ) * key.element_size()
    pa_narrow = (
        key_span_bytes <= WORD_BASE
        and os.environ.get("SFA_PA_OFFSET_WIDTH", "auto") != "64"
    )
    address_bytes = _pa_address_bytes(pa_narrow)
    address_cols = _addr_tab_w(top_k)
    pa_rows = min(
        _PA_ROW_CAP_NARROW if pa_narrow else _PA_ROW_CAP_WIDE,
        (_PA_INPUT_ELEMS - block_table_width - _PA_INPUT_RESERVE_ELEMS) // top_k,
        _PA_OUTPUT_BYTES // (address_cols * address_bytes),
    )
    pa_window = top_k
    if pa_rows < 1:
        pa_rows = 1
        pa_window = min(
            top_k,
            min(
                _PA_INPUT_ELEMS - block_table_width - _PA_INPUT_RESERVE_ELEMS,
                _PA_OUTPUT_BYTES // address_bytes,
            )
            // _PA_WINDOW_ALIGNMENT
            * _PA_WINDOW_ALIGNMENT,
        )
    pa_window = _forced_pa_window(pa_window)
    if pa_window <= 0:
        return "off", pa_narrow, 1, _PA_WINDOW_ALIGNMENT
    _validate_pa_capacity(block_table_width, pa_rows, pa_window, address_bytes)
    address_mode = "off" if os.environ.get("SFA_PA_MODE", "auto") == "off" else "vector"
    return address_mode, pa_narrow, pa_rows, pa_window


@contextmanager
def _compilation_environment(dtype, address_mode, pa_narrow):
    """Apply the trace-time selections for one SFA compilation."""
    global _Q_DTYPE_OVERRIDE, _ADDR_VEC_OVERRIDE, _PA_NARROW_OVERRIDE
    with _COMPILED_KERNEL_LOCK:
        old = _Q_DTYPE_OVERRIDE, _ADDR_VEC_OVERRIDE, _PA_NARROW_OVERRIDE
        _Q_DTYPE_OVERRIDE, _ADDR_VEC_OVERRIDE, _PA_NARROW_OVERRIDE = (
            dtype,
            address_mode,
            pa_narrow,
        )
        try:
            yield
        finally:
            _Q_DTYPE_OVERRIDE, _ADDR_VEC_OVERRIDE, _PA_NARROW_OVERRIDE = old
