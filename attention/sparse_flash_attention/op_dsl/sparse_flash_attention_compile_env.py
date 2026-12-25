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

from cannbotdsl import dtypes


_ADDR_VEC_OVERRIDE = None
_Q_DTYPE_OVERRIDE = None
_PA_NARROW_OVERRIDE = True
_PA_INPUT_ELEMS = 20992
_PA_OUTPUT_BYTES = 46080
_PA_WINDOW_ALIGNMENT = 128

_COMPILED_KERNEL_LOCK = threading.Lock()


def _q_storage_dtype():
    """ASC Q_T governs Q, dequantized KV, P and the final output."""
    return dtypes.float16 if _Q_DTYPE_OVERRIDE == "float16" else dtypes.bfloat16


def _addr_vec_mode():
    return _ADDR_VEC_OVERRIDE or "off"


def _pa_narrow_enabled():
    return _PA_NARROW_OVERRIDE


def _addr_tab_w(num_indices):
    alignment = _PA_WINDOW_ALIGNMENT
    return ((num_indices + alignment - 1) // alignment) * alignment


def _forced_pa_window(default_window):
    window = os.environ.get("SFA_PA_WINDOW", "0")
    try:
        forced_window = int(window)
    except ValueError as exc:
        raise ValueError(
            f"SFA_PA_WINDOW must be 0 or a positive multiple of {_PA_WINDOW_ALIGNMENT}, got {window!r}"
        ) from exc
    if forced_window:
        if forced_window % _PA_WINDOW_ALIGNMENT or forced_window <= 0:
            raise ValueError(
                f"SFA_PA_WINDOW must be 0 or a positive multiple of {_PA_WINDOW_ALIGNMENT}, got {forced_window}"
            )
        return min(default_window, forced_window)
    return default_window


def _validate_pa_capacity(block_table_width, pa_rows, pa_window, address_bytes):
    packed = block_table_width + (pa_rows * pa_window + 7) // 8 * 8 + 24
    output_bytes = pa_rows * _addr_tab_w(pa_window) * address_bytes
    if packed > _PA_INPUT_ELEMS or output_bytes > _PA_OUTPUT_BYTES:
        raise ValueError(
            f"SFA PA staging requires at most {_PA_INPUT_ELEMS} input elements and "
            f"{_PA_OUTPUT_BYTES} output bytes, got {packed} elements and {output_bytes} bytes"
        )


def _pa_configuration(key, block_table, sparse_indices):
    top_k = sparse_indices.shape[-1]
    block_table_width = max(64, (block_table.shape[1] + 7) // 8 * 8)
    key_span_bytes = (
        (key.shape[0] - 1) * key.stride(0) + key.shape[1] * key.shape[-1]
    ) * key.element_size()
    pa_narrow = (
        key_span_bytes <= 2**32
        and os.environ.get("SFA_PA_OFFSET_WIDTH", "auto") != "64"
    )
    address_bytes = 4 if pa_narrow else 8
    address_cols = _addr_tab_w(top_k)
    pa_rows = min(
        18 if pa_narrow else 9,
        (_PA_INPUT_ELEMS - block_table_width - 64) // top_k,
        _PA_OUTPUT_BYTES // (address_cols * address_bytes),
    )
    pa_window = top_k
    if pa_rows < 1:
        pa_rows = 1
        pa_window = min(
            top_k,
            min(
                _PA_INPUT_ELEMS - block_table_width - 64,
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
