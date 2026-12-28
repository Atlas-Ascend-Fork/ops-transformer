# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDN output contract checks, valid-region packing, and TTK pre_compare masking.

Numerical precision comparison is delegated to TTK's native ``CrossCheckComparison``
(remote ``xpu_server`` when configured, or local fallback via ``cross_check.py``).
This module handles return-protocol validation, adapter valid-region packing, and
out-of-contract padding/slot zero-masking for TTK ``TestSpec.pre_compare``.
"""

import torch

from . import inputs as inputs_mod

SLOTS = range(3)
FORWARD_SLOTS = range(14)


def chunk_base(start, b):
    return start // 64 + b


def _valid_chunk_slots(valid_lengths, *, packed, max_chunks=None):
    valid_slots = set()
    start = 0
    for bi, n in enumerate(valid_lengths):
        base = chunk_base(start, bi) if packed else bi * max_chunks
        valid_slots.update(range(base, base + (n + 63) // 64))
        start += n
    return valid_slots


def public_shapes(c):
    b, hv, s = c["batch_size"], c["nheads_v"], c["seqlens"]
    dqk, dv = c["headdim_qk"], c["headdim_v"]
    packed = c["layout"] == "TND"
    j = (s + 63) // 64 + (b if packed else 0)
    out = (s, hv, dv) if packed else (b, s, hv, dv)
    final = (b, hv, dv, dqk)
    chunks = (j, hv, dv, dqk) if packed else (b, j, hv, dv, dqk)
    return out, final, chunks


def check_arity(outputs, *, forward=False):
    slots = FORWARD_SLOTS if forward else SLOTS
    if not isinstance(outputs, (tuple, list)) or len(outputs) != len(slots):
        entry = "flash_gdn_fwd" if forward else "flash_gdn"
        raise AssertionError(
            f"{entry}: expected fixed {len(slots)} return slots, got {type(outputs)}"
        )


def check(outputs, inputs, c, *, meta=False, forward=False):
    check_arity(outputs, forward=forward)
    f = inputs_mod.effective(c)
    train = not c["inference"]
    b, hq, hv, s = c["batch_size"], c["nheads_qk"], c["nheads_v"], c["seqlens"]
    dqk, dv = c["headdim_qk"], c["headdim_v"]
    packed = c["layout"] == "TND"
    out_shape, final_shape, chunk_shape = public_shapes(c)
    qshape = tuple(inputs[0].shape)
    rshape = (hq, s) if packed else (b, hq, s)
    bshape = (hv, s) if packed else (b, hv, s)
    token_prefix = (hv, s) if packed else (b, hv, s)
    key_cache = token_prefix + (dqk,)
    val_cache = token_prefix + (dv,)

    shapes = [
        out_shape,
        final_shape,
        chunk_shape,
        token_prefix + (64,),
        token_prefix + (64,),
        key_cache,
        val_cache,
        val_cache,
        bshape,
        qshape,
        rshape,
        qshape,
        rshape,
        bshape,
    ]
    enabled = (
        [
            True,
            f["output_final_state"],
            inputs_mod.chunk_states_enabled(c),
            train,
        ]
        + [train and f["disable_recompute"]] * 5
        + [train and f["use_qk_l2norm_in_kernel"]] * 4
        + [train and f["use_beta_sigmoid_in_kernel"]]
    )
    final_dtype = (
        getattr(torch, c["initial_state_dtype"])
        if c["has_initial_state"]
        else torch.float32
    )
    fp32_slots = {8, 10, 12, 13}
    for i, (value, on) in enumerate(zip(outputs, enabled)):
        if not on:
            if value is not None:
                raise AssertionError(f"{c['id']} slot {i}: expected None")
            continue
        if i == 1:
            expected_dtype = final_dtype
        elif i in fp32_slots:
            expected_dtype = torch.float32
        else:
            expected_dtype = torch.bfloat16
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shapes[i]
            or value.dtype != expected_dtype
        ):
            raise AssertionError(
                f"{c['id']} slot {i}: expected Tensor {shapes[i]} {expected_dtype}, "
                f"got {getattr(value, 'shape', None)} {getattr(value, 'dtype', None)}"
            )
    if meta:
        return


def pack(outputs, c):
    """Extract valid regions of public 3 slots into 1D tensors for adapter checks."""
    check_arity(outputs, forward=False)
    packed = c["layout"] == "TND"
    final_dtype = (
        getattr(torch, c["initial_state_dtype"])
        if c["has_initial_state"]
        else torch.float32
    )
    public_dtypes = (torch.bfloat16, final_dtype, torch.bfloat16)
    result = []
    for slot in SLOTS:
        value = outputs[slot]
        if value is None:
            result.append(
                torch.empty(0, dtype=public_dtypes[slot], device=outputs[0].device)
            )
            continue
        if slot == 0:
            if packed:
                result.append(value.contiguous().flatten())
            else:
                parts = [
                    value[bi, :n].contiguous().flatten()
                    for bi, n in enumerate(c["valid_lengths"])
                ]
                result.append(torch.cat(parts))
        elif slot == 1:
            result.append(value.contiguous().flatten())
        else:
            parts = []
            start = 0
            for bi, n in enumerate(c["valid_lengths"]):
                count = (n + 63) // 64
                if packed:
                    base = chunk_base(start, bi)
                    states = value[base : base + count]
                else:
                    states = value[bi, :count]
                parts.append(states.contiguous().flatten())
                start += n
            result.append(torch.cat(parts))
    return result


def _clone_buffer(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return value.copy()


def _validate_public_output_shapes(out, chunk_states, c):
    """Guard against stale active-case context before zero-masking padding regions."""
    valid_lengths = c["valid_lengths"]
    if len(valid_lengths) != c["batch_size"]:
        raise ValueError(
            f"FlashGDN pre_compare valid_lengths mismatch for {c['id']}: "
            f"len={len(valid_lengths)} vs batch_size={c['batch_size']}"
        )
    packed = c["layout"] == "TND"
    if out is not None:
        expected_out = (
            (c["seqlens"], c["nheads_v"])
            if packed
            else (c["batch_size"], c["seqlens"], c["nheads_v"])
        )
        if (
            out.ndim < len(expected_out)
            or tuple(out.shape[: len(expected_out)]) != expected_out
        ):
            raise ValueError(
                f"FlashGDN pre_compare out shape mismatch for {c['id']}: "
                f"got {tuple(out.shape)}, expected prefix {expected_out} ({c['layout']})"
            )
    if chunk_states is not None:
        expected_chunks = (
            (c["seqlens"] + 63) // 64 + c["batch_size"]
            if packed
            else (c["seqlens"] + 63) // 64
        )
        expected_prefix = (
            (expected_chunks, c["nheads_v"])
            if packed
            else (c["batch_size"], expected_chunks, c["nheads_v"])
        )
        if (
            chunk_states.ndim < len(expected_prefix)
            or tuple(chunk_states.shape[: len(expected_prefix)]) != expected_prefix
        ):
            raise ValueError(
                f"FlashGDN pre_compare chunk_states shape mismatch for {c['id']}: "
                f"got {tuple(chunk_states.shape)}, expected prefix {expected_prefix} ({c['layout']})"
            )


def mask_public_outputs(outputs, c):
    """Zero out unwritten padding tokens and unused chunk_states slots.

    Direct ``torch.ops.cann_ops_transformer.flash_gdn`` returns full-shape
    tensors whose padding tokens (fixed-length ``valid_lengths[b] < S``) and
    unused ``chunk_states`` slots may contain uninitialized HBM contents.
    Zeroing only those out-of-contract regions preserves tensor shapes for both
    remote and local TTK ``CrossCheckComparison`` while leaving valid elements
    bit-exact.
    """
    if len(outputs) != 3:
        return tuple(outputs)
    out, final_state, chunk_states = outputs
    _validate_public_output_shapes(out, chunk_states, c)

    valid_lengths = c["valid_lengths"]
    packed = c["layout"] == "TND"

    if out is not None and not packed and out.ndim >= 2:
        seq_cap = out.shape[1]
        if any(n < seq_cap for n in valid_lengths):
            out = _clone_buffer(out)
            for bi, n in enumerate(valid_lengths):
                if n < seq_cap:
                    out[bi, n:] = 0

    if chunk_states is not None:
        if packed and chunk_states.ndim >= 1:
            valid_slots = _valid_chunk_slots(valid_lengths, packed=True)
            total_slots = chunk_states.shape[0]
            if len(valid_slots) < total_slots:
                chunk_states = _clone_buffer(chunk_states)
                for slot_idx in range(total_slots):
                    if slot_idx not in valid_slots:
                        chunk_states[slot_idx] = 0
        elif not packed and chunk_states.ndim >= 2:
            max_chunks = chunk_states.shape[1]
            if any((n + 63) // 64 < max_chunks for n in valid_lengths):
                chunk_states = _clone_buffer(chunk_states)
                for bi, n in enumerate(valid_lengths):
                    count = (n + 63) // 64
                    if count < max_chunks:
                        chunk_states[bi, count:] = 0

    return (out, final_state, chunk_states)


def pre_compare_public(*outputs):
    """TTK ``pre_compare`` hook: mask out-of-contract padding on public FlashGDN outputs."""
    from .npu_preprocess import get_active_case

    active = get_active_case()
    if active is None or len(outputs) != 6:
        return None
    masked_npu = mask_public_outputs(outputs[:3], active)
    masked_golden = mask_public_outputs(outputs[3:], active)
    return masked_npu + masked_golden
