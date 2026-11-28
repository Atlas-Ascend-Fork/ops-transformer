# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU mixed-precision / GPU FA4 references for TTK's native comparison."""

import numpy as np
import torch


def _int_vector(tensor, name, count=None):
    if tensor is None or tensor.dtype != torch.int32 or tensor.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional int32 tensor")
    values = tensor.detach().cpu().tolist()
    if count is not None and len(values) != count:
        raise ValueError(f"{name} must contain {count} elements")
    return values


def _sequence_lengths(cumulative, total, name):
    values = _int_vector(cumulative, name)
    if len(values) < 2 or values[0] != 0 or values[-1] != total:
        raise ValueError(f"{name} must cover the TND tensor from 0")
    lengths = [end - start for start, end in zip(values, values[1:])]
    if min(lengths) < 0:
        raise ValueError(f"{name} must be nondecreasing")
    return lengths


def _kv_geometry(k, v, layout):
    rank = 5 if layout == "PA_NZ" else 3 if layout == "TND" else 4
    if any(t.ndim != rank or min(t.shape) <= 0 for t in (k, v)):
        raise ValueError(f"K/V require nonempty rank-{rank} tensors for {layout}")
    if layout == "PA_NZ":
        if k.shape[-1] != 16 or v.shape[-1] != 16:
            raise ValueError("PA_NZ requires D0=16")
        if (k.shape[0], k.shape[1], k.shape[3]) != (v.shape[0], v.shape[1], v.shape[3]):
            raise ValueError("paged K/V cache geometry must match")
        return k.shape[1], k.shape[2] * 16, k.shape[3]
    if k.shape[:-1] != v.shape[:-1]:
        raise ValueError("K/V geometry must match except for head dimension")
    head_axis = 1 if layout in ("TND", "BNSD", "PA_BNBD") else 2
    seq_axis = 2 if layout in ("BNSD", "PA_BNBD") else 1
    return k.shape[head_axis], k.shape[-1], k.shape[seq_axis]


def _validate_cuda_inputs(arguments):
    q, k, v = (arguments[name] for name in ("q", "k", "v"))
    lq, lk, lo = (arguments[name] for name in ("layout_q", "layout_kv", "layout_out"))
    allowed = {
        "TND": (("TND", "PA_BBND", "PA_BNBD", "PA_NZ"), ("TND",)),
        "BSND": (("BSND", "PA_BBND", "PA_BNBD", "PA_NZ"), ("BSND",)),
        "BNSD": (("BNSD", "PA_BBND", "PA_BNBD", "PA_NZ"), ("BNSD", "BSND")),
    }
    if lq not in allowed or lk not in allowed[lq][0] or lo not in allowed[lq][1]:
        raise ValueError(f"unsupported layouts: {lq}, {lk}, {lo}")
    if q.ndim != (3 if lq == "TND" else 4) or min(q.shape) <= 0:
        raise ValueError("Q must have a nonempty shape matching its layout")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError("FA4 Q/K/V must have the same float16 or bfloat16 dtype")
    nq = q.shape[1 if lq in ("TND", "BNSD") else 2]
    nk, dk, block_size = _kv_geometry(k, v, lk)
    if dk != q.shape[-1]:
        raise ValueError("Q/K head dimensions must match")
    if nq % nk:
        raise ValueError("Q heads must be divisible by KV heads")
    paged = lk.startswith("PA_")
    for tensor in (k, v):
        if any(s <= 0 for s in tensor.stride()):
            raise ValueError("K/V strides must be positive")
        if not paged and not tensor.is_contiguous():
            raise ValueError("non-paged K/V must be contiguous")
        if paged:
            inner = 1
            first_inner = 1 if lk == "PA_BBND" else 2
            for dim in range(tensor.ndim - 1, first_inner - 1, -1):
                if tensor.shape[dim] != 1 and tensor.stride(dim) != inner:
                    raise ValueError("unsupported inner KV cache stride")
                inner *= tensor.shape[dim]
    mode, left, right = (
        arguments[name] for name in ("mask_mode", "win_left", "win_right")
    )
    if (
        any(type(x) is not int for x in (mode, left, right))
        or mode not in (0, 3, 4)
        or min(left, right) < -1
    ):
        raise ValueError("mask_mode must be 0/3/4 and windows integers >= -1")
    if mode in (0, 3) and (left, right) != (-1, -1):
        raise ValueError("no-mask/causal mode requires win_left=win_right=-1")
    mask = arguments["attn_mask"]
    if mode == 0 and mask is not None:
        raise ValueError("no-mask mode requires attn_mask=None")
    if mode in (3, 4) and mask is None:
        raise ValueError("causal/window mode requires the compressed attention mask")
    if mask is not None and (mask.dtype != torch.int8 or mask.shape != (2048, 2048)):
        raise ValueError("attn_mask must be int8 with shape (2048, 2048)")
    sinks = arguments["sinks"]
    if sinks is not None and (
        sinks.dtype != torch.float32 or sinks.shape not in ((nq,), (0,))
    ):
        raise ValueError("sinks must be float32 with shape (num_heads_q,) or (0,)")
    if type(arguments["return_softmax_lse"]) is not bool:
        raise ValueError("return_softmax_lse must be bool")
    if lq == "TND":
        q_capacity = _sequence_lengths(
            arguments["cu_seqlens_q"], q.shape[0], "cu_seqlens_q"
        )
    else:
        if arguments["cu_seqlens_q"] is not None:
            raise ValueError("cu_seqlens_q requires TND")
        q_capacity = [q.shape[2 if lq == "BNSD" else 1]] * q.shape[0]
    batch = len(q_capacity)
    if not 0 < batch < 65536:
        raise ValueError("batch must be in (0, 65536)")
    table = arguments["block_table"]
    if paged:
        if (
            table is None
            or table.dtype != torch.int32
            or table.ndim != 2
            or table.shape[0] != batch
        ):
            raise ValueError(
                "paged KV requires int32 block_table with one row per batch"
            )
        if block_size % 16 or block_size <= 0:
            raise ValueError("paged KV block_size must be a positive multiple of 16")
        if arguments["seqused_kv"] is None:
            raise ValueError("paged KV requires seqused_kv")
        kv_capacity = [table.shape[1] * block_size] * batch
    elif lk == "TND":
        kv_capacity = _sequence_lengths(
            arguments["cu_seqlens_kv"], k.shape[0], "cu_seqlens_kv"
        )
    else:
        if k.shape[0] != batch:
            raise ValueError("Q and KV batch sizes must match")
        kv_capacity = [block_size] * batch
    if not paged and table is not None:
        raise ValueError("block_table requires a paged KV layout")
    if lk != "TND" and arguments["cu_seqlens_kv"] is not None:
        raise ValueError("cu_seqlens_kv requires TND KV")
    if len(kv_capacity) != batch:
        raise ValueError("Q and KV must have the same batch count")
    lengths = []
    for name, layout, capacity in (("q", lq, q_capacity), ("kv", lk, kv_capacity)):
        used = arguments[f"seqused_{name}"]
        effective = (
            _int_vector(used, f"seqused_{name}", batch)
            if used is not None
            else capacity
        )
        if any(x < 0 or x > cap for x, cap in zip(effective, capacity)):
            raise ValueError(f"seqused_{name} exceeds physical capacity")
        maximum = arguments[f"max_seqlen_{name}"]
        if (
            type(maximum) is not int
            or maximum < -1
            or (maximum >= 0 and maximum < max(effective))
        ):
            raise ValueError(
                f"max_seqlen_{name} must cover every effective sequence or be -1"
            )
        if layout in ("BSND", "BNSD") and used is None and maximum == -1:
            raise ValueError(f"{layout} requires seqused_{name} or max_seqlen_{name}")
        lengths.append(effective)
    if paged:
        for b, length in enumerate(lengths[1]):
            ids = table[b, : (length + block_size - 1) // block_size]
            if ((ids < 0) | (ids >= k.shape[0])).any().item():
                raise ValueError("block_table references a page outside the KV cache")
    return tuple(lengths)


def _sequence(tensor, layout, batch, length, cumulative=None, table=None):
    """Gather logical tokens on the original device, retaining their dtype."""
    if layout == "TND":
        start = int(cumulative[batch].item())
        return tensor[start : start + length]
    if layout == "BSND":
        return tensor[batch, :length]
    if layout == "BNSD":
        return tensor[batch, :, :length].transpose(0, 1)
    bs = tensor.shape[3 if layout == "PA_NZ" else 1 if layout == "PA_BBND" else 2]
    pages = tensor.index_select(0, table[batch, : (length + bs - 1) // bs].long())
    if layout == "PA_BNBD":
        pages = pages.permute(0, 2, 1, 3)
    elif layout == "PA_NZ":
        pages = pages.permute(0, 3, 1, 2, 4).flatten(-2)
    return pages.reshape(-1, pages.shape[-2], pages.shape[-1])[:length]


def _load_fa4(device):
    if not torch.cuda.is_available():
        raise RuntimeError("FA4 third party requires an available CUDA device")
    major, minor = torch.cuda.get_device_capability(device)
    if major not in (8, 9, 10, 11, 12):
        raise RuntimeError(
            f"FA4 third party does not support CUDA compute capability {major}.{minor}"
        )
    try:
        from flash_attn.cute import flash_attn_varlen_func
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"FA4 third party could not load flash_attn.cute on {device}. "
            f"Install flash-attn-4 and its CUDA dependencies on the GPU worker. {exc}"
        ) from exc
    return flash_attn_varlen_func


def _fa4_attention(flash_attn_varlen_func, arguments, q_lengths, k_lengths):
    q, k, v = (arguments[name] for name in ("q", "k", "v"))
    lq, lk, lo = (arguments[name] for name in ("layout_q", "layout_kv", "layout_out"))
    return_lse = arguments["return_softmax_lse"]
    mode = arguments["mask_mode"]
    window = tuple(
        arguments[name] if mode == 4 and arguments[name] >= 0 else None
        for name in ("win_left", "win_right")
    )
    sinks = arguments["sinks"]
    if sinks is not None and sinks.numel() == 0:
        sinks = None

    direct = (
        lq == lk == "TND"
        and arguments["seqused_q"] is None
        and arguments["seqused_kv"] is None
    )
    if direct:
        packed_q, packed_k, packed_v = q, k, v
        cuq, cuk = arguments["cu_seqlens_q"], arguments["cu_seqlens_kv"]
    else:
        packed_q = torch.cat(
            [
                _sequence(q, lq, b, length, arguments["cu_seqlens_q"])
                for b, length in enumerate(q_lengths)
            ]
        ).contiguous()
        packed_k, packed_v = [
            torch.cat(
                [
                    _sequence(
                        t,
                        lk,
                        b,
                        length,
                        arguments["cu_seqlens_kv"],
                        arguments["block_table"],
                    )
                    for b, length in enumerate(k_lengths)
                ]
            ).contiguous()
            for t in (k, v)
        ]
        cuq, cuk = [
            torch.tensor([0, *lengths], dtype=torch.int32, device=q.device).cumsum(
                0, dtype=torch.int32
            )
            for lengths in (q_lengths, k_lengths)
        ]

    try:
        out, lse = flash_attn_varlen_func(
            packed_q,
            packed_k,
            packed_v,
            cu_seqlens_q=cuq,
            cu_seqlens_k=cuk,
            max_seqlen_q=arguments["max_seqlen_q"]
            if arguments["max_seqlen_q"] >= 0
            else max(q_lengths),
            max_seqlen_k=arguments["max_seqlen_kv"]
            if arguments["max_seqlen_kv"] >= 0
            else max(k_lengths),
            softmax_scale=arguments["softmax_scale"],
            causal=mode == 3,
            window_size=window,
            learnable_sink=sinks,
            return_lse=return_lse,
        )
    except (
        AssertionError,
        TypeError,
        ValueError,
        RuntimeError,
        ImportError,
        OSError,
    ) as exc:
        raise RuntimeError(
            f"FA4 flash_attn_varlen_func failed on {q.device} "
            f"for D={packed_q.shape[-1]}, DV={packed_v.shape[-1]} ({type(exc).__name__}): {exc}"
        ) from exc

    if (
        out is None
        or out.shape != (*packed_q.shape[:-1], packed_v.shape[-1])
        or out.dtype != q.dtype
    ):
        raise ValueError("FA4 returned an unexpected attention shape or dtype")
    if return_lse:
        total_q, heads, _ = packed_q.shape
        if lse is None or lse.shape != (heads, total_q) or lse.dtype != torch.float32:
            raise ValueError("FA4 must return FP32 LSE with shape (heads, total_q)")

    if direct:
        output, result_lse = out, lse
    else:
        output = out.new_zeros((*q.shape[:-1], out.shape[-1]))
        result_lse = None
        if return_lse:
            lse_shape = (
                (heads, q.shape[0])
                if lq == "TND"
                else (q.shape[0], heads, q.shape[2 if lq == "BNSD" else 1])
            )
            # The packed call has no output for the physical Q padding slots.
            result_lse = lse.new_full(lse_shape, float("inf"))
        start = 0
        for b, length in enumerate(q_lengths):
            end = start + length
            if lq == "TND":
                target = int(arguments["cu_seqlens_q"][b].item())
                output[target : target + length] = out[start:end]
                if return_lse:
                    result_lse[:, target : target + length] = lse[:, start:end]
            else:
                if lq == "BSND":
                    output[b, :length] = out[start:end]
                else:
                    output[b, :, :length] = out[start:end].transpose(0, 1)
                if return_lse:
                    result_lse[b, :, :length] = lse[:, start:end]
            start = end
    if lq == "BNSD" and lo == "BSND":
        output = output.permute(0, 2, 1, 3).contiguous()
    return output, result_lse if return_lse else torch.zeros(
        1, dtype=torch.float32, device=q.device
    )


class FlashAttnThirdParty:
    def __call__(
        self,
        q,
        k,
        v,
        block_table=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        seqused_q=None,
        seqused_kv=None,
        sinks=None,
        attn_mask=None,
        metadata=None,
        softmax_scale=1.0,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        max_seqlen_q=-1,
        max_seqlen_kv=-1,
        layout_q="BSND",
        layout_kv="BSND",
        layout_out="BSND",
        return_softmax_lse=False,
        dropout_p=0.0,
        seed=None,
        offset=None,
        **kwargs,
    ):
        arguments = dict(locals())
        arguments.pop("self")
        arguments.pop("kwargs")
        if q.device.type == "cpu":
            from .golden import FlashAttnGolden, _run_reference

            for name, value in arguments.items():
                if torch.is_tensor(value) and value.device.type != "cpu":
                    raise ValueError(f"{name} must be on CPU for the CPU third party")
            with torch.no_grad():
                return _run_reference(FlashAttnGolden, arguments)
        if q.device.type != "cuda":
            raise RuntimeError(
                "FlashAttn third party requires CPU inputs or CUDA inputs for FA4"
            )
        if dropout_p != 0.0 or seed is not None or offset is not None:
            raise ValueError(
                "FA4 third party does not support deterministic dropout (dropout_p, seed, offset)"
            )
        for name in (
            "k",
            "v",
            "block_table",
            "cu_seqlens_q",
            "cu_seqlens_kv",
            "seqused_q",
            "seqused_kv",
            "sinks",
        ):
            value = arguments[name]
            if value is not None and value.device != q.device:
                raise ValueError(f"{name} must be on the same CUDA device as Q")
        flash_attn_varlen_func = _load_fa4(q.device)
        lengths = _validate_cuda_inputs(arguments)
        with torch.cuda.device(q.device), torch.no_grad():
            return _fa4_attention(flash_attn_varlen_func, arguments, *lengths)


def as_float32(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32)


def pre_compare(*outputs):
    if len(outputs) != 4:
        raise ValueError("FlashAttn expects two device and two golden outputs")
    for index, (actual, expected) in enumerate(zip(outputs[:2], outputs[2:])):
        if expected is None and index == 1:
            continue
        if actual is None or expected is None:
            raise ValueError(f"FlashAttn output {index} is missing")
        actual, expected = as_float32(actual), as_float32(expected)
        if actual.shape != expected.shape:
            raise ValueError(
                f"FlashAttn output {index} shape mismatch: {actual.shape} vs {expected.shape}"
            )
        if np.isnan(actual).any() or np.isnan(expected).any():
            raise ValueError(f"FlashAttn output {index} contains NaN")
    return outputs
