# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK third-party FlashMla execution and pre-comparison checks."""

import numpy as np
import torch

from .golden import FlashMlaGolden, gather_pages


_PAGE_SIZE = 64
_INSTALL_HINT = (
    "Install DeepSeek FlashMLA at revision ba89a3466e9470ad08ab39738d4e7bb66989e1e7 "
    "on the GPU worker."
)


def load_flash_mla(device):
    if not torch.cuda.is_available():
        raise RuntimeError("FlashMLA third party requires an available CUDA device")
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) != (9, 0):
        raise RuntimeError(
            f"DeepSeek FlashMLA dense decode requires SM90a, got SM{major}{minor}"
        )
    try:
        from flash_mla import flash_mla_with_kvcache, get_mla_metadata
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"Could not load FlashMLA on {device}. {_INSTALL_HINT}"
        ) from exc
    return get_mla_metadata, flash_mla_with_kvcache


def _int_vector(tensor, name, count):
    if tensor is None or tensor.dtype != torch.int32 or tensor.shape != (count,):
        raise ValueError(f"{name} must be int32 with shape ({count},)")
    return tensor.tolist()


def flash_mla_attention(arguments, get_mla_metadata, flash_mla_with_kvcache):
    q = arguments["q"]
    cache = arguments["k_cache"]
    layout_q, layout_kv, layout_out = (
        arguments[name] for name in ("layout_q", "layout_kv", "layout_out")
    )
    layout_out = "BSND" if layout_out is None else layout_out
    out_layouts = (layout_q, "NTD") if layout_q == "TND" else (layout_q,)
    if layout_out not in out_layouts:
        raise ValueError(f"unsupported output layout: {layout_q} -> {layout_out}")
    if q.ndim != (3 if layout_q == "TND" else 4):
        raise ValueError(f"q rank does not match {layout_q}")
    if q.dtype not in (torch.float16, torch.bfloat16) or cache.dtype != q.dtype:
        raise ValueError("FlashMLA requires matching FP16 or BF16 Q and KV")
    mode = arguments["mask_mode"]
    window = (arguments["win_left"], arguments["win_right"])
    if mode == 4:
        if window not in ((-1, -1), (-1, 0)):
            raise ValueError(
                "DeepSeek FlashMLA dense decode does not support these window bounds"
            )
        causal = window == (-1, 0)
    elif mode in (0, 3):
        if window != (-1, -1):
            raise ValueError("mask_mode 0 and 3 require win_left=win_right=-1")
        causal = mode == 3
    else:
        raise ValueError("FlashMLA supports no-mask and right-aligned causal attention")
    mask = arguments["attn_mask"]
    if mode == 0:
        if mask is not None:
            raise ValueError("Unmasked FlashMLA requires attn_mask=None")
    else:
        if mask is None or mask.shape != (2048, 2048) or mask.dtype != torch.int8:
            raise ValueError(
                "FlashMla requires an INT8 compressed mask of shape (2048, 2048)"
            )
        # Only the standard CANN template can be represented by the causal flag.
        indices = torch.arange(mask.shape[0], device=mask.device)
        if not torch.equal(mask, indices[:, None] < indices[None, :]):
            raise ValueError(
                "FlashMla requires the standard upper-triangular mask template"
            )
    sinks = arguments["sinks"]

    head_dim_v = arguments["head_dim_v"]
    geo = FlashMlaGolden._derive_geometry(q, cache, layout_q, layout_kv, head_dim_v)
    block_size, heads = geo["block_size"], geo["num_heads_q"]
    if block_size <= 0:
        raise ValueError("FlashMLA requires a positive KV page size")
    if heads <= 0:
        raise ValueError("FlashMLA requires at least one query head")
    if sinks is not None and sinks.numel():
        raise ValueError("DeepSeek FlashMLA dense decode does not support sinks")

    block_table = arguments["block_table"]
    cache_seqlens = arguments["cache_seqlens"]
    cu_q = arguments["cu_seqlens_q"]
    if layout_q == "TND":
        if cu_q is None or cu_q.numel() < 2:
            raise ValueError("TND requires cu_seqlens_q with at least two entries")
        offsets = _int_vector(cu_q, "cu_seqlens_q", cu_q.numel())
        capacities = [end - start for start, end in zip(offsets, offsets[1:])]
        if offsets[0] != 0 or offsets[-1] != q.shape[0] or min(capacities) < 0:
            raise ValueError("cu_seqlens_q must monotonically cover the TND tensor")
        q = q.unsqueeze(0)
    else:
        if cu_q is not None and cu_q.numel():
            raise ValueError("cu_seqlens_q requires TND")
        if layout_q == "BNSD":
            q = q.transpose(1, 2)
        capacities = [q.shape[1]] * q.shape[0]
        offsets = [0] * q.shape[0]
    batch = len(capacities)
    used_q = arguments["seqused_q"]
    q_lengths = (
        capacities
        if used_q is None or used_q.numel() == 0
        else _int_vector(used_q, "seqused_q", batch)
    )
    kv_lengths = _int_vector(cache_seqlens, "cache_seqlens", batch)
    if any(not 0 <= length <= cap for length, cap in zip(q_lengths, capacities)):
        raise ValueError("seqused_q exceeds physical query capacity")
    if q_lengths != capacities:
        raise ValueError(
            "GPU comparison requires seqused_q to cover every physical query row. "
            "FlashMLA does not return outputs for unused query rows."
        )
    if (
        block_table is None
        or block_table.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.shape[0] != batch
    ):
        raise ValueError(
            "block_table must be an int32 matrix with one row per sequence"
        )
    if any(
        not 0 <= length <= block_table.shape[1] * block_size for length in kv_lengths
    ):
        raise ValueError("cache_seqlens exceeds block_table capacity")

    subpages, remainder = divmod(block_size, _PAGE_SIZE)
    if not remainder:
        if layout_kv == "PA_NZ":
            paged_cache = cache.permute(0, 3, 1, 2, 4).flatten(-2)
        elif layout_kv == "PA_BNBD":
            paged_cache = cache.transpose(1, 2)
        else:
            paged_cache = cache
        # Split each physical page in place and map its ID to consecutive GPU pages.
        paged_cache = paged_cache.contiguous().view(-1, _PAGE_SIZE, 1, q.shape[-1])
        page_offsets = torch.arange(subpages, dtype=torch.int32, device=q.device)
    # The capacity check guarantees each physical row receives a native result.
    out = q.new_empty((*q.shape[:-1], head_dim_v))
    return_lse = arguments["return_softmax_lse"]
    lse = (
        q.new_empty((q.shape[0], heads, q.shape[1]), dtype=torch.float32)
        if return_lse
        else None
    )
    for b, (sq, skv) in enumerate(zip(q_lengths, kv_lengths)):
        if sq == 0:
            continue
        num_pages = (skv + _PAGE_SIZE - 1) // _PAGE_SIZE
        if skv == 0:
            # The SM90a kernel still loads a physical page for a zero-length KV.
            gpu_cache = cache.new_zeros((1, _PAGE_SIZE, 1, q.shape[-1]))
            gpu_pages = block_table.new_zeros((1, 1))
        elif remainder:
            # Gather logical tokens before repaging when source page boundaries differ.
            kv = gather_pages(cache, block_table, b, skv, layout_kv)[0].transpose(0, 1)
            padding = num_pages * _PAGE_SIZE - skv
            gpu_cache = torch.nn.functional.pad(kv, (0, 0, 0, 0, 0, padding)).view(
                num_pages, _PAGE_SIZE, 1, q.shape[-1]
            )
            gpu_pages = torch.arange(num_pages, dtype=torch.int32, device=q.device)[
                None
            ]
        else:
            page_ids = block_table[b : b + 1, : (skv + block_size - 1) // block_size]
            if ((page_ids < 0) | (page_ids >= cache.shape[0])).any().item():
                raise ValueError("block_table references an invalid physical KV page")
            gpu_pages = (page_ids[..., None] * subpages + page_offsets).flatten(1)
            gpu_pages = gpu_pages[:, :num_pages].contiguous()
            gpu_cache = paged_cache

        start, end = offsets[b], offsets[b] + sq
        row = 0 if layout_q == "TND" else b
        query = q[row : row + 1, start:end].contiguous()
        lengths = cache_seqlens[b : b + 1].contiguous()
        try:
            sched_meta, _ = get_mla_metadata()
            batch_out, batch_lse = flash_mla_with_kvcache(
                query,
                gpu_cache,
                gpu_pages,
                lengths,
                head_dim_v,
                tile_scheduler_metadata=sched_meta,
                softmax_scale=arguments["softmax_scale"],
                causal=causal,
            )
        except (AssertionError, TypeError, RuntimeError) as exc:
            raise RuntimeError(
                f"DeepSeek FlashMLA dense decode failed on {q.device}. {_INSTALL_HINT} {exc}"
            ) from exc
        if (
            batch_out is None
            or batch_out.shape != (1, sq, heads, head_dim_v)
            or batch_out.dtype != q.dtype
            or batch_out.device != q.device
        ):
            raise ValueError(
                "FlashMLA returned an unexpected attention shape, dtype or device"
            )
        out[row, start:end] = batch_out[0]
        if return_lse:
            if (
                batch_lse is None
                or batch_lse.shape != (1, heads, sq)
                or batch_lse.dtype != torch.float32
                or batch_lse.device != q.device
            ):
                raise ValueError(
                    "FlashMLA returned an unexpected LSE shape, dtype or device"
                )
            lse[row, :, start:end] = batch_lse[0]

    if layout_q == "TND":
        out = out.squeeze(0)
        if layout_out == "NTD":
            out = out.transpose(0, 1).contiguous()
        if return_lse:
            lse = lse.squeeze(0)
    elif layout_q == "BNSD":
        out = out.transpose(1, 2).contiguous()
    return out, lse


class FlashMlaThirdParty:
    def __call__(
        self,
        q,
        k_cache,
        block_table=None,
        cache_seqlens=None,
        cu_seqlens_q=None,
        seqused_q=None,
        sinks=None,
        attn_mask=None,
        metadata=None,
        head_dim_v=512,
        softmax_scale=1.0,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        max_seqlen_q=-1,
        max_seqlen_kv=-1,
        layout_q="BSND",
        layout_kv="PA_BBND",
        layout_out="BSND",
        return_softmax_lse=False,
        **kwargs,
    ):
        arguments = dict(locals())
        arguments.pop("self")
        arguments.pop("kwargs")
        arguments.pop("metadata")
        if q.device.type not in ("cpu", "cuda"):
            raise RuntimeError("FlashMla third party requires CPU or CUDA inputs")
        for name, value in arguments.items():
            if torch.is_tensor(value) and value.device != q.device:
                raise ValueError(f"{name} must be on the same device as q")

        if q.device.type == "cpu":
            out, lse = FlashMlaGolden().forward_golden(**arguments, device_mode="cpu")
        else:
            with torch.cuda.device(q.device), torch.no_grad():
                out, lse = flash_mla_attention(arguments, *load_flash_mla(q.device))

        if torch.isnan(out).any() or (return_softmax_lse and torch.isnan(lse).any()):
            raise ValueError("FlashMla third-party output contains NaN")
        return out, lse


def as_float32(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32)


def pre_compare(*outputs):
    if len(outputs) != 4:
        raise ValueError("FlashMla expects two device and two golden outputs")
    for index, (actual, expected) in enumerate(zip(outputs[:2], outputs[2:])):
        if expected is None and index == 1:
            continue
        if actual is None or expected is None:
            raise ValueError(f"FlashMla output {index} is missing")
        actual, expected = as_float32(actual), as_float32(expected)
        if actual.shape != expected.shape:
            raise ValueError(
                f"FlashMla output {index} shape mismatch: {actual.shape} vs {expected.shape}"
            )
        if np.isnan(actual).any() or np.isnan(expected).any():
            raise ValueError(f"FlashMla output {index} contains NaN")
    return outputs
