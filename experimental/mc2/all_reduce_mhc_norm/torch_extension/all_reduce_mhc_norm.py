# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License").
# -----------------------------------------------------------------------------------------------------------
"""Torch extension adapter and TorchAir converter for AllReduceMhcNorm."""

import math
import os

import torch
import torch.distributed as dist
from cann_ops_transformer.op_builder import OpBuilder, get_as_library
from torch.library import impl


class _AllReduceMhcNormOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("npu_all_reduce_mhc_norm", category="mc2")

    def sources(self):
        return ["csrc/mc2/all_reduce_mhc_norm.cpp"]

    def include_paths(self):
        paths = super().include_paths()
        candidates = [
            os.path.join(
                self._cann_path,
                "opp/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/common",
            ),
            os.path.join(
                self._cann_path,
                "vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/common",
            ),
            os.path.join(
                self._cann_path,
                "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common",
            ),
            os.path.join(
                self._cann_path,
                "opp/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/common/op_kernel",
            ),
            os.path.join(
                self._cann_path,
                "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common/op_kernel",
            ),
        ]
        return paths + [path for path in candidates if os.path.isdir(path)]

    def schema(self):
        return (
            "npu_all_reduce_mhc_norm("
            "Tensor comm_context, Tensor h_out, Tensor residual, Tensor comb, Tensor post, "
            "Tensor fn, Tensor scale, Tensor base, Tensor pre, Tensor weight, "
            "int world_size, int hc_mult, int sinkhorn_iters, float norm_eps, float hc_eps"
            ") -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def npu_all_reduce_mhc_norm_meta(
            comm_context,
            h_out,
            residual,
            comb,
            post,
            fn,
            scale,
            base,
            pre,
            weight,
            world_size,
            hc_mult,
            sinkhorn_iters,
            norm_eps,
            hc_eps,
        ):
            if h_out.dim() != 2 or h_out.size(1) != 5120 or h_out.size(0) not in (6, 8):
                raise ValueError("h_out must have shape [T, 5120] with T=6 or T=8")
            if world_size < 2 or world_size > 8:
                raise ValueError("world_size must be in [2, 8]")
            if hc_mult != 4 or sinkhorn_iters < 1 or sinkhorn_iters > 20:
                raise ValueError(
                    "hc_mult must be 4 and sinkhorn_iters must be in [1, 20]"
                )
            if (
                not math.isfinite(norm_eps)
                or norm_eps <= 0
                or not math.isfinite(hc_eps)
                or hc_eps <= 0
            ):
                raise ValueError("norm_eps and hc_eps must be finite positive values")
            if (
                comm_context.dtype != torch.int32
                or comm_context.dim() != 1
                or comm_context.numel() != 258
            ):
                raise ValueError("comm_context must be int32[258]")
            return (
                torch.empty_like(h_out),
                torch.empty_like(residual),
                torch.empty_like(h_out),
                torch.empty_like(post),
                torch.empty_like(comb),
                torch.empty_like(pre),
                torch.empty_like(h_out),
            )


_builder = _AllReduceMhcNormOpBuilder()
_builder._ensure_initialized()
URMA_CONTEXT_TAG = "all_reduce_mhc_norm_urma_v2"
MIN_HCCL_BUFFER_BYTES = 1311264
_CONTEXT_CACHE = {}


@impl(get_as_library(), _builder.name, "PrivateUse1")
def _npu_all_reduce_mhc_norm(
    comm_context,
    h_out,
    residual,
    comb,
    post,
    fn,
    scale,
    base,
    pre,
    weight,
    world_size,
    hc_mult,
    sinkhorn_iters,
    norm_eps,
    hc_eps,
):
    return _builder.load().npu_all_reduce_mhc_norm(
        comm_context,
        h_out,
        residual,
        comb,
        post,
        fn,
        scale,
        base,
        pre,
        weight,
        world_size,
        hc_mult,
        sinkhorn_iters,
        norm_eps,
        hc_eps,
    )


def _check_group(group, device):
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("initialize torch.distributed with an HCCL backend first")
    if group is None:
        raise ValueError("all_reduce_mhc_norm requires a ProcessGroup")
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    if not 2 <= world_size <= 8 or not 0 <= rank < world_size:
        raise ValueError("the HCCL ProcessGroup must contain 2..8 ranks")
    if dist.get_backend(group) != "hccl":
        raise ValueError("all_reduce_mhc_norm requires an HCCL ProcessGroup")
    group_name = group._get_backend(device).get_hccl_comm_name(rank)
    return rank, world_size, group_name


def _prepare_comm_context(group, device):
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "all-reduce mHC context preparation must run before graph compilation"
        )
    rank_id, rank_size, group_name = _check_group(group, device)
    device_index = int(device.index)
    # Keep the device in the local cache key because the same group name can
    # be used by more than one NPU in a process.
    key = (group_name, device_index)
    cached = _CONTEXT_CACHE.get(key)
    if cached is None:
        module = _builder.load()
        context_tag = f"{group_name}:{URMA_CONTEXT_TAG}"
        context = module.create_urma_context(group_name, context_tag)
        buffer_size = module.get_hccl_buffer_size(group_name)
        if buffer_size < MIN_HCCL_BUFFER_BYTES:
            raise RuntimeError(
                f"HCCL buffer is too small for all-reduce mHC: {buffer_size} bytes"
            )
        cached = (context, buffer_size)
        _CONTEXT_CACHE[key] = cached
    context, buffer_size = cached
    if context.dtype != torch.int32 or context.numel() != 258:
        raise RuntimeError(
            f"invalid AllReduce mHC communication context shape: {tuple(context.shape)}"
        )
    return context, buffer_size, rank_id, rank_size, group_name


def npu_all_reduce_mhc_norm(
    h_out,
    residual,
    comb,
    post,
    fn,
    scale,
    base,
    pre,
    weight,
    group,
    *,
    hc_mult=4,
    sinkhorn_iters=20,
    norm_eps=1e-20,
    hc_eps=1e-6,
):
    """Run the fused operation eagerly with an external HCCL ProcessGroup.

    All ranks must use the same token count and launch order. Keep the group
    alive until all submitted kernels complete, and serialize launches that
    share this group's communication window.
    """
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "this is an eager entry point; prepare and pass an explicit context "
            "before graph compilation/capture"
        )
    if not isinstance(h_out, torch.Tensor) or h_out.device.type != "npu":
        raise ValueError("h_out must be an NPU Tensor")
    with torch.npu.device(h_out.device):
        context, _, _, world_size, _ = _prepare_comm_context(group, h_out.device)
        return torch.ops.cann_ops_transformer.npu_all_reduce_mhc_norm(
            context,
            h_out,
            residual,
            comb,
            post,
            fn,
            scale,
            base,
            pre,
            weight,
            world_size,
            hc_mult,
            sinkhorn_iters,
            norm_eps,
            hc_eps,
        )


try:
    import torchair
    from torchair.ge import attr
    from torchair.ge._ge_graph import Tensor
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )
except ImportError:  # TorchAir is optional for eager users.
    torchair = None


if torchair is not None:

    @register_fx_node_ge_converter(
        torch.ops.cann_ops_transformer.npu_all_reduce_mhc_norm.default
    )
    def convert_npu_all_reduce_mhc_norm(
        comm_context: Tensor,
        h_out: Tensor,
        residual: Tensor,
        comb: Tensor,
        post: Tensor,
        fn: Tensor,
        scale: Tensor,
        base: Tensor,
        pre: Tensor,
        weight: Tensor,
        world_size: int = 8,
        hc_mult: int = 4,
        sinkhorn_iters: int = 20,
        norm_eps: float = 1e-20,
        hc_eps: float = 1e-6,
    ):
        if comm_context is None:
            raise RuntimeError("AllReduceMhcNorm graph capture requires comm_context")
        return torchair.ge.custom_op(
            "AllReduceMhcNorm",
            inputs={
                "comm_context": comm_context,
                "h_out": h_out,
                "residual": residual,
                "comb": comb,
                "post": post,
                "fn": fn,
                "scale": scale,
                "base": base,
                "pre": pre,
                "weight": weight,
            },
            attrs={
                "world_size": attr.Int(world_size),
                "norm_eps": attr.Float(norm_eps),
                "hc_eps": attr.Float(hc_eps),
                "hc_mult": attr.Int(hc_mult),
                "sinkhorn_iters": attr.Int(sinkhorn_iters),
            },
            outputs=["reduced", "z", "y", "new_post", "new_comb", "new_pre", "norm"],
        )


__all__ = ["npu_all_reduce_mhc_norm"]
