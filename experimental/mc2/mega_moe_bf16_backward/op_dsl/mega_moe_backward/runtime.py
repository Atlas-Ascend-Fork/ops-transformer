# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BF16 grouped backward input binding and externally routed single-rank adapter."""

from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import NamedTuple

from .schedule import PACK_ROWS, make_schedule


class GroupedGradients(NamedTuple):
    dx: object
    dalpha: object
    dw1: object
    dw2: object


@dataclass(frozen=True)
class GroupedStep:
    program: object
    arguments: tuple
    row_index: object
    outputs: GroupedGradients

    def launch(self):
        """Run the device kernel using the packed inputs and reusable outputs."""
        if self.program is not None:
            self.program(*self.arguments)

    def __call__(self):
        self.launch()
        dx, dalpha, dw1, dw2 = self.outputs
        if not self.row_index.numel():
            return GroupedGradients(dx[:0], dalpha[:0], dw1, dw2)
        return GroupedGradients(
            dx.index_select(0, self.row_index),
            dalpha.index_select(0, self.row_index),
            dw1,
            dw2,
        )


def prepare_grouped(
    x,
    dy,
    alpha,
    w1,
    w2,
    counts,
    *,
    reserve=None,
    activation_clamp=10.0,
    cores=None,
    row_capacity=None,
    program=None,
    device=None,
    panel=256,
):
    """Bind expert-contiguous inputs for a single Ascend device.

    W1 is [E,H,2I] with gate columns first, and W2 is [E,I,H]. X and dY
    are [sum(counts),H]. Python counts describe expert intervals in row order.
    A reserve, when supplied, contains the two unclamped BF16 [M,I] tensors.
    A bound step borrows its weight tensors and owns packed copies of its rows.
    Use the binding and its reusable outputs on one stream.
    CPU tensors require an explicit target, such as device="npu:0".
    """
    import torch

    counts = tuple(index(count) for count in counts)
    if x.ndim != 2 or w2.ndim != 3:
        raise ValueError("expected X[M,H] and W2[E,I,H]")
    rows, hidden = x.shape
    experts, intermediate, _ = w2.shape
    if len(counts) != experts or not counts or min(counts) < 0 or sum(counts) != rows:
        raise ValueError(
            "counts must contain one non-negative row count per expert and sum to M"
        )
    if not hidden or not intermediate or hidden % 64 or intermediate % 64:
        raise ValueError("H and I must be positive multiples of 64")
    if activation_clamp is not None:
        activation_clamp = float(activation_clamp)
        if not isfinite(activation_clamp) or activation_clamp < 0:
            raise ValueError(
                "activation_clamp must be a finite non-negative number or None"
            )
    if device is None and x.device.type == "cpu":
        raise ValueError(
            "CPU inputs require an explicit Ascend NPU device, e.g. device='npu:0'"
        )
    target = x.device if device is None else torch.device(device)
    if target.type != "npu":
        raise ValueError("the target device must be an Ascend NPU")
    if x.device.type != "cpu" and x.device != target:
        raise ValueError(f"inputs must be on {target} or on CPU for host-side packing")

    def require(name, tensor, shape):
        if (
            tensor.device != x.device
            or tensor.dtype != torch.bfloat16
            or tensor.shape != shape
        ):
            raise ValueError(f"{name} must be BF16 on {x.device} with shape {shape}")

    for name, tensor, shape in (
        ("x", x, (rows, hidden)),
        ("dy", dy, (rows, hidden)),
        ("alpha", alpha, (rows,)),
        ("w1", w1, (experts, hidden, 2 * intermediate)),
        ("w2", w2, (experts, intermediate, hidden)),
    ):
        require(name, tensor, shape)
    if reserve is not None:
        gate, up = reserve
        require("gate reserve", gate, (rows, intermediate))
        require("up reserve", up, (rows, intermediate))

    import cannbotdsl as dsl

    hardware_cores = int(
        dsl.get_platform_info(stream=torch.npu.current_stream(target)).cube_core_num
    )
    cores = hardware_cores if cores is None else index(cores)
    if not 1 <= cores <= hardware_cores:
        raise ValueError(
            f"cores={cores} is outside the resident limit of {hardware_cores}"
        )
    row_capacity = rows if row_capacity is None else index(row_capacity)
    recompute = reserve is None
    padded, capacity, tasks, lengths, row_index, valid, empty = make_schedule(
        counts, hidden, intermediate, cores, row_capacity, recompute, panel
    )

    def make(shape):
        return torch.empty(shape, dtype=torch.bfloat16, device=target)

    def metadata(data, dtype=torch.int32):
        return torch.tensor(data, dtype=dtype).to(target)

    source_rows = torch.tensor(row_index, dtype=torch.int64, device=x.device)
    row_index = source_rows.to(target)

    def pack(tensor, *, dtype=torch.bfloat16):
        packed = torch.zeros((padded, *tensor.shape[1:]), dtype=dtype, device=x.device)
        if rows:
            packed.index_copy_(0, source_rows, tensor.to(dtype))
        return packed.to(target)

    dx = make((padded, hidden))
    dalpha = make((padded,))
    dw1, dw2 = make(w1.shape), make(w2.shape)
    if empty:
        blank1 = torch.zeros(w1.shape[1:], dtype=w1.dtype).to(target)
        blank2 = torch.zeros(w2.shape[1:], dtype=w2.dtype).to(target)
        for expert in empty:
            dw1[expert].copy_(blank1)
            dw2[expert].copy_(blank2)
    outputs = GroupedGradients(dx, dalpha, dw1, dw2)
    if rows == 0:
        return GroupedStep(None, (), row_index, outputs)

    raw = (
        make((padded, 2 * intermediate))
        if recompute
        else pack(torch.cat(reserve, dim=1))
    )
    q = make((padded, intermediate))
    u = make((padded, intermediate))
    dd = make((padded, 2 * intermediate))
    vectors = metadata(valid + [0] * (padded // PACK_ROWS - len(valid)))
    from .activation import SCALAR_PITCH

    alpha_panel = torch.zeros(
        (rows, SCALAR_PITCH), dtype=torch.float32, device=x.device
    )
    alpha_panel[:, 0].copy_(alpha)
    args = (
        pack(x),
        pack(dy),
        pack(alpha_panel, dtype=torch.float32).flatten(),
        w1.contiguous().to(target),
        w2.contiguous().to(target),
        metadata(tasks),
        metadata(lengths),
        vectors,
        metadata([len(valid)]),
        raw,
        q,
        u,
        dd,
        *outputs,
    )
    if program is None:
        from .kernel import compile_program

        program = compile_program(
            hidden,
            intermediate,
            experts,
            cores,
            recompute,
            activation_clamp,
            padded,
            capacity,
            panel,
        )
    return GroupedStep(program, args, row_index, outputs)


@dataclass(frozen=True)
class RoutingPlan:
    """Stable expert order constructed from an externally selected local TopK."""

    tokens: int
    topk: int
    counts: tuple[int, ...]
    order: object
    experts_by_route: object


def plan_local_routes(topk_ids, experts):
    import torch

    if topk_ids.ndim != 2 or topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("topk_ids must be an integer [S,K] tensor")
    if experts < 1 or topk_ids.shape[1] < 1:
        raise ValueError("expert count and K must be positive")
    ids = topk_ids.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= experts):
        raise ValueError("topk_ids contain an out-of-range local expert")
    ordered = ids.sort(dim=1).values
    if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
        raise ValueError("each token must select distinct experts")
    flat = ids.flatten().clone()
    counts = tuple(torch.bincount(flat, minlength=experts).tolist())
    return RoutingPlan(*ids.shape, counts, flat.argsort(stable=True), ids.clone())


def mega_moe_backward(
    dy,
    x,
    topk_ids,
    topk_weights,
    w1,
    w2,
    *,
    routing_plan=None,
    routed_l1_reserve=None,
    shared_weight1=None,
    shared_weight2=None,
    shared_l1_reserve=None,
    activation_clamp=10.0,
    cores=None,
):
    """Return dX, dTopK, dW1, dW2 and the optional two shared dW tensors.

    Single rank entry for token-order external routes. Reserves use [M,I]
    in the routed execution order and [Es,S,I] in shared expert order.
    """
    import torch

    plan = (
        routing_plan
        if routing_plan is not None
        else plan_local_routes(topk_ids, len(w1))
    )
    tokens, topk = plan.tokens, plan.topk
    if (
        len(plan.counts) != len(w1)
        or x.shape != dy.shape
        or len(x) != tokens
        or topk_weights.shape != (tokens, topk)
        or topk_ids.shape != (tokens, topk)
    ):
        raise ValueError(
            "plan, inputs, routing tensor and weights have incompatible shapes"
        )
    if routing_plan is not None and not torch.equal(
        topk_ids.to("cpu", dtype=torch.int64), plan.experts_by_route
    ):
        raise ValueError("topk_ids do not match the saved routing plan")
    order = plan.order.to(x.device)
    source = order // topk
    routed_rows = len(order)
    grouped_x = x.index_select(0, source)
    grouped_dy = dy.index_select(0, source)
    alpha = topk_weights.reshape(-1).index_select(0, order)
    counts, reserve = plan.counts, routed_l1_reserve
    shared = 0
    if shared_weight1 is not None or shared_weight2 is not None:
        if (
            shared_weight1 is None
            or shared_weight2 is None
            or len(shared_weight1) != len(shared_weight2)
        ):
            raise ValueError("shared W1 and W2 must contain the same number of experts")
        shared = len(shared_weight1)
        if shared == 0:
            raise ValueError("omit shared weights to disable the shared branch")
        if (routed_l1_reserve is None) != (shared_l1_reserve is None):
            raise ValueError(
                "routed and shared branches must both use reserves or both recompute"
            )
        grouped_x = torch.cat((grouped_x, x.repeat(shared, 1)))
        grouped_dy = torch.cat((grouped_dy, dy.repeat(shared, 1)))
        alpha = torch.cat((alpha, alpha.new_ones(shared * tokens)))
        if reserve is not None:
            reserve = tuple(
                torch.cat((routed, separate.flatten(0, 1)))
                for routed, separate in zip(reserve, shared_l1_reserve, strict=True)
            )
        w1 = torch.cat((w1, shared_weight1))
        w2 = torch.cat((w2, shared_weight2))
        counts += (tokens,) * shared
    elif shared_l1_reserve is not None:
        raise ValueError("shared reserve requires shared weights")

    grads = prepare_grouped(
        grouped_x,
        grouped_dy,
        alpha,
        w1,
        w2,
        counts,
        reserve=reserve,
        activation_clamp=activation_clamp,
        cores=cores,
    )()
    routed_dx = torch.empty_like(grads.dx[:routed_rows])
    routed_dx.index_copy_(0, order, grads.dx[:routed_rows])
    dalpha = torch.empty_like(topk_weights).contiguous()
    dalpha.view(-1).index_copy_(0, order, grads.dalpha[:routed_rows])
    hidden = x.shape[1]
    routed_dx = routed_dx.view(tokens, topk, hidden)
    dx = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(topk):
        dx.add_(routed_dx[:, slot].float())
    for extra in range(shared):
        begin = routed_rows + extra * tokens
        dx.add_(grads.dx[begin : begin + tokens].float())
    experts = len(plan.counts)
    return (
        dx.bfloat16(),
        dalpha,
        grads.dw1[:experts],
        grads.dw2[:experts],
        grads.dw1[experts:] if shared else None,
        grads.dw2[experts:] if shared else None,
    )
