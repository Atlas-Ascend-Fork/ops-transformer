"""BF16 weight ABI for the fixed-owner MIX forward."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d

from ..common.config import LARGE_TOKEN_BATCH
from ..routing.dispatch_records import DispatchResources
from ..routing.input import SendMaskResources
from ..schedule.forward import fixed_owner_body
from .activation import SLOT_BYTES
from .gmm import Bf16GmmResources


class Bf16ForwardResources:
    def __init__(self, layout):
        c = layout.config
        self.layout = layout
        self.tokens, self.hidden, self.intermediate = c.tokens, c.hidden, c.intermediate
        self.experts, self.cores, self.ranks, self.topk = (
            c.local_experts,
            c.cores,
            c.ranks,
            c.topk,
        )
        self.groups, self.ring_rows, self.ready_stride = (
            layout.groups,
            layout.ring_rows,
            layout.ready_stride,
        )
        self.gmm2_group_rows = (
            4 if c.intermediate % 512 == 0 or c.tokens >= LARGE_TOKEN_BATCH else 3
        )
        self.cube = Bf16GmmResources()
        self.send = SendMaskResources(layout.send)
        self.extra_send = (
            self.send
            if layout.extra_send is layout.send
            else SendMaskResources(layout.extra_send)
        )
        self.dispatch = DispatchResources(layout.dispatch)
        ub = dsl.UB.view((2 * SLOT_BYTES,), dtype=d.uint8)
        slots = (ub[:SLOT_BYTES,], ub[SLOT_BYTES:,])
        self.gate_output = dsl.make_ring_buffer(slots)
        self.gate_input = dsl.make_ring_buffer(slots)


def make_w16_forward(layout, schedule):
    c = layout.config

    @dsl.kernel
    class W16Forward:
        def __init__(self):
            self.ctx = Bf16ForwardResources(layout)

        def __call__(
            self,
            x,
            ids,
            alpha,
            w1,
            w2,
            peers,
            rank,
            workspace,
            y,
            sw1: dsl.Tensor,
            sw2: dsl.Tensor,
            reserve_a: dsl.Tensor,
            reserve_b: dsl.Tensor,
            shared_reserve_a: dsl.Tensor,
            shared_reserve_b: dsl.Tensor,
        ):
            fixed_owner_body(
                schedule,
                self.ctx,
                self.ctx,
                (x, ids, alpha, peers, rank, workspace),
                (w1, w2, sw1, sw2),
                (y, reserve_a, reserve_b, shared_reserve_a, shared_reserve_b),
            )

    @dsl.host
    def launch(
        x,
        ids,
        alpha,
        w1,
        w2,
        peers,
        rank,
        workspace,
        y,
        sw1: dsl.Tensor = None,
        sw2: dsl.Tensor = None,
        reserve_a: dsl.Tensor = None,
        reserve_b: dsl.Tensor = None,
        shared_reserve_a: dsl.Tensor = None,
        shared_reserve_b: dsl.Tensor = None,
    ):
        W16Forward()[c.cores](
            x,
            ids,
            alpha,
            w1,
            w2,
            peers,
            rank,
            workspace,
            y,
            sw1,
            sw2,
            reserve_a,
            reserve_b,
            shared_reserve_a,
            shared_reserve_b,
        )

    return launch
