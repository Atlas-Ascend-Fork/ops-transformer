"""Packed weight ABI for the fixed-owner MIX forward."""

import cannbotdsl as dsl

from ..schedule.forward import fixed_owner_body
from .routed import RoutedA8W8Resources
from .shared import SharedResources


def make_fixed_forward(layout, schedule):
    c = layout.config

    @dsl.kernel
    class FixedOwnerForward:
        def __init__(self):
            self.shared = SharedResources(c.tokens, c.hidden, c.intermediate, c.cores)
            self.routed = RoutedA8W8Resources(layout, self.shared.gmm1)

        def __call__(
            self,
            x,
            ids,
            alpha,
            w1,
            s1,
            w2,
            s2,
            peers,
            rank,
            workspace,
            y,
            sw1: dsl.Tensor,
            ss1: dsl.Tensor,
            sw2: dsl.Tensor,
            ss2: dsl.Tensor,
            reserve_a: dsl.Tensor = None,
            reserve_b: dsl.Tensor = None,
            shared_reserve_a: dsl.Tensor = None,
            shared_reserve_b: dsl.Tensor = None,
        ):
            fixed_owner_body(
                schedule,
                self.routed,
                self.shared,
                (x, ids, alpha, peers, rank, workspace),
                ((w1, s1), (w2, s2), (sw1, ss1), (sw2, ss2)),
                (y, reserve_a, reserve_b, shared_reserve_a, shared_reserve_b),
            )

    @dsl.host
    def launch(
        x,
        ids,
        alpha,
        w1,
        s1,
        w2,
        s2,
        peers,
        rank,
        workspace,
        y,
        sw1: dsl.Tensor = None,
        ss1: dsl.Tensor = None,
        sw2: dsl.Tensor = None,
        ss2: dsl.Tensor = None,
        reserve_a: dsl.Tensor = None,
        reserve_b: dsl.Tensor = None,
        shared_reserve_a: dsl.Tensor = None,
        shared_reserve_b: dsl.Tensor = None,
    ):
        FixedOwnerForward()[c.cores](
            x,
            ids,
            alpha,
            w1,
            s1,
            w2,
            s2,
            peers,
            rank,
            workspace,
            y,
            sw1,
            ss1,
            sw2,
            ss2,
            reserve_a,
            reserve_b,
            shared_reserve_a,
            shared_reserve_b,
        )

    return launch
