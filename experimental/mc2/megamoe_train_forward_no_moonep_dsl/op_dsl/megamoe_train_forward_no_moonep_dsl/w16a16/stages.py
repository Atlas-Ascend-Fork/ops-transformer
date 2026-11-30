"""BF16 matrix and activation leaves for fixed-owner forward."""

import cannbotdsl as dsl
from cannbotdsl.ops.cube import set_mmad_direction

from .activation import consume_bf16
from .gmm import MTILE, gmm_bf16_gate_up, gmm_bf16_tile


WEIGHTS_NO_L2_ALLOC = 4


@dsl.jit
def whole_expert_bypass(local, rows, total):
    # A short last wave of a large expert still shares its weights with earlier waves.
    return local == 0 and rows == total and rows <= MTILE


@dsl.jit
def issue_bf16_gmm1_tile(ctx, destination, x, w, expert, physical, n, rows, bypass):
    if bypass:
        gmm_bf16_gate_up(
            ctx.cube,
            x,
            w,
            destination,
            expert,
            physical,
            n // 2,
            rows,
            ctx.hidden,
            ctx.intermediate,
            WEIGHTS_NO_L2_ALLOC,
        )
    else:
        gmm_bf16_gate_up(
            ctx.cube,
            x,
            w,
            destination,
            expert,
            physical,
            n // 2,
            rows,
            ctx.hidden,
            ctx.intermediate,
        )


@dsl.jit
def consume_bf16_shared_tile(
    storage, activation, ready, m, n, rows, reserve, activation_clamp
):
    ab = None
    if dsl.const_expr(reserve is not None):
        ab = (
            reserve[0][m : m + rows, n // 2 : n // 2 + 128],
            reserve[1][m : m + rows, n // 2 : n // 2 + 128],
        )
    consume_bf16(
        storage,
        None,
        activation[m : m + rows, n // 2 : n // 2 + 128],
        ready,
        m // 256 * 16,
        rows,
        activation_clamp,
        ab,
    )


@dsl.jit
def issue_bf16_routed_gmm2_tile(
    ctx, activation, w, output, expert, physical, n, rows, total, bypass
):
    a = activation[physical : physical + rows, : ctx.intermediate]
    set_mmad_direction("n")
    if bypass:
        gmm_bf16_tile(
            ctx.cube,
            a,
            w,
            output,
            expert,
            0,
            n,
            rows,
            ctx.intermediate,
            ctx.hidden,
            total,
            WEIGHTS_NO_L2_ALLOC,
        )
    else:
        gmm_bf16_tile(
            ctx.cube,
            a,
            w,
            output,
            expert,
            0,
            n,
            rows,
            ctx.intermediate,
            ctx.hidden,
            total,
        )


@dsl.jit
def issue_bf16_shared_gmm2_tile(ctx, activation, w, output, expert, m, n, rows):
    set_mmad_direction("n")
    cache_policy = WEIGHTS_NO_L2_ALLOC if ctx.tokens <= MTILE else 0
    gmm_bf16_tile(
        ctx.cube,
        activation,
        w,
        output,
        expert,
        m,
        n,
        rows,
        ctx.intermediate,
        ctx.hidden,
        ctx.tokens,
        cache_policy,
    )
