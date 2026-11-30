"""Stage W8A8 shared expert computation and publish the output."""

import cannbotdsl as dsl
from cannbotdsl import dtypes
from cannbotdsl.ops.sync import cube_sync_notify, cube_sync_wait

from ..common.config import LARGE_TOKEN_BATCH
from ..common.geometry import CACHELINE_WORDS, SWIZZLE_GROUP_ROWS
from ..schedule.input_groups import wait_progress
from .gmm import compute_shared_gmm
from .quantization import consume_fixed_shared, consume_fixed_shared_with_reserve
from .tail_gmm import real_shared_gmm
from .tile_layout import SharedL1Layout


RESIDENT_SHARED_SA_BEGIN = 400 * 1024


@dsl.jit
def shared_compute(
    pool,
    a,
    w,
    sa,
    sb,
    output,
    rows,
    total_k,
    full_n,
    n_offset,
    concat,
    to_ub=False,
    columns=256,
    cache_policy=-1,
    retained_a=(),
):
    if dsl.const_expr(
        total_k % 256 == 0 and columns == 256 and (concat or full_n % 256 == 0)
    ):
        compute_shared_gmm(
            pool,
            a,
            w,
            sa,
            sb,
            output,
            rows,
            total_k,
            full_n,
            n_offset,
            concat,
            to_ub,
            cache_policy,
            retained_a,
        )
    else:
        real_shared_gmm(
            pool,
            a,
            w,
            sa,
            sb,
            output,
            rows,
            total_k,
            full_n,
            n_offset,
            concat,
            to_ub,
            columns,
        )


class SharedGmmResources:
    def __init__(
        self,
        problem_m,
        total_k,
        l0_pool=None,
        layout_type=SharedL1Layout,
        retain_a=False,
        retain_sa=False,
    ):
        self.layout = layout_type(problem_m, total_k)
        l1 = dsl.L1.view((524288,), dtype=dtypes.uint8)
        self.retained_a_offset = 0
        a_span = self.layout.a_bytes
        if retain_a and self.layout.tile_k == 256:
            bank_bytes = self.layout.a_offsets[1] - self.layout.a_offsets[0]
            retained_offset = bank_bytes - self.layout.a_bytes
            if self.layout.sb_offsets[0] + self.layout.sb_bytes <= retained_offset:
                self.retained_a_offset = retained_offset
                a_span = bank_bytes
        self.a = dsl.make_ring_buffer(
            tuple(l1[p : p + a_span,] for p in self.layout.a_offsets)
        )
        self.b = dsl.make_ring_buffer(
            tuple(l1[p : p + self.layout.b_bytes,] for p in self.layout.b_offsets)
        )
        sa_offsets, sb_offsets = self.layout.sa_offsets, self.layout.sb_offsets
        sa_span = self.layout.sa_bytes
        retained_bank1 = self.layout.a_offsets[1] + self.retained_a_offset
        # Each complete pair of scale windows returns both rings to the same phase.
        scale_pair = 2 * self.layout.scale_k
        full_sa_span = self.layout.sa_bytes * (total_k // scale_pair)
        self.retain_sa = bool(
            retain_sa
            and self.retained_a_offset
            and total_k % scale_pair == 0
            and max(sb_offsets) + self.layout.sb_bytes <= RESIDENT_SHARED_SA_BEGIN
            and RESIDENT_SHARED_SA_BEGIN + 2 * full_sa_span <= retained_bank1
        )
        if self.retain_sa:
            sa_span = full_sa_span
            sa_offsets = (RESIDENT_SHARED_SA_BEGIN, RESIDENT_SHARED_SA_BEGIN + sa_span)
        self.sa = dsl.make_ring_buffer(tuple(l1[p : p + sa_span,] for p in sa_offsets))
        self.sb = dsl.make_ring_buffer(
            tuple(l1[p : p + self.layout.sb_bytes,] for p in sb_offsets)
        )
        if l0_pool is None:
            l0a = dsl.L0A.view((65536,), dtype=dtypes.uint8)
            l0b = dsl.L0B.view((65536,), dtype=dtypes.uint8)
            self.a0 = dsl.make_ring_buffer(
                tuple(l0a[i * 32768 : (i + 1) * 32768,] for i in range(2))
            )
            self.b0 = dsl.make_ring_buffer(
                tuple(l0b[i * 32768 : (i + 1) * 32768,] for i in range(2))
            )
            self.c = dsl.make_buffer(dsl.L0C.view((262144,), dtype=dtypes.uint8))
        else:
            # Keep L0 dependency identities across stages that rebind L1.
            self.a0, self.b0, self.c = l0_pool.a0, l0_pool.b0, l0_pool.c


class SharedResources:
    def __init__(self, tokens, hidden, intermediate, cores):
        self.tokens, self.hidden, self.intermediate, self.cores = (
            tokens,
            hidden,
            intermediate,
            cores,
        )
        self.input_teams = min(cores, SWIZZLE_GROUP_ROWS)
        large_fixed = tokens >= LARGE_TOKEN_BATCH
        paired_a = intermediate % (2 * 256) == 0
        self.gmm2_group_rows = 4 if paired_a or large_fixed else SWIZZLE_GROUP_ROWS
        self.gmm1 = SharedGmmResources(tokens, hidden)
        self.gmm2 = SharedGmmResources(
            tokens, intermediate, self.gmm1, retain_a=paired_a, retain_sa=large_fixed
        )
        ub = dsl.UB.view((262144,), dtype=dtypes.uint8)
        slot_bytes = 256 * 256 * 2
        self.producer_slots = tuple(
            ub[i * slot_bytes : (i + 1) * slot_bytes,] for i in range(2)
        )
        self.consumer_slots = tuple(
            ub[i * slot_bytes : (i + 1) * slot_bytes,] for i in range(2)
        )


@dsl.jit
def issue_shared_mx_gmm1(ctx, storage, a, sa, w1, s1, m, n, rows):
    destination = storage.reinterpret(
        dtypes.bfloat16, dsl.make_layout((rows, 256), stride=(256, 1))
    )
    shared_compute(
        ctx.gmm1,
        a[m : m + rows, 0 : ctx.hidden],
        w1,
        sa[m : m + rows, 0 : ctx.hidden // 32],
        s1,
        destination,
        rows,
        ctx.hidden,
        ctx.intermediate * 2,
        n // 2,
        True,
        True,
    )


@dsl.jit
def consume_shared_mx_tile(
    storage, quant, scales, ready, m, n, rows, reserve, activation_clamp
):
    q = quant[m : m + rows, n // 2 : n // 2 + 128]
    scale = scales[m : m + rows, n // 64 : n // 64 + 4]
    if dsl.const_expr(reserve is None):
        consume_fixed_shared(
            storage,
            q,
            scale,
            ready,
            (m // 256) * CACHELINE_WORDS,
            rows,
            activation_clamp,
        )
    else:
        column = n // 2
        reserve_a = reserve[0][m : m + rows, column : column + 128]
        reserve_b = reserve[1][m : m + rows, column : column + 128]
        consume_fixed_shared_with_reserve(
            storage,
            q,
            scale,
            ready,
            (m // 256) * CACHELINE_WORDS,
            rows,
            reserve_a,
            reserve_b,
            activation_clamp,
        )


@dsl.jit
def wait_shared_input_group(ctx, group_flags, group, frontier0, frontier1, frontier2):
    team = group % ctx.input_teams
    known = frontier0
    if team == 1:
        known = frontier1
    if team == 2:
        known = frontier2
    if known < group + 1:
        line = team
        if group >= ctx.input_teams:
            line += ctx.cores
        observed = wait_progress(group_flags, line, group + 1)
        cube_sync_notify(dsl.PIPE.S, dsl.PIPE.MTE2, 0)
        cube_sync_wait(dsl.PIPE.S, dsl.PIPE.MTE2, 0)
        if team == 0:
            frontier0 = observed
        elif team == 1:
            frontier1 = observed
        else:
            frontier2 = observed
    return frontier0, frontier1, frontier2


@dsl.jit
def issue_shared_g2_tile(ctx, m, n, rows, quant, scales, w2, s2, output, retained_a=()):
    if dsl.const_expr(ctx.hidden % 256 != 0):
        if n == ctx.hidden // 256 * 256:
            shared_compute(
                ctx.gmm2,
                quant[m : m + rows, 0 : ctx.intermediate],
                w2,
                scales[m : m + rows, 0 : ctx.intermediate // 32],
                s2,
                output[m : m + rows, n : ctx.hidden],
                rows,
                ctx.intermediate,
                ctx.hidden,
                n,
                False,
                False,
                ctx.hidden % 256,
            )
        else:
            shared_compute(
                ctx.gmm2,
                quant[m : m + rows, 0 : ctx.intermediate],
                w2,
                scales[m : m + rows, 0 : ctx.intermediate // 32],
                s2,
                output[m : m + rows, n : n + 256],
                rows,
                ctx.intermediate,
                ctx.hidden,
                n,
                False,
            )
    else:
        shared_compute(
            ctx.gmm2,
            quant[m : m + rows, 0 : ctx.intermediate],
            w2,
            scales[m : m + rows, 0 : ctx.intermediate // 32],
            s2,
            output[m : m + rows, n : n + 256],
            rows,
            ctx.intermediate,
            ctx.hidden,
            n,
            False,
            retained_a=retained_a,
        )
