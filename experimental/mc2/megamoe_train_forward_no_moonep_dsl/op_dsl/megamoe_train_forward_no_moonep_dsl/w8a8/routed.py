"""Routed W8A8 resources, expert weight views and GMM execution."""

import cannbotdsl as dsl
from cannbotdsl import dtypes

from ..routing.dispatch_records import DispatchResources
from .schedule_layout import RoutedResidentScaleLayout
from .shared import SharedGmmResources, shared_compute


@dsl.jit
def local_expert_weights(weights, expert, n, k):
    data, scale = weights
    expert_scale = scale[expert : expert + 1, 0:n, 0 : k // 64, 0:2].view((n, k // 32))
    if dsl.const_expr(data.rank == 3):
        return data[expert : expert + 1, 0:n, 0:k].view((n, k)), expert_scale
    return data[expert : expert + 1, 0 : k // 32, 0:n, 0:32].view(
        (n * k,)
    ), expert_scale


class RoutedA8W8Resources:
    def __init__(self, layout, l0_pool):
        config = layout.config
        self.ranks = config.ranks
        self.tokens = config.tokens
        self.hidden = config.hidden
        self.intermediate = config.intermediate
        self.topk = config.topk
        self.experts = config.local_experts
        self.cores = config.cores
        self.ring_rows = layout.ring_rows
        self.layout = layout
        self.ready_stride = layout.ready_stride_bytes // 4
        self.groups = layout.groups
        self.gmm = SharedGmmResources(
            256, max(self.hidden, self.intermediate), l0_pool, RoutedResidentScaleLayout
        )
        ub = dsl.UB.view((262144,), dtype=dtypes.uint8)
        # Each routed tile has 256 BF16 columns and at most 256 rows.
        # The two V0 slots depend on this tile geometry and mode-1 activation.
        slots = (ub[:131072,], ub[131072:262144,])
        self.gmm.v0_producer = dsl.make_ring_buffer(slots)
        self.gmm.v0_consumer = dsl.make_ring_buffer(slots)
        self.dispatch = DispatchResources(layout.dispatch)


@dsl.jit
def compute_routed_a8w8(
    pool,
    a,
    sa,
    weight,
    weight_scale,
    output,
    physical_row,
    output_row,
    column,
    rows,
    total_k,
    full_n,
    n_offset,
    concat,
    columns=256,
    bypass=False,
):
    if bypass:
        if rows == 256:
            shared_compute(
                pool,
                a[physical_row : physical_row + 256, 0:total_k],
                weight,
                sa[physical_row : physical_row + 256, 0 : total_k // 32],
                weight_scale,
                output[output_row : output_row + 256, column : column + columns],
                256,
                total_k,
                full_n,
                n_offset,
                concat,
                False,
                columns,
                cache_policy=4,
            )
        else:
            shared_compute(
                pool,
                a[physical_row : physical_row + rows, 0:total_k],
                weight,
                sa[physical_row : physical_row + rows, 0 : total_k // 32],
                weight_scale,
                output[output_row : output_row + rows, column : column + columns],
                rows,
                total_k,
                full_n,
                n_offset,
                concat,
                False,
                columns,
                cache_policy=4,
            )
    elif rows == 256:
        shared_compute(
            pool,
            a[physical_row : physical_row + 256, 0:total_k],
            weight,
            sa[physical_row : physical_row + 256, 0 : total_k // 32],
            weight_scale,
            output[output_row : output_row + 256, column : column + columns],
            256,
            total_k,
            full_n,
            n_offset,
            concat,
            False,
            columns,
            cache_policy=0,
        )
    else:
        shared_compute(
            pool,
            a[physical_row : physical_row + rows, 0:total_k],
            weight,
            sa[physical_row : physical_row + rows, 0 : total_k // 32],
            weight_scale,
            output[output_row : output_row + rows, column : column + columns],
            rows,
            total_k,
            full_n,
            n_offset,
            concat,
            False,
            columns,
            cache_policy=0,
        )


@dsl.jit
def issue_routed_g1(
    ctx,
    storage,
    a,
    sa,
    w,
    ws,
    physical,
    active,
    hidden,
    full_n,
    paired_column,
    cache_policy=0,
):
    if active == 256:
        dest = storage.reinterpret(
            dtypes.bfloat16, dsl.make_layout((256, 256), stride=(256, 1))
        )
        shared_compute(
            ctx.gmm,
            a[physical : physical + 256, 0:hidden],
            w,
            sa[physical : physical + 256, 0 : hidden // 32],
            ws,
            dest,
            256,
            hidden,
            full_n,
            paired_column,
            True,
            True,
            256,
            cache_policy=cache_policy,
        )
    else:
        dest = storage.reinterpret(
            dtypes.bfloat16, dsl.make_layout((active, 256), stride=(256, 1))
        )
        shared_compute(
            ctx.gmm,
            a[physical : physical + active, 0:hidden],
            w,
            sa[physical : physical + active, 0 : hidden // 32],
            ws,
            dest,
            active,
            hidden,
            full_n,
            paired_column,
            True,
            True,
            256,
            cache_policy=cache_policy,
        )
