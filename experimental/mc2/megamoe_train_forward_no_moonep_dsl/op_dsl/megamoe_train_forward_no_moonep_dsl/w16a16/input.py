"""Prepare BF16 peer records and publish tagged routes."""

import cannbotdsl as dsl

from ..common.device import subgroup_barrier, wait_epoch
from ..routing.input import publish_input_ready, reset_input_state
from .dispatch import pack_records, publish_bf16_routes


@dsl.jit
def prepare_bf16_input(
    ctx, base, window, worker, table, peers, x, ids, alpha, rank, epoch, sync, ready
):
    if dsl.is_aiv():
        if dsl.get_subblock_id() == 0:
            reset_input_state(ctx.layout, base, worker, table, peers)
            subgroup_barrier(sync, ctx.cores, 0, epoch)
            publish_input_ready(ready, worker, epoch)
        else:
            # Shared G1 reads original BF16 X. Only remote Dispatch needs records.
            pack_records(ctx.layout, window, x, alpha, worker, ctx.cores, ids, rank)
            subgroup_barrier(sync, ctx.cores, 1, epoch)
            wait_epoch(ready, 0, epoch)
            publish_bf16_routes(
                ctx,
                ids,
                worker,
                rank,
                epoch,
                table[ctx.ranks : 2 * ctx.ranks,],
                table[2 * ctx.ranks : 3 * ctx.ranks,],
            )
