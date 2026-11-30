"""Pack BF16 input records and publish peer routes."""

import cannbotdsl as dsl
from cannbotdsl import dtypes as d
from cannbotdsl.ops.sync import vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import make_pointer

from ..common.device import raw_at, scalar_min
from ..common.geometry import align
from ..routing.input import mark_cache_owners, publish_route_shard


@dsl.jit
def pack_records(layout, window, x, alpha, worker, workers, ids, rank):
    c = layout.config
    record_base = window + layout.regions["comm.records"].offset
    x_records = dsl.make_tensor(
        make_pointer(d.bfloat16, record_base, dsl.MemLoc.GM),
        dsl.make_layout((c.tokens, c.hidden), stride=(layout.record_bytes // 2, 1)),
    )
    alpha_records = dsl.make_tensor(
        make_pointer(
            d.float32, record_base + layout.record_weight_offset, dsl.MemLoc.GM
        ),
        dsl.make_layout((c.tokens, c.topk), stride=(layout.record_bytes // 4, 1)),
    )
    alpha_pitch = align(c.topk, 8)
    batch_rows = layout.send.tile_tokens
    token_bytes = batch_rows * c.hidden * 2
    stage = dsl.UB.view((262144,), dtype=d.uint8)
    tokens = dsl.make_buffer(
        stage[:token_bytes,].view(dtype=d.bfloat16).view((batch_rows, c.hidden))
    )
    weights = dsl.make_buffer(
        stage[token_bytes : token_bytes + batch_rows * alpha_pitch * 4,]
        .view(dtype=d.float32)
        .view((batch_rows, alpha_pitch))
    )
    chunk = (c.tokens + workers - 1) // workers
    begin = worker * chunk
    end = scalar_min(begin + chunk, c.tokens)
    for first in dsl.range(begin, end, batch_rows):
        rows = scalar_min(batch_rows, end - first)
        x_tile = tokens[:rows, : c.hidden]
        alpha_tile = weights[:rows, : c.topk]
        dsl.mem_copy(x_tile, x[first : first + rows, : c.hidden])
        dsl.mem_copy(alpha_tile, alpha[first : first + rows, : c.topk])
        vec_sync_notify(dsl.PIPE.MTE2, dsl.PIPE.MTE3, 0)
        vec_sync_wait(dsl.PIPE.MTE2, dsl.PIPE.MTE3, 0)
        dsl.mem_copy(x_records[first : first + rows, : c.hidden], x_tile)
        dsl.mem_copy(alpha_records[first : first + rows, : c.topk], alpha_tile)
        vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 0)
        vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.MTE2, 0)

    # Writer bytes live after the FP32 coefficients. Complete their store
    # before the AIV1 join allows any expert to publish its count.
    vec_sync_notify(dsl.PIPE.MTE3, dsl.PIPE.V, 6)
    vec_sync_wait(dsl.PIPE.MTE3, dsl.PIPE.V, 6)
    records = raw_at(record_base, d.uint8, (c.tokens, layout.record_bytes))
    mark_cache_owners(layout, ids, records, rank, scalar_min(begin, c.tokens), end)


@dsl.jit
def publish_bf16_routes(ctx, ids, block, rank, epoch, peer_indices, peer_counts):
    c = ctx.layout.config
    owned = c.experts // c.cores
    remainder = c.experts % c.cores
    flat_ids = ids.view((c.tokens * c.topk,))
    if dsl.const_expr(remainder > 0):
        if block < remainder:
            publish_route_shard(
                ctx.extra_send,
                flat_ids,
                block,
                owned + 1,
                0,
                rank,
                epoch,
                peer_indices,
                peer_counts,
            )
    if dsl.const_expr(owned > 0):
        if block >= remainder:
            publish_route_shard(
                ctx.send,
                flat_ids,
                block,
                owned,
                remainder,
                rank,
                epoch,
                peer_indices,
                peer_counts,
            )
