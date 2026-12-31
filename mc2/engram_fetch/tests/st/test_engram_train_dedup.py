# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Single-node direct training with mandatory request dedup on every rank.
Use --overlap to also exercise concurrent communication and --dtype/--hidden
to cover different row widths and FP8 tables with FP32 scale factors.

torchrun --standalone --nproc-per-node=8 mc2/engram_fetch/tests/st/test_engram_train_dedup.py
torchrun --standalone --nproc-per-node=8 mc2/engram_fetch/tests/st/test_engram_train_dedup.py --overlap
torchrun --standalone --nproc-per-node=8 mc2/engram_fetch/tests/st/test_engram_train_dedup.py --dtype bfloat16 --hidden 128
"""

import argparse
import os
import statistics
import time
from contextlib import ExitStack

import torch
import torch.distributed as dist


ROWS = 16384
ENTRIES = 8192
HIDDEN = 256
WORLD = 8
SLOT_WORDS = 8  # A 32-byte slot of int32 values, independent of world size.
SF_GROUP_SIZE = 32
DTYPE = torch.float32
FRACTIONAL_SEED = 20261225
FP8_TYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
DTYPE_NAMES = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float8_e4m3fn: "float8_e4m3fn",
    torch.float8_e5m2: "float8_e5m2",
}
# Compare fractional gradients with an FP64 reference using an explicit tolerance;
# 16-bit gradients can differ from the FP64 sum only by the final rounding.
FRACTIONAL_RTOL = 1e-4
FRACTIONAL_ATOL = 1e-2
FRACTIONAL_TOL_16 = {torch.bfloat16: (1e-2, 0.5), torch.float16: (2e-3, 0.05)}
# Integer gradients are exact in FP32; 16-bit results differ only by the final cast.
INTEGER_TOL_16 = {torch.bfloat16: (1e-2, 8.0), torch.float16: (2e-3, 2.0)}
# Multi-source duplicates plus long runs, including the 8 * 16384-row hot group.
FRACTIONAL_CASES = ("skew", "long_runs", "hot")


def table_values(global_idx, dtype):
    # Small integers stay exact in BF16/FP16/FP32, so the fetched result can be
    # checked bit for bit for every dtype.
    cols = torch.arange(HIDDEN)
    return (((global_idx.unsqueeze(-1) + cols) % 13) - 6).float().to(dtype)


def scale_values(global_idx):
    packs = (HIDDEN + SF_GROUP_SIZE - 1) // SF_GROUP_SIZE
    return (global_idx[:, None] * 17 + torch.arange(packs) + 1).float()


def requests(source, case):
    # Keep a common capacity but exercise different non-aligned tails on every source.
    if case == "small":
        rows = 128
    elif case == "ragged":
        rows = (16381, 15003, 12017, 8193, 4097, 2051, 1025, 513)[source]
    elif case == "void":
        # Empty ranks still own entries and must join the count exchange and serve
        # remote requests in both directions, with a 1-D perm of shape [0].
        rows = (ROWS, 0, 12007, 0, 9503, 0, 8193, 0)[source]
    else:
        rows = ROWS
    i = torch.arange(rows, dtype=torch.int32)
    if case == "hot":
        # One run spans multiple cores. All owners except rank 0 receive no rows.
        return torch.zeros_like(i)
    if case in ("skew", "ragged"):
        key = i % (408, 312, 1280, 312, 312, 360, 408, 456)[source]
    elif case == "few_repeats":
        # Interleave singletons with pairs on every owner. The final pair
        # exercises expansion up to the implicit end of the sorted list.
        key = torch.where((i % 31 == 0) | (i == rows - 2), i + 1, i)
    elif case == "mixed_stride":
        # Many singletons plus two long strided runs. Their adjacent destinations
        # carry different values, exposing wrong byte strides in payload or SF.
        key = torch.where(i < rows // 2, i % 2, i)
    elif case == "clustered":
        # 128 runs, including adjacent hot IDs per owner. Each hot run spans
        # three ideal 256-row core ranges on a 64-core device.
        key = torch.where(i < 3 * ROWS // 4, i % 16, 16 + i % 112)
    elif case == "long_runs":
        # Two adjacent runs on owner 0 share a core. The final run on owner 7
        # crosses several cuts and ends at the implicit sentinel N.
        key = torch.where(i < 3001, 0, torch.where(i < 7003, 8, 16 + i % 112))
        key = torch.where(i >= ROWS - 5001, 127, key)
    elif case == "strided":
        # Break regular spacing, then resume with another stride. Include short
        # tails, singleton IDs and different break points on each source.
        split = ROWS // 2 + source
        key = torch.where(i < split, i % 24, i % 17)
        key = torch.where((i >= split) & (i < split + 7), 24 + i - split, key)
    elif case == "cut":
        # Average lengths on either side of one FP32 tile, including exact ties.
        if source % 4 == 3:
            # Keys 0 and 8 sort first on owner 0. Row 256 is midway between 128 and 384.
            key = torch.where(i < 128, 0, torch.where(i < 384, 8, 16 + i % 126))
        else:
            key = i % (255 + source % 4)
    elif case == "boundary":
        # Exercise the 64-row gradient tile boundary and the multi-refill path.
        length = (63, 64, 65, 127, 128, 129, 257, 1)[source]
        key = torch.clamp(i - length + 1, min=0)
    else:
        key = i
    return (key % WORLD) * ENTRIES + key // WORLD


def gradients(source, rows):
    # Integer-valued FP32 keeps both reduction orders exact, even for the hot row.
    return (
        (torch.arange(rows)[:, None] + torch.arange(HIDDEN) + source) % 13 - 6
    ).float()


def fractional_gradients(source, rows):
    """Fixed-seed, non-integer FP32 gradients for checking accumulation error."""
    gen = torch.Generator().manual_seed(FRACTIONAL_SEED + source)
    return torch.rand((rows, HIDDEN), generator=gen, dtype=torch.float32) * 2.0 - 1.0


def aligned_words(count):
    return count + (-count % SLOT_WORDS)


def check_saved_runs(ctx, inputs, rank):
    # Verify both sides independently so identical IDs across sources remain
    # separate until the owner reduction. Include ranks with no local requests.
    runs = ctx._runs.cpu()
    ordered = inputs[rank].sort().values
    unique, lengths = ordered.unique_consecutive(return_counts=True)
    starts = lengths.cumsum(0) - lengths
    start = aligned_words(len(ordered))
    send = start + aligned_words(len(ordered))
    recv = send + SLOT_WORDS * WORLD
    totals = recv + aligned_words(WORLD)
    entries = totals + SLOT_WORDS
    counts = torch.stack(
        [torch.bincount(x.unique() // ENTRIES, minlength=WORLD) for x in inputs]
    )
    received = torch.cat([x[x // ENTRIES == rank].unique(sorted=True) for x in inputs])
    torch.testing.assert_close(runs[start : start + len(unique)].long(), starts)
    torch.testing.assert_close(runs[send:recv:SLOT_WORDS].long(), counts[rank])
    torch.testing.assert_close(runs[recv : recv + WORLD].long(), counts[:, rank])
    torch.testing.assert_close(
        runs[totals : totals + 2].long(), torch.tensor([len(unique), len(received)])
    )
    torch.testing.assert_close(runs[entries : entries + len(received)], received)


def check_case(buffer, rank, case, device, scatter=None, fractional=False):
    inputs = [requests(src, case) for src in range(WORLD)]
    ids = inputs[rank]
    device_ids = ids.to(device)
    # The default HCCL group is distinct from ElasticBuffer's group. Issue both
    # operations before waiting, then validate both results outside the overlap.
    if scatter is not None:
        src_buf, dst_buf = scatter
        work = dist.reduce_scatter_tensor(dst_buf, src_buf, async_op=True)
    result = buffer.engram_fetch(device_ids)()
    if DTYPE in FP8_TYPES:
        fetched, fetched_sf, ctx = result
    else:
        fetched, ctx = result
    if scatter is not None:
        work.wait()
        torch.testing.assert_close(
            dst_buf.cpu(), torch.full(dst_buf.shape, WORLD * (WORLD + 1) / 2)
        )
    expected = table_values(ids, DTYPE)
    torch.testing.assert_close(
        fetched.cpu().view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
    )
    if DTYPE in FP8_TYPES:
        torch.testing.assert_close(fetched_sf.cpu(), scale_values(ids), rtol=0, atol=0)

    # The public context keeps the original N-level contract even though the forward
    # kernel deduplicates its table reads and token exchange internally.
    counts = torch.stack(
        [torch.bincount(x // ENTRIES, minlength=WORLD) for x in inputs]
    )
    torch.testing.assert_close(ctx.send_counts.cpu()[::SLOT_WORDS].long(), counts[rank])
    torch.testing.assert_close(ctx.recv_counts.cpu().long(), counts[:, rank])
    torch.testing.assert_close(ctx.num_recv.cpu().long(), counts[:, rank].sum().view(1))
    perm = ctx.perm.cpu()
    assert perm.shape == (len(ids),), (
        f"perm must be 1D like grad_test golden, got {tuple(perm.shape)}"
    )
    indices = perm.long()
    torch.testing.assert_close(indices.sort().values, torch.arange(len(ids)))
    ordered = ids[indices]
    torch.testing.assert_close(ordered, ids.sort().values)
    torch.testing.assert_close(indices, torch.argsort(ids, stable=True))
    received = torch.cat([x[x // ENTRIES == rank].sort().values for x in inputs])
    torch.testing.assert_close(ctx.recv_local_entry[: len(received)].cpu(), received)

    check_saved_runs(ctx, inputs, rank)
    grad_dtype = torch.float32 if DTYPE in FP8_TYPES else DTYPE
    grad_fn = fractional_gradients if fractional else gradients
    device_grad = grad_fn(rank, len(ids)).to(grad_dtype).to(device)
    grad, entries = buffer.engram_fetch_grad(device_grad, ctx)
    if case == "skew" and not fractional:
        check_saved_runs(ctx, inputs, rank)
        again, again_entries = buffer.engram_fetch_grad(device_grad, ctx)
        torch.testing.assert_close(again_entries, entries)
        torch.testing.assert_close(again, grad)
    # Use the original uncompressed requests, including duplicate IDs across sources.
    ref_dtype = torch.float64 if fractional else torch.float32
    ref = torch.zeros(ENTRIES, HIDDEN, dtype=ref_dtype)
    seen = torch.zeros(ENTRIES, dtype=torch.bool)
    for src, x in enumerate(inputs):
        mask = x // ENTRIES == rank
        local = (x[mask] % ENTRIES).long()
        seen[local] = True
        ref.index_add_(
            0, local, grad_fn(src, len(x))[mask].to(grad_dtype).to(ref_dtype)
        )
    torch.testing.assert_close(entries.cpu().long(), torch.where(seen)[0])
    if fractional:
        rtol, atol = (
            (FRACTIONAL_RTOL, FRACTIONAL_ATOL)
            if grad_dtype == torch.float32
            else FRACTIONAL_TOL_16[grad_dtype]
        )
        # Rounding differs from the FP64 sum by reduction order and the final cast;
        # stay within explicit bounds while keeping every element of the check.
        torch.testing.assert_close(
            grad.cpu().to(ref_dtype), ref[seen], rtol=rtol, atol=atol
        )
    elif grad_dtype == torch.float32:
        torch.testing.assert_close(grad.cpu(), ref[seen], rtol=0, atol=0)
    else:
        rtol, atol = INTEGER_TOL_16[grad_dtype]
        torch.testing.assert_close(grad.cpu().float(), ref[seen], rtol=rtol, atol=atol)


def benchmark_case(buffer, rank, case, device, steps):
    """Measure synchronized API latency on identical inputs, outside the overlap test."""
    ids = requests(rank, case).to(device)
    dtype = torch.float32 if DTYPE in FP8_TYPES else DTYPE
    grad = gradients(rank, len(ids)).to(device=device, dtype=dtype)
    samples = {"fetch": [], "full": [], "legacy": []}
    # Alternate the order to avoid always measuring one mode first. Recreate
    # both contexts every time, since legacy backward can sort its input IDs.
    for step in range(-2, steps):
        results = {}
        for mode in ("full", "legacy") if step % 2 == 0 else ("legacy", "full"):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            ctx = buffer.engram_fetch(ids)()[-1]
            torch.npu.synchronize()
            fetch_us = (time.perf_counter_ns() - start) / 1000
            if mode == "legacy":
                ctx = type(ctx)(
                    ctx.perm,
                    ctx.send_counts,
                    ctx.recv_counts,
                    ctx.recv_local_entry,
                    ctx.num_recv,
                )
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            results[mode] = buffer.engram_fetch_grad(grad, ctx)
            torch.npu.synchronize()
            elapsed_us = (time.perf_counter_ns() - start) / 1000
            if step >= 0:
                if mode == "full":
                    samples["fetch"].append(fetch_us)
                samples[mode].append(elapsed_us)
        if step == -1:
            rtol, atol = INTEGER_TOL_16.get(dtype, (0, 0))
            torch.testing.assert_close(results["full"][1], results["legacy"][1])
            torch.testing.assert_close(
                results["full"][0], results["legacy"][0], rtol=rtol, atol=atol
            )

    times = torch.tensor(list(samples.values()), dtype=torch.float32, device=device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    if rank == 0:
        for name, values in zip(samples, times.cpu().tolist()):
            print(
                f"{case} {name} slowest rank us, steps={steps}, median={statistics.median(values):.3f}, "
                f"min={min(values):.3f}, max={max(values):.3f}",
                flush=True,
            )


def main():
    global DTYPE, HIDDEN
    import torch_npu
    from cann_ops_transformer.ops.mc2.common.elastic_buffer import ElasticBuffer

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="Launch async ReduceScatter before each fetch",
    )
    parser.add_argument(
        "--dtype", choices=tuple(DTYPE_NAMES.values()), default="float32"
    )
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0,
        help="Compare full and five-tensor contexts after correctness checks",
    )
    args = parser.parse_args()
    DTYPE = {name: dtype for dtype, name in DTYPE_NAMES.items()}[args.dtype]
    HIDDEN = args.hidden
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD or int(os.environ["RANK"]) != rank:
        raise RuntimeError("This test requires eight ranks on one node")
    torch.set_num_threads(1)
    device = f"npu:{rank}"
    torch.npu.set_device(device)
    dist.init_process_group("hccl", device_id=torch.device(device))
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        global_indices = rank * ENTRIES + torch.arange(ENTRIES)
        table = table_values(global_indices, DTYPE).pin_memory()
        group = dist.new_group(backend="hccl")
        cleanup.callback(dist.destroy_process_group, group)
        buffer = ElasticBuffer(
            group=group,
            num_cpu_bytes=ElasticBuffer.get_engram_storage_size_hint(
                ENTRIES, HIDDEN, DTYPE
            ),
            num_max_tokens_per_rank=ROWS,
            with_grad=True,
            explicitly_destroy=True,
        )
        try:
            sf = (
                scale_values(global_indices).pin_memory()
                if DTYPE in FP8_TYPES
                else None
            )
            buffer.engram_write(table, sf=sf)
            scatter = None
            if args.overlap:
                elements = 2**21
                scatter = (
                    torch.full((WORLD * elements,), float(rank + 1), device=device),
                    torch.empty(elements, device=device),
                )
            torch.npu.synchronize()
            dist.barrier()
            for case in (
                "unique",
                "few_repeats",
                "mixed_stride",
                "boundary",
                "skew",
                "ragged",
                "void",
                "clustered",
                "long_runs",
                "strided",
                "cut",
                "hot",
            ):
                check_case(buffer, rank, case, device, scatter)
                dist.barrier()
                if rank == 0:
                    print(
                        f"Engram training dedup passed: {case}, dtype={DTYPE_NAMES[DTYPE]}, "
                        f"hidden={HIDDEN}, overlap={args.overlap}",
                        flush=True,
                    )
            for case in FRACTIONAL_CASES:
                check_case(buffer, rank, case, device, scatter, fractional=True)
                dist.barrier()
                if rank == 0:
                    print(
                        f"Engram training dedup fractional passed: {case}, dtype={DTYPE_NAMES[DTYPE]}, "
                        f"hidden={HIDDEN}, overlap={args.overlap}",
                        flush=True,
                    )
            if args.benchmark_steps > 0:
                for case in ("small", "unique", "void", "skew", "hot"):
                    benchmark_case(buffer, rank, case, device, args.benchmark_steps)
        finally:
            buffer.destroy()


if __name__ == "__main__":
    main()
