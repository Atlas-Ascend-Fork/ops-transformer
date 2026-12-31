# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check single- and multi-round A3 dispatch for W8A8 and W4A8."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest


TOKENS_PER_RANK = 1024
TOP_K = 8
INTERMEDIATE = 512
# Only ranks receiving more rows than the fallback budget in a chunk need multiple rounds.
PIPE_RECV_BUDGET = 32768
FALLBACK_RECV_BUDGET = 1024
TIMEOUT_SECONDS = 600


def _per_channel_int8(torch, weight):
    max_abs = torch.amax(torch.abs(weight), dim=0, keepdim=True)
    scale = torch.clamp(max_abs / 127.0, min=1e-8)
    quant = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
    return quant, scale.squeeze().to(torch.float32)


def _pack_scales(torch, scale):
    # Fixpipe dequant consumes the float32 scale bits packed in uint64.
    return scale.view(torch.int32).to(torch.int64).view(torch.uint64)


def _w4a8_projection(x, weight, scale):
    """Project with the original signed weights before packing and NZ conversion."""
    import torch

    maximum = x.abs().amax(dim=-1, keepdim=True)
    multiplier = torch.full_like(maximum, 127) / torch.where(maximum == 0, 1.0, maximum)
    q = torch.round(x * multiplier).clamp(-127, 127)
    high = torch.floor(q / 16)
    low = q - high * 16 - 8
    # Fixpipe rounds the two partial products independently before MSD reconstruction.
    w = weight.float()
    hi = ((high @ w) * scale).half().float()
    lo = ((low @ w) * scale).half().float()
    return (16 * hi + lo + 8 * w.sum(0) * scale) * (maximum / 127)


def _check_w4a8_rounds(device, world_size, hidden):
    import torch
    import torch.distributed as dist
    import torch_npu
    from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

    # Four experts per rank and topK=2 keep these shapes on a single window.
    # Intermediate width 512 exercises the eight-row SwiGLU kernel with progress.
    local_experts, top_k, tokens = 4, 2, 512
    num_experts = world_size * local_experts

    def layer(rows, cols):
        weights, scales, biases, reference = [], [], [], []
        for expert in range(local_experts):
            w = torch.randint(-8, 8, (rows, cols), dtype=torch.int8)
            scale = torch.full((cols,), 1.0 / 128)
            # Distinguish channel and expert offsets in both layers.
            scale[expert::local_experts] *= 0.5
            reference.append((w, scale))
            # Pack signed INT4 pairs low nibble first. MSD needs a +8 bias correction.
            packed = (w[:, 0::2] & 15) | (w[:, 1::2] << 4)
            nz = torch_npu.npu_format_cast(
                packed.to(device), torch_npu.Format.FRACTAL_NZ
            )
            weights.append(nz.view(torch.int32))
            scales.append(_pack_scales(torch, scale.to(device)))
            biases.append((w.float().sum(0) * scale * 8).to(device))
        return weights, scales, biases, reference

    w1, sf1, b1, ref1 = layer(hidden, 2 * INTERMEDIATE)
    w2, sf2, b2, ref2 = layer(INTERMEDIATE, hidden)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
    scores = torch.full((tokens, top_k), 0.5, device=device)
    # Balanced routes give every rank 1024 rows, 256 per expert. A 384-row
    # budget splits an expert across rounds and leaves a short final round.
    slots = torch.arange(tokens * top_k, dtype=torch.int32)
    routes = (slots % num_experts).reshape(tokens, top_k)
    ids = routes.to(device)
    expected = torch.full(
        (local_experts,), tokens * top_k // local_experts, dtype=torch.int32
    )

    def run(budget):
        buffer = get_symm_buffer_for_mega_moe(
            dist.group.WORLD,
            num_experts=num_experts,
            # More than 4096 route slots keeps CompactIndex from bypassing multi-row SwiGLU.
            num_max_tokens_per_rank=4096,
            num_topk=top_k,
            hidden=hidden,
            intermediate_hidden=INTERMEDIATE,
            max_recv_token_num=budget,
            dispatch_quant_mode=2,
            dispatch_quant_out_dtype=torch.int8,
        )
        y, counts = mega_moe(
            x,
            ids,
            scores,
            w1,
            w2,
            buffer,
            l1_weights_sf=sf1,
            l2_weights_sf=sf2,
            l1_bias=b1,
            l2_bias=b2,
        )
        torch.testing.assert_close(counts.cpu(), expected)
        return y.cpu()

    single = run(tokens * top_k)
    multi = run(384)
    torch.testing.assert_close(multi, single, rtol=1e-2, atol=1e-2)

    # Each consecutive pair of routes belongs to one rank. Check every token
    # whose two experts are local, without gathering weights from other ranks.
    local = (routes // local_experts == dist.get_rank()).all(dim=1)
    local_ids = routes[local] % local_experts
    inputs = x.cpu()[local].float()
    gates = scores.cpu()[local]
    reference = torch.zeros_like(inputs)
    for expert in range(local_experts):
        rows, slots = torch.where(local_ids == expert)
        if rows.numel() != tokens * top_k // num_experts:
            raise AssertionError(
                f"Unexpected local reference coverage for expert {expert}"
            )
        gate, up = _w4a8_projection(inputs[rows], *ref1[expert]).chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        output = _w4a8_projection(activated, *ref2[expert])
        reference[rows] += output * gates[rows, slots, None]
    # Compare per-token L2 errors to allow for rounding at the INT8 and BF16 boundaries.
    norm = torch.linalg.vector_norm(reference, dim=1)
    for result in (single, multi):
        error = torch.linalg.vector_norm(result[local].float() - reference, dim=1)
        torch.testing.assert_close(
            error / norm, torch.zeros_like(norm), rtol=0, atol=1e-2
        )


def run_rank(rank, store_url, world_size, hidden, w4a8):
    import torch
    import torch.distributed as dist
    import torch_npu
    from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

    device = torch.device(f"npu:{rank}")
    torch_npu.npu.set_device(device)
    torch_npu.npu.config.allow_internal_format = True
    torch_npu.npu.set_compile_mode(jit_compile=False)
    dist.init_process_group(
        "hccl",
        init_method=store_url,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=TIMEOUT_SECONDS),
    )
    try:
        dist.all_reduce(torch.ones(1, device=device))
        torch.npu.synchronize()
        torch.manual_seed(1234 + rank)
        if w4a8:
            _check_w4a8_rounds(device, world_size, hidden)
            return

        local_experts = 64 if world_size == 2 else TOP_K
        x = torch.randn((TOKENS_PER_RANK, hidden), dtype=torch.bfloat16, device=device)
        scores = torch.ones(
            (TOKENS_PER_RANK, TOP_K), dtype=torch.float32, device=device
        )
        # Every local expert owns one weight tensor in the routed TensorList.
        w1_bf16 = [
            torch.randn((hidden, 2 * INTERMEDIATE), dtype=torch.bfloat16, device=device)
            for _ in range(local_experts)
        ]
        w2_bf16 = [
            torch.randn((INTERMEDIATE, hidden), dtype=torch.bfloat16, device=device)
            for _ in range(local_experts)
        ]
        w1_int8, w1_scale = map(
            list, zip(*[_per_channel_int8(torch, w) for w in w1_bf16])
        )
        w2_int8, w2_scale = map(
            list, zip(*[_per_channel_int8(torch, w) for w in w2_bf16])
        )
        l1_weights = [
            torch_npu.npu_format_cast(w, torch_npu.Format.FRACTAL_NZ) for w in w1_int8
        ]
        l2_weights = [
            torch_npu.npu_format_cast(w, torch_npu.Format.FRACTAL_NZ) for w in w2_int8
        ]
        l1_weights_sf = [_pack_scales(torch, s) for s in w1_scale]
        l2_weights_sf = [_pack_scales(torch, s) for s in w2_scale]

        def run(inputs, ids, weights, recv_budget, local_experts, shared):
            sym_buffer = get_symm_buffer_for_mega_moe(
                dist.group.WORLD,
                num_experts=world_size * local_experts,
                # Keep CompactIndex disabled even for the 512-token CombineV2 case.
                num_max_tokens_per_rank=max(TOKENS_PER_RANK, inputs.shape[0]),
                num_topk=TOP_K,
                hidden=hidden,
                intermediate_hidden=INTERMEDIATE,
                max_recv_token_num=recv_budget,
                dispatch_quant_mode=2,
                dispatch_quant_out_dtype=torch.int8,
            )
            y, counts = mega_moe(
                inputs,
                ids,
                weights,
                l1_weights[:local_experts],
                l2_weights[:local_experts],
                sym_buffer,
                l1_weights_sf=l1_weights_sf[:local_experts],
                l2_weights_sf=l2_weights_sf[:local_experts],
                **shared,
            )
            torch.npu.synchronize()
            return y.cpu(), counts.cpu()

        def compare(name, inputs, ids, weights, local_experts, **shared):
            counts = torch.bincount(
                ids.flatten().long(), minlength=world_size * local_experts
            ).to(device=device, dtype=torch.int32)
            dist.all_reduce(counts)
            counts = counts.cpu().view(world_size, local_experts)
            if (
                name == "uniform"
                and counts.sum(dim=1).min().item() <= FALLBACK_RECV_BUDGET
            ):
                raise AssertionError(
                    "Uniform routes must exercise multiple rounds on both ranks"
                )
            expected = counts[rank]
            ids = ids.to(device=device, dtype=torch.int32)
            with torch.no_grad():
                pipe_y, pipe_counts = run(
                    inputs, ids, weights, PIPE_RECV_BUDGET, local_experts, shared
                )
                fallback_y, fallback_counts = run(
                    inputs, ids, weights, FALLBACK_RECV_BUDGET, local_experts, shared
                )
            for actual in (pipe_counts, fallback_counts):
                torch.testing.assert_close(
                    actual, expected, msg=lambda detail: f"{name} counts: {detail}"
                )
            torch.testing.assert_close(
                pipe_y,
                fallback_y,
                rtol=1e-2,
                atol=1e-2,
                msg=lambda detail: f"{name} output: {detail}",
            )

        if world_size == 4:
            # EP4 * 4608 exceeds the W8 progress limit. With balanced routes
            # each rank receives 8192 or 4096 rows, straddling the CombineV1 gate.
            slots = torch.arange(TOKENS_PER_RANK * TOP_K, dtype=torch.int32)
            ids = (slots % (world_size * local_experts)).reshape(-1, TOP_K)
            compare("group_pipeline", x, ids, scores, local_experts)
            compare("combine_v2", x[:512], ids[:512], scores[:512], local_experts)
            return

        # Rank 1 receives no rows; rank 0 receives eight distinct routes per token.
        empty_ids = torch.arange(TOP_K, dtype=torch.int32).repeat(TOKENS_PER_RANK, 1)
        uniform_ids = (
            torch.rand(TOKENS_PER_RANK, world_size * local_experts).topk(TOP_K).indices
        )
        for name, ids in (("empty", empty_ids), ("uniform", uniform_ids)):
            compare(name, x, ids, scores, local_experts)

        # Balanced routes force multiple receive rounds only for the fallback
        # budget. Four experts exercise the shortest lag (one activation batch).
        inputs = torch.cat((x, -x, x.flip(0)))
        weights = scores.repeat(3, 1)
        slots = torch.arange(inputs.shape[0] * TOP_K, dtype=torch.int32)

        def balanced_ids(local_experts):
            return (slots % (world_size * local_experts)).reshape(-1, TOP_K)

        compare("short_lag", inputs, balanced_ids(4), weights, 4)

        # Nine experts leave a partial last activation batch. The 2K chunk
        # and 1K tail must share one full-input W8/W8 result.
        compare(
            "shared_int8_tail",
            inputs,
            balanced_ids(9),
            weights,
            9,
            shared_l1_weights=l1_weights[-1:],
            shared_l2_weights=l2_weights[-1:],
            shared_l1_weights_sf=l1_weights_sf[-1:],
            shared_l2_weights_sf=l2_weights_sf[-1:],
        )
        # Mixed W8/BF16 runs shared GMM2 once per chunk on the single-round
        # path, but once for the entire input on the multi-round path.
        compare(
            "shared_bf16_chunked",
            inputs,
            balanced_ids(8),
            weights,
            8,
            shared_l1_weights=l1_weights[-2:],
            shared_l2_weights=w2_bf16[-2:],
            shared_l1_weights_sf=l1_weights_sf[-2:],
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestMegaMoeA3GroupPipeline(unittest.TestCase):
    def test_pipe_matches_fallback_for_empty_and_uniform_routing(self):
        self._run_distributed(2, 1024)

    def test_w8a8_group_pipeline_and_small_batch_without_progress(self):
        self._run_distributed(4, 4608)

    def test_w4a8_single_window_progress_small_ep(self):
        self._run_distributed(2, 1024, w4a8=True)

    def test_w4a8_single_window_progress(self):
        # EP8 * 8192 is exactly the W4A8 progress threshold.
        self._run_distributed(8, 8192, w4a8=True)

    def test_w4a8_single_window_peer_width_fallback(self):
        # EP16 * 4608 exceeds the threshold without exceeding the EP limit.
        self._run_distributed(16, 4608, w4a8=True)

    def _run_distributed(self, world_size, hidden, *, w4a8=False):
        try:
            import torch
            import torch_npu
            from cann_ops_transformer.ops import (  # noqa: F401
                get_symm_buffer_for_mega_moe,
                mega_moe,
            )
        except ModuleNotFoundError as exc:
            if exc.name not in ("torch", "torch_npu", "cann_ops_transformer"):
                raise
            self.skipTest("Requires torch, torch_npu and cann_ops_transformer")
        if torch_npu.npu.device_count() < world_size or any(
            "Ascend910_93" not in torch_npu.npu.get_device_name(rank)
            for rank in range(world_size)
        ):
            self.skipTest(f"Requires {world_size} Ascend A3 devices")

        with TemporaryDirectory() as directory:
            store_url = (Path(directory) / "hccl_store").as_uri()
            workers = torch.multiprocessing.spawn(
                run_rank,
                args=(store_url, world_size, hidden, w4a8),
                nprocs=world_size,
                join=False,
            )
            deadline = monotonic() + TIMEOUT_SECONDS
            try:
                while not workers.join(timeout=max(0.0, deadline - monotonic())):
                    if monotonic() >= deadline:
                        pending = [
                            rank
                            for rank, process in enumerate(workers.processes)
                            if process.is_alive()
                        ]
                        self.fail(
                            f"A3 MegaMoe ranks did not finish within {TIMEOUT_SECONDS}s: {pending}"
                        )
            finally:
                for process in workers.processes:
                    if process.is_alive():
                        process.kill()
                for process in workers.processes:
                    process.join()


if __name__ == "__main__":
    unittest.main()
