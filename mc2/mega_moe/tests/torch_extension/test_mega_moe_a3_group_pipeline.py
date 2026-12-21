# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A3 group pipeline vs multi-round fallback for routed and fused shared experts."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest


WORLD_SIZE = 2
LOCAL_EXPERTS = 64
NUM_EXPERTS = WORLD_SIZE * LOCAL_EXPERTS
TOKENS_PER_RANK = 1024
TOP_K = 8
HIDDEN = 1024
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


def run_rank(rank, store_url):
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
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=TIMEOUT_SECONDS),
    )
    try:
        dist.all_reduce(torch.ones(1, device=device))
        torch.npu.synchronize()
        torch.manual_seed(1234 + rank)

        x = torch.randn((TOKENS_PER_RANK, HIDDEN), dtype=torch.bfloat16, device=device)
        scores = torch.ones(
            (TOKENS_PER_RANK, TOP_K), dtype=torch.float32, device=device
        )
        # Every local expert owns one weight tensor in the routed TensorList.
        w1_bf16 = [
            torch.randn((HIDDEN, 2 * INTERMEDIATE), dtype=torch.bfloat16, device=device)
            for _ in range(LOCAL_EXPERTS)
        ]
        w2_bf16 = [
            torch.randn((INTERMEDIATE, HIDDEN), dtype=torch.bfloat16, device=device)
            for _ in range(LOCAL_EXPERTS)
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

        # Rank 1 receives no rows; rank 0 receives eight distinct routes per token.
        empty_ids = torch.arange(TOP_K, dtype=torch.int32).repeat(TOKENS_PER_RANK, 1)
        uniform_ids = torch.rand(TOKENS_PER_RANK, NUM_EXPERTS).topk(TOP_K).indices

        def run(inputs, ids, weights, recv_budget, local_experts, shared):
            sym_buffer = get_symm_buffer_for_mega_moe(
                dist.group.WORLD,
                num_experts=WORLD_SIZE * local_experts,
                num_max_tokens_per_rank=inputs.shape[0],
                num_topk=TOP_K,
                hidden=HIDDEN,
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
                ids.flatten().long(), minlength=WORLD_SIZE * local_experts
            ).to(device=device, dtype=torch.int32)
            dist.all_reduce(counts)
            counts = counts.cpu().view(WORLD_SIZE, local_experts)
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

        for name, ids in (("empty", empty_ids), ("uniform", uniform_ids)):
            compare(name, x, ids, scores, LOCAL_EXPERTS)

        # Balanced routes force multiple receive rounds only for the fallback
        # budget. Four experts exercise the shortest lag (one activation batch).
        inputs = torch.cat((x, -x, x.flip(0)))
        weights = scores.repeat(3, 1)
        slots = torch.arange(inputs.shape[0] * TOP_K, dtype=torch.int32)

        def balanced_ids(local_experts):
            return (slots % (WORLD_SIZE * local_experts)).reshape(-1, TOP_K)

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
        if torch_npu.npu.device_count() < WORLD_SIZE or any(
            "Ascend910_93" not in torch_npu.npu.get_device_name(rank)
            for rank in range(WORLD_SIZE)
        ):
            self.skipTest("Requires two Ascend A3 devices")

        with TemporaryDirectory() as directory:
            store_url = (Path(directory) / "hccl_store").as_uri()
            workers = torch.multiprocessing.spawn(
                run_rank, args=(store_url,), nprocs=WORLD_SIZE, join=False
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
