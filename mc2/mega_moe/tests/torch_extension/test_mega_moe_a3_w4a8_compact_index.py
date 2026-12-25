# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare W4A8 CompactIndex and expanded routing on two Atlas A3 devices."""

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory


WORLD_SIZE = 2
INTERMEDIATE = 512
# Above the batched CompactIndex token limit (128K) and the normal 4096-slot limit.
EXPANDED_CAPACITY = 128 * 1024 + 1


def _weights(torch, torch_npu, generator, experts, width, columns):
    weights, scales, biases = [], [], []
    for _ in range(experts):
        q = torch.randint(
            -7, 8, (width, columns), dtype=torch.int8, generator=generator
        )
        scale = torch.full((columns,), 1.0 / (7 * width**0.5), dtype=torch.float32)
        # Pack the low nibble first. The bias compensates for shifting each weight by 8.
        pairs = (q + 8).byte().reshape(width, columns // 2, 2)
        packed = ((pairs[..., 1] << 4) | pairs[..., 0]).view(torch.int8)
        nz = torch_npu.npu_format_cast(packed.npu(), torch_npu.Format.FRACTAL_NZ)
        weights.append(nz.view(torch.int32))
        scales.append(scale.view(torch.int32).long().view(torch.uint64).npu())
        biases.append((q.sum(0, dtype=torch.int32) * scale * 8).npu())
    return weights, scales, biases


def _compare(rank, hidden, experts, topk, cases):
    import torch
    import torch.distributed as dist
    import torch_npu
    from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

    generator = torch.Generator().manual_seed(712 + rank)
    local = experts // WORLD_SIZE
    w1, s1, b1 = _weights(torch, torch_npu, generator, local, hidden, 2 * INTERMEDIATE)
    w2, s2, b2 = _weights(torch, torch_npu, generator, local, INTERMEDIATE, hidden)

    for tokens, capacity in cases:
        rng = torch.Generator().manual_seed(789 + tokens + rank)
        x = torch.randn((tokens, hidden), generator=rng).bfloat16().npu()
        scores = torch.randn((tokens, experts), generator=rng)
        scores[:, :local] += 0.55
        scores[:, 0] += 2.0
        ids = scores.topk(topk, sorted=False).indices
        # Distinguish both token and slot permutations after unpermute.
        weights = (
            torch.arange(1, topk + 1).float()
            + (torch.arange(tokens)[:, None] % 17) / 32
        )
        probs = (weights / weights.sum(dim=1, keepdim=True)).bfloat16().npu()
        counts = torch.bincount(ids.flatten(), minlength=experts).int().npu()
        dist.all_reduce(counts)
        expected = counts.cpu().view(WORLD_SIZE, local)[rank]
        ids = ids.int().npu()

        reference = None
        full = tokens * WORLD_SIZE * topk
        for limit, budget in (
            (EXPANDED_CAPACITY, full),
            (capacity, 0),
            (capacity, max(17, tokens // 2)),
        ):
            sym = get_symm_buffer_for_mega_moe(
                dist.group.WORLD,
                num_experts=experts,
                num_max_tokens_per_rank=limit,
                num_topk=topk,
                hidden=hidden,
                intermediate_hidden=INTERMEDIATE,
                max_recv_token_num=budget,
                dispatch_quant_mode=2,
                dispatch_quant_out_dtype=torch.int8,
            )
            y, actual = mega_moe(
                x,
                ids,
                probs,
                w1,
                w2,
                sym,
                l1_weights_sf=s1,
                l2_weights_sf=s2,
                l1_bias=b1,
                l2_bias=b2,
            )
            output = y.cpu()
            case = f"rank={rank} H={hidden} BS={tokens} capacity={limit} recv={budget}"
            torch.testing.assert_close(
                actual.cpu(), expected, msg=lambda detail: f"{case} counts: {detail}"
            )
            if reference is None:
                if not torch.isfinite(output).all() or not torch.count_nonzero(output):
                    raise AssertionError(f"{case} invalid reference output")
                reference = output
            else:
                torch.testing.assert_close(
                    output,
                    reference,
                    rtol=0,
                    atol=0,
                    msg=lambda detail: f"{case} output: {detail}",
                )


def _run_rank(rank, store_url):
    import torch
    import torch.distributed as dist
    import torch_npu

    torch_npu.npu.set_device(rank)
    torch_npu.npu.config.allow_internal_format = True
    dist.init_process_group(
        "hccl",
        init_method=store_url,
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(minutes=5),
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        torch.npu.synchronize()
        # Normal Dispatch, then Batched Dispatch with both slot widths and a one-token tail.
        _compare(rank, 1024, 8, 2, [(33, 2048), (1025, 2048)])
        _compare(rank, 2048, 256, 8, [(129, 2048), (2049, 4096), (4097, 4097)])
    finally:
        dist.destroy_process_group()


class TestMegaMoeA3W4A8CompactIndex(unittest.TestCase):
    def test_matches_expanded_routing(self):
        try:
            import torch
            import torch_npu
        except ModuleNotFoundError as exc:
            if exc.name not in ("torch", "torch_npu"):
                raise
            self.skipTest("Requires torch and torch_npu")
        if torch_npu.npu.device_count() < WORLD_SIZE or any(
            "Ascend910_93" not in torch_npu.npu.get_device_name(rank)
            for rank in range(WORLD_SIZE)
        ):
            self.skipTest("Requires two Ascend A3 devices")
        with TemporaryDirectory() as directory:
            url = (Path(directory) / "hccl_store").as_uri()
            torch.multiprocessing.spawn(_run_rank, args=(url,), nprocs=WORLD_SIZE)


if __name__ == "__main__":
    unittest.main()
