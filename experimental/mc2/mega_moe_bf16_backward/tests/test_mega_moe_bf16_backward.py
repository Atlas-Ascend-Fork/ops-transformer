# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the real BF16 backward against an FP64/autograd reference on Ascend."""

import argparse
import os
from pathlib import Path
import sys
import unittest

try:
    from cannbotdsl import aot
except ImportError:
    aot = None


TOKENS, HIDDEN, INTERMEDIATE, EXPERTS, CORES = 17, 64, 64, 3, 4
MODES = (("recompute", False, 10.0), ("saved", True, 10.0), ("unclamped", False, None))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_dsl"))


if aot is not None:

    @aot.export("mega_moe_bf16_backward_precision")
    def export_precision_cases():
        from mega_moe_backward.kernel import compile_program
        from mega_moe_backward.schedule import make_schedule

        def build(experts, rows, saved, clamp):
            padded, queue, *_ = make_schedule(
                [0] * experts, HIDDEN, INTERMEDIATE, CORES, rows, not saved, 256
            )
            compile_program(
                HIDDEN, INTERMEDIATE, experts, CORES, not saved, clamp, padded, queue
            )

        for _, saved, clamp in MODES:
            build(EXPERTS + 1, TOKENS * 3, saved, clamp)
        build(EXPERTS, TOKENS, False, 10.0)


def expert_golden(x, dy, alpha, w1, w2, raw, clamp):
    import torch
    from torch.nn.functional import silu

    z = raw.double().requires_grad_()
    route_weight = alpha.double().requires_grad_()
    gate, up = z.chunk(2, dim=1)
    if clamp is not None:
        gate, up = gate.clamp(max=clamp), up.clamp(-clamp, clamp)
    weighted = silu(gate) * up * route_weight[:, None]
    signal = (dy.double() @ w2.double().T).bfloat16().double()
    dz, da = torch.autograd.grad(weighted, (z, route_weight), signal)
    dz = dz.bfloat16().double()
    return (
        (dz @ w1.double().T).bfloat16(),
        da.bfloat16(),
        (x.double().T @ dz).bfloat16(),
        (weighted.detach().bfloat16().double().T @ dy.double()).bfloat16(),
    )


def fixtures():
    import torch

    rng = torch.Generator().manual_seed(4173)

    def random(shape):
        return (torch.randn(shape, generator=rng) / 8).bfloat16()

    x, dy = random((TOKENS, HIDDEN)), random((TOKENS, HIDDEN))
    w1 = random((EXPERTS, HIDDEN, 2 * INTERMEDIATE))
    w2 = random((EXPERTS, INTERMEDIATE, HIDDEN))
    shared1, shared2 = w1[:1].clone(), w2[:1].clone()
    ids = ((torch.arange(TOKENS)[:, None] + torch.arange(2)) % 2).int()
    alpha = torch.rand((TOKENS, 2), generator=rng).bfloat16()
    # A basis token exercises the exact clamp boundaries and a zero route weight.
    x[:, 0] = 0
    x[0].zero_()
    dy[0].zero_()
    x[0, 0] = dy[0, 0] = 1
    alpha[0, 0] = 0
    for weight in (w1, shared1):
        limits = torch.tensor([-12, -10, 10, 12], dtype=torch.bfloat16)
        weight[:, 0, :4] = limits
        weight[:, 0, INTERMEDIATE : INTERMEDIATE + 4] = limits
    for weight in (w2, shared2):
        weight[:, :4, 0] = torch.tensor([0.125, 0.25, 0.5, 0.75], dtype=torch.bfloat16)

    cases = []
    for name, saved, clamp in MODES:
        routed_dx = torch.empty((TOKENS, 2, HIDDEN), dtype=torch.bfloat16)
        da, dw1, dw2 = (
            torch.empty_like(alpha),
            torch.zeros_like(w1),
            torch.zeros_like(w2),
        )
        reserves = []
        for expert in (0, 1):
            tokens, slots = (ids == expert).nonzero(as_tuple=True)
            inputs = x[tokens]
            raw = (inputs.double() @ w1[expert].double()).bfloat16()
            if saved:
                # Deliberately change a saved pair so accidental recompute fails.
                raw[-1, 1], raw[-1, INTERMEDIATE + 1] = 1.5, -2.0
                reserves.append(raw)
            dx, da[tokens, slots], dw1[expert], dw2[expert] = expert_golden(
                inputs,
                dy[tokens],
                alpha[tokens, slots],
                w1[expert],
                w2[expert],
                raw,
                clamp,
            )
            routed_dx[tokens, slots] = dx
        shared_raw = (x.double() @ shared1[0].double()).bfloat16()
        sx, _, ds1, ds2 = expert_golden(
            x, dy, torch.ones(TOKENS), shared1[0], shared2[0], shared_raw, clamp
        )
        dx = (routed_dx[:, 0].float() + routed_dx[:, 1].float() + sx.float()).bfloat16()
        assert da[0, 0] != 0
        routed_reserve = torch.cat(reserves).chunk(2, dim=1) if saved else None
        shared_reserve = shared_raw.unsqueeze(0).chunk(2, dim=2) if saved else None
        cases.append(
            dict(
                name=name,
                clamp=clamp,
                routed=routed_reserve,
                shared=shared_reserve,
                expected=(dx, da, dw1, dw2, ds1.unsqueeze(0), ds2.unsqueeze(0)),
            )
        )

    raw = (x.double() @ w1[0].double()).bfloat16()
    gx, ga, g1, g2 = expert_golden(x, dy, alpha[:, 0], w1[0], w2[0], raw, 10.0)
    cpu_expected = (
        gx,
        ga,
        torch.stack((g1, torch.zeros_like(g1), torch.zeros_like(g1))),
        torch.stack((g2, torch.zeros_like(g2), torch.zeros_like(g2))),
    )
    return (x, dy, ids, alpha, w1, w2, shared1, shared2), cases, cpu_expected


def compare(name, actual, golden):
    import torch

    worst = 0.0
    names = ("dx", "dalpha", "dw1", "dw2", "dshared_w1", "dshared_w2")
    for key, value, expected in zip(names[: len(golden)], actual, golden, strict=True):
        value = value.cpu()
        torch.testing.assert_close(
            value,
            expected,
            rtol=0.03125,
            atol=0.001,
            msg=lambda detail: f"{name}.{key}: {detail}",
        )
        relative = torch.linalg.vector_norm((value.float() - expected.float())).item()
        relative /= max(torch.linalg.vector_norm(expected.float()).item(), 1e-12)
        assert relative <= 0.01, f"{name}.{key}: relative L2 {relative:.6g}"
        worst = max(worst, relative)
    print(f"PASS {name} max_relative_l2={worst:.6g}", flush=True)


def run(fixture, device):
    import torch
    from mega_moe_backward import mega_moe_backward, prepare_grouped

    torch.npu.set_device(device)
    operands, cases, cpu_expected = fixture
    x, dy, _, alpha, w1, w2, _, _ = operands
    args = (x, dy, alpha[:, 0], w1, w2, (TOKENS, 0, 0))
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "CPU inputs require an explicit Ascend NPU device"
    ):
        prepare_grouped(*args, cores=CORES)
    compare(
        "cpu_packing",
        prepare_grouped(*args, device=device, cores=CORES)(),
        cpu_expected,
    )

    x, dy, ids, alpha, w1, w2, sw1, sw2 = (item.to(device) for item in operands)
    for case in cases:

        def upload(reserve):
            return (
                None
                if reserve is None
                else tuple(value.to(device) for value in reserve)
            )

        actual = mega_moe_backward(
            dy,
            x,
            ids,
            alpha,
            w1,
            w2,
            routed_l1_reserve=upload(case["routed"]),
            shared_weight1=sw1,
            shared_weight2=sw2,
            shared_l1_reserve=upload(case["shared"]),
            activation_clamp=case["clamp"],
            cores=CORES,
        )
        compare(case["name"], actual, case["expected"])
        assert (
            torch.count_nonzero(actual[2][2]).item()
            == torch.count_nonzero(actual[3][2]).item()
            == 0
        )


def npu_device(rank):
    import torch
    import torch_npu

    return torch.device(f"npu:{rank}")


def test_mega_moe_bf16_backward():
    try:
        import torch

        device = npu_device(0)
    except ImportError as exc:
        raise unittest.SkipTest("PyTorch and torch-npu are required") from exc
    if not torch.npu.is_available():
        raise unittest.SkipTest("Ascend NPU is required")
    run(fixtures(), device)


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare",
        type=Path,
        help="build Native variants and save one shared input bank",
    )
    mode.add_argument(
        "--prepared",
        type=Path,
        help="test against the previously prepared bank and variants",
    )
    parser.add_argument(
        "--device", type=int, default=int(os.environ.get("LOCAL_RANK", 0))
    )
    args = parser.parse_args()
    if args.prepare is not None:
        args.prepare.mkdir(parents=True, exist_ok=True)
        source = Path(__file__).resolve()
        aot.build(
            collectors=source.parent,
            target="dav-3510",
            output=args.prepare / "native",
            pattern=source.name,
        )
        torch.save(fixtures(), args.prepare / "golden.pt")
    elif args.prepared is not None:
        os.environ["CANNBOTDSL_NATIVE_BINARY_MODE"] = "require"
        aot.register_directory(args.prepared / "native")
        run(
            torch.load(args.prepared / "golden.pt", weights_only=True),
            npu_device(args.device),
        )
    else:
        run(fixtures(), npu_device(args.device))
