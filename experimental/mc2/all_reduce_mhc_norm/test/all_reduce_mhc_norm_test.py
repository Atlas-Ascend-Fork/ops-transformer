# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check all seven outputs with a command-line-selected token count."""

import argparse
import importlib
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

for package_name in ("cann_ops_transformer_custom", "cann_ops_transformer"):
    module_name = f"{package_name}.ops.mc2.all_reduce_mhc_norm"
    try:
        op_package = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name and not module_name.startswith(f"{exc.name}."):
            raise
    else:
        npu_all_reduce_mhc_norm = op_package.npu_all_reduce_mhc_norm
        break
else:
    raise ImportError("install the all_reduce_mhc_norm Torch extension wheel first")


WIDTH = 5120
NORM_EPS = 1.0e-20
HC_EPS = 1.0e-6
SINKHORN_ITERS = 20
OUTPUT_NAMES = ("reduced", "z", "y", "new_post", "new_comb", "new_pre", "norm")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens",
        type=int,
        choices=(6, 8),
        required=True,
        help="number of tokens used for every launch",
    )
    parser.add_argument("--norm-eps", type=float, default=NORM_EPS)
    parser.add_argument(
        "--zero-y",
        action="store_true",
        help="use zero h_out/residual so norm receives an all-zero y row",
    )
    return parser.parse_args()


def make_cpu_inputs(token_count, world_size, launch_id):
    """Build rank-dependent payloads and nonzero, HF32-exact projection weights."""
    token = torch.arange(token_count).view(token_count, 1)
    dim = torch.arange(WIDTH).view(1, WIDTH)
    # The token/column pattern and launch gain expose row mixups and stale slots.
    exponent = (dim + dim // 17 + token * (dim // 64 + 1)) % 3
    gain = (8 + token).float() / 8 * (2.0**exponent) * (1 << (launch_id % 3))
    # One odd numerator plus even peer contributions keeps the sum between
    # BF16 values for every supported rank count, including 3/5/7 ranks.
    rank_values = torch.tensor(
        [1.0]
        + [(1 if peer == 1 else 2 * peer - 2) / 256 for peer in range(1, world_size)]
    )
    rank_inputs = (rank_values[:, None, None] * gain[None, :, :]).to(torch.bfloat16)
    branch = torch.arange(4).view(1, 4, 1)
    residual = (
        (2.0**branch)
        * (8 + (token[:, None, :] + branch) % 8)
        / 2048
        * (2.0 ** ((dim[:, None, :] + branch) % 2))
    ).to(torch.bfloat16)
    comb_matrix = torch.tensor(
        [
            [0.5, 0.25, 0.125, 0.125],
            [0.125, 0.5, 0.25, 0.125],
            [0.125, 0.125, 0.5, 0.25],
            [0.25, 0.125, 0.125, 0.5],
        ],
        dtype=torch.float32,
    )
    comb = torch.stack(
        [comb_matrix.roll(shifts=t % 4, dims=0) for t in range(token_count)]
    )
    post = torch.tensor([0.5, 1.0, 1.5, 2.0]).view(1, 4) + token.float() / 16
    pre = torch.tensor([0.125, 0.25, 0.5, 1.0]).view(1, 4) * (16 + token).float() / 16

    # Every K tile and residual branch contributes. BF16 z and these binary
    # weights are exact HF32 inputs; coefficient tolerance need not cover an
    # arbitrary FP32-to-HF32 input quantization error.
    fn = torch.zeros((24, 4 * WIDTH), dtype=torch.float32)
    for coefficient in range(24):
        for stream in range(4):
            for tile in range(27):
                tile_width = 192 if tile < 26 else 128
                offset = (coefficient * 37 + stream * 13 + tile * 11) % tile_width
                sign = -1 if (coefficient + stream + tile) % 3 == 0 else 1
                fn[coefficient, stream * WIDTH + tile * 192 + offset] = (
                    sign * (1 + coefficient % 3) / 64
                )
    scale = torch.tensor([0.25, 0.5, 0.125], dtype=torch.float32)
    base = (torch.arange(24, dtype=torch.float32) - 12) / 32
    weight = (1 + (torch.arange(WIDTH) % 8).float() / 16).to(torch.bfloat16)
    return rank_inputs, tuple(
        t.contiguous() for t in (residual, comb, post, fn, scale, base, pre, weight)
    )


def reference_outputs(
    rank_inputs,
    inputs,
    norm_eps=NORM_EPS,
    hc_eps=HC_EPS,
    sinkhorn_iters=SINKHORN_ITERS,
):
    """CPU mathematical reference with the kernel's BF16/epsilon boundaries."""
    residual = inputs[0]
    comb = inputs[1]
    post = inputs[2]
    fn = inputs[3]
    scale = inputs[4]
    base = inputs[5]
    pre = inputs[6]
    weight = inputs[7]
    acc = rank_inputs.float().sum(dim=0)
    value = post[:, :, None] * acc[:, None, :]
    for stream in range(4):
        value = value + comb[:, stream, :, None] * residual[:, stream, None, :].float()
    z = value.to(torch.bfloat16)
    mixed = torch.zeros_like(acc)
    for stream in range(4):
        mixed = mixed + pre[:, stream, None] * z[:, stream, :].float()
    y = mixed.to(torch.bfloat16)

    z_float = z.float()
    dot = z_float.flatten(1) @ fn.t()
    dot = dot / torch.sqrt(
        z_float.square().mean(dim=(1, 2), keepdim=False)[:, None] + norm_eps
    )
    new_pre = 1 / (1 + torch.exp(-(dot[:, :4] * scale[0] + base[:4]))) + hc_eps
    new_post = 2 / (1 + torch.exp(-(dot[:, 4:8] * scale[1] + base[4:8])))
    logits = (dot[:, 8:24] * scale[2] + base[8:24]).reshape(-1, 4, 4)
    matrix = torch.exp(logits - logits.amax(dim=2, keepdim=True))

    def row_sum(x):
        return ((x[:, :, 0] + x[:, :, 1]) + (x[:, :, 2] + x[:, :, 3]))[:, :, None]

    def col_sum(x):
        return (((x[:, 0, :] + x[:, 1, :]) + x[:, 2, :]) + x[:, 3, :])[:, None, :]

    # The first row normalization adds epsilon after division; all later
    # normalizations put epsilon in the denominator.
    matrix = matrix / row_sum(matrix) + hc_eps
    matrix = matrix / (col_sum(matrix) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        matrix = matrix / (row_sum(matrix) + hc_eps)
        matrix = matrix / (col_sum(matrix) + hc_eps)
    y_float = y.float()
    norm = (
        y_float
        * torch.rsqrt(y_float.square().mean(dim=1, keepdim=True) + norm_eps)
        * weight.float()
    ).to(torch.bfloat16)
    return acc.to(torch.bfloat16), z, y, new_post, matrix, new_pre, norm


def check_outputs(outputs, expected):
    if len(outputs) != len(OUTPUT_NAMES):
        raise AssertionError(f"expected seven outputs, received {len(outputs)}")
    for name, actual, reference in zip(OUTPUT_NAMES, outputs, expected):
        actual = actual.cpu()
        if actual.shape != reference.shape or actual.dtype != reference.dtype:
            raise AssertionError(
                f"{name}: unexpected shape/dtype {actual.shape}/{actual.dtype}"
            )
        if name == "norm":
            # The kernel preserves a particular FP32 rsqrt refinement/tree.
            # Permit one BF16 representable step at its final rounding boundary.
            if not torch.isfinite(actual.float()).all():
                raise AssertionError("norm contains non-finite values")
            ulps = (
                actual.view(torch.int16).int() - reference.view(torch.int16).int()
            ).abs()
            if int(ulps.max()) > 1:
                raise AssertionError(f"norm: max BF16 ULP error={int(ulps.max())}")
        else:
            # Exact binary fixtures make the BF16 reduced/z/y paths exact.
            # FP32 coefficients allow vector exp/div and reduction rounding.
            atol = 0.0 if name in ("reduced", "z", "y") else 2e-6
            rtol = 0.0 if name in ("reduced", "z", "y") else 1e-5
            torch.testing.assert_close(
                actual, reference, atol=atol, rtol=rtol, msg=name
            )


def log(message):
    print(
        f"[all_reduce_mhc_norm rank={os.environ.get('RANK')} "
        f"local={os.environ.get('LOCAL_RANK')}] {message}",
        flush=True,
    )


def main():
    args = parse_args()

    torch.set_num_threads(1)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", world_size=world_size, rank=rank)
    group = dist.new_group(ranks=list(range(world_size)))

    try:
        token_count = args.tokens
        launch_count = max(2, int(os.environ.get("ALL_REDUCE_MHC_NORM_LAUNCHES", "3")))
        for launch_id in range(launch_count):
            cpu_inputs = make_cpu_inputs(token_count, world_size, launch_id)
            rank_inputs = cpu_inputs[0]
            inputs = cpu_inputs[1]
            if args.zero_y:
                rank_inputs = torch.zeros_like(rank_inputs)
                inputs = (torch.zeros_like(inputs[0]), *inputs[1:])
            expected = reference_outputs(rank_inputs, inputs, norm_eps=args.norm_eps)
            # A reference with prematurely rounded acc must differ for this fixture.
            rounded_rank_inputs = expected[0][None, :, :]
            if not args.zero_y and torch.equal(
                expected[1],
                reference_outputs(rounded_rank_inputs, inputs, norm_eps=args.norm_eps)[
                    1
                ],
            ):
                raise RuntimeError(
                    "test inputs must distinguish FP32 accumulation from BF16 reduced input"
                )
            h_out = rank_inputs[rank].to("npu")
            outputs = npu_all_reduce_mhc_norm(
                h_out,
                *(t.to("npu") for t in inputs),
                group=group,
                hc_mult=4,
                sinkhorn_iters=SINKHORN_ITERS,
                norm_eps=args.norm_eps,
                hc_eps=HC_EPS,
            )
            log(
                f"kernel submitted tokens={token_count} launch={launch_id + 1}/{launch_count}"
            )
            torch.npu.synchronize()
            check_outputs(outputs, expected)
            log(f"tokens={token_count} launch={launch_id + 1} all seven outputs passed")

        dist.barrier(group=group)

    finally:
        try:
            # Partial initialization is owned by this HCCL group too. Never
            # release it while another rank/stream may still access its GM.
            torch.npu.synchronize()
            # The external group owner lets HCCL release its default Buffer,
            # channels, registrations and Engine Contexts together.
            dist.destroy_process_group(group)
            log("operator ProcessGroup destroyed; HCCL resources released")
            dist.destroy_process_group()
        except Exception as exc:
            # Device/coordination failure cannot establish that remote access
            # has stopped. Propagate failure and let torchrun terminate the
            # processes; do not continue a normal teardown or claim success.
            log("safe cleanup failed; stop normal teardown and exit the test process")
            raise RuntimeError(
                "AllReduceMhcNorm cleanup did not complete safely"
            ) from exc
    log("test passed")


if __name__ == "__main__":
    main()
