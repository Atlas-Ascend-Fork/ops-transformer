# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ordinary-precision reference arithmetic for the XPU and the HiF8 code check."""

from contextlib import contextmanager

import torch


@contextmanager
def arch92_cpu_environment():
    """Preserve subnormals until an explicit instruction boundary on arch92."""
    # PyTorch exposes a setter but no getter. Probe before converting the inputs.
    tiny = torch.tensor(1, dtype=torch.int32, device="cpu").view(torch.float32)
    flushed = (tiny + tiny).view(torch.int32).item() == 0
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    try:
        if flushed and not torch.set_flush_denormal(False):
            raise RuntimeError("arch92 reference requires CPU subnormal arithmetic")
        if precision != "highest":
            torch.set_float32_matmul_precision("highest")
        with torch.autocast("cpu", enabled=False):
            yield
    finally:
        if flushed:
            torch.set_flush_denormal(True)
        if precision != "highest":
            torch.set_float32_matmul_precision(precision)
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)


def front_parts_64(dim, width, tokens, short=False):
    return front_parts(dim, width, tokens, 64, short)


def front_parts(dim, width, tokens, cores, short=False):
    """BF16 reference split count, independent of the installed DSL package."""
    rows = min(tokens, 128)
    aligned_rows = (rows + 15) // 16 * 16
    candidates = []
    # Count only complete BF16 tiles fitting one wave and 64 KiB of partials.
    # The remote peer has no access to the DUT or its launch metadata.
    for parts in range(1, 16384 // width + 1):
        k = (dim + parts - 1) // parts
        if k % 32 or dim - (parts - 1) * k < 32:
            continue
        for groups in range(1, min(32, width // 64, cores // parts) + 1):
            n = width // groups
            if width % groups or n % 16:
                continue
            tile = next(t for t in (128, 96, 80, 64, 16) if n % t == 0)
            load = 2 * k * (rows * (n // tile) + n)
            store = rows * n * (2 if parts == 1 else 4)
            mac = aligned_rows * n * k // 32
            cost = max(load, store, mac)
            merge = (
                ((rows + cores - 1) // cores) * width * parts * (2 if parts == 1 else 4)
            )
            candidates.append(
                (cost + merge, bool(k % 256), -parts * groups, groups, parts, cost)
            )
    if short:
        bounded = [item for item in candidates if dim <= item[4] * 512]
        if not bounded:
            budget = min(candidates)[5]
            return max(item[4] for item in candidates if item[5] <= budget)
        candidates = bounded
    return min(candidates)[4]


def qa_parts_64(tokens, dim, rank, heads, nz, return_qr):
    short = (nz and tokens <= 8 and heads >= 64) or (
        not nz and return_qr and tokens >= 128
    )
    return front_parts_64(dim, rank, tokens, short)


def is_arch35(soc):
    family = str(soc).strip().lower().split("_", 1)[0]
    return family in (
        "ascend950",
        "ascend950pr",
        "ascend950dt",
        "dav-3510",
        "arch35",
        "3510",
        "a5",
    )


def qa_mean_square(value, *, arch35=False):
    # Reduce each 64-lane register, then add its FP32 sum in register order.
    sums = value.square().unflatten(-1, (-1, 64))
    if arch35:
        for _ in range(6):
            sums = sums[..., 0::2] + sums[..., 1::2]
    else:
        sums = sums.sum(-1, keepdim=True)
    total = sums[:, 0]
    for segment in sums.unbind(1)[1:]:
        total = total + segment
    return total * (1.0 / value.shape[-1])


def rms_norm(value, gamma, epsilon, *, arch35_qa=False, sqrt_fn=torch.sqrt):
    value = value.float()
    mean = (
        qa_mean_square(value, arch35=True)
        if arch35_qa
        else value.square().mean(-1, keepdim=True)
    )
    root = sqrt_fn(mean + epsilon)
    overflow = root.isinf().flatten()
    if overflow.any():
        # Independently recompute just the overflowing rows, using a power
        # of two to keep the sum in range even on peers without FP64.
        rows = value[overflow] * 2.0**-72
        root[overflow] = (
            rows.square().mean(-1, keepdim=True) + epsilon * 2.0**-144
        ).sqrt() * 2.0**72
    return value / root * gamma.float()
