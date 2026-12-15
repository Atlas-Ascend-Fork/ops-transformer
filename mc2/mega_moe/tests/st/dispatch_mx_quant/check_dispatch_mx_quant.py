# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run on Ascend 950 after sourcing CANN. Use --build-only and --library to separate CPU and NPU work."""

import argparse
import ctypes
import os
from pathlib import Path
import platform
import subprocess
import tempfile


GROUP_SIZE = 32


def build(output):
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    subprocess.run(
        [
            sdk / "tools/bisheng_compiler/bin/bisheng",
            "--asc-aicore-lang",
            "--npu-arch=dav-3510",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            f"-I{sdk}/{platform.machine()}-linux/asc/include",
            f"-I{sdk}/include",
            f"-L{sdk}/lib64",
            Path(__file__).with_name("dispatch_mx_quant.asc"),
            "-o",
            output,
        ],
        check=True,
    )


def check(library):
    import torch
    import torch_npu

    lib = ctypes.CDLL(str(library.resolve()))
    launch = lib.LaunchDispatchMxQuant
    launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 2
    launch.restype = None
    groups = lib.DispatchHiddenDim() // GROUP_SIZE
    # 1.5 和相邻的下一个 BF16 对应尾数 0x40 和 0x41。
    maxima = [
        0,
        2.0**-126,
        1.5,
        1.5078125,
        1.75,
        1.7578125,
        1e-6,
        5e-5,
        1.9921875,
        6,
        7,
        448,
        57344,
    ]
    samples = torch.tensor([maxima[i % len(maxima)] for i in range(groups)])
    x = samples[:, None] * torch.tensor([1, -0.5, 0.25, -1] * (GROUP_SIZE // 4))
    x[1].fill_(2.0**-126)
    x[-3].fill_(float("inf"))
    x[-2].fill_(float("-inf"))
    x[-1].fill_(float("nan"))
    x = x.to(torch.bfloat16).reshape(1, -1).npu()

    # CANN 9.3.0 DynamicMxQuant 前四组的首元素编码和 E8M0 scale，固定小值和进位边界语义。
    cases = [
        (torch_npu.float4_e2m1fn_x2, 2, [0, 0, 7, 5], [0, 0, 125, 126]),
        (torch.float8_e4m3fn, 1, [0, 64, 124, 124], [0, 0, 119, 119]),
        (torch.float8_e5m2, 1, [0, 64, 122, 122], [0, 0, 112, 112]),
    ]
    for fmt, (dtype, alg, codes, scales) in enumerate(cases):
        y, s = torch_npu.npu_dynamic_mx_quant(
            x, axis=-1, dst_type=dtype, block_size=GROUP_SIZE, scale_alg=alg
        )
        expected_data = y.cpu().contiguous().view(torch.uint8).reshape(groups, -1)
        expected_scale = s.cpu().contiguous().view(torch.uint8).reshape(groups)
        first = expected_data[:4, 0] & (15 if alg == 2 else 255)
        if first.tolist() != codes or expected_scale[:4].tolist() != scales:
            raise AssertionError(
                f"DynamicMxQuant {dtype}: {first.tolist()}, {expected_scale[:4].tolist()}"
            )

        data = torch.empty_like(expected_data, device=x.device)
        scale = torch.empty_like(expected_scale, device=x.device)
        args = (
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            data.data_ptr(),
            scale.data_ptr(),
            fmt,
        )
        launch(*args, 0)
        if torch.equal(scale.cpu(), expected_scale):
            raise AssertionError(
                f"{dtype}: samples do not distinguish dispatch modes 4 and 5"
            )
        launch(*args, 1)
        torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0, atol=0)
        torch.testing.assert_close(data.cpu(), expected_data, rtol=0, atol=0)
        print(
            f"PASS {dtype} scale_alg={alg} data={data.numel()} scale={scale.numel()} bytes"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build-only", type=Path)
    mode.add_argument("--library", type=Path)
    options = parser.parse_args()
    if options.build_only:
        build(options.build_only)
    elif options.library:
        check(options.library)
    else:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dispatch_mx_quant.so"
            build(path)
            check(path)
