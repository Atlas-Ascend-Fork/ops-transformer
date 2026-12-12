# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------
"""Generate FlashAttnMetadata with the kernel in this checkout and a CANN Host context."""

import fcntl
import hashlib
import importlib.util
import os
import runpy
import subprocess
import sysconfig
from functools import lru_cache
from pathlib import Path

import torch


_SOURCE = Path(__file__).resolve().parent
_ATTENTION = _SOURCE.parents[2]
# Load the checkout's sizing rules without registering the NPU Torch extension.
_shape = runpy.run_path(
    str(_ATTENTION / "flash_attn/torch_extension/metadata_shape.py")
)


@lru_cache(maxsize=1)
def _load_kernel():
    sdk = os.environ.get("ASCEND_HOME_PATH")
    if not sdk:
        raise RuntimeError(
            "Source the CANN toolkit set_env.sh before generating Host metadata"
        )
    sdk = str(Path(sdk).resolve())
    python_include = sysconfig.get_path("include")
    torch_include = str(Path(torch.__file__).resolve().parent / "include")
    key = hashlib.sha256(
        repr((sdk, python_include, torch_include, torch.__version__)).encode()
    ).hexdigest()[:16]
    build = _ATTENTION.parent / "build" / "flash_attn_metadata_host" / key
    build.mkdir(parents=True, exist_ok=True)
    with (build / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            [
                "cmake",
                "-S",
                str(_SOURCE),
                "-B",
                str(build),
                f"-DCANN_ROOT={sdk}",
                f"-DPYTHON_INCLUDE={python_include}",
                f"-DTORCH_INCLUDE={torch_include}",
            ],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(build), "--parallel", "2"], check=True)
        name = "_flash_attn_metadata_host"
        spec = importlib.util.spec_from_file_location(name, build / (name + ".so"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    *,
    head_dim_v=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    is_grad_enabled=False,
    dropout_p=0.0,
):
    """Return a contiguous CPU int32 tensor for the target SOC:AIC:AIV."""
    target = os.environ.get("FLASH_ATTN_METADATA_TARGET", "")
    try:
        soc, aic, aiv = target.split(":")
        aic, aiv = int(aic), int(aiv)
        if not soc or not 0 < aic <= aiv <= 2**31 - 1:
            raise ValueError
    except ValueError:
        raise ValueError(
            "Set FLASH_ATTN_METADATA_TARGET=SOC:AIC:AIV using the simulator's core limits"
        ) from None
    if num_heads_q <= 0 or num_heads_kv <= 0 or num_heads_q % num_heads_kv:
        raise ValueError("num_heads_q must be a positive multiple of num_heads_kv")

    inputs = dict(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
    )
    for name, tensor in inputs.items():
        if tensor is not None:
            if tensor.ndim != 1 or tensor.dtype != torch.int32:
                raise ValueError(f"{name} must be a 1-D torch.int32 tensor")
            inputs[name] = tensor.detach().cpu().contiguous().numpy()
    batch = _shape["calculate_batch_size"](batch_size, cu_seqlens_q, seqused_q)
    if batch_size not in (None, -1) and batch_size != batch:
        raise ValueError(
            f"batch_size={batch_size} does not match inferred batch size {batch}"
        )
    words = _shape["calculate_metadata_size"](
        batch,
        num_heads_kv,
        num_heads_q,
        max_seqlen_q,
        max_seqlen_kv,
        is_grad_enabled,
        core_nums=(aic, aiv),
    )
    attrs = dict(
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        batch_size=batch,
        head_dim_v=head_dim_v,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_out=layout_out,
        is_grad_enabled=is_grad_enabled,
        dropout_p=float(dropout_p),
        soc_version=soc,
        aic_core_num=aic,
        aiv_core_num=aiv,
    )
    output = torch.zeros(words, dtype=torch.int32, device="cpu")
    _load_kernel().compute(
        inputs, {k: v for k, v in attrs.items() if v is not None}, output.numpy()
    )
    return output
