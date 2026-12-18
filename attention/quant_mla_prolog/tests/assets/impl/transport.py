# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""适配 HiF8 实数 CSV、CPU 编码和 uint8 接口载体。

数值定义保留在 reference 中，此模块只连接 TTK 的传输表示。
"""

import importlib.util
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch

_HOST_CACHE = {}


def reference():
    name = "quant_mla_prolog_pytest_9eeace4"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("reference.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def is_hif8(value):
    return value is not None and "hifloat8" in str(value.dtype)


def to_torch(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        if is_hif8(value) or "float4_e1m2" in str(value.dtype):
            return value.view(torch.uint8)
        return value
    arr = np.asarray(value)
    name = str(arr.dtype)
    if name in ("float4_e1m2", "hifloat4"):
        # TTK NumPy stores one E1M2 code per element. The even element is low.
        if not arr.ndim or arr.shape[-1] % 2:
            raise ValueError(f"HiF4 needs an even last dimension, got {arr.shape}")
        codes = np.ascontiguousarray(arr).view(np.uint8)
        packed = (codes[..., ::2] & 0x0F) | ((codes[..., 1::2] & 0x0F) << 4)
        return torch.from_numpy(packed)
    if "hifloat8" in name:
        return torch.from_numpy(arr.view(np.uint8))
    if "bfloat16" in name:
        return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
    if "float8_e4m3fn" in name:
        return torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e4m3fn)
    if "float8_e5m2" in name:
        return torch.from_numpy(arr.view(np.uint8)).view(torch.float8_e5m2)
    if "e8m0" in name:
        native = getattr(torch, "float8_e8m0fnu", None)
        raw = torch.from_numpy(arr.view(np.uint8))
        return raw.view(native) if native is not None else raw
    return torch.from_numpy(arr)


def normalize_hif8(value):
    """按饱和、半值远离零舍入、NaN 转零及规范零编码处理 HiF8。

    有限编码的语义值重新编码具有幂等性；原始 uint8 不按实数输入解释。
    """
    if not is_hif8(value):
        return
    # All finite encodings round-trip exactly. Avoid materializing a full
    # FP32 copy and the encoder scratch space for multi-GiB weights/cache.
    raw = (
        value.view(torch.uint8)
        if torch.is_tensor(value)
        else np.asarray(value).view(np.uint8)
    )
    rows = max(1, (1 << 22) // max(1, int(np.prod(raw.shape[1:]))))
    for start in range(0, len(raw), rows):
        part = raw[start : start + rows]
        part[part == 0x80] = 0
        part[part == 0x6F] = 0x6E
        part[part == 0xEF] = 0xEE


def _bind_cache(host, key):
    # One input generation feeds both invocations. Share the host storage
    # (including gaps), never the mutable device clone, and release on last use.
    switches = sys.modules.get("ttk.switches")
    config = switches.get_global_storage() if switches else None
    joint = getattr(config, "eager_enabled", False) and getattr(
        config, "aclgraph_enabled", False
    )
    _HOST_CACHE.clear()
    _HOST_CACHE[key] = [host] * (2 if joint else 1)


def remember_cache(value, key):
    """为非原生 dtype 回退路径保留 CPU CSV 的底层存储和视图。

    框架可能物化为连续的原生 HiF8 张量；布局仅来自 CSV 生成的 ndarray，不设置固定间隔。
    """
    if torch.is_tensor(value):
        host = to_torch(value)
    else:
        arr = np.asarray(value)
        # numpy.as_strided inserts a DummyArray between the view and the
        # original storage. Follow it as well as NumPy's dtype proxy views.
        root = base = arr
        while getattr(base, "base", None) is not None:
            base = base.base
            if isinstance(base, np.ndarray):
                root = base
        if not root.flags.c_contiguous:
            raise ValueError("expected a contiguous backing store for the Cache")
        offset = (arr.ctypes.data - root.ctypes.data) // arr.itemsize
        strides = tuple(s // arr.itemsize for s in arr.strides)
        raw = torch.from_numpy(root.view(np.uint8).reshape(-1))
        if "bfloat16" in str(arr.dtype):
            raw = raw.view(torch.bfloat16)
        elif arr.itemsize != 1:
            raise ValueError(f"unexpected HiF8-path Cache dtype {arr.dtype}")
        host = raw.as_strided(arr.shape, strides, offset)
    _bind_cache(host, key)


def loaded_cache_host(value, key):
    """手动加载数据跳过输入钩子时，恢复 CSV 声明的布局。

    名称仅作为元数据查找键，不用于分类用例。
    """
    import ast
    import csv
    from ttk.core_modules.common.backend.torch_backend import np_to_torch_inputs
    from ttk.switches import get_global_storage

    # Manual replay may use an external suite instead of the bundled CSVs.
    inputs = getattr(get_global_storage(), "input_files", None) or ()
    sources = [Path(p) for p in inputs if Path(p).suffix.lower() == ".csv"]
    matches = []
    for path in sources or Path(__file__).parents[1].glob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            matches.extend(
                r for r in csv.DictReader(stream) if r.get("testcase_name") == key
            )
    if len(matches) != 1:
        raise ValueError("Cannot resolve unique CSV layout for loaded HiF8 cache")
    row = matches[0]
    shape = ast.literal_eval(row["tensor_view_shapes"])[11]
    if tuple(value.shape) != tuple(shape):
        raise ValueError("Loaded HiF8 cache shape disagrees with input CSV")
    stores = (
        ast.literal_eval(row["tensor_storage_shapes"])
        if row.get("tensor_storage_shapes")
        else None
    )
    strides = (
        ast.literal_eval(row["tensor_view_strides"])
        if row.get("tensor_view_strides")
        else None
    )
    offsets = (
        ast.literal_eval(row["tensor_view_offsets"])
        if row.get("tensor_view_offsets")
        else None
    )
    storage_shape = stores[11] if stores and stores[11] is not None else shape
    stride = (
        strides[11]
        if strides and strides[11] is not None
        else (shape[1] * shape[3], shape[3], shape[3], 1)
    )
    offset = (offsets[11] or 0) if offsets else 0
    # 保护区按参考字节哨兵初始化；逻辑行从已加载输入复制，不重新采样或编码。

    import ml_dtypes

    dtype = ml_dtypes.bfloat16 if value.dtype == torch.bfloat16 else np.uint8
    storage = np.zeros(storage_shape, dtype=dtype)
    storage.view(np.uint8).fill(0x5A)
    meta = SimpleNamespace(
        np_storages=[storage],
        flat_tensor_view_shapes=[shape],
        flat_tensor_dtypes=["bfloat16" if value.dtype == torch.bfloat16 else "uint8"],
        flat_view_stride=lambda _: stride,
        flat_view_offset=lambda _: offset,
    )
    host = np_to_torch_inputs(meta, [storage])[0]
    host.copy_(to_torch(value).detach().cpu())
    _bind_cache(host, key)
    return host


def prepare_device_cache(value, key, declared_dtype=None):
    if (
        not is_hif8(value)
        and "hifloat8" not in str(declared_dtype)
        and key not in _HOST_CACHE
    ):
        return to_torch(value)
    if key not in _HOST_CACHE:
        loaded_cache_host(value, key)
    from ttk.core_modules.common.backend.npu_torch_backend import NpuTorchBackend

    host = _HOST_CACHE[key].pop()
    if not _HOST_CACHE[key]:
        del _HOST_CACHE[key]
    prepared = NpuTorchBackend()._clone_full_storage(host, value.device)
    # 保留 TTK 绑定的同一参数对象，仅调整接口 dtype 与底层存储表示。
    value.data = prepared
    return value


def high_golden_dumper(compare_context):
    """Reuse TTK's formatter and keep high references outside its replay tree."""
    from ttk.core_modules.common.dump import case_directory_name, get_formatter
    from ttk.core_modules.common.dump.naming import encode_shape
    from ttk.switches import get_global_storage
    from ttk.utilities.dtypes import dtype_to_name

    switches = get_global_storage()
    config = switches.dump_config
    if config is None or not config.dump_golden:
        return None
    ordinary_root = Path(
        os.getenv("NPU_DUMP_PATH") or Path(switches.root_path) / "dump"
    ).resolve()
    output = ordinary_root.with_name(
        ordinary_root.name + "_high"
    ) / case_directory_name(compare_context.testcase_name)
    formatter = get_formatter(config.file_format)

    def dump(references):
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as staging:
            for index, value in enumerate(references):
                if value is None:
                    continue
                dtype = dtype_to_name(value.dtype)
                shape = encode_shape(tuple(value.shape))
                name = f"golden_high_{index}_{dtype}_shape_{shape}"
                formatter.dump(value, staging, name, dtype=dtype)
            for saved in Path(staging).iterdir():
                saved.replace(output / saved.name)

    return dump
