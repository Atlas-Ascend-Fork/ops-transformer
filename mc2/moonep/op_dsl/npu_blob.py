# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""从对称 workspace 的设备地址构造非拥有型 NPU 张量视图。

使用 torch_npu 的 ``at_npu::native::from_blob`` 创建 NPUStorageImpl。
调用方必须保证地址有效，且 workspace 生命周期覆盖视图的全部使用期。

内嵌 C++ 源码在运行时写入 ``~/.cache/moonep_npu_blob`` 并编译，无需外部 .cpp 文件。
"""

import os

_CPP_SOURCE = r"""
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>

// at_npu::native::from_blob 构造 NPUStorageImpl（含 NPUStorageDesc）；
// 通用 at::from_blob 的 StorageImpl 不能用于 NPU 算子。
#include <torch_npu/csrc/aten/common/from_blob.h>

torch::Tensor npu_from_blob(int64_t addr, std::vector<int64_t> sizes, std::string dtype)
{
    at::TensorOptions options;
    if (dtype == "bf16") {
        options = at::TensorOptions().dtype(at::kBFloat16);
    } else if (dtype == "fp16") {
        options = at::TensorOptions().dtype(at::kHalf);
    } else if (dtype == "fp32") {
        options = at::TensorOptions().dtype(at::kFloat);
    } else if (dtype == "uint8") {
        options = at::TensorOptions().dtype(at::kByte);
    } else if (dtype == "e4m3fn") {
        options = at::TensorOptions().dtype(at::kFloat8_e4m3fn);
    } else if (dtype == "e5m2") {
        options = at::TensorOptions().dtype(at::kFloat8_e5m2);
    } else if (dtype == "e8m0fnu") {
        options = at::TensorOptions().dtype(at::kFloat8_e8m0fnu);
    } else if (dtype == "int32") {
        options = at::TensorOptions().dtype(at::kInt);
    } else {
        TORCH_CHECK(false, "npu_from_blob: unsupported dtype ", dtype);
    }
    options = options.device(c10::DeviceType::PrivateUse1);
    // 非拥有视图：不传 deleter；调用方须保证对称 workspace 的生命周期。
    return at_npu::native::from_blob(
        reinterpret_cast<void*>(addr), at::IntArrayRef(sizes), options);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("npu_from_blob", &npu_from_blob, "NPU tensor view over an existing device address (non-owning)");
}
"""

_EXT = None


def _get_ext():
    """按需编译并缓存内嵌 C++ 扩展，返回其模块对象。"""
    global _EXT
    if _EXT is None:
        import torch_npu  # noqa: F401  # 注册 PrivateUse1 后端并加载 torch_npu
        from torch.utils.cpp_extension import load

        npu_root = os.path.dirname(torch_npu.__file__)
        npu_lib = os.path.join(npu_root, "lib")
        src_dir = os.path.join(os.path.expanduser("~"), ".cache", "moonep_npu_blob")
        os.makedirs(src_dir, exist_ok=True)
        src_path = os.path.join(src_dir, "npu_blob.cpp")
        if not os.path.exists(src_path) or open(src_path).read() != _CPP_SOURCE:
            with open(src_path, "w") as f:
                f.write(_CPP_SOURCE)
        _EXT = load(
            name="moonep_npu_blob",
            sources=[src_path],
            extra_include_paths=[os.path.join(npu_root, "include")],
            # 显式链接 libtorch_npu.so 并写入 rpath，供运行时加载。
            extra_ldflags=[f"-L{npu_lib}", "-ltorch_npu", f"-Wl,-rpath,{npu_lib}"],
            extra_cflags=["-O3", "-w"],
            verbose=False,
        )
    return _EXT


def npu_from_blob(addr, sizes, dtype):
    """返回 addr 对应的非拥有型 NPU 张量视图；sizes 为形状，dtype 为数据类型名称。"""
    return _get_ext().npu_from_blob(int(addr), list(sizes), str(dtype))
