#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
PoolKeyIndexer V2 Tensor 变体 ATK PyAclnn 适配器。

接口: aclnnPoolKeyIndexerV2TensorGetWorkspaceSize —— 在 V2 全量原型(V1 +
sparseIndicesMode 属性)基础上, poolTailK / actualSeqQ / actualSeqK 由
aclIntArray*(Host 侧 int64 值)改为 aclTensor*(计算设备上的 int64 连续 tensor,
无 D2H, 支持图捕获)。

用例、标杆与比较器完整复用同目录 ``../aclnnPoolKeyIndexer/executor_aclnnPoolKeyIndexer.py``
(其中已注册 V1/V2 适配器、标杆执行器与 ``pki_double_benchmark`` 精度标准);
本文件仅新增 V2 Tensor 变体适配器。

运行方式(与 V2 套件一致, 节点需含 pyaclnn accuracy 与 npu accuracy 标杆):
  atk task -n <node.yaml> -c atk_aclnnPoolKeyIndexerV2Tensor.json \
      -p executor_aclnnPoolKeyIndexerV2Tensor.py -s 0 -e 65 -mt 1
"""

import importlib.util
import sys
from pathlib import Path

import torch

from atk.tasks.api_execute import register
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

_BASE_EXECUTOR = (
    Path(__file__).resolve().parent.parent
    / "aclnnPoolKeyIndexer"
    / "executor_aclnnPoolKeyIndexer.py"
)
_BASE_MODULE = "_pki_aclnn_base_executor"

if _BASE_MODULE in sys.modules:
    _pki = sys.modules[_BASE_MODULE]
else:
    _spec = importlib.util.spec_from_file_location(_BASE_MODULE, _BASE_EXECUTOR)
    _pki = importlib.util.module_from_spec(_spec)
    sys.modules[_BASE_MODULE] = _pki
    _spec.loader.exec_module(_pki)


def _install_run_alias(tensor_name, shared_name):
    """为 V2 Tensor 变体注册第二段执行函数别名。

    aclnnPoolKeyIndexerV2TensorGetWorkspaceSize 与 V2 共用第二段
    aclnnPoolKeyIndexerV2(见 op_host/op_api/aclnn_pool_key_indexer_v2.cpp),
    但 ATK 默认以 ``aclnn_name`` 同时推导两段函数名, 会去找不存在的
    aclnnPoolKeyIndexerV2Tensor。此处仅在本 ST 进程内补别名。
    """
    import atk.tasks.backends.pyaclnn_backend as _pb

    alias_map = getattr(_pb, "_pki_tensor_run_aliases", None)
    if alias_map is None:
        alias_map = {}
        _pb._pki_tensor_run_aliases = alias_map
        original_manager = _pb.AclnnManager

        class _AliasAclnnManager(original_manager):
            def __getattr__(self, name):
                return original_manager.__getattr__(self, alias_map.get(name, name))

            def bind_function(self, func_name, arg_types, return_type):
                mapped = alias_map.get(func_name, func_name)
                return original_manager.bind_function(
                    self, mapped, arg_types, return_type
                )

        _pb.AclnnManager = _AliasAclnnManager
    alias_map[tensor_name] = shared_name


_install_run_alias("aclnnPoolKeyIndexerV2Tensor", "aclnnPoolKeyIndexerV2")


def _to_device(tensor, device_id, dev):
    if tensor is None or not hasattr(tensor, "to"):
        return tensor
    if tensor.device.type == "npu" and tensor.device.index == device_id:
        return tensor
    return tensor.to(dev)


def _tensor_or_null(api, tensor, device_id, dev):
    """int64 值输入 -> 计算设备上的连续 aclTensor*(None -> 空指针)。"""
    if tensor is None:
        return TensorPtr()
    tensor = _to_device(tensor, device_id, dev).to(torch.int64).contiguous()
    result = api.backend.convert_input_data(tensor, name="tensor")
    if isinstance(result, list):
        result = result[0]
    return result


def _replace_value_inputs(api, input_args, input_data):
    """将 V2 适配器构造的 poolTailK/actualSeqQ/actualSeqK(aclIntArray*)
    原位替换为 Tensor 接口要求的 device int64 aclTensor*。"""
    prep = _pki.prepare_pki_inputs(input_data, build_non_contig=False)
    device_id = getattr(api, "_saved_device_id", 0)
    dev = f"npu:{device_id}"
    input_args[3] = _tensor_or_null(api, prep["pool_tail_k"], device_id, dev)
    input_args[4] = _tensor_or_null(api, prep["actual_seq_q"], device_id, dev)
    input_args[5] = _tensor_or_null(api, prep["actual_seq_k"], device_id, dev)


SIGNATURE = (
    "aclnnStatus aclnnPoolKeyIndexerV2TensorGetWorkspaceSize("
    "const aclTensor* query, "
    "const aclTensor* poolKey, "
    "const aclTensor* weights, "
    "const aclTensor* poolTailK, "
    "const aclTensor* actualSeqLengthsQueryOptional, "
    "const aclTensor* actualSeqLengthsKeyOptional, "
    "const aclTensor* blockTableOptional, "
    "const aclTensor* qDescaleOptional, "
    "const aclTensor* kDescaleOptional, "
    "int64_t topk, "
    "int64_t poolSize, "
    "char* layoutQueryOptional, "
    "char* layoutKeyOptional, "
    "int64_t maskMode, "
    "int64_t quantMode, "
    "bool returnValue, "
    "int64_t keyStride0, "
    "int64_t kDescaleStride0, "
    "int64_t sparseIndicesMode, "
    "const aclTensor* sparseIndicesOut, "
    "const aclTensor* sparseValuesOut, "
    "uint64_t* workspaceSize, "
    "aclOpExecutor** executor)"
)


@register("aclnn_pool_key_indexer_v2_tensor")
class PKIAclnnApiV2Tensor(_pki.PKIAclnnApiV2):
    """aclnnPoolKeyIndexerV2Tensor(V2 + Tensor 值输入变体) PyAclnn 适配器。"""

    @classmethod
    def get_cpp_func_signature_type(cls):
        return SIGNATURE

    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        _replace_value_inputs(self, input_args, input_data)
        return input_args, output_packages
