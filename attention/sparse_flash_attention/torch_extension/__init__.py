# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

__all__ = ["sparse_flash_attention"]

from . import sparse_flash_attention as _impl
from . import graph_convert_sparse_flash_attention

sparse_flash_attention = _impl.sparse_flash_attention
sparse_flash_attention_op_builder = _impl.sparse_flash_attention_op_builder


def __getattr__(name):
    if name == "dsl":
        from .op_dsl import sparse_flash_attention as dsl_module

        return dsl_module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
