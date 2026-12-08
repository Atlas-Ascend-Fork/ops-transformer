# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP prefetch_weight 算子（权重预取阶段）。

实现模块 ``moonep_prefetch_weight`` 与 ``prefetch_weight_urma`` 以平铺
模块名引用共享基础设施（``moonep_context`` / ``moonep_comm`` /
``moonep_layout``，位于 ``mc2/moonep/op_dsl``），故本目录须与
``op_dsl`` 一同置于 ``sys.path``（构建期由算子 ``CMakeLists.txt``、
导入期由 ``moonep/torch_extension/__init__.py`` 注入）。本 ``__init__``
仅作包标记，不触发加载。
"""
