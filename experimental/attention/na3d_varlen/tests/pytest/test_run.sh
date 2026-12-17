#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#
# 用法：
#   bash test_run.sh single              # 只跑 ci 档（小规模）
#   NA3D_VARLEN_FULL=1 bash test_run.sh single   # 跑全部生产规模用例
#
# 前置：已安装自定义算子包，且导出
#   export NA3D_VARLEN_OPAPI=<install>/vendors/custom_transformer/op_api/lib/libcust_opapi.so
set -e

[ "$1" == "single" ] || { echo "Usage: $0 single"; exit 1; }
shift || true

python3 -m pytest -rA -s test_na3d_varlen_single.py -v -m ci
