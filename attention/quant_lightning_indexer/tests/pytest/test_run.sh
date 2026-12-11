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

set -euo pipefail

# ====================== 配置区======================
# 需要读取的用例excel表格路径，如下：
PATH1="./excel/*"
# 用例pt的文件存放路径，如下：
PATH2="./pt_path"

# 脚本路径
QLI_PT_SAVE_SCRIPT="./batch/quant_lightning_indexer_pt_save.py"
TEST_QLI_BATCH_SCRIPT="test_quant_lightning_indexer_batch.py"
REPLACE_PATH_SCRIPT="./batch/replace_path.py"
TEST_QLI_SINGLE_SCRIPT="test_quant_lightning_indexer_single.py"

# ====================== 执行区======================

# 单用例算子调测
run_single() {
    echo "===== Running a single operator test case ====="
    python3 -m pytest -rA -s $TEST_QLI_SINGLE_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
}

# 用例批量生成调试
run_batch() {
    echo "===== Generating and running batch test cases ====="

    echo -e "\n===== Step 1: Run quant_lightning_indexer_pt_save.py ====="
    python3 $QLI_PT_SAVE_SCRIPT $PATH1 $PATH2
    if [ $? -ne 0 ]; then
        echo "quant_lightning_indexer_pt_save.py failed; exiting"
        exit 1
    fi

    echo -e "\n===== Step 2: Replace the path in test_quant_lightning_indexer_batch.py ====="
    python3 $REPLACE_PATH_SCRIPT $TEST_QLI_BATCH_SCRIPT $PATH2
    if [ $? -ne 0 ]; then
        echo "Failed to replace the path; exiting"
        exit 1
    fi

    echo -e "\n===== Step 3: Run pytest ====="
    python3 -m pytest -rA -s $TEST_QLI_BATCH_SCRIPT -v -m ci
    if [ $? -ne 0 ]; then
        echo "pytest failed"
        exit 1
    fi

    cp test_quant_lightning_indexer_batch.py.bak test_quant_lightning_indexer_batch.py

    echo -e "\n=====Execution complete====="
}

# 显示帮助信息
show_help() {
    echo "用法: $0 [参数]"
    echo "参数说明："
    echo "  single    执行单算子用例调测"
    echo "  batch     执行用例批量生成调试"
    echo "  help      显示本帮助信息"
    echo "示例："
    echo "  $0 single  # 执行single模式"
    echo "  $0 batch   # 执行batch模式"
}

# ====================== 主逻辑 ======================
# 检查传入的参数数量
if [ $# -ne 1 ]; then
    echo "Error: Specify exactly one argument (single, batch, or help)"
    show_help
    exit 1
fi

# 根据参数执行对应函数
case "$1" in
    single)
        run_single
        ;;
    batch)
        run_batch
        ;;
    help)
        show_help
        ;;
    *)
        echo "Error: Unknown argument '$1'. Supported arguments: single, batch, help"
        show_help
        exit 1
        ;;
esac
