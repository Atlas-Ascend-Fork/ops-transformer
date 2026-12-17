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
# ====================== 配置区======================
# 需要读取的用例excel表格路径，如下：
PATH1="./excel/*"
# 用例pt的文件存放路径，如下：
PATH2="./pt_path"

# 脚本路径
Compressor_PT_SAVE_SCRIPT="./batch/quant_compressor_pt_save.py"
TEST_Compressor_BATCH_SCRIPT="test_quant_compressor_batch.py"
REPLACE_PATH_SCRIPT="./batch/replace_path.py"
TEST_Compressor_SINGLE_SCRIPT="test_quant_compressor_single.py"

# ====================== 执行区======================

# 单用例算子调测
run_single() {
    echo "===== Running a single operator test ====="
    python3 -m pytest -rA -s $TEST_Compressor_SINGLE_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
}

# 用例批量生成调试
run_batch() {
    echo "===== Generating and running test cases in batch mode ====="

    echo -e "\n===== Step 1: Run quant_compressor_pt_save.py ====="
    python3 $Compressor_PT_SAVE_SCRIPT $PATH1 $PATH2
    if [ $? -ne 0 ]; then
        echo "Warning: quant_compressor_pt_save.py failed. Continuing with existing .pt files."
    fi

    echo -e "\n===== Step 2: Update paths in test_quant_compressor_batch.py ====="
    python3 $REPLACE_PATH_SCRIPT $TEST_Compressor_BATCH_SCRIPT $PATH2
    if [ $? -ne 0 ]; then
        echo "Failed to update paths. Exiting."
        exit 1
    fi

    # 获取Excel文件路径（取第一个匹配的文件）
    shopt -s nullglob
    EXCEL_FILES=( $PATH1 )
    shopt -u nullglob
    if [ ${#EXCEL_FILES[@]} -gt 0 ]; then
        EXCEL_FILE="${EXCEL_FILES[0]}"
        export TEST_CASE_EXCEL="$EXCEL_FILE"
    else
        unset TEST_CASE_EXCEL
    fi

    echo -e "\n===== Step 3: Run pytest (Excel: $TEST_CASE_EXCEL) ====="
    python3 -m pytest -rA -s $TEST_Compressor_BATCH_SCRIPT -v -m ci
    if [ $? -ne 0 ]; then
        echo "pytest failed"
        exit 1
    fi

    cp test_quant_compressor_batch.py.bak test_quant_compressor_batch.py

    echo -e "\n===== Run complete ====="
}

# 显示帮助信息
show_help() {
    echo "Usage: $0 [mode]"
    echo "Modes:"
    echo "  single    Run a single operator test"
    echo "  batch     Generate and run test cases in batch mode"
    echo "  help      Show this help message"
    echo "Examples:"
    echo "  $0 single    # Run a single test"
    echo "  $0 batch     # Run batch tests"
}

# ====================== 主逻辑 ======================
# 检查传入的参数数量
if [ $# -ne 1 ]; then
    echo "Error: Specify exactly one mode (single/batch/help)."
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
        echo "Error: Unknown mode '$1'. Expected single/batch/help."
        show_help
        exit 1
        ;;
esac

exit 0
