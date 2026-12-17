#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cd "$(dirname "$0")" || exit 1

# ====================== 配置区======================
# 确保 环境(torch_npu 26.2.0-beta.1, 支持 deterministic level=3)生效
# 需要读取的用例excel表格路径，如下：
PATH1="./excel/*"
# 用例pt的文件存放路径，可通过 COMPRESSOR_PT_PATH 覆盖，如下：
COMPRESSOR_PT_PATH_SET="${COMPRESSOR_PT_PATH:+1}"
PATH2="${COMPRESSOR_PT_PATH:-./pt_path}"

# 脚本路径
Compressor_PT_SAVE_SCRIPT="./batch/compressor_pt_save.py"
TEST_Compressor_BATCH_SCRIPT="test_compressor_batch.py"
TEST_Compressor_SINGLE_SCRIPT="test_compressor_single.py"
TEST_Compressor_BITLEVEL_SCRIPT="test_compressor_bitlevel.py"

# ====================== 执行区======================

# 单用例算子调测
run_single() {
    echo "===== Running a single operator test ====="
    python3 -m pytest -rA -s $TEST_Compressor_SINGLE_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
    return $?
}

# 位级一致性调测(跨模板/动态D分块悬崖/位置一致性)
run_bitlevel() {
    echo "===== Running bitwise consistency tests ====="
    python3 -m pytest -rA -s $TEST_Compressor_BITLEVEL_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
    return $?
}


# 用例批量生成调试
run_batch() {
    echo "===== Generating and running test cases in batch mode ====="

    # 选取单个 Excel 文件，保证 pt 生成和 pytest 使用同一份用例表
    shopt -s nullglob
    EXCEL_FILES=( $PATH1 )
    shopt -u nullglob
    if [ ${#EXCEL_FILES[@]} -eq 0 ]; then
        echo "Warning: No Excel file found (${PATH1}). Skipping .pt generation and using existing .pt files."
        unset TEST_CASE_EXCEL
    else
        EXCEL_FILE="${EXCEL_FILES[0]}"
        if [ ${#EXCEL_FILES[@]} -gt 1 ]; then
            echo "Warning: Multiple Excel files found. Using the first one: ${EXCEL_FILE}"
        fi
        export TEST_CASE_EXCEL="$EXCEL_FILE"

        echo -e "\n===== Step 1: Run compressor_pt_save.py ====="
        if ! python3 "$Compressor_PT_SAVE_SCRIPT" "$EXCEL_FILE" "$PATH2"; then
            echo "Error: compressor_pt_save.py failed"
            return 1
        fi
    fi

    echo -e "\n===== Step 2: Set test data path COMPRESSOR_PT_PATH=${PATH2} ====="
    export COMPRESSOR_PT_PATH="$PATH2"
    # 指定数据目录时默认把结果写到该目录，避免并发轮次共用 result.xlsx
    if [ -z "${COMPRESSOR_RESULT_PATH:-}" ] && [ -n "${COMPRESSOR_PT_PATH_SET}" ]; then
        export COMPRESSOR_RESULT_PATH="${PATH2}/result.xlsx"
    fi
    echo "Result file COMPRESSOR_RESULT_PATH=${COMPRESSOR_RESULT_PATH:-result.xlsx}"

    echo -e "\n===== Step 3: Run pytest (Excel: ${TEST_CASE_EXCEL:-not specified}) ====="
    python3 -m pytest -rA -s "$TEST_Compressor_BATCH_SCRIPT" -v -m ci
    pytest_rc=$?

    if [ ${pytest_rc} -ne 0 ]; then
        echo "pytest failed with exit code: ${pytest_rc}"
        return ${pytest_rc}
    fi

    echo -e "\n===== Run complete ====="
    return 0
}

# 显示帮助信息
show_help() {
    echo "Usage: $0 [mode]"
    echo "Modes:"
    echo "  single    Run a single operator test"
    echo "  bitlevel  Check bitwise consistency across templates, D tiling boundaries and batch positions"
    echo "  batch     Generate and run test cases in batch mode"
    echo "  help      Show this help message"
    echo "Examples:"
    echo "  $0 single    # Run a single test"
    echo "  $0 bitlevel  # Run bitwise consistency tests"
    echo "  $0 batch     # Run batch tests"
}

# ====================== 主逻辑 ======================
# 检查传入的参数数量
if [ $# -ne 1 ]; then
    echo "Error: Specify exactly one mode (single/bitlevel/batch/help)."
    show_help
    exit 1
fi

# 根据参数执行相应函数
case "$1" in
    single)
        run_single
        rc=$?
        ;;
    bitlevel)
        run_bitlevel
        rc=$?
        ;;
    batch)
        run_batch
        rc=$?
        ;;
    help)
        show_help
        rc=0
        ;;
    *)
        echo "Error: Unknown mode '$1'. Expected single/bitlevel/batch/help."
        show_help
        exit 1
        ;;
esac

exit $rc
