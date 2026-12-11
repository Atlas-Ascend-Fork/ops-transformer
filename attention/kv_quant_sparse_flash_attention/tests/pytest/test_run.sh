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

# 脚本路径
PT_SAVE_SCRIPT="./batch/test_kv_quant_sparse_flash_attention_pt_save.py"
GEN_EXCEL_SCRIPT="./batch/gen_excel_from_paramset.py"
TEST_BATCH_SCRIPT="test_kv_quant_sparse_flash_attention_batch.py"
TEST_SINGLE_SCRIPT="test_kv_quant_sparse_flash_attention_single.py"
PT_SAVE_PATH="./pt_files/"

mkdir -p $PT_SAVE_PATH

# ====================== 执行区======================

# 单用例算子调测
run_single() {
    local paramset_file="$1"
    echo "===== Running a single operator test case ====="
    if [ -n "$paramset_file" ]; then
        export PARAMSET_FILE="$paramset_file"
        echo "Using paramset file: $paramset_file"
    fi
    python3 -m pytest -rA -s "$TEST_SINGLE_SCRIPT" -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
}

# 从 Excel 批量生成 pt 文件
run_batch_save() {
    local excel_path="$1"
    local excel_sheet="$2"
    local pt_path="$3"
    echo "===== Generating .pt files in batch ====="
    if [ -n "$excel_path" ]; then
        export EXCEL_PATH="$excel_path"
        echo "Using Excel file: $excel_path"
    fi
    if [ -n "$excel_sheet" ]; then
        export EXCEL_SHEET="$excel_sheet"
        echo "Using sheet: $excel_sheet"
    fi
    if [ -n "$pt_path" ]; then
        echo ".pt file output directory: $pt_path"
        mkdir -p "$pt_path"
        sed -i "s|PT_SAVE_PATH = .*|PT_SAVE_PATH = \"$pt_path/\"|" "$PT_SAVE_SCRIPT"
    fi
    python3 -m pytest -rA -s "$PT_SAVE_SCRIPT" -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
    if [ $? -ne 0 ]; then
        echo "Failed to generate .pt files"
        exit 1
    fi
    echo "===== Finished generating .pt files ====="
}

# 从 paramset 生成 Excel 文件
run_gen_excel_from_paramset() {
    local paramset_file="$1"
    local excel_output="$2"
    local excel_sheet="$3"
    echo "===== Generate an Excel file from a paramset ====="
    if [ -n "$paramset_file" ]; then
        export PARAMSET_FILE="$paramset_file"
        echo "Using paramset file: $paramset_file"
    fi
    if [ -n "$excel_output" ]; then
        export EXCEL_OUTPUT_PATH="$excel_output"
        echo "Excel output file: $excel_output"
    fi
    if [ -n "$excel_sheet" ]; then
        export EXCEL_SHEET="$excel_sheet"
        echo "Sheet name: $excel_sheet"
    fi
    python3 "$GEN_EXCEL_SCRIPT"
    if [ $? -ne 0 ]; then
        echo "Failed to generate the Excel file"
        exit 1
    fi
    echo "===== Finished generating the Excel file ====="
}

# 从 pt 文件批量执行 NPU 测试
run_batch_exec() {
    local pt_files_path="$1"
    echo "===== Run NPU tests from saved .pt files ====="
    if [ -n "$pt_files_path" ]; then
        export PT_FILES_PATH="$pt_files_path"
        echo "Using .pt file path: $pt_files_path"
    fi
    python3 -m pytest -rA -s "$TEST_BATCH_SCRIPT" -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
    if [ $? -ne 0 ]; then
        echo "Batch execution failed"
        exit 1
    fi
    echo "===== Batch execution complete ====="
}

show_help() {
    echo "Usage: $0 <mode> [-E excel_path] [-S sheet] [-P path]"
    echo ""
    echo "Modes:"
    echo "  single        Run a single test case with CPU reference, NPU execution, and accuracy comparison"
    echo "                Option: -P paramset_file (paramset file name, default: kv_quant_sparse_flash_attention_paramset)"
    echo ""
    echo "  batch_save    Generate .pt files from Excel"
    echo "                Option: -E excel_path (Excel file path, default: ./excel/example.xlsx)"
    echo "                      -S sheet (Excel sheet name, default: Sheet1)"
    echo "                      -P pt_path (.pt file output directory, default: ./pt_files/)"
    echo ""
    echo "  gen_excel_from_paramset  Generate an Excel file from a paramset"
    echo "                Option: -P paramset_file (paramset file name, default: kv_quant_sparse_flash_attention_paramset)"
    echo "                      -E excel_output (output Excel file path, default: ./excel/example.xlsx)"
    echo "                      -S sheet (Excel sheet name, default: Sheet1)"
    echo ""
    echo "  batch_exec    Run NPU tests from saved .pt files"
    echo "                Option: -P pt_files_path (directory or single .pt file, default: ./pt_files/)"
    echo ""
    echo "  help          Show this help"
    echo ""
    echo "Notes:"
    echo "  1. Omitted -E, -S, and -P options use their defaults"
    echo "  2. Options can be given in any order, for example: batch_save -S Sheet1 -E ./test.xlsx"
    echo ""
    echo "Examples:"
    echo "  $0 single"
    echo "  $0 single -P my_paramset"
    echo "  $0 batch_save"
    echo "  $0 batch_save -E ./test.xlsx"
    echo "  $0 batch_save -E ./test.xlsx -S Sheet1"
    echo "  $0 batch_save -E ./test.xlsx -S Sheet1 -P ./output_pt/"
    echo "  $0 batch_save -S Sheet1 -E ./test.xlsx                # Options can be given in any order"
    echo "  $0 gen_excel_from_paramset"
    echo "  $0 gen_excel_from_paramset -P my_paramset"
    echo "  $0 gen_excel_from_paramset -P my_paramset -E ./output/example.xlsx"
    echo "  $0 gen_excel_from_paramset -P my_paramset -E ./output/example.xlsx -S decode"
    echo "  $0 batch_exec"
    echo "  $0 batch_exec -P ./pt_files/test.pt"
    echo "  $0 batch_exec -P ./custom_pt_dir/"
}

parse_options() {
    local excel_path=""
    local excel_sheet=""
    local pt_path=""
    local paramset_file=""

    while [[ $# -gt 0 ]]; do
        case "$1" in
            -E)
                excel_path="$2"
                shift 2
                ;;
            -S)
                excel_sheet="$2"
                shift 2
                ;;
            -P)
                pt_path="$2"
                paramset_file="$2"
                shift 2
                ;;
            *)
                shift
                ;;
        esac
    done

    EXCEL_PATH="$excel_path"
    EXCEL_SHEET="$excel_sheet"
    PT_PATH="$pt_path"
    PARAMSET_FILE="$paramset_file"
}

if [ $# -lt 1 ]; then
    show_help
    exit 1
fi

mode="$1"
shift

EXCEL_PATH=""
EXCEL_SHEET=""
PT_PATH=""
PARAMSET_FILE=""

parse_options "$@"

case "$mode" in
    single)
        run_single "$PT_PATH"
        ;;
    batch_save)
        run_batch_save "$EXCEL_PATH" "$EXCEL_SHEET" "$PT_PATH"
        ;;
    gen_excel_from_paramset)
        run_gen_excel_from_paramset "$PARAMSET_FILE" "$EXCEL_PATH" "$EXCEL_SHEET"
        ;;
    batch_exec)
        run_batch_exec "$PT_PATH"
        ;;
    help)
        show_help
        ;;
    *)
        show_help
        exit 1
        ;;
esac
