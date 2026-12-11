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

# Keep the switch available to pytest subprocesses and isolated batch workers.
super_kernel_args=()
for super_kernel_arg in "$@"; do
    if [[ "$super_kernel_arg" == "--super-kernel" ]]; then
        export SMLA_SUPER_KERNEL=1
    else
        super_kernel_args+=("$super_kernel_arg")
    fi
done
set -- "${super_kernel_args[@]}"

# 显示帮助信息
show_help() {
    cat << EOF
Usage: $0 {single|save|load|load_graph} [options]

Script options:
  single         Run a single test case
    -R           Result file path
    Example 1: bash $0 single
    Example 2: bash $0 single -R "./result/smla_result.xlsx"

  save           Generate .pt files from test cases in an Excel workbook
    -E           Excel file path
    -S           Sheet name
    -P           .pt file output directory
    Example 1: bash $0 save
    Example 2: bash $0 save -E "./excel/example.xlsx" -S "Sheet1" -P "./data"

  load           Run saved .pt test cases in batch
    -P           .pt file input directory
    -R           Result file path
    -E           Excel file path (run only cases listed in the workbook)
    -S           Sheet name (used with -E)
    Example 1: bash $0 load
    Example 2: bash $0 load -P "./data" -R "./result/smla_result.xlsx"
    Example 3: bash $0 load -P "./data" -E "./excel/example.xlsx" -S "CSA"

  load_graph     Run saved .pt test cases in ACL graph mode
    -P           .pt file input directory
    -R           Result file path
    -E           Excel file path (run only cases listed in the workbook)
    -S           Sheet name (used with -E)
    Example 1: bash $0 load_graph
    Example 2: bash $0 load_graph -P "./data" -R "./result/smla_result.xlsx"
    Example 3: bash $0 load_graph -P "./data" -E "./excel/example.xlsx" -S "CSA"

Common options:
  --super-kernel  Enable ACLGraph SuperKernel with full-core debug
  --batch-consistency <auto|on|off>
               Batch consistency policy (default: auto, enables checks when configured in the paramset or .pt file)
  -h, --help   Show this help
EOF
}

BATCH_CONSISTENCY_POLICY="auto"

set_batch_consistency_policy() {
    if [[ "$1" != "auto" && "$1" != "on" && "$1" != "off" ]]; then
        echo "Error: --batch-consistency must be auto, on, or off"
        exit 1
    fi
    BATCH_CONSISTENCY_POLICY="$1"
}

# 检查参数数量
if [ $# -lt 1 ]; then
    echo "Error: At least one argument is required"
    show_help
    exit 1
fi

# 获取脚本类型
SCRIPT_TYPE=$1
shift  # 移除第一个参数，剩下的都是选项

# 处理 help 请求
if [[ "$SCRIPT_TYPE" == "-h" ]] || [[ "$SCRIPT_TYPE" == "--help" ]]; then
    show_help
    exit 0
fi

# 运行 单跑 脚本的函数
run_script_single() {
    echo "Preparing to run a single test case..."

    # 解析 test_sparse_flash_mla_single.py 的参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -R)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -R requires a value"
                    exit 1
                fi
                R_VALUE="$2"
                shift 2
                ;;
            --batch-consistency)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: --batch-consistency requires a value"
                    exit 1
                fi
                set_batch_consistency_policy "$2"
                shift 2
                ;;
            *)
                echo "Error: Unknown argument '$1'"
                echo "test_sparse_flash_mla_single.py supports these options: -R"
                exit 1
                ;;
        esac
    done

    # 打印参数信息
    echo "==============================="
    echo "Configuration:"

    if [ -n "$R_VALUE" ]; then
        echo "  Result file: $R_VALUE"
        export RESULT_SAVE_PATH="$R_VALUE"
    else
        echo "  Result file: ./result/smla_result.xlsx"
    fi

    echo "==============================="

    # 运行 Python 脚本
    export SMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    if [ "$VERBOSE" = true ]; then
        echo "Running test_sparse_flash_mla_single.py..."
    fi

    # 检查脚本是否存在
    if [ ! -f "test_sparse_flash_mla_single.py" ]; then
        echo "Error: Could not find test_sparse_flash_mla_single.py"
        exit 1
    fi
    # 运行脚本，传递环境变量
    python3 -m pytest -rA -s test_sparse_flash_mla_single.py  -v -m ci
}

# 运行 批跑生成pt文件 脚本的函数
run_script_save() {
    echo "Preparing to run sparse_flash_mla_pt_save.py..."

    # 解析 sparse_flash_mla_pt_save.py 的参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -E)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -E requires a value"
                    exit 1
                fi
                E_VALUE="$2"
                shift 2
                ;;
            -S)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -S requires a value"
                    exit 1
                fi
                S_VALUE="$2"
                shift 2
                ;;
            -P)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -P requires a value"
                    exit 1
                fi
                P_VALUE="$2"
                shift 2
                ;;
            --batch-consistency)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: --batch-consistency requires a value"
                    exit 1
                fi
                set_batch_consistency_policy "$2"
                shift 2
                ;;
            *)
                echo "Error: Unknown argument '$1'"
                echo "sparse_flash_mla_pt_save.py supports these options: -E, -S, -P"
                exit 1
                ;;
        esac
    done

    # 打印参数信息
    echo "==============================="
    echo "Script: sparse_flash_mla_pt_save.py"
    echo "Configuration:"

    if [ -n "$E_VALUE" ]; then
        echo "  Excel input file: $E_VALUE"
        export SMLA_EXCEL_PATH="$E_VALUE"
    else
        echo "  Default Excel input file: excel/example.xlsx"
    fi

    if [ -n "$S_VALUE" ]; then
        echo "  Using sheet: $S_VALUE"
        export SMLA_EXCEL_SHEET="$S_VALUE"
    else
        echo "  Default sheet: Sheet1"
    fi

    if [ -n "$P_VALUE" ]; then
        echo "  .pt output directory: $P_VALUE"
        export SMLA_PT_SAVE_PATH="$P_VALUE"
    else
        echo "  Default .pt output directory: ./data"
    fi

    echo "==============================="
    # 检查脚本是否存在
    if [ ! -f "batch/sparse_flash_mla_pt_save.py" ]; then
        echo "Error: Could not find sparse_flash_mla_pt_save.py"
        exit 1
    fi

    # 运行脚本，传递环境变量
    export SMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s batch/sparse_flash_mla_pt_save.py  -v -m ci
}

# 运行 批跑执行pt文件 脚本的函数
run_script_load() {
    echo "Preparing to run test_sparse_flash_mla_batch.py..."

    # 解析 test_sparse_flash_mla_batch.py 的参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -P)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -P requires a value"
                    exit 1
                fi
                P_VALUE="$2"
                shift 2
                ;;
            -R)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -R requires a value"
                    exit 1
                fi
                R_VALUE="$2"
                shift 2
                ;;
            -E)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -E requires a value"
                    exit 1
                fi
                E_VALUE="$2"
                shift 2
                ;;
            -S)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -S requires a value"
                    exit 1
                fi
                S_VALUE="$2"
                shift 2
                ;;
            --batch-consistency)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: --batch-consistency requires a value"
                    exit 1
                fi
                set_batch_consistency_policy "$2"
                shift 2
                ;;
            *)
                echo "Error: Unknown argument '$1'"
                echo "test_sparse_flash_mla_batch.py supports these options: -P, -R, -E, -S"
                exit 1
                ;;
        esac
    done

    # 打印参数信息
    echo "==============================="
    export SMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    echo "Script: test_sparse_flash_mla_batch.py"
    echo "Configuration:"

    if [ -n "$P_VALUE" ]; then
        echo "  .pt input directory: $P_VALUE"
        export SMLA_PT_LOAD_PATH="$P_VALUE"
    else
        echo "  Default .pt input directory: ./data"
    fi

    if [ -n "$R_VALUE" ]; then
        echo "  Result file: $R_VALUE"
        export SMLA_RESULT_SAVE_PATH="$R_VALUE"
    else
        echo "  Result file: ./result/smla_result.xlsx"
    fi

    if [ -n "$E_VALUE" ]; then
        echo "  Excel file path: $E_VALUE"
        export SMLA_EXCEL_PATH="$E_VALUE"
        export SMLA_BATCH_TEST_MODE=1
        if [ -n "$S_VALUE" ]; then
            echo "  Using sheet: $S_VALUE"
            export SMLA_EXCEL_SHEET="$S_VALUE"
        fi
    else
        echo "  No Excel file specified. Running all .pt files in the directory"
    fi

    echo "==============================="

    # 检查脚本是否存在
    if [ ! -f "test_sparse_flash_mla_batch.py" ]; then
        echo "Error: Could not find test_sparse_flash_mla_batch.py"
        exit 1
    fi

    # 获取用例目录
    LOAD_DIR="${SMLA_PT_LOAD_PATH:-./data}"
    if [ ! -d "$LOAD_DIR" ]; then
        echo "Error: Test case directory does not exist: $LOAD_DIR"
        exit 1
    fi

    if [ "${SMLA_BATCH_TEST_MODE}" = "1" ] && [ -n "$E_VALUE" ]; then
        SHEET_NAME="${S_VALUE:-CSA}"
        echo "Filtering cases by spreadsheet: Excel=$E_VALUE, Sheet=$SHEET_NAME"
        TARGET_NAMES=$(python3 -c "
import pandas as pd
df = pd.read_excel('$E_VALUE', sheet_name='$SHEET_NAME')
names = [str(n) for n in df['testcase_name'].dropna().tolist() if str(n) != 'None']
print('\n'.join(names))
")
        if [ -z "$TARGET_NAMES" ]; then
            echo "Error: No valid testcase_name found in the spreadsheet"
            exit 1
        fi
        CASE_FILES=()
        while IFS= read -r target_name; do
            while IFS= read -r matched_file; do
                if [ -n "$matched_file" ] && [[ ! " ${CASE_FILES[*]} " =~ " ${matched_file} " ]]; then
                    CASE_FILES+=("$matched_file")
                fi
            done < <(find "$LOAD_DIR" -maxdepth 1 -name "*.pt" | grep "$target_name" | sort)
        done <<< "$TARGET_NAMES"
        echo "Filtered by spreadsheet. Found ${#CASE_FILES[@]} matching .pt files"
    else
        mapfile -t CASE_FILES < <(find "$LOAD_DIR" -maxdepth 1 -name "*.pt" | sort)
    fi

    TOTAL=${#CASE_FILES[@]}
    if [ "$TOTAL" -eq 0 ]; then
        echo "Error: No matching .pt test cases found in $LOAD_DIR"
        exit 1
    fi

    echo "Found $TOTAL test cases to run in $LOAD_DIR"
    echo "Starting batch execution with a separate pytest process for each case..."

    PASS=0
    FAIL=0
    FAIL_LIST=()
    SUMMARY_LOG="batch_summary.log"
    FAIL_LOG="batch_fail_list.log"
    : > "$SUMMARY_LOG"
    : > "$FAIL_LOG"

    i=0
    for case_file in "${CASE_FILES[@]}"; do
        i=$((i+1))
        case_name=$(basename "$case_file")
        echo -e "\n===== [$i/$TOTAL] Running test case: $case_name =====" | tee -a "$SUMMARY_LOG"

        QSAS_TESTCASE_PATH="$case_file" python3 -m pytest -rA -s test_sparse_flash_mla_batch.py -v -m ci 2>&1 | tee -a "$SUMMARY_LOG"
        status=${PIPESTATUS[0]}

        if [ "$status" -eq 0 ]; then
            PASS=$((PASS+1))
            echo "[PASS] $case_name" | tee -a "$SUMMARY_LOG"
        else
            FAIL=$((FAIL+1))
            FAIL_LIST+=("$case_name")
            echo "[FAIL] $case_name" | tee -a "$SUMMARY_LOG"
            echo "$case_name" >> "$FAIL_LOG"
        fi
    done

    echo -e "\n========== Batch execution summary ==========" | tee -a "$SUMMARY_LOG"
    echo "Total: $TOTAL  Passed: $PASS  Failed: $FAIL" | tee -a "$SUMMARY_LOG"
    if [ "$FAIL" -gt 0 ]; then
        echo "Failed test cases:" | tee -a "$SUMMARY_LOG"
        for f in "${FAIL_LIST[@]}"; do
            echo "  - $f" | tee -a "$SUMMARY_LOG"
        done
    fi
    echo "Detailed log:  $SUMMARY_LOG"
    echo "Failed case list:  $FAIL_LOG"
    echo "Results spreadsheet:  ${SMLA_RESULT_SAVE_PATH:-./result/smla_result.xlsx}"
    return "$((FAIL > 0))"
}

# 运行 批跑执行pt文件(Graph模式) 脚本的函数
run_script_load_graph() {
    echo "Preparing to run test_sparse_flash_mla_batch_graph.py in graph mode..."

    # 解析 test_sparse_flash_mla_batch_graph.py 的参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            -P)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -P requires a value"
                    exit 1
                fi
                P_VALUE="$2"
                shift 2
                ;;
            -R)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -R requires a value"
                    exit 1
                fi
                R_VALUE="$2"
                shift 2
                ;;
            -E)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -E requires a value"
                    exit 1
                fi
                E_VALUE="$2"
                shift 2
                ;;
            -S)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: -S requires a value"
                    exit 1
                fi
                S_VALUE="$2"
                shift 2
                ;;
            --batch-consistency)
                if [ -z "$2" ] || [[ "$2" == -* ]]; then
                    echo "Error: --batch-consistency requires a value"
                    exit 1
                fi
                set_batch_consistency_policy "$2"
                shift 2
                ;;
            *)
                echo "Error: Unknown argument '$1'"
                echo "test_sparse_flash_mla_batch_graph.py supports these options: -P, -R, -E, -S"
                exit 1
                ;;
        esac
    done

    # 打印参数信息
    echo "==============================="
    export SMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    echo "Script: test_sparse_flash_mla_batch_graph.py (graph mode)"
    echo "Configuration:"

    if [ -n "$P_VALUE" ]; then
        echo "  .pt input directory: $P_VALUE"
        export SMLA_PT_LOAD_PATH="$P_VALUE"
    else
        echo "  Default .pt input directory: ./data"
    fi

    if [ -n "$R_VALUE" ]; then
        echo "  Result file: $R_VALUE"
        export SMLA_RESULT_SAVE_PATH="$R_VALUE"
    else
        echo "  Result file: ./result/smla_result.xlsx"
    fi

    if [ -n "$E_VALUE" ]; then
        echo "  Excel file path: $E_VALUE"
        export SMLA_EXCEL_PATH="$E_VALUE"
        export SMLA_BATCH_TEST_MODE=1
        if [ -n "$S_VALUE" ]; then
            echo "  Using sheet: $S_VALUE"
            export SMLA_EXCEL_SHEET="$S_VALUE"
        fi
    else
        echo "  No Excel file specified. Running all .pt files in the directory"
    fi

    echo "==============================="

    # 检查脚本是否存在
    if [ ! -f "test_sparse_flash_mla_batch_graph.py" ]; then
        echo "Error: Could not find test_sparse_flash_mla_batch_graph.py"
        exit 1
    fi

    # 获取用例目录
    LOAD_DIR="${SMLA_PT_LOAD_PATH:-./data}"
    if [ ! -d "$LOAD_DIR" ]; then
        echo "Error: Test case directory does not exist: $LOAD_DIR"
        exit 1
    fi

    if [ "${SMLA_BATCH_TEST_MODE}" = "1" ] && [ -n "$E_VALUE" ]; then
        SHEET_NAME="${S_VALUE:-CSA}"
        echo "Filtering cases by spreadsheet: Excel=$E_VALUE, Sheet=$SHEET_NAME"
        TARGET_NAMES=$(python3 -c "
import pandas as pd
df = pd.read_excel('$E_VALUE', sheet_name='$SHEET_NAME')
names = [str(n) for n in df['testcase_name'].dropna().tolist() if str(n) != 'None']
print('\n'.join(names))
")
        if [ -z "$TARGET_NAMES" ]; then
            echo "Error: No valid testcase_name found in the spreadsheet"
            exit 1
        fi
        CASE_FILES=()
        while IFS= read -r target_name; do
            while IFS= read -r matched_file; do
                if [ -n "$matched_file" ] && [[ ! " ${CASE_FILES[*]} " =~ " ${matched_file} " ]]; then
                    CASE_FILES+=("$matched_file")
                fi
            done < <(find "$LOAD_DIR" -maxdepth 1 -name "*.pt" | grep "$target_name" | sort)
        done <<< "$TARGET_NAMES"
        echo "Filtered by spreadsheet. Found ${#CASE_FILES[@]} matching .pt files"
    else
        mapfile -t CASE_FILES < <(find "$LOAD_DIR" -maxdepth 1 -name "*.pt" | sort)
    fi

    TOTAL=${#CASE_FILES[@]}
    if [ "$TOTAL" -eq 0 ]; then
        echo "Error: No matching .pt test cases found in $LOAD_DIR"
        exit 1
    fi

    echo "Found $TOTAL test cases to run in $LOAD_DIR"
    echo "Starting graph-mode batch execution with a separate pytest process for each case..."

    PASS=0
    FAIL=0
    FAIL_LIST=()
    SUMMARY_LOG="batch_graph_summary.log"
    FAIL_LOG="batch_graph_fail_list.log"
    : > "$SUMMARY_LOG"
    : > "$FAIL_LOG"

    i=0
    for case_file in "${CASE_FILES[@]}"; do
        i=$((i+1))
        case_name=$(basename "$case_file")
        echo -e "\n===== [$i/$TOTAL] Running test case (graph mode): $case_name =====" | tee -a "$SUMMARY_LOG"

        QSAS_TESTCASE_PATH="$case_file" python3 -m pytest -rA -s test_sparse_flash_mla_batch_graph.py -v -m graph 2>&1 | tee -a "$SUMMARY_LOG"
        status=${PIPESTATUS[0]}

        if [ "$status" -eq 0 ]; then
            PASS=$((PASS+1))
            echo "[PASS] $case_name" | tee -a "$SUMMARY_LOG"
        else
            FAIL=$((FAIL+1))
            FAIL_LIST+=("$case_name")
            echo "[FAIL] $case_name" | tee -a "$SUMMARY_LOG"
            echo "$case_name" >> "$FAIL_LOG"
        fi
    done

    echo -e "\n========== Batch execution summary (graph mode) ==========" | tee -a "$SUMMARY_LOG"
    echo "Total: $TOTAL  Passed: $PASS  Failed: $FAIL" | tee -a "$SUMMARY_LOG"
    if [ "$FAIL" -gt 0 ]; then
        echo "Failed test cases:" | tee -a "$SUMMARY_LOG"
        for f in "${FAIL_LIST[@]}"; do
            echo "  - $f" | tee -a "$SUMMARY_LOG"
        done
    fi
    echo "Detailed log:  $SUMMARY_LOG"
    echo "Failed case list:  $FAIL_LOG"
    echo "Results spreadsheet:  ${SMLA_RESULT_SAVE_PATH:-./result/smla_result.xlsx}"
    return "$((FAIL > 0))"
}

# 根据脚本类型调用相应的函数
case "$SCRIPT_TYPE" in
    single)
        run_script_single "$@" || exit $?
        ;;
    save)
        run_script_save "$@" || exit $?
        ;;
    load)
        run_script_load "$@" || exit $?
        ;;
    load_graph)
        run_script_load_graph "$@" || exit $?
        ;;
    *)
        echo "Error: Unknown script mode '$SCRIPT_TYPE'"
        echo "Available modes: single, save, load, load_graph"
        show_help
        exit 1
        ;;
esac

echo "==============================="
echo "All tasks complete"
