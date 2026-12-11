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
        export MQSMLA_SUPER_KERNEL=1
    else
        super_kernel_args+=("$super_kernel_arg")
    fi
done
set -- "${super_kernel_args[@]}"

set -euo pipefail

MQSMLA_PT_SAVE_SCRIPT="./batch/test_mixed_quant_sparse_flash_mla_pt_save.py"
TEST_MQSMLA_PT_BATCH_SCRIPT="test_mixed_quant_sparse_flash_mla_batch.py"
TEST_MQSMLA_PT_BATCH_GRAPH_SCRIPT="test_mixed_quant_sparse_flash_mla_batch_graph.py"
TEST_MQSMLA_SINGLE_SCRIPT="test_mixed_quant_sparse_flash_mla_single.py"

PT_SAVE_DIR="mqsmla_testcase"
EXCEL_FILE="./excel/example.xlsx"
SHEET_NAME="decode"
KEEP_PT=false
BATCH_TEST_MODE=0
RESULT_PATH="${MQSMLA_RESULT_SAVE_PATH:-./mqsmla_result.xlsx}"
DEVICE_ID=0
BATCH_CONSISTENCY_POLICY="auto"

# ====================== 执行区 ======================

run_single() {
    echo "===== Running a single operator test case ====="
    export MQSMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s $TEST_MQSMLA_SINGLE_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
}

run_batch_save() {
    echo "===== Running batch_save: Generating .pt files from Excel test cases ====="
    echo "  excel: $EXCEL_FILE"
    echo "  sheet: $SHEET_NAME"
    echo "  .pt file directory: $PT_SAVE_DIR"
    export MQSMLA_EXCEL="$EXCEL_FILE"
    export MQSMLA_SHEET="$SHEET_NAME"
    export MQSMLA_PT_DIR="$PT_SAVE_DIR"
    export MQSMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s $MQSMLA_PT_SAVE_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
    if [ $? -ne 0 ]; then
        echo "batch_save failed"
        exit 1
    fi
    echo -e "\n===== batch_save complete. Saved .pt files to $PT_SAVE_DIR ====="
}

run_batch_exec() {
    echo "===== Running batch_exec: NPU tests from .pt files ====="

    if [ ! -d "$PT_SAVE_DIR" ]; then
        echo "Error: .pt file directory $PT_SAVE_DIR does not exist. Run batch_save to generate the files"
        exit 1
    fi

    pt_count=$(ls -1 $PT_SAVE_DIR/*.pt 2>/dev/null | wc -l)
    if [ $pt_count -eq 0 ]; then
        echo "Error: No .pt files found in $PT_SAVE_DIR. Run batch_save to generate them"
        exit 1
    fi

    echo "Found $pt_count .pt files. Starting NPU tests"
    export MQSMLA_PT_DIR="$PT_SAVE_DIR"
    export MQSMLA_BATCH_TEST_MODE="$BATCH_TEST_MODE"
    export MQSMLA_EXCEL_PATH="$EXCEL_FILE"
    export MQSMLA_RESULT_SAVE_PATH="$RESULT_PATH"
    export MQSMLA_DEVICE_ID="$DEVICE_ID"
    export MQSMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s $TEST_MQSMLA_PT_BATCH_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning
    if [ $? -ne 0 ]; then
        echo "batch_exec failed"
        exit 1
    fi

    echo -e "\n===== batch_exec complete====="
}

run_batch_exec_graph() {
    echo "===== Running batch_exec_graph: NPU tests from .pt files in graph mode ====="

    if [ ! -d "$PT_SAVE_DIR" ]; then
        echo "Error: .pt file directory $PT_SAVE_DIR does not exist. Run batch_save to generate the files"
        exit 1
    fi

    pt_count=$(ls -1 $PT_SAVE_DIR/*.pt 2>/dev/null | wc -l)
    if [ $pt_count -eq 0 ]; then
        echo "Error: No .pt files found in $PT_SAVE_DIR. Run batch_save to generate them"
        exit 1
    fi

    echo "Found $pt_count .pt files. Starting graph-mode NPU tests"
    export MQSMLA_PT_DIR="$PT_SAVE_DIR"
    export MQSMLA_BATCH_TEST_MODE="$BATCH_TEST_MODE"
    export MQSMLA_EXCEL_PATH="$EXCEL_FILE"
    export MQSMLA_RESULT_SAVE_PATH="$RESULT_PATH"
    export MQSMLA_DEVICE_ID="$DEVICE_ID"
    export MQSMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s $TEST_MQSMLA_PT_BATCH_GRAPH_SCRIPT -v -m graph -W ignore::UserWarning -W ignore::DeprecationWarning
    if [ $? -ne 0 ]; then
        echo "batch_exec_graph failed"
        exit 1
    fi

    echo -e "\n===== batch_exec_graph complete====="
}

run_batch() {
    echo "===== Running batch: Generating .pt files from Excel and running NPU tests ====="

    echo -e "\n===== Step 1: batch_save - Generate .pt files from Excel ====="
    run_batch_save
    if [ $? -ne 0 ]; then
        exit 1
    fi

    echo -e "\n===== Step 2: batch_exec - Run NPU tests from .pt files ====="
    run_batch_exec
    if [ $? -ne 0 ]; then
        exit 1
    fi

    if [ "$KEEP_PT" = false ]; then
        echo -e "\n===== Removing .pt files (KEEP_PT=false) ====="
        [ -n "$PT_SAVE_DIR" ] && rm -rf $PT_SAVE_DIR
        echo "Removed .pt files"
    else
        echo -e "\n===== Keeping .pt files (KEEP_PT=true) in $PT_SAVE_DIR ====="
    fi

    echo -e "\n===== Batch workflow complete====="
}

show_help() {
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  single             Run a single operator test case"
    echo "  batch_save         Read Excel test cases, compute CPU reference outputs, and save .pt files"
    echo "  batch_exec         Run NPU tests from .pt files in CI mode"
    echo "  batch_exec_graph   Run NPU tests from .pt files in graph mode"
    echo "  batch              Generate .pt files from Excel and run NPU tests"
    echo "  help               Show this help"
    echo ""
    echo "Options for batch_save, batch_exec, batch_exec_graph, and batch:"
    echo "  --super-kernel    Enable ACLGraph SuperKernel with full-core debug"
    echo "  --excel <path>      Excel file path (default: ./excel/example.xlsx)"
    echo "  --sheet <name>      Excel sheet name (default: decode)"
    echo "  --pt-dir <directory>     .pt file input/output directory (default: mqsmla_testcase)"
    echo "  --result <path>     Result file path (default: ./mqsmla_result.xlsx)"
    echo "  --device-id <id>    NPU device ID (default: 0)"
    echo "  --mode <0|1>        Batch mode: 0=all cases (default), 1=cases listed in the spreadsheet"
    echo "  --keep-pt           Keep .pt files after execution (batch only, removed by default)"
    echo "  --batch-consistency <auto|on|off>  Batch consistency policy (default: auto)"
    echo ""
    echo "Environment variables read by the Python tests:"
    echo "  MQSMLA_PT_DIR              .pt file directory (batch_save/batch_exec/batch_exec_graph)"
    echo "  MQSMLA_EXCEL               Excel file path (batch_save)"
    echo "  MQSMLA_SHEET               Excel sheet name (batch_save)"
    echo "  MQSMLA_EXCEL_PATH          Excel file path for mode 1 (batch_exec/batch_exec_graph)"
    echo "  MQSMLA_BATCH_TEST_MODE     Batch mode: 0=all cases, 1=cases listed in the spreadsheet (batch_exec/batch_exec_graph)"
    echo "  MQSMLA_RESULT_SAVE_PATH    Result file path (batch_exec/batch_exec_graph)"
    echo "  MQSMLA_DEVICE_ID           NPU device ID (batch_exec/batch_exec_graph)"
    echo ""
    echo "Examples:"
    echo "  $0 single"
    echo "  $0 batch_save"
    echo "  $0 batch_save --excel my.xlsx --sheet decode --pt-dir my_pt"
    echo "  $0 batch_exec                                          # Run all test cases"
    echo "  $0 batch_exec --mode 1 --excel ./excel/testcase.xlsx   # Run cases listed in the spreadsheet"
    echo "  $0 batch_exec --pt-dir my_pt --result ./my_result.xlsx"
    echo "  $0 batch_exec_graph --mode 1                           # Run cases listed in the spreadsheet in graph mode"
    echo "  $0 batch --keep-pt"
    echo "  $0 batch --excel my.xlsx --sheet decode --pt-dir my_pt --mode 1 --keep-pt"
}

# ====================== 主逻辑 ======================

if [ $# -lt 1 ]; then
    echo "Error: A command is required"
    show_help
    exit 1
fi

COMMAND="$1"
shift

if [ "$COMMAND" = "batch_save" ] || [ "$COMMAND" = "batch_exec" ] || [ "$COMMAND" = "batch_exec_graph" ] || [ "$COMMAND" = "batch" ]; then
    while [ $# -gt 0 ]; do
        case "$1" in
            --excel)
                if [ $# -lt 2 ]; then
                    echo "Error: --excel requires a value"
                    exit 1
                fi
                EXCEL_FILE="$2"
                shift 2
                ;;
            --sheet)
                if [ $# -lt 2 ]; then
                    echo "Error: --sheet requires a value"
                    exit 1
                fi
                SHEET_NAME="$2"
                shift 2
                ;;
            --pt-dir)
                if [ $# -lt 2 ]; then
                    echo "Error: --pt-dir requires a value"
                    exit 1
                fi
                PT_SAVE_DIR="$2"
                shift 2
                ;;
            --result)
                if [ $# -lt 2 ]; then
                    echo "Error: --result requires a value"
                    exit 1
                fi
                RESULT_PATH="$2"
                shift 2
                ;;
            --device-id)
                if [ $# -lt 2 ]; then
                    echo "Error: --device-id requires a value"
                    exit 1
                fi
                DEVICE_ID="$2"
                shift 2
                ;;
            --mode)
                if [ $# -lt 2 ]; then
                    echo "Error: --mode requires a value"
                    exit 1
                fi
                BATCH_TEST_MODE="$2"
                shift 2
                ;;
            --keep-pt)
                if [ "$COMMAND" != "batch" ]; then
                    echo "Error: --keep-pt is only available for batch"
                    exit 1
                fi
                KEEP_PT=true
                shift
                ;;
            --batch-consistency)
                if [ $# -lt 2 ] || { [ "$2" != "auto" ] && [ "$2" != "on" ] && [ "$2" != "off" ]; }; then
                    echo "Error: --batch-consistency must be auto, on, or off"
                    exit 1
                fi
                BATCH_CONSISTENCY_POLICY="$2"
                shift 2
                ;;
            *)
                echo "Error: Unknown option '$1'"
                show_help
                exit 1
                ;;
        esac
    done
fi

if [ "$COMMAND" = "single" ]; then
    while [ $# -gt 0 ]; do
        case "$1" in
            --batch-consistency)
                if [ $# -lt 2 ] || { [ "$2" != "auto" ] && [ "$2" != "on" ] && [ "$2" != "off" ]; }; then
                    echo "Error: --batch-consistency must be auto, on, or off"
                    exit 1
                fi
                BATCH_CONSISTENCY_POLICY="$2"
                shift 2
                ;;
            *)
                echo "Error: Unknown option '$1'"
                show_help
                exit 1
                ;;
        esac
    done
fi

case "$COMMAND" in
    single)
        run_single
        ;;
    batch_save)
        run_batch_save
        ;;
    batch_exec)
        run_batch_exec
        ;;
    batch_exec_graph)
        run_batch_exec_graph
        ;;
    batch)
        run_batch
        ;;
    help)
        show_help
        ;;
    *)
        echo "Error: Unknown command '$COMMAND'"
        show_help
        exit 1
        ;;
esac
