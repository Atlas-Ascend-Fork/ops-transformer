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
        export QSMLA_SUPER_KERNEL=1
    else
        super_kernel_args+=("$super_kernel_arg")
    fi
done
set -- "${super_kernel_args[@]}"

# 脚本路径
QSMLA_PT_SAVE_SCRIPT="./batch/test_quant_sparse_flash_mla_pt_save.py"
TEST_QSMLA_PT_BATCH_SCRIPT="test_quant_sparse_flash_mla_batch.py"
TEST_QSMLA_SINGLE_SCRIPT="test_quant_sparse_flash_mla_single.py"
RUN_GRAPH=0
# 默认参数
PT_SAVE_DIR="qsmla_testcase"
EXCEL_FILE="./excel/example.xlsx"
SHEET_NAME="decode"
KEEP_PT=false
BATCH_CONSISTENCY_POLICY="auto"

# ====================== 执行区 ======================

# 单用例算子调测
run_single() {
    echo "===== Running a single operator test case ====="
    export RUN_GRAPH="$RUN_GRAPH"
    export QSMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s $TEST_QSMLA_SINGLE_SCRIPT -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning --show-capture=no
}

# 批量从excel读取用例、golden计算并保存pt文件
run_batch_save() {
    echo "===== Running batch_save: Generating .pt files from Excel test cases ====="
    echo "  excel: $EXCEL_FILE"
    echo "  sheet: $SHEET_NAME"
    echo "  .pt file directory: $PT_SAVE_DIR"
    export QSMLA_EXCEL="$EXCEL_FILE"
    export QSMLA_SHEET="$SHEET_NAME"
    export QSMLA_PT_DIR="$PT_SAVE_DIR"
    export QSMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s $QSMLA_PT_SAVE_SCRIPT -x -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning --show-capture=no
    if [ $? -ne 0 ]; then
        echo "batch_save failed"
        exit 1
    fi
    echo -e "\n===== batch_save complete. Saved .pt files to $PT_SAVE_DIR ====="
}

# 批量读取pt文件并执行NPU测试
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
    export QSMLA_PT_DIR="$PT_SAVE_DIR"
    export RUN_GRAPH="$RUN_GRAPH"
    export QSMLA_BATCH_CONSISTENCY="$BATCH_CONSISTENCY_POLICY"
    python3 -m pytest -rA -s $TEST_QSMLA_PT_BATCH_SCRIPT -x -v -m ci -W ignore::UserWarning -W ignore::DeprecationWarning --show-capture=no
    if [ $? -ne 0 ]; then
        echo "batch_exec failed"
        exit 1
    fi

    echo -e "\n===== batch_exec complete====="
}

# 批量从excel读取用例、生成pt文件并执行NPU测试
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

    # 根据KEEP_PT决定是否清理pt文件
    if [ "$KEEP_PT" = false ]; then
        echo -e "\n===== Removing .pt files (KEEP_PT=false) ====="
        rm -rf $PT_SAVE_DIR
        echo "Removed .pt files"
    else
        echo -e "\n===== Keeping .pt files (KEEP_PT=true) in $PT_SAVE_DIR ====="
    fi

    echo -e "\n===== Batch workflow complete====="
}

# 显示帮助信息
show_help() {
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  single       Run a single operator test case"
    echo "  batch_save   Read Excel test cases, compute CPU reference outputs, and save .pt files"
    echo "  batch_exec   Run NPU tests from .pt files"
    echo "  batch        Generate .pt files from Excel and run NPU tests"
    echo "  help         Show this help"
    echo ""
    echo "Options for batch_save, batch_exec, and batch:"
    echo "  --excel <path>    Excel file path (default: ./excel/example.xlsx)"
    echo "  --sheet <name>    Excel sheet name (default: decode)"
    echo "  --pt-dir <directory>   .pt file input/output directory (default: qsmla_testcase)"
    echo "  --keep-pt         Keep .pt files after execution (batch only, removed by default)"
    echo "  --run-graph       Run in ACL graph mode (disabled by default)"
    echo "  --super-kernel    Enable ACLGraph SuperKernel with full-core debug"
    echo "  --batch-consistency <auto|on|off>  Batch consistency policy (default: auto)"
    echo ""
    echo "Examples:"
    echo "  $0 single                              # Run a single test case in eager mode"
    echo "  $0 single                              # Run a single test case in ACL graph mode"
    echo "  $0 batch_save                          # Generate .pt files with default options"
    echo "  $0 batch_save --excel my.xlsx --sheet prefill --pt-dir my_pt"
    echo "  $0 batch_exec                          # Run NPU tests from the default .pt directory"
    echo "  $0 batch_exec --pt-dir my_pt           # Read .pt files from the specified directory"
    echo "  $0 batch                               # Run the full workflow and remove .pt files afterward"
    echo "  $0 batch --keep-pt                     # Run the full workflow and keep .pt files afterward"
    echo "  $0 batch --excel my.xlsx --sheet prefill --pt-dir my_pt --keep-pt"
}

# ====================== 主逻辑 ======================

# 解析参数
if [ $# -lt 1 ]; then
    echo "Error: A command is required"
    show_help
    exit 1
fi

COMMAND="$1"
shift

# 解析选项（batch_save/batch_exec/batch 共用）
if [ "$COMMAND" = "batch_save" ] || [ "$COMMAND" = "batch_exec" ] || [ "$COMMAND" = "batch" ]; then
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
            --keep-pt)
                if [ "$COMMAND" != "batch" ]; then
                    echo "Error: --keep-pt is only available for batch"
                    exit 1
                fi
                KEEP_PT=true
                shift
                ;;
            --run-graph)
                if [ "$COMMAND" == "batch_save" ]; then
                    echo "Error: --run-graph is unavailable for batch_save"
                    exit 1
                fi
                RUN_GRAPH=1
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


if [ "$COMMAND" = "single" ] ; then
    while [ $# -gt 0 ]; do
        case "$1" in
            --run-graph)
                RUN_GRAPH=1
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

# 根据命令执行对应函数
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

exit 0
