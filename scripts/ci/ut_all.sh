#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -o pipefail

CODE_PATH=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)
BUILD_PATH="${CODE_PATH}/build"
LOG_DIR="${BUILD_PATH}/ut_all"
COMBINED_LOG="${UT_ALL_COMBINED_LOG:-}"

RUN_HOST=FALSE
RUN_API=FALSE
RUN_GRAPH=FALSE
COV=FALSE
FALLBACK=TRUE
SOC_ARG=""
ISOLATE="suite"
CASE_TIMEOUT="${UT_CASE_TIMEOUT:-600}"
EXTRA_BUILD_FLAGS=()
FAILED_SUITES=()
RESOLVED_OPS=()

usage() {
    cat <<EOF
Usage: bash scripts/ci/ut_all.sh [--ophost] [--opapi] [--opgraph] [--cov] [--soc=SOC]

Behaviour is the same as 'bash build.sh -u', except the op_api UT executable is
executed once per test suite (isolated process per suite) to avoid cross-operator
global-state pollution in a single process. If an op_api suite still fails after
isolation, its operator is rebuilt and rerun alone with '--ops'.

  --ophost          build and run op_host UT
  --opapi           build and run op_api UT (isolated process per case)
  --opgraph         build and run op_graph UT
  --cov             enable coverage and generate it after all UT finish
  --soc=SOC         same as build.sh --soc (single or comma-separated list)
  --isolate=MODE    op_api isolation granularity: suite (default) or test
                    suite mode retries a failed suite's failed tests individually
  --no-fallback     do not rebuild/rerun an operator per-op when its isolated
                    op_api suite still fails
  -j<N>/-O<N>       passed through to build.sh

If none of --ophost/--opapi/--opgraph is given, all three are built and run.
UT_CASE_TIMEOUT (seconds) bounds a single suite/test run, default 600.

Examples:
  bash scripts/ci/ut_all.sh
  bash scripts/ci/ut_all.sh --ophost --opapi --opgraph --cov --soc=ascend910b
  bash scripts/ci/ut_all.sh --opapi --soc=ascend950
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ophost) RUN_HOST=TRUE; shift ;;
        --opapi) RUN_API=TRUE; shift ;;
        --opgraph) RUN_GRAPH=TRUE; shift ;;
        --cov) COV=TRUE; shift ;;
        --soc=*) SOC_ARG="$1"; shift ;;
        --soc) SOC_ARG="--soc=$2"; shift 2 ;;
        --isolate=*) ISOLATE="${1#*=}"; shift ;;
        --isolate) ISOLATE="$2"; shift 2 ;;
        --no-fallback) FALLBACK=FALSE; shift ;;
        -j*) EXTRA_BUILD_FLAGS+=("$1"); shift ;;
        -O*) EXTRA_BUILD_FLAGS+=("$1"); shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "[ERROR] unsupported option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "$RUN_HOST" == FALSE && "$RUN_API" == FALSE && "$RUN_GRAPH" == FALSE ]]; then
    RUN_HOST=TRUE
    RUN_API=TRUE
    RUN_GRAPH=TRUE
fi

if [[ "$ISOLATE" != "suite" && "$ISOLATE" != "test" ]]; then
    echo "[ERROR] --isolate only supports 'suite' or 'test'" >&2
    exit 1
fi

BUILD_FLAGS=(-u --noexec)
[[ "$RUN_HOST" == TRUE ]] && BUILD_FLAGS+=(--ophost)
[[ "$RUN_API" == TRUE ]] && BUILD_FLAGS+=(--opapi)
[[ "$RUN_GRAPH" == TRUE ]] && BUILD_FLAGS+=(--opgraph)
[[ "$COV" == TRUE ]] && BUILD_FLAGS+=(--cov)
[[ -n "$SOC_ARG" ]] && BUILD_FLAGS+=("$SOC_ARG")
if [[ ${#EXTRA_BUILD_FLAGS[@]} -gt 0 ]]; then
    BUILD_FLAGS+=("${EXTRA_BUILD_FLAGS[@]}")
fi

TEST_FAIL=0
if [[ "${UT_ALL_SKIP_BUILD:-0}" == "1" ]]; then
    echo "[INFO] UT_ALL_SKIP_BUILD=1, reuse existing build artifacts"
else
    echo "[INFO] build command: bash ${CODE_PATH}/build.sh ${BUILD_FLAGS[*]}"
    bash "${CODE_PATH}/build.sh" "${BUILD_FLAGS[@]}"
    BUILD_RC=$?
    if [[ ${BUILD_RC} -ne 0 ]]; then
        echo "[WARN] build failed (rc=${BUILD_RC}); continue to run available UT binaries and generate coverage" >&2
        TEST_FAIL=1
    fi
fi

mkdir -p "${LOG_DIR}"

CANN_PATH=$(grep -m1 '^CUSTOM_ASCEND_CANN_PACKAGE_PATH:' "${BUILD_PATH}/CMakeCache.txt" 2>/dev/null | cut -d= -f2)
if [[ -z "${CANN_PATH}" ]]; then
    CANN_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
fi
if [[ -f "${CANN_PATH}/bin/setenv.bash" ]]; then
    source "${CANN_PATH}/bin/setenv.bash" >/dev/null 2>&1 || true
fi

export BUILD_PATH
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${CANN_PATH}}"
export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-${CANN_PATH}}"
export ASCEND_OPP_PATH="${ASCEND_OPP_PATH:-${CANN_PATH}/opp}"
export ASCEND_AICPU_PATH="${ASCEND_AICPU_PATH:-${CANN_PATH}}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${BUILD_PATH}/es_packages/lib64:${CANN_PATH}/compiler/lib64"

append_combined() {
    [[ -n "${COMBINED_LOG}" && -f "$1" ]] && cat "$1" >> "${COMBINED_LOG}"
}

run_single() {
    local dir="$1"
    local exe="$2"
    local name="$3"
    if [[ ! -x "${dir}/${exe}" ]]; then
        echo "[WARN] ${name} UT binary not found: ${dir}/${exe}, skip"
        return 0
    fi
    echo "========== ${name} UT =========="
    ( cd "${dir}" && "./${exe}" ) 2>&1 | tee "${LOG_DIR}/${name}.log"
    local rc=${PIPESTATUS[0]}
    append_combined "${LOG_DIR}/${name}.log"
    if [[ ${rc} -ne 0 ]]; then
        echo "[FAIL] ${name} UT (rc=${rc})"
        TEST_FAIL=1
    else
        echo "[PASS] ${name} UT"
    fi
}

run_api_isolated() {
    local dir="${BUILD_PATH}/tests/ut/framework_normal/op_api"
    local exe="transformer_op_api_ut"
    if [[ ! -x "${dir}/${exe}" ]]; then
        echo "[WARN] op_api UT binary not found: ${dir}/${exe}, skip"
        return 0
    fi

    echo "========== op_api UT (isolation=${ISOLATE}, timeout=${CASE_TIMEOUT}s) =========="
    local cases=()
    if [[ "$ISOLATE" == "test" ]]; then
        mapfile -t cases < <( cd "${dir}" && "./${exe}" --gtest_list_tests 2>/dev/null \
            | awk '/^[^ ]/ && /\.$/ {s=$1; next} /^  #/ {next} /^  [^ ]/ {if (s != "") print s $1}' )
    else
        mapfile -t cases < <( cd "${dir}" && "./${exe}" --gtest_list_tests 2>/dev/null \
            | awk '/^[^ ]/ && /\.$/ {s=$1; next} /^  #/ {next} /^  [^ ]/ {if (s != "") print s}' | sort -u )
    fi

    if [[ ${#cases[@]} -eq 0 ]]; then
        echo "[WARN] nothing listed by --gtest_list_tests, fallback to running op_api UT in one process"
        ( cd "${dir}" && timeout "${CASE_TIMEOUT}" "./${exe}" ) > "${LOG_DIR}/api_all.log" 2>&1
        if [[ $? -ne 0 ]]; then
            echo "[FAIL] op_api UT"
            TEST_FAIL=1
        else
            echo "[PASS] op_api UT"
        fi
        return 0
    fi

    local total=0
    local failed=0
    local c
    local safe
    local filter
    local rc
    for c in "${cases[@]}"; do
        [[ -z "${c}" ]] && continue
        total=$((total + 1))
        if [[ "$ISOLATE" == "test" ]]; then
            filter="$c"
        else
            filter="${c}*"
        fi
        safe=${c%.}
        safe=${safe//\//_}
        ( cd "${dir}" && timeout "${CASE_TIMEOUT}" "./${exe}" --gtest_filter="${filter}" ) \
            > "${LOG_DIR}/api_${safe}.log" 2>&1
        rc=$?
        if [[ ${rc} -eq 0 ]]; then
            append_combined "${LOG_DIR}/api_${safe}.log"
            continue
        fi
        if [[ ${rc} -eq 124 ]]; then
            echo "[TIMEOUT] case ${c} (> ${CASE_TIMEOUT}s)"
            FAILED_SUITES+=("${c%.}")
            failed=$((failed + 1))
            continue
        fi
        if [[ "$ISOLATE" == "suite" && ${rc} -eq 1 ]]; then
            local retry_tests=()
            mapfile -t retry_tests < <(
                grep -oE '^\[  FAILED  \] [^ ]+\.[^ ]*' "${LOG_DIR}/api_${safe}.log" 2>/dev/null \
                    | awk '{print $NF}' | sort -u
            )
            if [[ ${#retry_tests[@]} -gt 0 ]]; then
                local still_fail=0
                local t
                local tsafe
                for t in "${retry_tests[@]}"; do
                    tsafe=${t//\//_}
                    ( cd "${dir}" && timeout "${CASE_TIMEOUT}" "./${exe}" --gtest_filter="${t}" ) \
                        > "${LOG_DIR}/api_retry_${tsafe}.log" 2>&1
                    [[ $? -ne 0 ]] && still_fail=$((still_fail + 1))
                done
                if [[ ${still_fail} -eq 0 ]]; then
                    if [[ -n "${COMBINED_LOG}" ]]; then
                        for t in "${retry_tests[@]}"; do
                            tsafe=${t//\//_}
                            append_combined "${LOG_DIR}/api_retry_${tsafe}.log"
                        done
                        grep -v '\[  FAILED  \]' "${LOG_DIR}/api_${safe}.log" >> "${COMBINED_LOG}" 2>/dev/null || true
                    fi
                    echo "[RECOVERED] suite ${c} (${#retry_tests[@]} failed tests pass in isolation)"
                    continue
                fi
            fi
        fi
        echo "[FAIL] case ${c} (rc=${rc})"
        FAILED_SUITES+=("${c%.}")
        failed=$((failed + 1))
    done
    echo "op_api ${ISOLATE}s: total=${total}, failed=${failed}, logs in ${LOG_DIR}"
}

suite_to_op() {
    local suite="$1"
    local s=${suite%.}
    local safe=${suite%.}
    safe=${safe//\//_}
    local log="${LOG_DIR}/api_${safe}.log"
    local src=""
    if [[ -f "${log}" ]]; then
        src=$(grep -oE '/[^ :]+/tests/ut/op_api/[^ :]+\.(cpp|h)' "${log}" 2>/dev/null | head -1)
    fi
    if [[ -z "${src}" ]]; then
        src=$(grep -rl --include='test_*.cpp' -m1 -- "${s}" "${CODE_PATH}" 2>/dev/null | head -1)
    fi
    [[ -z "${src}" ]] && return 1
    local opdir=${src%%/tests/*}
    basename "${opdir}"
}

run_fallback() {
    if [[ ${#FAILED_SUITES[@]} -eq 0 ]]; then
        return 0
    fi

    local ops=()
    local suite
    local op
    local x
    local exists
    for suite in "${FAILED_SUITES[@]}"; do
        if ! op=$(suite_to_op "${suite}"); then
            echo "[WARN] cannot locate operator for failed suite '${suite}', skip fallback"
            continue
        fi
        exists=0
        for x in "${ops[@]}"; do
            [[ "${x}" == "${op}" ]] && exists=1
        done
        if [[ ${exists} -eq 0 ]]; then
            ops+=("${op}")
        fi
    done

    if [[ ${#ops[@]} -eq 0 ]]; then
        echo "[ERROR] op_api still has failed suites and none could be mapped to an operator" >&2
        TEST_FAIL=1
        return 0
    fi

    echo "========== fallback to per-op build/run: ${ops[*]} =========="
    local api_dir="${BUILD_PATH}/tests/ut/framework_normal/op_api"
    local api_exe="transformer_op_api_ut"
    local unresolved=0
    local bflags
    local rc
    for op in "${ops[@]}"; do
        echo "---------- [FALLBACK] op ${op} ----------"
        bflags=(-u --opapi --incremental --noexec --ops="${op}")
        [[ "$COV" == TRUE ]] && bflags+=(--cov)
        [[ -n "$SOC_ARG" ]] && bflags+=("$SOC_ARG")
        bash "${CODE_PATH}/build.sh" "${bflags[@]}" > "${LOG_DIR}/fallback_build_${op}.log" 2>&1
        if [[ $? -ne 0 ]]; then
            echo "[FAIL] fallback build ${op} (see ${LOG_DIR}/fallback_build_${op}.log)"
            unresolved=1
            continue
        fi
        ( cd "${api_dir}" && timeout "${CASE_TIMEOUT}" "./${api_exe}" ) > "${LOG_DIR}/fallback_run_${op}.log" 2>&1
        rc=$?
        if [[ ${rc} -eq 0 ]]; then
            echo "[PASS] fallback op ${op} (per-op)"
            RESOLVED_OPS+=("${op}")
        else
            echo "[FAIL] fallback op ${op} (rc=${rc}, see ${LOG_DIR}/fallback_run_${op}.log)"
            unresolved=1
        fi
    done

    if [[ ${unresolved} -ne 0 ]]; then
        TEST_FAIL=1
    fi
}

finalize_combined() {
    [[ -z "${COMBINED_LOG}" ]] && return 0
    local suite op safe log
    local seen_ops=" "
    for suite in "${FAILED_SUITES[@]}"; do
        safe=${suite%.}
        safe=${safe//\//_}
        log="${LOG_DIR}/api_${safe}.log"
        op=$(suite_to_op "${suite}" 2>/dev/null || true)
        if [[ -n "${op}" && " ${RESOLVED_OPS[*]} " == *" ${op} "* ]]; then
            if [[ "${seen_ops}" != *" ${op} "* ]]; then
                append_combined "${LOG_DIR}/fallback_run_${op}.log"
                seen_ops="${seen_ops}${op} "
            fi
        else
            append_combined "${log}"
        fi
    done
}

[[ "$RUN_HOST" == TRUE ]] && run_single "${BUILD_PATH}/tests/ut/framework_normal/op_host" transformer_op_host_ut op_host
[[ "$RUN_GRAPH" == TRUE ]] && run_single "${BUILD_PATH}/tests/ut/framework_normal/op_graph" transformer_op_graph_ut op_graph
[[ "$RUN_API" == TRUE ]] && run_api_isolated

if [[ "$RUN_API" == TRUE && ${#FAILED_SUITES[@]} -gt 0 ]]; then
    if [[ "$FALLBACK" == TRUE ]]; then
        run_fallback
    else
        TEST_FAIL=1
    fi
fi

finalize_combined

if [[ "$COV" == TRUE ]]; then
    GEN_ARGS=(-s="${CODE_PATH}" -c="${BUILD_PATH}" '-f=/tmp/*' '-f=/usr/include/*')
    if [[ -n "${ASCEND_HOME_PATH}" ]]; then
        GEN_ARGS+=("-f=$(realpath "${ASCEND_HOME_PATH}/..")/*")
    fi
    GEN_ARGS+=(-y="${CODE_PATH}/tests/test_config.yaml")
    echo "[INFO] generate coverage: python3 cmake/scripts/utest/gen_coverage.py ${GEN_ARGS[*]}"
    python3 "${CODE_PATH}/cmake/scripts/utest/gen_coverage.py" "${GEN_ARGS[@]}"
    COV_RC=$?
    if [[ ${COV_RC} -ne 0 ]]; then
        echo "[ERROR] coverage generation failed (rc=${COV_RC})" >&2
        TEST_FAIL=1
    else
        echo "[INFO] coverage info: ${BUILD_PATH}/cov_result/coverage.info"
        echo "[INFO] coverage html: ${BUILD_PATH}/cov_result/html_report/index.html"
    fi
fi

exit ${TEST_FAIL}
