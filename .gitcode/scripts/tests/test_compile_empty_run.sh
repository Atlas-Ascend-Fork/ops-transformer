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
# compile.sh 产物分流回归: 覆盖 200/0/非 0 返回码; 失败用例在 build.sh 失败前写出 .run,
# 锁定 experimental_950、monitor 三处和默认分支的返回码断言, 避免断言被改回 "$?" 后假绿.
# 同时注入 rm/touch 失败, 并核对 200 空跑写入的 api-check 标记, 防止清理/占位失败后仍假绿.
# 只截取 compile.sh 的产物处理段并在临时目录执行, 避免触发脚本前置的构建环境清理逻辑.
set +e
set +u

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
COMPILE_SH=${1:-${SCRIPT_DIR}/../compile.sh}
TMP=$(mktemp -d) || {
    echo "FAIL: mktemp -d failed"
    exit 2
}
if [ ! -d "${TMP}" ]; then
    echo "FAIL: mktemp returned invalid directory: ${TMP}"
    exit 2
fi
trap 'rm -rf "${TMP}"' EXIT

start=$(grep -n '^function GET_RUN_PACKAGES()' "${COMPILE_SH}" | head -n1 | cut -d: -f1)
if [ -z "${start}" ]; then
    echo "FAIL: GET_RUN_PACKAGES not found in ${COMPILE_SH}"
    exit 2
fi
{
    cat <<'EOF'
set +e
set +u
REPOSITORY_NAME=ops-transformer
LOG_HEAD() { :; }
LOG_INFO() { :; }
LOG_ERROR() { echo "[ERROR] $*" >&2; }
LOG_DO() { "$@"; }
DP_ASSERT_CHECK_SKIP() { if [ "$1" != 0 ] && [ "$1" != 200 ]; then exit 1; fi; }
DP_ASSERT_EQUAL() { if [ "$1" != "$2" ]; then exit 1; fi; }
EOF
    tail -n +"${start}" "${COMPILE_SH}"
} > "${TMP}/compile_tail.sh"

PASS=0
FAIL=0
PLACEHOLDER=cann-ops-transformer_linux-x86_64.run

run_case() {
    local name=$1 fake_rc=$2 stale=$3 create_run=$4 task=$5 ge=$6 want_rc=$7 want_files=$8 fail_cmd=${9:-}
    local stale_dir=${10:-0} create_run_dir=${11:-0}
    local work="${TMP}/${name}"
    mkdir -p "${work}/build_out"
    printf 'attention/foo/op_host/foo.cpp\n' > "${work}/pr_filelist.txt"
    cat > "${work}/build.sh" <<'EOF'
#!/bin/bash
if [ "${FAKE_CREATE_RUN_DIR:-0}" = 1 ]; then
    mkdir -p build_out/fresh.run
elif [ "${FAKE_CREATE_RUN:-0}" = 1 ]; then
    mkdir -p build_out
    echo fresh > build_out/fresh.run
fi
exit "${FAKE_BUILD_RC:-0}"
EOF
    chmod +x "${work}/build.sh"
    if [ "${stale}" = 1 ]; then
        if [ "${stale_dir}" = 1 ]; then
            mkdir -p "${work}/build_out/stale.run"
        else
            echo old > "${work}/build_out/stale_old.run"
        fi
    fi
    if [ -n "${fail_cmd}" ]; then
        mkdir -p "${work}/fakebin"
        cat > "${work}/fakebin/${fail_cmd}" <<'EOF'
#!/bin/bash
exit 1
EOF
        chmod +x "${work}/fakebin/${fail_cmd}"
    fi
    local want_api="api-check=continue"
    if [ "${fake_rc}" = "200" ] && [ -z "${fail_cmd}" ]; then
        want_api=$'api-check=continue\napi-check=continue'
    fi
    (
        cd "${work}" || exit 99
        WORKSPACE="${work}" OS_TYPE=x86_64 ATOMGIT_OUTPUT="${work}/atomgit_output" \
        task_name="${task}" GIT_TARGET_BRANCH=master GE_ST_RT2="${ge}" \
        FAKE_BUILD_RC="${fake_rc}" FAKE_CREATE_RUN="${create_run}" \
        FAKE_CREATE_RUN_DIR="${create_run_dir}" \
        PATH="${work}/fakebin:${PATH}" \
            bash "${TMP}/compile_tail.sh" > "${work}/run.log" 2>&1
        echo $? > "${work}/rc"
    )
    local rc files api
    rc=$(cat "${work}/rc")
    files=$(cd "${work}/build_out" && ls -1 2>/dev/null | sort | tr '\n' ',' | sed 's/,$//')
    api=$(cat "${work}/atomgit_output" 2>/dev/null)
    if [ "${rc}" = "${want_rc}" ] && [ "${files}" = "${want_files}" ] && [ "${api}" = "${want_api}" ]; then
        echo "PASS ${name} rc=${rc} files=${files}"
        PASS=$((PASS + 1))
    else
        echo "FAIL ${name} rc=${rc} (want ${want_rc}) files=${files} (want ${want_files}) api=[${api}] (want [${want_api}])"
        sed -n '1,80p' "${work}/run.log"
        FAIL=$((FAIL + 1))
    fi
}

run_case default_200_stale 200 1 0 Compile_Default default 0 "${PLACEHOLDER}"
run_case default_200_clean 200 0 0 Compile_Default default 0 "${PLACEHOLDER}"
run_case default_0_fresh_stale 0 1 1 Compile_Default default 0 fresh.run
run_case default_0_stale_only 0 1 0 Compile_Default default 1 ""
run_case monitor_200_stale 200 1 0 Compile_monitor_910c default 0 "${PLACEHOLDER}"
run_case exp950_200_stale 200 1 0 Compile_Default experimental_950 0 "${PLACEHOLDER}"
run_case default_200_touch_fail 200 0 0 Compile_Default default 1 "" touch
run_case rm_failure_stale 0 1 1 Compile_Default default 1 stale_old.run rm
# .run 目录不是可交付包: 清理阶段和正常产物扫描都必须拒绝
# stale_dir_run 同时让 fake build 可产出 fresh.run, 若清理未拒绝目录则会误判成功
run_case stale_dir_run 0 1 1 Compile_Default default 1 stale.run "" 1 0
run_case fresh_run_dir 0 0 0 Compile_Default default 1 fresh.run "" 0 1

# 构建失败但失败前已写出 .run: 断言必须读取真实返回码, 不能吞成成功
run_case default_7_with_run 7 0 1 Compile_Default default 1 fresh.run
run_case monitor910c_7_with_run 7 0 1 Compile_monitor_910c default 1 fresh.run
run_case monitor950_7_with_run 7 0 1 Compile_monitor_950 default 1 fresh.run
run_case monitor910b_7_with_run 7 0 1 Compile_monitor_910b default 1 fresh.run
run_case exp950_7_with_run 7 0 1 Compile_Default experimental_950 1 fresh.run

echo "SUMMARY pass=${PASS} fail=${FAIL}"
[ "${FAIL}" -eq 0 ]
