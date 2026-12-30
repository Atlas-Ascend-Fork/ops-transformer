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
# 在 CI 容器内对 ops-transformer 执行 ATK 精度测试（A2 / arch22）。
#
# 用法:
#   bash atk_run_test.sh <pkg_file> <test_result> [strict_mode]
#     pkg_file:    ops-transformer 编译出的 custom run 包，例如
#                  cann-ops-transformer-custom_linux-aarch64.run
#     test_result: 结果目录，存放每个用例的日志、ATK xlsx 报告与 result.txt
#     strict_mode: 用例失败是否阻断流水，0=只告警（默认），1=流水失败
#
# 与 ops-nn 的 ATK CI 不同，ops-transformer 的 ATK 用例分散在
# <domain>/<op>/tests/st 下，且 PR 只编译变更的算子，因此这里通过
# pr_filelist.txt 解析本次变更的算子，只收集这些算子的 ATK 用例。
#
# MC2 是通信算子（多卡分布式），必须先生成 NPU 基准数据再跑精度对比，
# 因此 MC2 用例走 generate_mc2_cache 流程（逻辑与 cann-dt-ci 的
# exec_docker_job.sh::gernerate_mc2_cache 保持一致）。
set -euo pipefail

usage() {
  echo "Usage: bash atk_run_test.sh <pkg_file> <test_result> [strict_mode]" >&2
  exit 1
}

[ $# -ge 2 ] && [ $# -le 3 ] || usage

# ==============================
# 日志与安全工具
# ==============================
log_info()  { echo "[INFO] $*"; }
log_warn()  { echo "[WARNING] $*"; }
log_error() { echo "[ERROR] $*" >&2; }

safe_rm_rf() {
  local target="$1"
  if [ -z "${target}" ] || [ "${target}" = "/" ] || [ "${target#/}" = "${target}" ]; then
    log_error "refuse to rm -rf '${target}'"
    exit 1
  fi
  rm -rf -- "${target}"
}

# 心跳: 用例执行期间每 60s 打一条日志, 防止 CI 判定无输出超时
heartbeat_pid=""

start_heartbeat() {
  touch "${TEST_RESULT}/heartbeat_flag"
  (
    sleep_pid=""
    trap 'if [ -n "${sleep_pid}" ]; then kill "${sleep_pid}" 2>/dev/null || true; fi; exit 0' TERM
    while [ -f "${TEST_RESULT}/heartbeat_flag" ]; do
      sleep 60 &
      sleep_pid=$!
      wait "${sleep_pid}" || exit 0
      sleep_pid=""
      if [ -f "${TEST_RESULT}/heartbeat_flag" ]; then
        log_info "Testing $1 is still running..."
      fi
    done
  ) &
  heartbeat_pid=$!
}

# 仅删除日志文件不够: 下一用例快速重建同名 flag 时, 上一轮仍 sleep 的
# 心跳子 shell 醒来后会看到文件存在, 继续打印旧用例路径。这里记录 PID,
# 停止时终止整个心跳 shell 并 wait 回收, 避免前台/后台进程泄漏。
stop_heartbeat() {
  safe_rm_rf "${TEST_RESULT}/heartbeat_flag"
  if [ -n "${heartbeat_pid:-}" ]; then
    kill "${heartbeat_pid}" 2>/dev/null || true
    wait "${heartbeat_pid}" 2>/dev/null || true
    heartbeat_pid=""
  fi
}

# ==============================
# 本地 ATK server 生命周期管理
# ATK 的 accuracy_load 节点创建任务时会通过 HTTP 调用
# http://<host>:<port>/api/common/glob 获取 npu_bm 的 output_info/输出文件，
# 因此必须在 atk 命令之前启动 atk server，并让 node 声明的 --port 与服务端一致。
# 这里使用独立端口，避免与容器内其它服务占用默认 9090。
# ==============================
stop_atk_server() {
  local pid="${ATK_SERVER_PID:-}"
  local i=""
  [ -n "${pid}" ] || return 0
  if kill -0 "${pid}" 2>/dev/null; then
    log_info "stopping ATK server pid ${pid}"
    kill "${pid}" 2>/dev/null || true
    for i in $(seq 1 20); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" 2>/dev/null || true
    fi
    wait "${pid}" 2>/dev/null || true
  fi
  ATK_SERVER_PID=""
  return 0
}

wait_for_atk_server() {
  local port="$1"
  local i=""
  for i in $(seq 1 120); do
    if python3 - "${port}" <<'PY'
import socket
import sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(1)
try:
    sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
finally:
    s.close()
PY
    then
      return 0
    fi
    if [ -n "${ATK_SERVER_PID:-}" ] && ! kill -0 "${ATK_SERVER_PID}" 2>/dev/null; then
      return 1
    fi
    sleep 1
  done
  return 1
}

start_atk_server() {
  if [ -n "${ATK_SERVER_PID:-}" ] && kill -0 "${ATK_SERVER_PID}" 2>/dev/null; then
    return 0
  fi
  cd "${ATK_WORK_DIR}"
  mkdir -p "${ATK_SERVER_OUT}"
  : > "${ATK_SERVER_LOG}"
  log_info "starting ATK server on 127.0.0.1:${ATK_SERVER_PORT} (log: ${ATK_SERVER_LOG})"
  atk server --devices "${DEVICE_ID}" -h 127.0.0.1 -p "${ATK_SERVER_PORT}" -o "${ATK_SERVER_OUT}" > "${ATK_SERVER_LOG}" 2>&1 &
  ATK_SERVER_PID=$!
  if ! wait_for_atk_server "${ATK_SERVER_PORT}"; then
    log_error "ATK server failed to listen on 127.0.0.1:${ATK_SERVER_PORT}"
    tail -n 80 "${ATK_SERVER_LOG}" >&2 || true
    stop_atk_server
    return 1
  fi
  if ! kill -0 "${ATK_SERVER_PID}" 2>/dev/null; then
    log_error "ATK server exited immediately on port ${ATK_SERVER_PORT}"
    tail -n 80 "${ATK_SERVER_LOG}" >&2 || true
    stop_atk_server
    return 1
  fi
  log_info "ATK server ready on 127.0.0.1:${ATK_SERVER_PORT}, pid: ${ATK_SERVER_PID}"
  return 0
}

cleanup_on_exit() {
  stop_atk_server || true
  stop_heartbeat || true
}

# ==============================
# 参数与常量
# ==============================
readonly SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
readonly REPO_PATH=$(cd "${SCRIPT_DIR}/../../.." && pwd)
readonly REPO_NAME=$(basename "${REPO_PATH}")
readonly PKG_FILE=$1
readonly TEST_RESULT=$2
readonly STRICT_MODE=${3:-0}
readonly TEST_CASE_ROOT=$(dirname "${TEST_RESULT}")/test_case
readonly PKG_DIR=$(dirname "${PKG_FILE}")
readonly WORKSPACE=${WORKSPACE:-${REPO_PATH}}
readonly PR_FILELIST="${WORKSPACE}/pr_filelist.txt"
# 与 ops-transformer 现有 A2 PreSmoke 使用同一个包名
readonly CUSTOM_PACKAGE_NAME="cann-ops-transformer-custom_linux-aarch64.run"

if [ "${STRICT_MODE}" != "0" ] && [ "${STRICT_MODE}" != "1" ]; then
  log_error "strict_mode must be 0 or 1, got '${STRICT_MODE}'"
  exit 1
fi

readonly ASCEND_HOME="/usr/local/Ascend/ascend-toolkit"
readonly ATK_WORK_DIR="${PKG_DIR}/atk_work"
readonly PASS_PATTERN="|          0           | 100.0  |     Pass     |"
# ATK server 端口：避开默认 9090，可用环境变量 ATK_SERVER_PORT 覆盖
readonly ATK_SERVER_PORT="${ATK_SERVER_PORT:-19090}"
readonly ATK_SERVER_LOG="${ATK_WORK_DIR}/atk_server.log"
readonly ATK_SERVER_OUT="${PKG_DIR}/atk_server_out"
ATK_SERVER_PID=""
PKG_INSTALLED=0

if ! [[ "${ATK_SERVER_PORT}" =~ ^[0-9]+$ ]] || [ "${ATK_SERVER_PORT}" -lt 1 ] || [ "${ATK_SERVER_PORT}" -gt 65535 ]; then
  log_error "ATK_SERVER_PORT must be 1..65535, got '${ATK_SERVER_PORT}'"
  exit 1
fi

mkdir -p "${TEST_RESULT}" "${ATK_WORK_DIR}"
trap cleanup_on_exit EXIT

log_info "repo_path:   ${REPO_PATH}"
log_info "repo_name:   ${REPO_NAME}"
log_info "workspace:   ${WORKSPACE}"
log_info "pkg_file:    ${PKG_FILE}"
log_info "test_result: ${TEST_RESULT}"

# ==============================
# 环境
# ==============================
export ATK_BIND_CPU_TYPE=2
# MC2 ATK executor/test_utils 通过 MC2_PLATFORM 判断芯片平台（A2/A3...）；
# 本脚本对应的 PreSmoke_ATK_A2 运行在 ascend910b 上，默认设置为 A2，可用环境变量覆盖。
export MC2_PLATFORM="${MC2_PLATFORM:-A2}"
set +u
if [ -f /usr/local/Ascend/cann/bin/setenv.bash ]; then
  source /usr/local/Ascend/cann/bin/setenv.bash || true
fi
if [ -f "${ASCEND_HOME}/set_env.sh" ]; then
  source "${ASCEND_HOME}/set_env.sh" || true
fi
set -u

export PYTHONPATH="${ASCEND_HOME}/latest/python/site-packages:/usr/local/Ascend/cann/latest/python/site-packages:${ASCEND_HOME}/latest/opp/built-in/op_impl/ai_core/tbe:/home/siplib/lib${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${ASCEND_HOME}/latest/tools/aml/lib64:${ASCEND_HOME}/latest/tools/aml/lib64/plugin:${ASCEND_HOME}/latest/lib64:${ASCEND_HOME}/latest/lib64/plugin/opskernel:${ASCEND_HOME}/latest/lib64/plugin/nnengine:${ASCEND_HOME}/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/cann/latest/opp/vendors/customize/op_api/lib:/usr/local/Ascend/cann/latest/opp/vendors/custom_transformer/op_api/lib:/home/siplib/lib:${LD_LIBRARY_PATH:-}"
if [ -f /usr/lib/aarch64-linux-gnu/libgomp.so.1 ]; then
  export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1
fi

# ==============================
# 设备: atk --devices 取可见设备下标；MC2 需要两张卡
# ==============================
if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
  read -r -a VISIBLE_IDS <<< "${ASCEND_RT_VISIBLE_DEVICES//,/ }"
  DEVICE_ID="0"
  if [ ${#VISIBLE_IDS[@]} -ge 2 ]; then
    DEVICE_ID="0,1"
  fi
  log_info "ASCEND_RT_VISIBLE_DEVICES: ${ASCEND_RT_VISIBLE_DEVICES}, using DEVICE_ID: ${DEVICE_ID}"
else
  if ! command -v npu-smi >/dev/null 2>&1; then
    log_warn "npu-smi not found, machine unavailable, skip ATK test"
    echo "skip: npu-smi not found" > "${TEST_RESULT}/result.txt"
    exit 0
  fi
  mapfile -t NPU_IDS < <(npu-smi info 2>/dev/null \
    | awk '$2 ~ /^[0-9]+$/ && $5 == "OK" {print $2}' \
    | sort -un)
  if [ ${#NPU_IDS[@]} -eq 0 ]; then
    log_warn "no available NPU detected by npu-smi, skip ATK test"
    echo "skip: no available NPU" > "${TEST_RESULT}/result.txt"
    exit 0
  fi
  DEVICE_ID="0"
  if [ ${#NPU_IDS[@]} -ge 2 ]; then
    DEVICE_ID="0,1"
  fi
  log_info "npu ids: ${NPU_IDS[*]}, count: ${#NPU_IDS[@]}, using DEVICE_ID: ${DEVICE_ID}"
fi

if command -v npu-smi >/dev/null 2>&1; then
  log_info "npu-smi info (first 12 lines):"
  npu-smi info 2>&1 | sed -n '1,12p' || true
fi

# atk 及其依赖由镜像提供, 缺失时跳过上板测试
check_atk() {
  if ! command -v atk >/dev/null 2>&1; then
    log_warn "atk not found, skip ATK test"
    echo "skip: atk not found" > "${TEST_RESULT}/result.txt"
    exit 0
  fi
  if ! python3 -c "import pytz" >/dev/null 2>&1; then
    log_warn "python3 module pytz not found, skip ATK test"
    echo "skip: pytz not found" > "${TEST_RESULT}/result.txt"
    exit 0
  fi
  log_info "atk path: $(command -v atk)"
}

# ==============================
# custom run 包安装（MC2 生成 cache 前需保持环境干净）
# ==============================
vendor_dirs() {
  echo "${ASCEND_HOME}/latest/opp/vendors"
  echo "/usr/local/Ascend/cann/latest/opp/vendors"
}

find_vendor_dir() {
  local dir
  while IFS= read -r dir; do
    if [ -d "${dir}" ] && [ -n "$(find "${dir}" -maxdepth 1 -mindepth 1 -type d -print -quit 2>/dev/null)" ]; then
      find "${dir}" -maxdepth 1 -mindepth 1 -type d | head -n 1 || true
      return 0
    fi
  done < <(vendor_dirs)
  return 0
}

clean_custom_pkg() {
  local dir
  while IFS= read -r dir; do
    if [ -d "${dir}" ]; then
      log_info "clean vendors: ${dir}"
      rm -rf -- "${dir:?}"/* 2>/dev/null || true
    fi
  done < <(vendor_dirs)
  PKG_INSTALLED=0
  unset ATK_CUSTOM_OPP_PATH ASCEND_CUSTOM_OPP_PATH 2>/dev/null || true
}

install_custom_pkg() {
  if [ "${PKG_INSTALLED}" = "1" ]; then
    return 0
  fi
  local pkg="$1"
  local full_arg="" help_out="" vendor_dir=""
  local -a extra_args=()
  if [ ! -f "${pkg}" ] || [ ! -s "${pkg}" ]; then
    log_warn "custom package not found or empty: ${pkg}"
    return 1
  fi
  clean_custom_pkg
  chmod +x "${pkg}"
  help_out=$(bash "${pkg}" --help 2>&1 || true)
  if grep -q -- '--full' <<< "${help_out}"; then
    full_arg="--full"
    extra_args+=("${full_arg}")
  fi
  log_info "start custom installation: ${pkg} ${full_arg}"
  if ! echo 'y' | bash "${pkg}" ${full_arg} --quiet --force; then
    log_error "custom package installation failed: ${pkg}"
    return 1
  fi
  vendor_dir=$(find_vendor_dir)
  if [ -z "${vendor_dir}" ]; then
    log_warn "no vendor directory found after package installation"
    return 1
  fi
  export ATK_CUSTOM_OPP_PATH="${vendor_dir}/op_api/lib/libcust_opapi.so"
  export ASCEND_CUSTOM_OPP_PATH="${vendor_dir}"
  PKG_INSTALLED=1
  log_info "custom package installed, vendor: ${vendor_dir}"
  return 0
}

# ==============================
# 非 MC2 用例：直接走 pyaclnn + cpu 标杆
# ==============================
run_standard_case() {
  local testcase_file_path="$1"
  shift
  local -a executor_opts=("$@")
  local case_filename="" case_log=""
  case_filename=$(basename "${testcase_file_path}" .json)
  case_log="${TEST_RESULT}/${case_filename}.log"

  if ! install_custom_pkg "${PKG_FILE}"; then
    log_error "install custom package failed for ${case_filename}"
    return 1
  fi
  safe_rm_rf "${ATK_WORK_DIR}/atk_output"
  safe_rm_rf "${ATK_WORK_DIR}/output_test"
  cd "${ATK_WORK_DIR}"

  local -a atk_cmd=(atk node --backend pyaclnn --devices "${DEVICE_ID}" node --backend cpu task -c "${testcase_file_path}" "${executor_opts[@]}" --task accuracy)
  log_info "ATK cmd: ${atk_cmd[*]}"
  if ! "${atk_cmd[@]}" 2>&1 | tee "${case_log}"; then
    log_error "ATK run failed: ${testcase_file_path}"
    return 1
  fi
  if [ -d "${ATK_WORK_DIR}/atk_output" ]; then
    cp -r "${ATK_WORK_DIR}"/atk_output/* "${TEST_RESULT}/" 2>/dev/null || true
  else
    log_warn "atk_output directory does not exist. Skipping archiving."
  fi
  if grep -qF "${PASS_PATTERN}" "${case_log}"; then
    log_info "Test passed for ${testcase_file_path}."
    return 0
  fi
  log_error "Test failed for ${testcase_file_path}, log: ${case_log}"
  return 1
}

# ==============================
# MC2 通信用例：generate_mc2_cache
# 1) CPU benchmark (dist backend gloo) -> cpu_benchmark
# 2) NPU benchmark (dist backend hccl) -> npu_bm output
# 3) 安装 custom 包后，pyaclnn accuracy 复用 1)+2) 的输入和基准
# 步骤与 cann-dt-ci/ci/test/exec_docker_job.sh::gernerate_mc2_cache 对齐。
# ==============================
get_a2_le8_card_blacklist() {
  local testcase_file_path="$1"
  python3 - "${testcase_file_path}" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as fp:
        cases = json.load(fp)
except Exception:
    print("[]")
    sys.exit(0)

skip_ids = []
for case in cases if isinstance(cases, list) else []:
    if not isinstance(case, dict):
        continue
    attrs = {}
    for inp in case.get("inputs") or []:
        if isinstance(inp, dict) and inp.get("type") == "attr":
            attrs[inp.get("name")] = inp.get("range_values")
    # A2 tiling forces fullmesh when epWorldSize <= 8 (RANK_NUM_PER_NODE_A2);
    # in that mode commQuantMode=2 (INT8) is rejected by CheckA2CommunicationAttrs.
    # Such cases require a >8-card hierarchy environment and cannot run on the 2-card CI runner.
    if attrs.get("commAlg") == "hierarchy" and attrs.get("commQuantMode") == 2:
        case_id = case.get("id")
        if isinstance(case_id, int):
            skip_ids.append(case_id)
print(json.dumps(skip_ids))
PY
}

gernerate_mc2_cache_and_run() {
  local testcase_file_path="$1"
  shift
  local -a executor_opts=("$@")
  local case_filename="" case_log="" cpu_cmd_out="" dist_cpu_dir="" npu_dir="" input_dir=""
  local skip_ids="" device_count=1
  local -a cpu_cmd=() npu_bm_cmd=() acc_cmd=() blacklist_args=()
  case_filename=$(basename "${testcase_file_path}" .json)
  case_log="${TEST_RESULT}/${case_filename}.log"

  if [[ "${DEVICE_ID}" != *,* ]]; then
    log_warn "MC2 case needs 2 NPUs, current DEVICE_ID=${DEVICE_ID}, skip ${case_filename}"
    return 2
  fi

  # 基准阶段使用未安装 custom 包的干净环境（与参考脚本一致）
  clean_custom_pkg
  safe_rm_rf "${ATK_WORK_DIR}/cpu_bm"
  safe_rm_rf "${ATK_WORK_DIR}/npu_bm"
  safe_rm_rf "${ATK_WORK_DIR}/atk_output"
  safe_rm_rf "${ATK_WORK_DIR}/output_test"
  cd "${ATK_WORK_DIR}"
  : > "${case_log}"

  log_info "[MC2 ${case_filename}] step1: CPU benchmark (gloo, bm, save input/output)"
  cpu_cmd=(atk node --backend dist --name cpu --devices 0,1 --dist_backend gloo --is_bm true --output_path cpu_bm task -c "${testcase_file_path}" "${executor_opts[@]}" --task accuracy --save_data input --save_data output -mt 1)
  log_info "ATK cmd: ${cpu_cmd[*]}"
  if ! "${cpu_cmd[@]}" 2>&1 | tee -a "${case_log}"; then
    log_error "MC2 CPU benchmark failed: ${testcase_file_path}"
    return 1
  fi

  dist_cpu_dir=$(find cpu_bm/atk_output -name "${case_filename}*" -type d 2>/dev/null | head -n 1 || true)
  if [ -z "${dist_cpu_dir}" ] || [ ! -d "${dist_cpu_dir}/output/dist_cpu" ]; then
    log_error "MC2 cpu benchmark output dir not found under cpu_bm/atk_output for ${case_filename} (dir='${dist_cpu_dir}')"
    return 1
  fi
  mv "${dist_cpu_dir}/output/dist_cpu" "${dist_cpu_dir}/output/cpu_benchmark"
  input_dir="${dist_cpu_dir}/input/${case_filename}/"
  if [ ! -d "${input_dir}" ]; then
    log_error "MC2 cpu benchmark input dir not found: ${input_dir}"
    return 1
  fi
  log_info "MC2 cpu benchmark data dir: ${dist_cpu_dir}"

  log_info "[MC2 ${case_filename}] step2: NPU benchmark (hccl, bm, reuse cpu input)"
  npu_bm_cmd=(atk node --backend dist --name npu_bm --devices 0,1 --dist_backend hccl --is_bm true --output_path npu_bm task -c "${testcase_file_path}" "${executor_opts[@]}" --input_data "${input_dir}" --task accuracy --save_data output -mt 1)
  log_info "ATK cmd: ${npu_bm_cmd[*]}"
  if ! "${npu_bm_cmd[@]}" 2>&1 | tee -a "${case_log}"; then
    log_error "MC2 NPU benchmark failed: ${testcase_file_path}"
    return 1
  fi

  npu_dir=$(find npu_bm/atk_output -name "${case_filename}*" -type d 2>/dev/null | head -n 1 || true)
  if [ -z "${npu_dir}" ] || [ ! -d "${npu_dir}/output" ]; then
    log_error "MC2 npu benchmark output dir not found for ${case_filename} (dir='${npu_dir}')"
    return 1
  fi
  log_info "MC2 npu benchmark output dir: ${npu_dir}"

  # 基准生成完成后安装 custom 包，再跑 pyaclnn 精度对比
  if ! install_custom_pkg "${PKG_FILE}"; then
    log_error "install custom package failed for ${case_filename}"
    return 1
  fi

  if ! start_atk_server; then
    log_error "failed to start ATK server on 127.0.0.1:${ATK_SERVER_PORT} for ${case_filename}"
    return 1
  fi

  log_info "[MC2 ${case_filename}] step3: pyaclnn accuracy with generated cache"
  acc_cmd=(atk node --backend pyaclnn --devices 0,1 --port "${ATK_SERVER_PORT}" --is_dist true --task accuracy node --backend dist --name npu_bm --devices 0,1 --port "${ATK_SERVER_PORT}" --task accuracy_load --output_path "${npu_dir}/output" task -c "${testcase_file_path}" "${executor_opts[@]}" --input_data "${input_dir}" -bmo "${dist_cpu_dir}/output" -mt 1)
  if [ "${MC2_PLATFORM:-}" = "A2" ] && [[ "${DEVICE_ID}" == *,* ]]; then
    device_count=$(awk -F',' '{print NF}' <<< "${DEVICE_ID}")
    if [ "${device_count}" -le 8 ]; then
      skip_ids=$(get_a2_le8_card_blacklist "${testcase_file_path}")
      if [ -n "${skip_ids}" ] && [ "${skip_ids}" != "[]" ]; then
        log_warn "A2 ${device_count}-card CI skips cases requiring >8-card hierarchy (commAlg=hierarchy + commQuantMode=2): ${skip_ids}"
        blacklist_args=(--black_list "${skip_ids}")
        acc_cmd+=("${blacklist_args[@]}")
      fi
    fi
  fi
  log_info "ATK cmd: ${acc_cmd[*]}"
  if ! "${acc_cmd[@]}" 2>&1 | tee -a "${case_log}"; then
    stop_atk_server
    log_error "MC2 accuracy run failed: ${testcase_file_path}"
    return 1
  fi
  stop_atk_server

  if [ -d "${ATK_WORK_DIR}/atk_output" ]; then
    cp -r "${ATK_WORK_DIR}"/atk_output/* "${TEST_RESULT}/" 2>/dev/null || true
  fi
  if grep -qF "${PASS_PATTERN}" "${case_log}"; then
    log_info "Test passed for ${testcase_file_path}."
    # 释放 MC2 生成的较大中间目录（保留日志与归档结果）
    safe_rm_rf "${ATK_WORK_DIR}/cpu_bm"
    safe_rm_rf "${ATK_WORK_DIR}/npu_bm"
    return 0
  fi
  log_error "Test failed for ${testcase_file_path}, log: ${case_log}"
  return 1
}

# ==============================
# 执行单个用例: 0=通过, 1=失败, 2=跳过
# ==============================
run_one_case() {
  local testcase_file_path="$1"
  local case_dir="" executor_file="" case_filename="" case_log="" rel_path="" operate_name=""
  local -a executor_opts=()

  [ -f "${testcase_file_path}" ] || { log_error "testcase file does not exist: ${testcase_file_path}"; return 1; }
  case_filename=$(basename "${testcase_file_path}" .json)
  case_log="${TEST_RESULT}/${case_filename}.log"

  log_info "Check JSON: ${testcase_file_path}"
  set +e
  output=$(python3 "${SCRIPT_DIR}/atk_check.py" --json-file "${testcase_file_path}" 2>&1)
  status=$?
  set -e
  if [ ${status} -ne 0 ]; then
    log_error "json check failed: ${output}"
    return 1
  fi
  log_info "Unique ID count: ${output}"

  # executor 与其依赖的 helper（如 *_test_utils.py）都保留在复制后的 tests/st 目录内，
  # -p 指向原始 executor 路径，executor 里 Path(__file__).parents[1] 才能继续指向 st 目录。
  case_dir=$(dirname "${testcase_file_path}")
  executor_file=$(find "${case_dir}" -maxdepth 1 -name 'executor_*.py' -type f | sort | head -n 1 || true)
  if [ -n "${executor_file}" ]; then
    executor_opts=(-p "${executor_file}")
  fi
  rel_path=${testcase_file_path#"${TEST_CASE_ROOT}"/user_case/}
  operate_name=$(echo "${rel_path}" | cut -d'/' -f2)
  log_info "operate_name: ${operate_name}, device: ${DEVICE_ID}, executor: ${executor_file}"

  case "${testcase_file_path}" in
    *"/mc2/"*)
      gernerate_mc2_cache_and_run "${testcase_file_path}" "${executor_opts[@]}"
      ;;
    *)
      run_standard_case "${testcase_file_path}" "${executor_opts[@]}"
      ;;
  esac
}

# ==============================
# 解析本次 PR 变更的算子 + 包检查
# ==============================
log_info ">>>>>>>>>>>>>>>>>>>>>>> Resolve package <<<<<<<<<<<<<<<<<<<<<<<<<<<"
if [ ! -f "${PKG_FILE}" ] || [ ! -s "${PKG_FILE}" ]; then
  log_warn "package not found or empty: ${PKG_FILE}, nothing to test"
  echo "pass" > "${TEST_RESULT}/result.txt"
  exit 0
fi
log_info "using package: ${PKG_FILE}, size: $(stat -c%s "${PKG_FILE}") bytes"

if [ ! -f "${PR_FILELIST}" ]; then
  log_warn "pr_filelist not found: ${PR_FILELIST}, cannot resolve changed ops, nothing to test"
  echo "pass" > "${TEST_RESULT}/result.txt"
  exit 0
fi

mapfile -t OP_NAMES < <(python3 "${SCRIPT_DIR}/atk_check.py" -p "${REPO_PATH}" --pr-filelist "${PR_FILELIST}" | awk 'NF && !seen[$0]++')
if [ ${#OP_NAMES[@]} -eq 0 ]; then
  log_warn "no changed operators found in ${PR_FILELIST}, nothing to test"
  echo "pass" > "${TEST_RESULT}/result.txt"
  exit 0
fi
for op in "${OP_NAMES[@]}"; do
  log_info "related op: ${op}"
done

# ==============================
# 静态检查(在收集用例之前, 失败即退出, 避免后续浪费)
# ==============================
log_info ">>>>>>>>>>>>>>>>>>>>>>> Static check <<<<<<<<<<<<<<<<<<<<<<<<<<<"
if ! printf '%s\n' "${OP_NAMES[@]}" | python3 "${SCRIPT_DIR}/atk_check.py" -p "${REPO_PATH}" --ops -; then
  log_error "static check failed"
  exit 1
fi

# ==============================
# 拷贝变更算子的 ST 用例（ATK JSON 与 executor/helper）
# ==============================
log_info ">>>>>>>>>>>>>>>>>>>>>>> Collect ATK cases <<<<<<<<<<<<<<<<<<<<<<<<<<<"
readonly USER_CASE_ROOT="${TEST_CASE_ROOT}/user_case"
safe_rm_rf "${TEST_CASE_ROOT}"
mkdir -p "${USER_CASE_ROOT}"
op_count=0
for op in "${OP_NAMES[@]}"; do
  dest=""
  for domain in $(ls -d "${REPO_PATH}"/*/ 2>/dev/null | xargs -I{} basename {}); do
    st_src="${REPO_PATH}/${domain}/${op}/tests/st"
    [ -d "${st_src}" ] || continue
    dest="${USER_CASE_ROOT}/${domain}/${op}"
    mkdir -p "${dest}"
    cp -r "${st_src}" "${dest}/st"
    log_info "copied: ${st_src} -> ${dest}/st"
    op_count=$((op_count + 1))
    break
  done
  if [ -z "${dest}" ]; then
    log_info "${op}: no ST dir found, skip"
  fi
done
log_info "collected ${op_count} operator dirs"

# 只收集 ATK schema 的 JSON（JSON list 且首元素含 aclnn_api_type/dist_api_type），
# 忽略 ops-transformer 的普通 ST JSON / yaml / ttk CSV / helper。
is_atk_case_json() {
  local candidate="$1"
  python3 -c 'import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as fp:
        data = json.load(fp)
except Exception:
    sys.exit(1)
ok = isinstance(data, list) and bool(data) and isinstance(data[0], dict) and ("aclnn_api_type" in data[0] or "dist_api_type" in data[0])
sys.exit(0 if ok else 1)' "${candidate}"
}

case_list=()
if [ -d "${USER_CASE_ROOT}" ]; then
  while IFS= read -r candidate; do
    if is_atk_case_json "${candidate}"; then
      case_list+=("${candidate}")
    fi
  done < <(find "${USER_CASE_ROOT}" -type f -name "*.json" | sort)
fi

if [ ${#case_list[@]} -eq 0 ]; then
  log_warn "No ATK test cases to run for changed ops. Exiting."
  echo "pass" > "${TEST_RESULT}/result.txt"
  exit 0
fi
for case in "${case_list[@]}"; do
  log_info "Generated case list: ${case}"
done

log_info ">>>>>>>>>>>>>>>>>>>>>>> Check ATK <<<<<<<<<<<<<<<<<<<<<<<<<<<"
check_atk

# ==============================
# 逐个用例执行: 单个失败不中断, 结果汇总到最后
# ==============================
pass_count=0
fail_count=0
skip_count=0
case_status_list=()
for case in "${case_list[@]}"; do
  log_info "current case is ${case}"
  start_heartbeat "${case}"
  status=0
  run_one_case "${case}" || status=$?
  stop_heartbeat
  rel_case=${case#"${USER_CASE_ROOT}"/}
  if [ ${status} -eq 0 ]; then
    pass_count=$((pass_count + 1))
    case_status_list+=("PASS ${rel_case}")
  elif [ ${status} -eq 2 ]; then
    skip_count=$((skip_count + 1))
    case_status_list+=("SKIP ${rel_case}")
  else
    fail_count=$((fail_count + 1))
    case_status_list+=("FAIL ${rel_case}")
  fi
  sleep 3
done

log_info ">>>>>>>>>>>>>>>>>>>>>>> Case summary <<<<<<<<<<<<<<<<<<<<<<<<<<<"
for item in "${case_status_list[@]}"; do
  log_info "${item}"
done
log_info "total: ${#case_status_list[@]}, pass: ${pass_count}, fail: ${fail_count}, skip: ${skip_count}"

# ==============================
# 结果校验(xlsx 汇总)
# ==============================
log_info "Performing final verification of test results..."
xlsx_failed=0
shopt -s nullglob
for result_file in "${TEST_RESULT}/"*_reports_*.xlsx; do
  log_info "Checking result file: ${result_file}"
  if ! status=$(python3 -c "import openpyxl; wb = openpyxl.load_workbook('${result_file}'); ws = wb['summary']; print(ws['D2'].value)" 2>&1); then
    log_warn "failed to read ${result_file}: ${status}"
    continue
  fi
  if [ "${status}" == "Failed" ]; then
    log_warn "xlsx summary indicates failure in ${result_file}"
    xlsx_failed=1
  fi
done
shopt -u nullglob

if [ ${fail_count} -gt 0 ] || [ ${xlsx_failed} -eq 1 ]; then
  if [ "${STRICT_MODE}" = "1" ]; then
    log_error "ATK test failed (fail: ${fail_count}, xlsx_failed: ${xlsx_failed})"
    exit 1
  fi
  log_warn "ATK test failed but strict_mode=0, keep the pipeline green (fail: ${fail_count}, xlsx_failed: ${xlsx_failed})"
fi
log_info "All tests completed."
echo "pass" > "${TEST_RESULT}/result.txt"
exit 0
