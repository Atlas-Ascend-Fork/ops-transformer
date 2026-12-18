#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#  This program is free software, you can redistribute it and/or modify it under the terms and conditions of
#  CANN Open Software License Agreement Version 2.0 (the "License").
#  Please refer to the License for details. You may not use this file except in compliance with the License.
#  THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
#  INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
#  See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 共享 Jetty 拓扑矩阵批跑（纯 C++ aclnn 直调路径）：
#   jetty_scan      mode 3：jettys ∈ {1,2,4,8,16,32}，peers=全部远端
#   peer_scan       mode 3：jettys=15，peers ∈ {1,2,4,...} ∪ {ws-1}（2 的幂序列 + 全量）
#   mode4_baseline  mode 4：jettys=ws-1（每对端一 Jetty 基线）
# 每组拓扑 = 全新进程 + 全新通信域（共享 Jetty context 无法在同进程内重建），
# 组内复用通信域顺序执行全部 shape（--configs=all）；
# rank0 的带宽表解析为 results.csv / results.md（每完成一组即增量重写，失败前已完成的结果保留）。
#
# 用法（单机默认 server_num=1；多机每台各执行一次，master_ip 填 rank0 机器的 IP）：
#   bash examples/sweep_shared_jetty.sh
#   bash examples/sweep_shared_jetty.sh --rank_per_dev=8 --comm_level=2 --loop=20 --warmup=3
#   bash examples/sweep_shared_jetty.sh --cases="1:0,4:0,15:2"        # 自定义 jettys:peers[:mode]，peers 0=全部
#   bash examples/sweep_shared_jetty.sh --dry-run                      # 只打印拓扑计划，不编译不运行
#
# sweep 专用参数：--rank_per_dev/--server_num/--server_index/--master_ip/--master_port/
#   --comm_level/--cases/--out_dir/--dry-run；其余参数原样透传给测试二进制
#   （--loop/--warmup/--dtype/--aiv_num/--batch_tokens/--drain_threshold/--hccl_buffsize/--graph 等）。
#
# 输出：<out_dir>/server_<idx>/<时间戳>/{NN_<experiment>_j<J>_p<P>/rank*.log, results.csv, results.md}
#
# 与 Python 侧 sweep 的口径差异：
#   1. C++ 直调为 aclrtEvent 原始计时，无 Python profiler 的 -2us 每样本修正；
#   2. 每行仅含表格输出的 mean 时间与 mean/max 带宽（无 min/max 时间与 batch_tokens 列）；
#   3. 内置 shape 为 17 组（2KB~128MB，不含 BS=8192）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${SCRIPT_DIR}/bandwidth_test_aclnn"
LAUNCHER="${SCRIPT_DIR}/run_multi_host.sh"

RANK_PER_DEV=8
SERVER_NUM=-1
SERVER_INDEX=0
MASTER_IP="127.0.0.1"
MASTER_PORT=5001
COMM_LEVEL=2   # 共享 Jetty 建链：0=域内UB_CTP/域间UB_RTP，1=全UB_CTP，2=全UB_RTP
CASES_OVERRIDE=""
OUT_ROOT="./Bandwidth_Sweep_Results_aclnn"
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: bash examples/sweep_shared_jetty.sh [sweep args] [binary pass-through args]

Sweep args:
  --rank_per_dev=N    devices per host, default 8 (world_size = server_num * rank_per_dev)
  --server_num=N      total hosts; omit for single-host (default 1)
  --server_index=M    host index in [0, server_num), required when server_num > 1
  --master_ip=S       IP of the host where rank 0 runs, default 127.0.0.1
  --master_port=P     TCP port reused by all cases sequentially, default 5001
  --comm_level=N      shared jetty link level: 0=mixed, 1=all UBC_CTP, 2=all UB_RTP, default 2
  --cases=LIST        custom matrix "jettys:peers[:mode],..." (peers 0 = all remotes), overrides defaults
  --out_dir=DIR       output root, default ./Bandwidth_Sweep_Results_aclnn
  --dry-run           print the planned topology matrix and exit

Binary pass-through args (forwarded to test_aclnn_bandwidth_test):
  --loop= --warmup= --dtype= --aiv_num= --batch_tokens= --drain_threshold=
  --hccl_buffsize= --graph= ...

Default matrix (world_size = W):
  jetty_scan      mode 3, jettys in {1,2,4,8,16,32}, peers = W-1
  peer_scan       mode 3, jettys = 15, peers in powers of two below W-1 plus W-1
  mode4_baseline  mode 4, jettys = W-1
EOF
}

for arg in "$@"; do
    case "${arg}" in
        --rank_per_dev=*) RANK_PER_DEV="${arg#*=}" ;;
        --server_num=*) SERVER_NUM="${arg#*=}" ;;
        --server_index=*) SERVER_INDEX="${arg#*=}" ;;
        --master_ip=*) MASTER_IP="${arg#*=}" ;;
        --master_port=*) MASTER_PORT="${arg#*=}" ;;
        --comm_level=*) COMM_LEVEL="${arg#*=}" ;;
        --cases=*) CASES_OVERRIDE="${arg#*=}" ;;
        --out_dir=*) OUT_ROOT="${arg#*=}" ;;
        --dry-run) DRY_RUN=1 ;;
        --help|-h) usage; exit 0 ;;
        *) EXTRA_ARGS+=("${arg}") ;;
    esac
done

if [ "${SERVER_NUM}" -le 0 ]; then
    SERVER_NUM=1
    SERVER_INDEX=0
    MASTER_IP="127.0.0.1"
    echo "[INFO] no --server_num given, default to single-host mode (server_num=1)"
fi
WORLD_SIZE=$((SERVER_NUM * RANK_PER_DEV))
if [ "${WORLD_SIZE}" -le 1 ]; then
    echo "[ERROR] topology sweeps require world_size > 1 (got ${WORLD_SIZE})" >&2
    exit 1
fi

# Jetty 数上限（未指定 aiv 时按 56）
AIV_NUM=-1
for a in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; do
    case "${a}" in
        --aiv_num=*) AIV_NUM="${a#*=}" ;;
    esac
done
JETTY_LIMIT=56
if [ "${AIV_NUM}" -gt 0 ]; then
    if [ "${AIV_NUM}" -lt 56 ]; then
        JETTY_LIMIT="${AIV_NUM}"
    fi
fi

# peers 候选：2 的幂序列（< W-1）+ 全量 W-1
peer_counts() {
    local ws="$1" count=1
    local list=()
    while [ "${count}" -lt $((ws - 1)) ]; do
        list+=("${count}")
        count=$((count * 2))
    done
    list+=("$((ws - 1))")
    echo "${list[@]}"
}

# 每项格式：experiment:mode:jettys:peers
CASES=()
if [ -n "${CASES_OVERRIDE}" ]; then
    IFS=',' read -ra ITEMS <<< "${CASES_OVERRIDE}"
    for it in "${ITEMS[@]}"; do
        j=""
        p=""
        m=""
        IFS=':' read -r j p m <<< "${it}"
        if [ -z "${m}" ]; then
            m=3
        fi
        if ! [[ "${j}" =~ ^[0-9]+$ && "${p}" =~ ^[0-9]+$ && "${m}" =~ ^[0-9]+$ ]]; then
            echo "[ERROR] invalid --cases item: '${it}' (expected jettys:peers[:mode])" >&2
            exit 1
        fi
        CASES+=("custom:${m}:${j}:${p}")
    done
else
    for j in 1 2 4 8 16 32; do
        CASES+=("jetty_scan:3:${j}:$((WORLD_SIZE - 1))")
    done
    for p in $(peer_counts "${WORLD_SIZE}"); do
        CASES+=("peer_scan:3:15:${p}")
    done
    CASES+=("mode4_baseline:4:$((WORLD_SIZE - 1)):0")
fi

# 校验（任一拓扑超出 AIV/56 上限即报错）
for c in "${CASES[@]}"; do
    jettys="${c#*:*:}"
    jettys="${jettys%%:*}"
    if [ "${jettys}" -gt "${JETTY_LIMIT}" ]; then
        echo "[ERROR] sweep case '${c}': jettys=${jettys} exceeds limit ${JETTY_LIMIT} (--aiv_num / 56)" >&2
        exit 1
    fi
done

TOTAL=${#CASES[@]}
echo "[INFO] sweep plan: ${TOTAL} topologies x 17 shapes; world_size=${WORLD_SIZE}, comm_level=${COMM_LEVEL}, aiv limit=${JETTY_LIMIT}"
IDX=0
for c in "${CASES[@]}"; do
    IDX=$((IDX + 1))
    printf '[INFO]   %02d/%d  %s\n' "${IDX}" "${TOTAL}" "${c}"
done

if [ "${DRY_RUN}" -ne 0 ]; then
    echo "[INFO] dry-run: nothing executed"
    exit 0
fi

if [ "${SERVER_NUM}" -gt 1 ]; then
    echo "[INFO] multi-host: every machine must launch this script with the same args simultaneously"
fi

# ---------- 编译一次（复用 run_multi_host.sh 的环境探测与编译命令） ----------
bash "${LAUNCHER}" --compile-only

# ---------- 输出目录 ----------
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT_ROOT}/server_${SERVER_INDEX}/${STAMP}"
mkdir -p "${OUT}"
RESULTS_CSV="${OUT}/results.csv"
RESULTS_MD="${OUT}/results.md"
echo "experiment,case,mode,world_size,server_index,jettys,peers_per_jetty,comm_level,config_index,bs,h,total_data_kb,mean_time_us,mean_bw_gbps,max_bw_gbps,status" > "${RESULTS_CSV}"

# 从 results.csv 生成 results.md（每完成一组拓扑后调用，保留已有结果）
write_md() {
    {
        echo "# Bandwidth topology sweep (C++ aclnn direct, shared jetty)"
        echo
        echo "Server: ${SERVER_INDEX}/${SERVER_NUM}; world size: ${WORLD_SIZE}; URMA comm level: ${COMM_LEVEL} (0=mixed, 1=all UBC_CTP, 2=all UB_RTP)."
        echo
        echo "C++ aclnn timing: raw aclrtEvent durations, no per-sample -2 us correction (Python profiler path applies one)."
        echo "Traffic counts payload bytes only; flag/count writes still consume queue budget."
        echo "Mode 3 peer k for Jetty j: (rank + 1 + (j + floor(k*(W-1)/P)) % (W-1)) % W."
        echo
        for exp in $(awk -F, 'NR>1 {print $1}' "${RESULTS_CSV}" | awk '!seen[$0]++'); do
            echo "## ${exp}"
            echo
            echo "| case | mode | jettys | peers | config | bs | h | data(KB) | mean time(us) | mean BW(GB/s) | max BW(GB/s) |"
            echo "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            awk -F, -v e="${exp}" 'NR>1 && $1==e {
                printf "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", $2, $3, $6, $7, $9, $10, $11, $12, $13, $14, $15
            }' "${RESULTS_CSV}"
            echo
        done
    } > "${RESULTS_MD}"
}

# ---------- 逐拓扑执行：每组全新进程 + 全新通信域 ----------
IDX=0
for c in "${CASES[@]}"; do
    IDX=$((IDX + 1))
    IFS=':' read -r EXP MODE JETTYS PEERS <<< "${c}"
    NAME="$(printf '%02d_%s_j%s_p%s' "${IDX}" "${EXP}" "${JETTYS}" "${PEERS}")"
    CASE_DIR="${OUT}/${NAME}"
    mkdir -p "${CASE_DIR}"
    echo "[${IDX}/${TOTAL}] ${NAME}: mode=${MODE}, jettys=${JETTYS}, peers=${PEERS} (0=all), comm_level=${COMM_LEVEL}, master ${MASTER_IP}:${MASTER_PORT}"

    PIDS=()
    CASE_FAIL=0
    for ((dev = 0; dev < RANK_PER_DEV; dev++)); do
        "${BIN}" \
            --server_num="${SERVER_NUM}" --server_index="${SERVER_INDEX}" \
            --rank_per_dev="${RANK_PER_DEV}" --local_dev="${dev}" \
            --master_ip="${MASTER_IP}" --master_port="${MASTER_PORT}" \
            --comm_alg=urma --shared_jetty=1 \
            --shared_jetty_num="${JETTYS}" --shared_jetty_comm_level="${COMM_LEVEL}" \
            --peers_per_jetty="${PEERS}" --mode="${MODE}" \
            ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
            --configs=all \
            > "${CASE_DIR}/rank${dev}.log" 2>&1 &
        PIDS+=($!)
        echo "[INFO]   launched rank process for device ${dev} (pid $!), log: ${CASE_DIR}/rank${dev}.log"
    done
    for pid in "${PIDS[@]}"; do
        if ! wait "${pid}"; then
            CASE_FAIL=1
        fi
    done

    if [ "${CASE_FAIL}" -ne 0 ]; then
        echo "failed" > "${CASE_DIR}/status"
        echo "[ERROR] case ${NAME} failed; see ${CASE_DIR}/rank*.log" >&2
        # 任一拓扑失败即中止（对端机器的进程随后随 barrier 超时退出）
        echo "[ERROR] sweep aborted; completed results kept in ${OUT}" >&2
        exit 1
    fi
    echo "ok" > "${CASE_DIR}/status"

    # 解析 rank0 的带宽表（7 列：No. BS H TotalData(KB) MeanBW MaxBW MeanTime）
    awk -v expnm="${EXP}" -v case_name="${NAME}" -v mode="${MODE}" -v ws="${WORLD_SIZE}" \
        -v srv="${SERVER_INDEX}" -v j="${JETTYS}" -v p="${PEERS}" -v lvl="${COMM_LEVEL}" \
        'NF == 7 && $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && \
         $4 ~ /^[0-9.]+$/ && $5 ~ /^[0-9.]+$/ && $6 ~ /^[0-9.]+$/ && $7 ~ /^[0-9.]+$/ {
            print expnm","case_name","mode","ws","srv","j","p","lvl","$1","$2","$3","$4","$7","$5","$6",ok"
        }' "${CASE_DIR}/rank0.log" >> "${RESULTS_CSV}"

    ROWS=$(( $(wc -l < "${RESULTS_CSV}") - 1 ))
    echo "[INFO] ${NAME} done; aggregated rows: ${ROWS}"
    write_md
done

# ---------- 汇总 ----------
echo
echo "==================== sweep summary (best max BW per topology) ===================="
awk -F, 'NR>1 { if ($15+0 > best[$2]) { best[$2] = $15 + 0 } }
         END { for (k in best) { printf "%-36s %.2f GB/s\n", k, best[k] } }' "${RESULTS_CSV}" | sort
OVERALL="$(awk -F, 'NR>1 && ($15+0) > g { g = $15 + 0; line = $2 " (config " $9 ": bs=" $10 ", h=" $11 ")" }
              END { if (g > 0) { print line " @ " g " GB/s" } }' "${RESULTS_CSV}")"
if [ -n "${OVERALL}" ]; then
    echo "overall best: ${OVERALL}"
fi
echo "=================================================================================="
echo "[INFO] sweep complete; reports: ${OUT}"
