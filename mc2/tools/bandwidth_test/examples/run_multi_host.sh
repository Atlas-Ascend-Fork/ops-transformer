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

# bandwidth_test 纯 C++ aclnn 直调统一入口：编译 + “每机每卡一个进程”运行。
# 单机/多机通用（单机默认 server_num=1）。
#
# 新 aclnn 签名要求调用方自建 context：本工具内置构建逻辑
# （普通 mte/urma 模式走 Mc2Context；--shared_jetty=1 走纯 C++ 共享 Jetty 构建器，仅 urma）。
#
# 用法：
#   单机（未传 --server_num 时自动按 server_num=1 运行）：
#     bash examples/run_multi_host.sh --mode=1 --configs=all
#     bash examples/run_multi_host.sh --mode=0 --configs=single --bs=2 --data_size=8192
#     bash examples/run_multi_host.sh --comm_alg=urma --shared_jetty=1 --shared_jetty_num=4 --mode=3 --configs=all
#   多机（每台机器各执行一次，master_ip 填 rank0 所在机器的 IP）：
#     默认建议 urma（网络路径）：
#     机器 A: bash examples/run_multi_host.sh --server_num=2 --server_index=0 --master_ip=<机器A的IP> --comm_alg=urma --mode=1
#     机器 B: bash examples/run_multi_host.sh --server_num=2 --server_index=1 --master_ip=<机器A的IP> --comm_alg=urma --mode=1
#     两机在同一超节点（UB 内存域）内可直接跑 mte（默认 rootInfo 建域，无需额外环境变量）：
#     机器 A: bash examples/run_multi_host.sh --server_num=2 --server_index=0 --master_ip=<机器A的IP> --mode=1
#     机器 B: bash examples/run_multi_host.sh --server_num=2 --server_index=1 --master_ip=<机器A的IP> --mode=1
#     如使用 v2.0 rank table，两机通过 --cluster_file=<同内容json> 或 RANK_TABLE_FILE 指定。
#   只编译不运行：
#     bash examples/run_multi_host.sh --compile-only
#
# 每张 NPU 卡一个 rank 进程（rank = server_index * rank_per_dev + local_dev），进程间通过 TCP 交换
# HcclRootInfo 建域；日志写入 logs_multi_host/bandwidth_test_rank<dev>.log，结束后汇总打印关键行。

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
SRC="${SCRIPT_DIR}/test_aclnn_bandwidth_test.cpp"
OUT="${SCRIPT_DIR}/bandwidth_test_aclnn"

# ---------- 运行参数默认值 ----------
# 未显式传 --server_num/--server_index/--master_ip 时：
#   1) 优先使用调度器注入的节点数/节点序号/master IP 环境变量
#      （BANDWIDTH_TEST_SERVER_NUM / BANDWIDTH_TEST_SERVER_INDEX / BANDWIDTH_TEST_MASTER_IP；
#      云上 VC：VC_TASK_INDEX/VC_WORKER_NUM）；
#   2) 都没有则按单机运行（server_num=1, server_index=0, master_ip=127.0.0.1）。
# 关键：两台机器由同一条命令启动时，必须从环境变量区分 server_index；否则两台机器都会以
# server_index=0 启动 8 个 rank，world_size 退化成本机 8，跨机通信域永远建不起来。
RANK_PER_DEV=8
HAS_SERVER_NUM=0
HAS_SERVER_INDEX=0
HAS_MASTER_IP=0
for arg in "$@"; do
    case "${arg}" in
        --rank_per_dev=*) RANK_PER_DEV="${arg#*=}" ;;
        --server_num=*) HAS_SERVER_NUM=1 ;;
        --server_index=*) HAS_SERVER_INDEX=1 ;;
        --master_ip=*) HAS_MASTER_IP=1 ;;
    esac
done

DEFAULT_SERVER_NUM=1
if [ -n "${BANDWIDTH_TEST_SERVER_NUM}" ] && [ "${BANDWIDTH_TEST_SERVER_NUM}" -gt 1 ] 2>/dev/null; then
    DEFAULT_SERVER_NUM="${BANDWIDTH_TEST_SERVER_NUM}"
elif [ -n "${VC_WORKER_NUM}" ] && [ "${VC_WORKER_NUM}" -gt 1 ] 2>/dev/null; then
    DEFAULT_SERVER_NUM="${VC_WORKER_NUM}"
fi

DEFAULT_SERVER_INDEX=0
if [ -n "${BANDWIDTH_TEST_SERVER_INDEX}" ]; then
    DEFAULT_SERVER_INDEX="${BANDWIDTH_TEST_SERVER_INDEX}"
elif [ -n "${VC_TASK_INDEX}" ]; then
    DEFAULT_SERVER_INDEX="${VC_TASK_INDEX}"
fi

# master_ip 必须是所有机器都能访问的地址（通常是 rank0 机器的内网 IP）。
# 调度器注入的地址若为 NAT/公网地址、容器内不可达，可用
# BANDWIDTH_TEST_MASTER_IP=<rank0 内网 IP> 覆盖。
DEFAULT_MASTER_IP="127.0.0.1"
if [ -n "${BANDWIDTH_TEST_MASTER_IP}" ]; then
    DEFAULT_MASTER_IP="${BANDWIDTH_TEST_MASTER_IP}"
fi

RUN_ARGS=("$@")
if [ "${HAS_SERVER_NUM}" -eq 0 ]; then
    RUN_ARGS+=("--server_num=${DEFAULT_SERVER_NUM}")
fi
if [ "${HAS_SERVER_INDEX}" -eq 0 ]; then
    RUN_ARGS+=("--server_index=${DEFAULT_SERVER_INDEX}")
fi
if [ "${HAS_MASTER_IP}" -eq 0 ]; then
    RUN_ARGS+=("--master_ip=${DEFAULT_MASTER_IP}")
fi
# 打印最终生效值（用户显式传参优先）
EFFECTIVE_SERVER_NUM="${DEFAULT_SERVER_NUM}"
EFFECTIVE_SERVER_INDEX="${DEFAULT_SERVER_INDEX}"
EFFECTIVE_MASTER_IP="${DEFAULT_MASTER_IP}"
for arg in "${RUN_ARGS[@]}"; do
    case "${arg}" in
        --server_num=*) EFFECTIVE_SERVER_NUM="${arg#*=}" ;;
        --server_index=*) EFFECTIVE_SERVER_INDEX="${arg#*=}" ;;
        --master_ip=*) EFFECTIVE_MASTER_IP="${arg#*=}" ;;
    esac
done
echo "[INFO] launch config: server_num=${EFFECTIVE_SERVER_NUM} server_index=${EFFECTIVE_SERVER_INDEX}" \
     "master_ip=${EFFECTIVE_MASTER_IP} (override with --server_num/--server_index/--master_ip)"

# ---------- CANN 环境检查 ----------
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for s in "${HOME}"/Ascend-*/cann/set_env.sh "${HOME}"/Ascend-*/cann-*/set_env.sh \
             "${HOME}"/Ascend-*/set_env.sh; do
        if [ -f "${s}" ]; then
            # shellcheck disable=SC1090
            source "${s}"
            echo "[INFO] sourced CANN env: ${s}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for p in "${HOME}/Ascend/ascend-toolkit/latest" "/usr/local/Ascend/ascend-toolkit/latest"; do
        if [ -d "${p}/include" ]; then
            export ASCEND_HOME_PATH="${p}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME_PATH}" ] || [ ! -d "${ASCEND_HOME_PATH}/include" ]; then
    echo "[ERROR] CANN 环境未找到，请先 source <toolkit_path>/bin/setenv.bash" >&2
    exit 1
fi
if [ -z "${ASCEND_OPP_PATH}" ]; then
    export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
fi
echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
echo "[INFO] ASCEND_OPP_PATH=${ASCEND_OPP_PATH}"

ARCH_INFO="$(uname -m)"
RUNTIME_LIB_DIRS=()
for d in "${ASCEND_HOME_PATH}/lib64" "${ASCEND_HOME_PATH}/${ARCH_INFO}-linux/lib64"; do
    if [ -d "${d}" ]; then
        RUNTIME_LIB_DIRS+=("${d}")
    fi
done

# ---------- 头文件 ----------
# 1) 优先使用已安装的算子包头（aclnnop/aclnn_bandwidth_test.h）
# 2) 源码中的 __has_include 会自动回退到源码头（op_api/aclnn_bandwidth_test.h + common/include/external/aclnn_util.h）
INC_FLAGS="-I${ASCEND_HOME_PATH}/include -I${ASCEND_HOME_PATH}/include/aclnn"
ACLNNOP_INC=""
for d in "${ASCEND_HOME_PATH}"/*-linux/include/aclnnop "${ASCEND_HOME_PATH}"/include/aclnnop; do
    if [ -f "${d}/aclnn_bandwidth_test.h" ]; then
        ACLNNOP_INC="-I$(dirname "${d}")"
        echo "[INFO] use installed aclnnop header: ${d}"
        break
    fi
done
SRC_INC="-I${SCRIPT_DIR}/../op_api -I${REPO_ROOT}/mc2/common/utils -I${REPO_ROOT}/mc2"

# asc-comm Host API 头（hcomm/hcomm_host.h，共享 Jetty 建链需要）：
# CANN run 包放在 <arch>-linux/asc/include/adv_api，开发布局可能在 include/ascendc 下
ADV_INC=""
for d in "${ASCEND_HOME_PATH}"/*-linux/asc/include/adv_api "${ASCEND_HOME_PATH}"/asc/include/adv_api \
         "${ASCEND_HOME_PATH}"/include/ascendc/adv_api "${ASCEND_HOME_PATH}"/include/ascendc/host_api; do
    if [ -f "${d}/hcomm/hcomm_host.h" ]; then
        ADV_INC="-I${d}"
        echo "[INFO] use asc-comm headers: ${d}"
        break
    fi
done
if [ -z "${ADV_INC}" ]; then
    echo "[WARN] hcomm/hcomm_host.h not found: --shared_jetty=1 将无法编译（普通 mte/urma 模式不受影响）" >&2
fi

# hcomm_host.h 的内部实现头（asccomm_host_impl.h）依赖 hcomm/hcomm_res_entity_defs.h 等，
# 依赖目录与 Torch 扩展构建时保持一致；候选目录不含该文件时在 CANN 头文件树中搜索兜底
if [ -n "${ADV_INC}" ]; then
    DEP_DIRS=""
    for d in "${ASCEND_HOME_PATH}"/*-linux/include "${ASCEND_HOME_PATH}"/*-linux/include/hcomm \
             "${ASCEND_HOME_PATH}"/*-linux/pkg_inc "${ASCEND_HOME_PATH}"/*-linux/pkg_inc/hcomm \
             "${ASCEND_HOME_PATH}"/*-linux/asc/impl/adv_api/detail \
             "${ASCEND_HOME_PATH}"/include "${ASCEND_HOME_PATH}"/include/hcomm \
             "${ASCEND_HOME_PATH}"/pkg_inc "${ASCEND_HOME_PATH}"/pkg_inc/hcomm \
             "${ASCEND_HOME_PATH}"/asc/impl/adv_api/detail; do
        if [ -d "${d}" ]; then
            DEP_DIRS="${DEP_DIRS} ${d}"
        fi
    done
    HAVE_ENTITY=0
    for d in ${ADV_INC#-I} ${DEP_DIRS}; do
        if [ -f "${d}/hcomm/hcomm_res_entity_defs.h" ]; then
            HAVE_ENTITY=1
            break
        fi
    done
    if [ "${HAVE_ENTITY}" -eq 0 ]; then
        ENT="$(find "${ASCEND_HOME_PATH}"/*-linux/include "${ASCEND_HOME_PATH}"/include \
                    "${ASCEND_HOME_PATH}"/*-linux/asc "${ASCEND_HOME_PATH}"/asc \
                    -type f -path '*/hcomm/hcomm_res_entity_defs.h' 2>/dev/null | head -n 1)"
        if [ -n "${ENT}" ]; then
            DEP_DIRS="${DEP_DIRS} $(dirname "$(dirname "${ENT}")")"
            echo "[INFO] found hcomm entity headers via search: $(dirname "$(dirname "${ENT}")")"
        else
            echo "[WARN] hcomm/hcomm_res_entity_defs.h not found under ${ASCEND_HOME_PATH}; compile may fail" >&2
        fi
    fi
    for d in ${DEP_DIRS}; do
        ADV_INC="${ADV_INC} -I${d}"
    done
fi

# ---------- 算子库探测（内置包 libopapi_transformer.so 优先，其次自定义包 libcust_opapi.so） ----------
OPAPI_LIBS=""
OPAPI_LDFLAGS=""
OPAPI_RPATH=""
for d in "${ASCEND_HOME_PATH}/lib64" "${ASCEND_HOME_PATH}/${ARCH_INFO}-linux/lib64"; do
    if [ -f "${d}/libopapi_transformer.so" ]; then
        OPAPI_LIBS="-lopapi_transformer"
        OPAPI_LDFLAGS="-L${d}"
        OPAPI_RPATH="-Wl,-rpath=${d}"
        break
    fi
done
if [ -z "${OPAPI_LIBS}" ]; then
    SEARCH_BASES=("${ASCEND_OPP_PATH}")
    if [ -n "${ASCEND_CUSTOM_OPP_PATH}" ]; then
        SEARCH_BASES+=("$(dirname "${ASCEND_CUSTOM_OPP_PATH%%:*}")")
    fi
    for base in "${SEARCH_BASES[@]}"; do
        for d in "${base}/vendors/"*_transformer/op_api/lib "${base}/vendors/"*/op_api/lib; do
            if [ -f "${d}/libcust_opapi.so" ]; then
                OPAPI_LIBS="-lcust_opapi"
                OPAPI_LDFLAGS="-L${d}"
                OPAPI_RPATH="-Wl,-rpath=${d}"
                break 2
            fi
        done
    done
fi
if [ -z "${OPAPI_LIBS}" ]; then
    echo "[ERROR] 未找到 libopapi_transformer.so / libcust_opapi.so。" >&2
    echo "        已搜索：${ASCEND_HOME_PATH}/lib64、${ASCEND_HOME_PATH}/${ARCH_INFO}-linux/lib64、" >&2
    echo "        ${ASCEND_OPP_PATH}/vendors/*/op_api/lib。" >&2
    echo "        请先编译并安装 bandwidth_test 算子包（参考仓库根目录 build.sh），再运行本脚本。" >&2
    exit 1
fi
echo "[INFO] opapi lib: ${OPAPI_LIBS} ${OPAPI_LDFLAGS}"

# ---------- 可选库（存在才链） ----------
# hcomm：CANN 9.3 起 MakeMultiChannelHandle 是头内联垫片，其引用的新 API 符号
# （可能为 C++ mangle 名）需链接期从 libhcomm 解析（与 torch extension elastic_buffer.py 一致）
# unified_dlog：垫片内 ASC_CPU_LOG_INFO 依赖 CheckLogLevel（libunified_dlog.so），该库可能位于
# arch 目录的上一级 lib64（cann/lib64），需附带 -L 该目录
OPTIONAL_LIBS=""
OPT_LIB_DIRS=("${RUNTIME_LIB_DIRS[@]}" "$(dirname "${ASCEND_HOME_PATH}")/lib64" "${ASCEND_OPP_PATH}/lib64")
for lib in c_sec nnopbase hccl_fwk hcomm unified_dlog; do
    for d in "${OPT_LIB_DIRS[@]}"; do
        if [ -f "${d}/lib${lib}.so" ]; then
            OPTIONAL_LIBS="${OPTIONAL_LIBS} -L${d} -l${lib}"
            break
        fi
    done
done

# ---------- 编译（避免多个 rank 进程并发编译同一二进制，先编译一次） ----------
# 运行库（libascendcl/libhccl 等）按布局取 RUNTIME_LIB_DIRS，存在才加 -L/rpath
RUNTIME_LDFLAGS=""
RUNTIME_RPATH=""
for d in "${RUNTIME_LIB_DIRS[@]}"; do
    RUNTIME_LDFLAGS="${RUNTIME_LDFLAGS} -L${d}"
    RUNTIME_RPATH="${RUNTIME_RPATH} -Wl,-rpath=${d}"
done
echo "[INFO] compiling ${SRC} ..."
g++ -std=c++11 -O2 -pthread "${SRC}" \
    ${INC_FLAGS} ${ACLNNOP_INC} ${SRC_INC} ${ADV_INC} \
    ${OPAPI_LDFLAGS} ${RUNTIME_LDFLAGS} \
    -lascendcl -lhccl ${OPTIONAL_LIBS} -ldl \
    -Wl,--no-as-needed ${OPAPI_LIBS} -lpthread \
    ${OPAPI_RPATH} ${RUNTIME_RPATH} \
    -o "${OUT}"

echo "[INFO] build ok: ${OUT}"

# --compile-only: 只编译不运行
if [ "${1:-}" = "--compile-only" ]; then
    exit 0
fi

# ---------- 多机协议前置提示 ----------
# mte：kernel 优先使用 HCCL HcclOpParam.windowsIn[] 整通信域窗口（fullmesh_v2 形式），
#      不再依赖 rankSizePerServer == world_size；只有拿不到 HCCL context 时才回退
#      Mc2Context.epHcclBuffer_（仅本 server）。
# urma：走 Mc2Context 的通道资源，可跨机。
SERVER_NUM_VAL=1
SERVER_INDEX_VAL=0
COMM_ALG_VAL="mte"
HAS_TOPO_INFO=0
for arg in "${RUN_ARGS[@]}"; do
    case "${arg}" in
        --server_num=*) SERVER_NUM_VAL="${arg#*=}" ;;
        --server_index=*) SERVER_INDEX_VAL="${arg#*=}" ;;
        --comm_alg=*) COMM_ALG_VAL="${arg#*=}" ;;
        --cluster_file=*) HAS_TOPO_INFO=1 ;;
    esac
done
if [ -n "${BANDWIDTH_TEST_CLUSTER_FILE}" ] || [ -n "${RANK_TABLE_FILE}" ] || \
   [ -n "${HCCL_RANK_TABLE_FILE}" ]; then
    HAS_TOPO_INFO=1
fi
if [ "${SERVER_NUM_VAL}" -gt 1 ] && [ "${COMM_ALG_VAL}" = "mte" ] && [ "${HAS_TOPO_INFO}" -eq 0 ]; then
    echo "[INFO] 多机 + comm_alg=mte：host 侧 Mc2Context 已通过 GetHcclCommResource 填充全通信域" >&2
    echo "       Mc2MoeContext.epHcclBuffer_（含跨机 rank），kernel 直接使用 epHcclBuffer_ 做 MTE。" >&2
fi
# 多机建链时间较长：HCCL 默认连接超时可能不够（torch_npu 建议 >=300s）。
if [ "${SERVER_NUM_VAL}" -gt 1 ]; then
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
fi

# ---------- 每卡一进程启动 ----------
# 多机时按节点分目录，避免两机共享日志目录时 rank0..7 同名日志互相覆盖。
LOG_DIR="${SCRIPT_DIR}/logs_multi_host"
if [ "${SERVER_NUM_VAL}" -gt 1 ]; then
    LOG_DIR="${LOG_DIR}/node${SERVER_INDEX_VAL}"
fi
mkdir -p "${LOG_DIR}"

PIDS=()
FAIL=0
for ((dev = 0; dev < RANK_PER_DEV; dev++)); do
    "${OUT}" "${RUN_ARGS[@]}" --local_dev="${dev}" > "${LOG_DIR}/bandwidth_test_rank${dev}.log" 2>&1 &
    PIDS+=($!)
    echo "[INFO] launched rank process for device ${dev} (pid $!), log: ${LOG_DIR}/bandwidth_test_rank${dev}.log"
done

for pid in "${PIDS[@]}"; do
    wait "${pid}" || FAIL=1
done

# 汇总各 rank 关键输出
echo "[INFO] ---- key output of each rank ----"
for ((dev = 0; dev < RANK_PER_DEV; dev++)); do
    log="${LOG_DIR}/bandwidth_test_rank${dev}.log"
    if [ -f "${log}" ]; then
        grep -E "comm name|ClusterInfo|rankSizePerServer|golden check|precision check|stream check|ERROR|Maximum Bandwidth" "${log}" | sed "s/^/[dev${dev}] /" || true
    fi
done

# 将最终结果（mode=1 的带宽汇总表 / mode=5 的 RTT 汇总表）直接回放到终端；明细仍见各 rank 日志
if grep -q "Bandwidth Test \(Performance\|RTT\) Results" "${LOG_DIR}/bandwidth_test_rank0.log" 2>/dev/null; then
    echo "[INFO] ---- final result ----"
    sed -n '/Bandwidth Test \(Performance\|RTT\) Results/,$p' "${LOG_DIR}/bandwidth_test_rank0.log"
fi

if [ "${FAIL}" -ne 0 ]; then
    echo "[ERROR] test FAILED, check logs in ${LOG_DIR}" >&2
    exit 1
fi
echo "[INFO] test finished, logs in ${LOG_DIR}"
