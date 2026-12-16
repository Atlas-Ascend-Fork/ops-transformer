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
#
# op_validator.sh - 算子名称(--ops)校验库
#
# 独立可被 source 的 bash 库:
#   build_valid_op_set <repo_root> <include_experimental> : 按 CMake 入口扫描合法算子名
#   validate_op_list <list>                               : 校验逗号/分号分隔的算子列表
#   build_torch_extension_set <repo_root> <include_experimental>
#                                                         : 按 torch_extension/ 目录扫描
#   validate_torch_extension_list <list>                  : 校验 torch_extension 算子列表
#   get_op_suggestions <op>                               : 为非法算子名输出候选建议
#
# 扫描与 CMake 收集入口对齐, 集合取超集(宁宽勿拒):
#   attention/mhc/mamba                 直接子目录, 三标记(CMakeLists / op_host / op_dsl), 不递归 tests
#   moe/ffn/mc2/engram/posembedding/gmm **/op_(host|dsl)/CMakeLists.txt, 另加直接子目录自身 CMakeLists.txt
#   examples                            examples/<name> 与 examples/mc2/<name>
#   experimental                        仅 --experimental 时纳入; attention 走直接子目录, 其余递归
#   common 等目录名保留, attention 的 IN_LIST 同样会命中 attention/common
#
# 使用示例(build.sh 中):
#   source "${CURRENT_DIR}/scripts/util/op_validator.sh"
#   build_valid_op_set "${CURRENT_DIR}" "${ENABLE_EXPERIMENTAL}"
#   if ! validate_op_list "${ascend_op_name}"; then
#       echo "[ERROR] Invalid operators: ${INVALID_OP_ITEMS}"
#       exit 1
#   fi
#
# 注意:
#   - source 时不执行逻辑, 不调用 exit(), 不改调用方 shell 选项; 实现兼容 set -e / set -u / pipefail
#   - 校验通过时 NORMALIZED_OP_LIST 为去掉项内空白后的名单, 供调用方传给 CMake
#   - 副作用仅限 INVALID_OP_ITEMS、NORMALIZED_OP_LIST 与合法集合变量

# validate_op_list 失败时置为全部非法项(逗号分隔, 空项为 <empty>)
# shellcheck disable=SC2034 # 由 source 方读取
INVALID_OP_ITEMS=""
# shellcheck disable=SC2034 # 由 source 方读取
NORMALIZED_OP_LIST=""

# build_valid_op_set 填充; EXPERIMENTAL_OP_LIST 在未开 --experimental 时只用于建议
# shellcheck disable=SC2034
VALID_OP_LIST=()
# shellcheck disable=SC2034
EXPERIMENTAL_OP_LIST=()

# 与上方四条入口一一对应
OP_DIRECT_MODULES=(attention mhc mamba)
OP_RECURSIVE_MODULES=(moe ffn mc2 engram posembedding gmm)
OP_EXAMPLES_ROOT="examples"
OP_EXAMPLES_MC2_ROOT="examples/mc2"
OP_EXPERIMENTAL_DIRECT_MODULE="experimental/attention"
# 与 torch_extension/setup.py 的 _COMMON_TORCH_EXTENSION_ALIASES 一致:
# 这些名字自身无 torch_extension/ 目录, 实现在 mc2/common/torch_extension, 选中即打包 common
OP_TORCH_COMMON_ALIASES=(
    moe_ep_combine moe_ep_combine_epilogue moe_ep_dispatch moe_ep_dispatch_epilogue
    engram_fetch engram_fetch_wait engram_fetch_grad elasticbuffer elastic_buffer
)

# 直接子目录三标记: 自身 CMakeLists.txt, 或 op_host / op_dsl 下的 CMakeLists.txt
op_direct_child_is_valid() {
    local child_dir="$1"
    [[ -f "${child_dir}/CMakeLists.txt" ]] && return 0
    [[ -f "${child_dir}/op_host/CMakeLists.txt" ]] && return 0
    [[ -f "${child_dir}/op_dsl/CMakeLists.txt" ]] && return 0
    return 1
}

# 任意深度的 op_host/op_dsl; 目录内没有 CMakeLists.txt 的不收录(如 mc2/common/op_host)
collect_recursive_op_names() {
    local scan_root="$1"
    local op_dir
    [[ -d "${scan_root}" ]] || return 0
    while IFS= read -r op_dir; do
        if [[ -f "${op_dir}/CMakeLists.txt" ]]; then
            basename "$(dirname "${op_dir}")"
        fi
    done < <(find "${scan_root}" -type d \( -name op_host -o -name op_dsl \) 2>/dev/null)
    return 0
}

# experimental/attention 直接子目录(含仅有自身 CMakeLists.txt 的名字) ∪ 其余子树递归
op_collect_experimental_names() {
    local repo_root="$1" child names=""
    for child in "${repo_root}/${OP_EXPERIMENTAL_DIRECT_MODULE}"/*/; do
        [[ -d "${child}" ]] || continue
        if op_direct_child_is_valid "${child}"; then
            names+="$(basename "${child}")"$'\n'
        fi
    done
    names+="$(collect_recursive_op_names "${repo_root}/experimental")"$'\n'
    printf '%s' "${names}"
    return 0
}

# 填充 VALID_OP_LIST 与 EXPERIMENTAL_OP_LIST。$2 为 TRUE 时把 experimental 并入合法集合。
build_valid_op_set() {
    local repo_root="${1:-.}"
    local include_experimental="${2:-FALSE}"
    local root child collected=""

    VALID_OP_LIST=()
    EXPERIMENTAL_OP_LIST=()

    # 直接子目录, 不进入 <op>/tests
    for root in "${OP_DIRECT_MODULES[@]}"; do
        for child in "${repo_root}/${root}"/*/; do
            [[ -d "${child}" ]] || continue
            if op_direct_child_is_valid "${child}"; then
                collected+="$(basename "${child}")"$'\n'
            fi
        done
    done

    # 递归 op_host/op_dsl, 再补直接子目录自身 CMakeLists.txt(moe_init_routing_v2 无 op_host)
    for root in "${OP_RECURSIVE_MODULES[@]}"; do
        collected+="$(collect_recursive_op_names "${repo_root}/${root}")"$'\n'
        for child in "${repo_root}/${root}"/*/; do
            [[ -d "${child}" ]] || continue
            if [[ -f "${child}/CMakeLists.txt" ]]; then
                collected+="$(basename "${child}")"$'\n'
            fi
        done
    done

    # examples/<name> 与 examples/mc2/<name>
    for child in "${repo_root}/${OP_EXAMPLES_ROOT}"/*/ "${repo_root}/${OP_EXAMPLES_MC2_ROOT}"/*/; do
        [[ -d "${child}" ]] || continue
        if op_direct_child_is_valid "${child}"; then
            collected+="$(basename "${child}")"$'\n'
        fi
    done

    local experimental_names=""
    experimental_names="$(op_collect_experimental_names "${repo_root}")"
    if [[ "${include_experimental}" == "TRUE" ]]; then
        collected+="${experimental_names}"
    fi
    # sed 在没有非空行时仍返回 0，避免 grep 无匹配在 set -e -o pipefail 下静默退出
    VALID_OP_LIST=($(printf '%s' "${collected}" | sed '/^$/d' | sort -u))
    EXPERIMENTAL_OP_LIST=($(printf '%s' "${experimental_names}" | sed '/^$/d' | sort -u))
    return 0
}

# 失败时写入 INVALID_OP_ITEMS。特殊项对齐 config.cmake / func.cmake:
#   整段恰为 all/ALL 放行, 混在列表里的 all 非法
#   仅有一个开头的 __asc_device__/__dsl_device__ 时，标记整个旧式批次
#   混合批次的标记及 __asc_op__/__dsl_op__ 仅修饰紧随其后的算子和分片号
#   <count>-<index> 只允许紧跟一个合法算子名
#   空项记为 <empty>
# 通过时 NORMALIZED_OP_LIST 是裁掉每项空白后的逗号名单
validate_op_list() {
    local raw="${1:-}"
    local trimmed="" item="" normalized="" invalid="" accepted=""
    local prev_is_valid_op=0 is_first_item=1 backend_marker="" dsl_group_required=0 prev_op=""
    local backend_pattern='__(asc|dsl)_(device|op)__'
    local later_backend_pattern="[,;][[:space:]]*${backend_pattern}[[:space:]]*([,;]|$)"

    INVALID_OP_ITEMS=""
    NORMALIZED_OP_LIST=""

    trimmed="${raw#"${raw%%[![:space:]]*}"}"
    trimmed="${trimmed%"${trimmed##*[![:space:]]}"}"

    if [[ -z "${trimmed}" ]]; then
        return 1
    fi

    # 仅整段 all/ALL, 与 CMake 的整体特判一致
    if [[ "${trimmed}" == "all" || "${trimmed}" == "ALL" ]]; then
        NORMALIZED_OP_LIST="${trimmed}"
        return 0
    fi

    normalized="${trimmed//[;,]/$'\n'}"

    while IFS= read -r item; do
        item="${item#"${item%%[![:space:]]*}"}"
        item="${item%"${item##*[![:space:]]}"}"

        if [[ "${dsl_group_required}" -eq 1 && ! "${item}" =~ ^[1-9][0-9]*-[0-9]+$ ]]; then
            invalid="${invalid:+${invalid}, }${prev_op} (missing DSL shard)"
            dsl_group_required=0
        fi
        if [[ "${item}" =~ ^${backend_pattern}$ ]]; then
            if [[ -n "${backend_marker}" ]]; then
                invalid="${invalid:+${invalid}, }${backend_marker}"
            fi
            backend_marker="${item}"
            if [[ "${is_first_item}" -eq 1 && "${item}" == *_device__ &&
                ! "${trimmed}" =~ ${later_backend_pattern} ]]; then
                backend_marker="legacy:${item}"
            fi
            accepted="${accepted:+${accepted},}${item}"
            is_first_item=0
            prev_is_valid_op=0
            continue
        fi
        is_first_item=0

        if [[ -z "${item}" ]]; then
            invalid="${invalid:+${invalid}, }<empty>"
            prev_is_valid_op=0
            continue
        fi

        # 分片号必须跟在合法算子名后面
        if [[ "${item}" =~ ^([1-9][0-9]*)-([0-9]+)$ ]]; then
            if [[ "${prev_is_valid_op}" -eq 1 ]]; then
                accepted="${accepted:+${accepted},}${item}"
                prev_is_valid_op=0
                dsl_group_required=0
                continue
            fi
            invalid="${invalid:+${invalid}, }${item}"
            prev_is_valid_op=0
            continue
        fi

        if op_is_valid "${item}"; then
            accepted="${accepted:+${accepted},}${item}"
            prev_is_valid_op=1
            prev_op="${item}"
            if [[ "${backend_marker}" == "__dsl_op__" || "${backend_marker}" == "__dsl_device__" ]]; then
                dsl_group_required=1
            fi
            backend_marker=""
        else
            invalid="${invalid:+${invalid}, }${item}"
            prev_is_valid_op=0
        fi
    done <<<"${normalized}"

    if [[ -n "${backend_marker}" ]]; then
        invalid="${invalid:+${invalid}, }${backend_marker#legacy:}"
    fi
    if [[ "${dsl_group_required}" -eq 1 ]]; then
        invalid="${invalid:+${invalid}, }${prev_op} (missing DSL shard)"
    fi
    if [[ -n "${invalid}" ]]; then
        INVALID_OP_ITEMS="${invalid}"
        return 1
    fi
    NORMALIZED_OP_LIST="${accepted}"
    return 0
}

# 大小写敏感的精确匹配, 与 CMake IN_LIST 一致
op_is_valid() {
    local op="${1:-}"
    local item

    op="${op#"${op%%[![:space:]]*}"}"
    op="${op%"${op##*[![:space:]]}"}"

    if [[ -z "${op}" ]]; then
        return 1
    fi

    for item in ${VALID_OP_LIST[@]+"${VALID_OP_LIST[@]}"}; do
        if [[ "${item}" == "${op}" ]]; then
            return 0
        fi
    done
    return 1
}

# 与 torch_extension/setup.py 相同的两层/三层目录:
#   <模块>/<名字>/torch_extension
#   <模块>/<子模块>/<名字>/torch_extension
# --experimental 打开时只收 experimental/, 关闭时不收。experimental 名字始终记入 EXPERIMENTAL_OP_LIST。
build_torch_extension_set() {
    local repo_root="${1:-.}"
    local include_experimental="${2:-FALSE}"
    local cat_path cat name sub_path op_path op_name
    local is_experimental collected="" experimental_names=""

    VALID_OP_LIST=()
    EXPERIMENTAL_OP_LIST=()

    for cat_path in "${repo_root}"/*/; do
        [[ -d "${cat_path}" ]] || continue
        cat="$(basename "${cat_path}")"
        [[ "${cat}" == .* || "${cat}" == _* ]] && continue
        is_experimental=0
        [[ "${cat}" == "experimental" ]] && is_experimental=1

        for sub_path in "${cat_path}"*/; do
            [[ -d "${sub_path}" ]] || continue
            name="$(basename "${sub_path}")"
            if [[ -d "${sub_path}/torch_extension" ]]; then
                if [[ "${is_experimental}" -eq 1 ]]; then
                    experimental_names+="${name}"$'\n'
                else
                    collected+="${name}"$'\n'
                fi
                continue
            fi
            for op_path in "${sub_path}"*/; do
                [[ -d "${op_path}" ]] || continue
                if [[ -d "${op_path}/torch_extension" ]]; then
                    op_name="$(basename "${op_path}")"
                    if [[ "${is_experimental}" -eq 1 ]]; then
                        experimental_names+="${op_name}"$'\n'
                    else
                        collected+="${op_name}"$'\n'
                    fi
                fi
            done
        done
    done

    # setup.py 打开 experimental 后不再收集正式目录
    if [[ "${include_experimental}" == "TRUE" ]]; then
        collected="${experimental_names}"
    else
        # 别名只在正式场景有效(experimental 场景不收集 mc2/common)
        local alias_name
        for alias_name in "${OP_TORCH_COMMON_ALIASES[@]}"; do
            collected+="${alias_name}"$'\n'
        done
    fi
    # sed 在没有非空行时仍返回 0，避免 grep 无匹配在 set -e -o pipefail 下静默退出
    VALID_OP_LIST=($(printf '%s' "${collected}" | sed '/^$/d' | sort -u))
    EXPERIMENTAL_OP_LIST=($(printf '%s' "${experimental_names}" | sed '/^$/d' | sort -u))
    return 0
}

# torch_extension 只认目录名。空项拒绝; 通过时 NORMALIZED_OP_LIST 为逗号名单。
validate_torch_extension_list() {
    local raw="${1:-}"
    local trimmed="" item="" normalized="" invalid="" accepted=""

    INVALID_OP_ITEMS=""
    NORMALIZED_OP_LIST=""

    trimmed="${raw#"${raw%%[![:space:]]*}"}"
    trimmed="${trimmed%"${trimmed##*[![:space:]]}"}"
    if [[ -z "${trimmed}" ]]; then
        return 1
    fi

    normalized="${trimmed//[;,]/$'\n'}"
    while IFS= read -r item; do
        item="${item#"${item%%[![:space:]]*}"}"
        item="${item%"${item##*[![:space:]]}"}"
        if [[ -z "${item}" ]]; then
            invalid="${invalid:+${invalid}, }<empty>"
            continue
        fi
        if op_is_valid "${item}"; then
            accepted="${accepted:+${accepted},}${item}"
        else
            invalid="${invalid:+${invalid}, }${item}"
        fi
    done <<<"${normalized}"

    if [[ -n "${invalid}" ]]; then
        # shellcheck disable=SC2034
        INVALID_OP_ITEMS="${invalid}"
        return 1
    fi
    NORMALIZED_OP_LIST="${accepted}"
    return 0
}

# 每行一条候选, 默认 3 条。大小写不敏感: 公共前缀不少于 3 分, 子串再加 2 分。
# 名字只存在于 experimental 时追加 "(requires --experimental)"。
get_op_suggestions() {
    local target="${1:-}"
    local max_count="${2:-3}"
    local item lc_item lc_target scored=""

    target="${target#"${target%%[![:space:]]*}"}"
    target="${target%"${target##*[![:space:]]}"}"
    if [[ -z "${target}" ]]; then
        return 0
    fi
    lc_target="${target,,}"

    for item in ${VALID_OP_LIST[@]+"${VALID_OP_LIST[@]}"}; do
        if [[ "${item}" == "${target}" ]]; then
            continue
        fi
        lc_item="${item,,}"
        local score=0 prefix=0
        local max_prefix=${#lc_item}
        [[ "${max_prefix}" -gt "${#lc_target}" ]] && max_prefix=${#lc_target}
        while [[ "${prefix}" -lt "${max_prefix}" ]] && [[ "${lc_item:${prefix}:1}" == "${lc_target:${prefix}:1}" ]]; do
            prefix=$((prefix + 1))
        done
        if [[ "${prefix}" -ge 3 ]]; then
            score=$((prefix))
            if [[ "${#item}" -ge 3 && "${#target}" -ge 3 ]]; then
                if [[ "${lc_item}" == *"${lc_target}"* || "${lc_target}" == *"${lc_item}"* ]]; then
                    score=$((score + 2))
                fi
            fi
            scored+="${score} ${item}"$'\n'
        fi
    done

    local result=""
    if [[ -n "${scored}" ]]; then
        result=$(printf '%s' "${scored}" | sort -rn | head -"${max_count}" | cut -d' ' -f2-)
    fi
    if [[ -n "${result}" ]]; then
        printf '%s\n' "${result}"
    fi

    for item in ${EXPERIMENTAL_OP_LIST[@]+"${EXPERIMENTAL_OP_LIST[@]}"}; do
        if [[ "${item}" == "${target}" ]]; then
            echo "${item} (requires --experimental)"
        fi
    done
    return 0
}
