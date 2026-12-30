#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""ATK ST 用例静态检查工具。

两种用法:
1. 静态检查:
     tar tf single.tar.gz | sed 's|...|op名|' \
       | python3 atk_check.py -p <repo_path> --ops -
   single.tar.gz 即算子清单, 据此在仓库中定位 ST 用例并校验; 任一失败以非 0 退出。
2. 单文件 json 校验:
     python3 atk_check.py --json-file <case.json>
   校验通过时打印用例 id 数(不换行, 便于 shell 捕获), 失败以非 0 退出。
"""

import argparse
import json
import logging
import os
import re
import sys

CHIP_LIST = ["atk", "arch22", "arch35"]
MAX_CASES_PER_FILE = 300
WARN_CASES_PER_OP = 600


# ---------------------------------------------------------------------------
# json 用例读取与校验
# ---------------------------------------------------------------------------
class DuplicateIdError(Exception):
    """Exception raised when duplicate IDs are found in JSON data."""

    def __init__(self, duplicates):
        self.duplicates = duplicates
        super().__init__(self._format_message())

    def _format_message(self):
        message = ["Duplicate IDs found:"]
        for id_val, locations in self.duplicates.items():
            message.append(f"- ID '{id_val}' appears {len(locations)} times:")
            for loc in locations:
                message.append(f"  - {loc}")
        return "\n".join(message)


def read_json_file(file_path):
    """Read local JSON file, raise ValueError on missing/invalid file"""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data, data[0].get("aclnn_name")
    except FileNotFoundError:
        raise ValueError(f"File '{file_path}' not found")
    except json.JSONDecodeError as e:
        raise ValueError(f"File '{file_path}' is not a valid JSON: {e}")


def find_duplicate_ids(data):
    """Find duplicate IDs in JSON data and return total ID count"""
    all_ids = set()
    duplicate_ids = {}

    def process_item(item, path):
        if isinstance(item, dict):
            if "id" in item:
                id_value = item["id"]
                location = f"Element at {path}"
                if id_value in all_ids:
                    if id_value not in duplicate_ids:
                        duplicate_ids[id_value] = [location]
                    else:
                        duplicate_ids[id_value].append(location)
                else:
                    all_ids.add(id_value)
            for key, value in item.items():
                new_path = f"{path}/{key}" if path else key
                process_item(value, new_path)
        elif isinstance(item, list):
            for index, value in enumerate(item):
                new_path = f"{path}[{index}]" if path else f"[{index}]"
                process_item(value, new_path)

    process_item(data, "")

    if duplicate_ids:
        raise DuplicateIdError(duplicate_ids)

    return len(all_ids)


def check_json_file(json_file):
    """--json-file 模式: 校验单个用例 json, 打印 id 数"""
    try:
        data, _ = read_json_file(json_file)
        id_count = find_duplicate_ids(data)
        print(id_count, end="")  # 输出ID数量且不换行，便于shell捕获
        sys.exit(0)
    except (ValueError, DuplicateIdError) as e:
        print(f"ERROR 1: {e}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# op 名 → st 目录(从 single.tar.gz 里拆出来的算子名直接 glob repo)
# ---------------------------------------------------------------------------
def resolve_st_dirs_from_ops(repo_path, op_names):
    """给 op 名列表，返回 st 目录绝对路径集合。
    ST 目录约定为 <domain>/<op>/tests/st。
    """
    st_dirs = set()
    domains = [
        d for d in os.listdir(repo_path) if os.path.isdir(os.path.join(repo_path, d))
    ]
    for op in op_names:
        for domain in domains:
            st_path = os.path.join(repo_path, domain, op, "tests", "st")
            if os.path.isdir(st_path):
                st_dirs.add(st_path)
                logging.info(f"found st cases: {st_path}")
    return st_dirs


# ---------------------------------------------------------------------------
# 静态检查
# ---------------------------------------------------------------------------
def _is_atk_case(name):
    """ops-transformer 的 ATK JSON 命名有 atk_xxx / arch22_atk_xxx 等形式，
    也有放在 atk_regression 目录下的 legacy_xxx.json；统一以文件名/目录里的
    atk 标识识别 ATK 用例，yaml/README/helper py 等非 ATK 资料不参与校验。
    """
    return name.endswith(".json") and "atk" in name.lower()


def check_st_case_dir(st_path):
    """检查单个算子的 st 目录，返回扣分(0 为通过)。

    ops-transformer 的 ST 目录同时包含 TTK CSV、executor helper、README、YAML
    等资料，这里只校验 ATK 用例 JSON（重复 ID、JSON 合法性与单文件用例数）。
    """
    flag = 0
    op_name = st_path.replace("\\", "/").split("/")[-3]
    if (
        op_name in ["common", "foreach_utils"]
        or "_common" in op_name
        or "/3rd/" in st_path
    ):
        return flag
    logging.info(f"start checking {op_name} cases in {st_path}")
    total_case = 0
    for folder, _, cases in os.walk(st_path):
        for case in sorted(cases):
            case_path = os.path.join(folder, case)
            rel_path = os.path.relpath(case_path, st_path).replace("\\", "/")
            if not _is_atk_case(rel_path):
                continue
            try:
                data, aclnn_name = read_json_file(case_path)
                if not isinstance(data, list) or not data:
                    raise ValueError("case JSON must be a non-empty list")
                id_count = find_duplicate_ids(data)
            except (ValueError, DuplicateIdError) as e:
                logging.error(f"[CHECK_FILES] {case_path} is invalid: {e}")
                flag -= 1
                continue
            total_case += id_count
            if id_count > MAX_CASES_PER_FILE:
                logging.error(f"{case_path} has too much cases (>{MAX_CASES_PER_FILE})")
                flag -= 1
    if total_case > WARN_CASES_PER_OP:
        logging.warning(f"[CHECK_FILES] {op_name} has {total_case} cases, please check")
    return flag


def get_module_categories(repo_path):
    """读取 ops-transformer 的顶层算子分类，读取失败时使用仓库默认值。"""
    default = [
        "mc2",
        "engram",
        "attention",
        "moe",
        "ffn",
        "mhc",
        "posembedding",
        "gmm",
        "mamba",
    ]
    cmake = os.path.join(repo_path, "CMakeLists.txt")
    try:
        with open(cmake, "r", encoding="utf-8", errors="ignore") as fp:
            text = fp.read()
        match = re.search(r'set\(ASCEND_ALL_MODULE_NAME\s+"([^"]+)"', text)
        if match:
            cats = [c for c in re.split(r"[;\s]+", match.group(1)) if c]
            cats = [c for c in cats if os.path.isdir(os.path.join(repo_path, c))]
            if cats:
                return cats
    except OSError:
        pass
    return [c for c in default if os.path.isdir(os.path.join(repo_path, c))]


def resolve_ops_from_pr_filelist(repo_path, pr_filelist):
    """从 pr_filelist 提取本次 PR 改动涉及的顶层主仓算子名（去重、保序）。"""
    categories = set(get_module_categories(repo_path))
    ops = []
    seen = set()
    with open(pr_filelist, "r", encoding="utf-8-sig", errors="ignore") as fp:
        for raw in fp:
            path = re.sub(r"^[MADRC]\t", "", raw.strip())
            if not path or path.startswith("#"):
                continue
            parts = path.replace("\\", "/").lstrip("./").split("/")
            if len(parts) < 2 or parts[0] not in categories or parts[1] == "common":
                continue
            op = parts[1]
            if op in seen:
                continue
            if not os.path.isdir(os.path.join(repo_path, parts[0], op)):
                continue
            seen.add(op)
            ops.append(op)
    return ops


def run_static_check(repo_path, op_names):
    st_dirs = resolve_st_dirs_from_ops(repo_path, op_names)
    if not st_dirs:
        logging.info("no related ST cases, nothing to check")
        return
    check_score = 0
    for st_path in sorted(st_dirs):
        check_score += check_st_case_dir(st_path)
    if check_score < 0:
        sys.exit(
            "ERROR 1: check files failed, please see the error log with [CHECK_FILES] above"
        )
    logging.info("all static checks passed")


def init_args():
    parser = argparse.ArgumentParser(
        description="Static check of aclnn ST cases related to PR diff"
    )
    parser.add_argument(
        "--json-file", help="validate a single case json and print its id count"
    )
    parser.add_argument("-p", "--repo_path", help="the path of the ops repo")
    # op 名来源: stdin("-"), 直接文件路径, 或逗号分隔字符串
    parser.add_argument("--ops", help='op name list from single.tar.gz, "-" for stdin')
    parser.add_argument(
        "-ll",
        "--log_level",
        default="info",
        choices=["info", "debug"],
        help="log level, default: info",
    )
    parser.add_argument(
        "--pr-filelist",
        help="print mainline op names changed by this PR file list (one per line)",
    )
    return parser


if __name__ == "__main__":
    args = init_args().parse_args()
    if args.json_file:
        check_json_file(args.json_file)
    if args.pr_filelist:
        if not args.repo_path:
            init_args().error("-p/--repo_path is required with --pr-filelist")
        for op in resolve_ops_from_pr_filelist(
            os.path.abspath(args.repo_path), args.pr_filelist
        ):
            print(op)
        sys.exit(0)

    logging.basicConfig(
        level=logging.DEBUG if args.log_level == "debug" else logging.INFO,
        format="[%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
    )
    if not args.repo_path or not args.ops:
        init_args().error("-p/--repo_path and --ops are required in static check mode")

    op_names = []
    if args.ops == "-":
        op_names = [line.strip() for line in sys.stdin if line.strip()]
    elif os.path.isfile(args.ops):
        with open(args.ops) as f:
            op_names = [line.strip() for line in f if line.strip()]
    else:
        op_names = [s.strip() for s in args.ops.split(",") if s.strip()]

    run_static_check(os.path.abspath(args.repo_path), op_names)
