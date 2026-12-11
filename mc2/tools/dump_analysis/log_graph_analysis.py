#  Copyright (c) 2025 Huawei Technologies Co., Ltd.
#  This program is free software, you can redistribute it and/or modify it under the terms and conditions of
#  CANN Open Software License Agreement Version 2.0 (the "License").
#  Please refer to the License for details. You may not use this file except in compliance with the License.
#  THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
#  INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
#  See LICENSE in the root of the software repository for the full text of the License.
#

# !
#  \file dump_analysis.py
#  \brief

import os
import sys
import csv
import re
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.NOTSET,
    format="[%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


def get_log_path(log_path_func):
    log_path_list_func = []
    for dir_path, _, filenames in os.walk(log_path_func):
        for filename in filenames:
            if filename.lower().endswith(".log"):
                full_path = os.path.abspath(os.path.join(dir_path, filename))
                log_path_list_func.append(full_path)
    return log_path_list_func


def get_graph_path(graph_path_func):
    graph_path_dict_func = {}
    pattern = re.compile(r"graph_.*_device(\d+)\.json$", re.I)
    for file in Path(graph_path_func).rglob("graph_*.json"):
        match = pattern.match(file.name)
        if match:
            num = match.group(1)
            graph_path_dict_func[num] = str(file.absolute())
    return graph_path_dict_func


def get_graph_info(graph_path_dict_func):
    graph_info_func = {}
    pattern = re.compile(r'"name"\s*:\s*["\']MoeDistribute(.*?)["\']')

    # 遍历每个文件路径
    for idx, file_path in graph_path_dict_func.items():
        current_matches = []
        # 安全读取文件
        try:
            file = Path(file_path)
            if not file.exists():
                logging.warning("file %s does not exist", file_path)
                continue

            # 读取文本（不用json.load，避免JSON结构复杂/嵌套深导致漏匹配）
            content = file.read_text(encoding="utf-8")

            # 查找所有匹配项
            matches = pattern.findall(content)
            current_matches = matches

        except Exception as e:
            logging.error("error processing file %s: %s", file_path, str(e))
            graph_info_func[idx] = current_matches
            continue

        # 存入结果
        graph_info_func[idx] = current_matches

    return graph_info_func


def compare_graph_info(graph_info_func):
    # 获取所有卡号列表
    card_ids = list(graph_info_func.keys())

    for idx_a, card_a in enumerate(card_ids):
        list_a = graph_info_func[card_a]

        # 从下一个开始，避免重复对比
        for _, card_b in enumerate(card_ids[idx_a + 1 :], start=idx_a + 1):
            list_b = graph_info_func[card_b]

            logging.info(
                "Start comparing the operator execution order and counts of card %s <-> card %s",
                card_a,
                card_b,
            )

            if list_a == list_b:
                logging.info(
                    "card %s <-> card %s are fully identical (same order + content + count)",
                    card_a,
                    card_b,
                )
            elif sorted(list_a) == sorted(list_b):
                logging.error(
                    "card %s <-> card %s have different operator execution orders, but the same execution counts",
                    card_a,
                    card_b,
                )
            else:
                logging.error(
                    "card %s <-> card %s have different operator execution counts",
                    card_a,
                    card_b,
                )


def get_plog_error(log_path_list_func):
    # 新增ras_code存储键
    result = {
        "error1": [],
        "error2": [],
        "error3": [],
        "error4": [],
        "ras_code_0x81b18603": [],
    }

    # 遍历所有日志文件
    for log_path in log_path_list_func:
        try:
            # 读取日志（通用编码，避免乱码）
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
            # 逐行匹配
            classify_error_lines(lines, result)

        except Exception as e:
            logging.error("failed to read file %s, reason: %s", log_path, str(e))
            continue

    return result


def classify_error_lines(lines, result):
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # 全日志全量检索ras_code，不受ERROR行限制
        if "ras_code=0x81b18603" in line:
            result["ras_code_0x81b18603"].append(line)

        # 提前过滤非ERROR行，减少嵌套
        if "[ERROR]" not in line:
            continue

        # 按规则分类
        if "0x800000" in line:
            result["error1"].append(line)
        if "GE" in line:
            result["error2"].append(line)
        if "Aicore kernel execute failed" in line:
            result["error3"].append(line)
        if "Error happened, origin_op_name" in line:
            result["error4"].append(line)


def print_error_result(result):
    # 正则定义
    patterns_error3 = {
        "device_id": re.compile(r"device_id=(\w+)"),
        "stream_id": re.compile(r"stream_id=(\w+)"),
        "report_stream_id": re.compile(r"report_stream_id=(\w+)"),
        "task_id": re.compile(r"task_id=(\w+)"),
        "kernel_name": re.compile(r"fault kernel_name=(\w+)"),
    }
    patterns_error4 = {
        "origin_op_name": re.compile(r"origin_op_name\s+\[([^\]]+)\]"),
        "task_id": re.compile(r"task_id\s*(\d+)"),
        "stream_id": re.compile(r"stream_id\s*(\d+)"),
    }

    # error1 处理
    error1_count = len(result.get("error1", []))
    if error1_count > 0:
        logging.info(
            "bus error detected: 0x800000 error: %d occurrence(s)", error1_count
        )

    # error2 处理
    error2_count = len(result.get("error2", []))
    if error2_count > 0:
        logging.info(
            "GE error detected: %d, please visit the URL below and search for GE Errors to find the error details and solutions: "
            "https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/index/index.html",
            error2_count,
        )
    # error3 / error4 交给子函数处理
    error3_dict_func = handle_error3(result, patterns_error3)
    handle_error4(result, patterns_error4)
    # 调用ras_code独立打印函数，同级摆放
    handle_ras_code(result)

    return error3_dict_func


def handle_error3(result, patterns_error3):
    error3_list = result.get("error3", [])
    error3_count = len(error3_list)
    error3_dict_func = {}

    if error3_count > 0:
        logging.info(
            "Aicore kernel execute failed errors detected: %d, details of the first 10 errors below",
            error3_count,
        )

        for _, line in enumerate(error3_list[:10], 1):
            fields = {}
            for key, pattern in patterns_error3.items():
                match = pattern.search(line)
                fields[key] = match.group(1) if match else "NA"

            logging.error(
                "device_id=%s,stream_id=%s,report_id=%s,task_id=%s,failed kernel:%s",
                fields.get("device_id", "NA"),
                fields.get("stream_id", "NA"),
                fields.get("report_stream_id", "NA"),
                fields.get("task_id", "NA"),
                fields.get("kernel_name", "NA"),
            )

            dev_id = fields.get("device_id", "unknown")
            kernel_name = fields.get("kernel_name", "unknown")
            if dev_id not in error3_dict_func:
                error3_dict_func[dev_id] = []
            error3_dict_func[dev_id].append(kernel_name)
    return error3_dict_func


def handle_error4(result, patterns_error4):
    error4_list = result.get("error4", [])
    error4_count = len(error4_list)

    if error4_count > 0:
        logging.info(
            "Error happened, origin_op_name errors detected: %d, details of the first 10 errors below",
            error4_count,
        )

        for _, line in enumerate(error4_list[:10], 1):
            fields = {}
            for key, pattern in patterns_error4.items():
                match = pattern.search(line)
                fields[key] = match.group(1) if match else "NA"

            logging.error(
                "stream_id=%s,task_id=%s,failed operator and execution count:%s",
                fields.get("stream_id", "NA"),
                fields.get("task_id", "NA"),
                fields.get("origin_op_name", "NA"),
            )


# 独立ras_code打印函数
def handle_ras_code(result):
    ras_list = result.get("ras_code_0x81b18603", [])
    total_cnt = len(ras_list)
    if total_cnt > 0:
        logging.info(
            "ras_code=0x81b18603 matches detected across all logs: %d, this type of error usually indicates a UB link problem, the first 10 entries below",
            total_cnt,
        )
        # 控制台仅展示前10条
        for idx, content in enumerate(ras_list[:10], 1):
            logging.info("[%d] %s", idx, content)


def check_error3_kernel(error3_dict_func):
    # 允许的算子白名单
    allowed_kernels = {"dispatch", "combine"}
    logging.info(
        "Start checking whether all cards failed on the dispatch or combine operator"
    )
    has_error = False
    for device_id, kernel_list in error3_dict_func.items():
        for kernel in kernel_list:
            if kernel == "NA":
                continue
            # 只要 kernel 包含 白名单任意一个关键字，就合法
            if not any(key in kernel for key in allowed_kernels):
                logging.error(
                    "card %s did not fail on the dispatch or combine operator, it failed on the %s operator",
                    device_id,
                    kernel,
                )
                has_error = True
    if not has_error:
        logging.info("all cards failed on the dispatch or combine operator")


def dict_to_csv(error_dict_func):
    name_mapping = {
        "error1": "总线错误",
        "error2": "GE Errors",
        "error3": "Aicore kernel execute failed类报错",
        "error4": "Error happened, origin_op_name类报错",
        "ras_code_0x81b18603": "全日志匹配ras_code=0x81b18603记录,通常为UB链路问题",
    }

    # 过滤空列表 + 映射名称
    filtered_rows = []
    for key, err_list in error_dict_func.items():
        if err_list:  # 只保留非空列表
            display_name = name_mapping.get(key, key)  # 找不到映射就用原名
            # 每条错误单独一行，两列：错误类型 + 错误信息
            for msg in err_list:
                filtered_rows.append([display_name, msg])

    # 全部为空：打印提示
    if not filtered_rows:
        logging.info("all error types are empty, not writing errors_plog.csv")
        return

    # 写入CSV
    with open("errors_plog.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["错误类型", "错误信息"])
        writer.writerows(filtered_rows)
    logging.info(
        "all error types detected in the plog logs have been written to errors_plog.csv"
    )


if __name__ == "__main__":
    log_path = sys.argv[1]
    graph_path = sys.argv[2]
    log_path_list = []
    graph_path_dict = {}
    graph_info = {}
    error3_dict = {}
    if log_path != "NA":
        logging.info("Start error log analysis")
        log_path_list = get_log_path(log_path)
        if log_path_list != []:
            error_dict = get_plog_error(log_path_list)
            error3_dict = print_error_result(error_dict)
            check_error3_kernel(error3_dict)
            dict_to_csv(error_dict)
            logging.info("error log analysis completed")
        else:
            logging.warning("no plog logs found under the specified path")
    if graph_path != "NA":
        logging.info("Start graph file analysis")
        graph_path_dict = get_graph_path(graph_path)
        if graph_path_dict != {}:
            for num, path in graph_path_dict.items():
                logging.info("card %s graph file: %s", num, path)
            graph_info = get_graph_info(graph_path_dict)
            compare_graph_info(graph_info)
            logging.info("graph file analysis completed")
        else:
            logging.warning("no graph files found under the specified path")
