#  Copyright (c) 2025 Huawei Technologies Co., Ltd.
#  This program is free software, you can redistribute it and/or modify it under the terms and conditions of
#  CANN Open Software License Agreement Version 2.0 (the "License").
#  Please refer to the License for details. You may not use this file except in compliance with the License.
#  THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
#  INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
#  See LICENSE in the root of the software repository for the full text of the License.
#

# !
#  \file dump_moe_ep_analysis.py
#  \brief
#

import logging
import os
import sys
from dataclasses import dataclass, field

import numpy as np
from openpyxl import Workbook

logging.basicConfig(
    level=logging.NOTSET,
    format="[%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)


# Metadata 区固定大小 64KiB, 有效结构体 <=512B, 剩余保留
METADATA_SIZE = 64 * 1024
# Metadata 中 11 个 uint32 字段名, 按结构体偏移顺序排列
METADATA_FIELD_NAMES = [
    "layoutVersion",
    "nmt",
    "topK",
    "hidden",
    "epWorldSize",
    "localExpertNum",
    "aivNum",
    "commAlg",
    "networkMode",
    "serverNum",
    "rankNumPerServer",
]
# Metadata 中 6 个固定 Region 的名称
REGION_COUNT = 6
REGION_NAMES = [
    "PER_CORE_DIAG",
    "COUNT_NOTIFY",
    "EXPERT_COUNT",
    "DISPATCH_SLOT_STATE",
    "COMBINE_COMPLETION_STATE",
    "HYBRID_SCALEOUT_STATUS",
]
# Region 名称到 dump 文件后缀的映射, 每个 Region 单独输出一个 .bin 文件
REGION_FILE_SUFFIX = {
    "METADATA": "metadata.bin",
    "PER_CORE_DIAG": "per_core_diag.bin",
    "COUNT_NOTIFY": "count_notify.bin",
    "EXPERT_COUNT": "expert_count.bin",
    "DISPATCH_SLOT_STATE": "dispatch_slot_state.bin",
    "COMBINE_COMPLETION_STATE": "combine_completion_state.bin",
    "HYBRID_SCALEOUT_STATUS": "hybrid_scaleout_status.bin",
}
# Per-core 诊断区: 每个 512B slot 包含 4 个 MoeEpCoreDiagRecord, 每个 record 64B
# MoeEpCoreDiagRecord 布局: uint64 opCnt(8B) + uint32 runPosition(4B) + uint32 epRankId(4B) + uint32 aivId(4B) + 保留(44B)
PER_CORE_SLOT_SIZE = 512
PER_CORE_RECORD_SIZE = 64
PER_CORE_RECORDS_PER_SLOT = 4
PER_CORE_OP_NAMES = ["dispatch", "dispatch_epilogue", "combine", "combine_epilogue"]
STATE_SLOT_SIZE = 512
EXCEL_MAX_ROWS = 1048576  # Excel 单张工作表的行数上限，包含表头。
MOE_EP_COMM_ALG_SHARED_JETTY = 1
CONTEXT_MAX_RANK_SIZE = 1024
CONTEXT_SHARED_JETTY_NUM = 64
# Context 偏移和长度以 uint32 为单位; 每个 uint64 占两个元素。
CONTEXT_WINDOW_INDEX = 2
AUTO_CONTEXT_HANDLE_INDEX = CONTEXT_WINDOW_INDEX + CONTEXT_MAX_RANK_SIZE * 2
SHARED_CONTEXT_JETTY_NUM_INDEX = CONTEXT_WINDOW_INDEX + CONTEXT_MAX_RANK_SIZE * 2
SHARED_CONTEXT_HANDLE_INDEX = (
    SHARED_CONTEXT_JETTY_NUM_INDEX + 2
)  # sharedJettyNum 和 reserved 各占一个 uint32。
AUTO_CONTEXT_CHANNEL_INDEX = AUTO_CONTEXT_HANDLE_INDEX + CONTEXT_MAX_RANK_SIZE * 2
AUTO_CONTEXT_WORDS = AUTO_CONTEXT_CHANNEL_INDEX + 1
SHARED_CONTEXT_WORDS = SHARED_CONTEXT_HANDLE_INDEX + CONTEXT_SHARED_JETTY_NUM * 2


# 单卡分析结果, 封装 analyze_single_card 的返回值
@dataclass
class CardAnalysisResult:
    bs: int = 0
    core_count: int = 0
    context_data: list = field(default_factory=list)
    topk_idx_data: list = field(default_factory=list)
    per_core_data: list = field(default_factory=list)
    count_notify_data: list = field(default_factory=list)
    expert_count_data: list = field(default_factory=list)
    dispatch_state_data: list = field(default_factory=list)
    combine_state_data: list = field(default_factory=list)


# 全卡分析结果, 封装 save_to_excel 的参数
@dataclass
class AllAnalysisResult:
    all_metadata: dict = field(default_factory=dict)
    all_context: list = field(default_factory=list)
    all_topk_idx: list = field(default_factory=list)
    all_per_core: list = field(default_factory=list)
    all_count_notify: list = field(default_factory=list)
    all_expert_count: list = field(default_factory=list)
    all_dispatch_state: list = field(default_factory=list)
    all_combine_state: list = field(default_factory=list)
    card_count: int = 0
    card_ids: list = field(default_factory=list)


# 在卡目录中按后缀查找 Region 对应的 .bin 文件, 读取全部数据返回 uint8 数组
def read_region_file(target_path: str, suffix: str, log_filename: bool = False):
    for filename in os.listdir(target_path):
        if filename.endswith(suffix):
            file_path = os.path.join(target_path, filename)
            if log_filename:
                logging.info("Reading data from file %s", filename)
            with open(file_path, "rb") as f:
                return np.frombuffer(f.read(), dtype=np.uint8)
    logging.warning("File %s not found", suffix)
    return np.array([], dtype=np.uint8)


# 从 .metadata.bin 文件解析 Metadata
# 布局: 11 个 uint32 字段 + 4B 对齐填充 + 6 个 Region(各占 4 个 uint32)。
def parse_metadata(target_path: str):
    metadata_dict = {name: 0 for name in METADATA_FIELD_NAMES}
    for name in REGION_NAMES:
        metadata_dict[name] = [0, 0]
    raw = read_region_file(target_path, REGION_FILE_SUFFIX["METADATA"])
    if raw.shape[0] < 512:
        logging.warning("metadata.bin is smaller than 512 bytes, cannot parse Metadata")
        return metadata_dict, False
    metadata_raw = raw[:512].view(np.uint32)
    # 解析 11 个 uint32 字段
    for i, name in enumerate(METADATA_FIELD_NAMES):
        metadata_dict[name] = int(metadata_raw[i])
    # Region 按 uint64 的 8B 对齐, 即 uint32 起始索引向上对齐到偶数。
    region_start = (len(METADATA_FIELD_NAMES) + 1) // 2 * 2
    # 解析 6 个 Region 的 offset 和 size (每个 region: offset uint64 + size uint64 = 4 个 uint32)
    for i, name in enumerate(REGION_NAMES):
        base = region_start + i * 4
        offset = int(metadata_raw[base]) | (int(metadata_raw[base + 1]) << 32)
        size = int(metadata_raw[base + 2]) | (int(metadata_raw[base + 3]) << 32)
        metadata_dict[name] = [offset, size]
    return metadata_dict, True


# 遍历所有卡目录, 收集每张卡的 Metadata, 返回全局字典(每字段值为按卡序排列的数组)
def collect_all_metadata(card_dirs: list):
    all_metadata = {name: [] for name in METADATA_FIELD_NAMES + REGION_NAMES}
    for card_path in card_dirs:
        metadata_dict, ok = {}, False
        if os.path.isdir(card_path):
            metadata_dict, ok = parse_metadata(card_path)
        if not ok:
            logging.error(
                "Failed to parse Metadata of %s, filling with default values", card_path
            )
            for name in METADATA_FIELD_NAMES:
                all_metadata[name].append(0)
            for name in REGION_NAMES:
                all_metadata[name].append([0, 0])
            continue
        for name in METADATA_FIELD_NAMES + REGION_NAMES:
            all_metadata[name].append(metadata_dict[name])
    return all_metadata


# 打印单卡 Metadata
def print_card_metadata(card_num: int, card_metadata: dict):
    logging.info("===== Card %d Metadata =====", card_num)
    for name in METADATA_FIELD_NAMES + REGION_NAMES:
        logging.info("Card %d %s: %s", card_num, name, card_metadata.get(name))
    logging.info("===== Card %d Metadata print end =====", card_num)


# 从 exception_info 解析后的 input.0.bin 中读取 context 数据
# commAlg 决定按 MoeCommContext 或 MoeSharedJettyContext 解释原始数据。
def get_context(target_path: str, comm_alg: int, ep_world_size: int):
    for filename in os.listdir(target_path):
        if "input.0" in filename and filename.endswith("bin"):
            file_path = os.path.join(target_path, filename)
            context = np.fromfile(file_path, dtype=np.int32)
            shared = comm_alg == MOE_EP_COMM_ALG_SHARED_JETTY
            required_words = SHARED_CONTEXT_WORDS if shared else AUTO_CONTEXT_WORDS
            if context.size < required_words:
                logging.warning(
                    "context data has fewer than %d uint32 values, only %d available",
                    required_words,
                    context.size,
                )
                return None
            rank_size = int(context[1]) & 0xFFFFFFFF
            window_count = rank_size if shared else ep_world_size
            handle_count = (
                CONTEXT_SHARED_JETTY_NUM
                if shared
                else (
                    window_count
                    * (int(context[AUTO_CONTEXT_CHANNEL_INDEX]) & 0xFFFFFFFF)
                )
            )
            if (
                window_count > CONTEXT_MAX_RANK_SIZE
                or handle_count > CONTEXT_MAX_RANK_SIZE
            ):
                logging.warning(
                    "context counts exceed array capacity: window=%d, handle=%d, skipping context",
                    window_count,
                    handle_count,
                )
                return None
            logging.info("===== context data =====")
            logging.info("context dtype: %s, size: %d", context.dtype, context.shape[0])
            raw = context.tobytes()
            ep_rank_id = int(context[0])
            logging.info(
                "epRankId=%d, %s=%d",
                ep_rank_id,
                "epRankSize" if shared else "rankSizePerServer",
                rank_size,
            )
            offset = CONTEXT_WINDOW_INDEX * 4
            end = offset + window_count * 8
            win_addrs = np.frombuffer(raw[offset:end], dtype=np.uint64)
            logging.info(
                "epHcclBuffer (Win-region addresses), first %d: %s",
                window_count,
                win_addrs,
            )
            handle_index = (
                SHARED_CONTEXT_HANDLE_INDEX if shared else AUTO_CONTEXT_HANDLE_INDEX
            )
            offset = handle_index * 4
            end = offset + handle_count * 8
            handle_addrs = np.frombuffer(raw[offset:end], dtype=np.uint64)
            logging.info(
                "%s, first %d: %s",
                "multiChannelHandles" if shared else "hcommHandle",
                handle_count,
                handle_addrs,
            )
            if shared:
                logging.info(
                    "sharedJettyNum=%d",
                    int(context[SHARED_CONTEXT_JETTY_NUM_INDEX]) & 0xFFFFFFFF,
                )
            else:
                logging.info(
                    "channelsPerRank=%d",
                    int(context[AUTO_CONTEXT_CHANNEL_INDEX]) & 0xFFFFFFFF,
                )
            logging.info("===== context print end =====")
            return context
    logging.warning("input.0*bin file not found, cannot get context data")
    return None


# 从 input.2.bin 读取 topk_idx(int32), 按 Metadata 中的 topK reshape 为 (bs, k)
# 返回 reshape 后的数组和计算出的 bs
def get_topk_idx(target_path: str, topk: int, global_expert_num: int):
    for filename in os.listdir(target_path):
        if "input.2" in filename and filename.endswith("bin"):
            file_path = os.path.join(target_path, filename)
            topk_idx = np.fromfile(file_path, dtype=np.int32)
            bs = topk_idx.shape[0] // topk if topk > 0 else 0
            if topk > 0 and bs * topk != topk_idx.shape[0]:
                logging.warning(
                    "topk_idx size %d is not divisible by topK %d, truncating to %d",
                    topk_idx.shape[0],
                    topk,
                    bs,
                )
                topk_idx = topk_idx[: bs * topk]
            return topk_idx.reshape(bs, topk), bs
    logging.warning("input.2*bin file not found, cannot get topk_idx data")
    return None, 0


# 校验 topk_idx 值范围: 每个值应 >= 0 且 < global_expert_num, 异常项逐个打印
def check_topk_idx(topk_idx_reshape, global_expert_num: int):
    logging.info("===== topk_idx data =====")
    logging.info("topk_idx full data (bs, k):\n%s", topk_idx_reshape)
    mask = (topk_idx_reshape < 0) | (topk_idx_reshape >= global_expert_num)
    if np.any(mask):
        row_func, col_func = np.where(mask)
        logging.error(
            "Detected %d out-of-range entries in topk_idx, values must be >= 0 and < global expert num %d",
            len(row_func),
            global_expert_num,
        )
        for r, c in zip(row_func, col_func):
            logging.error(
                "topk_idx value at index [%d,%d] is out of range: %d",
                r,
                c,
                topk_idx_reshape[r][c],
            )
    else:
        logging.info("No out-of-range entries detected in topk_idx")
    logging.info("===== topk_idx print end =====")


# 分析 Per-core 诊断区: 从 .per_core_diag.bin 读取
# 布局: 100 个核 × 512B/核, 每核 512B slot 内含 4 个 MoeEpCoreDiagRecord(各 64B), 分别对应 4 个算子
# MoeEpCoreDiagRecord: uint64 opCnt + uint32 runPosition + uint32 epRankId + uint32 aivId
# 核数判断: 当某核 4 个 record 的 opCnt 和 runPosition 全为 0 时, 认为该核未使用
def analyze_per_core(target_path: str):
    raw_data = read_region_file(target_path, REGION_FILE_SUFFIX["PER_CORE_DIAG"])
    if raw_data.shape[0] == 0:
        logging.warning("Per-core diagnostic region size is 0")
        return 0, []
    max_cores = raw_data.shape[0] // PER_CORE_SLOT_SIZE
    per_core_data = []
    core_count = max_cores
    for i in range(max_cores):
        slot_start = i * PER_CORE_SLOT_SIZE
        slot_end = slot_start + PER_CORE_SLOT_SIZE
        slot = raw_data[slot_start:slot_end]
        core_records = []
        all_zero = True
        for op_idx in range(PER_CORE_RECORDS_PER_SLOT):
            rec_start = op_idx * PER_CORE_RECORD_SIZE
            rec_end = rec_start + PER_CORE_RECORD_SIZE
            record = slot[rec_start:rec_end].view(np.uint32)
            op_count = int(record[0]) | (int(record[1]) << 32)
            run_pos = int(record[2])
            ep_rank_id = int(record[3])
            aiv_id = int(record[4])
            if op_count != 0 or run_pos != 0:
                all_zero = False
            core_records.append((op_count, run_pos, ep_rank_id, aiv_id))
        if all_zero:
            core_count = i
            break
        per_core_data.append(core_records)
    return core_count, per_core_data


# 打印 Per-core 分析结果: 按 op 分组, 每个 op 输出各核的 op_count/run_pos/epRankId/aivId 数组
def print_per_core(core_count: int, per_core_data: list):
    logging.info("Cores in use: %d", core_count)
    for op_idx in range(PER_CORE_RECORDS_PER_SLOT):
        op_counts = [per_core_data[i][op_idx][0] for i in range(core_count)]
        run_poses = [per_core_data[i][op_idx][1] for i in range(core_count)]
        ep_rank_ids = [per_core_data[i][op_idx][2] for i in range(core_count)]
        aiv_ids = [per_core_data[i][op_idx][3] for i in range(core_count)]
        if all(c == 0 and r == 0 for c, r in zip(op_counts, run_poses)):
            continue
        logging.info("%s op_count: %s", PER_CORE_OP_NAMES[op_idx], op_counts)
        logging.info("%s run_pos: %s", PER_CORE_OP_NAMES[op_idx], run_poses)
        logging.info("%s epRankId: %s", PER_CORE_OP_NAMES[op_idx], ep_rank_ids)
        logging.info("%s aivId: %s", PER_CORE_OP_NAMES[op_idx], aiv_ids)


# 分析 Count Notify 区: 从 .count_notify.bin 读取
# 每个 512B 块保留前两个 uint32 原始值: state(ready) 和 count(token 计数)。
def analyze_count_notify(target_path: str, ep_world_size: int):
    raw_data = read_region_file(
        target_path, REGION_FILE_SUFFIX["COUNT_NOTIFY"], log_filename=True
    )
    if raw_data.shape[0] == 0:
        logging.warning("Count Notify region size is 0")
        return []
    count_notify = []
    for i in range(ep_world_size):
        if (i + 1) * 512 > raw_data.shape[0]:
            logging.warning(
                "Count Notify data has fewer than %d 512B blocks, only %d blocks available",
                ep_world_size,
                i,
            )
            break
        start = i * 512
        end = (i + 1) * 512
        block = raw_data[start:end].view(np.uint32)
        count_notify.append((int(block[0]), int(block[1])))
    logging.info(
        "Data (epWorldSize=%d, one 512B block per rank, raw (state, count)): %s",
        ep_world_size,
        count_notify,
    )
    return count_notify


# 分析 Expert Count 区: 从 .expert_count.bin 读取
# 布局: epWorldSize 个按 512B 对齐的块, 每块包含 localExpertNum 个 uint32, 为该 rank 每个专家收到的 token 计数
def analyze_expert_count(target_path: str, ep_world_size: int, local_expert_num: int):
    raw_data = read_region_file(
        target_path, REGION_FILE_SUFFIX["EXPERT_COUNT"], log_filename=True
    )
    if raw_data.shape[0] == 0:
        logging.warning("Expert Count region size is 0")
        return []
    expert_bytes = local_expert_num * np.dtype(np.uint32).itemsize
    rank_stride = (
        (expert_bytes + STATE_SLOT_SIZE - 1) // STATE_SLOT_SIZE * STATE_SLOT_SIZE
    )
    expert_counts = []
    for i in range(ep_world_size):
        if (i + 1) * rank_stride > raw_data.shape[0]:
            logging.warning(
                "Expert Count data has fewer than %d %dB blocks, only %d blocks available",
                ep_world_size,
                rank_stride,
                i,
            )
            break
        start = i * rank_stride
        end = (i + 1) * rank_stride
        block = raw_data[start:end].view(np.uint32)
        per_rank = [int(block[j]) for j in range(local_expert_num)]
        expert_counts.append(per_rank)
    logging.info(
        "Data (epWorldSize=%d, one %dB block per rank, localExpertNum=%d uint32 per block): %s",
        ep_world_size,
        rank_stride,
        local_expert_num,
        expert_counts,
    )
    return expert_counts


# 按 Metadata 的 Region 大小读取每槽首个 uint32 原始值, 不据此判断完成或异常。
def analyze_slot_state(target_path: str, region_name: str, region_size: int):
    raw_data = read_region_file(
        target_path, REGION_FILE_SUFFIX[region_name], log_filename=True
    )
    if region_size % STATE_SLOT_SIZE:
        logging.warning("%s 区大小 %d 不是 512B 的整数倍", region_name, region_size)
    if len(raw_data) < region_size:
        logging.warning(
            "%s 数据不足 %d 字节, 实际只有 %d 字节",
            region_name,
            region_size,
            len(raw_data),
        )
    slot_count = min(region_size, len(raw_data)) // STATE_SLOT_SIZE
    states = [
        int.from_bytes(
            raw_data[i * STATE_SLOT_SIZE : i * STATE_SLOT_SIZE + 4], "little"
        )
        for i in range(slot_count)
    ]
    logging.info("%s 数据(%d 个预留槽的原始值): %s", region_name, slot_count, states)
    return states


# 单卡分析主函数: 依次获取 context、topk_idx, 解析各 Region .bin 文件
# 返回 CardAnalysisResult 封装的单卡分析结果
def analyze_single_card(card_path: str, card_num: int, card_metadata: dict):
    logging.info(
        "Start analyzing data of card %d, dump data path: %s", card_num, card_path
    )
    print_card_metadata(card_num, card_metadata)
    if not card_metadata.get("epWorldSize") or not card_metadata.get("topK"):
        logging.warning("卡%d 缺少有效 Metadata, 跳过数据解析", card_num)
        return CardAnalysisResult()
    global_expert_num = card_metadata["epWorldSize"] * card_metadata["localExpertNum"]
    logging.info("Global expert num: %d", global_expert_num)

    context = get_context(
        card_path, card_metadata["commAlg"], card_metadata["epWorldSize"]
    )
    context_data = context.tolist() if context is not None else []

    topk = card_metadata.get("topK", 0) if card_metadata else 0
    topk_idx, bs = get_topk_idx(card_path, topk, global_expert_num)
    topk_idx_data = []
    if topk_idx is not None:
        logging.info("topk_idx bs: %d, k: %d", bs, topk)
        check_topk_idx(topk_idx, global_expert_num)
        topk_idx_data = topk_idx.tolist()

    ep_world_size = card_metadata.get("epWorldSize", 0) if card_metadata else 0
    local_expert_num = card_metadata.get("localExpertNum", 0) if card_metadata else 0

    core_count, per_core_data = analyze_per_core(card_path)
    print_per_core(core_count, per_core_data)
    count_notify_data = analyze_count_notify(card_path, ep_world_size)
    expert_count_data = analyze_expert_count(card_path, ep_world_size, local_expert_num)
    dispatch_state_data = analyze_slot_state(
        card_path, "DISPATCH_SLOT_STATE", card_metadata["DISPATCH_SLOT_STATE"][1]
    )
    combine_state_data = analyze_slot_state(
        card_path,
        "COMBINE_COMPLETION_STATE",
        card_metadata["COMBINE_COMPLETION_STATE"][1],
    )

    return CardAnalysisResult(
        bs=bs,
        core_count=core_count,
        context_data=context_data,
        topk_idx_data=topk_idx_data,
        per_core_data=per_core_data,
        count_notify_data=count_notify_data,
        expert_count_data=expert_count_data,
        dispatch_state_data=dispatch_state_data,
        combine_state_data=combine_state_data,
    )


# 写 metadata sheet: 每卡一行, 11 个 uint32 字段 + 6 个 Region 的 offset/size + bs + core_count。
def write_metadata_sheet(wb, all_metadata: dict, card_count: int):
    ws = wb.active
    ws.title = "metadata"
    region_offset_size_names = []
    for r in REGION_NAMES:
        region_offset_size_names.append(r + "_offset")
        region_offset_size_names.append(r + "_size")
    all_field_names = (
        METADATA_FIELD_NAMES + region_offset_size_names + ["bs", "使用核数"]
    )
    ws.append(["card_num"] + all_field_names)
    for card_num in range(card_count):
        row = [card_num]
        for name in METADATA_FIELD_NAMES:
            val = (
                all_metadata[name][card_num]
                if card_num < len(all_metadata[name])
                else 0
            )
            row.append(val)
        for name in REGION_NAMES:
            val = (
                all_metadata[name][card_num]
                if card_num < len(all_metadata[name])
                else [0, 0]
            )
            offset, size = val if isinstance(val, list) else [val, 0]
            row.append(offset)
            row.append(size)
        row.append(
            all_metadata["bs"][card_num]
            if card_num < len(all_metadata.get("bs", []))
            else 0
        )
        row.append(
            all_metadata["core_count"][card_num]
            if card_num < len(all_metadata.get("core_count", []))
            else 0
        )
        ws.append(row)


# 按本次 dump 的 commAlg 写 context 字段, 每卡一行。
def write_context_sheet(wb, all_context: list, all_metadata: dict):
    ws = wb.create_sheet("context")
    shared = MOE_EP_COMM_ALG_SHARED_JETTY in all_metadata["commAlg"]
    required_words = SHARED_CONTEXT_WORDS if shared else AUTO_CONTEXT_WORDS
    handle_index = SHARED_CONTEXT_HANDLE_INDEX if shared else AUTO_CONTEXT_HANDLE_INDEX
    max_window_count = 0
    max_handle_count = CONTEXT_SHARED_JETTY_NUM if shared else 0
    for card_num, context_data in enumerate(all_context):
        if len(context_data) >= required_words:
            window_count = (
                (int(context_data[1]) & 0xFFFFFFFF)
                if shared
                else all_metadata["epWorldSize"][card_num]
            )
            handle_count = (
                CONTEXT_SHARED_JETTY_NUM
                if shared
                else (
                    window_count
                    * (int(context_data[AUTO_CONTEXT_CHANNEL_INDEX]) & 0xFFFFFFFF)
                )
            )
            max_window_count = max(max_window_count, window_count)
            max_handle_count = max(max_handle_count, handle_count)
    header = ["card_num", "epRankId", "epRankSize" if shared else "rankSizePerServer"]
    if shared:
        header.append("sharedJettyNum")
    header += ["epHcclBuffer_" + str(i) for i in range(max_window_count)]
    handle_name = "multiChannelHandles" if shared else "hcommHandle"
    header += [handle_name + "_" + str(i) for i in range(max_handle_count)]
    if not shared:
        header.append("channelsPerRank")
    ws.append(header)
    for card_num, context_data in enumerate(all_context):
        if len(context_data) < required_words:
            ws.append([card_num] + [None] * (len(header) - 1))
            continue
        rank_size = int(context_data[1]) & 0xFFFFFFFF
        window_count = rank_size if shared else all_metadata["epWorldSize"][card_num]
        handle_count = (
            CONTEXT_SHARED_JETTY_NUM
            if shared
            else (
                window_count
                * (int(context_data[AUTO_CONTEXT_CHANNEL_INDEX]) & 0xFFFFFFFF)
            )
        )
        row = [card_num]
        row.append(int(context_data[0]) & 0xFFFFFFFF)
        row.append(rank_size)
        if shared:
            row.append(int(context_data[SHARED_CONTEXT_JETTY_NUM_INDEX]) & 0xFFFFFFFF)
        for i in range(max_window_count):
            if i < window_count:
                low = int(context_data[CONTEXT_WINDOW_INDEX + i * 2]) & 0xFFFFFFFF
                high = int(context_data[CONTEXT_WINDOW_INDEX + i * 2 + 1]) & 0xFFFFFFFF
                row.append(low | (high << 32))
            else:
                row.append(None)
        for i in range(max_handle_count):
            if i < handle_count:
                low = int(context_data[handle_index + i * 2]) & 0xFFFFFFFF
                high = int(context_data[handle_index + i * 2 + 1]) & 0xFFFFFFFF
                row.append(low | (high << 32))
            else:
                row.append(None)
        if not shared:
            row.append(int(context_data[AUTO_CONTEXT_CHANNEL_INDEX]) & 0xFFFFFFFF)
        ws.append(row)


# 写 topk_idx sheet: 每卡每(token, topk)一行, 包含 card_num, token_id, topk_id, expert_id
def write_topk_idx_sheet(wb, all_topk_idx: list):
    ws = wb.create_sheet("topk_idx")
    ws.append(["card_num", "token_id", "topk_id", "expert_id"])
    for card_num, topk_idx_data in enumerate(all_topk_idx):
        for token_id, row in enumerate(topk_idx_data):
            for topk_id, expert_id in enumerate(row):
                ws.append([card_num, token_id, topk_id, expert_id])


# 写 per_card_per_core sheet: 每核每 op 一行
# 列: card_num, core_count, core_id, op_index, op_name, op_count, run_pos, ep_rank_id, aiv_id
def write_per_core_sheet(wb, all_per_core: list):
    ws = wb.create_sheet("per_card_per_core")
    ws.append(
        [
            "card_num",
            "core_count",
            "core_id",
            "op_index",
            "op_name",
            "op_count",
            "run_pos",
            "ep_rank_id",
            "aiv_id",
        ]
    )
    for card_num, per_core_data in enumerate(all_per_core):
        core_count = len(per_core_data)
        for core_id, core_records in enumerate(per_core_data):
            for op_idx, (op_count, run_pos, ep_rank_id, aiv_id) in enumerate(
                core_records
            ):
                ws.append(
                    [
                        card_num,
                        core_count,
                        core_id,
                        op_idx,
                        PER_CORE_OP_NAMES[op_idx],
                        op_count,
                        run_pos,
                        ep_rank_id,
                        aiv_id,
                    ]
                )


# 写 count_notify sheet: 每卡每 rank 一行, 含 epWorldSize 便于核对行数
def write_count_notify_sheet(wb, all_count_notify: list, all_metadata: dict):
    ws = wb.create_sheet("count_notify")
    ws.append(["card_num", "epWorldSize", "rank_id", "state", "count"])
    for card_num, count_notify_data in enumerate(all_count_notify):
        ep_ws = (
            all_metadata["epWorldSize"][card_num]
            if card_num < len(all_metadata["epWorldSize"])
            else 0
        )
        for rank_id, (state, count) in enumerate(count_notify_data):
            ws.append([card_num, ep_ws, rank_id, state, count])


# 写 expert_count sheet: 每卡每 rank 每 expert 一行, 含 localExpertNum 便于核对行数
def write_expert_count_sheet(wb, all_expert_count: list, all_metadata: dict):
    ws = wb.create_sheet("expert_count")
    ws.append(["card_num", "localExpertNum", "rank_id", "expert_id", "count"])
    for card_num, expert_count_data in enumerate(all_expert_count):
        local_expert_num = (
            all_metadata["localExpertNum"][card_num]
            if card_num < len(all_metadata["localExpertNum"])
            else 0
        )
        for rank_id, per_rank in enumerate(expert_count_data):
            for expert_id, count in enumerate(per_rank):
                ws.append([card_num, local_expert_num, rank_id, expert_id, count])


# Dispatch 的每 rank 跨度取自 Metadata, 文件截断不能改变 src_rank/notify_index 的映射。
def write_dispatch_state_sheet(wb, all_dispatch_state: list, all_metadata: dict):
    header = ["card_num", "src_rank", "notify_index", "notify_value"]
    ws = wb.create_sheet("dispatch_slot_state")
    ws.append(header)
    row_count = 1
    sheet_index = 1
    for card_num, states in enumerate(all_dispatch_state):
        if not states:
            continue
        ep_world_size = all_metadata["epWorldSize"][card_num]
        region_size = all_metadata["DISPATCH_SLOT_STATE"][card_num][1]
        if region_size % (ep_world_size * STATE_SLOT_SIZE):
            logging.warning(
                "卡%d Dispatch Slot State 布局无效, 无法确定每 rank 的通知槽数",
                card_num,
            )
            continue
        notify_count = region_size // (ep_world_size * STATE_SLOT_SIZE)
        for slot_index, value in enumerate(states):
            src_rank, notify_index = divmod(slot_index, notify_count)
            if row_count == EXCEL_MAX_ROWS:
                sheet_index += 1
                ws = wb.create_sheet(f"dispatch_slot_state_{sheet_index}")
                ws.append(header)
                row_count = 1
            ws.append([card_num, src_rank, notify_index, value])
            row_count += 1


# slot_index 仅为预留槽序号; 原始值为 0 也可能是未启用或已清理, 不代表异常。
def write_combine_state_sheet(wb, all_combine_state: list):
    header = ["card_num", "slot_index", "completion_state"]
    ws = wb.create_sheet("combine_completion_state")
    ws.append(header)
    row_count = 1
    sheet_index = 1
    for card_num, states in enumerate(all_combine_state):
        for idx, state in enumerate(states):
            if row_count == EXCEL_MAX_ROWS:
                sheet_index += 1
                ws = wb.create_sheet(f"combine_completion_state_{sheet_index}")
                ws.append(header)
                row_count = 1
            ws.append([card_num, idx, state])
            row_count += 1


# 将所有分析结果写入 Excel, 状态表超出单表行数上限时拆表。
def save_to_excel(result: AllAnalysisResult):
    wb = Workbook()
    write_metadata_sheet(wb, result.all_metadata, result.card_count)
    write_context_sheet(wb, result.all_context, result.all_metadata)
    write_topk_idx_sheet(wb, result.all_topk_idx)
    write_per_core_sheet(wb, result.all_per_core)
    write_count_notify_sheet(wb, result.all_count_notify, result.all_metadata)
    write_expert_count_sheet(wb, result.all_expert_count, result.all_metadata)
    write_dispatch_state_sheet(wb, result.all_dispatch_state, result.all_metadata)
    write_combine_state_sheet(wb, result.all_combine_state)
    # 各表先按内部连续索引写入, 输出时统一恢复目录对应的卡号。
    if result.card_ids:
        for ws in wb.worksheets:
            for (cell,) in ws.iter_rows(min_row=2, max_col=1):
                cell.value = result.card_ids[cell.value]
    wb.save("moe_ep_dump_analysis_result.xlsx")
    logging.info(
        "All-card analysis results have been archived to moe_ep_dump_analysis_result.xlsx"
    )


# ===== 主流程 =====
if __name__ == "__main__":
    # 1. 解析参数, 构建 card_dirs 列表
    if len(sys.argv) < 4:
        logging.error(
            "Usage: python %s <dump_data_path> <file_num> <is_multi> [card_names]",
            sys.argv[0],
        )
        sys.exit(1)

    target_dir = os.path.realpath(sys.argv[1])
    file_num = int(sys.argv[2])
    is_multi = int(sys.argv[3])
    card_names = (
        [os.path.basename(name) for name in sys.argv[4].split(",")]
        if len(sys.argv) > 4
        else []
    )
    if not os.path.isdir(target_dir):
        logging.error("Path does not exist: %s", target_dir)
        sys.exit(1)

    logging.info(
        "Start parsing dump data, total cards: %d, is_multi: %d, dump data path: %s",
        file_num,
        is_multi,
        target_dir,
    )

    if is_multi == 1:
        if card_names:
            card_dirs = [os.path.join(target_dir, name) for name in card_names]
        else:
            card_dirs = [os.path.join(target_dir, str(i)) for i in range(file_num)]
    else:
        card_dirs = [target_dir]
    card_ids = [
        int(os.path.basename(path)) if os.path.basename(path).isdigit() else index
        for index, path in enumerate(card_dirs)
    ]

    # 2. 收集所有卡 Metadata
    all_metadata = collect_all_metadata(card_dirs)
    logging.info("Metadata of all cards collected")

    # 3. 逐卡执行单卡分析, 收集结果
    all_bs = []
    all_core_count = []
    all_context = []
    all_topk_idx = []
    all_per_core = []
    all_count_notify = []
    all_expert_count = []
    all_dispatch_state = []
    all_combine_state = []

    for card_num, card_path in enumerate(card_dirs):
        logging.info("--------------------------------------------")
        if not os.path.isdir(card_path):
            logging.error(
                "Card %d path does not exist: %s, skipping this card",
                card_ids[card_num],
                card_path,
            )
            all_bs.append(0)
            all_core_count.append(0)
            all_context.append([])
            all_topk_idx.append([])
            all_per_core.append([])
            all_count_notify.append([])
            all_expert_count.append([])
            all_dispatch_state.append([])
            all_combine_state.append([])
            continue
        card_metadata = {
            name: all_metadata[name][card_num]
            if card_num < len(all_metadata[name])
            else None
            for name in METADATA_FIELD_NAMES + REGION_NAMES
        }
        card_result = analyze_single_card(card_path, card_ids[card_num], card_metadata)
        all_bs.append(card_result.bs)
        all_core_count.append(card_result.core_count)
        all_context.append(card_result.context_data)
        all_topk_idx.append(card_result.topk_idx_data)
        all_per_core.append(card_result.per_core_data)
        all_count_notify.append(card_result.count_notify_data)
        all_expert_count.append(card_result.expert_count_data)
        all_dispatch_state.append(card_result.dispatch_state_data)
        all_combine_state.append(card_result.combine_state_data)

    all_metadata["bs"] = all_bs
    all_metadata["core_count"] = all_core_count

    # 4. 写入 Excel
    all_result = AllAnalysisResult(
        all_metadata=all_metadata,
        all_context=all_context,
        all_topk_idx=all_topk_idx,
        all_per_core=all_per_core,
        all_count_notify=all_count_notify,
        all_expert_count=all_expert_count,
        all_dispatch_state=all_dispatch_state,
        all_combine_state=all_combine_state,
        card_count=len(card_dirs),
        card_ids=card_ids,
    )
    save_to_excel(all_result)

    logging.info("--------------------------------------------")
    logging.info("Data of all cards parsed, multi-card analysis not yet implemented")
