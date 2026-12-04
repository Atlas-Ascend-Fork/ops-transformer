/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_engram_fetch_grad_tiling.cpp
 * \brief EngramFetchGrad 算子 host 侧 tiling UT
 *
 * 测试用例覆盖:
 * - 正常场景: bf16/fp16/fp32 gradFetched, 各种 token/hidden 组合
 * - 异常场景: dtype 不匹配、维度错误、attr 非法值
 *
 * EngramFetchGrad 输入输出规格:
 *   input:  commContext(0), gradFetched(1), perm(2), sendCounts(3), recvCounts(4), recvLocalEntry(5), numRecv(6)
 *   output: gradUniqueOut(0), uniqueLocalEntryOut(1), numUniqueOut(2)
 *   attr:   num_entries_per_rank, comm_buffer_size
 */

#include <algorithm>
#include <iterator>
#include <cstring>
#include <iostream>
#include <gtest/gtest.h>
#include "../../../../op_kernel/engram_fetch_grad_tiling_data.h"
#include "tiling_case_executor.h"

namespace EngramFetchGradUT {

static const std::string OP_NAME = "EngramFetchGrad";
// 框架 faker 缺省 AIV 核数；显式命名传参，避免裸 64 魔数
constexpr uint32_t UT_AIV_NUM = 64U;

struct EngramFetchGradTestParam {
    std::string caseName;
    std::initializer_list<int64_t> commContextShape;
    ge::DataType commContextDtype;
    ge::Format commContextFormat;
    std::initializer_list<int64_t> gradFetchedShape;
    ge::DataType gradFetchedDtype;
    ge::Format gradFetchedFormat;
    std::initializer_list<int64_t> permShape;
    ge::DataType permDtype;
    std::initializer_list<int64_t> sendCountsShape;
    std::initializer_list<int64_t> recvCountsShape;
    std::initializer_list<int64_t> recvLocalEntryShape;
    std::initializer_list<int64_t> gradUniqueShape;
    ge::DataType gradUniqueDtype;
    std::initializer_list<int64_t> uniqueLocalEntryShape;
    std::initializer_list<int64_t> numUniqueShape;
    int64_t numEntriesPerRank;
    int64_t commBufferSize;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    // UT 默认模拟 host 已透传感知 attr（真实 op 缺省 = 0 未感知）
    int64_t ranksPerSupernode = 128;
    // numRecv 输入独立 shape（缺省空 = 复用 numUniqueShape，保持存量用例行为不变）
    std::initializer_list<int64_t> numRecvShape = {};
    // UB 总量（较小值用于复刻 chunk 模式预算紧张的现场；默认与框架一致 256KB）
    uint64_t ubSize = 262144;
    // chunk 档位看护：非 0 时额外断言 tilingData.chunkElems 恰为此值（结构体偏移 100 处 uint32），
    // 防「降错档仍全绿」（空 expectTilingData 时执行器跳过 tiling 数据比对）
    uint32_t expectChunkElems = 0U;
};

inline std::ostream& operator<<(std::ostream& os, const EngramFetchGradTestParam& param)
{
    return os << param.caseName;
}

static EngramFetchGradTestParam g_testCases[] = {
    {"success_bf16_basic",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {}},

    {"success_fp16_basic",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_FLOAT16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {}},

    {"success_fp32_basic",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_FLOAT,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_FLOAT,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {}},

    {"success_large_tokens",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {128, 256},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {128},
     ge::DT_INT32,
     {16},
     {2},
     {256},
     {256, 256},
     ge::DT_BF16,
     {256},
     {1},
     100,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {}},

    {"success_single_token",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {1, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {1},
     ge::DT_INT32,
     {16},
     {2},
     {2},
     {2, 512},
     ge::DT_BF16,
     {2},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {}},

    {"fail_gradFetched_dtype_int32",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_INT32,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"fail_gradUnique_dtype_int32",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_INT32,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"fail_perm_dtype_float",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_FLOAT,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"fail_gradFetched_1d",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {4096},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"fail_perm_dim0_mismatch",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {16},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"fail_numUnique_dim0_not_1",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {2},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"fail_hidden_size_zero",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 0},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 0},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"success_hidden_size_32bytes_aligned",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 112},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 112},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {}},

    {"success_hidden_size_unaligned",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 100},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 100},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {}},

    {"fail_num_entries_negative",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     -1,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {}},

    {"fail_commContext_dtype_bf16",
     {6146},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     0},

    // 成功：B=128 + 平铺 rail ctx + world=2048 → rail tiling、key=1
    {"success_rail_multi_supernode_bs128_8",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16384},
     {2048},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     41943040,
     "3510",
     ge::GRAPH_SUCCESS,
     1UL,
     "",
     {},
     128},

    // 成功：8 卡 = 4 超节点 × B=2（轨道 3 对端）→ rail tiling、key=1
    {"success_rail_small_world_bs2_2",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {64},
     {8},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     1UL,
     "",
     {},
     2},

    // 成功：world=4 = 2 超节点 × B=2（轨道 1 对端）→ rail tiling、key=1
    {"success_rail_single_supernode_bs2_2",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {32},
     {4},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     1UL,
     "",
     {},
     2},

    // 失败：world>1024 但 ctx 非平铺 rail 格式
    {"fail_rail_ctx_not_flat",
     {4100},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16384},
     {2048},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     1},

    // 成功：存量兼容——world=256 > 缺省阈值 128 但 attr 未感知（老路径恒 0）且 ctx 为老布局
    // （4100 int32 = 老 EngramCommContext 平铺）→ 老模板接手（allow_hybrid_mode=0 的
    // world∈(128,1024] 存量训练零变化），key=0（老 grad 模板）
    {"success_legacy_ctx_attr_unsensed_world256",
     {4100},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {256 * 8},
     {256},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {},
     0},

    // 失败：world 非 ranksPerSupernode 整倍
    {"fail_rail_world_not_group_multiple",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {1537 * 8},
     {1537},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    // 失败：world≤1024（老模板）但 ctx 是平铺 rail 格式
    // 失败：world>128 且 rail ctx 进 rail 分支，但感知 attr 未透传（=0，感知链断裂）
    {"fail_rail_attr_unsensed",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {2048 * 8},
     {2048},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     0},

    // ── 输入/输出 desc 判空兜底：0 维 shape → IrInstanceNum=0 → GetInputDesc/GetOutputDesc 返回 nullptr ──
    // 说明：commContext/sendCounts 的 desc 判空被入口 DeriveRailDispatchInfo 的 shape 判空前置拦截，
    // 表驱动框架下不可达；numRecv 输入 desc 经独立 numRecvShape 字段构造。
    {"fail_gradFetched_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    {"fail_perm_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    {"fail_recvCounts_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    {"fail_recvLocalEntry_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {},
     {16, 512},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    {"fail_numRecv_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    {"fail_gradUniqueOut_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    {"fail_uniqueLocalEntryOut_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128},

    {"fail_numUniqueOut_desc_null",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 512},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 512},
     ge::DT_BF16,
     {16},
     {},
     4,
     4194304,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128,
     {1}},

    // ── chunk 模式 · chunkElems 自适应 ──
    // 触发条件（满足其一）：整行预算 GRAD_BUF+entry+cast+accum 超出 UB 池；或 hiddenBytes > GRAD_BUF_BYTES
    // 整行装不下。本组 hidden=32736 bf16（hiddenBytes=65472 ≤ 64KB），走的是预算超池这条入口。
    // 池 = 平台ubSize − SIMT dCache 64KB − permanentUb(rail≈74976/legacy≈8768)。
    // 成功：300000−65536−74976=159488 ≥ 126976(2048 档) → 2048 原样（循环不触发）
    {"success_chunk_rail_default_2048",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 32736},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16384},
     {2048},
     {16},
     {16, 32736},
     ge::DT_BF16,
     {16},
     {1},
     4,
     100000000,
     "3510",
     ge::GRAPH_SUCCESS,
     1UL,
     "",
     {},
     128,
     {},
     300000,
     2048},

    // 成功：257536−65536−74976=117024 ∈ [106496,126976) → 恰落 1024 档（expectChunkElems 看护落点）
    {"success_chunk_rail_adapt_1024",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 32736},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16384},
     {2048},
     {16},
     {16, 32736},
     ge::DT_BF16,
     {16},
     {1},
     4,
     100000000,
     "3510",
     ge::GRAPH_SUCCESS,
     1UL,
     "",
     {},
     128,
     {},
     257536,
     1024},

    // 失败：219088−65536−74976=78576 < 88576(下限 128 档预算) → 降至底仍不足报错（EZ1008 首报）
    {"fail_chunk_rail_floor_exhausted",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 32736},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16384},
     {2048},
     {16},
     {16, 32736},
     ge::DT_BF16,
     {16},
     {1},
     4,
     100000000,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128,
     {},
     219088},

    // 成功：230000−65536−74976=89488 ∈ [88576,96256) → 一路降到下限 128 恰好装下（贴边正例：断言 128 落点，
    // 与上例"远低于下限"的失败口径互补）
    {"success_chunk_rail_floor_128",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 32736},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16384},
     {2048},
     {16},
     {16, 32736},
     ge::DT_BF16,
     {16},
     {1},
     4,
     100000000,
     "3510",
     ge::GRAPH_SUCCESS,
     1UL,
     "",
     {},
     128,
     {},
     230000,
     128},

    // 失败：228000−65536−74976=87488 仅比 128 档需求 88576 低 1088（贴边反例，区别于 78576 的远低）
    {"fail_chunk_rail_floor_just_below",
     {12292},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 32736},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16384},
     {2048},
     {16},
     {16, 32736},
     ge::DT_BF16,
     {16},
     {1},
     4,
     100000000,
     "3510",
     ge::GRAPH_FAILED,
     0UL,
     "",
     {},
     128,
     {},
     228000},

    // 成功：老模板（非 rail）194304−65536−8768=120000 ∈ [106496,126976) → 恰落 1024 档
    {"success_chunk_legacy_adapt_1024",
     {6146},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 32736},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {16},
     {2},
     {16},
     {16, 32736},
     ge::DT_BF16,
     {16},
     {1},
     4,
     4194304,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {},
     0,
     {},
     194304,
     1024},
};

class EngramFetchGradArch35TilingTest : public testing::TestWithParam<EngramFetchGradTestParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "EngramFetchGradArch35TilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "EngramFetchGradArch35TilingTest TearDown." << std::endl;
    }
};

static struct EngramFetchGradCompileInfo {
} compileInfo;

static gert::TilingContextPara BuildTilingContextPara(const EngramFetchGradTestParam& param)
{
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;
    gert::StorageShape commContextShape = {param.commContextShape, param.commContextShape};
    gert::StorageShape gradFetchedShape = {param.gradFetchedShape, param.gradFetchedShape};
    gert::StorageShape permShape = {param.permShape, param.permShape};
    gert::StorageShape sendCountsShape = {param.sendCountsShape, param.sendCountsShape};
    gert::StorageShape recvCountsShape = {param.recvCountsShape, param.recvCountsShape};
    gert::StorageShape recvLocalEntryShape = {param.recvLocalEntryShape, param.recvLocalEntryShape};
    gert::StorageShape gradUniqueShape = {param.gradUniqueShape, param.gradUniqueShape};
    gert::StorageShape uniqueLocalEntryShape = {param.uniqueLocalEntryShape, param.uniqueLocalEntryShape};
    gert::StorageShape numUniqueShape = {param.numUniqueShape, param.numUniqueShape};
    gert::StorageShape numRecvShape =
        param.numRecvShape.size() > 0 ? gert::StorageShape{param.numRecvShape, param.numRecvShape} : numUniqueShape;

    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{commContextShape, param.commContextDtype, param.commContextFormat},
         {gradFetchedShape, param.gradFetchedDtype, param.gradFetchedFormat},
         {permShape, param.permDtype, ge::FORMAT_ND},
         {sendCountsShape, ge::DT_INT32, ge::FORMAT_ND},
         {recvCountsShape, ge::DT_INT32, ge::FORMAT_ND},
         {recvLocalEntryShape, ge::DT_INT32, ge::FORMAT_ND},
         {numRecvShape, ge::DT_INT32, ge::FORMAT_ND}});

    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{gradUniqueShape, param.gradUniqueDtype, ge::FORMAT_ND},
         {uniqueLocalEntryShape, ge::DT_INT32, ge::FORMAT_ND},
         {numUniqueShape, ge::DT_INT32, ge::FORMAT_ND}});

    std::vector<gert::TilingContextPara::OpAttr> attrs_(
        {{"num_entries_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.numEntriesPerRank)},
         {"comm_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.commBufferSize)},
         {"ranks_per_supernode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.ranksPerSupernode)}});

    return gert::TilingContextPara(OP_NAME, inputTensorDesc_, outputTensorDesc_, attrs_, &compileInfo, param.socVersion,
                                   UT_AIV_NUM, param.ubSize);
}

TEST_P(EngramFetchGradArch35TilingTest, GeneralCases)
{
    const auto param = GetParam();
    const auto tilingContextPara = BuildTilingContextPara(param);
    if (param.expectChunkElems == 0U) {
        ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey, param.expectTilingData,
                        param.expectWorkspaces);
        return;
    }
    // chunk 档位看护：引入算子 tiling data 头、按字段名断言（结构体布局演进由编译器吸收，
    // 不再依赖裸偏移；写法对齐仓内 mega_moe 的 tiling UT）
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    ASSERT_EQ(info.tilingKey, param.expectTilingKey);
    ASSERT_GE(info.tilingDataSize, sizeof(EngramFetchGradTilingData));
    EngramFetchGradTilingData tilingData = {};
    std::memcpy(&tilingData, info.tilingData.get(), sizeof(tilingData));
    EXPECT_EQ(tilingData.chunkElems, param.expectChunkElems);
}

TEST(EngramFetchGradBounds, RejectInvalidTrainingBounds)
{
    const auto* baseline = std::find_if(std::begin(g_testCases), std::end(g_testCases),
                                        [](const auto& test) { return test.caseName == "success_bf16_basic"; });
    ASSERT_NE(baseline, std::end(g_testCases));
    auto param = *baseline;
    auto equalCountsContext = BuildTilingContextPara(param);
    ExecuteTestCase(equalCountsContext, ge::GRAPH_SUCCESS, param.expectTilingKey, param.expectTilingData,
                    param.expectWorkspaces);

    const std::initializer_list<int64_t> shortCounts{1};
    const std::initializer_list<int64_t> longCounts{3};
    for (const auto& invalidCounts : {shortCounts, longCounts}) {
        auto mismatch = param;
        mismatch.recvCountsShape = invalidCounts;
        auto countContext = BuildTilingContextPara(mismatch);
        ExecuteTestCase(countContext, ge::GRAPH_FAILED, 0UL, "", {});
    }

    param.commBufferSize = 1024;
    auto windowContext = BuildTilingContextPara(param);
    ExecuteTestCase(windowContext, ge::GRAPH_FAILED, 0UL, "", {});

    // 双 rank 场景下，BF16 每行 1024 字节，此窗口仅能容纳单条流水线。
    param.commBufferSize = 16704;
    auto parallelWindowContext = BuildTilingContextPara(param);
    ExecuteTestCase(parallelWindowContext, ge::GRAPH_FAILED, 0UL, "", {});
}

INSTANTIATE_TEST_CASE_P(EngramFetchGradTilingUT, EngramFetchGradArch35TilingTest, testing::ValuesIn(g_testCases));

} // namespace EngramFetchGradUT
