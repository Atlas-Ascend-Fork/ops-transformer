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
#include <vector>
#include <gtest/gtest.h>
#include "../../../../op_kernel/engram_fetch_grad_tiling_data.h"
#include "tiling_case_executor.h"

namespace EngramFetchGradUT {

static const std::string OP_NAME = "EngramFetchGrad";
// 框架 faker 缺省 AIV 核数；显式命名传参，避免裸 64 魔数
constexpr uint32_t UT_AIV_NUM = 64U;

struct EngramFetchGradTestParam {
    std::string caseName;
    std::vector<int64_t> commContextShape;
    ge::DataType commContextDtype;
    ge::Format commContextFormat;
    std::vector<int64_t> gradFetchedShape;
    ge::DataType gradFetchedDtype;
    ge::Format gradFetchedFormat;
    std::vector<int64_t> permShape;
    ge::DataType permDtype;
    std::vector<int64_t> sendCountsShape;
    std::vector<int64_t> recvCountsShape;
    std::vector<int64_t> recvLocalEntryShape;
    std::vector<int64_t> gradUniqueShape;
    ge::DataType gradUniqueDtype;
    std::vector<int64_t> uniqueLocalEntryShape;
    std::vector<int64_t> numUniqueShape;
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
    std::vector<int64_t> numRecvShape = {};
    // UB 总量（较小值用于复刻 chunk 模式预算紧张的现场；默认与框架一致 256KB）
    uint64_t ubSize = 262144;
    // chunk 档位看护：非 0 时额外断言 tilingData.chunkElems 恰为此值，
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
    // 池 = 平台ubSize − SIMT dCache 64KB − permanentUb(rail=17248/legacy=41472)。
    // 成功：300000−65536−17248=217216 ≥ 126976(2048 档) → 2048 原样（循环不触发）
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

    // 成功：199808−65536−17248=117024 ∈ [106496,126976) → 恰落 1024 档（expectChunkElems 看护落点）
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
     199808,
     1024},

    // 失败：161360−65536−17248=78576 < 88576(下限 128 档预算) → 降至底仍不足报错（EZ1008 首报）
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
     161360},

    // 成功：172272−65536−17248=89488 ∈ [88576,91136) → 一路降到下限 128 恰好装下（贴边正例：断言 128 落点，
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
     172272,
     128},

    // 失败：170272−65536−17248=87488 仅比 128 档需求 88576 低 1088（贴边反例，区别于 78576 的远低）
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
     170272},

    // 成功：老模板（非 rail）256个rank，227008−65536−41472=120000 ∈ [106496,126976) → 恰落 1024 档
    {"success_chunk_legacy_adapt_1024",
     {4100},
     ge::DT_INT32,
     ge::FORMAT_ND,
     {8, 32736},
     ge::DT_BF16,
     ge::FORMAT_ND,
     {8},
     ge::DT_INT32,
     {256 * 8},
     {256},
     {16},
     {16, 32736},
     ge::DT_BF16,
     {16},
     {1},
     4,
     209715200,
     "3510",
     ge::GRAPH_SUCCESS,
     0UL,
     "",
     {},
     0,
     {},
     227008,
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

static gert::Shape MakeShape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.SetDim(i, dims[i]);
    }
    return shape;
}

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape storageShape;
    storageShape.MutableOriginShape() = MakeShape(dims);
    storageShape.MutableStorageShape() = MakeShape(dims);
    return storageShape;
}

static gert::TilingContextPara BuildTilingContextPara(const EngramFetchGradTestParam& param)
{
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;
    gert::StorageShape commContextShape = MakeStorageShape(param.commContextShape);
    gert::StorageShape gradFetchedShape = MakeStorageShape(param.gradFetchedShape);
    gert::StorageShape permShape = MakeStorageShape(param.permShape);
    gert::StorageShape sendCountsShape = MakeStorageShape(param.sendCountsShape);
    gert::StorageShape recvCountsShape = MakeStorageShape(param.recvCountsShape);
    gert::StorageShape recvLocalEntryShape = MakeStorageShape(param.recvLocalEntryShape);
    gert::StorageShape gradUniqueShape = MakeStorageShape(param.gradUniqueShape);
    gert::StorageShape uniqueLocalEntryShape = MakeStorageShape(param.uniqueLocalEntryShape);
    gert::StorageShape numUniqueShape = MakeStorageShape(param.numUniqueShape);
    gert::StorageShape numRecvShape =
        param.numRecvShape.size() > 0 ? MakeStorageShape(param.numRecvShape) : numUniqueShape;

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

TEST(EngramFetchGradBounds, PublicPermInt32Limits)
{
    const auto* baseline = std::find_if(std::begin(g_testCases), std::end(g_testCases),
                                        [](const auto& test) { return test.caseName == "success_bf16_basic"; });
    ASSERT_NE(baseline, std::end(g_testCases));
    constexpr int64_t overflow = static_cast<int64_t>(INT32_MAX) + 1;
    auto param = *baseline;
    param.gradFetchedShape[0] = overflow;
    param.permShape[0] = overflow;
    auto invalidTokens = BuildTilingContextPara(param);
    ExecuteTestCase(invalidTokens, ge::GRAPH_FAILED, 0UL, "", {});

    auto recvParam = *baseline;
    recvParam.recvLocalEntryShape[0] = overflow;
    auto invalidRecv = BuildTilingContextPara(recvParam);
    ExecuteTestCase(invalidRecv, ge::GRAPH_FAILED, 0UL, "", {});
}

TEST(EngramFetchGradBounds, PrivateRunLayout)
{
    const auto* baseline = std::find_if(std::begin(g_testCases), std::end(g_testCases),
                                        [](const auto& test) { return test.caseName == "success_bf16_basic"; });
    ASSERT_NE(baseline, std::end(g_testCases));
    auto param = *baseline;
    // N=8, W=2, maxR=16. Perm, starts, sends, receives, totals, entries.
    const std::initializer_list<int64_t> full{8 + 8 + 16 + 8 + 8 + 16};
    const std::initializer_list<int64_t> truncated{63};
    param.permShape = full;
    auto valid = BuildTilingContextPara(param);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(valid, info));
    ASSERT_GE(info.tilingDataSize, sizeof(EngramFetchGradTilingData));
    EngramFetchGradTilingData data = {};
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.dedupMode, 1U);
    EXPECT_EQ(data.hiddenBytes, 512 * sizeof(float));
    EXPECT_EQ(data.inputDtype, static_cast<int32_t>(ge::DT_FLOAT));
    EXPECT_EQ(data.outputDtype, static_cast<int32_t>(ge::DT_BF16));
    param.permShape = truncated;
    auto invalid = BuildTilingContextPara(param);
    ExecuteTestCase(invalid, ge::GRAPH_FAILED, 0UL, "", {});
}

TEST(EngramFetchGradBounds, CheckExchangeUbBudget)
{
    const auto* baseline = std::find_if(std::begin(g_testCases), std::end(g_testCases),
                                        [](const auto& test) { return test.caseName == "success_bf16_basic"; });
    ASSERT_NE(baseline, std::end(g_testCases));
    // 两个rank，每行512个BF16，64个AIV。交换阶段需138816字节，另预留64KiB缓存。
    auto exact = BuildTilingContextPara(*baseline);
    exact.socInfoString_ =
        R"({"hardware_info":{"CORE_NUM":64,"cube_core_cnt":32,"vector_core_cnt":64,"UB_SIZE":204352}})";
    ExecuteTestCase(exact, ge::GRAPH_SUCCESS, baseline->expectTilingKey, baseline->expectTilingData,
                    baseline->expectWorkspaces);

    auto insufficient = BuildTilingContextPara(*baseline);
    insufficient.socInfoString_ =
        R"({"hardware_info":{"CORE_NUM":64,"cube_core_cnt":32,"vector_core_cnt":64,"UB_SIZE":204351}})";
    ExecuteTestCase(insufficient, ge::GRAPH_FAILED, 0UL, "", {});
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

// fp32/bf16/fp16 与大 hidden 分块模式均启用；不超过预算的用例保持单阶段(chunkRows=0，workspace 与旧版一致)。
TEST(EngramFetchGradLandingStage, StageRowsFollowBudgetForAllDtypesAndChunkMode)
{
    const auto* fp32 = std::find_if(std::begin(g_testCases), std::end(g_testCases),
                                    [](const auto& test) { return test.caseName == "success_fp32_basic"; });
    ASSERT_NE(fp32, std::end(g_testCases));
    auto run = [](const EngramFetchGradTestParam& param, EngramFetchGradTilingData& data, TilingInfo& info) {
        ASSERT_TRUE(ExecuteTiling(BuildTilingContextPara(param), info));
        ASSERT_GE(info.tilingDataSize, sizeof(data));
        std::memcpy(&data, info.tilingData.get(), sizeof(data));
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
    };
    // EP=8、numTokens=100000、hidden=512(fp32 行 2048B)：整段落地 3000000 行 = 5.7GiB > 4GiB 预算 => capable；
    // 半区行数只由 totalRecv 决定：ceil(3000000/2) > 2GiB 预算 1048576 行 => chunkRows=1048576。
    // 不能按本卡 numTokens x rankSize(800000)收紧：各卡 token 数可不同，该值不是 numRecv 的上界
    auto large = *fp32;
    large.caseName = "stage_fp32_ep8";
    large.gradFetchedShape = {100000, 512};
    large.permShape = {100000};
    large.sendCountsShape = {64};
    large.recvCountsShape = {8};
    large.recvLocalEntryShape = {3000000};
    large.gradUniqueShape = {4, 512};
    large.uniqueLocalEntryShape = {4};
    EngramFetchGradTilingData largeData = {};
    TilingInfo largeInfo;
    run(large, largeData, largeInfo);
    ASSERT_EQ(largeData.rankSize, 8U);
    EXPECT_EQ(largeData.numTokens, 100000);
    EXPECT_EQ(largeData.totalRecv, 3000000);
    EXPECT_EQ(largeData.chunkRows, (2LL << 30) / largeData.hiddenBytes);
    EXPECT_EQ(largeData.stageRows, largeData.chunkRows);
    EXPECT_EQ(largeData.stageAccumRows, 0); // fp32 输出：gradUnique 自身即 fp32 部分和，无需 stageAccum 表
    const int64_t rowBytes = largeData.hiddenBytes;
    // 落地环双缓冲：两半区各 stageRows 行(块 k+1 接收与块 k 散射并行)，不再按 maxR 整段申请
    EXPECT_GE(largeInfo.workspaceSizes.at(0), (largeData.numTokens + 2 * largeData.stageRows) * rowBytes);
    EXPECT_LT(largeInfo.workspaceSizes.at(0), largeData.totalRecv * rowBytes);
    EXPECT_EQ(largeData.sortCoreCnt, largeData.aivNum / 4U);
    auto largeTokens = large;
    largeTokens.caseName = "stage_fp32_ep8_many_tokens";
    largeTokens.gradFetchedShape = {400000, 512};
    largeTokens.permShape = {400000};
    EngramFetchGradTilingData largeTokensData = {};
    TilingInfo largeTokensInfo;
    run(largeTokens, largeTokensData, largeTokensInfo);
    EXPECT_EQ(largeTokensData.chunkRows, (2LL << 30) / largeTokensData.hiddenBytes);
    EXPECT_EQ(largeTokensData.stageRows, largeTokensData.chunkRows);
    EXPECT_EQ(largeTokensData.sortCoreCnt, largeTokensData.aivNum / 4U);

    auto manyTokens = large;
    manyTokens.caseName = "stage_fp32_ep8_truly_multi_stage";
    manyTokens.gradFetchedShape = {2100000, 512};
    manyTokens.permShape = {2100000};
    manyTokens.recvLocalEntryShape = {16800000};
    EngramFetchGradTilingData manyTokensData = {};
    TilingInfo manyTokensInfo;
    run(manyTokens, manyTokensData, manyTokensInfo);
    EXPECT_EQ(manyTokensData.totalRecv, 16800000);
    EXPECT_EQ(manyTokensData.chunkRows, (2LL << 30) / manyTokensData.hiddenBytes);
    EXPECT_EQ(manyTokensData.stageRows, manyTokensData.chunkRows);
    EXPECT_EQ(manyTokensData.sortCoreCnt, manyTokensData.aivNum / 2U);

    // 整段落地不超过预算(totalRecv=800000 行 × 2048B = 1.5GiB <= 4GiB)：即使 2GiB 预算行数 < totalRecv，
    // 也保持单阶段(旧路径：核分区 1/4 sort 核、无多阶段辅助区段)，性能与旧版一致
    auto withinBudget = large;
    withinBudget.caseName = "stage_fp32_ep8_within_budget";
    withinBudget.recvLocalEntryShape = {800000};
    EngramFetchGradTilingData withinBudgetData = {};
    TilingInfo withinBudgetInfo;
    run(withinBudget, withinBudgetData, withinBudgetInfo);
    EXPECT_EQ(withinBudgetData.totalRecv, 800000);
    EXPECT_EQ(withinBudgetData.stageRows, withinBudgetData.totalRecv);
    EXPECT_EQ(withinBudgetData.chunkRows, 0);
    EXPECT_EQ(withinBudgetData.sortCoreCnt, withinBudgetData.aivNum / 4U);
    EXPECT_GE(withinBudgetInfo.workspaceSizes.at(0),
              (withinBudgetData.numTokens + withinBudgetData.totalRecv) * rowBytes);

    // 小负载(totalRecv=16)：单阶段，chunkRows=0，workspace 与旧版一致(16MiB 系统区 + 2MiB 对齐内)
    EngramFetchGradTilingData small = {};
    TilingInfo smallInfo;
    run(*fp32, small, smallInfo);
    EXPECT_EQ(small.stageRows, small.totalRecv);
    EXPECT_EQ(small.chunkRows, 0);
    EXPECT_LT(smallInfo.workspaceSizes.at(0), static_cast<int64_t>(24U * 1024U * 1024U));

    // bf16 梯度、hidden=512(行 1KiB)：整段落地 3000000 行 = 2.9GiB <= 4GiB 预算 => 单阶段，chunkRows=0
    auto largeBf16 = large;
    largeBf16.caseName = "stage_bf16_ep8_small_row";
    largeBf16.gradFetchedDtype = ge::DT_BF16;
    largeBf16.gradUniqueDtype = ge::DT_BF16;
    EngramFetchGradTilingData bf16Data = {};
    TilingInfo bf16Info;
    run(largeBf16, bf16Data, bf16Info);
    EXPECT_EQ(bf16Data.stageRows, bf16Data.totalRecv);
    EXPECT_EQ(bf16Data.chunkRows, 0);

    auto wideBf16 = large;
    wideBf16.caseName = "stage_bf16_ep8_wide_row";
    wideBf16.gradFetchedDtype = ge::DT_BF16;
    wideBf16.gradUniqueDtype = ge::DT_BF16;
    wideBf16.gradFetchedShape = {100000, 5120};
    wideBf16.gradUniqueShape = {4, 5120};
    EngramFetchGradTilingData wideBf16Data = {};
    TilingInfo wideBf16Info;
    run(wideBf16, wideBf16Data, wideBf16Info);
    EXPECT_EQ(wideBf16Data.chunkRows, (2LL << 30) / wideBf16Data.hiddenBytes);
    EXPECT_EQ(wideBf16Data.stageRows, wideBf16Data.chunkRows);
    EXPECT_NE(wideBf16Data.chunkElems, 0U);
    // 非 fp32 输出：跨块 unique 的 fp32 部分和表 = min(numEntriesPerRank, totalRecv) 行 × hiddenDim fp32
    EXPECT_EQ(wideBf16Data.stageAccumRows, 4);
    const int64_t bf16RowBytes = wideBf16Data.hiddenBytes;
    EXPECT_GE(wideBf16Info.workspaceSizes.at(0),
              (wideBf16Data.numTokens + 2 * wideBf16Data.stageRows) * bf16RowBytes +
                  wideBf16Data.stageAccumRows * wideBf16Data.hiddenDim * static_cast<int64_t>(sizeof(float)));
    EXPECT_LT(wideBf16Info.workspaceSizes.at(0), wideBf16Data.totalRecv * bf16RowBytes);

    // 非 fp32 输出且 unique 数上界 = totalRecv(无去重)：部分和表(4B/元素)比整段落地(2B/元素)还大，退回单阶段
    auto wideBf16NoDup = wideBf16;
    wideBf16NoDup.caseName = "stage_bf16_ep8_wide_row_no_dup";
    wideBf16NoDup.gradUniqueShape = {3000000, 5120};
    wideBf16NoDup.uniqueLocalEntryShape = {3000000};
    wideBf16NoDup.numEntriesPerRank = 3000000;
    EngramFetchGradTilingData noDupData = {};
    TilingInfo noDupInfo;
    run(wideBf16NoDup, noDupData, noDupInfo);
    EXPECT_EQ(noDupData.chunkRows, 0);
    EXPECT_EQ(noDupData.stageRows, noDupData.totalRecv);
    EXPECT_EQ(noDupData.stageAccumRows, 0);

    // fp16 大 hidden=8192(行 16KiB，需 cast 缓冲)：整行放不进 UB 池 => 分块模式(chunkElems!=0)，
    // 同样按 stageRows 分阶段(预算 2GiB/16KiB = 131072 行 => chunkRows=131072)
    auto chunkFp16 = large;
    chunkFp16.caseName = "stage_fp16_ep8_chunk_mode";
    chunkFp16.gradFetchedDtype = ge::DT_FLOAT16;
    chunkFp16.gradUniqueDtype = ge::DT_FLOAT16;
    chunkFp16.gradFetchedShape = {100000, 8192};
    chunkFp16.gradUniqueShape = {4, 8192};
    EngramFetchGradTilingData chunkData = {};
    TilingInfo chunkInfo;
    run(chunkFp16, chunkData, chunkInfo);
    EXPECT_NE(chunkData.chunkElems, 0U);
    EXPECT_LT(chunkData.stageRows, chunkData.totalRecv);
    EXPECT_EQ(chunkData.chunkRows, 131072);
    EXPECT_EQ(chunkData.stageRows, chunkData.chunkRows);
    EXPECT_EQ(chunkData.stageAccumRows, 4);
    const int64_t chunkRowBytes = chunkData.hiddenBytes;
    EXPECT_LT(chunkInfo.workspaceSizes.at(0), chunkData.totalRecv * chunkRowBytes);
}

TEST(EngramFetchGradLandingStage, SortCoreDivisorIsRankInvariant)
{
    const auto* bf16 = std::find_if(std::begin(g_testCases), std::end(g_testCases),
                                    [](const auto& test) { return test.caseName == "success_bf16_basic"; });
    ASSERT_NE(bf16, std::end(g_testCases));
    auto run = [](const EngramFetchGradTestParam& param, EngramFetchGradTilingData& data) {
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(BuildTilingContextPara(param), info));
        ASSERT_GE(info.tilingDataSize, sizeof(data));
        std::memcpy(&data, info.tilingData.get(), sizeof(data));
    };
    auto smallTokens = *bf16;
    smallTokens.caseName = "stage_core_divisor_rank_small_tokens";
    smallTokens.gradFetchedShape = {128, 512};
    smallTokens.permShape = {128};
    smallTokens.sendCountsShape = {32};
    smallTokens.recvCountsShape = {4};
    smallTokens.recvLocalEntryShape = {20971520};
    smallTokens.gradUniqueShape = {2000000, 512};
    smallTokens.uniqueLocalEntryShape = {2000000};
    smallTokens.numEntriesPerRank = 2000000;
    EngramFetchGradTilingData smallData = {};
    run(smallTokens, smallData);
    ASSERT_EQ(smallData.rankSize, 4U);
    ASSERT_EQ(smallData.totalRecv, 20971520);
    EXPECT_EQ(smallData.chunkRows, (2LL << 30) / smallData.hiddenBytes);
    EXPECT_EQ(smallData.stageAccumRows, 2000000);

    auto manyTokens = smallTokens;
    manyTokens.caseName = "stage_core_divisor_rank_many_tokens";
    manyTokens.gradFetchedShape = {1048576, 512};
    manyTokens.permShape = {1048576};
    EngramFetchGradTilingData manyData = {};
    run(manyTokens, manyData);
    EXPECT_EQ(manyData.chunkRows, smallData.chunkRows);
    EXPECT_EQ(manyData.stageAccumRows, smallData.stageAccumRows);

    // predictedRecv(5242880) > 2×predictChunkRows(1048576) -> 多阶段占比，两端一致
    EXPECT_EQ(smallData.sortCoreCnt, manyData.sortCoreCnt);
    EXPECT_EQ(smallData.sortCoreCnt, smallData.aivNum / 2U);

    // 整段落地不超过 4GiB：两端均单阶段，分核比例同样一致(1/4)
    auto smallRecv = smallTokens;
    smallRecv.caseName = "stage_core_divisor_rank_small_recv";
    smallRecv.recvLocalEntryShape = {1000};
    smallRecv.gradUniqueShape = {1000, 512};
    smallRecv.uniqueLocalEntryShape = {1000};
    smallRecv.numEntriesPerRank = 1000;
    EngramFetchGradTilingData smallRecvData = {};
    run(smallRecv, smallRecvData);
    EXPECT_EQ(smallRecvData.chunkRows, 0);
    EXPECT_EQ(smallRecvData.sortCoreCnt, smallRecvData.aivNum / 4U);
}

INSTANTIATE_TEST_CASE_P(EngramFetchGradTilingUT, EngramFetchGradArch35TilingTest, testing::ValuesIn(g_testCases));

} // namespace EngramFetchGradUT
