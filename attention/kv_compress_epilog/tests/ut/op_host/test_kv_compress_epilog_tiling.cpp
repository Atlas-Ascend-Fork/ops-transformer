/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>
#include "tiling/platform/platform_ascendc.h"
#include "tiling_case_executor.h"
#include "../../../op_host/kv_compress_epilog_tiling.h"
#include "../../../op_host/arch22/kv_compress_epilog_tiling_arch22.h"
#include "../../../op_host/arch35/kv_compress_epilog_tiling_arch35.h"

static optiling::KvCompressEpilogCompileInfo compileInfo{48, 196608};

class KvCompressEpilogTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "KvCompressEpilogTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "KvCompressEpilogTiling TearDown" << std::endl;
    }
};

TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_e8m0)
{
    gert::TilingContextPara optilingContextPara(
        "KvCompressEpilog",
        {
            // cache: 4D [blockNum, blockSize, 1, headDim] = [128,16,1,384], num_slots=2048
            {{{128, 16, 1, 384}, {128, 16, 1, 384}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{1024, 256}, {1024, 256}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{128, 16, 1, 384}, {128, 16, 1, 384}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
        },
        &compileInfo, "Ascend950", compileInfo.coreNum, compileInfo.ubSize);
    ExecuteTestCase(optilingContextPara, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max());
}

// mode2: rope hifloat8 静态量化 + nope FLOAT4_E2M1 per-group 动态量化。
// d=256 -> nope=192, 可被 16/32/64 整除; tiling key 应为 2。
static gert::TilingContextPara MakeMode2Para(int64_t groupSize)
{
    return gert::TilingContextPara("KvCompressEpilog",
                                   {
                                       // cache: 4D [blockNum, blockSize, 1, headDim] = [128,16,1,384], num_slots=2048
                                       {{{128, 16, 1, 384}, {128, 16, 1, 384}}, ge::DT_UINT8, ge::FORMAT_ND},
                                       {{{1024, 256}, {1024, 256}}, ge::DT_BF16, ge::FORMAT_ND},
                                       {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                   },
                                   {
                                       {{{128, 16, 1, 384}, {128, 16, 1, 384}}, ge::DT_UINT8, ge::FORMAT_ND},
                                   },
                                   {
                                       {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(groupSize)},
                                       {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                       {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                       {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(2.0f)},
                                   },
                                   &compileInfo, "Ascend950", compileInfo.coreNum, compileInfo.ubSize);
}

TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_hif8_fp4_group64)
{
    auto para = MakeMode2Para(64);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL); // 单一 tiling key 0
}

TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_hif8_fp4_group32)
{
    auto para = MakeMode2Para(32);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL); // 单一 tiling key 0
}

TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_hif8_fp4_group16)
{
    auto para = MakeMode2Para(16);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL); // 单一 tiling key 0
}

// mode2 仅支持 group_size in {16,32,64}, 其它取值应 tiling 失败。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_hif8_fp4_bad_group)
{
    auto para = MakeMode2Para(128);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// ---------------------------------------------------------------------------
// Reading B + 4D-only 契约: cache 必须为 4D [blockNum, blockSize, 1, headDim]。
//   headDim(末维, 每 token 行宽) 由 cache 自身决定; 算子每行写出 kvCacheCol 字节:
//   - E8M0(mode1) 不补齐: kvCacheCol = concatCol;
//   - 其它模式 32B 对齐:  kvCacheCol = RoundUp(concatCol, 32);
//   单条校验(Reading B): headDim >= kvCacheCol (否则散写越界到下一行)。
// 下列用例统一使用 x=[bs,256] bf16(d=256), 通过 cache 末维直接控制 headDim。
//   d=256 时: scaleCol=CeilDiv(256-64,64)=3
//     mode1(E8M0) concatCol = (256-64)+128+3*1 = 323, kvCacheCol = 323(不补齐);
//     mode0(bf16)  concatCol = (256-64)+128+3*2 = 326, kvCacheCol = RoundUp(326,32)=352。
// cache 4D 用 [2048,1,1,headDim] (blockNum=2048, blockSize=1) 直接以末维控制 headDim。
// ---------------------------------------------------------------------------
static gert::TilingContextPara MakeHeadDimPara(int64_t quantMode, int64_t headDim, int64_t groupSize = 128)
{
    return gert::TilingContextPara("KvCompressEpilog",
                                   {
                                       // cache 4D, 末维=headDim
                                       {{{2048, 1, 1, headDim}, {2048, 1, 1, headDim}}, ge::DT_UINT8, ge::FORMAT_ND},
                                       {{{1024, 256}, {1024, 256}}, ge::DT_BF16, ge::FORMAT_ND}, // x: d=256
                                       {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                   },
                                   {
                                       {{{2048, 1, 1, headDim}, {2048, 1, 1, headDim}}, ge::DT_UINT8, ge::FORMAT_ND},
                                   },
                                   {
                                       {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(groupSize)},
                                       {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(quantMode)},
                                       {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                       {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                   },
                                   &compileInfo, "Ascend950", compileInfo.coreNum, compileInfo.ubSize);
}

// (a) E8M0 + 非 32 对齐 headDim(=concatCol+1=324) -> 成功。
//     若仍按旧逻辑 RoundUp(concatCol,128)=384, 则 kvCacheCol(384) > headDim(324) 会触发越界校验失败;
//     成功本身即证明 E8M0 不补齐(kvCacheCol == concatCol == 323 <= 324)。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_e8m0_headdim_unaligned_ok)
{
    auto para = MakeHeadDimPara(/*quantMode=*/1, /*headDim=*/324);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max());
}

// (b) mode0(group_bf16) + 32 对齐 kvCacheCol(=352) 且 headDim(384) > kvCacheCol -> 成功。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_mode0_headdim_aligned_ok)
{
    auto para = MakeHeadDimPara(/*quantMode=*/0, /*headDim=*/384);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max());
}

// (c) 错误: headDim(320) < kvCacheCol(=concatCol=323) -> GRAPH_FAILED (cache 行宽不足, 写出越界)。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_headdim_le_concat_fail)
{
    auto para = MakeHeadDimPara(/*quantMode=*/1, /*headDim=*/320);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (d) 错误: 非 E8M0, concatCol(326) < headDim(340) < RoundUp(concatCol,32)(352) -> GRAPH_FAILED
//     (能容纳 concat 数据, 但 32B 对齐后 kvCacheCol(352) > headDim(340) 写出会越界)。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_mode0_pad_overflow_fail)
{
    auto para = MakeHeadDimPara(/*quantMode=*/0, /*headDim=*/340);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (e) 边界成功: headDim == kvCacheCol。
//     E8M0 d=256 -> kvCacheCol=323, headDim=323 (恰好相等) -> 成功 (headDim>=kvCacheCol)。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_e8m0_headdim_eq_kvcachecol_ok)
{
    auto para = MakeHeadDimPara(/*quantMode=*/1, /*headDim=*/323);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max());
}

// (e2) 边界成功: mode0 d=256 -> kvCacheCol=352, headDim=352 (恰好相等) -> 成功。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_mode0_headdim_eq_kvcachecol_ok)
{
    auto para = MakeHeadDimPara(/*quantMode=*/0, /*headDim=*/352);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, std::numeric_limits<uint64_t>::max());
}

// ---------------------------------------------------------------------------
// 4D-only 契约门禁: cache 逻辑 shape 必须恰为 4D [blockNum, blockSize, 1, headDim]。
// ---------------------------------------------------------------------------
// (f) 错误: 2D cache (旧 [num_slots, kvCacheCol] 布局) -> GRAPH_FAILED (维数 != 4)。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_cache_2d_rejected)
{
    gert::TilingContextPara para("KvCompressEpilog",
                                 {
                                     {{{2048, 384}, {2048, 384}}, ge::DT_UINT8, ge::FORMAT_ND}, // 2D cache, 不再支持
                                     {{{1024, 256}, {1024, 256}}, ge::DT_BF16, ge::FORMAT_ND},
                                     {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{2048, 384}, {2048, 384}}, ge::DT_UINT8, ge::FORMAT_ND},
                                 },
                                 {
                                     {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
                                     {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                     {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                     {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                 },
                                 &compileInfo, "Ascend950", compileInfo.coreNum, compileInfo.ubSize);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (g) 错误: 4D cache 但倒数第二维 != 1 ([128,16,2,384]) -> GRAPH_FAILED。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_cache_dim2_not_one_rejected)
{
    gert::TilingContextPara para(
        "KvCompressEpilog",
        {
            {{{128, 16, 2, 384}, {128, 16, 2, 384}}, ge::DT_UINT8, ge::FORMAT_ND}, // dim2=2, 非法
            {{{1024, 256}, {1024, 256}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{128, 16, 2, 384}, {128, 16, 2, 384}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
        },
        &compileInfo, "Ascend950", compileInfo.coreNum, compileInfo.ubSize);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// ==================== mode 3/4/5/6 全行量化用例 ====================
// d=512: mode3 dataCol=512,scaleCol=16,concatCol=544,kvCacheCol=544
//        mode4-g32 dataCol=256,scaleCol=16,concatCol=288,kvCacheCol=288
//        mode4-g16 dataCol=256,scaleCol=32,concatCol=320,kvCacheCol=320
//        mode5 dataCol=256,scaleCol=8(fp32),scaleBytes=32,concatCol=288
//        mode6 dataCol=512,scaleCol=0,concatCol=512
// mode5(HiF4) 仅 9201/9202 芯片支持，单测 SoC 需传 "Ascend960DT"(DAV_9201)；
// 其余 arch35 用例仍用 "Ascend950"(DAV_3510)。
static gert::TilingContextPara MakeMxfpPara(std::initializer_list<int64_t> cacheShape, ge::DataType cacheDtype,
                                            int64_t mode, int64_t group, float xScale = 1.0f, int64_t d = 512,
                                            const char* soc = "Ascend950", int64_t tokens = 1024,
                                            ge::DataType slotDtype = ge::DT_INT32)
{
    const gert::StorageShape cacheStorageShape(cacheShape, cacheShape);
    return gert::TilingContextPara("KvCompressEpilog",
                                   {
                                       {cacheStorageShape, cacheDtype, ge::FORMAT_ND},
                                       {{{tokens, d}, {tokens, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                       {{{tokens}, {tokens}}, slotDtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {cacheStorageShape, cacheDtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(group)},
                                       {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(mode)},
                                       {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                       {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(xScale)},
                                   },
                                   &compileInfo, soc, compileInfo.coreNum, compileInfo.ubSize);
}

// mode3 MXFP8-e4m3 layout1(2D): key=2000, workspace=32
TEST_F(KvCompressEpilogTiling, mxfp8_e4m3_layout1_key2000)
{
    auto para = MakeMxfpPara({2048, 544}, ge::DT_FLOAT8_E4M3FN, 3, 32);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2000, "", {0});
}

// mode3 MXFP8-e5m2 layout1(2D): key=2000
TEST_F(KvCompressEpilogTiling, mxfp8_e5m2_layout1_key2000)
{
    auto para = MakeMxfpPara({2048, 544}, ge::DT_FLOAT8_E5M2, 3, 32);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2000, "", {0});
}

// mode4 MXFP4-g32 layout1(2D): key=2001
TEST_F(KvCompressEpilogTiling, mxfp4_g32_layout1_key2001)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_UINT8, 4, 32);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2001, "", {0});
}

// mode4 MXFP4-g16 layout1(2D) 主场景: key=2002
TEST_F(KvCompressEpilogTiling, mxfp4_g16_layout1_key2002)
{
    auto para = MakeMxfpPara({2048, 320}, ge::DT_UINT8, 4, 16);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2002, "", {0});
}

// layout1 无 pad：cache 尾轴只要求 >= concatCol（不再要求 RoundUp(concatCol,32)）。
// d=128/g16 -> concatCol=80（旧对齐值 96）；d=128/g32 -> concatCol=72（旧 96）；
// d=128/mode3 -> concatCol=136（旧 160）。
TEST_F(KvCompressEpilogTiling, mxfp4_g16_layout1_row_eq_concat_ok)
{
    auto para = MakeMxfpPara({2048, 80}, ge::DT_UINT8, 4, 16, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2002, "", {0});
}

TEST_F(KvCompressEpilogTiling, mxfp4_g16_layout1_row_between_concat_and_old_align_ok)
{
    auto para = MakeMxfpPara({2048, 88}, ge::DT_UINT8, 4, 16, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2002, "", {0});
}

TEST_F(KvCompressEpilogTiling, mxfp4_g16_layout1_row_below_concat_rejected)
{
    auto para = MakeMxfpPara({2048, 79}, ge::DT_UINT8, 4, 16, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, mxfp4_g32_layout1_row_eq_concat_ok)
{
    auto para = MakeMxfpPara({2048, 72}, ge::DT_UINT8, 4, 32, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2001, "", {0});
}

TEST_F(KvCompressEpilogTiling, mxfp4_g32_layout1_row_below_concat_rejected)
{
    auto para = MakeMxfpPara({2048, 71}, ge::DT_UINT8, 4, 32, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, mxfp8_layout1_row_eq_concat_ok)
{
    auto para = MakeMxfpPara({2048, 136}, ge::DT_FLOAT8_E4M3FN, 3, 32, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2000, "", {0});
}

TEST_F(KvCompressEpilogTiling, mxfp8_layout1_row_below_concat_rejected)
{
    auto para = MakeMxfpPara({2048, 135}, ge::DT_FLOAT8_E4M3FN, 3, 32, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// mode3 MXFP8-e4m3 layout2(4D): key=2100
TEST_F(KvCompressEpilogTiling, mxfp8_e4m3_layout2_key2100)
{
    auto para = MakeMxfpPara({128, 16, 1, 544}, ge::DT_FLOAT8_E4M3FN, 3, 32);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2100, "", {0});
}

// mode4 MXFP4-g32 layout2(4D): key=2101
TEST_F(KvCompressEpilogTiling, mxfp4_g32_layout2_key2101)
{
    auto para = MakeMxfpPara({128, 16, 1, 288}, ge::DT_UINT8, 4, 32);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2101, "", {0});
}

// mode4 MXFP4-g16 layout2(4D): key=2102
TEST_F(KvCompressEpilogTiling, mxfp4_g16_layout2_key2102)
{
    auto para = MakeMxfpPara({128, 16, 1, 320}, ge::DT_UINT8, 4, 16);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2102, "", {0});
}

// (负) mode3 搭配 uint8 cache -> dtype 不匹配
TEST_F(KvCompressEpilogTiling, mxfp8_uint8_cache_rejected)
{
    auto para = MakeMxfpPara({2048, 544}, ge::DT_UINT8, 3, 32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// ---------------------------------------------------------------------------
// arch22 (DAV_2201, SoC Ascend910B) quant_mode=1: rope bf16 位型直通 + nope per-group int8 动态量化。
//   x 必须 2D [bs, 512] (前 448 列 nope, 后 64 列 rope); quant_group_size 恒 64;
//   行格式 128B(rope) + 448B(nope int8) + 14B(scale bf16 x7) + 18B(pad) = kvCacheCol 608, headDim >= 608。
// ---------------------------------------------------------------------------
static gert::TilingContextPara MakeInt8Para(int64_t bs, int64_t d, int64_t headDim, int64_t groupSize,
                                            int64_t quantMode, ge::DataType slotDtype, const char* soc,
                                            int64_t blockNum = 128, int64_t blockSize = 16, int64_t dim2 = 1)
{
    return gert::TilingContextPara(
        "KvCompressEpilog",
        {
            {{{blockNum, blockSize, dim2, headDim}, {blockNum, blockSize, dim2, headDim}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{bs, d}, {bs, d}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{bs}, {bs}}, slotDtype, ge::FORMAT_ND},
        },
        {
            {{{blockNum, blockSize, dim2, headDim}, {blockNum, blockSize, dim2, headDim}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(groupSize)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(quantMode)},
            {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
            {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
        },
        &compileInfo, soc, compileInfo.coreNum, compileInfo.ubSize);
}

// (h) 正常路径: INT8 + slot int32, headDim=608 (=kvCacheCol), bs=1024 -> 成功, tilingKey=0。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_int32)
{
    auto para = MakeInt8Para(1024, 512, 608, 64, 1, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL);
}

// (i) 正常路径: INT8 + slot int64 -> 成功, tilingKey=0 (dtype 差异由 kernel 模板承载)。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_int64)
{
    auto para = MakeInt8Para(1024, 512, 608, 64, 1, ge::DT_INT64, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL);
}

// (j) 正常路径: bs=1 单核边界 -> 成功。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_bs1)
{
    auto para = MakeInt8Para(1, 512, 608, 64, 1, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL);
}

// (k) 正常路径: headDim=640 > kvCacheCol(608), 尾部保留 -> 成功。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_headdim640)
{
    auto para = MakeInt8Para(1024, 512, 640, 64, 1, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL);
}

// (l) 正常路径: blockNum 维非连续分页 cache (blockStride=10240 > blockSize*headDim=16*640) -> 成功。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_noncontiguous_block)
{
    auto para = MakeInt8Para(1024, 512, 608, 64, 1, ge::DT_INT32, "Ascend910B", 5, 16, 1);
    // view shape [5,16,1,608], storage 行宽 640: strides = {16*640, 640, 640, 1}
    para.inputTensorDesc_[0].hasStride_ = true;
    para.inputTensorDesc_[0].stride_.SetDimNum(4);
    para.inputTensorDesc_[0].stride_.SetStride(0, 16 * 640);
    para.inputTensorDesc_[0].stride_.SetStride(1, 640);
    para.inputTensorDesc_[0].stride_.SetStride(2, 640);
    para.inputTensorDesc_[0].stride_.SetStride(3, 1);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0UL);
}

// (m) 错误: d != 512 (d=448) -> GRAPH_FAILED。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_d_not_512)
{
    auto para = MakeInt8Para(1024, 448, 608, 64, 1, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (n) 错误: quant_group_size != 64 (group=32) -> GRAPH_FAILED。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_group_not_64)
{
    auto para = MakeInt8Para(1024, 512, 608, 32, 1, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (o) 错误: headDim(576) < kvCacheCol(608) -> GRAPH_FAILED。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_headdim_lt_608)
{
    auto para = MakeInt8Para(1024, 512, 576, 64, 1, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (p) 错误: cache dim2 != 1 -> GRAPH_FAILED。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_int8_dim2_not_one)
{
    auto para = MakeInt8Para(1024, 512, 608, 64, 1, ge::DT_INT32, "Ascend910B", 128, 16, 2);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (q) 错误: arch22 上 quant_mode 0/2 显式报错 -> GRAPH_FAILED。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_mode0_rejected)
{
    auto para = MakeInt8Para(1024, 512, 608, 64, 0, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch22_mode2_rejected)
{
    auto para = MakeInt8Para(1024, 512, 608, 64, 2, ge::DT_INT32, "Ascend910B");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (r) 错误: arch35 (Ascend950) 上 quant_mode=7 仅支持 quant_group_size=32，传入 64 应返回 GRAPH_FAILED。
TEST_F(KvCompressEpilogTiling, kv_compress_epilog_tiling_arch35_mode7_rejected)
{
    auto para = MakeInt8Para(1024, 512, 608, 64, 7, ge::DT_INT32, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode4 搭配 fp8 cache -> dtype 不匹配
TEST_F(KvCompressEpilogTiling, mxfp4_fp8_cache_rejected)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_FLOAT8_E4M3FN, 4, 32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode3 仅支持 group=32
TEST_F(KvCompressEpilogTiling, mxfp8_group16_rejected)
{
    auto para = MakeMxfpPara({2048, 544}, ge::DT_FLOAT8_E4M3FN, 3, 16);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode4 仅支持 group 16/32
TEST_F(KvCompressEpilogTiling, mxfp4_group64_rejected)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_UINT8, 4, 64);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) cache rank=3 非法
TEST_F(KvCompressEpilogTiling, mxfp_cache_rank3_rejected)
{
    auto para = MakeMxfpPara({64, 16, 544}, ge::DT_UINT8, 4, 32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) layout2 dim2 != 1
TEST_F(KvCompressEpilogTiling, mxfp_layout2_dim2_not_one_rejected)
{
    auto para = MakeMxfpPara({64, 16, 2, 320}, ge::DT_UINT8, 4, 16);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) layout1 行宽不足（rowStride=512 < kvCacheCol=544）
TEST_F(KvCompressEpilogTiling, mxfp_layout1_row_too_narrow_rejected)
{
    auto para = MakeMxfpPara({2048, 512}, ge::DT_FLOAT8_E4M3FN, 3, 32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) layout2 行宽不足（cacheCol=256 < tokenBundle=288）
TEST_F(KvCompressEpilogTiling, mxfp_layout2_row_too_narrow_rejected)
{
    auto para = MakeMxfpPara({64, 16, 1, 256}, ge::DT_UINT8, 4, 32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode3/4 的 x_scale 必须为 1.0
TEST_F(KvCompressEpilogTiling, mxfp_xscale_not_one_rejected)
{
    auto para = MakeMxfpPara({2048, 544}, ge::DT_FLOAT8_E4M3FN, 3, 32, 2.0f);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) d 不能被 group 整除（d=520, 520%16!=0）
TEST_F(KvCompressEpilogTiling, mxfp_d_not_divisible_rejected)
{
    gert::TilingContextPara para("KvCompressEpilog",
                                 {
                                     {{{2048, 336}, {2048, 336}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     {{{1024, 520}, {1024, 520}}, ge::DT_BF16, ge::FORMAT_ND},
                                     {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{2048, 336}, {2048, 336}}, ge::DT_UINT8, ge::FORMAT_ND},
                                 },
                                 {
                                     {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                     {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                     {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                     {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                 },
                                 &compileInfo, "Ascend950", compileInfo.coreNum, compileInfo.ubSize);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode3/4 的 d 须为 128 的倍数（d=96: 96%16==0 通过 group 校验, 但 96%128!=0）
TEST_F(KvCompressEpilogTiling, mxfp_d_not_multiple_of_128_rejected)
{
    gert::TilingContextPara para("KvCompressEpilog",
                                 {
                                     {{{2048, 160}, {2048, 160}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     {{{1024, 96}, {1024, 96}}, ge::DT_BF16, ge::FORMAT_ND},
                                     {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{2048, 160}, {2048, 160}}, ge::DT_UINT8, ge::FORMAT_ND},
                                 },
                                 {
                                     {"quant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
                                     {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4)},
                                     {"round_scale", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                     {"x_scale", Ops::Transformer::AnyValue::CreateFrom<float>(1.0f)},
                                 },
                                 &compileInfo, "Ascend950", compileInfo.coreNum, compileInfo.ubSize);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// ==================== 非连续 cache view stride 注入（缺陷 D-3 / 交付条件 C3） ====================
// 生产形态: 分页 KV 块表跳转, cache 为非连续 view。tiling 须从 cache descriptor 的 view stride
// 派生物理行步长/块步长(替代 v2 的 block_stride attr)并落到 TilingData。注入方式: cache 输入
// TensorDescription 挂 stride_(tiling_case_executor 走 TensorV2 路径, InputIsView() 为真)。
// 注: TilingData 序列化为 int64 槽位、序与 op_host 字段声明序一致(scalesAttr float 占 1 槽)。
namespace {
constexpr size_t TD_KV_CACHE_COL = 2;
constexpr size_t TD_KV_CACHE_ROW_STRIDE = 3;
constexpr size_t TD_KV_CACHE_BLOCK_SIZE = 4;
constexpr size_t TD_KV_CACHE_BLOCK_STRIDE = 5;
constexpr size_t TD_LAYOUT = 21;
constexpr size_t TD_CACHE_ROWS = 22;

// 读 TilingData 序列化 buffer 的第 slot 个 int64 字段（槽位序见上方说明）。
int64_t TdSlot(const TilingInfo& info, size_t slot)
{
    EXPECT_GE(info.tilingDataSize, (slot + 1) * sizeof(int64_t));
    return reinterpret_cast<const int64_t*>(info.tilingData.get())[slot];
}
} // namespace

// 同 MakeMxfpPara，并为 cache 输入描述挂 view stride（cacheStrides 元素序与 cache 各维一致）。
static gert::TilingContextPara MakeMxfpStridedPara(std::initializer_list<int64_t> cacheShape, ge::DataType cacheDtype,
                                                   int64_t mode, int64_t group,
                                                   std::initializer_list<int64_t> cacheStrides)
{
    auto para = MakeMxfpPara(cacheShape, cacheDtype, mode, group);
    auto& cacheDesc = para.inputTensorDesc_[0];
    cacheDesc.stride_ = gert::Stride(cacheStrides);
    cacheDesc.hasStride_ = true;
    return para;
}

// (正) layout1 加宽行 view: mode3 d=512 -> kvCacheCol=544, 物理行步长 576(32B 对齐加宽)。
//      逻辑 [2048, 544] + stride {576, 1}: tiling 须从 view stride(0) 派生 kvCacheRowStride=576
//      (而非逻辑列宽 544), 行尾 [544, 576) 不写。
TEST_F(KvCompressEpilogTiling, mxfp8_layout1_strided_row_view_ok)
{
    auto para = MakeMxfpStridedPara({2048, 544}, ge::DT_FLOAT8_E4M3FN, 3, 32, {576, 1});
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 2000UL);
    EXPECT_EQ(TdSlot(info, TD_LAYOUT), 1);
    EXPECT_EQ(TdSlot(info, TD_CACHE_ROWS), 2048);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_COL), 544);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_ROW_STRIDE), 576);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_BLOCK_SIZE), 1);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_BLOCK_STRIDE), 576);
}

// (正) layout2 非连续块(块表跳转): mode4-g16 d=512 -> bundle=320, cacheCol=320, blockSize=16。
//      连续 blockStride 应为 16*320=5120, 注入 5248(5120+128, 32B 对齐): tiling 须从 view
//      stride(0) 派生 kvCacheBlockStride=5248, 块间 128B 间隙不写。
TEST_F(KvCompressEpilogTiling, mxfp4_layout2_strided_noncontig_ok)
{
    auto para = MakeMxfpStridedPara({128, 16, 1, 320}, ge::DT_UINT8, 4, 16, {5248, 320, 320, 1});
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 2102UL);
    EXPECT_EQ(TdSlot(info, TD_LAYOUT), 2);
    EXPECT_EQ(TdSlot(info, TD_CACHE_ROWS), 2048);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_ROW_STRIDE), 320);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_BLOCK_SIZE), 16);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_BLOCK_STRIDE), 5248);
}

// (正) layout2 加宽行 + 非连续块组合: cacheCol=352(> bundle 320), blockStride=5760(> 16*352=5632)。
//      同时覆盖"行加宽"与"块间隙"两条不写路径的 tiling 推导。
TEST_F(KvCompressEpilogTiling, mxfp4_layout2_strided_widened_noncontig_ok)
{
    auto para = MakeMxfpStridedPara({128, 16, 1, 352}, ge::DT_UINT8, 4, 16, {5760, 352, 352, 1});
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 2102UL);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_ROW_STRIDE), 352);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_BLOCK_STRIDE), 5760);
}

// (负) layout2 view 派生 blockStride(4096) < blockSize*cacheCol(5120) -> GRAPH_FAILED。
//      证明约束用的是"派生步长"而非连续回退值。
TEST_F(KvCompressEpilogTiling, mxfp4_layout2_blockstride_too_small_rejected)
{
    auto para = MakeMxfpStridedPara({128, 16, 1, 320}, ge::DT_UINT8, 4, 16, {4096, 320, 320, 1});
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (正) layout2 view 派生 blockStride(5121) 非 32B 对齐：只校验 >= blockSize*cacheCol，放行。
//      32B 对齐为建议值，不再作为拒绝条件。
TEST_F(KvCompressEpilogTiling, mxfp4_layout2_blockstride_unaligned_ok)
{
    auto para = MakeMxfpStridedPara({128, 16, 1, 320}, ge::DT_UINT8, 4, 16, {5121, 320, 320, 1});
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 2102UL);
    EXPECT_EQ(TdSlot(info, TD_LAYOUT), 2);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_ROW_STRIDE), 320);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_BLOCK_SIZE), 16);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_BLOCK_STRIDE), 5121);
}

// (负) layout1 view 派生行步长(512) < kvCacheCol(544) -> GRAPH_FAILED(行宽不足, 写出越界)。
//      证明约束用的是 view stride(0) 派生值而非逻辑列宽 544。
TEST_F(KvCompressEpilogTiling, mxfp8_layout1_strided_row_too_narrow_rejected)
{
    auto para = MakeMxfpStridedPara({2048, 544}, ge::DT_FLOAT8_E4M3FN, 3, 32, {512, 1});
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// ==================== mode 5 (HiF4 全尾轴量化) 用例 ====================
// 行格式 [data d/2 B][scale (d/64)*4 B]，2D -> key 3000，4D -> key 3100；
// 仅 9201/9202 支持，成功用例须用 "Ascend960DT"。

// mode5 d=512 layout1(2D): dataCol=256 + scale(8*4)=32 -> concatCol=288, key=3000
TEST_F(KvCompressEpilogTiling, hif4_layout1_key3000)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_UINT8, 5, 64, 1.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 3000, "", {0});
}

// mode5 d=512 layout2(4D): [128,16,1,288], key=3100
TEST_F(KvCompressEpilogTiling, hif4_layout2_key3100)
{
    auto para = MakeMxfpPara({128, 16, 1, 288}, ge::DT_UINT8, 5, 64, 1.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 3100, "", {0});
}

// mode5 最小尾轴 d=64（单 group）: concatCol = 32 + 4 = 36，key=3000
TEST_F(KvCompressEpilogTiling, hif4_layout1_min_d64_ok)
{
    auto para = MakeMxfpPara({2048, 36}, ge::DT_UINT8, 5, 64, 1.0f, 64, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 3000, "", {0});
}

// (负) mode5 在非 9201/9202 芯片上（Ascend950, DAV_3510）报错
TEST_F(KvCompressEpilogTiling, hif4_on_unsupported_soc_rejected)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_UINT8, 5, 64, 1.0f, 512, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 的 quant_group_size 必须为 64
TEST_F(KvCompressEpilogTiling, hif4_group_not_64_rejected)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_UINT8, 5, 32, 1.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 的 d 须为 64 的倍数（d=520，520%64!=0）
TEST_F(KvCompressEpilogTiling, hif4_d_not_multiple_of_64_rejected)
{
    auto para = MakeMxfpPara({2048, 292}, ge::DT_UINT8, 5, 64, 1.0f, 520, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 的 d 上限 8192（d=8256）
TEST_F(KvCompressEpilogTiling, hif4_d_exceed_8192_rejected)
{
    auto para = MakeMxfpPara({2048, 4644}, ge::DT_UINT8, 5, 64, 1.0f, 8256, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 的 x_scale 为保留参数，必须为 1.0
TEST_F(KvCompressEpilogTiling, hif4_xscale_not_one_rejected)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_UINT8, 5, 64, 2.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 的 cache 须为 uint8（fp8 报错）
TEST_F(KvCompressEpilogTiling, hif4_fp8_cache_rejected)
{
    auto para = MakeMxfpPara({2048, 288}, ge::DT_FLOAT8_E4M3FN, 5, 64, 1.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 layout1 行宽不足（287 < concatCol=288）
TEST_F(KvCompressEpilogTiling, hif4_layout1_row_too_narrow_rejected)
{
    auto para = MakeMxfpPara({2048, 287}, ge::DT_UINT8, 5, 64, 1.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 layout2 dim2 != 1
TEST_F(KvCompressEpilogTiling, hif4_layout2_dim2_not_one_rejected)
{
    auto para = MakeMxfpPara({64, 16, 2, 288}, ge::DT_UINT8, 5, 64, 1.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode5 cache rank=3 非法
TEST_F(KvCompressEpilogTiling, hif4_cache_rank3_rejected)
{
    auto para = MakeMxfpPara({64, 16, 288}, ge::DT_UINT8, 5, 64, 1.0f, 512, "Ascend960DT");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// ==================== mode 6 (HiF8 全尾轴静态量化) 用例 ====================
// 行格式 [data d B]（无 scale 段），2D -> key 4000，4D -> key 4100；所有 arch35 芯片支持。
// quant_group_size/round_scale 不生效，x_scale 为整行静态量化系数（可取任意值，含负值）。

// mode6 d=512 layout1(2D): concatCol=d=512, key=4000；
//       group=128（忽略）、x_scale=-2.0（负值、非 1.0 均应放行）用于验证不生效语义。
TEST_F(KvCompressEpilogTiling, hif8_layout1_key4000_arbitrary_group_and_negative_xscale)
{
    auto para = MakeMxfpPara({2048, 512}, ge::DT_UINT8, 6, 128, -2.0f, 512, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 4000, "", {0});
}

// mode6 d=512 layout2(4D): [128,16,1,512], key=4100
TEST_F(KvCompressEpilogTiling, hif8_layout2_key4100)
{
    auto para = MakeMxfpPara({128, 16, 1, 512}, ge::DT_UINT8, 6, 64, 1.0f, 512, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 4100, "", {0});
}

// mode6 d 无需 64 对齐（d=200）: concatCol=200, key=4000
TEST_F(KvCompressEpilogTiling, hif8_d_not_64_aligned_ok)
{
    auto para = MakeMxfpPara({2048, 200}, ge::DT_UINT8, 6, 64, 3.5f, 200, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 4000, "", {0});
}

// mode6 d 上限 8192 成功: concatCol=8192, key=4000
TEST_F(KvCompressEpilogTiling, hif8_d_max_8192_ok)
{
    auto para = MakeMxfpPara({2048, 8192}, ge::DT_UINT8, 6, 64, 1.0f, 8192, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 4000, "", {0});
}

// (负) mode6 的 d 上限 8192（d=8256）
TEST_F(KvCompressEpilogTiling, hif8_d_exceed_8192_rejected)
{
    auto para = MakeMxfpPara({2048, 8256}, ge::DT_UINT8, 6, 64, 1.0f, 8256, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode6 的 cache 须为 uint8（fp8 报错）
TEST_F(KvCompressEpilogTiling, hif8_fp8_cache_rejected)
{
    auto para = MakeMxfpPara({2048, 512}, ge::DT_FLOAT8_E4M3FN, 6, 64, 1.0f, 512, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode6 layout1 行宽不足（511 < d=512）
TEST_F(KvCompressEpilogTiling, hif8_layout1_row_too_narrow_rejected)
{
    auto para = MakeMxfpPara({2048, 511}, ge::DT_UINT8, 6, 64, 1.0f, 512, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode6 layout2 dim2 != 1
TEST_F(KvCompressEpilogTiling, hif8_layout2_dim2_not_one_rejected)
{
    auto para = MakeMxfpPara({64, 16, 2, 512}, ge::DT_UINT8, 6, 64, 1.0f, 512, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

// (负) mode6 cache rank=3 非法
TEST_F(KvCompressEpilogTiling, hif8_cache_rank3_rejected)
{
    auto para = MakeMxfpPara({64, 16, 512}, ge::DT_UINT8, 6, 64, 1.0f, 512, "Ascend950");
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_flat_minimum_dim)
{
    auto para = MakeMxfpPara({7, 68}, ge::DT_UINT8, 7, 32, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2003, "", {0});
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_paged_maximum_dim)
{
    auto para = MakeMxfpPara({2, 2, 1, 8 * 4352}, ge::DT_UINT8, 7, 32, 1.0f, 8192);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2103, "", {0});
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_input_rows_ceil_partition)
{
    // The fixture provides 48 AIVs. Cover fewer rows than cores, exact
    // divisibility, a short final core, and configurations using fewer AIVs.
    const int64_t cases[][4] = {{1, 1, 1, 1},   {47, 47, 1, 1}, {48, 48, 1, 1}, {49, 25, 2, 1},
                                {95, 48, 2, 1}, {96, 48, 2, 2}, {97, 33, 3, 1}, {1024, 47, 22, 12}};
    for (int64_t mode : {7, 8}) {
        const auto dtype = mode == 7 ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN;
        const int64_t record = (mode == 7 ? 256 : 512) + 16;
        for (const auto& test : cases) {
            auto para = MakeMxfpPara({1024, record}, dtype, mode, 32, 1.0f, 512, "Ascend950", test[0]);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(para, info));
            EXPECT_EQ(info.blockNum, static_cast<size_t>(test[1]));
            EXPECT_EQ(TdSlot(info, 13), test[2]); // rowOfFormerBlock
            EXPECT_EQ(TdSlot(info, 14), test[3]); // rowOfTailBlock
            EXPECT_EQ(TdSlot(info, 15), 1);       // rowLoopOfFormerBlock
            EXPECT_EQ(TdSlot(info, 16), 1);       // rowLoopOfTailBlock
            EXPECT_EQ(TdSlot(info, 18), test[2]); // tailRowFactorOfFormerBlock
            EXPECT_EQ(TdSlot(info, 19), test[3]); // tailRowFactorOfTailBlock
        }
    }
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_group32_accepts_64_aligned_rows)
{
    for (int64_t d : {64, 192, 320, 448, 8128}) {
        for (int64_t mode : {7, 8}) {
            const auto dtype = mode == 7 ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN;
            const int64_t record = (mode == 7 ? d / 2 : d) + d / 32;
            auto para = MakeMxfpPara({1024, record}, dtype, mode, 32, 1.0f, d);
            ExecuteTestCase(para, ge::GRAPH_SUCCESS, mode == 7 ? 2003 : 2004, "", {0});
        }
    }
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_group128_rejects_partial_groups)
{
    for (int64_t d : {64, 192, 320, 8128}) {
        auto para = MakeMxfpPara({1024, d + d / 128}, ge::DT_FLOAT8_E4M3FN, 8, 128, 1.0f, d);
        ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
    }
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_ub_boundaries)
{
    constexpr size_t rowFactorField = 17;
    for (int64_t d : {64, 128, 192, 256, 320, 384, 512, 2048, 2112, 8192}) {
        for (int64_t mode : {7, 8}) {
            for (int64_t group : {32, 128}) {
                if ((mode == 7 && group != 32) || d % group != 0) {
                    continue;
                }
                const int64_t data = mode == 7 ? d / 2 : d;
                const int64_t record = data + d / group;
                const auto dtype = mode == 7 ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN;
                auto para = MakeMxfpPara({1024, record}, dtype, mode, group, 1.0f, d);
                const int64_t rowBytes = 2 * d + data + (d / group + 31) / 32 * 32;
                for (int64_t rows : {1, 2, 8, 9, 33}) {
                    // Group 32 pads input loads to 256 values and scale scratch to 64 groups.
                    const int64_t guardBytes = group == 32 ? (256 - d % 256) % 256 * 4 : 512;
                    const int64_t scratchRowBytes = group == 32 ? (d / 32 + 63) / 64 * 64 * 6 : 0;
                    para.ubSize_ = guardBytes + rows * (2 * rowBytes + scratchRowBytes);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(para, info));
                    EXPECT_EQ(TdSlot(info, rowFactorField), rows);
                    --para.ubSize_;
                    if (rows == 1) {
                        ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
                    } else {
                        ASSERT_TRUE(ExecuteTiling(para, info));
                        EXPECT_EQ(TdSlot(info, rowFactorField), rows - 1);
                    }
                }
            }
        }
    }
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_rejects_per_token_bf16_scale_record)
{
    auto para = MakeMxfpPara({32, 72}, ge::DT_UINT8, 7, 32, 1.0f, 128);
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_flat_view_capacity_and_stride)
{
    for (int64_t mode : {7, 8}) {
        const auto dtype = mode == 7 ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN;
        const int64_t record = mode == 7 ? 272 : 528;
        auto para = MakeMxfpStridedPara({64, record}, dtype, mode, 32, {record + 11, 1});
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        EXPECT_EQ(info.tilingKey, mode == 7 ? 2003UL : 2004UL);
        EXPECT_EQ(TdSlot(info, TD_CACHE_ROWS), 64);
        EXPECT_EQ(TdSlot(info, TD_KV_CACHE_ROW_STRIDE), record + 11);
    }
    auto single = MakeMxfpStridedPara({1, 272}, ge::DT_UINT8, 7, 32, {0, 1});
    ExecuteTestCase(single, ge::GRAPH_SUCCESS, 2003, "", {0});
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_rejects_invalid_flat_strides)
{
    auto overlap = MakeMxfpStridedPara({2, 272}, ge::DT_UINT8, 7, 32, {271, 1});
    auto inner = MakeMxfpStridedPara({2, 272}, ge::DT_UINT8, 7, 32, {544, 2});
    ExecuteTestCase(overlap, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
    ExecuteTestCase(inner, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_paged_view_capacity_and_stride)
{
    auto para = MakeMxfpStridedPara({2, 3, 1, 2176}, ge::DT_UINT8, 7, 32, {6561, 2187, 2176, 1});
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 2103UL);
    EXPECT_EQ(TdSlot(info, TD_CACHE_ROWS), 48);
    EXPECT_EQ(TdSlot(info, TD_KV_CACHE_ROW_STRIDE), 2187);
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_rejects_overlapping_physical_rows)
{
    auto para = MakeMxfpStridedPara({2, 3, 1, 2176}, ge::DT_UINT8, 7, 32, {6525, 2175, 2176, 1});
    ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_fp8_layouts_and_groups)
{
    for (auto dtype : {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2}) {
        for (int64_t group : {32, 128}) {
            const int64_t record = 512 + 512 / group;
            auto flat = MakeMxfpPara({64, record}, dtype, 8, group);
            ExecuteTestCase(flat, ge::GRAPH_SUCCESS, 2004, "", {0});
            auto paged = MakeMxfpPara({2, 4, 1, 8 * record}, dtype, 8, group);
            ExecuteTestCase(paged, ge::GRAPH_SUCCESS, 2104, "", {0});
        }
    }
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_rejects_invalid_dim_mode_format_and_group)
{
    for (int64_t dim : {32, 96, 160}) {
        auto fp4 = MakeMxfpPara({2, dim / 2 + dim / 32}, ge::DT_UINT8, 7, 32, 1.0f, dim);
        auto fp8 = MakeMxfpPara({2, dim + dim / 32}, ge::DT_FLOAT8_E4M3FN, 8, 32, 1.0f, dim);
        ExecuteTestCase(fp4, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
        ExecuteTestCase(fp8, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
    }
    for (int64_t mode : {-1, 9}) {
        auto para = MakeMxfpPara({2, 272}, ge::DT_UINT8, mode, 32);
        ExecuteTestCase(para, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
    }
    auto raw = MakeMxfpPara({2, 516}, ge::DT_UINT8, 8, 128);
    auto group64 = MakeMxfpPara({2, 520}, ge::DT_FLOAT8_E5M2, 8, 64);
    ExecuteTestCase(raw, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
    ExecuteTestCase(group64, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_arch_dispatch)
{
    for (int64_t mode : {7, 8}) {
        const auto dtype = mode == 7 ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN;
        const int64_t record = mode == 7 ? 272 : 528;
        // Cover the architectures registered by KvCompressEpilog. Only Arch22 has a separate tiling entry.
        auto arch22 = MakeMxfpPara({32, record}, dtype, mode, 32, 1.0f, 512, "2201");
        ExecuteTestCase(arch22, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
        for (const char* arch : {"3510", "9201", "9202"}) {
            auto para = MakeMxfpPara({32, record}, dtype, mode, 32, 1.0f, 512, arch);
            ExecuteTestCase(para, ge::GRAPH_SUCCESS, mode == 7 ? 2003 : 2004, "", {0});
        }
    }
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_slot_types_and_dim_limit)
{
    for (int64_t mode : {7, 8}) {
        const auto dtype = mode == 7 ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN;
        for (auto slotDtype : {ge::DT_INT32, ge::DT_INT64}) {
            for (int64_t d : {128, 8192, 8320, 16384}) {
                const int64_t record = (mode == 7 ? d / 2 : d) + d / 32;
                for (bool paged : {false, true}) {
                    auto para =
                        paged ?
                            MakeMxfpPara({1, 4, 1, 8 * record}, dtype, mode, 32, 1.0f, d, "Ascend950", 17, slotDtype) :
                            MakeMxfpPara({32, record}, dtype, mode, 32, 1.0f, d, "Ascend950", 17, slotDtype);
                    const bool valid = d <= 8192;
                    ExecuteTestCase(para, valid ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED,
                                    valid ? (mode == 7 ? 2003UL : 2004UL) + (paged ? 100UL : 0UL) :
                                            std::numeric_limits<uint64_t>::max());
                }
            }
        }
        auto invalid =
            MakeMxfpPara({32, mode == 7 ? 68 : 132}, dtype, mode, 32, 1.0f, 128, "Ascend950", 17, ge::DT_INT16);
        ExecuteTestCase(invalid, ge::GRAPH_FAILED, std::numeric_limits<uint64_t>::max());
    }
}

TEST_F(KvCompressEpilogTiling, full_row_fp_e8m0_multitile_former_and_tail_block_fields)
{
    // UB=196608, 48 AIVs, T=40003: former blocks contain 834 rows, the last 805.
    // FP4 has room for four rows with group-level scratch. FP8 fits three rows.
    // Explicit expectations exercise full final tiles and partial final tiles.
    const int64_t cases[][6] = {{7, 4, 209, 202, 2, 1}, {8, 3, 278, 269, 3, 1}};
    for (const auto& test : cases) {
        const int64_t mode = test[0];
        const auto dtype = mode == 7 ? ge::DT_UINT8 : ge::DT_FLOAT8_E4M3FN;
        const int64_t record = (mode == 7 ? 4096 : 8192) + 256;
        auto para = MakeMxfpPara({40008, record}, dtype, mode, 32, 1.0f, 8192, "Ascend950", 40003);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        EXPECT_EQ(info.blockNum, 48UL);
        EXPECT_EQ(TdSlot(info, 7), 256);  // scaleCol: group count, not BF16 bytes
        EXPECT_EQ(TdSlot(info, 13), 834); // rowOfFormerBlock
        EXPECT_EQ(TdSlot(info, 14), 805); // rowOfTailBlock
        EXPECT_EQ(TdSlot(info, 15), test[2]);
        EXPECT_EQ(TdSlot(info, 16), test[3]);
        EXPECT_EQ(TdSlot(info, 17), test[1]);
        EXPECT_EQ(TdSlot(info, 18), test[4]);
        EXPECT_EQ(TdSlot(info, 19), test[5]);
    }
}
