// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

namespace {
enum class BadInput {
    None,
    Wqa,
    SlotMapping,
    QGamma,
    Cache
};

gert::TilingContextPara MakeContext(BadInput badInput = BadInput::None)
{
    constexpr int64_t m = 4;
    constexpr int64_t tp = 4;
    constexpr int64_t qWidth = 8192;
    gert::StorageShape x = {{m, 4096}, {m, 4096}};
    gert::StorageShape wqa = {{4096, 1024}, {4096, 1024}};
    gert::StorageShape wqaScale = {{64, 1024, 2}, {64, 1024, 2}};
    gert::StorageShape wkv = {{4096, 512}, {4096, 512}};
    gert::StorageShape wkvScale = {{64, 512, 2}, {64, 512, 2}};
    gert::StorageShape wqb = {{1024, qWidth}, {1024, qWidth}};
    gert::StorageShape wqbScale = {{16, qWidth, 2}, {16, qWidth, 2}};
    gert::StorageShape qGamma = {{1024}, {1024}};
    gert::StorageShape headGamma = {{512}, {512}};
    gert::StorageShape rope = {{m, 1, 1, 64}, {m, 1, 1, 64}};
    gert::StorageShape slots = {{m}, {m}};
    gert::StorageShape cache = {{1, 128, 1, 608}, {1, 128, 1, 608}};
    switch (badInput) {
        case BadInput::Wqa:
            wqa = {{4096, 1023}, {4096, 1023}};
            break;
        case BadInput::SlotMapping:
            slots = {{m, 1}, {m, 1}};
            break;
        case BadInput::QGamma:
            qGamma = {{1023}, {1023}};
            break;
        case BadInput::Cache:
            cache = {{1, 128, 2, 608}, {1, 128, 2, 608}};
            break;
        case BadInput::None:
            break;
    }
    return gert::TilingContextPara("MlaPrologueMxfp8Tp4",
                                   {{x, ge::DT_BF16, ge::FORMAT_ND},
                                    {wqa, ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ},
                                    {wqaScale, ge::DT_UINT8, ge::FORMAT_ND},
                                    {wkv, ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ},
                                    {wkvScale, ge::DT_UINT8, ge::FORMAT_ND},
                                    {wqb, ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ},
                                    {wqbScale, ge::DT_UINT8, ge::FORMAT_ND},
                                    {qGamma, ge::DT_BF16, ge::FORMAT_ND},
                                    {headGamma, ge::DT_BF16, ge::FORMAT_ND},
                                    {headGamma, ge::DT_BF16, ge::FORMAT_ND},
                                    {rope, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {rope, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {slots, ge::DT_INT32, ge::FORMAT_ND},
                                    {cache, ge::DT_UINT8, ge::FORMAT_ND}},
                                   {{{{m, qWidth}, {m, qWidth}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{m, 1024}, {m, 1024}}, ge::DT_UINT8, ge::FORMAT_ND},
                                    {{{m, 16, 2}, {m, 16, 2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                    {{{1, 128, 1, 608}, {1, 128, 1, 608}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                   {{"m", Ops::Transformer::AnyValue::CreateFrom<int64_t>(m)},
                                    {"tp", Ops::Transformer::AnyValue::CreateFrom<int64_t>(tp)}});
}
} // namespace

TEST(MlaPrologueMxfp8Tp4TilingTest, AcceptsContractShape)
{
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(MakeContext(), tilingInfo));
    EXPECT_EQ(tilingInfo.blockNum, 28U);
}

TEST(MlaPrologueMxfp8Tp4TilingTest, RejectsInvalidInputShapes)
{
    for (const auto badInput : {BadInput::Wqa, BadInput::SlotMapping, BadInput::QGamma, BadInput::Cache}) {
        TilingInfo tilingInfo;
        EXPECT_FALSE(ExecuteTiling(MakeContext(badInput), tilingInfo));
    }
}
