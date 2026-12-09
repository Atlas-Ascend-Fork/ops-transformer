// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
// See LICENSE in the repository root.

#include <gtest/gtest.h>

#include "infer_shape_case_executor.h"
#include "infer_shape_context_faker.h"

namespace {
enum class BadInput {
    None,
    Wqa,
    WqaScale,
    Wkv,
    WkvScale,
    Wqb,
    WqbScale,
    QGamma,
    QbGamma,
    KvGamma,
    Cos,
    Sin,
    SlotMapping,
    Cache,
};

gert::InfershapeContextPara MakeContext(int64_t m, int64_t tp, int64_t rowBytes = 608,
                                        BadInput badInput = BadInput::None)
{
    const int64_t qWidth = (tp == 4 ? 8192 : 4096);
    gert::StorageShape x = {{m, 4096}, {m, 4096}};
    gert::StorageShape wqa = {{4096, 1024}, {4096, 1024}};
    gert::StorageShape wqaScale = {{64, 1024, 2}, {64, 1024, 2}};
    gert::StorageShape wkv = {{4096, 512}, {4096, 512}};
    gert::StorageShape wkvScale = {{64, 512, 2}, {64, 512, 2}};
    gert::StorageShape wqb = {{1024, qWidth}, {1024, qWidth}};
    gert::StorageShape wqbScale = {{16, qWidth, 2}, {16, qWidth, 2}};
    gert::StorageShape gamma = {{1024}, {1024}};
    gert::StorageShape qbGamma = {{512}, {512}};
    gert::StorageShape kvGamma = {{512}, {512}};
    gert::StorageShape rope = {{m, 1, 1, 64}, {m, 1, 1, 64}};
    gert::StorageShape slots = {{m}, {m}};
    gert::StorageShape cache = {{1, 128, 1, rowBytes}, {1, 128, 1, rowBytes}};
    switch (badInput) {
        case BadInput::Wqa:
            wqa = {{4096, 1023}, {4096, 1023}};
            break;
        case BadInput::WqaScale:
            wqaScale = {{63, 1024, 2}, {63, 1024, 2}};
            break;
        case BadInput::Wkv:
            wkv = {{4096, 511}, {4096, 511}};
            break;
        case BadInput::WkvScale:
            wkvScale = {{64, 511, 2}, {64, 511, 2}};
            break;
        case BadInput::Wqb:
            wqb = {{1024, qWidth - 1}, {1024, qWidth - 1}};
            break;
        case BadInput::WqbScale:
            wqbScale = {{16, qWidth, 1}, {16, qWidth, 1}};
            break;
        case BadInput::QGamma:
            gamma = {{1023}, {1023}};
            break;
        case BadInput::QbGamma:
            qbGamma = {{511}, {511}};
            break;
        case BadInput::KvGamma:
            kvGamma = {{511}, {511}};
            break;
        case BadInput::Cos:
            rope = {{m, 1, 1, 32}, {m, 1, 1, 32}};
            break;
        case BadInput::Sin:
            rope = {{m, 1, 1, 32}, {m, 1, 1, 32}};
            break;
        case BadInput::SlotMapping:
            slots = {{m, 1}, {m, 1}};
            break;
        case BadInput::Cache:
            cache = {{1, 128, 2, rowBytes}, {1, 128, 2, rowBytes}};
            break;
        case BadInput::None:
            break;
    }
    return gert::InfershapeContextPara("MlaPrologueMxfp8Tp4",
                                       {{x, ge::DT_BF16, ge::FORMAT_ND},
                                        {wqa, ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ},
                                        {wqaScale, ge::DT_UINT8, ge::FORMAT_ND},
                                        {wkv, ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ},
                                        {wkvScale, ge::DT_UINT8, ge::FORMAT_ND},
                                        {wqb, ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ},
                                        {wqbScale, ge::DT_UINT8, ge::FORMAT_ND},
                                        {gamma, ge::DT_BF16, ge::FORMAT_ND},
                                        {qbGamma, ge::DT_BF16, ge::FORMAT_ND},
                                        {kvGamma, ge::DT_BF16, ge::FORMAT_ND},
                                        {rope, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {rope, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {slots, ge::DT_INT32, ge::FORMAT_ND},
                                        {cache, ge::DT_UINT8, ge::FORMAT_ND}},
                                       {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
                                        {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                        {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                        {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                       {{"m", Ops::Transformer::AnyValue::CreateFrom<int64_t>(m)},
                                        {"tp", Ops::Transformer::AnyValue::CreateFrom<int64_t>(tp)}});
}
} // namespace

TEST(MlaPrologueMxfp8Tp4InferShapeTest, AllSupportedShapes)
{
    for (int64_t m : {4, 8}) {
        for (int64_t tp : {4, 8}) {
            auto context = MakeContext(m, tp);
            ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{m, 32768 / tp}, {m, 1024}, {m, 16, 2}, {1, 128, 1, 608}});
        }
    }
}

TEST(MlaPrologueMxfp8Tp4InferShapeTest, RejectsUnsupportedShapesAndCacheLayout)
{
    auto badM = MakeContext(6, 4);
    ExecuteTestCase(badM, ge::GRAPH_FAILED);
    auto badTp = MakeContext(4, 2);
    ExecuteTestCase(badTp, ge::GRAPH_FAILED);
    auto badCache = MakeContext(4, 4, 590);
    ExecuteTestCase(badCache, ge::GRAPH_FAILED);
}

TEST(MlaPrologueMxfp8Tp4InferShapeTest, RejectsEveryInvalidInputShape)
{
    for (const auto badInput : {BadInput::Wqa, BadInput::WqaScale, BadInput::Wkv, BadInput::WkvScale, BadInput::Wqb,
                                BadInput::WqbScale, BadInput::QGamma, BadInput::QbGamma, BadInput::KvGamma,
                                BadInput::Cos, BadInput::Sin, BadInput::SlotMapping, BadInput::Cache}) {
        auto context = MakeContext(4, 4, 608, badInput);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}
