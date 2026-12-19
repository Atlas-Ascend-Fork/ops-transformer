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
#include <utility>
#include <vector>
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_host/rope_quant_kvcache_tiling.h"

namespace {
gert::TilingContextPara MakeContextPara(const std::vector<gert::TilingContextPara::OpAttr>& attrs, void* compileInfo)
{
    return gert::TilingContextPara("RopeQuantKvcache",
                                   {
                                       {{{4, 1, 1280}, {4, 1, 1280}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{4, 1, 1, 128}, {4, 1, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{4, 1, 1, 128}, {4, 1, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{128}, {128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                       {{{128}, {128}}, ge::DT_INT32, ge::FORMAT_ND},
                                       {{{4, 2048, 1, 128}, {4, 2048, 1, 128}}, ge::DT_INT8, ge::FORMAT_ND},
                                       {{{4, 2048, 1, 128}, {4, 2048, 1, 128}}, ge::DT_INT8, ge::FORMAT_ND},
                                       {{{4, 1}, {4, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                   },
                                   {
                                       {{{4, 1, 8, 128}, {4, 1, 8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{4, 1, 1, 128}, {4, 1, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{4, 1, 1, 128}, {4, 1, 1, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{4, 2048, 1, 128}, {4, 2048, 1, 128}}, ge::DT_INT8, ge::FORMAT_ND},
                                       {{{4, 2048, 1, 128}, {4, 2048, 1, 128}}, ge::DT_INT8, ge::FORMAT_ND},
                                   },
                                   attrs, compileInfo, "Ascend950");
}

class RopeQuantKvcacheInvalidAttrsTiling : public testing::TestWithParam<std::vector<int64_t>> {};

TEST(RopeQuantKvcacheMissingAttrs, Tiling)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    auto para = MakeContextPara({}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_P(RopeQuantKvcacheInvalidAttrsTiling, InvalidSizeSplits)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    auto para = MakeContextPara(
        {{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(GetParam())}}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

using InputShapeCase = std::pair<size_t, gert::Shape>;
class RopeQuantKvcacheAuxShapeTiling : public testing::TestWithParam<InputShapeCase> {};

TEST_P(RopeQuantKvcacheAuxShapeTiling, InvalidInputShape)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    const auto& [index, shape] = GetParam();
    para.inputTensorDesc_[index].shape_.MutableOriginShape() = shape;
    para.inputTensorDesc_[index].shape_.MutableStorageShape() = shape;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    // The mock has no short SoC name for 9202. Classification must use NpuArch.
    for (const auto* arch : {"9201", "9202"}) {
        para.socVersion_ = arch;
        ExecuteTestCase(para, ge::GRAPH_FAILED);
    }
    for (const auto* soc : {"Ascend910B", "Ascend910_93", "KirinX90", "Kirin9030"}) {
        para.socVersion_ = soc;
        ExecuteTestCase(para, ge::GRAPH_SUCCESS);
    }
}

INSTANTIATE_TEST_SUITE_P(InsufficientStorage, RopeQuantKvcacheAuxShapeTiling,
                         testing::Values(InputShapeCase{1, {4, 1, 1, 64}}, InputShapeCase{2, {511}},
                                         InputShapeCase{3, {0}}, InputShapeCase{4, {0}}, InputShapeCase{4, {127}},
                                         InputShapeCase{7, {3}}));

INSTANTIATE_TEST_SUITE_P(MismatchedValueCache, RopeQuantKvcacheAuxShapeTiling,
                         testing::Values(InputShapeCase{6, {4, 1024, 1, 128}}, InputShapeCase{6, {4, 4096, 1, 128}},
                                         InputShapeCase{6, {4, 1024, 2, 128}}, InputShapeCase{6, {2, 2048, 1, 128}},
                                         InputShapeCase{6, {4, 2048, 1, 64}}, InputShapeCase{6, {4, 2048, 128}},
                                         InputShapeCase{6, {4, 2048, 1, 128, 1, 1}}));

TEST(RopeQuantKvcacheValidShapeTiling, AcceptEquivalentStorageAndSurplusIndices)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    para.inputTensorDesc_[2].shape_ = {{4, 1, 128}, {4, 1, 128}};
    para.inputTensorDesc_[3].shape_ = {{1, 128}, {1, 128}};
    para.inputTensorDesc_[4].shape_ = {{1, 128}, {1, 128}};
    para.inputTensorDesc_[7].shape_ = {{5}, {5}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS);
}

template <typename Check>
void WithTilingContext(const std::vector<int64_t>& splits, Check check)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("RopeQuantKvcache");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    ASSERT_NE(impl->tiling, nullptr);

    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    std::vector<gert::Tensor> tensors(para.inputTensorDesc_.size() + para.outputTensorDesc_.size());
    std::vector<gert::Tensor*> inputs;
    std::vector<gert::Tensor*> outputs;
    size_t pos = 0;
    for (auto& desc : para.inputTensorDesc_) {
        tensors[pos].MutableStorageShape() = desc.shape_.GetStorageShape();
        inputs.push_back(&tensors[pos++]);
    }
    for (auto& desc : para.outputTensorDesc_) {
        tensors[pos].MutableStorageShape() = desc.shape_.GetStorageShape();
        outputs.push_back(&tensors[pos++]);
    }
    fe::PlatFormInfos placeholder;
    placeholder.Init();
    auto data = gert::TilingData::CreateCap(para.tilingDataSize_);
    auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto context = gert::TilingContextFaker()
                       .SetOpType(para.opName_)
                       .NodeIoNum(inputs.size(), para.outputTensorDesc_.size())
                       .InputTensors(inputs)
                       .OutputTensors(outputs)
                       .Attr("size_splits", splits)
                       .CompileInfo(&compileInfo)
                       .PlatformInfo(&placeholder)
                       .TilingData(data.get())
                       .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                       .Build();
    ASSERT_NE(context.GetContext(), nullptr);
    check(impl, context.GetContext(), compileInfo, para);
}

class RopeQuantKvcacheMissingShape : public testing::TestWithParam<size_t> {};

TEST_P(RopeQuantKvcacheMissingShape, RejectMissingInput)
{
    WithTilingContext({1024, 128, 128}, [](auto impl, auto* context, auto&, const auto&) {
        std::map<std::string, std::string> version = {{"NpuArch", "3510"}};
        ASSERT_NE(context->GetPlatformInfo(), nullptr);
        context->GetPlatformInfo()->SetPlatformRes("version", version);
        ASSERT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
        auto* slot = reinterpret_cast<gert::KernelContext*>(context)->MutableInput(GetParam());
        ASSERT_NE(slot, nullptr);
        slot->Set(nullptr, nullptr);
        ASSERT_EQ(context->GetInputShape(GetParam()), nullptr);
        EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    });
}

INSTANTIATE_TEST_SUITE_P(RequiredInputs, RopeQuantKvcacheMissingShape, testing::Range<size_t>(0, 8));

TEST(RopeQuantKvcacheTilingPlatform, UseParsedArchWhenPlatformIsAbsent)
{
    WithTilingContext({1024, 128, 127}, [](auto impl, auto* context, auto& compileInfo, const auto& para) {
        // The builder requires a platform. Clear it after construction to exercise the compile-info path.
        auto* kernel = reinterpret_cast<gert::KernelContext*>(context);
        auto* platformSlot = kernel->MutableInput(para.inputTensorDesc_.size() + para.outputTensorDesc_.size() + 1);
        ASSERT_NE(platformSlot, nullptr);
        platformSlot->Set(nullptr, nullptr);
        ASSERT_EQ(context->GetPlatformInfo(), nullptr);
        for (const auto* arch : {"3510", "2201"}) {
            fe::PlatFormInfos platform;
            platform.Init();
            std::map<std::string, std::string> version = {{"NpuArch", arch}};
            platform.SetPlatformRes("version", version);
            auto parse = gert::OpTilingParseContextBuilder()
                             .OpType(para.opName_.c_str())
                             .OpName(para.opName_.c_str())
                             .IONum(para.inputTensorDesc_.size(), para.outputTensorDesc_.size())
                             .CompiledJson("{}")
                             .CompiledInfo(&compileInfo)
                             .PlatformInfo(&platform)
                             .Build();
            ASSERT_NE(parse.GetContext(), nullptr);
            auto* parseContext = reinterpret_cast<gert::KernelContext*>(parse.GetContext());
            ASSERT_EQ(impl->tiling_parse(parseContext), ge::GRAPH_SUCCESS);
            const bool isRegbase = std::string(arch) == "3510";
            EXPECT_EQ(compileInfo.isRegbase, isRegbase);
            EXPECT_EQ(impl->tiling(context), isRegbase ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS);

            auto* infoSlot = parseContext->GetOutput(0);
            ASSERT_NE(infoSlot, nullptr);
            infoSlot->Set(nullptr, nullptr);
            EXPECT_EQ(impl->tiling_parse(parseContext), ge::GRAPH_SUCCESS);
        }
    });
}

TEST(RopeQuantKvcacheLegacyTiling, SkipNewSplitValidation)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 127};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    for (const auto* soc : {"Ascend910B", "Ascend910_93", "KirinX90", "Kirin9030"}) {
        para.socVersion_ = soc;
        ExecuteTestCase(para, ge::GRAPH_SUCCESS);
    }
}

TEST(RopeQuantKvcacheValidShapeTiling, ValidFlatIndices)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    para.inputTensorDesc_[7].shape_ = {{4}, {4}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS);
}

TEST(RopeQuantKvcacheInvalidShapeTiling, ShortQkv)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    para.inputTensorDesc_[0].shape_ = {{128}, {128}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    para.inputTensorDesc_[0].shape_ = {{4, 1}, {4, 1}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST(RopeQuantKvcacheInvalidShapeTiling, ShortCache)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    para.inputTensorDesc_[5].shape_ = {{4, 2048, 1}, {4, 2048, 1}};
    para.inputTensorDesc_[6].shape_ = para.inputTensorDesc_[5].shape_;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST(RopeQuantKvcacheCacheLayout, OnlyAllowTrailingSingleton)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    for (int64_t tail : {1, 2, 0}) {
        para.inputTensorDesc_[5].shape_ = {{4, 2048, 1, 128, tail}, {4, 2048, 1, 128, tail}};
        para.inputTensorDesc_[6].shape_ = para.inputTensorDesc_[5].shape_;
        for (const auto* arch : {"Ascend950", "9201", "9202"}) {
            para.socVersion_ = arch;
            ExecuteTestCase(para, tail == 1 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
        }
    }
}

TEST(RopeQuantKvcacheCacheLayout, MultipleTrailingDimensions)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    const std::pair<gert::Shape, ge::graphStatus> cases[] = {
        {{4, 2048, 1, 128, 1, 1}, ge::GRAPH_SUCCESS}, {{4, 2048, 1, 128, 1, 1, 1, 1}, ge::GRAPH_SUCCESS},
        {{4, 2048, 1, 128, 1, 2}, ge::GRAPH_FAILED},  {{4, 2048, 1, 128, 1, 2, 1}, ge::GRAPH_FAILED},
        {{4, 2048, 1, 128, 1, 0}, ge::GRAPH_FAILED},  {{4, 2048, 1, 128, 1, -1}, ge::GRAPH_FAILED}};
    for (const auto& [shape, expected] : cases) {
        para.inputTensorDesc_[5].shape_.MutableOriginShape() = shape;
        para.inputTensorDesc_[5].shape_.MutableStorageShape() = shape;
        para.inputTensorDesc_[6].shape_ = para.inputTensorDesc_[5].shape_;
        for (const auto* arch : {"Ascend950", "9201", "9202"}) {
            para.socVersion_ = arch;
            ExecuteTestCase(para, expected);
        }
        for (const auto* soc : {"Ascend910B", "Ascend910_93"}) {
            para.socVersion_ = soc;
            ExecuteTestCase(para, ge::GRAPH_SUCCESS);
        }
    }
}

TEST(RopeQuantKvcacheInvalidShapeTiling, ZeroHidden)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    para.inputTensorDesc_[5].shape_ = {{4, 2048, 1, 0}, {4, 2048, 1, 0}};
    para.inputTensorDesc_[6].shape_ = para.inputTensorDesc_[5].shape_;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

using QkvLayout = std::pair<gert::Shape, ge::graphStatus>;
class RopeQuantKvcacheQkvLayout : public testing::TestWithParam<QkvLayout> {};

TEST_P(RopeQuantKvcacheQkvLayout, MatchKernelRowsAndOutput)
{
    optiling::RopeQuantKvcacheCompileInfo compileInfo{};
    const std::vector<int64_t> splits = {1024, 128, 128};
    auto para = MakeContextPara({{"size_splits", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(splits)}},
                                &compileInfo);
    const auto& [shape, expected] = GetParam();
    para.inputTensorDesc_[0].shape_.MutableOriginShape() = shape;
    para.inputTensorDesc_[0].shape_.MutableStorageShape() = shape;
    ExecuteTestCase(para, expected);
    for (const auto* arch : {"9201", "9202"}) {
        para.socVersion_ = arch;
        ExecuteTestCase(para, expected);
    }
    // Legacy tiling only consumes the cache shape and splits.
    for (const auto* soc : {"Ascend910B", "Ascend910_93"}) {
        para.socVersion_ = soc;
        ExecuteTestCase(para, ge::GRAPH_SUCCESS);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Layouts, RopeQuantKvcacheQkvLayout,
    testing::Values(QkvLayout{{4, 1, 1280}, ge::GRAPH_SUCCESS}, QkvLayout{{4, 1, 1, 1280}, ge::GRAPH_SUCCESS},
                    QkvLayout{{4, 1, 1, 1, 1280}, ge::GRAPH_SUCCESS}, QkvLayout{{1, 1, 4, 1280}, ge::GRAPH_SUCCESS},
                    QkvLayout{{4, 1280}, ge::GRAPH_FAILED}, QkvLayout{{2, 2, 1280}, ge::GRAPH_FAILED},
                    QkvLayout{{4, 1, 1280, 1}, ge::GRAPH_SUCCESS}, QkvLayout{{4, 1, 10, 128}, ge::GRAPH_SUCCESS},
                    QkvLayout{{4, 1, 1408, 1}, ge::GRAPH_FAILED}, QkvLayout{{4, 1, 9, 128}, ge::GRAPH_FAILED},
                    QkvLayout{{3, 1, 10, 128}, ge::GRAPH_FAILED}, QkvLayout{{4, 1, 20, 64}, ge::GRAPH_FAILED},
                    QkvLayout{{4, 1, INT64_MAX, 128}, ge::GRAPH_FAILED}, QkvLayout{{3, 1, 1280}, ge::GRAPH_FAILED},
                    QkvLayout{{4, 1, 2, 1280}, ge::GRAPH_SUCCESS}, QkvLayout{{5, 1, 1280}, ge::GRAPH_SUCCESS},
                    QkvLayout{{4, 2, 1280}, ge::GRAPH_FAILED}, QkvLayout{{4, 1, 1408}, ge::GRAPH_FAILED},
                    QkvLayout{{4, 1, 0, 1280}, ge::GRAPH_FAILED}));

INSTANTIATE_TEST_SUITE_P(InvalidSizeSplits, RopeQuantKvcacheInvalidAttrsTiling,
                         testing::Values(std::vector<int64_t>{}, std::vector<int64_t>{1024},
                                         std::vector<int64_t>{1024, 128}, std::vector<int64_t>{1024, 128, 128, 128},
                                         std::vector<int64_t>{1024, 128, 127}, std::vector<int64_t>{1024, 128, 129},
                                         std::vector<int64_t>{1280, -128, 128}, std::vector<int64_t>{1023, 129, 128},
                                         std::vector<int64_t>{1024, 127, 129}, std::vector<int64_t>{768, 256, 256},
                                         std::vector<int64_t>{INT64_MAX, INT64_MAX, 1282}));
} // namespace
