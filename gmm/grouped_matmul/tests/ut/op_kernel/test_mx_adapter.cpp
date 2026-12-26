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
#include "../test_mx_asw_cases.h"
// Host substitutes capture adapter parameters without invoking device code.
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <vector>

#define __aicore__
#define __gm__
#define ASCEND_IS_AIV (AdapterStub::isAiv)
// Bypass device helpers, while retaining the real tiling structs and adapters.
#define ASCENDC_GROUPED_MATMUL_UTILS_H
using GM_ADDR = unsigned char*;
struct Fp8 {};
struct Fp4 {};
struct HiF4 {};
struct bfloat16_t {};
struct MxScale {};
struct HiF4Scale {
    uint32_t data;
};
namespace AdapterStub {
inline bool isAiv = false;
inline unsigned calls = 0;
inline bool capturedSplitOutput = false;
inline std::vector<GM_ADDR> preloaded;
struct List {
    GM_ADDR data;
    unsigned reads = 0;
    std::type_index type = typeid(void);
};
struct Tiling {
    uint32_t groupNum;
    int64_t m, n, k;
    uint32_t baseM, baseN, baseK, kAL1, kBL1, scaleKAL1, scaleKBL1;
    uint8_t isBias, dbL0C, l1BufferStage;
    int8_t groupType;
    uint8_t groupListType, singleW;
    uint8_t singleBias = 1;
    uint32_t minGroupMForHalfN = 0;
};
struct Params {
    std::tuple<int64_t, int64_t, int64_t, int64_t> problemShape;
    struct {
        GM_ADDR aGmAddr, bGmAddr, cGmAddr, biasGmAddr, scaleAGmAddr, scaleBGmAddr;
    } mmadParams;
    struct {
    } epilogue;
    GM_ADDR groupListGmAddr;
    Tiling gmmParams;
};
inline Params captured{};
} // namespace AdapterStub
namespace AscendC {
namespace Std = std;
template <class T>
struct GlobalTensor {
    T* address = nullptr;
    void SetGlobalBuffer(T* addr)
    {
        address = addr;
    }
};

template <class T>
void DataCachePreload(const GlobalTensor<T>& tensor, int64_t)
{
    AdapterStub::preloaded.push_back(reinterpret_cast<GM_ADDR>(tensor.address));
}
} // namespace AscendC
namespace GROUPED_MATMUL {
template <class T>
T* GetTensorAddr(uint16_t, GM_ADDR address)
{
    auto& list = *reinterpret_cast<AdapterStub::List*>(address);
    ++list.reads;
    list.type = typeid(T);
    return reinterpret_cast<T*>(list.data);
}
} // namespace GROUPED_MATMUL
namespace asc::te {
struct nd_ext_layout_ptn {};
struct dn_ext_layout_ptn {};
struct zn_layout_ptn {};
struct nn_layout_ptn {};
template <class... T>
using shape = std::tuple<T...>;
} // namespace asc::te
namespace Blaze::Epilogue::Block {
struct BlockEpilogueEmpty {};
} // namespace Blaze::Epilogue::Block
namespace Blaze::Gemm {
template <class T>
using MxScaleType = std::conditional_t<std::is_same_v<T, HiF4>, HiF4Scale, MxScale>;
constexpr uint32_t C0_SIZE_L0C = 16, BLOCK_CUBE = 16, DOUBLE_BUFFER_COUNT = 2, TRIPLE_BUFFER_COUNT = 3;
template <class T>
constexpr T CeilAlign(T value, T alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}
struct KernelGroupedMmadWithScaleMx {};
template <class T>
constexpr bool IsFp8E4M3FN()
{
    return std::is_same_v<T, Fp8>;
}
template <class T>
constexpr bool IsFp4E2M1()
{
    return std::is_same_v<T, Fp4>;
}
template <int, bool = false, class = void, bool = false, bool SplitOutput = false>
struct GroupedMatmulWithScaleMx {
    static constexpr bool SPLIT_OUTPUT = SplitOutput;
};
namespace Block {
template <class Policy, class...>
struct BlockMmad {
    static constexpr bool SPLIT_OUTPUT = Policy::SPLIT_OUTPUT;
};
struct BlockSchedulerGmmSwatWithTailSplit {};
} // namespace Block
namespace Kernel {
template <class ProblemShape, class Mmad, class...>
struct GemmUniversal {
    using Params = AdapterStub::Params;
    using GMMTiling = AdapterStub::Tiling;
    void operator()(const Params& params)
    {
        AdapterStub::captured = params;
        AdapterStub::capturedSplitOutput = Mmad::SPLIT_OUTPUT;
        ++AdapterStub::calls;
    }
};
} // namespace Kernel
} // namespace Blaze::Gemm

#include <cstdint>
struct TCubeTiling {
    uint32_t M = 32, N = 64, Ka = 8192;
    uint32_t baseM = 32, baseN = 64, baseK = 128;
    uint32_t stepKa = 2, stepKb = 4, isBias = 0;
};

// Only the type predicates and size utility needed by the real buffer config.
namespace WeightQuantTools {
template <class T>
constexpr uint32_t GetKBUnit()
{
    return 1024 / sizeof(T);
}
template <class A, class B, class S>
constexpr bool IsMxA8HiF4()
{
    return std::is_same_v<A, Fp8> && std::is_same_v<B, HiF4> && std::is_same_v<S, HiF4Scale>;
}
template <class A, class B, class S>
constexpr bool IsA16MxFp4()
{
    return false;
}
template <class A, class B, class S>
constexpr bool IsA16MxHiF4()
{
    return false;
}
} // namespace WeightQuantTools
#include "../../../op_kernel/arch35/weight_quant_asw/gmm_tensor_api_mx_a8w4_kernel.h"
#include "../../../op_kernel/arch35/quant_adaptive_sliding_window_templates/gqmm_tensor_api_mx_kernel.h"

namespace {
using namespace AdapterStub;
GM_ADDR Address(List& list)
{
    return reinterpret_cast<GM_ADDR>(&list);
}

class MxAdapterTest : public testing::Test {
protected:
    unsigned char data[7][16]{};
    List x{data[0]}, w{data[1]}, y{data[2]}, bias{data[3]}, scale{data[4]};
    void SetUp() override
    {
        isAiv = false;
        calls = 0;
        captured = {};
        capturedSplitOutput = false;
        preloaded.clear();
    }
    void TearDown() override
    {
        isAiv = false;
    }

    template <class B>
    void RunAsw(const GmmMxAswUt::AswCase& c, uint32_t stages)
    {
        GroupedMatmulTilingData::GMMWeightQuantAswParams base{};
        base.groupNum = c.groups;
        base.singleW = 1;
        base.l0cSize = 256;
        base.l1BufferStage = stages;
        const bool hasBias = c.hasBias;
        TCubeTiling mm{};
        mm.M = c.m;
        mm.N = c.n;
        mm.Ka = c.k;
        mm.baseM = c.baseM;
        mm.baseN = c.baseN;
        mm.baseK = c.baseK;
        mm.stepKa = c.stepKa;
        mm.stepKb = c.stepKb;
        mm.isBias = hasBias;
        GROUPED_MATMUL::GmmTensorApiMxA8W4Kernel<Fp8, B, float, uint16_t>(
            Address(x), Address(w), hasBias ? Address(bias) : nullptr, Address(scale), data[5], data[6], Address(y),
            &base, &mm);
        const auto& p = captured;
        const auto& t = p.gmmParams;
        EXPECT_EQ(t.scaleKAL1, (std::is_same_v<B, HiF4> ? 2048U : 4096U));
        EXPECT_EQ(t.scaleKBL1, t.scaleKAL1);
        EXPECT_EQ(t.baseM, mm.baseM);
        EXPECT_EQ(t.baseN, mm.baseN);
        EXPECT_EQ(t.baseK, mm.baseK);
        EXPECT_EQ(t.kAL1, mm.baseK * mm.stepKa);
        EXPECT_EQ(t.kBL1, mm.baseK * mm.stepKb);
        EXPECT_EQ(t.l1BufferStage, c.stages);
        EXPECT_EQ(t.dbL0C, c.dbL0C);
        EXPECT_EQ(t.minGroupMForHalfN, 0U);
        EXPECT_EQ(scale.type, std::type_index(typeid(Blaze::Gemm::MxScaleType<B>)));
        EXPECT_EQ(p.mmadParams.scaleBGmAddr, data[4]);
        EXPECT_EQ(p.mmadParams.biasGmAddr, hasBias ? data[3] : nullptr);
    }

    template <class B>
    void RunQuant(bool singleW, bool hasBias = false)
    {
        GMMQuantParams base{};
        base.singleW = singleW;
        base.groupNum = 4;
        base.groupListType = 1;
        QuantBasicApiMMTiling mm{};
        // 使用超过 8 位的门槛，检查字段是否被截断。
        mm.minGroupMForHalfN = std::is_same_v<B, Fp4> ? 273U : 0U;
        mm.isBias = hasBias;
        const auto readsBefore = scale.reads;
        GmmTensorApiMxKernel<B, B, float, MxScale, MxScale, uint16_t, asc::te::nd_ext_layout_ptn,
                             asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn, float>(
            Address(x), Address(w), hasBias ? Address(bias) : nullptr, Address(scale), data[5], data[6], Address(y),
            nullptr, &base, &mm);
        EXPECT_EQ(captured.gmmParams.singleW, singleW);
        EXPECT_EQ(captured.gmmParams.groupNum, base.groupNum);
        EXPECT_EQ(captured.gmmParams.groupListType, base.groupListType);
        EXPECT_EQ(captured.mmadParams.bGmAddr, singleW ? data[1] : Address(w));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        EXPECT_EQ(captured.gmmParams.minGroupMForHalfN, mm.minGroupMForHalfN);
#else
        EXPECT_EQ(captured.gmmParams.minGroupMForHalfN, 0U);
#endif
        EXPECT_EQ(scale.reads - readsBefore, singleW ? 1U : 0U);
        if (singleW) {
            EXPECT_EQ(scale.type, std::type_index(typeid(Blaze::Gemm::MxScaleType<B>)));
        }
        EXPECT_EQ(captured.mmadParams.scaleBGmAddr, singleW ? data[4] : Address(scale));
        EXPECT_EQ(captured.mmadParams.biasGmAddr, hasBias ? data[3] : nullptr);
    }

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    template <class A, class B, class Y, class LayoutA, class LayoutB>
    void CheckSplitOutput(bool expected, bool prefetch, bool hasGroupList = true)
    {
        GMMQuantParams base{};
        base.singleW = 1;
        base.groupNum = 1;
        base.groupListType = 1;
        QuantBasicApiMMTiling mm{};
        preloaded.clear();
        const auto callsBefore = calls;
        GmmTensorApiMxKernel<A, B, float, MxScale, MxScale, Y, LayoutA, LayoutB, asc::te::nd_ext_layout_ptn, float>(
            Address(x), Address(w), nullptr, Address(scale), hasGroupList ? data[5] : nullptr, data[6], Address(y),
            nullptr, &base, &mm);
        ASSERT_EQ(calls, callsBefore + 1U);
        EXPECT_EQ(capturedSplitOutput, expected);
        std::vector<GM_ADDR> expectedPreloads;
        if (prefetch) {
            if (hasGroupList) {
                expectedPreloads.push_back(data[5]);
            }
            expectedPreloads.insert(expectedPreloads.end(), {Address(x), Address(w), Address(scale)});
        }
        EXPECT_EQ(preloaded, expectedPreloads);
    }
#endif
};

class MxAswAdapterTest : public MxAdapterTest, public testing::WithParamInterface<GmmMxAswUt::AswCase> {};

TEST_P(MxAswAdapterTest, AswTileDepthScaleAndAddresses)
{
    const auto& c = GetParam();
    auto run = [&](uint32_t stages) {
        if (c.hiF4) {
            RunAsw<HiF4>(c, stages);
        } else {
            RunAsw<Fp4>(c, stages);
        }
    };
    run(c.stages);
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(bias.reads, c.hasBias ? 1U : 0U);
    // 旧 tiling 未设置缓冲数时，适配层也应回退到双 buffer。
    if (c.stages == 2) {
        run(0);
        EXPECT_EQ(calls, 2U);
    }
}

INSTANTIATE_TEST_SUITE_P(Ascend960DT, MxAswAdapterTest, testing::ValuesIn(GmmMxAswUt::LoadCases()),
                         GmmMxAswUt::CaseName);

TEST_F(MxAdapterTest, QuantScaleTypeAndSingleMultiWeightAddresses)
{
    RunQuant<Fp4>(true);
    RunQuant<Fp8>(false, true);
    RunQuant<HiF4>(true, true);
    RunQuant<HiF4>(false);
    EXPECT_EQ(calls, 4U);
    EXPECT_EQ(bias.reads, 2U);
}

TEST_F(MxAdapterTest, AivDoesNotReadInputsOrLaunchKernel)
{
    isAiv = true;
    GROUPED_MATMUL::GmmTensorApiMxA8W4Kernel<Fp8, HiF4, float, uint16_t>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                         nullptr, nullptr, nullptr, nullptr);
    GmmTensorApiMxKernel<HiF4, HiF4, float, HiF4Scale, HiF4Scale, uint16_t, asc::te::nd_ext_layout_ptn,
                         asc::te::nd_ext_layout_ptn, asc::te::nd_ext_layout_ptn, float>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    EXPECT_EQ(calls, 0U);
    EXPECT_TRUE(preloaded.empty());
}

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
TEST_F(MxAdapterTest, SplitOutputAndPreloadSupportedLayouts)
{
    using Nd = asc::te::nd_ext_layout_ptn;
    using Dn = asc::te::dn_ext_layout_ptn;
    using Zn = asc::te::zn_layout_ptn;
    CheckSplitOutput<Fp8, Fp8, bfloat16_t, Nd, Zn>(true, true);
    CheckSplitOutput<Fp8, Fp8, bfloat16_t, Nd, Zn>(true, true, false);
    CheckSplitOutput<Fp8, Fp8, bfloat16_t, Nd, Dn>(true, false);
    CheckSplitOutput<Fp4, Fp4, bfloat16_t, Nd, Dn>(true, false);
}

TEST_F(MxAdapterTest, SplitOutputAndPreloadFallbackLayouts)
{
    using Nd = asc::te::nd_ext_layout_ptn;
    using Dn = asc::te::dn_ext_layout_ptn;
    using Zn = asc::te::zn_layout_ptn;
    using ScaleNz = std::tuple<Zn, asc::te::nn_layout_ptn>;
    CheckSplitOutput<Fp8, Fp8, uint16_t, Nd, Zn>(false, false);
    CheckSplitOutput<Fp4, Fp4, bfloat16_t, Nd, Zn>(false, false);
    CheckSplitOutput<Fp8, Fp4, bfloat16_t, Nd, Dn>(false, false);
    CheckSplitOutput<HiF4, HiF4, bfloat16_t, Nd, Dn>(false, false);
    CheckSplitOutput<Fp8, Fp8, bfloat16_t, Nd, Nd>(false, false);
    CheckSplitOutput<Fp8, Fp8, bfloat16_t, Dn, Zn>(false, false);
    CheckSplitOutput<Fp8, Fp8, bfloat16_t, Nd, ScaleNz>(false, false);
}
#endif
} // namespace
