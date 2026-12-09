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
// Host substitutes capture adapter parameters without invoking device code.
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <typeindex>

#define __aicore__
#define ASCEND_IS_AIV (AdapterStub::isAiv)
// Bypass device helpers, while retaining the real tiling structs and adapters.
#define ASCENDC_GROUPED_MATMUL_UTILS_H
using GM_ADDR = unsigned char*;
struct Fp8 {};
struct Fp4 {};
struct HiF4 {};
struct MxScale {};
struct HiF4Scale {
    uint32_t data;
};
namespace AdapterStub {
inline bool isAiv = false;
inline unsigned calls = 0;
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
template <class... T>
using shape = std::tuple<T...>;
} // namespace asc::te
namespace Blaze::Epilogue::Block {
struct BlockEpilogueEmpty {};
} // namespace Blaze::Epilogue::Block
namespace Blaze::Gemm {
template <class T>
using MxScaleType = std::conditional_t<std::is_same_v<T, HiF4>, HiF4Scale, MxScale>;
constexpr uint32_t C0_SIZE_L0C = 16, BLOCK_CUBE = 16, DOUBLE_BUFFER_COUNT = 2;
template <class T>
constexpr T CeilAlign(T value, T alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}
struct KernelGroupedMmadWithScaleMx {};
template <int, bool = false, class = void>
struct GroupedMatmulWithScaleMx {};
namespace Block {
template <class...>
struct BlockMmad {};
struct BlockSchedulerGmmSwatWithTailSplit {};
} // namespace Block
namespace Kernel {
template <class...>
struct GemmUniversal {
    using Params = AdapterStub::Params;
    using GMMTiling = AdapterStub::Tiling;
    void operator()(const Params& params)
    {
        AdapterStub::captured = params;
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
    }
    void TearDown() override
    {
        isAiv = false;
    }

    template <class B>
    void RunAsw(bool hasBias)
    {
        GroupedMatmulTilingData::GMMWeightQuantAswParams base{};
        base.l0cSize = 16;
        TCubeTiling mm{};
        mm.isBias = hasBias;
        GROUPED_MATMUL::GmmTensorApiMxA8W4Kernel<Fp8, B, float, uint16_t>(
            Address(x), Address(w), hasBias ? Address(bias) : nullptr, Address(scale), data[5], data[6], Address(y),
            &base, &mm);
        const auto& p = captured;
        const auto& t = p.gmmParams;
        EXPECT_EQ(t.scaleKAL1, (std::is_same_v<B, HiF4> ? 2048U : 4096U));
        EXPECT_EQ(t.scaleKBL1, t.scaleKAL1);
        EXPECT_EQ(scale.type, std::type_index(typeid(Blaze::Gemm::MxScaleType<B>)));
        EXPECT_EQ(p.mmadParams.scaleBGmAddr, data[4]);
        EXPECT_EQ(p.mmadParams.biasGmAddr, hasBias ? data[3] : nullptr);
    }

    template <class B>
    void RunQuant(bool singleW, bool hasBias = false)
    {
        GMMQuantParams base{};
        base.singleW = singleW;
        QuantBasicApiMMTiling mm{};
        mm.isBias = hasBias;
        const auto readsBefore = scale.reads;
        GmmTensorApiMxKernel<B, B, float, MxScale, MxScale, uint16_t, asc::te::nd_ext_layout_ptn,
                             asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn, float>(
            Address(x), Address(w), hasBias ? Address(bias) : nullptr, Address(scale), data[5], data[6], Address(y),
            nullptr, &base, &mm);
        EXPECT_EQ(scale.reads - readsBefore, singleW ? 1U : 0U);
        if (singleW) {
            EXPECT_EQ(scale.type, std::type_index(typeid(Blaze::Gemm::MxScaleType<B>)));
        }
        EXPECT_EQ(captured.mmadParams.scaleBGmAddr, singleW ? data[4] : Address(scale));
        EXPECT_EQ(captured.mmadParams.biasGmAddr, hasBias ? data[3] : nullptr);
    }
};

TEST_F(MxAdapterTest, AswScaleWindowAndAddresses)
{
    RunAsw<Fp4>(false);
    RunAsw<HiF4>(true);
    EXPECT_EQ(calls, 2U);
    EXPECT_EQ(bias.reads, 1U);
}

TEST_F(MxAdapterTest, QuantScaleTypeAndSingleMultiWeightAddresses)
{
    RunQuant<Fp4>(true);
    RunQuant<HiF4>(true, true);
    RunQuant<HiF4>(false);
    EXPECT_EQ(calls, 3U);
    EXPECT_EQ(bias.reads, 1U);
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
}
} // namespace
