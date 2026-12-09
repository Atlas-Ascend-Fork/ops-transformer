/**
 * MXFP8 block-scale MatMul identity probe.
 *
 * Purpose: answer one question before any rewrite of RunMlaPrologue —
 * can the 950 MX BlockMmad consume the whole K=4096 inside one call and emit
 * a single Fixpipe, instead of the 32 L0C->UB handoffs the current FP32
 * two-dimensional block-scale path is forced into?
 *
 * Reference for the invocation shape:
 *   ops-tensor/include/blaze/gemm/kernel/kernel_qbmm_mx_without_batch.h
 *   ops-tensor/include/blaze/gemm/block/block_mmad_qbmm_mx.h   (3510 only)
 *
 * Scale layout (from CopyScalesInL1 / GemmUniversal::Process):
 *   scaleKLen = CeilDiv(K, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE   // = K/32
 *   scaleA    ScaleANDLayoutPtn, C0 = SCALE_C0 = 2, shape (M, scaleKLen)
 *   scaleB    ScaleBNDLayoutPtn, C0 = SCALE_C0 = 2, shape (scaleKLen, N)
 * which is what `npu_dynamic_mx_quant` and `reshape_mx_scale` already produce:
 * a [.., K/64, 2] uint8 pair layout.
 */

#pragma once

#include "kernel_basic_intf.h"
#include "kernel_operator.h"
#include "interface/reg_compute/kernel_reg_compute_utils.h"
#include "tensor_api/tensor.h"

#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"

namespace Dsv4Mla950::PhaseBMx {

using Fp8 = fp8_e4m3fn_t;
using E8m0 = AscendC::fp8_e8m0_t;
using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
using BlockShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

using LayoutA = AscendC::Te::NDExtLayoutPtn;
using LayoutBNd = AscendC::Te::NDExtLayoutPtn;
using LayoutC = AscendC::Te::NDExtLayoutPtn;
using LayoutBias = AscendC::Te::NDExtLayoutPtn;

using MxDispatch = Blaze::Gemm::MatmulWithScaleMx<Blaze::Gemm::NONE_FULL_LOAD_MODE, false>;

using MxDualDstDispatch =
    Blaze::Gemm::MatmulWithScaleMx<Blaze::Gemm::NONE_FULL_LOAD_MODE, false, Blaze::Gemm::KernelMmadWithScaleMx,
                                   Blaze::Gemm::L0C2UB_MODE_DUAL_DST_SPLIT_M>;

template <typename LayoutB>
using MxMmadFor =
    Blaze::Gemm::Block::BlockMmad<MxDispatch, Fp8, LayoutA, Fp8, LayoutB, bfloat16_t, LayoutC, float, LayoutBias>;

template <typename LayoutB>
using MxF32MmadFor =
    Blaze::Gemm::Block::BlockMmad<MxDispatch, Fp8, LayoutA, Fp8, LayoutB, float, LayoutC, float, LayoutBias>;

template <typename LayoutB>
using MxDualDstF32MmadFor =
    Blaze::Gemm::Block::BlockMmad<MxDualDstDispatch, Fp8, LayoutA, Fp8, LayoutB, float, LayoutC, float, LayoutBias>;

static constexpr AscendC::Reg::CastTrait kIdentityFp32ToBf16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

// The dual-destination FIX result occupies FP32 UB [0, 4096) for M4 and
// [0, 8192) for M8. Keep the BF16
// copy away from it so a later stage can consume the matrix result in place.
constexpr uint32_t kWqbPersistentBf16Offset = 8192;

__simd_vf__ inline void CastIdentityFp32ToBf16(__ubuf__ bfloat16_t* dst, __ubuf__ float* src, uint32_t count)
{
    AscendC::Reg::RegTensor<float> input;
    AscendC::Reg::RegTensor<bfloat16_t> output;
    for (uint32_t offset = 0; offset < count; offset += 64) {
        uint32_t current = count - offset < 64 ? count - offset : 64;
        auto mask = AscendC::Reg::UpdateMask<float>(current);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(input, src + offset);
        AscendC::Reg::Cast<bfloat16_t, float, kIdentityFp32ToBf16>(output, input, mask);
        AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, output, mask);
    }
}

static constexpr int64_t kC0Size = AscendC::Te::C0_ELEMENT<Fp8>;
using MakeLayoutA = AscendC::Te::FrameLayoutFormat<LayoutA, AscendC::Std::Int<kC0Size>>;
template <typename LayoutB>
using MakeLayoutBFor = AscendC::Te::FrameLayoutFormat<LayoutB, AscendC::Std::Int<kC0Size>>;
using MakeLayoutC = AscendC::Te::FrameLayoutFormat<LayoutC, AscendC::Std::Int<AscendC::Te::C0_ELEMENT<bfloat16_t>>>;
using MakeLayoutCF32 = AscendC::Te::FrameLayoutFormat<LayoutC, AscendC::Std::Int<AscendC::Te::C0_ELEMENT<float>>>;
using MakeLayoutScaleA =
    AscendC::Te::FrameLayoutFormat<AscendC::Te::ScaleANDLayoutPtn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>;
using MakeLayoutScaleB =
    AscendC::Te::FrameLayoutFormat<AscendC::Te::ScaleBNDLayoutPtn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>;

/**
 * One logical pair owns one TileN-wide column stripe and consumes all of K
 * inside a single BlockMmad call.  Output goes straight to GM as BF16 so the
 * probe compares byte-for-byte against the npu_quant_matmul golden.
 */
template <int64_t M, int64_t K, int64_t N, int64_t TileN, int64_t KL1, int64_t ScaleKL1, int64_t BaseK = 128,
          int64_t L1BufNum = 2, typename LayoutB = LayoutBNd, bool Lookahead = false>
__aicore__ inline void RunMxMatmulIdentity(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR c)
{
    static_assert(N % TileN == 0, "N must tile evenly");
    static_assert(K % KL1 == 0, "K must tile evenly over L1");
    static_assert(ScaleKL1 % KL1 == 0, "scaleKL1 must be a multiple of kL1");

    constexpr int64_t kStripes = N / TileN;
    constexpr int64_t kLogicalCores = 28;
    constexpr int64_t kActiveCores = kStripes < kLogicalCores ? kStripes : kLogicalCores;
    constexpr int64_t kScaleKLen =
        ((K + Blaze::Gemm::MXFP_DIVISOR_SIZE - 1) / Blaze::Gemm::MXFP_DIVISOR_SIZE) * Blaze::Gemm::MXFP_MULTI_BASE_SIZE;

    const int64_t logicalCore = static_cast<int64_t>(AscendC::GetBlockIdx() / AscendC::GetTaskRation());
    if (logicalCore >= kActiveCores)
        return;

    // The MX BlockMmad drives Cube only; the AIVs just have to reach the
    // trailing SyncAll so the kernel can retire.
    if ASCEND_IS_AIC {
        auto gmA = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(a)), MakeLayoutA{}(M, K));
        auto gmB = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(b)),
            MakeLayoutBFor<LayoutB>{}(K, N));
        auto gmScaleA = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleA)),
            MakeLayoutScaleA{}(M, kScaleKLen));
        auto gmScaleB = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleB)),
            MakeLayoutScaleB{}(kScaleKLen, N));
        auto gmC = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ bfloat16_t*>(c)),
            MakeLayoutC{}(M, N));
        // Bias is disabled; the tensor only has to be well formed.
        auto gmBias = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ float*>(c)),
            AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1L, N));

        MxMmadFor<LayoutB> mm;
        typename MxMmadFor<LayoutB>::L1Params l1Params;
        l1Params.kL1 = KL1;
        l1Params.scaleKL1 = ScaleKL1;
        l1Params.l1BufNum = L1BufNum;
        // l0TileShape describes the L0 tile, not the problem or the L1 tile:
        //   baseM  L0A tile height.  The FP32-block-scale path also uses 16
        //          here even though M == 1; passing the raw M traps the AIC.
        //   baseK  L0 K step.  One L0B ping-pong half is 32 KiB, so
        //          baseN * baseK must stay <= 32768 for FP8.
        static_assert(TileN * BaseK <= 32 * 1024, "L0B ping-pong half is 32 KiB");
        mm.Init(ProblemShape{M, N, K, 1}, BlockShape{16, TileN, BaseK, 0}, l1Params,
                /*isBias=*/false,
                /*dbL0C=*/false,
                /*splitKNum=*/1);

        // N may be far wider than the core count (WqB has 32768 columns), so
        // each core walks its own stripes.  Repeated operator() calls are the
        // same pattern the upstream GemmUniversal scheduler loop uses.
        for (int64_t stripe = logicalCore; stripe < kStripes; stripe += kActiveCores) {
            const int64_t nPos = stripe * TileN;

            auto blockA = gmA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, K));
            auto blockScaleA = gmScaleA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, kScaleKLen));
            auto blockB = gmB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(K, TileN));
            auto blockScaleB =
                gmScaleB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(kScaleKLen, TileN));
            auto blockBias = gmBias.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(1L, TileN));
            auto blockC = gmC.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(M, TileN));

            mm(blockA, blockB, blockScaleA, blockScaleB, blockBias, blockC, BlockShape{M, TileN, K, 1});
        }
    }
}

__simd_vf__ inline void MergeSplitKFp32ToBf16(__ubuf__ bfloat16_t* output, __ubuf__ float* partial0,
                                              __ubuf__ float* partial1, uint32_t count)
{
    AscendC::Reg::RegTensor<float> input0;
    AscendC::Reg::RegTensor<float> input1;
    AscendC::Reg::RegTensor<float> sum;
    AscendC::Reg::RegTensor<bfloat16_t> converted;
    for (uint32_t offset = 0; offset < count; offset += 64) {
        uint32_t current = count - offset < 64 ? count - offset : 64;
        auto mask = AscendC::Reg::UpdateMask<float>(current);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(input0, partial0 + offset);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(input1, partial1 + offset);
        AscendC::Reg::Add(sum, input0, input1, mask);
        AscendC::Reg::Cast<bfloat16_t, float, kIdentityFp32ToBf16>(converted, sum, mask);
        AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(output + offset, converted, mask);
    }
}

/**
 * Cross-AIC Split-K identity probe for the S2 projections.
 *
 * Two AICs own the same 128-column stripe and each computes one contiguous
 * half of K into a separate FP32 GM plane.  After every AIC has completed,
 * the two paired AIVs merge two rows each in the fixed order partial0 +
 * partial1, cast once with RINT, and write the original BF16 output layout.
 */
template <int64_t K, int64_t N>
__aicore__ inline void RunMxMatmulIdentityNzSplitK2AicTask(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB,
                                                           GM_ADDR partialWorkspace, int64_t task)
{
    constexpr int64_t M = 4;
    constexpr int64_t TileN = 128;
    constexpr int64_t KHalf = K / 2;
    constexpr int64_t ScaleKLen = K / 32;
    constexpr int64_t ScaleKHalf = KHalf / 32;
    constexpr int64_t BaseK = 256;
    constexpr int64_t KL1 = 1024;
    static_assert(K % 2 == 0 && KHalf % 64 == 0, "each K split must satisfy MX 64-element alignment");
    static_assert(N % TileN == 0, "N must tile evenly");
    static_assert(TileN * BaseK <= 32 * 1024, "L0B ping-pong half is 32 KiB");

    if ASCEND_IS_AIC {
        const int64_t stripe = task / 2;
        const int64_t split = task % 2;
        const int64_t kPos = split * KHalf;
        const int64_t scaleKPos = split * ScaleKHalf;
        const int64_t nPos = stripe * TileN;

        auto gmA = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(a)), MakeLayoutA{}(M, K));
        auto gmB = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(b)),
            MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(K, N));
        auto gmScaleA = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleA)),
            MakeLayoutScaleA{}(M, ScaleKLen));
        auto gmScaleB = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleB)),
            MakeLayoutScaleB{}(ScaleKLen, N));
        auto gmPartial = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ float*>(partialWorkspace)),
            MakeLayoutCF32{}(2 * M, N));
        auto gmBias = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ float*>(partialWorkspace)),
            AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1L, N));

        auto blockA = gmA.Slice(AscendC::Te::MakeCoord(0L, kPos), AscendC::Te::MakeShape(M, KHalf));
        auto blockB = gmB.Slice(AscendC::Te::MakeCoord(kPos, nPos), AscendC::Te::MakeShape(KHalf, TileN));
        auto blockScaleA = gmScaleA.Slice(AscendC::Te::MakeCoord(0L, scaleKPos), AscendC::Te::MakeShape(M, ScaleKHalf));
        auto blockScaleB =
            gmScaleB.Slice(AscendC::Te::MakeCoord(scaleKPos, nPos), AscendC::Te::MakeShape(ScaleKHalf, TileN));
        auto blockPartial = gmPartial.Slice(AscendC::Te::MakeCoord(split * M, nPos), AscendC::Te::MakeShape(M, TileN));
        auto blockBias = gmBias.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(1L, TileN));

        MxF32MmadFor<AscendC::Te::NZLayoutPtn> mm;
        typename MxF32MmadFor<AscendC::Te::NZLayoutPtn>::L1Params l1Params;
        l1Params.kL1 = KL1;
        l1Params.scaleKL1 = KL1;
        l1Params.l1BufNum = 2;
        mm.Init(ProblemShape{M, N, KHalf, 1}, BlockShape{16, TileN, BaseK, 0}, l1Params,
                /*isBias=*/false, /*dbL0C=*/false, /*splitKNum=*/1);
        mm(blockA, blockB, blockScaleA, blockScaleB, blockBias, blockPartial, BlockShape{M, TileN, KHalf, 1});
    }
}

template <int64_t N>
__aicore__ inline void MergeMxMatmulIdentityNzSplitK2AivStripe(GM_ADDR partialWorkspace, GM_ADDR c, int64_t stripe)
{
    constexpr uint32_t M = 4;
    constexpr uint32_t TileN = 128;
    constexpr uint32_t RowsPerAiv = M / 2;
    constexpr uint32_t LocalElements = RowsPerAiv * TileN;
    constexpr uint32_t Partial0Offset = 0;
    constexpr uint32_t Partial1Offset = LocalElements * sizeof(float);
    constexpr uint32_t OutputOffset = 2 * LocalElements * sizeof(float);

    if ASCEND_IS_AIV {
        const uint32_t firstRow = AscendC::GetSubBlockIdx() * RowsPerAiv;
        const uint32_t nPos = stripe * TileN;

        AscendC::GlobalTensor<float> partialGm;
        AscendC::GlobalTensor<bfloat16_t> outputGm;
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partialWorkspace));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c));
        AscendC::LocalTensor<float> partial0Local{AscendC::TPosition::VECIN, Partial0Offset, LocalElements};
        AscendC::LocalTensor<float> partial1Local{AscendC::TPosition::VECIN, Partial1Offset, LocalElements};
        AscendC::LocalTensor<bfloat16_t> outputLocal{AscendC::TPosition::VECOUT, OutputOffset, LocalElements};

        for (uint32_t row = 0; row < RowsPerAiv; ++row) {
            const uint32_t globalRow = firstRow + row;
            AscendC::DataCopy(partial0Local[row * TileN], partialGm[globalRow * N + nPos], TileN);
            AscendC::DataCopy(partial1Local[row * TileN], partialGm[(M + globalRow) * N + nPos], TileN);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        asc_vf_call<MergeSplitKFp32ToBf16>(reinterpret_cast<__ubuf__ bfloat16_t*>(OutputOffset),
                                           reinterpret_cast<__ubuf__ float*>(Partial0Offset),
                                           reinterpret_cast<__ubuf__ float*>(Partial1Offset), LocalElements);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        for (uint32_t row = 0; row < RowsPerAiv; ++row) {
            const uint32_t globalRow = firstRow + row;
            AscendC::DataCopy(outputGm[globalRow * N + nPos], outputLocal[row * TileN], TileN);
        }
    }
}

template <int64_t K, int64_t N>
__aicore__ inline void RunMxMatmulIdentityNzSplitK2(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB,
                                                    GM_ADDR partialWorkspace, GM_ADDR c)
{
    constexpr int64_t TileN = 128;
    constexpr int64_t Stripes = N / TileN;
    constexpr int64_t Tasks = Stripes * 2;
    const int64_t logicalCore = static_cast<int64_t>(AscendC::GetBlockIdx() / AscendC::GetTaskRation());

    if ASCEND_IS_AIC {
        if (logicalCore < Tasks) {
            RunMxMatmulIdentityNzSplitK2AicTask<K, N>(a, b, scaleA, scaleB, partialWorkspace, logicalCore);
        }
    }

    AscendC::SyncAll<false>();

    if ASCEND_IS_AIV {
        if (logicalCore < Stripes) {
            MergeMxMatmulIdentityNzSplitK2AivStripe<N>(partialWorkspace, c, logicalCore);
        }
    }

    AscendC::SyncAll<false>();
}

/**
 * Compute one physical-NZ MX tile into dual-destination FP32 UB.  Each AIV
 * receives M/2 rows, casts once to persistent BF16 UB, and optionally writes
 * those rows to the original GM matrix layout.
 */
template <int64_t M, int64_t K, int64_t N, int64_t TileN, int64_t KL1, int64_t BaseK, bool WriteGm>
__aicore__ inline void RunMxNzL0cToUbTile(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR c, int64_t tile)
{
    constexpr int64_t ScaleKLen = K / 32;
    static_assert(M % 2 == 0, "dual-destination FIX splits M across two AIVs");
    static_assert(K % KL1 == 0 && KL1 % 64 == 0, "MX K tiling must be 64 aligned");
    static_assert(TileN * BaseK <= 32 * 1024, "L0B ping-pong half is 32 KiB");

    if ASCEND_IS_AIC {
        auto gmA = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(a)), MakeLayoutA{}(M, K));
        auto gmB = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(b)),
            MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(K, N));
        auto gmScaleA = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleA)),
            MakeLayoutScaleA{}(M, ScaleKLen));
        auto gmScaleB = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleB)),
            MakeLayoutScaleB{}(ScaleKLen, N));
        auto gmBias = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ float*>(c)),
            AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1L, N));
        const int64_t nPos = tile * TileN;
        auto blockA = gmA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, K));
        auto blockB = gmB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(K, TileN));
        auto blockScaleA = gmScaleA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, ScaleKLen));
        auto blockScaleB = gmScaleB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(ScaleKLen, TileN));
        auto blockBias = gmBias.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(1L, TileN));
        auto ubC = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::UB, float>(0),
                                           AscendC::Te::MakeFrameLayout<AscendC::Te::NDLayoutPtn>(M, TileN));

        MxDualDstF32MmadFor<AscendC::Te::NZLayoutPtn> mm;
        typename MxDualDstF32MmadFor<AscendC::Te::NZLayoutPtn>::L1Params l1Params;
        l1Params.kL1 = KL1;
        l1Params.scaleKL1 = KL1;
        l1Params.l1BufNum = 2;
        mm.Init(ProblemShape{M, N, K, 1}, BlockShape{16, TileN, BaseK, 0}, l1Params,
                /*isBias=*/false, /*dbL0C=*/false, /*splitKNum=*/1);
        mm(blockA, blockB, blockScaleA, blockScaleB, blockBias, ubC, BlockShape{M, TileN, K, 1});
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(0);
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(16);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(1);
        AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(17);
    }

    if ASCEND_IS_AIV {
        AscendC::CrossCoreWaitFlag<4, PIPE_V>(0);
        constexpr uint32_t RowsPerAiv = M / 2;
        constexpr uint32_t LocalElements = RowsPerAiv * TileN;
        constexpr uint32_t Bf16Offset = kWqbPersistentBf16Offset;
        asc_vf_call<CastIdentityFp32ToBf16>(reinterpret_cast<__ubuf__ bfloat16_t*>(Bf16Offset),
                                            reinterpret_cast<__ubuf__ float*>(0), LocalElements);

        if constexpr (WriteGm) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            const uint32_t firstRow = AscendC::GetSubBlockIdx() * RowsPerAiv;
            AscendC::GlobalTensor<bfloat16_t> outGm;
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c));
            AscendC::LocalTensor<bfloat16_t> outLocal{AscendC::TPosition::VECOUT, Bf16Offset, LocalElements};
            for (uint32_t row = 0; row < RowsPerAiv; ++row) {
                AscendC::DataCopy(outGm[(firstRow + row) * N + tile * TileN], outLocal[row * TileN], TileN);
            }
            AscendC::PipeBarrier<PIPE_MTE3>();
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(1);
        } else {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CrossCoreSetFlag<4, PIPE_V>(1);
        }
    }
}

/**
 * WqB L0C->UB identity probe.  Each of 16 MIX blocks owns one 512-column
 * head. Dual-destination FIX sends M/2 FP32 rows to each AIV. The AIV uses
 * RINT to cast its rows to BF16; WriteGm optionally writes [M,8192] to GM.
 */
template <bool WriteGm = true, int64_t KL1 = 256, int64_t ScaleKL1 = KL1, int64_t L1BufNum = 2,
          bool FullL1SingleSlot = false, AscendC::Te::CacheMode BCacheMode = AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
          uint32_t Fp32UbOffset = 0, bool Lookahead = false, int64_t Tokens = 4>
__aicore__ inline void RunWqbNzL0cToUbIdentity(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR c)
{
    static_assert(Tokens == 4 || Tokens == 8, "WqB dual-destination path supports M4/M8 only");
    constexpr int64_t M = Tokens;
    constexpr int64_t K = 1024;
    constexpr int64_t N = 8192;
    constexpr int64_t TileN = 512;
    constexpr int64_t BaseK = 64;
    constexpr int64_t kHeads = N / TileN;
    // FIX writes M/2 rows per AIV. Only the default offset is used by M8;
    // M4's diagnostic high-offset probes retain their historical layout.
    static_assert(Tokens != 8 || Fp32UbOffset == 0, "M8 uses the reviewed FP32 UB range [0,8192)");
    static_assert((M / 2) * TileN * sizeof(float) <= kWqbPersistentBf16Offset,
                  "FP32 FIX output must not overlap its BF16 destination");
    constexpr int64_t kScaleKLen = (K / Blaze::Gemm::MXFP_DIVISOR_SIZE) * Blaze::Gemm::MXFP_MULTI_BASE_SIZE;
    static_assert(!FullL1SingleSlot, "full-L1 offset override is restricted to stage probes");

    const int64_t head = static_cast<int64_t>(AscendC::GetBlockIdx() / AscendC::GetTaskRation());
    if (head < kHeads) {
        if ASCEND_IS_AIC {
            auto gmA = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(a)),
                MakeLayoutA{}(M, K));
            auto gmB = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(b)),
                MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(K, N));
            auto gmScaleA = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleA)),
                MakeLayoutScaleA{}(M, kScaleKLen));
            auto gmScaleB = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleB)),
                MakeLayoutScaleB{}(kScaleKLen, N));
            auto gmBias = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ float*>(c)),
                AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1L, N));

            const int64_t nPos = head * TileN;
            auto blockA = gmA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, K));
            auto blockB = gmB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(K, TileN));
            auto blockScaleA = gmScaleA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, kScaleKLen));
            auto blockScaleB =
                gmScaleB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(kScaleKLen, TileN));
            // Cache policy is attached to the exact GM slices consumed by this
            // head.  The default remains NORMAL for every existing caller.
            blockB.SetL2CacheHint(BCacheMode);
            blockScaleB.SetL2CacheHint(BCacheMode);
            auto blockBias = gmBias.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(1L, TileN));
            auto ubC = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::UB, float>(Fp32UbOffset),
                                               AscendC::Te::MakeFrameLayout<AscendC::Te::NDLayoutPtn>(M, TileN));

            MxDualDstF32MmadFor<AscendC::Te::NZLayoutPtn> mm;
            typename MxDualDstF32MmadFor<AscendC::Te::NZLayoutPtn>::L1Params l1Params;
            l1Params.kL1 = KL1;
            l1Params.scaleKL1 = ScaleKL1;
            l1Params.l1BufNum = L1BufNum;
            mm.Init(ProblemShape{M, N, K, 1}, BlockShape{16, TileN, BaseK, 0}, l1Params,
                    /*isBias=*/false, /*dbL0C=*/false, /*splitKNum=*/1);
            mm(blockA, blockB, blockScaleA, blockScaleB, blockBias, ubC, BlockShape{M, TileN, K, 1});
            AscendC::PipeBarrier<PIPE_FIX>();
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(0);
            AscendC::CrossCoreSetFlag<4, PIPE_FIX>(16);
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(1);
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(17);
        }

        if ASCEND_IS_AIV {
            AscendC::CrossCoreWaitFlag<4, PIPE_V>(0);
            constexpr uint32_t kRowsPerAiv = M / 2;
            constexpr uint32_t kLocalElements = kRowsPerAiv * TileN;
            constexpr uint32_t kBf16Offset = kWqbPersistentBf16Offset;
            __ubuf__ bfloat16_t* output = reinterpret_cast<__ubuf__ bfloat16_t*>(kBf16Offset);
            __ubuf__ float* input = reinterpret_cast<__ubuf__ float*>(Fp32UbOffset);
            asc_vf_call<CastIdentityFp32ToBf16>(output, input, kLocalElements);

            if constexpr (WriteGm) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

                const uint32_t firstRow = AscendC::GetSubBlockIdx() * kRowsPerAiv;
                AscendC::GlobalTensor<bfloat16_t> outGm;
                outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c));
                AscendC::LocalTensor<bfloat16_t> outLocal{AscendC::TPosition::VECOUT, kBf16Offset, kLocalElements};
                for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
                    AscendC::DataCopy(outGm[(firstRow + row) * N + head * TileN], outLocal[row * TileN], TileN);
                }
                AscendC::PipeBarrier<PIPE_MTE3>();
                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(1);
            } else {
                // No MTE3 consumer exists.  Order the ack after the cast on
                // the Vector pipe; the BF16 tile remains live in local UB.
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::CrossCoreSetFlag<4, PIPE_V>(1);
            }
        }
    }
}

} // namespace Dsv4Mla950::PhaseBMx
