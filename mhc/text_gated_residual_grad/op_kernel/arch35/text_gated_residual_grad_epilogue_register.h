/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEXT_GATED_RESIDUAL_GRAD_EPILOGUE_REGISTER_H
#define TEXT_GATED_RESIDUAL_GRAD_EPILOGUE_REGISTER_H

#include "reg_compute/kernel_reg_compute_intf.h"
#include "text_gated_residual_grad_pipeline_arch35.h"

namespace TextGatedResidualGrad {

// Fused register tiles used by the Ascend 950 block epilogue. The caller owns UB,
// DMA and inter-core credits. Each tile owns the FP32 evaluation and rounding order.
template <typename D_T>
struct GradientRegisterTiles {
    static constexpr uint16_t RMS_FP32_LANES = HC_GRAD_A5_RMS_LANES;
    static constexpr AscendC::Reg::CastTrait ToFloat = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::Reg::CastTrait RoundToLow = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                           AscendC::Reg::MaskMergeMode::ZEROING,
                                                           AscendC::RoundMode::CAST_RINT};
    static constexpr AscendC::Reg::CastTrait SaturateToLow = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                                              AscendC::Reg::MaskMergeMode::ZEROING,
                                                              AscendC::RoundMode::CAST_RINT};

    static __simd_vf__ inline void GateAndWeightGrad(__ubuf__ float* direct, __ubuf__ float* dup,
                                                     __ubuf__ float* gradMixed, __ubuf__ float* up, __ubuf__ float* xn,
                                                     uint16_t repeats)
    {
        namespace Reg = AscendC::Reg;
        constexpr uint32_t FP32_LANES = 64U;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> ones;
        Reg::Duplicate(ones, 1.0f);
        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            const uint32_t offset = static_cast<uint32_t>(repeat) * FP32_LANES;
            Reg::RegTensor<float> sigmoid, grad, normalized, directVal;
            Reg::LoadAlign(sigmoid, up + offset);
            Reg::LoadAlign(grad, gradMixed + offset);
            Reg::LoadAlign(normalized, xn + offset);
            Reg::Muls(sigmoid, sigmoid, -1.0f, mask);
            Reg::Exp(sigmoid, sigmoid, mask);
            Reg::Adds(sigmoid, sigmoid, 1.0f, mask);
            Reg::Div(sigmoid, ones, sigmoid, mask);
            Reg::Mul(directVal, grad, sigmoid, mask);
            Reg::Muls(directVal, directVal, 0.25f, mask);
            Reg::StoreAlign(direct + offset, directVal, mask);

            Reg::Mul(grad, directVal, normalized, mask);
            Reg::Muls(sigmoid, sigmoid, -1.0f, mask);
            Reg::Adds(sigmoid, sigmoid, 1.0f, mask);
            Reg::Mul(grad, grad, sigmoid, mask);
            Reg::StoreAlign(dup + offset, grad, mask);
        }
    }

    // The tuned chunk path only exports xn and dup. Keep the cast, normalization,
    // and gate intermediates in registers instead of round-tripping through the UB.
    static __simd_vf__ inline void PackNormalizedRow(__ubuf__ D_T* xIn, __ubuf__ D_T* upIn, __ubuf__ D_T* mixedIn,
                                                     __ubuf__ float* gamma, __ubuf__ D_T* xnOut, __ubuf__ D_T* dupOut,
                                                     float inv)
    {
        namespace Reg = AscendC::Reg;
        constexpr uint32_t ROW_ELEMS = 2560U;
        constexpr uint32_t LANES = 64U;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> ones;
        Reg::Duplicate(ones, 1.0f);
        for (uint16_t repeat = 0; repeat < ROW_ELEMS / LANES; ++repeat) {
            const uint32_t offset = static_cast<uint32_t>(repeat) * LANES;
            Reg::RegTensor<D_T> packed;
            Reg::RegTensor<float> normalized, gammaVal, sigmoid, grad;
            // xnOut and dupOut may reuse xIn and upIn. Read the entire
            // current vector before either store; different iterations are disjoint.
            Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, xIn + offset);
            Reg::Cast<float, D_T, ToFloat>(normalized, packed, mask);
            Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, upIn + offset);
            Reg::Cast<float, D_T, ToFloat>(sigmoid, packed, mask);
            Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, mixedIn + offset);
            Reg::Cast<float, D_T, ToFloat>(grad, packed, mask);
            Reg::LoadAlign(gammaVal, gamma + offset);
            Reg::Muls(normalized, normalized, inv, mask);
            Reg::Mul(normalized, normalized, gammaVal, mask);
            Reg::Muls(sigmoid, sigmoid, -1.0f, mask);
            Reg::Exp(sigmoid, sigmoid, mask);
            Reg::Adds(sigmoid, sigmoid, 1.0f, mask);
            Reg::Div(sigmoid, ones, sigmoid, mask);
            Reg::Mul(grad, grad, sigmoid, mask);
            Reg::Muls(grad, grad, 0.25f, mask);
            // dup consumes the full FP32 normalized value, before xn is rounded.
            Reg::Mul(grad, grad, normalized, mask);
            Reg::Muls(sigmoid, sigmoid, -1.0f, mask);
            Reg::Adds(sigmoid, sigmoid, 1.0f, mask);
            Reg::Mul(grad, grad, sigmoid, mask);
            Reg::Cast<D_T, float, RoundToLow>(packed, normalized, mask);
            Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(xnOut + offset, packed, mask);
            Reg::Cast<D_T, float, RoundToLow>(packed, grad, mask);
            Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(dupOut + offset, packed, mask);
        }
    }

    template <uint32_t StaticHidden, uint32_t Channels = HC_GRAD_TUNED_CHANNELS>
    static __simd_vf__ inline void NormalizeFullRow(__ubuf__ D_T* xn, __ubuf__ D_T* up, __ubuf__ D_T* mixed,
                                                    __ubuf__ float* gamma, __ubuf__ float* inv, uint32_t hidden)
    {
        namespace Reg = AscendC::Reg;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> one;
        Reg::Duplicate(one, 1.0f);
        const uint32_t h = StaticHidden != 0U ? StaticHidden : hidden;
        for (uint16_t i = 0; i < h / RMS_FP32_LANES; ++i) {
            const uint32_t col = i * RMS_FP32_LANES;
            Reg::RegTensor<D_T> packed;
            Reg::RegTensor<float> mixedVal;
            Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, mixed + col);
            Reg::Cast<float, D_T, ToFloat>(mixedVal, packed, mask);
#pragma unroll
            for (uint16_t ch = 0U; ch < Channels; ++ch) {
                const uint32_t off = ch * h + col;
                Reg::RegTensor<float> normalized, scale, invVal, sig, grad;
                Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, xn + off);
                Reg::Cast<float, D_T, ToFloat>(normalized, packed, mask);
                Reg::LoadAlign(scale, gamma + off);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invVal, inv + ch);
                Reg::Mul(normalized, normalized, invVal, mask);
                Reg::Mul(normalized, normalized, scale, mask);
                Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, up + off);
                Reg::Cast<float, D_T, ToFloat>(sig, packed, mask);
                Reg::Muls(sig, sig, -1.0f, mask);
                Reg::Exp(sig, sig, mask);
                Reg::Adds(sig, sig, 1.0f, mask);
                Reg::Div(sig, one, sig, mask);
                Reg::Mul(grad, mixedVal, sig, mask);
                Reg::Muls(grad, grad, 0.25f, mask);
                Reg::Mul(grad, grad, normalized, mask);
                Reg::Muls(sig, sig, -1.0f, mask);
                Reg::Adds(sig, sig, 1.0f, mask);
                Reg::Mul(grad, grad, sig, mask);
                Reg::Cast<D_T, float, SaturateToLow>(packed, normalized, mask);
                Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(xn + off, packed, mask);
                Reg::Cast<D_T, float, SaturateToLow>(packed, grad, mask);
                Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(up + off, packed, mask);
            }
        }
    }

    static __simd_vf__ inline void NormalizeChannelPair(__ubuf__ D_T* xn, __ubuf__ D_T* up, __ubuf__ D_T* mixed,
                                                        __ubuf__ float* gamma0, __ubuf__ float* gamma1, float inv0,
                                                        float inv1)
    {
        namespace Reg = AscendC::Reg;
        constexpr uint32_t FP32_LANES = 64U;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> ones;
        Reg::Duplicate(ones, 1.0f);
        for (uint16_t repeat = 0; repeat < HC_GRAD_TUNED_HIDDEN_SIZE / FP32_LANES; ++repeat) {
            const uint32_t offset = static_cast<uint32_t>(repeat) * FP32_LANES;
            Reg::RegTensor<D_T> packed;
            Reg::RegTensor<float> mixedVal;
            Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, mixed + offset);
            Reg::Cast<float, D_T, ToFloat>(mixedVal, packed, mask);
            // The two channels share grad_mixed and each keeps xn in FP32 until dup is computed.
#pragma unroll
            for (uint16_t channel = 0U; channel < 2U; ++channel) {
                const uint32_t pairOff = offset + channel * HC_GRAD_TUNED_HIDDEN_SIZE;
                __ubuf__ float* gamma = channel == 0U ? gamma0 : gamma1;
                const float inv = channel == 0U ? inv0 : inv1;
                Reg::RegTensor<float> sigmoid, normalized, gammaVal, directVal, grad;
                Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, xn + pairOff);
                Reg::Cast<float, D_T, ToFloat>(normalized, packed, mask);
                Reg::LoadAlign(gammaVal, gamma + offset);
                Reg::Muls(normalized, normalized, inv, mask);
                Reg::Mul(normalized, normalized, gammaVal, mask);
                Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, up + pairOff);
                Reg::Cast<float, D_T, ToFloat>(sigmoid, packed, mask);
                Reg::Muls(sigmoid, sigmoid, -1.0f, mask);
                Reg::Exp(sigmoid, sigmoid, mask);
                Reg::Adds(sigmoid, sigmoid, 1.0f, mask);
                Reg::Div(sigmoid, ones, sigmoid, mask);
                Reg::Mul(directVal, mixedVal, sigmoid, mask);
                Reg::Muls(directVal, directVal, 0.25f, mask);
                Reg::Mul(grad, directVal, normalized, mask);
                Reg::Muls(sigmoid, sigmoid, -1.0f, mask);
                Reg::Adds(sigmoid, sigmoid, 1.0f, mask);
                Reg::Mul(grad, grad, sigmoid, mask);
                Reg::Cast<D_T, float, SaturateToLow>(packed, normalized, mask);
                Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(xn + pairOff, packed, mask);
                Reg::Cast<D_T, float, SaturateToLow>(packed, grad, mask);
                Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(up + pairOff, packed, mask);
            }
        }
    }

    // The final row need not contain a whole number of FP32 repeats.
    // Divide by C directly to preserve rounding for non-power-of-two C.
    static __simd_vf__ inline void DownAndActivation(__ubuf__ float* dact, __ubuf__ D_T* downAct, __ubuf__ D_T* ddown,
                                                     uint32_t count, float channels)
    {
        namespace Reg = AscendC::Reg;
        constexpr uint32_t FP32_LANES = 64U;
        const uint16_t repeats = static_cast<uint16_t>((count + FP32_LANES - 1U) / FP32_LANES);
        Reg::RegTensor<float> zero, ones, divisor;
        Reg::Duplicate(divisor, channels);
        Reg::Duplicate(zero, 0.0f);
        Reg::Duplicate(ones, 1.0f);
        for (uint16_t repeat = 0U; repeat < repeats; ++repeat) {
            auto mask = Reg::UpdateMask<float>(count);
            const uint32_t offset = static_cast<uint32_t>(repeat) * FP32_LANES;
            Reg::RegTensor<float> grad, down, sigmoid, derivative;
            Reg::RegTensor<D_T> packed;
            Reg::LoadAlign(grad, dact + offset);
            Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, downAct + offset);
            Reg::Cast<float, D_T, ToFloat>(down, packed, mask);
            // Keep the same FP32 operations as the full-K dact sum, SigmoidFp32
            // and ComputeV3Down, including the +0 operand and operation order.
            Reg::Add(grad, zero, grad, mask);
            Reg::Div(down, down, divisor, mask);
            Reg::Muls(sigmoid, down, -1.0f, mask);
            Reg::Exp(sigmoid, sigmoid, mask);
            Reg::Adds(sigmoid, sigmoid, 1.0f, mask);
            Reg::Div(sigmoid, ones, sigmoid, mask);
            Reg::Mul(grad, grad, sigmoid, mask);
            Reg::Muls(derivative, sigmoid, -1.0f, mask);
            Reg::Adds(derivative, derivative, 1.0f, mask);
            Reg::Mul(derivative, derivative, down, mask);
            Reg::Adds(derivative, derivative, 1.0f, mask);
            Reg::Mul(grad, grad, derivative, mask);
            Reg::Div(grad, grad, divisor, mask);
            Reg::Cast<D_T, float, SaturateToLow>(packed, grad, mask);
            Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(ddown + offset, packed, mask);
            Reg::Mul(derivative, down, sigmoid, mask);
            Reg::Cast<D_T, float, SaturateToLow>(packed, derivative, mask);
            Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(downAct + offset, packed, mask);
        }
    }

    static __simd_vf__ inline void DirectGradient(__ubuf__ float* total, __ubuf__ float* up, __ubuf__ float* dx2,
                                                  uint16_t repeats)
    {
        namespace Reg = AscendC::Reg;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> ones;
        Reg::Duplicate(ones, 1.0f);
        for (uint16_t rep = 0; rep < repeats; ++rep) {
            const uint32_t off = static_cast<uint32_t>(rep) * 64U;
            Reg::RegTensor<float> z, grad, dx;
            Reg::LoadAlign(z, up + off);
            Reg::LoadAlign(grad, total + off);
            Reg::LoadAlign(dx, dx2 + off);
            Reg::Muls(z, z, -1.0f, mask);
            Reg::Exp(z, z, mask);
            Reg::Adds(z, z, 1.0f, mask);
            Reg::Div(z, ones, z, mask);
            Reg::Mul(grad, grad, z, mask);
            Reg::Muls(grad, grad, 0.25f, mask);
            Reg::Add(grad, grad, dx, mask);
            Reg::StoreAlign(total + off, grad, mask);
        }
    }

    static __simd_vf__ inline void ProjectRms(__ubuf__ float* x, __ubuf__ float* total, __ubuf__ float* gamma,
                                              __ubuf__ float* pending, __ubuf__ float* gn, __ubuf__ float* invPtr,
                                              uint16_t repeats)
    {
        namespace Reg = AscendC::Reg;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> inv;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, invPtr);
        for (uint16_t rep = 0; rep < repeats; ++rep) {
            const uint32_t off = static_cast<uint32_t>(rep) * 64U;
            Reg::RegTensor<float> xhat, grad, g, p, product;
            Reg::LoadAlign(xhat, x + off);
            Reg::LoadAlign(grad, total + off);
            Reg::LoadAlign(g, gamma + off);
            Reg::LoadAlign(p, pending + off);
            Reg::Mul(xhat, xhat, inv, mask);
            Reg::Mul(product, xhat, grad, mask);
            Reg::Add(p, p, product, mask);
            Reg::Mul(grad, grad, g, mask);
            Reg::Mul(product, grad, xhat, mask);
            Reg::StoreAlign(x + off, xhat, mask);
            Reg::StoreAlign(pending + off, p, mask);
            Reg::StoreAlign(gn + off, grad, mask);
            Reg::StoreAlign(total + off, product, mask);
        }
    }

    // Compute both RMS projection passes and the output in the vector pipeline.
    // Only dx2/xhat and gn cross the projection reduction; inv_rms stays in a register.
    template <uint32_t StaticHidden>
    static __simd_vf__ inline void ProjectPackedRow(__ubuf__ D_T* mixed, __ubuf__ D_T* up, __ubuf__ D_T* xIn,
                                                    __ubuf__ float* dx2, __ubuf__ float* gamma, __ubuf__ float* pending,
                                                    __ubuf__ float* gn, __ubuf__ float* invPtr, __ubuf__ D_T* dxOut,
                                                    uint32_t hidden)
    {
        namespace Reg = AscendC::Reg;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> zero, one, width, inv, sum, grad, xhat;
        Reg::Duplicate(zero, 0.0f);
        Reg::Duplicate(one, 1.0f);
        const uint32_t h = StaticHidden != 0U ? StaticHidden : hidden;
        const uint16_t repeats = static_cast<uint16_t>(h / RMS_FP32_LANES);
        Reg::Duplicate(width, static_cast<float>(static_cast<int32_t>(h)));
        Reg::Duplicate(sum, 0.0f);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, invPtr);
        AccumulatePackedRmsProducts(mixed, up, xIn, dx2, gamma, pending, gn, one, inv, sum, mask, repeats);
        Reg::RegTensor<float> reduced, mean, residual, absMean;
        Reg::ReduceSum(reduced, sum, mask);
        Reg::Duplicate(mean, reduced, mask);
        Reg::Div(mean, mean, width, mask);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        ReducePackedRmsResidual(dx2, gn, mean, width, sum, residual, mask, repeats);
        Reg::MaskReg finiteMean, hasResidual;
        Reg::Abs(absMean, mean, mask);
        Reg::CompareScalar<float, AscendC::CMPMODE::LE>(finiteMean, absMean, HC_GRAD_MAX_FINITE_FLOAT, mask);
        Reg::Select(residual, residual, zero, finiteMean);
        Reg::CompareScalar<float, AscendC::CMPMODE::NE>(hasResidual, residual, 0.0f, mask);
        Reg::Muls(mean, mean, -1.0f, mask);
        Reg::Muls(residual, residual, -1.0f, mask);
        for (uint16_t i = 0; i < repeats; ++i) {
            const uint16_t off = i * RMS_FP32_LANES;
            Reg::RegTensor<D_T> packed;
            Reg::RegTensor<float> corrected;
            Reg::LoadAlign(xhat, dx2 + off);
            Reg::LoadAlign(grad, gn + off);
            Reg::MulAddDst(grad, xhat, mean, mask);
            Reg::Add(corrected, grad, zero, mask);
            Reg::MulAddDst(corrected, xhat, residual, mask);
            Reg::Select(grad, corrected, grad, hasResidual);
            Reg::Mul(grad, grad, inv, mask);
            Reg::Cast<D_T, float, SaturateToLow>(packed, grad, mask);
            Reg::StoreAlign<D_T, Reg::StoreDist::DIST_PACK_B32>(dxOut + off, packed, mask);
        }
    }

private:
    static __simd_callee__ __attribute__((always_inline)) inline void AccumulatePackedRmsProducts(
        __ubuf__ D_T* mixed, __ubuf__ D_T* up, __ubuf__ D_T* xIn, __ubuf__ float* dx2, __ubuf__ float* gamma,
        __ubuf__ float* pending, __ubuf__ float* gn, AscendC::Reg::RegTensor<float>& one,
        AscendC::Reg::RegTensor<float>& inv, AscendC::Reg::RegTensor<float>& sum, AscendC::Reg::MaskReg& mask,
        uint16_t repeats)
    {
        namespace Reg = AscendC::Reg;
        Reg::RegTensor<float> grad, xhat, product;
        const uint16_t halfRepeats = repeats / HC_GRAD_A5_RMS_GROUPS;
        for (uint16_t base = 0U; base < repeats; base += halfRepeats) {
            Reg::RegTensor<float> halfSum;
            Reg::Duplicate(halfSum, 0.0f);
            for (uint16_t i = 0U; i < halfRepeats; ++i) {
                const uint16_t off = (base + i) * RMS_FP32_LANES;
                Reg::RegTensor<D_T> packed;
                Reg::RegTensor<float> gate, dx, scale, partial;
                Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, mixed + off);
                Reg::Cast<float, D_T, ToFloat>(grad, packed, mask);
                Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, up + off);
                Reg::Cast<float, D_T, ToFloat>(gate, packed, mask);
                Reg::LoadAlign<D_T, Reg::LoadDist::DIST_UNPACK_B16>(packed, xIn + off);
                Reg::Cast<float, D_T, ToFloat>(xhat, packed, mask);
                Reg::LoadAlign(dx, dx2 + off);
                Reg::LoadAlign(scale, gamma + off);
                Reg::LoadAlign(partial, pending + off);
                Reg::Muls(gate, gate, -1.0f, mask);
                Reg::Exp(gate, gate, mask);
                Reg::Adds(gate, gate, 1.0f, mask);
                Reg::Div(gate, one, gate, mask);
                Reg::Mul(grad, grad, gate, mask);
                Reg::Muls(grad, grad, 0.25f, mask);
                Reg::Add(grad, grad, dx, mask);
                Reg::Mul(xhat, xhat, inv, mask);
                Reg::Mul(product, xhat, grad, mask);
                Reg::Add(partial, partial, product, mask);
                Reg::Mul(grad, grad, scale, mask);
                Reg::Mul(product, grad, xhat, mask);
                Reg::Add(halfSum, halfSum, product, mask);
                Reg::StoreAlign(dx2 + off, xhat, mask);
                Reg::StoreAlign(gn + off, grad, mask);
                Reg::StoreAlign(pending + off, partial, mask);
            }
            Reg::Add(sum, sum, halfSum, mask);
        }
    }

    static __simd_callee__ __attribute__((always_inline)) inline void ReducePackedRmsResidual(
        __ubuf__ float* dx2, __ubuf__ float* gn, AscendC::Reg::RegTensor<float>& mean,
        AscendC::Reg::RegTensor<float>& width, AscendC::Reg::RegTensor<float>& sum,
        AscendC::Reg::RegTensor<float>& residual, AscendC::Reg::MaskReg& mask, uint16_t repeats)
    {
        namespace Reg = AscendC::Reg;
        Reg::RegTensor<float> reduced, grad, xhat, product;
        Reg::Duplicate(sum, 0.0f);
        const uint16_t halfRepeats = repeats / HC_GRAD_A5_RMS_GROUPS;
        for (uint16_t base = 0U; base < repeats; base += halfRepeats) {
            Reg::RegTensor<float> halfSum;
            Reg::Duplicate(halfSum, 0.0f);
            for (uint16_t i = 0U; i < halfRepeats; ++i) {
                const uint16_t off = (base + i) * RMS_FP32_LANES;
                Reg::LoadAlign(xhat, dx2 + off);
                Reg::LoadAlign(grad, gn + off);
                Reg::Mul(product, grad, xhat, mask);
                Reg::Sub(product, product, mean, mask);
                Reg::Add(halfSum, halfSum, product, mask);
            }
            Reg::Add(sum, sum, halfSum, mask);
        }
        Reg::ReduceSum(reduced, sum, mask);
        Reg::Duplicate(residual, reduced, mask);
        Reg::Div(residual, residual, width, mask);
    }
};

} // namespace TextGatedResidualGrad
#endif // TEXT_GATED_RESIDUAL_GRAD_EPILOGUE_REGISTER_H
