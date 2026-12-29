/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file moe_finalize_routing_v2_partial_load.h
 * \brief
 */

#ifndef MOE_FINALIZE_ROUTING_V2_BASE_H_
#define MOE_FINALIZE_ROUTING_V2_BASE_H_
#include "kernel_operator.h"
#include "moe_finalize_routing_v2_tiling_struct.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace MoeFinalizeRoutingV2Regbase {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::UnalignRegForLoad;
using AscendC::Reg::UnalignRegForStore;

constexpr int32_t DROPLESS_COLUMN = 0; // 按列读取
constexpr int32_t DROP_PAD_COLUMN = 1; // 按列读取
constexpr int32_t DROPLESS_ROW = 2;    // 按行读取
constexpr int32_t DROP_PAD_ROW = 3;    // 按行读取
constexpr int32_t INVALID_IDX = -1;
constexpr int32_t DOUBLE_BUFFER = 2;
constexpr int32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float);

constexpr uint32_t UBBLOCKSIZE = 32u;
constexpr uint32_t VREGSIZE = 256u;
constexpr uint32_t VL_B16 = VREGSIZE / sizeof(bfloat16_t); // 128
constexpr uint32_t HIF4_BLOCK_SIZE = 64u;
constexpr uint32_t NUM_FP4_IN_BYTE = 2u;
constexpr uint32_t X_ADDR_STRIDE = VL_B16 / NUM_FP4_IN_BYTE;      // 64
constexpr uint32_t SCALES_ADDR_STRIDE = VL_B16 / HIF4_BLOCK_SIZE; // 2
constexpr uint32_t SIZEOF_B32 = static_cast<uint32_t>(sizeof(uint32_t));

constexpr AscendC::Reg::CastTrait castTraitB162B32Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitB322B16Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr CastTrait castTraitB4ToB16 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};
constexpr CastTrait castTraitE6M2ToBF16 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};
constexpr CastTrait castTraitB8ToB16 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};
constexpr CastTrait castTraitI16ToF16 = {
    RegLayout::UNKNOWN,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};
constexpr CastTrait castTraitF16ToBF16 = {
    RegLayout::UNKNOWN,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline int32_t RoundUp(int32_t num)
{
    int32_t elemNum = Ops::Base::GetUbBlockSize() / sizeof(T);
    return Ops::Base::CeilAlign(num, elemNum);
}

template <typename T>
__aicore__ inline void LoadInputData(RegTensor<float>& dst, __ubuf__ T* src, MaskReg pregLoop, uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dst, src + srcOffset);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmp, src + srcOffset);
        Cast<float, T, castTraitB162B32Even>(dst, tmp, pregLoop);
    }
}

template <typename T>
__aicore__ inline void LoadInputDataUnalign(RegTensor<float>& dst, __ubuf__ T*& src, UnalignRegForLoad& uSrc,
                                            MaskReg pregLoop, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadUnAlign(dst, uSrc, src, postUpdateStride);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        RegTensor<T> tmpUnPack;
        LoadUnAlign(tmp, uSrc, src, postUpdateStride);
        UnPack((RegTensor<uint32_t>&)tmpUnPack, (RegTensor<uint16_t>&)tmp);
        Cast<float, T, castTraitB162B32Even>(dst, tmpUnPack, pregLoop);
    }
}

template <typename T>
__aicore__ inline void LoadInputDataWithBrc(RegTensor<float>& dst, __ubuf__ T* src, MaskReg pregLoop,
                                            uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(dst, src + srcOffset);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B16>(tmp, src + srcOffset);
        Cast<float, T, castTraitB162B32Even>(dst, tmp, pregLoop);
    }
}

template <typename T>
__aicore__ inline void StoreOuputDataUnalign(RegTensor<float>& src, __ubuf__ T*& dst, UnalignRegForStore& uDst,
                                             MaskReg pregLoop, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreUnAlign(dst, src, uDst, postUpdateStride);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        RegTensor<T> tmpPack;
        Cast<T, float, castTraitB322B16Even>(tmp, src, pregLoop);
        Pack((RegTensor<uint16_t>&)tmpPack, (RegTensor<uint32_t>&)tmp);
        StoreUnAlign(dst, tmpPack, uDst, postUpdateStride);
    }
}

template <typename T, bool hasX2>
__aicore__ inline void VFProcessX1AndX2(const LocalTensor<float>& yLocal, const LocalTensor<T>& x1Local,
                                        const LocalTensor<T>& x2Local, uint16_t processLen)
{
    __ubuf__ float* yLocalAddr = (__ubuf__ float*)yLocal.GetPhyAddr();
    __ubuf__ T* x1LocalAddr = (__ubuf__ T*)x1Local.GetPhyAddr();
    __ubuf__ T* x2LocalAddr = (__ubuf__ T*)x2Local.GetPhyAddr();
    uint16_t loopCount = Ops::Base::CeilDiv<uint16_t>(processLen, VL_FP32);
    __VEC_SCOPE__
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> y;
        MaskReg pregLoop;
        uint32_t sreg = processLen;
        for (uint16_t i = 0; i < loopCount; i += 1) {
            pregLoop = UpdateMask<float>(sreg);
            LoadInputData<T>(x1, x1LocalAddr, pregLoop, i * VL_FP32);
            if constexpr (hasX2) {
                LoadInputData<T>(x2, x2LocalAddr, pregLoop, i * VL_FP32);
                Add(y, x1, x2, pregLoop);
                StoreAlign(yLocalAddr + i * VL_FP32, y, pregLoop);
            } else {
                StoreAlign(yLocalAddr + i * VL_FP32, x1, pregLoop);
            }
        }
    }
}

template <typename T>
__aicore__ inline void ProcessX1AndX2(const LocalTensor<float>& yLocal, const LocalTensor<T>& x1Local,
                                      const LocalTensor<T>& x2Local, uint16_t processLen, bool hasX1, bool hasX2)
{
    if (hasX1 && hasX2) {
        VFProcessX1AndX2<T, true>(yLocal, x1Local, x2Local, processLen);
    } else if (hasX1 && !hasX2) {
        VFProcessX1AndX2<T, false>(yLocal, x1Local, x2Local, processLen);
    } else {
        AscendC::Duplicate(yLocal, static_cast<float>(0.0f), processLen);
    }
}

template <typename T, typename S, bool hasBias, bool hasScale>
__aicore__ inline void VFProcessExpandXBiasScale(const LocalTensor<float> yLocal, const LocalTensor<T>& expandedXLocal,
                                                 const LocalTensor<T>& biasLocal, S scale, uint16_t processLen)
{
    __ubuf__ float* yLocalAddr = (__ubuf__ float*)yLocal.GetPhyAddr();
    __ubuf__ float* srcLocalAddr = yLocalAddr;
    __ubuf__ T* expandedXLocalAddr = (__ubuf__ T*)expandedXLocal.GetPhyAddr();
    __ubuf__ T* biasLocalAddr = hasBias ? (__ubuf__ T*)biasLocal.GetPhyAddr() : nullptr;

    uint16_t loopCount = processLen / VL_FP32;
    uint16_t tailNum = processLen - loopCount * VL_FP32;
    uint16_t tailLoop = Ops::Base::CeilDiv<uint16_t>(tailNum, VL_FP32);
    __VEC_SCOPE__
    {
        RegTensor<float> expandedX;
        RegTensor<float> bias;
        RegTensor<float> y;
        RegTensor<float> src;
        RegTensor<float> scaleReg;
        RegTensor<S> tmp;
        MaskReg pregLoop;
        MaskReg pregMain = CreateMask<S, AscendC::Reg::MaskPattern::ALL>();
        UnalignRegForLoad uSrc;
        UnalignRegForLoad uExpandedX;
        UnalignRegForLoad uBias;
        UnalignRegForStore uDst;
        LoadUnAlignPre<float>(uSrc, srcLocalAddr);
        LoadUnAlignPre<T>(uExpandedX, expandedXLocalAddr);
        if constexpr (hasBias) {
            LoadUnAlignPre<T>(uBias, biasLocalAddr);
        }
        if constexpr (hasScale) {
            if constexpr (IsSameType<S, float>::value) {
                Duplicate(scaleReg, scale, pregMain);
            } else if constexpr (IsSameType<S, half>::value || IsSameType<S, bfloat16_t>::value) {
                Duplicate(tmp, scale, pregMain);
                Cast<float, S, castTraitB162B32Even>(scaleReg, tmp, pregMain);
            }
        }
        for (uint16_t i = 0; i < loopCount; i++) {
            LoadInputDataUnalign<T>(expandedX, expandedXLocalAddr, uExpandedX, pregMain, VL_FP32);
            LoadInputDataUnalign<float>(src, srcLocalAddr, uSrc, pregMain, VL_FP32);
            if constexpr (hasBias) {
                LoadInputDataUnalign<T>(bias, biasLocalAddr, uBias, pregMain, VL_FP32);
                Add(expandedX, expandedX, bias, pregMain);
            }
            if constexpr (hasScale) {
                Mul(expandedX, expandedX, scaleReg, pregMain);
            }
            Add(y, src, expandedX, pregMain);
            StoreOuputDataUnalign<float>(y, yLocalAddr, uDst, pregMain, VL_FP32);
        }

        uint32_t sreg = tailNum;
        for (uint16_t i = 0; i < tailLoop; i++) {
            pregLoop = UpdateMask<float>(sreg);
            LoadInputDataUnalign<T>(expandedX, expandedXLocalAddr, uExpandedX, pregLoop, tailNum);
            LoadInputDataUnalign<float>(src, srcLocalAddr, uSrc, pregLoop, tailNum);
            if constexpr (hasBias) {
                LoadInputDataUnalign<T>(bias, biasLocalAddr, uBias, pregLoop, tailNum);
                Add(expandedX, expandedX, bias, pregLoop);
            }
            if constexpr (hasScale) {
                Mul(expandedX, expandedX, scaleReg, pregLoop);
            }
            Add(y, src, expandedX, pregLoop);
            StoreOuputDataUnalign<float>(y, yLocalAddr, uDst, pregLoop, tailNum);
        }
        StoreUnAlignPost(yLocalAddr, uDst, 0);
    }
}

template <typename T, typename S>
__aicore__ inline void ProcessExpandXBiasScale(const LocalTensor<float> yLocal, const LocalTensor<T>& expandedXLocal,
                                               const LocalTensor<T>& biasLocal, S scale, uint16_t processLen,
                                               bool hasBias, bool hasScale)
{
    if (hasBias && hasScale) {
        VFProcessExpandXBiasScale<T, S, true, true>(yLocal, expandedXLocal, biasLocal, scale, processLen);
    } else if (hasBias && !hasScale) {
        VFProcessExpandXBiasScale<T, S, true, false>(yLocal, expandedXLocal, biasLocal, scale, processLen);
    } else if (!hasBias && hasScale) {
        VFProcessExpandXBiasScale<T, S, false, true>(yLocal, expandedXLocal, biasLocal, scale, processLen);
    } else {
        VFProcessExpandXBiasScale<T, S, false, false>(yLocal, expandedXLocal, biasLocal, scale, processLen);
    }
}

template <typename T, typename S, bool hasBias, bool hasScale>
__aicore__ inline void VFProcessExpandXBiasScaleOptimized(const LocalTensor<float>& yLocal,
                                                          const LocalTensor<T>& expandedXLocal,
                                                          const LocalTensor<T>& biasLocal,
                                                          const LocalTensor<S>& scalesLocal, uint16_t validK,
                                                          uint16_t processLen)
{
    __ubuf__ float* yOriginAddr = (__ubuf__ float*)yLocal.GetPhyAddr();
    __ubuf__ float* yLocalAddr = yOriginAddr;
    __ubuf__ float* srcLocalAddr = yOriginAddr;
    __ubuf__ T* expandedXLocalAddr = (__ubuf__ T*)expandedXLocal.GetPhyAddr();
    __ubuf__ T* biasLocalAddr = hasBias ? (__ubuf__ T*)biasLocal.GetPhyAddr() : nullptr;
    __ubuf__ S* scalesLocalAddr = hasScale ? (__ubuf__ S*)scalesLocal.GetPhyAddr() : nullptr;

    uint16_t loopCount = processLen / VL_FP32;
    uint16_t tailNum = processLen - loopCount * VL_FP32;
    uint16_t tailLoop = Ops::Base::CeilDiv<uint16_t>(tailNum, VL_FP32);
    uint16_t processLenAlign = RoundUp<T>(processLen);
    __VEC_SCOPE__
    {
        RegTensor<float> expandedX;
        RegTensor<float> bias;
        RegTensor<float> y;
        RegTensor<float> src;
        RegTensor<float> scaleReg;
        RegTensor<T> tmp;
        MaskReg pregLoop;
        MaskReg pregMain = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
        UnalignRegForLoad uSrc;
        UnalignRegForLoad uExpandedX;
        UnalignRegForLoad uBias;
        UnalignRegForStore uDst;

        for (uint16_t k = 0; k < validK; k++) {
            srcLocalAddr = yOriginAddr;
            yLocalAddr = yOriginAddr;
            LoadUnAlignPre<float>(uSrc, srcLocalAddr);
            if constexpr (hasScale) {
                LoadInputDataWithBrc<S>(scaleReg, scalesLocalAddr, pregMain, k);
            }
            for (uint16_t i = 0; i < loopCount; i++) {
                LoadInputDataUnalign<float>(src, srcLocalAddr, uSrc, pregMain, VL_FP32);
                LoadInputData<T>(expandedX, expandedXLocalAddr, pregMain, k * processLenAlign + i * VL_FP32);
                if constexpr (hasBias) {
                    LoadInputData<T>(bias, biasLocalAddr, pregMain, k * processLenAlign + i * VL_FP32);
                    Add(expandedX, expandedX, bias, pregMain);
                }
                if constexpr (hasScale) {
                    Mul(expandedX, expandedX, scaleReg, pregMain);
                }
                Add(y, src, expandedX, pregMain);
                StoreOuputDataUnalign<float>(y, yLocalAddr, uDst, pregMain, VL_FP32);
            }
            uint32_t sreg = tailNum;
            for (uint16_t i = 0; i < tailLoop; i++) {
                pregLoop = UpdateMask<float>(sreg);
                LoadInputDataUnalign<float>(src, srcLocalAddr, uSrc, pregLoop, tailNum);
                LoadInputData<T>(expandedX, expandedXLocalAddr, pregLoop, k * processLenAlign + loopCount * VL_FP32);
                if constexpr (hasBias) {
                    LoadInputData<T>(bias, biasLocalAddr, pregMain, k * processLenAlign + loopCount * VL_FP32);
                    Add(expandedX, expandedX, bias, pregLoop);
                }
                if constexpr (hasScale) {
                    Mul(expandedX, expandedX, scaleReg, pregLoop);
                }
                Add(y, src, expandedX, pregLoop);
                StoreOuputDataUnalign<float>(y, yLocalAddr, uDst, pregLoop, tailNum);
            }
            StoreUnAlignPost(yLocalAddr, uDst, 0);
            LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        }
    }
}

template <typename T, typename S>
__aicore__ inline void ProcessExpandXBiasScaleOptimized(const LocalTensor<float>& yLocal,
                                                        const LocalTensor<T>& expandedXLocal,
                                                        const LocalTensor<T>& biasLocal,
                                                        const LocalTensor<S>& scalesLocal, uint16_t validK,
                                                        uint16_t processLen, bool hasBias, bool hasScale)
{
    if (hasBias && hasScale) {
        VFProcessExpandXBiasScaleOptimized<T, S, true, true>(yLocal, expandedXLocal, biasLocal, scalesLocal, validK,
                                                             processLen);
    } else if (hasBias && !hasScale) {
        VFProcessExpandXBiasScaleOptimized<T, S, true, false>(yLocal, expandedXLocal, biasLocal, scalesLocal, validK,
                                                              processLen);
    } else if (!hasBias && hasScale) {
        VFProcessExpandXBiasScaleOptimized<T, S, false, true>(yLocal, expandedXLocal, biasLocal, scalesLocal, validK,
                                                              processLen);
    } else {
        VFProcessExpandXBiasScaleOptimized<T, S, false, false>(yLocal, expandedXLocal, biasLocal, scalesLocal, validK,
                                                               processLen);
    }
}

template <typename T>
__aicore__ inline void CopyIn(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor, const uint16_t nBurst,
                              const uint32_t copyLen)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(inputTensor, inputGm, dataCoptExtParams, dataCopyPadExtParams);
}

template <typename T>
__aicore__ inline void CopyOut(const LocalTensor<T>& outputTensor, const GlobalTensor<T>& outputGm,
                               const uint16_t nBurst, const uint32_t copyLen)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = nBurst;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(outputGm, outputTensor, dataCopyParams);
}

// 以下 hif4（hifloat4）反量化相关实现依赖 fp8_e6m2_t/fp4x2_e1m2_t，仅 960（9201/9202）工具链支持，
// 且本文件被所有 kernel（含非 hif4 的 950 浮点 kernel）包含，故这里按架构守卫只编译 hif4 相关实现。
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))

// 计算一行的y+=x1+x2
template <bool HAS_X2>
__simd_vf__ void VFComputeYWithX1AndX2BF16(__ubuf__ bfloat16_t* yAddr, __ubuf__ bfloat16_t* x1Addr,
                                           __ubuf__ bfloat16_t* x2Addr, uint32_t elemNum, uint32_t loopNum)
{
    using namespace AscendC::Reg;

    RegTensor<bfloat16_t> x1, x2;
    MaskReg loopMask;
    uint32_t sregVal = elemNum;
    for (uint32_t i = 0; i < loopNum; ++i) {
        loopMask = UpdateMask<bfloat16_t>(sregVal);
        // 拷入x1
        LoadAlign(x1, x1Addr + i * VL_B16);
        if constexpr (HAS_X2) {
            // 拷入x2
            LoadAlign(x2, x2Addr + i * VL_B16);
            // 加到x1上
            Add(x1, x1, x2, loopMask);
        }
        StoreAlign(yAddr + i * VL_B16, x1, loopMask);
    }
}

/**
 * 把4字节src的低2字节，复制拷贝到2个2字节的dst。
 * 要求src的高2字节已清0。
 */
__simd_callee__ void RegCastRepU32ToU16(RegTensor<uint16_t>& dstReg, RegTensor<uint32_t>& srcReg)
{
    using namespace AscendC::Reg;
    static constexpr int16_t LOW_B16_BITS = static_cast<int16_t>(16);

    MaskReg b16AllMask = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg b32AllMask = CreateMask<uint32_t, MaskPattern::ALL>();

    RegTensor<uint32_t> srcHighPosReg;
    ShiftLefts(srcHighPosReg, srcReg, LOW_B16_BITS, b32AllMask); // 把B32的低2字节移动到高2字节，低2字节为0
    Add(dstReg, (RegTensor<uint16_t>&)srcReg, (RegTensor<uint16_t>&)srcHighPosReg, b16AllMask);
}

/*
 * 从hif4的scale中提取出Ea、Eb、Ec
 * 输入uint32_t类型的inReg，提取前1个或2个scales（目标类型BF16的每一个yReg对应2个scales）
 * 输出与yReg元素对齐的eaReg、ebReg、ecReg
 */
template <bool COMPUTE_SINGLE_SCALE = false>
__simd_callee__ void RegExtractHif4ScalesForB16(RegTensor<uint32_t>& inReg, RegTensor<bfloat16_t>& eaRegOut,
                                                RegTensor<uint16_t>& ebRegOut, RegTensor<uint16_t>& ecRegOut,
                                                RegTensor<int16_t>& rep4IndexB16, RegTensor<int16_t>& rep8IndexB16,
                                                RegTensor<uint32_t>& u32LowestB8Reg,
                                                RegTensor<uint32_t>& u32LowestB16Reg,
                                                RegTensor<uint16_t>& u16LowestB1Reg, MaskReg& b16HalfTailMask)
{
    using namespace AscendC::Reg;

    constexpr int16_t EB_SHIFT_NUM = static_cast<int16_t>(8);
    constexpr int16_t EC_SHIFT_NUM = static_cast<int16_t>(16);

    MaskReg b16AllMask = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg b32AllMask = CreateMask<uint32_t, MaskPattern::ALL>();

    // 从inReg提取scaleReg
    RegTensor<uint32_t> scaleReg;
    if constexpr (COMPUTE_SINGLE_SCALE) {
        MaskReg b32HalfMask = CreateMask<uint32_t, MaskPattern::H>();
        Duplicate(scaleReg, inReg, b32HalfMask);
    } else {
        RegTensor<int32_t> scaleIndexB32;
        Duplicate(scaleIndexB32, static_cast<int32_t>(1), b16HalfTailMask); // 0...0,1...1
        Gather(scaleReg, inReg, (RegTensor<uint32_t>&)scaleIndexB32);       // inReg[0],...,inReg[1],...
    }

    // 提取Ea=scaleB32[0~7]：Ea 是 scale 的低 8 位，按 E6M2 解码后得到的值是乘数
    RegTensor<uint32_t> eaU32Reg;
    RegTensor<uint16_t> eaU16Reg;
    And(eaU32Reg, scaleReg, u32LowestB8Reg, b32AllMask); // Ea=Scale&0xFF
    RegCastRepU32ToU16(eaU16Reg, eaU32Reg);
    Cast<bfloat16_t, fp8_e6m2_t, castTraitE6M2ToBF16>(eaRegOut, (RegTensor<fp8_e6m2_t>&)eaU16Reg,
                                                      b16AllMask); // 取eaU32的低8位直接Cast成bf16

    // 提取Eb=scaleB32[8~15]，其中每8个元素用一个相同的值
    RegTensor<uint32_t> ebU32Reg;
    ShiftRights(ebU32Reg, scaleReg, EB_SHIFT_NUM, b32AllMask); // Eb=Scale>>8
    And(ebU32Reg, ebU32Reg, u32LowestB8Reg, b32AllMask);       // Eb=(Scale>>8)&0xFF
    RegCastRepU32ToU16(ebRegOut, ebU32Reg);
    ShiftRight(ebRegOut, ebRegOut, rep8IndexB16, b16AllMask); // Eb>>i, i=0->7,0->7
    And(ebRegOut, ebRegOut, u16LowestB1Reg, b16AllMask);      // Ebi = (Eb>>i)&0b1

    // 提取Ec=scaleB32[16~31]，其中每4个元素用一个相同的值
    RegTensor<uint32_t> ecU32Reg;
    ShiftRights(ecU32Reg, scaleReg, EC_SHIFT_NUM, b32AllMask); // Ec=Scale>>16
    And(ecU32Reg, ecU32Reg, u32LowestB16Reg, b32AllMask);      // Ec=(Scale>>16)&&0xFFFF
    RegCastRepU32ToU16(ecRegOut, ecU32Reg);
    ShiftRight(ecRegOut, ecRegOut, rep4IndexB16, b16AllMask); // Ec>>i, i=0->15,0->15
    And(ecRegOut, ecRegOut, u16LowestB1Reg, b16AllMask);      // Eci = (Ec>>i)&0b1
}

template <bool HAS_BIAS>
__simd_callee__ void RegDequantizeWithBias(__ubuf__ fp4x2_e1m2_t* xAddr, __ubuf__ bfloat16_t* biasAddr, MaskReg& mask,
                                           RegTensor<bfloat16_t>& eaReg, RegTensor<uint16_t>& ebReg,
                                           RegTensor<uint16_t>& ecReg, RegTensor<bfloat16_t>& xBF16RegOut)
{
    using namespace AscendC::Reg;

    MaskReg b16AllMask = CreateMask<uint16_t, MaskPattern::ALL>();

    RegTensor<fp4x2_e1m2_t> xInReg;
    RegTensor<half> powF16Reg;
    RegTensor<bfloat16_t> biasInReg, powBF16Reg;
    RegTensor<uint16_t> ebcReg;
    RegTensor<int16_t> powReg;

    // 拷入x，每个fp4x2放在4字节的低位，因为1个fp4x2后面要cast成2个bf16，4字节
    LoadAlign<fp4x2_e1m2_t, LoadDist::DIST_UNPACK4_B8>(xInReg, xAddr);
    Cast<bfloat16_t, fp4x2_e1m2_t, castTraitB4ToB16>(xBF16RegOut, xInReg, b16AllMask);

    // 计算xBF16RegOut=Cast<bf16, e1m2>(x)*pow(2,Eb+Ec)*Ea，其中 Ea 为低 8 位按 E6M2 解码出的值
    Add(ebcReg, ebReg, ecReg, mask); // ebcReg=Eb+Ec
    Duplicate(powReg, static_cast<int16_t>(1));
    ShiftLeft(powReg, powReg, (RegTensor<int16_t>&)ebcReg, mask); // powReg=2^(Eb+Ec)
    // uint16居然没法直接转bf16，需要转成half中转一下（此处由于ebcReg不会超过65504因此可以中转）
    Cast<half, int16_t, castTraitI16ToF16>(powF16Reg, powReg, mask);
    Cast<bfloat16_t, half, castTraitF16ToBF16>(powBF16Reg, powF16Reg, mask);
    Mul(xBF16RegOut, xBF16RegOut, powBF16Reg, mask); // xBF16RegOut=Cast<bf16,fp4>(xInReg)*2^(Eb+Ec)
    Mul(xBF16RegOut, xBF16RegOut, eaReg, mask);      // xBF16RegOut=Cast<bf16,fp4>(xInReg)*2^(Eb+Ec)*Ea

    // 如果有bias就累加bias到xBF16RegOut
    if constexpr (HAS_BIAS) {
        LoadAlign(biasInReg, biasAddr);
        Add(xBF16RegOut, xBF16RegOut, biasInReg, mask);
    }
}

template <typename T>
__simd_callee__ void RegAccumlateDstAddrWithSrc(__ubuf__ T* dstAddr, RegTensor<T>& srcReg, MaskReg& mask)
{
    using namespace AscendC::Reg;
    RegTensor<T> dstReg;
    LoadAlign(dstReg, dstAddr);
    Add(dstReg, dstReg, srcReg, mask);
    StoreAlign(dstAddr, dstReg, mask);
}

// 计算k行的x反量化+bias累加到y。HAS_WEIGHT时每行在累加前乘以路由权重，weightBits为bfloat16_t路由权重的位模式
template <bool HAS_BIAS, bool HAS_WEIGHT = false>
__simd_vf__ void VFComputeDequantizeWithBias(__ubuf__ bfloat16_t* yAddr, __ubuf__ fp4x2_e1m2_t* xAddr,
                                             __ubuf__ uint32_t* scalesAddr, __ubuf__ bfloat16_t* biasAddr,
                                             uint16_t weightBits, uint32_t validK, uint32_t rowElemNum,
                                             uint32_t scalesRowElemNumAligned, uint32_t rowLoopNum,
                                             uint32_t tailElemNum, uint32_t tailLoopNum)
{
    using namespace AscendC::Reg;

    MaskReg b32AllMask = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg b32HalfMask = CreateMask<uint32_t, MaskPattern::H>();
    MaskReg b16AllMask = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg b16HalfMask = CreateMask<uint16_t, MaskPattern::H>();
    MaskReg b16HalfTailMask;
    Xor(b16HalfTailMask, b16AllMask, b16HalfMask, b16AllMask); // 0000...1111...

    RegTensor<int16_t> gIdxB16Reg, tmpI16Reg;
    Duplicate(tmpI16Reg, static_cast<int16_t>(VL_B16), b16HalfMask);             // 128,128,...,0,0,...,0
    Arange(gIdxB16Reg, static_cast<int16_t>(-static_cast<int16_t>(VL_B16) / 2)); //-64,-63,...,0,1,...,63
    Add(gIdxB16Reg, gIdxB16Reg, tmpI16Reg, b16AllMask);                          // 64,65,...,127,0,1,...,63
    RegTensor<uint32_t> u32OneReg;
    Duplicate(u32OneReg, static_cast<uint32_t>(1));
    UnalignRegForLoad uScales;
    RegTensor<uint32_t> scalesInReg, scaleReg0, scaleReg1;
    RegTensor<bfloat16_t> eaReg, eaReg0, eaReg1;
    RegTensor<uint16_t> ebReg, ebReg0, ebReg1, ecReg, ecReg0, ecReg1;
    RegTensor<bfloat16_t> xBF16Reg, biasInReg;
    RegTensor<uint16_t> weightBitsReg; // 路由权重（bfloat16_t位模式）广播到各lane
    // 构造Eb和Ec用的索引
    RegTensor<int16_t> rep1IndexB16, rep2IndexB16, rep4IndexB16, rep8IndexB16, tmpIndexB16;
    Arange<int16_t>(rep1IndexB16, 0);                                  // 0,1,2,...,127
    Interleave(rep2IndexB16, tmpIndexB16, rep1IndexB16, rep1IndexB16); // 0,0,1,1,...,63,63
    Interleave(rep4IndexB16, tmpIndexB16, rep2IndexB16, rep2IndexB16); // 0...0,15...15,16...16,...,31...31
    Interleave(rep8IndexB16, tmpIndexB16, rep4IndexB16, rep4IndexB16); // 0...0,...,7...7,8...8,...,15...15
    Duplicate(tmpIndexB16, static_cast<int16_t>(16), b16HalfTailMask); // 0...0,...,0...0,16...16,...,16...16
    Sub(rep4IndexB16, rep4IndexB16, tmpIndexB16, b16AllMask);          // 0...0,...,15...15,0...0,15...15
    Duplicate(tmpIndexB16, static_cast<int16_t>(8), b16HalfTailMask);  // 0...0,...,0...0,8...8,...,8...8
    Sub(rep8IndexB16, rep8IndexB16, tmpIndexB16, b16AllMask);          // 0...0,...,7...7,0...0,7...7
    // 用于提取32位宽元素的低8位、低16位
    RegTensor<uint32_t> u32LowestB8Reg, u32LowestB16Reg;
    Duplicate(u32LowestB8Reg, static_cast<uint32_t>(0xFF));
    Duplicate(u32LowestB16Reg, static_cast<uint32_t>(0xFFFF));
    // 用于提取16位宽元素的低1位
    RegTensor<uint16_t> u16LowestB1Reg;
    Duplicate(u16LowestB1Reg, static_cast<uint16_t>(0b1));

    if constexpr (HAS_WEIGHT) {
        Duplicate(weightBitsReg, weightBits, b16AllMask);
    }

    // 按expandedX的validK行遍历，算完写入y的一行
    for (uint32_t k = 0; k < validK; k++) {
        // scales要用非对齐拷入，因此需要用POST_MODE_UPDATE模式，需要调用LoadUnAlignPre，且需要单独处理尾数据tailElemNum
        __ubuf__ uint32_t* rowScalesAddr = scalesAddr + k * scalesRowElemNumAligned;
        LoadUnAlignPre<uint32_t>(uScales, rowScalesAddr);
        // 处理整块vf数据
        for (uint32_t i = 0; i < rowLoopNum; ++i) {
            // 1. 提取计算scale
            // 拷入scales，每轮Loop只使用scales[0]和scales[1]
            LoadUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(scalesInReg, uScales, rowScalesAddr,
                                                                 SCALES_ADDR_STRIDE);
            // 从scalesInReg[0:2]提取Ea、Eb、Ec
            RegExtractHif4ScalesForB16<false>(scalesInReg, eaReg, ebReg, ecReg, rep4IndexB16, rep8IndexB16,
                                              u32LowestB8Reg, u32LowestB16Reg, u16LowestB1Reg, b16HalfTailMask);
            // 2. 计算y=Cast<bf16, e1m2>(x)*pow(2,Eb+Ec)*EaB16+bias
            // 计算xBF16Reg，xAddr对于每轮k循环偏移rowElemNum/2个fp4x2，即rowElemNum个fp4
            RegDequantizeWithBias<HAS_BIAS>(xAddr + k * rowElemNum / NUM_FP4_IN_BYTE + X_ADDR_STRIDE * i,
                                            biasAddr + k * rowElemNum + VL_B16 * i, b16AllMask, eaReg, ebReg, ecReg,
                                            xBF16Reg);
            if constexpr (HAS_WEIGHT) {
                // 逐元素乘以路由权重
                Mul(xBF16Reg, xBF16Reg, (RegTensor<bfloat16_t>&)weightBitsReg, b16AllMask);
            }
            // 累加xBF16Reg到yAddr，因为涉及读取累加再写入，mask要用all，否则每轮尾部都被清0（好像清零也没关系）
            // 这里如果h不是64的整数倍的话，要适配用非对齐搬入搬出（目前是要求h为64整数倍）
            RegAccumlateDstAddrWithSrc(yAddr + VL_B16 * i, xBF16Reg, b16AllMask);
        }
        // 处理尾数据, for循环的作用是if
        MaskReg tailElemMask;
        uint32_t remainTailElemNum = tailElemNum;
        for (uint32_t i = 0; i < tailLoopNum; i++) {
            tailElemMask = UpdateMask<bfloat16_t>(remainTailElemNum);
            LoadUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(scalesInReg, uScales, rowScalesAddr,
                                                                 SCALES_ADDR_STRIDE);
            // 从scalesInReg[0]提取Ea、Eb、Ec
            RegExtractHif4ScalesForB16<true>(scalesInReg, eaReg, ebReg, ecReg, rep4IndexB16, rep8IndexB16,
                                             u32LowestB8Reg, u32LowestB16Reg, u16LowestB1Reg, b16HalfTailMask);
            // xAddr对于每轮k循环偏移rowElemNum/2个fp4x2，即rowElemNum个fp4
            RegDequantizeWithBias<HAS_BIAS>(xAddr + k * rowElemNum / NUM_FP4_IN_BYTE + X_ADDR_STRIDE * rowLoopNum,
                                            biasAddr + k * rowElemNum + VL_B16 * rowLoopNum, tailElemMask, eaReg, ebReg,
                                            ecReg, xBF16Reg);
            if constexpr (HAS_WEIGHT) {
                Mul(xBF16Reg, xBF16Reg, (RegTensor<bfloat16_t>&)weightBitsReg, tailElemMask);
            }
            RegAccumlateDstAddrWithSrc(yAddr + VL_B16 * rowLoopNum, xBF16Reg, tailElemMask);
        }
        // 下一轮读写需要等到上一轮的yAddr写完
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

// 多条路由的累加：不带路由权重时整批计算；带路由权重时逐条路由计算（权重是每条路由一个标量）。
// routeWeightBits为按有效路由压缩后的BF16路由权重位模式，仅在hasRoutingWeights为true时读取。
template <bool HAS_BIAS>
__aicore__ inline void Hif4AccumulateRoutes(__ubuf__ bfloat16_t* yAddr, __ubuf__ fp4x2_e1m2_t* xAddr,
                                            __ubuf__ uint32_t* scalesAddr, __ubuf__ bfloat16_t* biasAddr,
                                            const LocalTensor<uint16_t>& routeWeightBits, bool hasRoutingWeights,
                                            uint32_t validK, uint32_t rowElemNum, uint32_t scalesRowElemNumAligned,
                                            uint32_t rowLoopNum, uint32_t tailElemNum, uint32_t tailLoopNum)
{
    constexpr uint16_t weightOneBits = 0x3F80; // bfloat16_t的1.0
    if (!hasRoutingWeights) {
        VF_CALL<VFComputeDequantizeWithBias<HAS_BIAS, false>>(yAddr, xAddr, scalesAddr, biasAddr, weightOneBits, validK,
                                                              rowElemNum, scalesRowElemNumAligned, rowLoopNum,
                                                              tailElemNum, tailLoopNum);
        return;
    }
    for (uint32_t k = 0; k < validK; ++k) {
        VF_CALL<VFComputeDequantizeWithBias<HAS_BIAS, true>>(
            yAddr, xAddr + k * rowElemNum / NUM_FP4_IN_BYTE, scalesAddr + k * scalesRowElemNumAligned,
            biasAddr + k * rowElemNum, routeWeightBits.GetValue(k), 1, rowElemNum, scalesRowElemNumAligned, rowLoopNum,
            tailElemNum, tailLoopNum);
    }
}

// 等待 evt 方向的同步事件：先在源流水上设置事件，再在目标流水上等待。
// 用于 MTE2 把数据搬入 UB 之后、标量流水读取之前，以及标量流水读取结束之后、下一次 MTE2 覆盖缓冲区之前。
template <HardEvent event>
__aicore__ inline void SetWaitFlag(HardEvent evt)
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

// HIFLOAT4 kernel 处理每条路由时需要三个值：该路由在 expanded_x 中的物理行号、专家号（传入 bias 时使用）、
// 路由权重（传入时使用）。本类按“若干行 × 若干条路由”的窗口，把窗口内用到的数据用 DataCopyPad 一次搬入 UB，
// 循环中只从 UB 读取，不在逐条路由的循环里用 GlobalTensor::GetValue 访问 GM。
//   专家号、路由权重按逻辑位置排列，下标为 rowIndex * k + route，在窗口内连续，各搬入一次。
//   物理行号在按行排列的模式（dropPadMode 为 2、3）下同样连续；在按列排列的模式（dropPadMode 为 0、1）下，
//   下标为 rowIndex + route * row，每条路由对应连续的若干行，逐条路由搬入，每条路由在 UB 中占一个 32B 对齐的槽位。
// 每个数组的容量为 HIF4_ROUTE_META_CAP_ELEMS 个元素，一次 Load 的窗口不能超过该容量，由 GetWindowSize 保证。
class Hif4RouteMetaCache {
public:
    __aicore__ void Init(TPipe* pipe, bool hasExpertIdx, bool hasRoutingWeights, GM_ADDR expandedRowIdx,
                         GM_ADDR expertIdx, GM_ADDR routingWeights)
    {
        hasExpertIdx_ = hasExpertIdx;
        hasRoutingWeights_ = hasRoutingWeights;
        rowIdxGm_.SetGlobalBuffer((__gm__ int32_t*)expandedRowIdx);
        expertIdxGm_.SetGlobalBuffer((__gm__ int32_t*)expertIdx);
        weightGm_.SetGlobalBuffer((__gm__ uint16_t*)routingWeights);
        pipe->InitBuffer(rowIdxBuf_, static_cast<uint32_t>(HIF4_ROUTE_META_CAP_ELEMS * SIZEOF_B32));
        if (hasExpertIdx_) {
            pipe->InitBuffer(expertIdxBuf_, static_cast<uint32_t>(HIF4_ROUTE_META_CAP_ELEMS * SIZEOF_B32));
        }
        if (hasRoutingWeights_) {
            pipe->InitBuffer(weightBuf_, static_cast<uint32_t>(HIF4_ROUTE_META_CAP_ELEMS * sizeof(uint16_t)));
        }
    }

    // 计算一个窗口的大小：rows 为窗口包含的行数，routes 为窗口包含的路由数，窗口内的数据不超过缓冲区容量。
    // 先尽量装下本次的全部路由，再按容量确定行数。按列排列时每条路由占一个槽位，槽位的行数按 8 个 int32
    // （32B）向上对齐，所以行数取 8 的整数倍，保证“路由数 × 槽位行数”不超过容量。
    static __aicore__ void GetWindowSize(int64_t nRows, int64_t nRoutes, bool columnMajor, int64_t& rows,
                                         int64_t& routes)
    {
        constexpr int64_t I32_PER_SLOT = UBBLOCKSIZE / sizeof(int32_t);
        routes = nRoutes < HIF4_ROUTE_META_CAP_ELEMS ? nRoutes : HIF4_ROUTE_META_CAP_ELEMS;
        rows = CapRows(nRows, routes);
        if (columnMajor) {
            if (rows > I32_PER_SLOT) {
                rows = rows / I32_PER_SLOT * I32_PER_SLOT;
            }
            const int64_t slotRows = rows < I32_PER_SLOT ? I32_PER_SLOT : rows;
            const int64_t maxRoutes = HIF4_ROUTE_META_CAP_ELEMS / slotRows;
            if (routes > maxRoutes) {
                routes = maxRoutes;
                rows = CapRows(nRows, routes);
                if (rows > I32_PER_SLOT) {
                    rows = rows / I32_PER_SLOT * I32_PER_SLOT;
                }
            }
        }
    }

    // 搬入一个窗口的数据：行范围为 [rowStart, rowStart + nRows)，路由范围为 [routeStart, routeStart + nRoutes)。
    // rowTotal 为输出的总行数，k 为每个 token 的路由数，columnMajor 表示物理行号按列排列。
    __aicore__ void Load(int64_t rowStart, int64_t nRows, int64_t routeStart, int64_t nRoutes, int64_t rowTotal,
                         int64_t k, bool columnMajor)
    {
        if (used_) {
            // 上一个窗口的数据可能还在被标量流水读取，读取结束后才能用 MTE2 覆盖缓冲区
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        }
        nRows_ = nRows;
        nRoutes_ = nRoutes;
        columnMajor_ = columnMajor;
        slotRows_ = columnMajor ? (nRows < UBBLOCKSIZE / sizeof(int32_t) ? UBBLOCKSIZE / sizeof(int32_t) : nRows) : 0;

        // 缓冲区使用不带同步事件的 TBuf：这里的数据由标量流水读取，不经过向量流水。如果使用 TQue，释放缓冲区时
        // 库会设置“向量流水 → MTE2”事件，下一次申请缓冲区时 MTE2 要等向量流水此前的指令（即当前的计算）全部执行完
        // 才能开始搬入，下一批数据的搬入就无法与当前的计算重叠。
        rowIdx_ = rowIdxBuf_.Get<int32_t>();
        const int64_t nElems = nRows * nRoutes;
        if (!columnMajor) {
            CopyIn<int32_t>(rowIdxGm_[rowStart * k + routeStart], rowIdx_, 1, static_cast<uint32_t>(nElems));
        } else {
            for (int64_t r = 0; r < nRoutes; ++r) {
                CopyIn<int32_t>(rowIdxGm_[rowStart + (routeStart + r) * rowTotal], rowIdx_[r * slotRows_], 1,
                                static_cast<uint32_t>(nRows));
            }
        }
        if (hasExpertIdx_) {
            expertIdx_ = expertIdxBuf_.Get<int32_t>();
            CopyIn<int32_t>(expertIdxGm_[rowStart * k + routeStart], expertIdx_, 1, static_cast<uint32_t>(nElems));
        }
        if (hasRoutingWeights_) {
            weight_ = weightBuf_.Get<uint16_t>();
            CopyIn<uint16_t>(weightGm_[rowStart * k + routeStart], weight_, 1, static_cast<uint32_t>(nElems));
        }
        // 等待 MTE2 搬运完成，再由标量流水读取
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        used_ = true;
    }

    // rowOffset、routeOffset 为相对于当前窗口起始行、起始路由的偏移
    __aicore__ int64_t GetGatherRowIdx(int64_t rowOffset, int64_t routeOffset) const
    {
        const int64_t idx = columnMajor_ ? routeOffset * slotRows_ + rowOffset : rowOffset * nRoutes_ + routeOffset;
        return static_cast<int64_t>(rowIdx_.GetValue(static_cast<int32_t>(idx)));
    }

    __aicore__ int64_t GetExpertIdx(int64_t rowOffset, int64_t routeOffset) const
    {
        return static_cast<int64_t>(expertIdx_.GetValue(static_cast<int32_t>(rowOffset * nRoutes_ + routeOffset)));
    }

    // BF16 路由权重的位模式
    __aicore__ uint16_t GetRouteWeight(int64_t rowOffset, int64_t routeOffset) const
    {
        return weight_.GetValue(static_cast<int32_t>(rowOffset * nRoutes_ + routeOffset));
    }

private:
    // 容量内最多能容纳的行数
    static __aicore__ int64_t CapRows(int64_t nRows, int64_t routes)
    {
        const int64_t maxRows = HIF4_ROUTE_META_CAP_ELEMS / routes;
        return nRows < maxRows ? nRows : maxRows;
    }

    bool hasExpertIdx_{false};
    bool hasRoutingWeights_{false};
    // 是否已经搬入过数据：第二次搬入之前，需要等待上一次的标量读取结束
    bool used_{false};
    bool columnMajor_{false};

    int64_t nRows_{0};
    int64_t nRoutes_{0};
    int64_t slotRows_{0};

    GlobalTensor<int32_t> rowIdxGm_;
    GlobalTensor<int32_t> expertIdxGm_;
    GlobalTensor<uint16_t> weightGm_;

    TBuf<TPosition::VECIN> rowIdxBuf_;
    TBuf<TPosition::VECIN> expertIdxBuf_;
    TBuf<TPosition::VECIN> weightBuf_;
    LocalTensor<int32_t> rowIdx_;
    LocalTensor<int32_t> expertIdx_;
    LocalTensor<uint16_t> weight_;
};
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#define MOE_FINALIZE_ROUTING_HAS_MXFP4
constexpr uint32_t MX4_SCALE_GROUP_SIZE = 32;
constexpr int16_t MX_SCALE_GROUP_SHIFT = 5;
constexpr uint32_t MX4_QUEUE_DEPTH = 1;
constexpr uint8_t E8M0_NAN_CODE = 255;
constexpr uint32_t E8M0_MIN_SCALE_FP32_BITS = 0x00400000U;
constexpr uint32_t FP32_QUIET_NAN_BITS = 0x7fc00000U;
constexpr uint32_t FP32_EXPONENT_SHIFT = 23;

// Broadcast one E8M0 byte per 32 lanes and construct FP32 scale bits in registers.
__simd_callee__ inline void ApplyMxScale(RegTensor<float>& result, RegTensor<uint8_t>& scales,
                                         RegTensor<uint32_t>& scaleIndex, MaskReg mask)
{
    RegTensor<uint32_t> exponent, bits, minScale, nanScale, byteMask;
    MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg isZero, isNan;
    Duplicate(byteMask, static_cast<uint32_t>(0xff));
    Duplicate(minScale, E8M0_MIN_SCALE_FP32_BITS);
    Duplicate(nanScale, FP32_QUIET_NAN_BITS);
    Gather((RegTensor<uint8_t>&)exponent, scales, (RegTensor<uint8_t>&)scaleIndex);
    And(exponent, exponent, byteMask, all);
    Compares<uint32_t, CMPMODE::EQ>(isZero, exponent, 0U, all);
    Compares<uint32_t, CMPMODE::EQ>(isNan, exponent, static_cast<uint32_t>(E8M0_NAN_CODE), all);
    ShiftLefts(bits, exponent, static_cast<int16_t>(FP32_EXPONENT_SHIFT), all);
    Select(bits, minScale, bits, isZero);
    Select(bits, nanScale, bits, isNan);
    Mul(result, result, (RegTensor<float>&)bits, mask);
}

// Common MXFP4 data access, E2M1/E8M0 decoding and FP32 arithmetic.
// Loading strategies and processing loops belong to the four existing kernel templates.
template <int MODE>
class MoeFinalizeRoutingV2Mx4Base {
protected:
    using TYPE = bfloat16_t;
    __aicore__ inline void InitMx4Inputs(GM_ADDR expandedX, GM_ADDR indices, GM_ADDR x1, GM_ADDR x2, GM_ADDR bias,
                                         GM_ADDR scales, GM_ADDR routingWeights, GM_ADDR experts, GM_ADDR output,
                                         const MoeFinalizeRoutingV2RegbaseTilingData* data, TPipe* pipe)
    {
        d_ = data;
        pipe_ = pipe;
        hasX1_ = x1 != nullptr;
        hasX2_ = x2 != nullptr;
        hasExpertIdx_ = experts != nullptr;
        hasBias_ = bias != nullptr && hasExpertIdx_;
        x_.SetGlobalBuffer((__gm__ uint8_t*)expandedX);
        scales_.SetGlobalBuffer((__gm__ uint8_t*)scales);
        hasRoutingWeights_ = routingWeights != nullptr;
        routingWeights_.SetGlobalBuffer((__gm__ float*)routingWeights);
        indices_.SetGlobalBuffer((__gm__ int32_t*)indices);
        experts_.SetGlobalBuffer((__gm__ int32_t*)experts);
        x1_.SetGlobalBuffer((__gm__ TYPE*)x1);
        x2_.SetGlobalBuffer((__gm__ TYPE*)x2);
        bias_.SetGlobalBuffer((__gm__ TYPE*)bias);
        output_.SetGlobalBuffer((__gm__ TYPE*)output);
        packedStride_ = Align(d_->hFactor / NUM_FP4_IN_BYTE);
        scaleStride_ = Align(Ops::Base::CeilDiv(d_->hFactor, static_cast<int64_t>(MX4_SCALE_GROUP_SIZE)));
        auxStride_ = Align(d_->hFactor * sizeof(TYPE)) / sizeof(TYPE);
        pipe_->InitBuffer(auxQue_, MX4_QUEUE_DEPTH, auxStride_ * sizeof(TYPE));
        pipe_->InitBuffer(outQue_, MX4_QUEUE_DEPTH, auxStride_ * sizeof(TYPE));
        pipe_->InitBuffer(accBuf_, Align(d_->hFactor * sizeof(float)));
        pipe_->InitBuffer(valueBuf_, Align(d_->hFactor * sizeof(float)));
    }
    __aicore__ inline int64_t Align(int64_t bytes)
    {
        return Ops::Base::CeilAlign(bytes, static_cast<int64_t>(UBBLOCKSIZE));
    }
    __aicore__ inline int64_t Min(int64_t a, int64_t b)
    {
        return a < b ? a : b;
    }
    __aicore__ inline void CopyBytes(LocalTensor<uint8_t> dst, GlobalTensor<uint8_t> src, uint32_t bytes)
    {
        DataCopyPad(dst, src, DataCopyExtParams{1, bytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
    }
    __aicore__ inline void Convert(LocalTensor<float> dst, LocalTensor<TYPE> src, uint32_t length)
    {
        __ubuf__ TYPE* srcPtr = (__ubuf__ TYPE*)src.GetPhyAddr();
        __ubuf__ float* dstPtr = (__ubuf__ float*)dst.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> value;
            MaskReg mask;
            UnalignRegForLoad state;
            LoadUnAlignPre<TYPE>(state, srcPtr);
            uint32_t remaining = length;
            const uint16_t loops = static_cast<uint16_t>((length + VL_FP32 - 1) / VL_FP32);
            for (uint16_t i = 0; i < loops; ++i) {
                mask = UpdateMask<float>(remaining);
                LoadInputDataUnalign<TYPE>(value, srcPtr, state, mask, VL_FP32);
                StoreAlign(dstPtr + i * VL_FP32, value, mask);
            }
        }
    }
    __aicore__ inline LocalTensor<TYPE> LoadAux(GlobalTensor<TYPE> source, int64_t offset, uint32_t length)
    {
        auto local = auxQue_.AllocTensor<TYPE>();
        CopyIn(source[offset], local, 1, length);
        auxQue_.EnQue(local);
        return auxQue_.DeQue<TYPE>();
    }
    __aicore__ inline void ConvertAux(LocalTensor<float> values, GlobalTensor<TYPE> source, int64_t offset,
                                      uint32_t length)
    {
        auto local = LoadAux(source, offset, length);
        Convert(values, local, length);
        PipeBarrier<PIPE_V>();
        auxQue_.FreeTensor(local);
    }
    __aicore__ inline void AddAux(GlobalTensor<TYPE> source, int64_t offset, uint32_t length, LocalTensor<float> acc,
                                  LocalTensor<float> values)
    {
        ConvertAux(values, source, offset, length);
        Add(acc, acc, values, length);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline bool ResolveRoute(int64_t row, int64_t k, int64_t& r, int64_t& expert)
    {
        const int64_t index = MODE == DROPLESS_COLUMN || MODE == DROP_PAD_COLUMN ? row + k * d_->row : row * d_->k + k;
        r = indices_.GetValue(index);
        if (r < 0 || r >= d_->activeNum) {
            return false;
        }
        expert = hasExpertIdx_ ? experts_.GetValue(row * d_->k + k) : 0;
        return !hasBias_ || (expert >= 0 && expert < d_->mx4BiasRows);
    }
    __aicore__ inline float RoutingWeight(int64_t row, int64_t k)
    {
        return hasRoutingWeights_ ? routingWeights_.GetValue(row * d_->k + k) : 1.0f;
    }
    __aicore__ inline void AddRoute(LocalTensor<float> acc, LocalTensor<float> values, uint32_t length, float weight)
    {
        if (hasRoutingWeights_) {
            Muls(values, values, weight, length);
            PipeBarrier<PIPE_V>();
        }
        Add(acc, acc, values, length);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline uint32_t LoadMx4Batch(int64_t row, int64_t h, uint32_t length, int64_t k0, int64_t end)
    {
        packedLocal_ = packedQue_.AllocTensor<uint8_t>();
        scaleLocal_ = scaleQue_.AllocTensor<uint8_t>();
        if (hasBias_) {
            biasLocal_ = biasQue_.AllocTensor<TYPE>();
        }
        uint32_t regular = 0;
        for (int64_t k = k0; k < end; ++k) {
            int64_t r, expert;
            if (!ResolveRoute(row, k, r, expert)) {
                continue;
            }
            CopyBytes(packedLocal_[regular * packedStride_], x_[r * (d_->h / NUM_FP4_IN_BYTE) + h / NUM_FP4_IN_BYTE],
                      length / NUM_FP4_IN_BYTE);
            CopyBytes(scaleLocal_[regular * scaleStride_], scales_[r * d_->mx4ScaleRowBytes + h / MX4_SCALE_GROUP_SIZE],
                      Ops::Base::CeilDiv(length, MX4_SCALE_GROUP_SIZE));
            if (hasBias_) {
                CopyIn(bias_[expert * d_->h + h], biasLocal_[regular * auxStride_], 1, length);
            }
            ++regular;
        }
        packedQue_.EnQue(packedLocal_);
        scaleQue_.EnQue(scaleLocal_);
        packedLocal_ = packedQue_.DeQue<uint8_t>();
        scaleLocal_ = scaleQue_.DeQue<uint8_t>();
        if (hasBias_) {
            biasQue_.EnQue(biasLocal_);
            biasLocal_ = biasQue_.DeQue<TYPE>();
        }
        return regular;
    }
    __aicore__ inline void ComputeMx4BatchTile(int64_t row, int64_t h, uint32_t length)
    {
        BeginMx4Tile(row, h, length);
        auto acc = accBuf_.Get<float>();
        auto values = valueBuf_.Get<float>();
        for (int64_t k0 = 0; k0 < d_->k; k0 += d_->kFactor) {
            const int64_t end = Min(k0 + d_->kFactor, d_->k);
            uint32_t regular = LoadMx4Batch(row, h, length, k0, end);
            if (hasRoutingWeights_) {
                // Recover the original K index of each buffered route to look up its weight.
                regular = 0;
                for (int64_t k = k0; k < end; ++k) {
                    int64_t r, expert;
                    if (ResolveRoute(row, k, r, expert)) {
                        AccumulateBuffered(acc, values, regular++, length, RoutingWeight(row, k));
                    }
                }
            } else {
                for (uint32_t slot = 0; slot < regular; ++slot) {
                    AccumulateBuffered(acc, values, slot, length, 1.0f);
                }
            }
            packedQue_.FreeTensor(packedLocal_);
            scaleQue_.FreeTensor(scaleLocal_);
            if (hasBias_) {
                biasQue_.FreeTensor(biasLocal_);
            }
        }
        StoreMx4Tile(row, h, length);
    }
    __aicore__ inline void AccumulateBuffered(LocalTensor<float> acc, LocalTensor<float> values, uint32_t slot,
                                              uint32_t length, float weight)
    {
        Accumulate(acc, values, packedLocal_[slot * packedStride_], scaleLocal_[slot * scaleStride_],
                   hasBias_ ? biasLocal_[slot * auxStride_] : LocalTensor<TYPE>(), length, weight);
    }
    // Each FP32 lane consumes one logical E2M1 and shares its E8M0 with 31 neighbours.
    // Resident rows are tightly packed, so both input addresses may be unaligned.
    __aicore__ inline void Decode(LocalTensor<float> values, LocalTensor<uint8_t> packed, LocalTensor<uint8_t> scale,
                                  uint32_t length)
    {
        auto xPtr = (__ubuf__ uint8_t*)packed.GetPhyAddr();
        auto scalePtr = (__ubuf__ uint8_t*)scale.GetPhyAddr();
        auto dst = (__ubuf__ float*)values.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<uint32_t> lanes, scaleIndex;
            RegTensor<uint8_t> raw, codes, scales;
            RegTensor<bfloat16_t> decoded, widened;
            RegTensor<float> result;
            MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
            MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
            Arange((RegTensor<int32_t>&)lanes, 0);
            ShiftRights(scaleIndex, lanes, MX_SCALE_GROUP_SHIFT, all);
            UnalignRegForLoad xState, scaleState;
            LoadUnAlignPre<uint8_t>(xState, xPtr);
            LoadUnAlignPre<uint8_t>(scaleState, scalePtr);
            uint32_t remaining = length;
            const uint16_t loops = (length + VL_FP32 - 1) / VL_FP32;
            for (uint16_t i = 0; i < loops; ++i) {
                MaskReg mask = UpdateMask<float>(remaining);
                LoadUnAlign(raw, xState, xPtr, VL_FP32 / NUM_FP4_IN_BYTE);
                LoadUnAlign(scales, scaleState, scalePtr, VL_FP32 / MX4_SCALE_GROUP_SIZE);
                // The native cast takes one packed pair in the low byte of each word.
                Gather(codes, raw, (RegTensor<uint8_t>&)lanes);
                Cast<bfloat16_t, fp4x2_e2m1_t, castTraitB4ToB16>(decoded, (RegTensor<fp4x2_e2m1_t>&)codes, all16);
                UnPack((RegTensor<uint32_t>&)widened, (RegTensor<uint16_t>&)decoded);
                Cast<float, bfloat16_t, castTraitB162B32Even>(result, widened, mask);

                ApplyMxScale(result, scales, scaleIndex, mask);
                StoreAlign(dst + i * VL_FP32, result, mask);
            }
        }
    }
    __aicore__ inline void Accumulate(LocalTensor<float> acc, LocalTensor<float> values, LocalTensor<uint8_t> packed,
                                      LocalTensor<uint8_t> scale, LocalTensor<TYPE> bias, uint32_t length, float weight)
    {
        Decode(values, packed, scale, length);
        PipeBarrier<PIPE_V>();
        if (hasBias_) {
            // Keep the accumulator intact: add bias to decoded values in a dedicated VF.
            ApplyAux(values, bias, length);
        }
        AddRoute(acc, values, length, weight);
    }
    __aicore__ inline void ApplyAux(LocalTensor<float> values, LocalTensor<TYPE> bias, uint32_t length)
    {
        __ubuf__ TYPE* src = (__ubuf__ TYPE*)bias.GetPhyAddr();
        __ubuf__ float* dst = (__ubuf__ float*)values.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> b, x;
            MaskReg mask;
            UnalignRegForLoad state;
            LoadUnAlignPre<TYPE>(state, src);
            uint32_t remaining = length;
            const uint16_t loops = static_cast<uint16_t>((length + VL_FP32 - 1) / VL_FP32);
            for (uint16_t i = 0; i < loops; ++i) {
                mask = UpdateMask<float>(remaining);
                LoadInputDataUnalign<TYPE>(b, src, state, mask, VL_FP32);
                LoadAlign(x, dst + i * VL_FP32);
                Add(x, x, b, mask);
                StoreAlign(dst + i * VL_FP32, x, mask);
            }
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void BeginMx4Tile(int64_t row, int64_t h, uint32_t length)
    {
        auto acc = accBuf_.Get<float>();
        auto values = valueBuf_.Get<float>();
        Duplicate(acc, 0.0f, length);
        PipeBarrier<PIPE_V>();
        if (hasX1_) {
            AddAux(x1_, row * d_->h + h, length, acc, values);
        }
        if (hasX2_) {
            AddAux(x2_, row * d_->h + h, length, acc, values);
        }
    }
    __aicore__ inline void StoreMx4Tile(int64_t row, int64_t h, uint32_t length)
    {
        auto acc = accBuf_.Get<float>();
        auto result = outQue_.AllocTensor<TYPE>();
        Cast(result, acc, RoundMode::CAST_RINT, length);
        outQue_.EnQue(result);
        result = outQue_.DeQue<TYPE>();
        CopyOut(result, output_[row * d_->h + h], 1, length);
        outQue_.FreeTensor(result);
    }

    const MoeFinalizeRoutingV2RegbaseTilingData* d_;
    TPipe* pipe_;
    bool hasX1_, hasX2_, hasExpertIdx_, hasBias_, hasRoutingWeights_;
    int64_t packedStride_, scaleStride_, auxStride_;
    GlobalTensor<uint8_t> x_, scales_;
    GlobalTensor<float> routingWeights_;
    GlobalTensor<int32_t> indices_, experts_;
    GlobalTensor<TYPE> x1_, x2_, bias_, output_;
    TQue<QuePosition::VECIN, MX4_QUEUE_DEPTH> packedQue_, scaleQue_, biasQue_, auxQue_;
    TQue<QuePosition::VECOUT, MX4_QUEUE_DEPTH> outQue_;
    TBuf<TPosition::VECCALC> accBuf_, valueBuf_;
    LocalTensor<uint8_t> packedLocal_, scaleLocal_;
    LocalTensor<TYPE> biasLocal_;
};
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#define MOE_FINALIZE_ROUTING_HAS_MXFP8
constexpr uint32_t MX8_SCALE_BLOCK_SIZE = 32u;
constexpr uint32_t MX8_SCALE_ALIGN = 2u;
// UB 一个 32B block 容纳的 fp32 元素数（=8）。scaleF32/scaleIndex 的 UB 长度按此对齐，
// 与 Host 侧 tiling 的 MX8_SCALE_INDEX_ALIGN 对应，预算与布局核对时取同一来源。
constexpr uint32_t MX8_UB_F32_PER_BLOCK = UBBLOCKSIZE / sizeof(float);

// 每行E8M0 scale个数：M = CeilAlign(CeilDiv(H, 32), 2)。整行步长按 int64 计算，
// 避免 H≥2^32 时先窄化为 uint32 归零（G.EXP.21）；仅受 UB 上界约束的 tile 长度在使用点转 uint32。
__aicore__ inline int64_t Mx8ScaleStride(int64_t h)
{
    return Ops::Base::CeilAlign((h + MX8_SCALE_BLOCK_SIZE - 1) / MX8_SCALE_BLOCK_SIZE,
                                static_cast<int64_t>(MX8_SCALE_ALIGN));
}

// 每行E8M0 scale在UB中的对齐长度（32B对齐）；结果由 UB 预算约束，使用点按需转 uint32。
__aicore__ inline int64_t Mx8ScaleRowAligned(int64_t h)
{
    return Ops::Base::CeilAlign(Mx8ScaleStride(h), static_cast<int64_t>(UBBLOCKSIZE));
}

// E8M0字节 -> 2^(e-127)，0编码2^-127，255编码NaN。复用MXFP4段的E8M0位模式常量。
__aicore__ inline float Mx8DecodeScale(uint8_t exponent)
{
    union {
        uint32_t bits;
        float value;
    } scale;
    scale.bits = exponent == 0U ?
                     E8M0_MIN_SCALE_FP32_BITS :
                     (exponent == E8M0_NAN_CODE ? FP32_QUIET_NAN_BITS :
                                                  (static_cast<uint32_t>(exponent) << FP32_EXPONENT_SHIFT));
    return scale.value;
}

// E8M0 scale 由 MTE2 搬入后由标量pipe读取，需要显式等待 MTE2->S 完成，避免读到旧数据。
__aicore__ inline void Mx8WaitScaleCopyReady()
{
    event_t mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(mte2ToS);
    WaitFlag<HardEvent::MTE2_S>(mte2ToS);
}

// 标量decode结果写入UB后，向量读取前需要S->V同步
__aicore__ inline void Mx8ScalarToVectorSync()
{
    event_t sToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(sToV);
    WaitFlag<HardEvent::S_V>(sToV);
}

// 向量pipe读完scaleF32后，下一行标量decode写scaleF32前需要V->S同步，避免覆盖首几个scale元素
__aicore__ inline void Mx8VectorToScalarSync()
{
    event_t vToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(vToS);
    WaitFlag<HardEvent::V_S>(vToS);
}

// UB scratch 布局（按 float 元素编号，供分配与取段共用，避免双处维护偏移）。
// 注意：h 传入的是 32 元素对齐后的行宽（各策略的 hAligned/hFactor），
// 保证 values/biasValues/scaleExpanded/scaleIndex 各段基址均 32B 对齐；
//   [0, h)                values（反量化中间值）
//   [h, 2h)               biasValues（bias 中转）
//   [2h, 3h)              scaleExpanded（按列展开的 E8M0 系数）
//   [3h, 3h + mAligned)   scaleF32（标量解码出的 fp32 系数）
//   [3h + mAligned, +h)   scaleIndex（uint32 的 Gather 索引，ReinterpretCast 复用）
// mAligned 即 scaleF32 的元素容量，与 scaleIndex/scaleF32 的 UB 对齐值保持一致。
__aicore__ inline uint32_t Mx8ScratchBytes(uint32_t h, uint32_t scaleNumAligned)
{
    constexpr uint32_t MX8_SCRATCH_FP32_ROWS = 3; // values | biasValues | scaleExpanded
    return (MX8_SCRATCH_FP32_ROWS * h + scaleNumAligned) * static_cast<uint32_t>(sizeof(float)) +
           h * static_cast<uint32_t>(sizeof(uint32_t));
}

__aicore__ inline void Mx8GetScratchTensors(const LocalTensor<float>& scratch, uint32_t h, uint32_t scaleNumAligned,
                                            LocalTensor<float>& values, LocalTensor<float>& biasValues,
                                            LocalTensor<float>& scaleExpanded, LocalTensor<float>& scaleF32,
                                            LocalTensor<uint32_t>& scaleIndex)
{
    values = scratch;
    biasValues = values[h];
    scaleExpanded = values[2u * h];
    // 末段 scaleIndex 的起点由 scaleF32 段的末尾推导，与 Mx8ScratchBytes 的容量公式共享
    // 同一 scaleNumAligned 上界，调整布局时只需同步本函数与 Mx8ScratchBytes 两行。
    scaleF32 = values[3u * h];
    LocalTensor<float> indexAddr = values[3u * h + scaleNumAligned];
    scaleIndex = indexAddr.ReinterpretCast<uint32_t>();
}

__aicore__ inline void Mx8BuildScaleIndex(const LocalTensor<uint32_t>& scaleIndex, uint32_t elemNum)
{
    // Gather的srcOffset单位为字节，fp32元素需乘sizeof(float)
    constexpr uint32_t scaleElemBytes = static_cast<uint32_t>(sizeof(float));
    for (uint32_t i = 0; i < elemNum; ++i) {
        scaleIndex.SetValue(i, (i / MX8_SCALE_BLOCK_SIZE) * scaleElemBytes);
    }
}

// 计算一行的反量化结果并累加到y：y += dequant(x) (+ bias)
// xBytes/scalesBytes 为gather行在UB中的起始地址；其余为fp32临时buffer。
template <typename Fp8Type>
__aicore__ inline void Mx8DequantizeRow(const LocalTensor<float>& yRow, const LocalTensor<uint8_t>& xBytes,
                                        const LocalTensor<uint8_t>& scalesBytes, const LocalTensor<bfloat16_t>& biasRow,
                                        const LocalTensor<float>& values, const LocalTensor<float>& biasValues,
                                        const LocalTensor<float>& scaleExpanded, const LocalTensor<float>& scaleF32,
                                        const LocalTensor<uint32_t>& scaleIndex, uint32_t elemNum, bool hasBias,
                                        float routingWeight)
{
    // E8M0 -> fp32：标量解码到scaleF32，再一次性向量展开到H长度
    Mx8WaitScaleCopyReady();
    // 上一行向量Gather可能仍在读scaleF32，先等向量pipe结束再复用该buffer
    Mx8VectorToScalarSync();
    // H 非 32 倍数时尾块不足 32 个元素也占一个 scale，解码数量按向上取整
    uint32_t scaleNum = Ops::Base::CeilDiv(elemNum, MX8_SCALE_BLOCK_SIZE);
    for (uint32_t i = 0; i < scaleNum; ++i) {
        scaleF32.SetValue(i, Mx8DecodeScale(scalesBytes.GetValue(i)));
    }
    Mx8ScalarToVectorSync();

    LocalTensor<Fp8Type> xFp8 = xBytes.template ReinterpretCast<Fp8Type>();
    Cast<float, Fp8Type>(values, xFp8, RoundMode::CAST_NONE, elemNum);
    PipeBarrier<PIPE_V>();
    // 每32个元素共用一个E8M0 scale：按index展开到H长度后整行相乘；尾块按掩码处理
    Gather(scaleExpanded, scaleF32, scaleIndex, 0, elemNum);
    PipeBarrier<PIPE_V>();
    Mul(values, values, scaleExpanded, elemNum);
    PipeBarrier<PIPE_V>();
    if (hasBias) {
        Cast<float, bfloat16_t>(biasValues, biasRow, RoundMode::CAST_NONE, elemNum);
        PipeBarrier<PIPE_V>();
        Add(values, values, biasValues, elemNum);
        PipeBarrier<PIPE_V>();
    }
    if (routingWeight != 1.0f) {
        Muls(values, values, routingWeight, elemNum);
        PipeBarrier<PIPE_V>();
    }
    // y 行在 UB 中按真实 H 步进（H 非 32 倍数时行基址非 32B 对齐），与普通路径
    // VFProcessExpandXBiasScaleOptimized 一致使用非对齐读写完成累加；expandedX/bias
    // 等路由槽位由各策略按 hAligned 对齐步进布局，读写均为对齐地址。
    // 注意：load 与 store 使用两个独立指针（各自由 POST_MODE_UPDATE 推进一次），
    // 共用同一指针会被双方各推进一次导致地址翻倍。
    __ubuf__ float* srcLocalAddr = (__ubuf__ float*)yRow.GetPhyAddr();
    __ubuf__ float* yLocalAddr = srcLocalAddr;
    __ubuf__ float* valuesAddr = (__ubuf__ float*)values.GetPhyAddr();
    uint16_t loopCount = elemNum / VL_FP32;
    uint32_t tailNum = elemNum - loopCount * VL_FP32;
    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrc;
        UnalignRegForStore uDst;
        LoadUnAlignPre<float>(uSrc, srcLocalAddr);
        RegTensor<float> src;
        RegTensor<float> valueReg;
        MaskReg pregLoop;
        MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t i = 0; i < loopCount; ++i) {
            LoadInputDataUnalign<float>(src, srcLocalAddr, uSrc, pregMain, VL_FP32);
            LoadInputData<float>(valueReg, valuesAddr, pregMain, i * VL_FP32);
            Add(src, src, valueReg, pregMain);
            StoreOuputDataUnalign<float>(src, yLocalAddr, uDst, pregMain, VL_FP32);
        }
        if (tailNum > 0) {
            uint32_t sreg = tailNum;
            pregLoop = UpdateMask<float>(sreg);
            LoadInputDataUnalign<float>(src, srcLocalAddr, uSrc, pregLoop, tailNum);
            LoadInputData<float>(valueReg, valuesAddr, pregLoop, loopCount * VL_FP32);
            Add(src, src, valueReg, pregLoop);
            StoreOuputDataUnalign<float>(src, yLocalAddr, uDst, pregLoop, tailNum);
        }
        StoreUnAlignPost(yLocalAddr, uDst, 0);
    }
    PipeBarrier<PIPE_V>();
}

// Common MXFP8 optional-input routing. MXFP8 does not support zero, copy or
// constant experts; host validation keeps those tensors and ranges empty.
template <int32_t MODE>
class MoeFinalizeRoutingV2Mx8RouteBase {
protected:
    __aicore__ inline void InitMx8Optional(const MoeFinalizeRoutingV2RegbaseTilingData* data, TPipe* pipe,
                                           GM_ADDR expandedRowIdx, GM_ADDR expertIdx, GM_ADDR bias,
                                           GM_ADDR routingWeights, uint32_t maxWeightSlots)
    {
        baseData_ = data;
        basePipe_ = pipe;
        hasExpertIdx_ = (expertIdx != nullptr);
        hasBias_ = (bias != nullptr) && hasExpertIdx_;
        indices_.SetGlobalBuffer((__gm__ int32_t*)expandedRowIdx);
        experts_.SetGlobalBuffer((__gm__ int32_t*)expertIdx);
        hasRoutingWeights_ = (routingWeights != nullptr);
        routingWeights_.SetGlobalBuffer((__gm__ float*)routingWeights);
        if (hasRoutingWeights_) {
            // 按策略实际最大缓存槽数分配：逐路处理 1 槽、HFull 分批 kFactor 槽、KHFull 逐行全 K 槽，
            // 避免大 K 场景整 K 缓存独占 UB（权重缓存计入各策略 UB 预算）。
            basePipe_->InitBuffer(routeWeightBuf_, maxWeightSlots * sizeof(float));
            routeWeights_ = routeWeightBuf_.Get<float>();
        }
    }

    __aicore__ inline float RoutingWeight(int64_t row, int64_t k) const
    {
        return hasRoutingWeights_ ? routingWeights_.GetValue(row * baseData_->k + k) : 1.0f;
    }

    __aicore__ inline float SlotWeight(uint32_t slot) const
    {
        return hasRoutingWeights_ ? routeWeights_.GetValue(slot) : 1.0f;
    }

    // Returns true for the normal expandedX path so the caller dequantizes the route.
    __aicore__ inline bool Route(int64_t row, int64_t k, int64_t& r, int64_t& expert, uint32_t slot = 0)
    {
        // 索引按列还是按行排列由模式显式判断（与 MXFP4 路径一致），不依赖模式编号顺序。
        const int64_t index =
            (MODE == DROPLESS_COLUMN || MODE == DROP_PAD_COLUMN) ? row + k * baseData_->row : row * baseData_->k + k;
        r = indices_.GetValue(index);
        if (r < 0 || r >= baseData_->activeNum) {
            return false;
        }
        expert = hasExpertIdx_ ? experts_.GetValue(row * baseData_->k + k) : -1;
        // biased normal routes use expert as a bias row index. expertIdx is
        // external data; a contract-violating value must not reach GM/UB bias
        // addressing. Treat such a route as invalid rather than reading OOB.
        if (hasBias_ && (expert < 0 || expert >= baseData_->e)) {
            return false;
        }
        if (hasRoutingWeights_) {
            routeWeights_.SetValue(slot, RoutingWeight(row, k));
        }
        return true;
    }

    const MoeFinalizeRoutingV2RegbaseTilingData* baseData_{nullptr};
    TPipe* basePipe_{nullptr};
    bool hasExpertIdx_{false};
    bool hasBias_{false};
    bool hasRoutingWeights_{false};
    GlobalTensor<int32_t> indices_, experts_;
    GlobalTensor<float> routingWeights_;
    TBuf<TPosition::VECCALC> routeWeightBuf_;
    LocalTensor<float> routeWeights_;
};
#endif

} // namespace MoeFinalizeRoutingV2Regbase

#endif
