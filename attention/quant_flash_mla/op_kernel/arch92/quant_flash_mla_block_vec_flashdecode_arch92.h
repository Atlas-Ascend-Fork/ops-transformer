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
 * \file quant_flash_mla_block_vec_flashdecode_arch92.h
 * \brief QuantFlashMla FD阶段vec block（自FIA MLA/QFA FD裁剪适配，
 *        规约workspace中间结果到输出，适配int32序列解析与多section metadata调度）
 */

#ifndef QUANT_FLASH_MLA_BLOCK_VEC_FLASHDECODE_FP8_ARCH92_H_
#define QUANT_FLASH_MLA_BLOCK_VEC_FLASHDECODE_FP8_ARCH92_H_

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/arch35/vf/vf_flash_decode_arch35.h"

#include "../../../common/op_kernel/vector_common.h"
#include "../arch35/memory_copy_arch35_quant_flash_mla.h"
#include "quant_flash_mla_public_def_arch92.h"

using namespace AscendC;
using namespace FaVectorApi;
using namespace AttentionCommon;

namespace FaVectorApi {
// 16行(2个向量寄存器)版本的FD scale: 与 ComputeScaleValue_8_VF_FD 同语义，
// 仅处理 dealRowCount in (8,16]；输出布局 [split][dealRowCount][8]，与ReduceFinalRes_VF一致。
template <typename T>
__simd_vf__ void QuantFmlaComputeScaleValue_16_VF_FD(__ubuf__ T* lseMax, __ubuf__ T* lseSum, __ubuf__ T* lseRes,
                                                     __ubuf__ T* lseOutUb, __ubuf__ T* lseMaxReduce,
                                                     uint32_t dealRowCount, uint32_t actualCombineLoopSize,
                                                     uint16_t softmaxLseFlag, float minCheckValue)
{
    Reg::RegTensor<T> vregMax0;
    Reg::RegTensor<T> vregMaxTmp0;
    Reg::RegTensor<T> vregMax1;
    Reg::RegTensor<T> vregMaxTmp1;
    Reg::RegTensor<T> vregSum0;
    Reg::RegTensor<T> vregSumTmp0;
    Reg::RegTensor<T> vregSum1;
    Reg::RegTensor<T> vregSumTmp1;
    Reg::RegTensor<T> vregRes0;
    Reg::RegTensor<T> vregRes1;
    uint32_t dealCountSum = dealRowCount * 8U;
    uint32_t n0 = 64U;
    uint32_t n1 = dealCountSum - 64U;
    Reg::MaskReg preg0 = Reg::UpdateMask<T>(n0);
    Reg::MaskReg preg1 = Reg::UpdateMask<T>(n1);
    uint16_t i = 0;

    Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(vregMax0, -FLT_MAX_NEW, preg0);
    Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(vregMax1, -FLT_MAX_NEW, preg1);
    Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(vregSum0, FLT_ZERO, preg0);
    Reg::Duplicate<T, Reg::MaskMergeMode::ZEROING, float>(vregSum1, FLT_ZERO, preg1);

    for (i = 0; i < static_cast<uint16_t>(actualCombineLoopSize); ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregMaxTmp0, lseMax + i * dealCountSum);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregMaxTmp1, lseMax + i * dealCountSum + 64U);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(vregMax0, vregMax0, vregMaxTmp0, preg0);
        Reg::Max<T, Reg::MaskMergeMode::ZEROING>(vregMax1, vregMax1, vregMaxTmp1, preg1);
    }
    Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseMaxReduce, vregMax0, preg0);
    Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseMaxReduce + 64U, vregMax1, preg1);

    for (i = 0; i < static_cast<uint16_t>(actualCombineLoopSize); ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregMaxTmp0, lseMax + i * dealCountSum);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregMaxTmp1, lseMax + i * dealCountSum + 64U);
        Reg::Sub<T, Reg::MaskMergeMode::ZEROING>(vregMaxTmp0, vregMaxTmp0, vregMax0, preg0);
        Reg::Sub<T, Reg::MaskMergeMode::ZEROING>(vregMaxTmp1, vregMaxTmp1, vregMax1, preg1);
        Reg::Exp<T, Reg::MaskMergeMode::ZEROING>(vregMaxTmp0, vregMaxTmp0, preg0);
        Reg::Exp<T, Reg::MaskMergeMode::ZEROING>(vregMaxTmp1, vregMaxTmp1, preg1);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregSumTmp0, lseSum + i * dealCountSum);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregSumTmp1, lseSum + i * dealCountSum + 64U);
        Reg::Mul<T, Reg::MaskMergeMode::ZEROING>(vregSumTmp0, vregSumTmp0, vregMaxTmp0, preg0);
        Reg::Mul<T, Reg::MaskMergeMode::ZEROING>(vregSumTmp1, vregSumTmp1, vregMaxTmp1, preg1);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregSum0, vregSum0, vregSumTmp0, preg0);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregSum1, vregSum1, vregSumTmp1, preg1);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseSum + i * dealCountSum, vregSumTmp0, preg0);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseSum + i * dealCountSum + 64U, vregSumTmp1, preg1);
    }

    if (softmaxLseFlag != 0U) {
        Reg::RegTensor<float> vregMinValue;
        Reg::RegTensor<float> vregInfValue;
        Reg::MaskReg pregCompare0;
        Reg::MaskReg pregCompare1;
        constexpr float infValue = 3e+99;
        Reg::Duplicate<float, float>(vregInfValue, infValue);
        Reg::Duplicate<float, float>(vregMinValue, minCheckValue);
        Reg::Log<T, Reg::MaskMergeMode::ZEROING>(vregRes0, vregSum0, preg0);
        Reg::Log<T, Reg::MaskMergeMode::ZEROING>(vregRes1, vregSum1, preg1);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregRes0, vregRes0, vregMax0, preg0);
        Reg::Add<T, Reg::MaskMergeMode::ZEROING>(vregRes1, vregRes1, vregMax1, preg1);
        Reg::Compare<float, CMPMODE::EQ>(pregCompare0, vregMax0, vregMinValue, preg0);
        Reg::Compare<float, CMPMODE::EQ>(pregCompare1, vregMax1, vregMinValue, preg1);
        Reg::Select<T>(vregRes0, vregInfValue, vregRes0, pregCompare0);
        Reg::Select<T>(vregRes1, vregInfValue, vregRes1, pregCompare1);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseOutUb, vregRes0, preg0);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseOutUb + 64U, vregRes1, preg1);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (i = 0; i < static_cast<uint16_t>(actualCombineLoopSize); ++i) {
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregSumTmp0, lseSum + i * dealCountSum);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(vregSumTmp1, lseSum + i * dealCountSum + 64U);
        Reg::Div<T, Reg::MaskMergeMode::ZEROING>(vregSumTmp0, vregSumTmp0, vregSum0, preg0);
        Reg::Div<T, Reg::MaskMergeMode::ZEROING>(vregSumTmp1, vregSumTmp1, vregSum1, preg1);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseRes + i * dealCountSum, vregSumTmp0, preg0);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(lseRes + i * dealCountSum + 64U, vregSumTmp1, preg1);
    }
}
} // namespace FaVectorApi

namespace BaseApi {
using ArchInfo::CV_RATIO;
template <
    typename INPUT_T, typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
    LayOutTypeEnum outLayout = LayOutTypeEnum::LAYOUT_TND, S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
    S2TemplateType s2TemplateType = S2TemplateType::Aligned128, DTemplateType dTemplateType = DTemplateType::Aligned576,
    DTemplateType dVTemplateType = DTemplateType::Aligned512>
class QuantFlashMlaBlockVecFlashDecodeFp8 {
public:
    // =================================类型定义区=================================
    struct TaskInfo {
        uint32_t bIdx;
        uint32_t n2Idx;
        uint32_t gS1Idx;
        uint32_t actualCombineLoopSize;
    };

private:
    // =================================常量区=================================
    static constexpr int64_t BYTE_BLOCK = 32UL;
    static constexpr int64_t REPEAT_BLOCK_BYTE = 256U;
    // Mutex ID（核内跨流水互斥，对齐flash_attn FD双buffer轮转方案，不占用EventID池，
    // 避免与FA vec block的AllocEventID分配冲突；qfmla kernel内无其他Mutex用户）
    static constexpr uint64_t SYNC_LSE_MAX_SUM_BUF1_FLAG = 8;
    static constexpr uint64_t SYNC_LSE_MAX_SUM_BUF2_FLAG = 9;
    static constexpr uint64_t SYNC_MM2RES_BUF1_FLAG = 10;
    static constexpr uint64_t SYNC_MM2RES_BUF2_FLAG = 11;
    static constexpr uint64_t SYNC_FDOUTPUT_BUF_FLAG = 2;
    static constexpr uint64_t SYNC_LSEOUTPUT_BUF_FLAG = 4;

    static constexpr uint32_t BUFFER_SIZE_BYTE_256B = 256;
    static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2048;
    static constexpr uint32_t BUFFER_SIZE_BYTE_4K = 4096;
    static constexpr uint32_t BUFFER_SIZE_BYTE_512B = 512;
    static constexpr uint32_t BUFFER_SIZE_BYTE_16K = 16384;
    static constexpr uint32_t FD_MM2RES_BUF_BYTES = 32768;

    static constexpr uint32_t BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(T); // 32/4=8
    static constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);

    static constexpr float FLOAT_INF = 3e+99;
    uint32_t preLoadNum = 1U;
    uint32_t dSizeV_Align;
    using ConstInfoX = QfmlaConstInfo;
    // 基本块大小（与metadata分核mBaseSize=64一致）
    static constexpr uint32_t s1BaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2FdBaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dVFdBaseSize = (uint32_t)dVTemplateType;

    // ================================UB绝对偏移布局区=================================
    // 跨核bmm通信区位于UB起始（kernel InitMMResBuf最先经ubBufferManager分配）:
    // bmm1/bmm2均双buffer = (s1BaseSize/2) * (2*dVBaseSize + 2*s2BaseSize) * sizeof(T) = 160K
    // FD工作区紧随其后，覆盖FA vec block死区（同核上FA/FD阶段串行，FD前后SyncAll保证流水排空）
    static constexpr uint32_t mm1ResSize = (s1BaseSize / CV_RATIO) * s2FdBaseSize * sizeof(T); // 16K
    static constexpr uint32_t mm2ResSize = (s1BaseSize / CV_RATIO) * dVFdBaseSize * sizeof(T); // 64K
    // static constexpr uint32_t FD_BASE = mm2ResSize * 2U + mm1ResSize;                    // 160K
    static constexpr uint32_t FD_BASE = mm2ResSize * 1U + mm1ResSize;
    // FD终点 = FD_BASE + 5*6144 + 4*16K + 4*256 = 261120B < 262144B(256K UB)
    static constexpr uint32_t LSE_STRIDE = BUFFER_SIZE_BYTE_4K + BUFFER_SIZE_BYTE_2K; // 6144

    static __aicore__ inline constexpr uint32_t GetFdBatchRows(uint32_t splits)
    {
        if (splits == 0U) {
            return 0U;
        }
        if (splits <= LSE_STRIDE / REPEAT_BLOCK_BYTE) {
            return REPEAT_BLOCK_BYTE / BYTE_BLOCK;
        }
        // The VF loads a full 256 bytes from the last split, even for a partial batch.
        constexpr uint32_t availableBlocks = (LSE_STRIDE - REPEAT_BLOCK_BYTE) / BYTE_BLOCK;
        return availableBlocks / (splits - 1U);
    }

    static constexpr uint32_t OFF_FD_SUM1 = FD_BASE;
    static constexpr uint32_t OFF_FD_SUM2 = FD_BASE + LSE_STRIDE;
    static constexpr uint32_t OFF_FD_MAX1 = FD_BASE + 2U * LSE_STRIDE;
    static constexpr uint32_t OFF_FD_MAX2 = FD_BASE + 3U * LSE_STRIDE;
    static constexpr uint32_t OFF_FD_LSEEXP = FD_BASE + 4U * LSE_STRIDE;
    static constexpr uint32_t OFF_FD_MM2RES1 = FD_BASE + 5U * LSE_STRIDE;
    static constexpr uint32_t OFF_FD_MM2RES2 = OFF_FD_MM2RES1 + BUFFER_SIZE_BYTE_16K;
    // 16行/块: reduce 需 16*512*4=32K; LSE 小缓冲 512B(16行*8lane*4B)
    static constexpr uint32_t OFF_FD_REDUCE = OFF_FD_MM2RES2 + BUFFER_SIZE_BYTE_16K;
    static constexpr uint32_t OFF_FD_OUTPUT = OFF_FD_REDUCE + FD_MM2RES_BUF_BYTES;
    static constexpr uint32_t OFF_FD_LSEMAXUB1 = OFF_FD_OUTPUT + BUFFER_SIZE_BYTE_16K;
    static constexpr uint32_t OFF_FD_LSEMAXUB2 = OFF_FD_LSEMAXUB1 + BUFFER_SIZE_BYTE_512B;
    static constexpr uint32_t OFF_FD_LSEUB = OFF_FD_LSEMAXUB2 + BUFFER_SIZE_BYTE_512B;
    static constexpr uint32_t OFF_FD_SINKEXP = OFF_FD_LSEUB + BUFFER_SIZE_BYTE_512B;
    // accumOut 预取再放两块: 复用 FD 区末端之后的空间(原 stage2Out 尾部, FA 期间不持存, FD 期间为 scratch)
    static constexpr uint32_t OFF_FD_MM2RES3 = OFF_FD_SINKEXP + BUFFER_SIZE_BYTE_512B;
    static constexpr uint32_t OFF_FD_MM2RES4 = OFF_FD_MM2RES3 + BUFFER_SIZE_BYTE_16K;
    static constexpr uint32_t MM2RES_BUFCNT = 2U;

protected:
    GlobalTensor<float> lseSumFdGm_;
    GlobalTensor<float> lseMaxFdGm_;
    GlobalTensor<float> accumOutGm_;
    GlobalTensor<OUTPUT_T> attentionOutGm_;
    GlobalTensor<float> softmaxLseGm_;

    static constexpr UbFormat UB_FORMAT = GetOutUbFormat<layout>();

    // Flash-decode shares the FA parser for all query layouts.
    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<layout>();
    using QSeqParserType = ActualSeqLensParser<Q_MODE, int32_t, Q_MODE == ActualSeqLensMode::ACCUM>;
    QSeqParserType* qActSeqLensParser_ = nullptr;

    // ================================类成员变量====================================
    // 结构体
    const ConstInfoX& constInfo_;
    TaskInfo taskInfo_{};

private:
    // ================================FD Local Buffer区====================================
    // 绝对偏移LocalTensor（不走TPipe分配器，见上方UB绝对偏移布局区）
    LocalTensor<T> fdSumBuf1_;          // 1.5k: 16*24*4
    LocalTensor<T> fdSumBuf2_;          // 1.5k: 16*24*4
    LocalTensor<T> fdMaxBuf1_;          // 1.5k: 16*24*4
    LocalTensor<T> fdMaxBuf2_;          // 1.5k: 16*24*4
    LocalTensor<T> fdLseExpBuf_;        // 1.5k: 16*24*4
    LocalTensor<T> fdMm2ResBuf1_;       // 16k: 8*512*4
    LocalTensor<T> fdMm2ResBuf2_;       // 16k: 8*512*4
    LocalTensor<T> fdMm2ResBuf3_;       // 16k: 8*512*4
    LocalTensor<T> fdMm2ResBuf4_;       // 16k: 8*512*4
    LocalTensor<T> fdReduceBuf_;        // 16k: 8*512*4
    LocalTensor<OUTPUT_T> fdOutputBuf_; // 16k: 8*512*4

    LocalTensor<T> fdLseMaxUbBuf1_;
    LocalTensor<T> fdLseMaxUbBuf2_;
    LocalTensor<T> fdLseUbBuf_;
    LocalTensor<T> fdSinkExpBuf_;

public:
    __aicore__ inline QuantFlashMlaBlockVecFlashDecodeFp8(ConstInfoX& constInfo)
        : constInfo_(constInfo){};

    __aicore__ inline void InitGlobalTensor(GlobalTensor<float> lseMaxFdGm, GlobalTensor<float> lseSumFdGm,
                                            GlobalTensor<float> accumOutGm, GlobalTensor<OUTPUT_T> attentionOutGm)
    {
        this->lseMaxFdGm_ = lseMaxFdGm;
        this->lseSumFdGm_ = lseSumFdGm;
        this->accumOutGm_ = accumOutGm;
        this->attentionOutGm_ = attentionOutGm;
    }

    __aicore__ inline void SetCuSeqLensParsers(QSeqParserType& qParser)
    {
        this->qActSeqLensParser_ = &qParser;
    }

    __aicore__ inline void InitSoftmaxLseGm(GlobalTensor<float> softmaxLseGm)
    {
        this->softmaxLseGm_ = softmaxLseGm;
    }

    __aicore__ inline void InitParams()
    {
        this->dSizeV_Align = AttentionCommon::Align(constInfo_.dSizeV, FP32_REPEAT_ELEMENT_NUM);
    }

    __aicore__ inline void InitBuffers()
    {
        if ASCEND_IS_AIV {
            // 与FA block共享UB布局：跨核bmm区在前（必须保留，AIC可能在FD阶段访问下一section），
            // FD业务缓冲区紧随其后覆盖FA vec死区。使用LocalTensor构造函数直接指定绝对字节偏移，
            // 完全自主管理内存，不走TPipe分配器。
            // 严禁pipe->Reset()/pipe->InitBuffer：会摧毁FA阶段注册的跨核TQue表项与flag记账，
            // 导致AIC死等已销毁的响应flag（死锁）及UB跨核区覆写竞争（aicore error）。
            fdSumBuf1_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_SUM1, LSE_STRIDE).template ReinterpretCast<T>();
            fdSumBuf2_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_SUM2, LSE_STRIDE).template ReinterpretCast<T>();
            fdMaxBuf1_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_MAX1, LSE_STRIDE).template ReinterpretCast<T>();
            fdMaxBuf2_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_MAX2, LSE_STRIDE).template ReinterpretCast<T>();
            fdLseExpBuf_ =
                LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_LSEEXP, LSE_STRIDE).template ReinterpretCast<T>();
            fdMm2ResBuf1_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_MM2RES1, FD_MM2RES_BUF_BYTES)
                                .template ReinterpretCast<T>();
            fdMm2ResBuf2_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_MM2RES3, FD_MM2RES_BUF_BYTES)
                                .template ReinterpretCast<T>();
            fdReduceBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_REDUCE, FD_MM2RES_BUF_BYTES)
                               .template ReinterpretCast<T>();
            fdOutputBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_OUTPUT, BUFFER_SIZE_BYTE_16K)
                               .template ReinterpretCast<OUTPUT_T>();
            fdLseMaxUbBuf1_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_LSEMAXUB1, BUFFER_SIZE_BYTE_512B)
                                  .template ReinterpretCast<T>();
            fdLseMaxUbBuf2_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_LSEMAXUB2, BUFFER_SIZE_BYTE_512B)
                                  .template ReinterpretCast<T>();
            fdLseUbBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_LSEUB, BUFFER_SIZE_BYTE_512B)
                              .template ReinterpretCast<T>();
            fdSinkExpBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, OFF_FD_SINKEXP, BUFFER_SIZE_BYTE_512B)
                                .template ReinterpretCast<T>();
        }
    }

protected:
    __aicore__ inline void CopyAccumOutIn(LocalTensor<T>& accumOutLocal, uint32_t splitKVIndex, uint32_t startRow,
                                          uint32_t dealRowCount)
    {
        DataCopyExtParams copyInParams;
        DataCopyPadExtParams<T> copyInPadParams;
        copyInParams.blockCount = dealRowCount;
        copyInParams.blockLen = constInfo_.dSizeV * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = (this->dSizeV_Align - constInfo_.dSizeV) / BLOCK_ELEMENT_NUM;

        copyInPadParams.isPad = true;
        copyInPadParams.leftPadding = 0;
        copyInPadParams.rightPadding = (this->dSizeV_Align - constInfo_.dSizeV) % BLOCK_ELEMENT_NUM;
        copyInPadParams.paddingValue = 0;
        uint64_t combineAccumOutOffset = startRow * constInfo_.dSizeV +                 // taskoffset + g轴offset
                                         splitKVIndex * s1BaseSize * constInfo_.dSizeV; // 份数offset

        DataCopyPad(accumOutLocal, accumOutGm_[combineAccumOutOffset], copyInParams, copyInPadParams);
    }

    // 一次把 splitCnt 份 accumOut 搬进 UB：份内行连续，份间按 s1BaseSize 行使源地址跳跃，
    // 目的侧连续紧排（第 j 份落在 j*dealRowCount*dSizeV），与逐份搬的 UB 布局完全一致。
    __aicore__ inline void CopyAccumOutInBatch(LocalTensor<T>& accumOutLocal, uint32_t firstSplit, uint32_t splitCnt,
                                               uint32_t startRow, uint32_t dealRowCount)
    {
        if (splitCnt <= 1U) {
            CopyAccumOutIn(accumOutLocal, firstSplit, startRow, dealRowCount);
            return;
        }
        DataCopyExtParams copyInParams;
        DataCopyPadExtParams<T> copyInPadParams;
        uint64_t perSplitElems = static_cast<uint64_t>(dealRowCount) * constInfo_.dSizeV;
        uint64_t srcOffset = static_cast<uint64_t>(startRow) * constInfo_.dSizeV +
                             static_cast<uint64_t>(firstSplit) * s1BaseSize * constInfo_.dSizeV;
        copyInParams.blockCount = static_cast<uint16_t>(splitCnt);
        copyInParams.blockLen = static_cast<uint32_t>(perSplitElems * sizeof(T));
        copyInParams.srcStride =
            static_cast<uint32_t>(static_cast<uint64_t>(s1BaseSize - dealRowCount) * constInfo_.dSizeV * sizeof(T));
        copyInParams.dstStride = 0;
        copyInPadParams.isPad = true;
        copyInPadParams.leftPadding = 0;
        copyInPadParams.rightPadding = 0;
        copyInPadParams.paddingValue = 0;
        DataCopyPad(accumOutLocal, accumOutGm_[srcOffset], copyInParams, copyInPadParams);
    }

    // 第 b 批实际份数（最后一批可能不足 batchSpan）
    __aicore__ inline uint32_t BatchSplitCnt(uint32_t b, uint32_t span, uint32_t total)
    {
        uint32_t s = b * span;
        if (s >= total) {
            return 0U;
        }
        uint32_t e = s + span;
        return (e > total) ? (total - s) : span;
    }

    // accumOut 双/四缓冲按 id 取, 支持 MM2RES_BUFCNT 路轮转
    __aicore__ inline LocalTensor<T> GetMm2ResBuf(uint32_t bufId)
    {
        if (bufId == 0U) {
            return fdMm2ResBuf1_;
        }
        return fdMm2ResBuf2_;
    }

    __aicore__ inline void CopyLseIn(uint32_t startRow, uint32_t dealRowCount, uint64_t baseOffset, uint32_t cntM)
    {
        LocalTensor<T> lseSum = (cntM & 1) == 0 ? fdSumBuf1_ : fdSumBuf2_;
        LocalTensor<T> lseMax = (cntM & 1) == 0 ? fdMaxBuf1_ : fdMaxBuf2_;

        uint64_t combineLseOffset = (baseOffset + startRow) * BLOCK_ELEMENT_NUM;
        uint64_t combineLoopOffset = s1BaseSize * BLOCK_ELEMENT_NUM;
        uint64_t dealRowCountAlign = dealRowCount * BLOCK_ELEMENT_NUM;

        if (unlikely(dealRowCount == 0 || taskInfo_.actualCombineLoopSize == 0)) {
            return;
        }

        // 规约输入在GM上按份(split)分块，每份占 s1BaseSize 行，本任务只取其中 dealRowCount 行。
        // 用一条2D DataCopy一次搬完所有份，替代逐份一条指令（原实现共 2*actualCombineLoopSize 条）。
        uint32_t lseBlockLenBytes = static_cast<uint32_t>(dealRowCountAlign * sizeof(T));
        uint32_t lseSrcGapBytes = static_cast<uint32_t>((combineLoopOffset - dealRowCountAlign) * sizeof(T));
        DataCopyParams lseCopyParams;
        lseCopyParams.blockCount = static_cast<uint16_t>(taskInfo_.actualCombineLoopSize);
        lseCopyParams.blockLen = static_cast<uint16_t>(lseBlockLenBytes / BYTE_BLOCK);
        lseCopyParams.srcStride = static_cast<uint16_t>(lseSrcGapBytes / BYTE_BLOCK);
        lseCopyParams.dstStride = 0;
        DataCopy(lseSum, lseSumFdGm_[combineLseOffset], lseCopyParams);
        DataCopy(lseMax, lseMaxFdGm_[combineLseOffset], lseCopyParams);
    }

    __aicore__ inline void ComputeScaleValue(LocalTensor<T>& lseExp, uint32_t dealRowCount,
                                             uint32_t actualCombineLoopSize, uint32_t cntM)
    {
        LocalTensor<T> lseSum = (cntM & 1) == 0 ? fdSumBuf1_ : fdSumBuf2_;
        LocalTensor<T> lseMax = (cntM & 1) == 0 ? fdMaxBuf1_ : fdMaxBuf2_;
        LocalTensor<T> lseMaxUb = (cntM & 1) == 0 ? fdLseMaxUbBuf1_ : fdLseMaxUbBuf2_;

        LocalTensor<T> sinkExpBuf = fdSinkExpBuf_;
        LocalTensor<T> maxLseUb = fdLseUbBuf_;
        if (dealRowCount <= 8U) {
            ComputeScaleValue_VF_FD(sinkExpBuf, lseMax, lseSum, lseExp, maxLseUb, lseMaxUb, dealRowCount,
                                    actualCombineLoopSize, constInfo_.isSoftmaxLseEnable, false);
        } else {
            QuantFmlaComputeScaleValue_16_VF_FD<T>(
                reinterpret_cast<__ubuf__ T*>(lseMax.GetPhyAddr()), reinterpret_cast<__ubuf__ T*>(lseSum.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(lseExp.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(maxLseUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(lseMaxUb.GetPhyAddr()), dealRowCount, actualCombineLoopSize,
                constInfo_.isSoftmaxLseEnable ? static_cast<uint16_t>(1U) : static_cast<uint16_t>(0U), -FLT_MAX_NEW);
        }
    }

    __aicore__ inline void Bmm2DataCopyOutTrans(LocalTensor<OUTPUT_T>& attenOutUb, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount)
    {
        FaUbTensor<OUTPUT_T> ubTensor{
            .tensor = attenOutUb,
            .rowCount = dealRowCount,
            .colCount = columnCount,
        };
        GmCoordGs1Merge gmCoord{.bIdx = taskInfo_.bIdx,
                                .n2Idx = taskInfo_.n2Idx,
                                .gS1Idx = taskInfo_.gS1Idx + startRow,
                                .dIdx = 0,
                                .gS1DealSize = dealRowCount,
                                .dDealSize = (uint32_t)constInfo_.dSizeV};
        CopyAttentionOut(ubTensor, gmCoord);
    }

    __aicore__ inline void CopyAttentionOut(FaUbTensor<OUTPUT_T>& ubTensor, GmCoordGs1Merge& gmCoord)
    {
        if constexpr (outLayout == LayOutTypeEnum::LAYOUT_TND) {
            constexpr GmFormat OUT_FORMAT = GmFormat::TNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            outGmTensor.offsetCalculator.Init(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSizeV,
                                              *qActSeqLensParser_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_NTD) {
            constexpr GmFormat OUT_FORMAT = GmFormat::NGTD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            outGmTensor.offsetCalculator.Init(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSizeV,
                                              *qActSeqLensParser_);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_BSH) {
            constexpr GmFormat OUT_FORMAT = GmFormat::BSNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            outGmTensor.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                              constInfo_.s1Size, constInfo_.dSizeV);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else { // BNSD
            constexpr GmFormat OUT_FORMAT = GmFormat::BNGSD;
            // ACTLEN_T必须为int32_t以匹配qActSeqLensParser_(ActualSeqLensParser<BY_BATCH,int32_t>)类型
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm_;
            if constexpr (Q_MODE == ActualSeqLensMode::BY_BATCH) {
                // BNSD输入: UB行序为GS1(m=g*actS1+s1), CopyAttenOutUbToGm<GS1>需按actualSeqLens分解m序,
                // 不等长batch(actS1<s1Size)时若用padded s1Size分解会导致输出写回错位
                outGmTensor.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                                  constInfo_.s1Size, constInfo_.dSizeV, *qActSeqLensParser_);
            } else {
                // 非BY_BATCH输入: UB行序为S1G(m=s1*G+g), CopyAttenOutUbToGm<S1G>
                // 不依赖parser分解, 5参Init即可; 且ACCUM parser与BNGSD的6参Init类型不匹配
                outGmTensor.offsetCalculator.Init(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize,
                                                  constInfo_.s1Size, constInfo_.dSizeV);
            }
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        }
    }

    __aicore__ inline void ReduceFinalRes(LocalTensor<T>& reduceOut, LocalTensor<T>& mm2Res, LocalTensor<T>& lseLocal,
                                          uint32_t cntKV, uint32_t dealRowCount)
    {
        uint64_t dSizeV_Align = (uint64_t)this->dSizeV_Align;
        ReduceFinalRes_VF<T>(reduceOut, lseLocal, mm2Res, dealRowCount, dSizeV_Align, cntKV);
    }

    __aicore__ inline void CopyFinalResOut(LocalTensor<T>& accumOutLocal, uint32_t startRow, uint32_t dealRowCount)
    {
        LocalTensor<OUTPUT_T> tmpBmm2ResCastTensor = fdOutputBuf_;
        AscendC::PipeBarrier<PIPE_V>();
        Mutex::Lock<PIPE_V>(SYNC_FDOUTPUT_BUF_FLAG);
        uint32_t shapeArray[] = {dealRowCount, (uint32_t)constInfo_.dSizeV};
        constexpr uint32_t shapeDimNum = sizeof(shapeArray) / sizeof(shapeArray[0]);
        tmpBmm2ResCastTensor.SetShapeInfo(ShapeInfo(shapeDimNum, shapeArray, DataFormat::ND));
        if constexpr (IsSameType<OUTPUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双模式
            Cast(tmpBmm2ResCastTensor, accumOutLocal, AscendC::RoundMode::CAST_RINT, dealRowCount * this->dSizeV_Align);
        } else {
            Cast(tmpBmm2ResCastTensor, accumOutLocal, AscendC::RoundMode::CAST_ROUND,
                 dealRowCount * this->dSizeV_Align);
        }
        Mutex::Unlock<PIPE_V>(SYNC_FDOUTPUT_BUF_FLAG);
        Mutex::Lock<PIPE_MTE3>(SYNC_FDOUTPUT_BUF_FLAG);
        Bmm2DataCopyOutTrans(tmpBmm2ResCastTensor, startRow, dealRowCount, this->dSizeV_Align);
        Mutex::Unlock<PIPE_MTE3>(SYNC_FDOUTPUT_BUF_FLAG);
    }

    __aicore__ inline void CopySoftmaxLseOutput(uint32_t actualGSplitSize, uint32_t startRow)
    {
        if (constInfo_.isSoftmaxLseEnable) {
            // lse行无效在ComputeScaleValue的VF计算时已经进行了赋值inf处理
            LocalTensor<T> maxLseUb = fdLseUbBuf_;
            Mutex::Lock<PIPE_MTE3>(SYNC_LSEOUTPUT_BUF_FLAG);
            uint32_t mOffset = taskInfo_.gS1Idx + startRow;
            if constexpr (Q_MODE == ActualSeqLensMode::ACCUM) {
                // TND输入: LSE输出为NT格式[N2*G, T]
                uint32_t prefixBS1 = qActSeqLensParser_->GetTBase(taskInfo_.bIdx);
                uint64_t bN2Offset = taskInfo_.n2Idx * constInfo_.realGSize * constInfo_.t1Size + prefixBS1;
                DataCopySoftmaxLseTNDtoNTArch35NoGS1Merge<T, ConstInfoX>(softmaxLseGm_, maxLseUb, bN2Offset, mOffset,
                                                                         actualGSplitSize, constInfo_);
            } else {
                // BSND/BNSD输入: LSE输出为BNS[B,N1,S1]
                uint64_t bN2Offset =
                    (uint64_t)taskInfo_.bIdx * constInfo_.realN2Size * constInfo_.realGSize * constInfo_.s1Size +
                    (uint64_t)taskInfo_.n2Idx * constInfo_.realGSize * constInfo_.s1Size;
                if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH) {
                    // UB为S1G序(m = s1*G + g)
                    DataCopySoftmaxLseBSNDArch35<T, ConstInfoX>(softmaxLseGm_, maxLseUb, bN2Offset, mOffset,
                                                                actualGSplitSize, constInfo_);
                } else {
                    // BNSD输入: UB为GS1序(m = g*actS1 + s1)
                    DataCopySoftmaxLseBNSDArch35<T, ConstInfoX>(softmaxLseGm_, maxLseUb, bN2Offset, mOffset,
                                                                actualGSplitSize, constInfo_,
                                                                qActSeqLensParser_->GetActualSeqLength(taskInfo_.bIdx));
                }
            }
            Mutex::Unlock<PIPE_MTE3>(SYNC_LSEOUTPUT_BUF_FLAG);
        }
    }

public:
    __aicore__ inline void FlashDecode(FDparamsX& fd)
    {
        if (!fd.fdCoreEnable || fd.mLen == 0U) {
            return;
        }
        const uint32_t rowsPerBatch = GetFdBatchRows(fd.fdS2SplitNum);
        if (rowsPerBatch == 0U) {
            return;
        }

        uint32_t mm2BatchLoop = 0; // accumOut 双缓冲按批轮转
        uint32_t reduceMLoop = 0;

        // MLA: realN2Size = n2Size = 1, bIdx即fdBN2Idx
        taskInfo_.bIdx = fd.fdBN2Idx / constInfo_.realN2Size;
        taskInfo_.n2Idx = fd.fdBN2Idx % constInfo_.realN2Size;
        taskInfo_.gS1Idx = fd.fdMIdx * s1BaseSize;
        taskInfo_.actualCombineLoopSize = fd.fdS2SplitNum; // 当前规约任务kv方向有几份
        uint64_t combineTaskPrefixSum = fd.fdWorkspaceIdx;
        uint64_t taskOffset = combineTaskPrefixSum * s1BaseSize;

        for (uint32_t rowOffset = 0; rowOffset < fd.mLen; rowOffset += rowsPerBatch) {
            const uint32_t actualGSplitSize = AttentionCommon::Min(rowsPerBatch, fd.mLen - rowOffset);
            const uint32_t startRow = fd.mStart + rowOffset;

            LocalTensor<T> lseExp = fdLseExpBuf_;
            LocalTensor<T> reduceOut = fdReduceBuf_;
            Mutex::Lock<PIPE_MTE2>(SYNC_LSE_MAX_SUM_BUF1_FLAG + (reduceMLoop & 1));
            CopyLseIn(startRow, actualGSplitSize, taskOffset, reduceMLoop);
            Mutex::Unlock<PIPE_MTE2>(SYNC_LSE_MAX_SUM_BUF1_FLAG + (reduceMLoop & 1));
            // 批量参数：一个 accumOut buffer 能装几份（dSizeV 无 padding 时才批量，否则退化为逐份）
            uint32_t splitTotal = taskInfo_.actualCombineLoopSize;
            uint64_t perSplitElems = static_cast<uint64_t>(actualGSplitSize) * constInfo_.dSizeV;
            uint64_t perSplitBytes = perSplitElems * sizeof(T);
            uint32_t batchSpan = 1U;
            if (this->dSizeV_Align == constInfo_.dSizeV && perSplitBytes > 0U && perSplitBytes <= FD_MM2RES_BUF_BYTES) {
                batchSpan = static_cast<uint32_t>(FD_MM2RES_BUF_BYTES / perSplitBytes);
            }
            if (batchSpan == 0U) {
                batchSpan = 1U;
            }
            batchSpan = (batchSpan > splitTotal) ? splitTotal : batchSpan;
            if (batchSpan == 0U) {
                batchSpan = 1U;
            }
            uint32_t batchNum = (splitTotal + batchSpan - 1U) / batchSpan;

            for (uint32_t pb = 0; pb < preLoadNum && pb < batchNum; ++pb) {
                uint32_t preBufId = (mm2BatchLoop + pb) % MM2RES_BUFCNT;
                LocalTensor<T> preBuf = GetMm2ResBuf(preBufId);
                Mutex::Lock<PIPE_MTE2>(SYNC_MM2RES_BUF1_FLAG + preBufId);
                CopyAccumOutInBatch(preBuf, pb * batchSpan, BatchSplitCnt(pb, batchSpan, splitTotal),
                                    taskOffset + startRow, actualGSplitSize);
                Mutex::Unlock<PIPE_MTE2>(SYNC_MM2RES_BUF1_FLAG + preBufId);
            }
            Mutex::Lock<PIPE_V>(SYNC_LSE_MAX_SUM_BUF1_FLAG + (reduceMLoop & 1));
            Mutex::Lock<PIPE_V>(SYNC_LSEOUTPUT_BUF_FLAG);
            ComputeScaleValue(lseExp, actualGSplitSize, taskInfo_.actualCombineLoopSize, reduceMLoop);
            Mutex::Unlock<PIPE_V>(SYNC_LSEOUTPUT_BUF_FLAG);
            Mutex::Unlock<PIPE_V>(SYNC_LSE_MAX_SUM_BUF1_FLAG + (reduceMLoop & 1));
            CopySoftmaxLseOutput(actualGSplitSize, startRow);

            for (uint32_t b = 0; b < batchNum; ++b) {
                uint32_t curMm2BufId = (mm2BatchLoop + b) % MM2RES_BUFCNT;
                LocalTensor<T> mm2Res = GetMm2ResBuf(curMm2BufId);
                uint32_t curBatchCnt = BatchSplitCnt(b, batchSpan, splitTotal);
                // 互斥粒度从每份降到每批：整批消费期间不让 MTE2 覆写
                Mutex::Lock<PIPE_V>(SYNC_MM2RES_BUF1_FLAG + curMm2BufId);
                for (uint32_t j = 0; j < curBatchCnt; ++j) {
                    uint32_t splitIdx = b * batchSpan + j;
                    LocalTensor<T> subRes = mm2Res[static_cast<uint64_t>(j) * perSplitElems];
                    ReduceFinalRes(reduceOut, subRes, lseExp, splitIdx, actualGSplitSize);
                }
                Mutex::Unlock<PIPE_V>(SYNC_MM2RES_BUF1_FLAG + curMm2BufId);
                // 整批消费完后预取后面第 preLoadNum 批，写入【该批自己的缓冲】(base+nextBatch)%BUFCNT。
                // 该缓冲此前装的是第 nextBatch-BUFCNT 批，已在 b 之前消费完，此刻空闲；
                // 第 nextBatch 批被消费时读的正是这块，所以目标缓冲必须按 nextBatch 计算。
                // 若写成“复用当前批缓冲”，等价于要求 preLoadNum 是 BUFCNT 的整数倍，否则消费会读错批。
                uint32_t nextBatch = b + preLoadNum;
                if (nextBatch < batchNum) {
                    uint32_t nextBufId = (mm2BatchLoop + nextBatch) % MM2RES_BUFCNT;
                    LocalTensor<T> nextBuf = GetMm2ResBuf(nextBufId);
                    Mutex::Lock<PIPE_MTE2>(SYNC_MM2RES_BUF1_FLAG + nextBufId);
                    CopyAccumOutInBatch(nextBuf, nextBatch * batchSpan, BatchSplitCnt(nextBatch, batchSpan, splitTotal),
                                        taskOffset + startRow, actualGSplitSize);
                    Mutex::Unlock<PIPE_MTE2>(SYNC_MM2RES_BUF1_FLAG + nextBufId);
                }
            }
            mm2BatchLoop += batchNum;
            CopyFinalResOut(reduceOut, startRow, actualGSplitSize);
            reduceMLoop += 1;
        }
    }
};

// AIC侧编译占位（避免cube编译单元实例化FD vec逻辑）
template <
    typename INPUT_T, typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
    LayOutTypeEnum outLayout = LayOutTypeEnum::LAYOUT_TND, S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
    S2TemplateType s2TemplateType = S2TemplateType::Aligned128, DTemplateType dTemplateType = DTemplateType::Aligned576,
    DTemplateType dVTemplateType = DTemplateType::Aligned512>
class QuantFlashMlaBlockVecFlashDecodeFp8Dummy {
public:
    using ConstInfoX = QfmlaConstInfo;
    using QSeqParserType = ActualSeqLensParser<ActualSeqLensMode::ACCUM, int32_t, true>;
    __aicore__ inline QuantFlashMlaBlockVecFlashDecodeFp8Dummy(ConstInfoX& constInfo){};

    __aicore__ inline void InitParams() {}
    __aicore__ inline void InitGlobalTensor(GlobalTensor<float> lseMaxFdGm, GlobalTensor<float> lseSumFdGm,
                                            GlobalTensor<float> accumOutGm, GlobalTensor<OUTPUT_T> attentionOutGm)
    {}
    __aicore__ inline void SetCuSeqLensParsers(QSeqParserType& qParser) {}
    __aicore__ inline void InitSoftmaxLseGm(GlobalTensor<float> softmaxLseGm) {}
    __aicore__ inline void InitBuffers() {}
    __aicore__ inline void FlashDecode(FDparamsX& fd) {}
};

} // namespace BaseApi
#endif // QUANT_FLASH_MLA_BLOCK_VEC_FLASHDECODE_FP8_ARCH92_H_
