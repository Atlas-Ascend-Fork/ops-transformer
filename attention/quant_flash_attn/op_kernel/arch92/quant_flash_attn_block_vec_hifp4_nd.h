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
 * \file quant_flash_attn_block_vec_hifp4_nd.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_VEC_HIFP4_ND_H_
#define QUANT_FLASH_ATTN_BLOCK_VEC_HIFP4_ND_H_

#include "kernel_operator.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../../common/op_kernel/arch92/vf/vf_mul_sel_softmaxflashv2_cast_nz_hif4.h"
#include "../../../common/op_kernel/arch92/vf/vf_flashupdate_hif4.h"
#include "../../../common/op_kernel/arch35/attenmask_gs1_arch35.h"
#include "quant_flash_attn_common_def_arch92.h"
#include "../../../common/op_kernel/init_output.h"
#include "../../../common/op_kernel/vector_common.h"
#include "memory_copy_arch92_quant_flash_attn.h"

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace AttentionCommon;

namespace BaseApi {

template <typename INPUT_T, typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          LayOutTypeEnum outLayout = LayOutTypeEnum::None, S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, bool hasAtten = false, uint8_t KvLayoutType = 0,
          bool isFd = false, bool useDn = false>
class QuantFlashAttnBlockVecHifp4Nd {
public:
    /* =================编译期常量的基本块信息================= */
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dTemplateAlign64 = Align64Func((uint16_t)dVTemplateType);
    static constexpr uint32_t BASE_K_BMM2 = 256;
    static constexpr uint32_t C2V2_1_C1V1_4 = 4;
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr bool isFp8 = IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                                  IsSameType<INPUT_T, hifloat8_t>::value;
    static constexpr uint32_t DB = 2;
    static constexpr uint32_t BASE_S2_C1_SIZE = 256U; // 子轮S2SIZE
    static constexpr uint32_t BANK_STRIDE_B8 = 1024U;
    static constexpr bool HAS_MASK = hasAtten;
    static constexpr bool FLASH_DECODE = isFd;
    static constexpr bool SUPPORT_SOFTMAX_LSE = false;
    float LN2 = static_cast<float>(0.6931471806f);
    float INV_LN2 = static_cast<float>(1.4426950409F);

    static constexpr uint32_t initOutputEventId = 0U; // attenOut刷无效行会用到剩余ub，需要加同步

    // mask GM->UB搬运(MTE2)与V消费的同步事件, MTE2_V事件ID空间独立, 0未占用
    static constexpr int32_t EVENT_ID_MASK_MTE2_V = 0;
    // V消费完attenMaskUb后通知MTE2可复用该UB，避免下一subLoop搬运mask时踩踏上一subLoop仍在读取的mask
    static constexpr int32_t EVENT_ID_MASK_V_MTE2 = 0;
    // FD 写出前标量读取 UB（sum/max/rowSum）需要与 Vector 写同步
    static constexpr int32_t EVENT_ID_V_TO_S = 0;

    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<layout>();

    static constexpr bool USE_DN = useDn;

    static constexpr bool POST_QUANT = !IsSameType<OUTPUT_T, half>::value && !IsSameType<OUTPUT_T, bfloat16_t>::value &&
                                       !IsSameType<OUTPUT_T, float>::value;
    using pseShiftType = half;

    static constexpr T BOOL_ATTEN_MASK_SCALAR_VALUE = -1000000000000.0; // 用于mask为bool类型
    uint32_t negativeIntScalar = *((uint32_t*)&BOOL_ATTEN_MASK_SCALAR_VALUE);
    // 核内同步id
    static constexpr int32_t EVENT_ID_P_MTE3_V_PING = 0; // 生产者 wait 消费者
    static constexpr int32_t EVENT_ID_P_MTE3_V_PONG = 1;
    static constexpr int32_t EVENT_ID_PSCALE_MTE3_V_PING = 2;
    static constexpr int32_t EVENT_ID_PSCALE_MTE3_V_PONG = 3;
    static constexpr int32_t EVENT_ID_V2_MTE3_V = 4;
    static constexpr int32_t EVENT_ID_P_V_MTE3_PING = 0; // 消费者 wait 生产者
    static constexpr int32_t EVENT_ID_P_V_MTE3_PONG = 1;
    static constexpr int32_t EVENT_ID_PSCALE_V_MTE3_PING = 2;
    static constexpr int32_t EVENT_ID_PSCALE_V_MTE3_PONG = 3;
    static constexpr int32_t EVENT_ID_V2_ATTEN_OUT_V_MTE3 = 4;
    // FD partial 广播槽搬运事件 (MTE3_V 5-7 空闲; 仅 FD 切分核使用)
    static constexpr int32_t EVENT_ID_FD_SUM_MTE3_V = 6;
    static constexpr int32_t EVENT_ID_FD_MAX_MTE3_V = 7;
    // 核间同步id
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER0 = 0;
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER1 = 1;
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER2 = 2;
    static constexpr uint16_t FLAG_ID_V1_C1_BUFFER3 = 3;
    static constexpr uint16_t FLAG_ID_C1_V1 = 4;
    static constexpr uint16_t FLAG_ID_C2_V1_PING = 5;
    static constexpr uint16_t FLAG_ID_C2_V1_PONG = 6;
    static constexpr uint16_t FLAG_ID_V1_C2_PING = 7;
    static constexpr uint16_t FLAG_ID_V1_C2_PONG = 8;
    static constexpr uint16_t FLAG_ID_V2_C2 = 9;
    static constexpr uint16_t FLAG_ID_C2_V2 = 10;

    static constexpr uint32_t BUFFER_CNT2 = 2;
    static constexpr uint32_t BUFFER_CNT4 = 4;
    static constexpr uint32_t BUFFER_CNT8 = 8;
    static constexpr uint32_t EIGHT = 8;

    static constexpr uint32_t P_ELEMENT_SIZE = mBaseSize * BASE_S2_C1_SIZE; // 64 * 256 = 16k
    static constexpr uint32_t Pscale_L1_ELEMENT_SIZE =
        mBaseSize * BASE_S2_C1_SIZE / MXFP_GROUP_SIZE * C2V2_1_C1V1_4;          // 64 * 256 / 32 * 4 = 2k
    static constexpr uint32_t Pscale_UB_ELEMENT_SIZE = 128 * 2 * C2V2_1_C1V1_4; // 128 * 2 * 4 = 1k
    static constexpr uint32_t Mm1Res_UB_ELEMENT_SIZE = mBaseSize * BASE_S2_C1_SIZE * BUFFER_CNT4; // 64 * 256 * 4 = 64k
    static constexpr uint32_t Mm2Res_UB_ELEMENT_SIZE = mBaseSize * dTemplateAlign64;              // 64 * 128 = 8k
    static constexpr uint32_t SumOld_UB_ELEMENT_SIZE = mBaseSize;                                 // 64
    static constexpr uint32_t SumNew_UB_ELEMENT_SIZE = mBaseSize * 8;                             // 64 * 8 = 0.5k
    static constexpr uint32_t V2Res_UB_ELEMENT_SIZE = mBaseSize * dTemplateAlign64;               // 64 * 128 = 8k
    static constexpr uint32_t VselrIdx_SIZE = 256;

    using attenMaskGmType = typename std::conditional<HAS_MASK, GlobalTensor<uint8_t>, int8_t>::type;
    using postQuantGmType = typename std::conditional<POST_QUANT, GlobalTensor<float>, int8_t>::type;
    using postQuantBf16GmType = typename std::conditional<POST_QUANT, GlobalTensor<bfloat16_t>, int8_t>::type;

    using flashdecodeGmType = typename std::conditional<FLASH_DECODE, GlobalTensor<float>, int8_t>::type;

    using ConstInfoX = ConstInfo_t;

    using MM1_OUT_T = T;
    using MM2_OUT_T = T;
    using OUT_T = OUTPUT_T;

    // gm
    GlobalTensor<OUTPUT_T> attentionOutGm;
    GlobalTensor<half> attentionOutInitGm;

    GlobalTensor<int32_t> actualSeqLengthsGmQ;
    using QSeqParserType =
        typename std::conditional<(layout == LayOutTypeEnum::LAYOUT_TND), ActualSeqLensParser<Q_MODE, int32_t, true>,
                                  ActualSeqLensParser<Q_MODE, int32_t>>::type;
    QSeqParserType* qActSeqLensParser = nullptr;

    __aicore__ inline void SetCuSeqLensParser(QSeqParserType& qParser)
    {
        this->qActSeqLensParser = &qParser;
    }

    attenMaskGmType attenMaskGmInt;

    postQuantGmType postQuantScaleGm;
    postQuantGmType postQuantOffsetGm;
    postQuantBf16GmType postQuantScaleBf16Gm;
    postQuantBf16GmType postQuantOffsetBf16Gm;
    GlobalTensor<float> pScaleGm;

    flashdecodeGmType accumOutGm;
    flashdecodeGmType softmaxFDSumGm;
    flashdecodeGmType softmaxFDMaxGm;

    /* =====================静态LocalTensor成员====================*/
    // L1 静态Tensor (与cube侧共享物理L1地址, vec写P/Pscale, cube读)
    LocalTensor<uint8_t> PTensor[BUFFER_CNT8];
    LocalTensor<uint8_t> PscaleTensor[BUFFER_CNT2];

    // UB 静态Tensor
    // cube侧fixpipe输出 (vec读), 与cube侧共享物理UB地址
    LocalTensor<half> mm1ResUBs[BUFFER_CNT4]; // bmm1结果(cube fixpipe写, vec读)
    LocalTensor<float> mm2ResUB;              // bmm2结果(cube fixpipe写, vec读)
    LocalTensor<float> rowSumOldUB;           // rowSumOld(vec自身使用)
    LocalTensor<float> rowSumNewUB;           // rowSumNew(cube fixpipe写, vec读)

    // vec自身UB Tensor
    LocalTensor<uint8_t> v1PRes[BUFFER_CNT4];
    LocalTensor<uint8_t> v1PscaleRes[BUFFER_CNT2];
    LocalTensor<float> v2Res;
    LocalTensor<uint8_t> vselrIndexesTensor;
    LocalTensor<uint8_t> attenMaskUB; // DN排布mask(HAS_MASK时有效)
    // FD partial 广播槽 (FLASH_DECODE 时使用): 行 max/sum 广播为 32B 块后写 workspace
    LocalTensor<float> sumBrdcstUB;
    LocalTensor<float> maxBrdcstUB;

    // VF接口所需的UB裸地址 (静态分配后与LocalTensor地址一致)
    uint64_t v1PResAddr[BUFFER_CNT4];
    uint64_t v1PscaleResAddr[BUFFER_CNT2];
    uint64_t softmaxMaxTensorAddr;
    uint64_t softmaxGlobalMaxTensorAddr[BUFFER_CNT2];
    uint64_t softmaxExpMaxTensorAddr[BUFFER_CNT2];
    uint64_t softmaxMaxUnshiftTensorAddr;
    uint64_t softmaxGlobalMaxUnshiftTensorAddr[BUFFER_CNT2];
    uint64_t v2ResAddr;

    const ConstInfoX& constInfo;
    T negativeFloatScalar;
    float pScaleValue{1.0f};
    bool isSkipMask{false};
    uint32_t minValue{NEGATIVE_MIN_VALUE_FP32_LN2};

    // ==================== Functions ======================
    __aicore__ inline QuantFlashAttnBlockVecHifp4Nd(ConstInfoX& constInfo)
        : constInfo(constInfo){};

    __aicore__ inline void InitInput(__gm__ uint8_t* actualSeqQlenAddr, __gm__ uint8_t* actualSeqKvlenAddr,
                                     __gm__ uint8_t* pScale, __gm__ uint8_t* attenMask, __gm__ uint8_t* attentionOut,
                                     __gm__ uint8_t* workspace)
    {
        uint32_t negativeMinValueBits = NEGATIVE_MIN_VALUE_FP16;
        this->negativeFloatScalar = *((T*)&negativeMinValueBits);

        InitVecInput(actualSeqQlenAddr, actualSeqKvlenAddr, pScale, attenMask, attentionOut, workspace);
    }

    __aicore__ inline void InitVecInput(__gm__ uint8_t* actualSeqQlenAddr, __gm__ uint8_t* actualSeqKvlenAddr,
                                        __gm__ uint8_t* pScale, __gm__ uint8_t* attenMask, __gm__ uint8_t* attentionOut,
                                        __gm__ uint8_t* workspace)
    {
        this->attentionOutGm.SetGlobalBuffer((__gm__ OUTPUT_T*)attentionOut);

        uint64_t actualLenQSize =
            (layout == LayOutTypeEnum::LAYOUT_TND) ? constInfo.cuSeqLensQSize : constInfo.seqUsedQSize;
        actualSeqLengthsGmQ.SetGlobalBuffer((__gm__ int32_t*)actualSeqQlenAddr, actualLenQSize);

        if constexpr (HAS_MASK) {
            attenMaskGmInt.SetGlobalBuffer((__gm__ uint8_t*)attenMask);
        }
        if (pScale != nullptr) {
            pScaleGm.SetGlobalBuffer((__gm__ float*)pScale);
            pScaleValue = this->pScaleGm.GetValue(0);
        }

        if constexpr (FLASH_DECODE) {
            if (constInfo.enableFlashDecode) {
                accumOutGm.SetGlobalBuffer((__gm__ float*)workspace);
                softmaxFDSumGm.SetGlobalBuffer((__gm__ float*)workspace + constInfo.accumOutSize);
                softmaxFDMaxGm.SetGlobalBuffer((__gm__ float*)workspace + constInfo.accumOutSize +
                                               constInfo.logSumExpSize);
            }
        }
    }

    __aicore__ inline void ClearOutput()
    {
        if (IsInitAttentionOutGm()) {
            InitOutputSingleCore();
            SyncAll();
        }
    }

    __aicore__ inline bool IsInitAttentionOutGm()
    {
        return constInfo.needInitOutput;
    }

    __aicore__ inline void InitOutputSingleCore()
    {
        int64_t tSize = constInfo.bSize * constInfo.s1Size;
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND || layout == LayOutTypeEnum::LAYOUT_NTD ||
                      layout == LayOutTypeEnum::LAYOUT_NTD_TND) {
            tSize = qActSeqLensParser->GetTSize();
        }
        int64_t totalOutputSize = tSize * constInfo.realN2Size * constInfo.realGSize * constInfo.dSizeV;
        if constexpr (POST_QUANT) {
            totalOutputSize /= 2; // post-quant 输出按 1B 存储, 用 half 清零时元素数折半
        }
        // 静态Tensor无TPipe: matmul::InitOutput 内部 PopStackBuffer 会解引用空 TPipe 导致 scalar 越界,
        // 改用显式 UB 临时区的 AttentionCommon::InitOutput(与 mxfp8_nd/hif8 一致)。
        static constexpr uint32_t ATTEN_OUT_POP_BUF_START_ADDR = 0;
        if constexpr (IsSameType<OUT_T, int8_t>::value) {
            static constexpr uint32_t ATTEN_OUT_POP_BUF_ELE_SIZE = BUFFER_SIZE_BYTE_32K / sizeof(half);
            GlobalTensor<half> attentionOutTmpGm;
            attentionOutTmpGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attentionOutGm.GetPhyAddr(0)));
            AttentionCommon::InitOutput<half, EVENT_ID0, ATTEN_OUT_POP_BUF_START_ADDR, ATTEN_OUT_POP_BUF_ELE_SIZE,
                                        true>(attentionOutTmpGm, totalOutputSize, constInfo.coreNum,
                                              static_cast<half>(0));
        } else {
            static constexpr uint32_t ATTEN_OUT_POP_BUF_ELE_SIZE = BUFFER_SIZE_BYTE_32K / sizeof(OUT_T);
            AttentionCommon::InitOutput<OUT_T, EVENT_ID0, ATTEN_OUT_POP_BUF_START_ADDR, ATTEN_OUT_POP_BUF_ELE_SIZE,
                                        true>(attentionOutGm, totalOutputSize, constInfo.coreNum,
                                              static_cast<OUT_T>(0));
        }
    }

    // // =================================Private Functions=================================
    __aicore__ inline void AttenMaskCopyIn(LocalTensor<uint8_t>& attenMaskUb, RunInfoX& runInfo, uint32_t subLoop,
                                           uint32_t s2RealSize)
    {
        MaskInfo maskInfo;
        maskInfo.gs1StartIdx = runInfo.gS1Idx;
        maskInfo.gs1dealNum = mBaseSize;
        maskInfo.s1Size = runInfo.actS1Size;
        maskInfo.gSize = constInfo.realGSize;
        maskInfo.s2StartIdx = runInfo.s2Idx + subLoop * BASE_S2_C1_SIZE;
        maskInfo.s2dealNum = s2RealSize;
        maskInfo.s2Size = runInfo.actS2Size;
        maskInfo.nBaseSize = BASE_S2_C1_SIZE;
        maskInfo.preToken = constInfo.preTokens;
        maskInfo.nextToken = constInfo.nextTokens;
        maskInfo.sparseMode = static_cast<SparseMode>(constInfo.sparseMode);
        maskInfo.batchIdx = (constInfo.attenMaskBatch == 1) ? 0 : runInfo.bIdx;
        maskInfo.attenMaskBatchStride = constInfo.attenMaskS1Size * constInfo.attenMaskS2Size;
        maskInfo.attenMaskS1Stride = constInfo.attenMaskS2Size;
        maskInfo.attenMaskDstStride = 0;
        maskInfo.maskValue = negativeIntScalar;
        maskInfo.s1LeftPaddingSize = runInfo.qPaddingBeginOffset;
        maskInfo.s2LeftPaddingSize = runInfo.kvPaddingBeginOffset;
        maskInfo.maskFormat = MaskFormat::SG;
        maskInfo.attenMaskType = MASK_BOOL; // compatible with int8/uint8

        isSkipMask = IsSkipAttentionmask(maskInfo);
        if (unlikely(!isSkipMask)) {
            uint32_t s1StartIdx = maskInfo.gs1StartIdx / maskInfo.gSize;
            uint32_t s1EndIdx = (maskInfo.gs1StartIdx + maskInfo.gs1dealNum - 1) / maskInfo.gSize;
            uint32_t s1Count = s1EndIdx - s1StartIdx + 1;
            uint32_t headGSize = maskInfo.gs1dealNum;
            if (s1Count > 1) {
                headGSize = (maskInfo.gs1StartIdx % maskInfo.gSize == 0) ?
                                0 :
                                (maskInfo.gSize - maskInfo.gs1StartIdx % maskInfo.gSize);
            }
            uint32_t remainRowCount = maskInfo.gs1dealNum - headGSize;
            uint32_t midS1Count = remainRowCount / maskInfo.gSize;
            uint32_t tailGSize = remainRowCount % maskInfo.gSize;
            uint32_t attenMaskS2Stride = BASE_S2_C1_SIZE;
            constexpr uint32_t MASK_BLOCK_NUM = BASE_S2_C1_SIZE / 32U; // 单位32B

            if (headGSize > 0) {
                DataCopyParams headParams;
                headParams.blockCount = 1;
                headParams.blockLen = MASK_BLOCK_NUM;
                headParams.srcStride = (maskInfo.attenMaskS1Stride - BASE_S2_C1_SIZE) / 32U;
                headParams.dstStride = 0;
                uint64_t headOffset = ComputeAttenMaskOffset(maskInfo, s1StartIdx);
                DataCopy(attenMaskUb, attenMaskGmInt[headOffset], headParams);
                s1StartIdx++;
            }

            if (remainRowCount > 0) {
                uint64_t maskOffset = ComputeAttenMaskOffset(maskInfo, s1StartIdx);
                DataCopyParams dataCopyParams;
                dataCopyParams.blockCount = midS1Count + (tailGSize > 0);
                dataCopyParams.blockLen = MASK_BLOCK_NUM;
                dataCopyParams.srcStride = (maskInfo.attenMaskS1Stride - BASE_S2_C1_SIZE) / 32U;
                dataCopyParams.dstStride = (maskInfo.gSize - 1) * attenMaskS2Stride / 32U;
                DataCopy(attenMaskUb[headGSize * attenMaskS2Stride], attenMaskGmInt[maskOffset], dataCopyParams);
            }

            SetFlag<HardEvent::MTE2_V>(EVENT_ID_MASK_MTE2_V);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID_MASK_MTE2_V);

            MaskUbCopyS1G<uint8_t, BASE_S2_C1_SIZE>(attenMaskUb, headGSize, maskInfo.gSize, tailGSize, midS1Count);
        }
    }

    __aicore__ inline void ProcessVec1(RunInfoX runInfo, uint32_t subLoop)
    {
        CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(FLAG_ID_C1_V1); // C1.Fix trigger V1.calc

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PING + subLoop % DB);
        uint32_t c1v1Loop = CeilDiv(runInfo.actSingleLoopS2Size, BASE_S2_C1_SIZE) - 1;
        if (subLoop == c1v1Loop) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PING + runInfo.loop % DB);
        }
        uint32_t s2CalcSize = BASE_S2_C1_SIZE;
        if (unlikely(subLoop == c1v1Loop)) {
            s2CalcSize = runInfo.actSingleLoopS2Size - c1v1Loop * BASE_S2_C1_SIZE;
        }

        uint32_t actVecMSizeAlign = (runInfo.actVecMSize + 15) >> 4 << 4;

        uint32_t pTensorIdx = (runInfo.loop % DB == 0) ? (subLoop % 4) : (subLoop % 4 + 4); // 4: 一个bank上的p块数
        uint32_t pScaleIdx = runInfo.loop % DB;
        LocalTensor<uint8_t>& outputBuf = PTensor[pTensorIdx];
        LocalTensor<uint8_t>& outputScaleBuf = PscaleTensor[pScaleIdx];
        LocalTensor<half> bmm1ResBuf = mm1ResUBs[subLoop % BUFFER_CNT4];
        LocalTensor<uint8_t> attenMaskUb = attenMaskUB;

        if constexpr (HAS_MASK) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID_MASK_V_MTE2);
            AttenMaskCopyIn(attenMaskUb, runInfo, subLoop, s2CalcSize);
        }

        if (unlikely(runInfo.isFirstS2Loop)) {
            if (likely(!isSkipMask)) {
                ProcessVec1VfHif4<T, INPUT_T, false, HAS_MASK, BASE_S2_C1_SIZE>(
                    v1PResAddr[subLoop % BUFFER_CNT4], softmaxMaxTensorAddr,
                    softmaxGlobalMaxTensorAddr[runInfo.mloop % DB], softmaxMaxUnshiftTensorAddr,
                    softmaxGlobalMaxUnshiftTensorAddr[runInfo.mloop % DB], bmm1ResBuf,
                    softmaxExpMaxTensorAddr[runInfo.loop % DB], vselrIndexesTensor, v1PscaleResAddr[runInfo.loop % DB],
                    actVecMSizeAlign, BASE_S2_C1_SIZE, s2CalcSize, static_cast<T>(pScaleValue), negativeFloatScalar,
                    subLoop, c1v1Loop, attenMaskUb);
            } else {
                // 全可见tile(isSkipMask=true): 不应用mask, 走hasAtten=false模板
                ProcessVec1VfHif4<T, INPUT_T, false, false, BASE_S2_C1_SIZE>(
                    v1PResAddr[subLoop % BUFFER_CNT4], softmaxMaxTensorAddr,
                    softmaxGlobalMaxTensorAddr[runInfo.mloop % DB], softmaxMaxUnshiftTensorAddr,
                    softmaxGlobalMaxUnshiftTensorAddr[runInfo.mloop % DB], bmm1ResBuf,
                    softmaxExpMaxTensorAddr[runInfo.loop % DB], vselrIndexesTensor, v1PscaleResAddr[runInfo.loop % DB],
                    actVecMSizeAlign, BASE_S2_C1_SIZE, s2CalcSize, static_cast<T>(pScaleValue), negativeFloatScalar,
                    subLoop, c1v1Loop, attenMaskUb);
            }
        } else {
            if (likely(!isSkipMask)) {
                ProcessVec1VfHif4<T, INPUT_T, true, HAS_MASK, BASE_S2_C1_SIZE>(
                    v1PResAddr[subLoop % BUFFER_CNT4], softmaxMaxTensorAddr,
                    softmaxGlobalMaxTensorAddr[runInfo.mloop % DB], softmaxMaxUnshiftTensorAddr,
                    softmaxGlobalMaxUnshiftTensorAddr[runInfo.mloop % DB], bmm1ResBuf,
                    softmaxExpMaxTensorAddr[runInfo.loop % DB], vselrIndexesTensor, v1PscaleResAddr[runInfo.loop % DB],
                    actVecMSizeAlign, BASE_S2_C1_SIZE, s2CalcSize, static_cast<T>(pScaleValue), negativeFloatScalar,
                    subLoop, c1v1Loop, attenMaskUb);
            } else {
                ProcessVec1VfHif4<T, INPUT_T, true, false, BASE_S2_C1_SIZE>(
                    v1PResAddr[subLoop % BUFFER_CNT4], softmaxMaxTensorAddr,
                    softmaxGlobalMaxTensorAddr[runInfo.mloop % DB], softmaxMaxUnshiftTensorAddr,
                    softmaxGlobalMaxUnshiftTensorAddr[runInfo.mloop % DB], bmm1ResBuf,
                    softmaxExpMaxTensorAddr[runInfo.loop % DB], vselrIndexesTensor, v1PscaleResAddr[runInfo.loop % DB],
                    actVecMSizeAlign, BASE_S2_C1_SIZE, s2CalcSize, static_cast<T>(pScaleValue), negativeFloatScalar,
                    subLoop, c1v1Loop, attenMaskUb);
            }
        }
        if constexpr (HAS_MASK) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID_MASK_V_MTE2);
        }
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(FLAG_ID_V1_C1_BUFFER0 + subLoop % BUFFER_CNT4); // V1.calc trigger C1.Fix

        //-------------------------Data copy to l1-------------------------
        if (subLoop == c1v1Loop) {
            CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(FLAG_ID_C2_V1_PING + runInfo.loop % DB); // C2.MTE1 trigger V1.MTE3
        }
        // MTE3 P
        SetFlag<HardEvent::V_MTE3>(EVENT_ID_P_V_MTE3_PING + subLoop % DB);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID_P_V_MTE3_PING + subLoop % DB);
        DataCopyParams DataCopyParamsP;
        DataCopyParamsP.blockCount = actVecMSizeAlign; // 64: P_BLOCK_COUNT
        DataCopyParamsP.blockLen = 8;                  // 8: P_BLOCK_LEN
        DataCopyParamsP.srcGap = 24;                   // 24: P_SRC_GAP
        DataCopyParamsP.dstGap = 0;
        DataCopy(outputBuf, v1PRes[subLoop % BUFFER_CNT4], DataCopyParamsP);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PING + subLoop % DB);
        // MTE3 PScale
        uint32_t PSCALE_L1_SIZE = mBaseSize * BASE_K_BMM2 / MXFP_GROUP_SIZE; // 一个C2基本块pscale，64*256/32*1=0.5KB
        static constexpr uint32_t NZ_BLOCK_SIZE = 32;
        if (subLoop == c1v1Loop) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID_PSCALE_V_MTE3_PING + runInfo.loop % DB);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID_PSCALE_V_MTE3_PING + runInfo.loop % DB);
            DataCopyParams DataCopyParamsPscale;
            DataCopyParamsPscale.blockCount = actVecMSizeAlign / 16; // 4: P_BLOCK_COUNT
            DataCopyParamsPscale.blockLen = 1;
            DataCopyParamsPscale.srcGap = 0;
            DataCopyParamsPscale.dstGap = 3; // 3: P_DST_GAP
            for (uint16_t i = 0; i < C2V2_1_C1V1_4; i++) {
                // 512:一个C2基本块pscale=0.5KB, 每个j循环写4个32B块, 4个j填满一个512B块
                for (uint16_t j = 0; j < 4; j++) {
                    DataCopy(outputScaleBuf[PSCALE_L1_SIZE * i + NZ_BLOCK_SIZE * j],
                             v1PscaleRes[runInfo.loop % DB][actVecMSizeAlign * 2 * i], DataCopyParamsPscale);
                }
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PING + runInfo.loop % DB);
            CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(FLAG_ID_V1_C2_PING + runInfo.loop % DB); // V1.MTE3 trigger C2.MTE1
        }
        return;
    }

    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfoX& runInfo, const uint64_t& maxUbAddr,
                                                       LocalTensor<float>& sumUb)
    {
        if (unlikely(runInfo.actVecMSize == 0)) {
            return;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID_V_TO_S);
        WaitFlag<HardEvent::V_S>(EVENT_ID_V_TO_S);
        const uint32_t rows = runInfo.actVecMSize;
        const int64_t calculateSize = static_cast<int64_t>(rows) * QFA_FD_BROADCAST_ELEMENTS;
        const int64_t gmOffset = static_cast<int64_t>(runInfo.faTmpOutWsPos) * mBaseSize * QFA_FD_BROADCAST_ELEMENTS +
                                 static_cast<int64_t>(runInfo.vecMbaseIdx) * QFA_FD_BROADCAST_ELEMENTS;

        // sum partial
        LocalTensor<float> sumOutTensor = sumBrdcstUB;
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_FD_SUM_MTE3_V);
        for (uint32_t i = 0; i < rows; ++i) {
            Duplicate(sumOutTensor[i * QFA_FD_BROADCAST_ELEMENTS], sumUb.GetValue(i), QFA_FD_BROADCAST_ELEMENTS);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID_FD_SUM_MTE3_V);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID_FD_SUM_MTE3_V);
        DataCopy(softmaxFDSumGm[gmOffset], sumOutTensor, calculateSize);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_FD_SUM_MTE3_V);
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(softmaxFDSumGm[gmOffset]);

        // max partial
        LocalTensor<half> maxUb(TPosition::VECCALC, static_cast<uint32_t>(maxUbAddr), mBaseSize);
        LocalTensor<float> maxOutTensor = maxBrdcstUB;
        uint32_t fdMinCheckBits = NEGATIVE_MIN_VALUE_FP32_LN2; // 与 FD 块 CalcMinCheckValue 同一判值
        float fdMinCheck = *((float*)&fdMinCheckBits);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_FD_MAX_MTE3_V);
        for (uint32_t i = 0; i < rows; ++i) {
            float maxVal = static_cast<float>(maxUb.GetValue(i));
            if (sumUb.GetValue(i) == 0.0f) {
                maxVal = fdMinCheck; // 全无效行 (rowSum==0): FD 归并时输出清零
            }
            Duplicate(maxOutTensor[i * QFA_FD_BROADCAST_ELEMENTS], maxVal, QFA_FD_BROADCAST_ELEMENTS);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID_FD_MAX_MTE3_V);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID_FD_MAX_MTE3_V);
        DataCopy(softmaxFDMaxGm[gmOffset], maxOutTensor, calculateSize);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_FD_MAX_MTE3_V);
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(softmaxFDMaxGm[gmOffset]);
    }

    __aicore__ inline void SoftmaxDataCopyOut(RunInfoX runInfo, const uint64_t& maxUb, LocalTensor<float>& sumUb)
    {
        if constexpr (FLASH_DECODE) {
            if (constInfo.enableFlashDecode && runInfo.isS2SplitCore) {
                ComputeLogSumExpAndCopyToGm(runInfo, maxUb, sumUb);
            }
        }
    }

    __aicore__ inline void UpdateMinCheckValue()
    {
        float min = *((float*)&minValue);
        if constexpr (USE_DN) {
            min *= constInfo.scaleValue;
        }
        float tmp = min * INV_LN2;
        // int32_t 范围 [-2147483648, 2147483647]，下限约 -2.1e9
        // 若 tmp 小于 int32 最小值，float 精度丢失，直接原样计算
        if (tmp > -2147483648.0f) {
            min = static_cast<int32_t>(tmp) * LN2;
        } else {
            min = tmp * LN2;
        }
        minValue = static_cast<uint32_t>(*reinterpret_cast<int32_t*>(&min));
    }

    __aicore__ inline void ProcessVec2OnUb(RunInfoX runInfo)
    {
        CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(FLAG_ID_C2_V2); // C2.Fix trigger V2.calc
        int64_t vec2CalcSize = runInfo.actVecMSize * dTemplateAlign64;

        if (unlikely(runInfo.isFirstS2Loop)) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID_V2_MTE3_V);
            DataCopy(v2Res, mm2ResUB, vec2CalcSize);
            DataCopy(rowSumOldUB, rowSumNewUB, (runInfo.actVecMSize + 15) >> 4 << 4);
        } else {
            if (likely(!runInfo.isLastS2Loop)) {
                FlashUpdateNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64>( //  SinnerCnt=1
                    v2ResAddr, mm2ResUB, v2ResAddr, softmaxExpMaxTensorAddr[runInfo.loop % DB], rowSumOldUB,
                    rowSumNewUB, runInfo.actVecMSize, dTemplateAlign64);
            } else {
                FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64>(
                    v2ResAddr, mm2ResUB, v2ResAddr, softmaxExpMaxTensorAddr[runInfo.loop % DB], rowSumOldUB,
                    rowSumNewUB, runInfo.actVecMSize, dTemplateAlign64);
            }
        }
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(FLAG_ID_V2_C2); // V2.calc tigger C2.Fix
        if (unlikely(runInfo.isLastS2Loop)) {
            if (unlikely(runInfo.isFirstS2Loop)) {
                LastDivNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64>(v2ResAddr, v2ResAddr, rowSumOldUB,
                                                                   runInfo.actVecMSize, dTemplateAlign64);
            }
            CopyOutAttentionOut(runInfo, v2Res, 0, runInfo.actVecMSize, runInfo.actMSize); // MTE3
            SoftmaxDataCopyOut(runInfo, softmaxGlobalMaxTensorAddr[runInfo.mloop % DB], rowSumOldUB);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID_V2_MTE3_V);
        }
    }

    __aicore__ inline void Bmm2ResCastAndCopyOut(RunInfoX& runInfo, LocalTensor<float>& vec2ResUb, uint32_t mStartVec,
                                                 uint32_t mDealSize, uint32_t gmDealRowCount)
    {
        LocalTensor<OUTPUT_T> attenOut;
        int64_t dSizeAligned64 = (int64_t)dVTemplateType;

        attenOut.SetAddr(vec2ResUb.address_);
        Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, mDealSize * dSizeAligned64);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID_V2_ATTEN_OUT_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID_V2_ATTEN_OUT_V_MTE3);

        Bmm2DataCopyOutTrans(runInfo, attenOut, mStartVec, mDealSize, gmDealRowCount);
    }

    __aicore__ inline void Bmm2ResForFDCopyOut(const RunInfoX& runInfo, LocalTensor<float>& vec2ResUb,
                                               uint32_t mStartVec, uint32_t mDealSize)
    {
        SetFlag<HardEvent::V_S>(EVENT_ID_V_TO_S);
        WaitFlag<HardEvent::V_S>(EVENT_ID_V_TO_S);
        int64_t dSizeAligned64 = (int64_t)dVTemplateType;
        for (uint32_t i = 0; i < mDealSize; ++i) {
            if (rowSumOldUB.GetValue(i) == 0.0f) {
                Duplicate(vec2ResUb[i * dSizeAligned64], 0.0f, dSizeAligned64);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID_V2_ATTEN_OUT_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID_V2_ATTEN_OUT_V_MTE3);
        uint64_t gmOffset = static_cast<uint64_t>(runInfo.faTmpOutWsPos) * mBaseSize * constInfo.dSizeV +
                            (runInfo.vecMbaseIdx + mStartVec) * constInfo.dSizeV;
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = mDealSize;
        dataCopyParams.blockLen = constInfo.dSizeV * sizeof(float);
        dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) / (AttentionCommon::BYTE_BLOCK / sizeof(float));
        dataCopyParams.dstStride = 0;
        DataCopyPad(accumOutGm[gmOffset], vec2ResUb, dataCopyParams);
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(accumOutGm[gmOffset]);
    }

    __aicore__ inline void CopyOutAttentionOut(RunInfoX runInfo, LocalTensor<float>& vec2ResUb, uint32_t mStartVec,
                                               uint32_t mDealSize, uint32_t gmDealRowCount)
    {
        if constexpr (FLASH_DECODE) {
            if (constInfo.enableFlashDecode && runInfo.isS2SplitCore) {
                Bmm2ResForFDCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize);
            } else {
                Bmm2ResCastAndCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize, gmDealRowCount);
            }
        } else {
            Bmm2ResCastAndCopyOut(runInfo, vec2ResUb, mStartVec, mDealSize, gmDealRowCount);
        }
    }

    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfoX& info, LocalTensor<OUTPUT_T>& attenOutUb,
                                                uint32_t vecMIdx, uint32_t dealRowCount, uint32_t gmDealRowCount)
    {
        // mxfp8 colCount 只能为64或者128，与dDealSize相等
        FaUbTensor<OUTPUT_T> ubTensor{.tensor = attenOutUb, .rowCount = dealRowCount, .colCount = dTemplateAlign64};
        GmCoordGs1Merge gmCoord{.bIdx = info.bIdx,
                                .n2Idx = info.realN2Idx,
                                .gS1Idx = info.gS1Idx + info.vecMbaseIdx + vecMIdx,
                                .dIdx = 0,
                                .gS1DealSize = gmDealRowCount,
                                .dDealSize = (uint32_t)constInfo.dSizeV};
        CopyAttentionOut(ubTensor, gmCoord);
    }

    __aicore__ inline void CopyAttentionOut(FaUbTensor<OUTPUT_T>& ubTensor, GmCoordGs1Merge& gmCoord)
    {
        if constexpr (outLayout == LayOutTypeEnum::LAYOUT_TND) {
            constexpr GmFormat OUT_FORMAT = GmFormat::TNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm;
            outGmTensor.offsetCalculator.Init(constInfo.realN2Size, constInfo.realGSize, constInfo.dSizeV,
                                              *qActSeqLensParser);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_NTD) {
            constexpr GmFormat OUT_FORMAT = GmFormat::NGTD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t, true> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm;
            outGmTensor.offsetCalculator.Init(constInfo.realN2Size, constInfo.realGSize, constInfo.dSizeV,
                                              *qActSeqLensParser);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_BSH) {
            constexpr GmFormat OUT_FORMAT = GmFormat::BSNGD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm;
            outGmTensor.offsetCalculator.Init(constInfo.bSize, constInfo.realN2Size, constInfo.realGSize,
                                              constInfo.s1Size, constInfo.dSizeV, *qActSeqLensParser);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        } else if constexpr (outLayout == LayOutTypeEnum::LAYOUT_BNSD) {
            constexpr GmFormat OUT_FORMAT = GmFormat::BNGSD;
            FaGmTensor<OUTPUT_T, OUT_FORMAT, int32_t> outGmTensor;
            outGmTensor.gmTensor = attentionOutGm;
            outGmTensor.offsetCalculator.Init(constInfo.bSize, constInfo.realN2Size, constInfo.realGSize,
                                              constInfo.s1Size, constInfo.dSizeV, *qActSeqLensParser);
            CopyAttenOutUbToGm<OUTPUT_T, OUT_FORMAT, GetOutUbFormat<layout>()> copyAttenOutUbToGm;
            copyAttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
        }
    }

    __aicore__ inline void ProcessVec2(RunInfoX runInfo)
    {
        ProcessVec2OnUb(runInfo);
        return;
    }

    __aicore__ inline void InitTensors()
    {
        AllocEventID();

        // L1 静态分配 (与cube侧共享物理L1地址, 布局与cube InitTensors一致)
        // bank0
        static constexpr uint32_t BUFFER_NUM0 = 0;
        static constexpr uint32_t BUFFER_NUM1 = 1;
        static constexpr uint32_t BUFFER_NUM2 = 2;
        static constexpr uint32_t BUFFER_NUM3 = 3;
        static constexpr uint32_t BUFFER_NUM4 = 4;
        static constexpr uint32_t BUFFER_NUM5 = 5;
        static constexpr uint32_t BUFFER_NUM6 = 6;
        static constexpr uint32_t BUFFER_NUM7 = 7;

        static constexpr uint32_t KB_UNIT = 1024U;
        static constexpr uint32_t VSELR_IDX_NZ_GROUP = 8;
        static constexpr uint32_t STRIDE_256 = 256;
        static constexpr uint32_t SHIFT_3 = 3;

        PTensor[BUFFER_NUM0] =
            LocalTensor<uint8_t>(TPosition::A1, 149 * KB_UNIT, P_ELEMENT_SIZE); // 149: buffer address
        PTensor[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::A1, 165 * KB_UNIT, P_ELEMENT_SIZE); // 165: buffer address
        PTensor[BUFFER_NUM2] =
            LocalTensor<uint8_t>(TPosition::A1, 181 * KB_UNIT, P_ELEMENT_SIZE); // 181: buffer address
        PTensor[BUFFER_NUM3] =
            LocalTensor<uint8_t>(TPosition::A1, 197 * KB_UNIT, P_ELEMENT_SIZE); // 197: buffer address
        PscaleTensor[BUFFER_NUM0] =
            LocalTensor<uint8_t>(TPosition::A1, 213 * KB_UNIT, Pscale_L1_ELEMENT_SIZE); // 213: buffer address
        // bank1 (偏移256K,即bank1起始)
        constexpr uint32_t BANK1_OFFSET = 256 * KB_UNIT; // 256: buffer address
        PTensor[BUFFER_NUM4] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 149 * KB_UNIT, P_ELEMENT_SIZE); // 149: buffer address
        PTensor[BUFFER_NUM5] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 165 * KB_UNIT, P_ELEMENT_SIZE); // 165: buffer address
        PTensor[BUFFER_NUM6] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 181 * KB_UNIT, P_ELEMENT_SIZE); // 181: buffer address
        PTensor[BUFFER_NUM7] =
            LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 197 * KB_UNIT, P_ELEMENT_SIZE); // 197: buffer address
        PscaleTensor[BUFFER_NUM1] = LocalTensor<uint8_t>(TPosition::A1, BANK1_OFFSET + 213 * KB_UNIT,
                                                         Pscale_L1_ELEMENT_SIZE); // 213: buffer address

        // UB 静态分配 (与cube侧共享物理UB地址, 布局与原InitMMResBuf一致)
        // cube fixpipe输出 (vec读)
        mm1ResUBs[BUFFER_NUM0] =
            LocalTensor<half>(TPosition::VECCALC, 0, mBaseSize * BASE_S2_C1_SIZE); // 0: buffer address
        mm1ResUBs[BUFFER_NUM1] =
            LocalTensor<half>(TPosition::VECCALC, 512, mBaseSize * BASE_S2_C1_SIZE); // 512: 解bank冲突交错偏移(B)
        mm1ResUBs[BUFFER_NUM2] = LocalTensor<half>(TPosition::VECCALC, 64 * KB_UNIT,
                                                   mBaseSize * BASE_S2_C1_SIZE); // 64: buffer address
        mm1ResUBs[BUFFER_NUM3] = LocalTensor<half>(TPosition::VECCALC, 64 * KB_UNIT + 512,
                                                   mBaseSize * BASE_S2_C1_SIZE);                  // 64: buffer address
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, 192 * KB_UNIT, Mm2Res_UB_ELEMENT_SIZE); // 192: buffer address
        rowSumOldUB =
            LocalTensor<float>(TPosition::VECCALC, 269 * KB_UNIT, SumOld_UB_ELEMENT_SIZE); // 269: buffer address
        rowSumNewUB = LocalTensor<float>(TPosition::VECCALC, 270 * KB_UNIT,
                                         SumNew_UB_ELEMENT_SIZE); // 270: buffer address, 与cube侧rowSumNewUB同址

        // vec自身UB
        // P (v1PRes)
        v1PRes[BUFFER_NUM0] =
            LocalTensor<uint8_t>(TPosition::VECCALC, 128 * KB_UNIT, P_ELEMENT_SIZE); // 128: buffer address
        v1PRes[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::VECCALC, 128 * KB_UNIT + STRIDE_256, P_ELEMENT_SIZE); // 128: buffer address
        v1PRes[BUFFER_NUM2] = LocalTensor<uint8_t>(TPosition::VECCALC, 128 * KB_UNIT + STRIDE_256 * 2,
                                                   P_ELEMENT_SIZE); // 128: buffer address
        v1PRes[BUFFER_NUM3] = LocalTensor<uint8_t>(TPosition::VECCALC, 128 * KB_UNIT + STRIDE_256 * 3,
                                                   P_ELEMENT_SIZE); // 128: buffer address
        v1PResAddr[BUFFER_NUM0] = 128 * KB_UNIT;                    // 128: buffer address
        v1PResAddr[BUFFER_NUM1] = 128 * KB_UNIT + STRIDE_256;       // 128: buffer address
        v1PResAddr[BUFFER_NUM2] = 128 * KB_UNIT + STRIDE_256 * 2;   // 128: buffer address
        v1PResAddr[BUFFER_NUM3] = 128 * KB_UNIT + STRIDE_256 * 3;   // 128: buffer address

        // Pscale
        v1PscaleRes[BUFFER_NUM0] =
            LocalTensor<uint8_t>(TPosition::VECCALC, 265 * KB_UNIT, Pscale_UB_ELEMENT_SIZE); // 265: buffer address
        v1PscaleRes[BUFFER_NUM1] =
            LocalTensor<uint8_t>(TPosition::VECCALC, 267 * KB_UNIT, Pscale_UB_ELEMENT_SIZE); // 267: buffer address
        v1PscaleResAddr[BUFFER_NUM0] = 265 * KB_UNIT;                                        // 265: buffer address
        v1PscaleResAddr[BUFFER_NUM1] = 267 * KB_UNIT;                                        // 267: buffer address
        // max
        softmaxMaxTensorAddr = 261 * KB_UNIT; // 261: buffer address
        // globalmax
        softmaxGlobalMaxTensorAddr[BUFFER_NUM0] = 264 * KB_UNIT;              // 264: buffer address
        softmaxGlobalMaxTensorAddr[BUFFER_NUM1] = 264 * KB_UNIT + STRIDE_256; // 264: buffer address
        // exp max
        softmaxExpMaxTensorAddr[BUFFER_NUM0] = 263 * KB_UNIT;              // 263: buffer address
        softmaxExpMaxTensorAddr[BUFFER_NUM1] = 263 * KB_UNIT + STRIDE_256; // 263: buffer address
        // unshifted max (pscale/exp_max 用)
        softmaxMaxUnshiftTensorAddr = 273 * KB_UNIT;                                 // 273: buffer address
        softmaxGlobalMaxUnshiftTensorAddr[BUFFER_NUM0] = 277 * KB_UNIT;              // 277: buffer address
        softmaxGlobalMaxUnshiftTensorAddr[BUFFER_NUM1] = 277 * KB_UNIT + STRIDE_256; // 277.25: buffer address
        // v2Res
        v2Res = LocalTensor<float>(TPosition::VECCALC, 224 * KB_UNIT, V2Res_UB_ELEMENT_SIZE); // 224: buffer address
        v2ResAddr = 224 * KB_UNIT;                                                            // 224: buffer address
        // vselrIndexes
        vselrIndexesTensor =
            LocalTensor<uint8_t>(TPosition::VECCALC, 260 * KB_UNIT, VselrIdx_SIZE); // 260: buffer address
        for (int i = 0; i < VSELR_IDX_NZ_GROUP; i++) {
            for (int j = 0; j < (VselrIdx_SIZE >> SHIFT_3); j++) {
                vselrIndexesTensor.SetValue(i * (VselrIdx_SIZE >> SHIFT_3) + j, i + (j << SHIFT_3));
            }
        }
        if constexpr (HAS_MASK) {
            attenMaskUB = LocalTensor<uint8_t>(TPosition::VECCALC, 278 * KB_UNIT, mBaseSize * BASE_S2_C1_SIZE);
        }
        if constexpr (FLASH_DECODE) {
            static_assert(mBaseSize * dTemplateAlign64 * sizeof(float) <= 32U * 1024U,
                          "FD brdcst slot overlaps v2Res region");
            static constexpr uint32_t FD_BRDCT_BASE = 256U * 1024U; // 256: V2Res(224K)+32K 后
            sumBrdcstUB = LocalTensor<float>(TPosition::VECCALC, FD_BRDCT_BASE, mBaseSize * EIGHT);
            maxBrdcstUB = LocalTensor<float>(TPosition::VECCALC, FD_BRDCT_BASE + mBaseSize * EIGHT * sizeof(float),
                                             mBaseSize * EIGHT);
        }
    }

    __aicore__ inline float GetPScaleValue() const
    {
        return pScaleValue;
    }

    __aicore__ inline void ReleaseTensors()
    {
        FreeEventID();
    }

    __aicore__ inline void AllocEventID()
    {
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(FLAG_ID_V1_C1_BUFFER0);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(FLAG_ID_V1_C1_BUFFER1);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(FLAG_ID_V1_C1_BUFFER2);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(FLAG_ID_V1_C1_BUFFER3);
        CrossCoreSetFlag<SYNC_MODE, PIPE_V>(FLAG_ID_V2_C2); // V2.calc trigger C2.Fix

        SetFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PING);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PONG);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PING);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PONG);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_V2_MTE3_V);
        if constexpr (HAS_MASK) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID_MASK_V_MTE2);
        }
        if constexpr (FLASH_DECODE) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID_FD_SUM_MTE3_V);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID_FD_MAX_MTE3_V);
        }
    }

    __aicore__ inline void FreeEventID()
    {
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(FLAG_ID_C2_V1_PING); // C2.MTE1 trigger V1.MTE3
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(FLAG_ID_C2_V1_PONG);

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PING);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PONG);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PING);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PONG);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_V2_MTE3_V);
        if constexpr (HAS_MASK) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID_MASK_V_MTE2);
        }
        if constexpr (FLASH_DECODE) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID_FD_SUM_MTE3_V);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID_FD_MAX_MTE3_V);
        }
    }

    __aicore__ inline void RetireEventsForFd()
    {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PING);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PONG);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PING);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PONG);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID_V2_MTE3_V);
        if constexpr (HAS_MASK) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID_MASK_V_MTE2);
        }
        if constexpr (FLASH_DECODE) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID_FD_SUM_MTE3_V);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID_FD_MAX_MTE3_V);
        }
    }

    __aicore__ inline void RestoreEventsForFd()
    {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PING);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_P_MTE3_V_PONG);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PING);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_PSCALE_MTE3_V_PONG);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID_V2_MTE3_V);
        if constexpr (HAS_MASK) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID_MASK_V_MTE2);
        }
        if constexpr (FLASH_DECODE) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID_FD_SUM_MTE3_V);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID_FD_MAX_MTE3_V);
        }
    }
};

template <typename INPUT_T, typename T, typename OUTPUT_T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          LayOutTypeEnum outLayout = LayOutTypeEnum::None, S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, bool hasAtten = false, uint8_t KvLayoutType = 0,
          bool isFd = false, bool useDn = false>
class QuantFlashAttnBlockVecHifp4NdDummy {
public:
    static constexpr bool HAS_MASK = hasAtten;
    static constexpr bool FLASH_DECODE = isFd;
    using OUT_T = OUTPUT_T;
    using ConstInfoX = ConstInfo_t;
    __aicore__ inline QuantFlashAttnBlockVecHifp4NdDummy(ConstInfoX& constInfo){};
};
} // namespace BaseApi
#endif // QUANT_FLASH_ATTN_BLOCK_VEC_HIFP4_ND_H_
