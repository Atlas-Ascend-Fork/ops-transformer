/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_BLOCK_CUBE_BUFFERS_H_
#define FLASH_ATTENTION_SCORE_GRAD_BLOCK_CUBE_BUFFERS_H_

namespace FagBaseApi {

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline FAGBlockCube<TEMPLATE_ARGS>::~FAGBlockCube() {}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool FAGBlockCube<TEMPLATE_ARGS>::IsDqkvSplitNEnabled(uint32_t s1Size, uint32_t s2Size)
{
    if constexpr ((SPLIT_AXIS != BN2GS1S2 && SPLIT_AXIS != BN2S2) || IS_ROPE) {
        return false;
    } else if constexpr (IS_FP32_INPUT) {
        return HEAD_DIM_ALIGN > static_cast<uint32_t>(DTemplateType::Aligned256);
    } else if constexpr (HEAD_DIM_ALIGN < static_cast<uint32_t>(DTemplateType::Aligned192)) {
        return false;
    } else if constexpr (HEAD_DIM_ALIGN == static_cast<uint32_t>(DTemplateType::Aligned192)) {
        return !isDkvL0CResidentForD192Dv128;
    } else if constexpr (HEAD_DIM_ALIGN > static_cast<uint32_t>(DTemplateType::Aligned256)) {
        return true;
    } else {
        return s1Size > static_cast<uint32_t>(S1TemplateType::Aligned64) &&
               s2Size > static_cast<uint32_t>(S2TemplateType::Aligned64);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool FAGBlockCube<TEMPLATE_ARGS>::IsDvSplitNEnabled(uint32_t s1Size, uint32_t s2Size)
{
    if constexpr (IS_DV_RESIDENT_L0C) {
        return false;
    } else {
        return IsDqkvSplitNEnabled(s1Size, s2Size);
    }
}

TEMPLATES_DEF_NO_DEFAULT
constexpr bool FAGBlockCube<TEMPLATE_ARGS>::NeedLockL1EachNLoop()
{
    return HEAD_DIM_ALIGN > static_cast<uint32_t>(DTemplateType::Aligned256) || IS_FP32_D_EXCEED_256;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline MutexBuffer<BufferType::L0C> FAGBlockCube<TEMPLATE_ARGS>::GetMmL0CBuffer()
{
    if constexpr (IS_DKV_RESIDENT_L0C) {
        return mm1Mm2Mm3L0CBuf.Get();
    } else {
        if (isDkvL0CResidentForD192Dv128) {
            return mm1Mm2Mm3L0CSpecialBuf.Get();
        } else if (isDvL0CResidentForD192ToD256) {
            return partHeadDimCommonL0CBuf.Get();
        } else {
            return commonl0CBuf.Get();
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline MutexBuffer<BufferType::L0C> FAGBlockCube<TEMPLATE_ARGS>::GetDkL0CBuffer()
{
    if constexpr (IS_DKV_RESIDENT_L0C) {
        return dkL0CBuf.Get();
    } else {
        if (isDkvL0CResidentForD192Dv128) {
            return dkL0CSpecialBuf.Get();
        } else if (isDvL0CResidentForD192ToD256) {
            return partHeadDimCommonL0CBuf.Get();
        } else {
            return commonl0CBuf.Get();
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline MutexBuffer<BufferType::L0C> FAGBlockCube<TEMPLATE_ARGS>::GetDvL0CBuffer()
{
    if constexpr (IS_DKV_RESIDENT_L0C) {
        return dvL0CBuf.Get();
    } else {
        if (isDkvL0CResidentForD192Dv128) {
            return dvL0CSpecialBuf.Get();
        } else if (isDvL0CResidentForD192ToD256) {
            return dvL0CResidentBuf.Get();
        } else {
            return commonl0CBuf.Get();
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCube<TEMPLATE_ARGS>::SetCubeBlockParams(TPipe* pipe, FagTilingType tilingData,
                                                                       MutexBufferManager<BufferType::L1>* l1BuffMgr)
{
    this->pipe = pipe;
    this->tilingData = tilingData;
    this->l1BufferManagerPtr = l1BuffMgr;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCube<TEMPLATE_ARGS>::InitGlobalBuffer(GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                                                     GM_ADDR dy, GM_ADDR queryRope, GM_ADDR keyRope,
                                                                     GM_ADDR dq, GM_ADDR dk, GM_ADDR dv,
                                                                     GM_ADDR workspace)
{
    queryGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)query);
    keyGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)key);
    valueGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)value);
    dyGm.SetGlobalBuffer((__gm__ OUTDTYPE*)dy);
    queryRopeGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)queryRope);
    keyRopeGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)keyRope);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCube<TEMPLATE_ARGS>::InitL1Buffers()
{
    // init l1 buffer
    if constexpr (IS_L1_REUSE || IS_L1_PRELOAD) {
        if constexpr (IS_ROPE) {
            // rope场景mm1 headDim固定为128
            dYL1Buf.Init(*l1BufferManagerPtr, CUBE_BASEM * ROPE_D_128 * sizeof(INPUT_TYPE));
            vL1Buf.Init(*l1BufferManagerPtr, CUBE_BASEN * ROPE_D_128 * sizeof(INPUT_TYPE));
        } else {
            dYL1Buf.Init(*l1BufferManagerPtr, CUBE_BASEM * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
            vL1Buf.Init(*l1BufferManagerPtr, CUBE_BASEN * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
        }
        qL1Buf.Init(*l1BufferManagerPtr, CUBE_BASEM * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
        kL1Buf.Init(*l1BufferManagerPtr, CUBE_BASEN * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
    } else {
        if constexpr (IS_FP32_D_EXCEED_256) {
            fp32L1Buf1.Init(*l1BufferManagerPtr, CUBE_BASEM * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
            fp32L1Buf2.Init(*l1BufferManagerPtr, CUBE_BASEN * SPLIT_BASE_D * sizeof(INPUT_TYPE));
        } else {
            commonL1Buf.Init(*l1BufferManagerPtr, CUBE_BASEM * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCube<TEMPLATE_ARGS>::InitL0CBuffers()
{
    // init l0c buffer
    l0cBufferManager.Init(pipe, L0C_MAX_SIZE); // 256 * 1024
    if constexpr (IS_DKV_RESIDENT_L0C) {
        mm1Mm2Mm3L0CBuf.Init(l0cBufferManager, CUBE_BASEN > HEAD_DIM_ALIGN ?
                                                   CUBE_BASEM * CUBE_BASEN * sizeof(float) :
                                                   CUBE_BASEM * HEAD_DIM_ALIGN * sizeof(float));
        dkL0CBuf.Init(l0cBufferManager, CUBE_BASEN * HEAD_DIM_ALIGN * sizeof(float));
        dvL0CBuf.Init(l0cBufferManager, CUBE_BASEN * HEAD_DIM_ALIGN * sizeof(float));
    } else {
        if (isDkvL0CResidentForD192Dv128) {
            mm1Mm2Mm3L0CSpecialBuf.Init(
                l0cBufferManager,
                CUBE_BASEM * static_cast<uint16_t>(DTemplateType::Aligned192) * sizeof(float)); // 98304
            dkL0CSpecialBuf.Init(l0cBufferManager, CUBE_BASEN * static_cast<uint16_t>(DTemplateType::Aligned192) *
                                                       sizeof(float)); // 98304
            dvL0CSpecialBuf.Init(l0cBufferManager, CUBE_BASEN * static_cast<uint16_t>(DTemplateType::Aligned128) *
                                                       sizeof(float)); // 65536
        } else if (isDvL0CResidentForD192ToD256) {
            partHeadDimCommonL0CBuf.Init(l0cBufferManager, CUBE_BASEM * CUBE_BASEN * sizeof(float));
            dvL0CResidentBuf.Init(l0cBufferManager, CUBE_BASEN * HEAD_DIM_ALIGN * sizeof(float));
        } else {
            if constexpr (HEAD_DIM_ALIGN <= static_cast<uint16_t>(DTemplateType::Aligned256)) {
                commonl0CBuf.Init(l0cBufferManager, L0C_MAX_SIZE / NUM_TWO);
            } else {
                commonl0CBuf.Init(l0cBufferManager, L0C_MAX_SIZE);
            }
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCube<TEMPLATE_ARGS>::InitCubeBuffer(FagConstInfo& constInfo)
{
    isDkvL0CResidentForD192Dv128 =
        !IS_FP32_INPUT && ((SPLIT_AXIS == BN2GS1S2 || SPLIT_AXIS == BN2S2) &&
                           (HEAD_DIM_ALIGN == static_cast<uint32_t>(DTemplateType::Aligned192) &&
                            constInfo.commonConstInfo.dSizeV <= static_cast<uint32_t>(DTemplateType::Aligned128))) ||
        IS_ROPE;
    isDvL0CResidentForD192ToD256 =
        IS_DV_RESIDENT_L0C && !isDkvL0CResidentForD192Dv128 &&
        IsDqkvSplitNEnabled(constInfo.commonConstInfo.s1Size, constInfo.commonConstInfo.s2Size);

    InitL1Buffers();

    // init l0a l0b buffer
    l0aBufferManager.Init(pipe, L0_MAX_SIZE);
    l0bBufferManager.Init(pipe, L0_MAX_SIZE);
    l0aBuf.Init(l0aBufferManager, L0_SINGLE_BUFFER_SIZE);
    l0bBuf.Init(l0bBufferManager, L0_SINGLE_BUFFER_SIZE);

    InitL0CBuffers();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCube<TEMPLATE_ARGS>::UnInitCubeBuffer()
{
    // uninit l0c buffer
    if constexpr (IS_DKV_RESIDENT_L0C) {
        mm1Mm2Mm3L0CBuf.Uninit(l0cBufferManager);
        dkL0CBuf.Uninit(l0cBufferManager);
        dvL0CBuf.Uninit(l0cBufferManager);
    } else {
        if (isDkvL0CResidentForD192Dv128) {
            mm1Mm2Mm3L0CSpecialBuf.Uninit(l0cBufferManager);
            dkL0CSpecialBuf.Uninit(l0cBufferManager);
            dvL0CSpecialBuf.Uninit(l0cBufferManager);
        } else if (isDvL0CResidentForD192ToD256) {
            partHeadDimCommonL0CBuf.Uninit(l0cBufferManager);
            dvL0CResidentBuf.Uninit(l0cBufferManager);
        } else {
            commonl0CBuf.Uninit(l0cBufferManager);
        }
    }

    // uninit l0a l0b buffer
    l0aBuf.Uninit(l0aBufferManager);
    l0bBuf.Uninit(l0bBufferManager);

    // uninit l1 buffer
    if constexpr (IS_L1_REUSE || IS_L1_PRELOAD) {
        dYL1Buf.Uninit(*l1BufferManagerPtr);
        vL1Buf.Uninit(*l1BufferManagerPtr);
        qL1Buf.Uninit(*l1BufferManagerPtr);
        kL1Buf.Uninit(*l1BufferManagerPtr);
    } else {
        if constexpr (IS_FP32_D_EXCEED_256) {
            fp32L1Buf1.Uninit(*l1BufferManagerPtr);
            fp32L1Buf2.Uninit(*l1BufferManagerPtr);
        } else {
            commonL1Buf.Uninit(*l1BufferManagerPtr);
        }
    }
}

} // namespace FagBaseApi

#endif // FLASH_ATTENTION_SCORE_GRAD_BLOCK_CUBE_BUFFERS_H_
