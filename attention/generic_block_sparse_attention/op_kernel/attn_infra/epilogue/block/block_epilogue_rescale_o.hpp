/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BLOCK_EPILOGUE_RESCALE_O_HPP
#define BLOCK_EPILOGUE_RESCALE_O_HPP

#include <limits>
#include "../../../attn_infra/gbsa_base_defs.hpp"
#include "../../../attn_infra/arch/gbsa_resource.hpp"
#include "../../../attn_infra/epilogue/gbsa_epilogue_dispatch_policy.hpp"
#include "../../../attn_infra/epilogue/tile_common/gbsa_epilogue_tile_copy.hpp"
#include "../../../attn_infra/gbsa_gemm_coord.hpp"
#include "../../../attn_infra/gbsa_matrix_coord.hpp"

namespace NpuArch::Epilogue::Block {

template <class OutputType_, class InputType_, class UpdateType_, class LseType_, LseMode LSE_MODE_>
class BlockEpilogue<EpilogueAtlasA2RescaleO<LSE_MODE_, float>, OutputType_, InputType_, UpdateType_, LseType_> {
public:
    // Type aliases
    using DispatchPolicy = EpilogueAtlasA2RescaleO<LSE_MODE_, float>;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using ElementOutput = typename OutputType_::Element;
    using ElementInput = typename InputType_::Element;
    using ElementUpdate = typename UpdateType_::Element;
    using ElementLse = typename LseType_::Element;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = typename InputType_::Layout;
    using LayoutUpdate = typename UpdateType_::Layout;
    using LayoutLse = typename LseType_::Layout;

    static constexpr LseMode LSE_MODE = DispatchPolicy::LSE_MODE;

    static constexpr uint32_t HALF_ELENUM_PER_BLK = 16;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t HALF_ELENUM_PER_VECCALC = 128;
    static constexpr uint32_t FLOAT_ELENUM_PER_VECCALC = 64;
    static constexpr uint32_t HALF_ELENUM_PER_LINE = 256;
    static constexpr uint32_t FLOAT_ELENUM_PER_LINE = 128;
    static constexpr uint32_t MULTIPLIER = 2;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t UB_UINT8_VECTOR_SIZE = 1024;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 16384;
    static constexpr uint32_t HALF_DM_UB_SIZE = 64;
    static constexpr uint32_t HALF_LL_UB_SIZE = 256;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t NUM4 = 4;
    static constexpr uint32_t MAX_UB_O_ELEM_NUM = 8192;
    static constexpr uint32_t MAX_ROW_NUM_SUB_CORE = 256;
    static constexpr uint32_t SIZE_OF_16BIT = 2;
    static constexpr float L1_EMPTY_LSE = -3.402823466e+38F;
    // Scratch layout inside tvUbTensor (9 KiB = 2304 floats) during L1 2-way merge:
    // [0..256) accLse, [256..512) curLse, [512..768) wAcc, [768..1024) wCur,
    // [1024..1088) maxLse, [1088..1152) sum, [1152..1216) zero, [1216..1280) empty.
    static constexpr uint32_t L1_ACC_LSE_OFF = 0U;
    static constexpr uint32_t L1_CUR_LSE_OFF = MAX_ROW_NUM_SUB_CORE;
    static constexpr uint32_t L1_W_ACC_OFF = 2U * MAX_ROW_NUM_SUB_CORE;
    static constexpr uint32_t L1_W_CUR_OFF = 3U * MAX_ROW_NUM_SUB_CORE;
    static constexpr uint32_t L1_MAX_LSE_OFF = 4U * MAX_ROW_NUM_SUB_CORE;
    static constexpr uint32_t L1_SUM_OFF = L1_MAX_LSE_OFF + FLOAT_VECTOR_SIZE;
    static constexpr uint32_t L1_ZERO_OFF = L1_SUM_OFF + FLOAT_VECTOR_SIZE;
    static constexpr uint32_t L1_EMPTY_OFF = L1_ZERO_OFF + FLOAT_VECTOR_SIZE;

    __aicore__ inline BlockEpilogue(Arch::Resource<ArchTag>& resource)
    {
        // Allocate UB space
        constexpr uint32_t LO_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t GO_UB_TENSOR_OFFSET = 8 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE;

        constexpr uint32_t HM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 10 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 12 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t LSE_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 12 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t DM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 13 * UB_UINT8_VECTOR_SIZE;

        loUbTensor = resource.ubBuf.template GetBufferByByte<float>(LO_UB_TENSOR_OFFSET);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(GL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);
        goUbTensor16 = resource.ubBuf.template GetBufferByByte<ElementOutput>(GO_UB_TENSOR_OFFSET);
        goUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(GO_UB_TENSOR_OFFSET);
        hmUbTensor = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
        lse32_ubuf_tensor = resource.ubBuf.template GetBufferByByte<float>(LSE_UB_TENSOR_OFFSET);
    }

    __aicore__ inline ~BlockEpilogue() {}

    __aicore__ inline void SetMask(int32_t len)
    {
        uint64_t mask = 0;
        uint64_t one = 1;
        uint64_t temp = static_cast<uint64_t>(len) % static_cast<uint64_t>(FLOAT_VECTOR_SIZE);
        for (uint64_t i = 0; i < temp; i++) {
            mask |= one << i;
        }

        if (len == VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

    __aicore__ inline void SetHeadStrides(uint64_t outputStride, uint64_t lseStride)
    {
        outputHeadStride_ = outputStride;
        lseHeadStride_ = lseStride;
    }

    __aicore__ inline void CopyOToGm(AscendC::GlobalTensor<ElementOutput> gOutput, uint32_t proTokenIdx,
                                     uint32_t proTokenNum, uint32_t epiTokenNum, uint32_t integralHeadNum,
                                     uint32_t qSThisSubBlock, uint32_t embed, uint32_t embedRound, uint32_t oHiddenSize)
    {
        uint64_t innerOGmOffset = 0;
        uint32_t innerGOUbOffset = 0;
        if (outputHeadStride_ == 0U) {
            outputHeadStride_ = embed;
        }
        // UB-to-GM srcStride is in 32-byte blocks. embedRound is block-aligned;
        // integer division excludes the row padding already consumed by DMA.
        const uint32_t srcGap = (embedRound - embed) / (32U / sizeof(ElementOutput));
        if (proTokenNum != 0U) {
            AscendC::DataCopyPad(gOutput[innerOGmOffset + static_cast<uint64_t>(proTokenIdx) * oHiddenSize],
                                 goUbTensor16[innerGOUbOffset],
                                 AscendC::DataCopyExtParams(proTokenNum, embed * SIZE_OF_16BIT, srcGap,
                                                            (oHiddenSize - embed) * SIZE_OF_16BIT, 0));
            innerOGmOffset += outputHeadStride_;
            innerGOUbOffset += proTokenNum * embedRound;
        }
        for (uint32_t qN_idx = 0; qN_idx < integralHeadNum; qN_idx++) {
            AscendC::DataCopyPad(gOutput[innerOGmOffset], goUbTensor16[innerGOUbOffset],
                                 AscendC::DataCopyExtParams(qSThisSubBlock, embed * SIZE_OF_16BIT, srcGap,
                                                            (oHiddenSize - embed) * SIZE_OF_16BIT, 0));
            innerOGmOffset += outputHeadStride_;
            innerGOUbOffset += qSThisSubBlock * embedRound;
        }
        if (epiTokenNum != 0U) {
            AscendC::DataCopyPad(gOutput[innerOGmOffset], goUbTensor16[innerGOUbOffset],
                                 AscendC::DataCopyExtParams(epiTokenNum, embed * SIZE_OF_16BIT, srcGap,
                                                            (oHiddenSize - embed) * SIZE_OF_16BIT, 0));
        }
    }

    // The union pipeline computes rows in [token][GQA head] order.
    __aicore__ inline void SetUnionRowStrides(uint32_t heads, uint64_t oTokenStride, uint64_t lseTokenStride)
    {
        unionHeads_ = heads;
        unionOTokenStride_ = oTokenStride;
        unionLseTokenStride_ = lseTokenStride;
    }

    __aicore__ inline uint64_t UnionRowOffset(uint32_t row, uint64_t tokenStride, uint64_t headStride) const
    {
        return row / unionHeads_ * tokenStride + row % unionHeads_ * headStride;
    }

    // Pure Arch22 Vector-API 2-way online-softmax merge weights and updated LSE in FP32.
    // ProcessL1 only runs for non-empty chunks (curLse is always valid, so s = ta + tc >= 1).
    __aicore__ inline void PrepareL1MergeWeightsArch22(uint32_t rowOffsetLoop, uint32_t curRowNum,
                                                       uint32_t curRowNumRound)
    {
        auto accLseUb = tvUbTensor[L1_ACC_LSE_OFF];
        auto curLseUb = tvUbTensor[L1_CUR_LSE_OFF];
        auto wAccUb = tvUbTensor[L1_W_ACC_OFF];
        auto wCurUb = tvUbTensor[L1_W_CUR_OFF];
        auto maxLseUb = tvUbTensor[L1_MAX_LSE_OFF];
        auto sumUb = tvUbTensor[L1_SUM_OFF];
        auto zeroUb = tvUbTensor[L1_ZERO_OFF];
        auto emptyUb = tvUbTensor[L1_EMPTY_OFF];

        AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        const AscendC::BinaryRepeatParams unitBinParams(1U, 1U, 1U, 8U, 8U, 8U);

        for (uint32_t off = 0U; off < curRowNum; off += FLOAT_VECTOR_SIZE) {
            const uint32_t chunkRows = AscendC::Std::min(FLOAT_VECTOR_SIZE, curRowNum - off);
            const uint32_t chunkRound = RoundUp(chunkRows, FLOAT_BLOCK_SIZE);
            auto a = accLseUb[off];
            auto c = curLseUb[off];
            auto wa = wAccUb[off];
            auto wc = wCurUb[off];

            if (chunkRound < FLOAT_VECTOR_SIZE) {
                AscendC::Duplicate(a[chunkRound], L1_EMPTY_LSE, FLOAT_VECTOR_SIZE - chunkRound);
                AscendC::Duplicate(c[chunkRound], 0.0f, FLOAT_VECTOR_SIZE - chunkRound);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // m = max(a, c); ta = (a > L1_EMPTY_LSE) ? exp(a - m) : 0.0f; tc = exp(c - m).
            AscendC::Max(maxLseUb, a, c, FLOAT_VECTOR_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(wa, a, maxLseUb, FLOAT_VECTOR_SIZE);
            AscendC::Sub(wc, c, maxLseUb, FLOAT_VECTOR_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(wa, wa, FLOAT_VECTOR_SIZE);
            AscendC::Exp(wc, wc, FLOAT_VECTOR_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare<float, false>(a, emptyUb, AscendC::CMPMODE::GT, uint64_t{FLOAT_VECTOR_SIZE},
                                           unitBinParams);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select<float, AscendC::SELMODE::VSEL_CMPMASK_SPR>(wa, wa, zeroUb, 1U, unitBinParams);
            AscendC::PipeBarrier<PIPE_V>();

            // s = ta + tc >= 1.0f; newLse = ln(s) + m; wAcc = ta / s; wCur = tc / s.
            AscendC::Add(sumUb, wa, wc, FLOAT_VECTOR_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(c, sumUb, FLOAT_VECTOR_SIZE);
            AscendC::Div(wa, wa, sumUb, FLOAT_VECTOR_SIZE);
            AscendC::Div(wc, wc, sumUb, FLOAT_VECTOR_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(c, c, maxLseUb, FLOAT_VECTOR_SIZE);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Write merged newLse into lse32_ubuf_tensor[rowOffsetLoop..rowOffsetLoop+curRowNumRound) only,
        // preserving glUbTensor[nextRowLoop] when rowLoop > 1.
        AscendC::Adds(lse32_ubuf_tensor[rowOffsetLoop], curLseUb, 0.0f, curRowNumRound);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    }

    template <bool IS_FD, bool IS_L1 = false>
    __aicore__ inline void SubCoreCompute(
        AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
        AscendC::GlobalTensor<ElementUpdate> gUpdate, AscendC::GlobalTensor<ElementLse> gLse,
        const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, const LayoutUpdate& layoutUpdate,
        const LayoutLse& layoutLse, uint32_t qNThisSubBlock, uint32_t qSThisSubBlock, uint32_t totalRowNum,
        uint32_t isFirstStackTile, uint32_t isLastStackTile, uint32_t curStackTileMod, uint32_t needRowLoop,
        uint32_t isLastRowLoop, uint32_t rowOffsetLoop, uint32_t proTokenIdx, uint32_t proTokenNum,
        uint32_t epiTokenNum, uint32_t integralHeadNum, AscendC::GlobalTensor<float>& gPartialO,
        AscendC::GlobalTensor<float>& gPartialLse, uint32_t fdTaskId, uint32_t groupRowOffset, uint32_t groupSize,
        uint32_t fdLseSubStride, bool l1WriteFinal = false)
    {
        uint32_t curRowNum = layoutInput.shape(0);
        uint32_t embed = layoutInput.shape(1);
        uint32_t embedRound = layoutInput.stride(0);
        uint32_t curRowNumRound = RoundUp(curRowNum, FLOAT_BLOCK_SIZE);
        uint32_t qSBlockSize = layoutOutput.shape(0);
        uint32_t oHiddenSize = layoutOutput.shape(1);
        uint32_t stride = layoutLse.shape(1); // stride for lse copy out
        uint32_t dmUbOffsetCurStackTile = curStackTileMod * MAX_ROW_NUM_SUB_CORE + rowOffsetLoop;

        if (!isFirstStackTile) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::DataCopy(loUbTensor, gInput,
                              AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        if (!isFirstStackTile) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                          dmUbTensor[dmUbOffsetCurStackTile].ReinterpretCast<uint32_t>(),
                          curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            if (needRowLoop) {
                AscendC::DataCopy(goUbTensor32, gUpdate,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            // *** go = go * dm_block
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
                AscendC::Mul<float, false>(goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                           curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
            }
            if (embed % FLOAT_VECTOR_SIZE > 0) {
                SetMask(embed % FLOAT_VECTOR_SIZE);
                AscendC::Mul<float, false>(goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor,
                                           (uint64_t)0, curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            // *** go = lo + go
            AscendC::Add<float, false>(goUbTensor32, goUbTensor32, loUbTensor, (uint64_t)0,
                                       (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        } else {
            // *** go = lo
            AscendC::DataCopy(goUbTensor32, gInput,
                              AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }

        if (isLastStackTile) {
            // *** gl_block = expand_to_block(gl), 存放于 tv
            AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(), glUbTensor.ReinterpretCast<uint32_t>()[rowOffsetLoop],
                          curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            // *** go = go / gl_block
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            for (uint32_t vdiv_idx = 0; vdiv_idx < embed / FLOAT_VECTOR_SIZE; ++vdiv_idx) {
                AscendC::Div<float, false>(goUbTensor32[vdiv_idx * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[vdiv_idx * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                           curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
            }
            if (embed % FLOAT_VECTOR_SIZE > 0) {
                SetMask(embed % FLOAT_VECTOR_SIZE);
                AscendC::Div<float, false>(goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor,
                                           (uint64_t)0, curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if constexpr (IS_L1) {
                const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
                const uint64_t oOffset = static_cast<uint64_t>(fdTaskId) * groupSize * embedRound +
                                         static_cast<uint64_t>(groupRowOffset) * embedRound;
                const uint64_t lseOffset = static_cast<uint64_t>(fdTaskId) * 2ULL * fdLseSubStride +
                                           static_cast<uint64_t>(subBlockIdx) * fdLseSubStride + rowOffsetLoop;
                auto accLseUb = tvUbTensor[L1_ACC_LSE_OFF];
                auto curLseUb = tvUbTensor[L1_CUR_LSE_OFF];
                auto wAccUb = tvUbTensor[L1_W_ACC_OFF];
                auto wCurUb = tvUbTensor[L1_W_CUR_OFF];

                // Ensure Div finished reading tvUbTensor before MTE2 loads accLse into tvUbTensor[0..).
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);

                const bool needLsePad = curRowNum < curRowNumRound;
                AscendC::DataCopyPad(
                    accLseUb, gPartialLse[lseOffset], AscendC::DataCopyExtParams(1, curRowNum * sizeof(float), 0, 0, 0),
                    AscendC::DataCopyPadExtParams<float>(
                        needLsePad, 0, static_cast<uint8_t>(curRowNumRound - curRowNum), L1_EMPTY_LSE));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);

                // Overlap accO GM fetch into free loUbTensor while Vector computes curLse and merge weights.
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                AscendC::DataCopy(loUbTensor, gPartialO[oOffset], curRowNum * embedRound);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);

                AscendC::Ln(curLseUb, glUbTensor[rowOffsetLoop], curRowNumRound);
                AscendC::Duplicate(tvUbTensor[L1_ZERO_OFF], 0.0f, FLOAT_VECTOR_SIZE);
                AscendC::Duplicate(tvUbTensor[L1_EMPTY_OFF], L1_EMPTY_LSE, FLOAT_VECTOR_SIZE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(curLseUb, curLseUb, gmUbTensor[rowOffsetLoop], curRowNumRound);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
                PrepareL1MergeWeightsArch22(rowOffsetLoop, curRowNum, curRowNumRound);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);

                // Merge normalized goUbTensor32 with accO (loUbTensor) safely:
                // skip loUbTensor whenever wa == 0 to avoid NaN * 0 on unwritten partialO slots.
                bool hasBothValid = false;
                AscendC::SetMaskCount();
                AscendC::SetVectorMask<float, AscendC::MaskMode::COUNTER>(0U, embed);
                const AscendC::UnaryRepeatParams mergeUnitParams(1U, 1U, 8U, 8U);
                for (uint32_t r = 0U; r < curRowNum; ++r) {
                    const float wa = wAccUb.GetValue(r);
                    const float wc = wCurUb.GetValue(r);
                    const uint32_t rowOff = r * embedRound;
                    if (wa > 0.0f && wc > 0.0f) {
                        hasBothValid = true;
                        AscendC::Muls<float, false>(goUbTensor32[rowOff], goUbTensor32[rowOff], wc, uint64_t{0}, 1U,
                                                    mergeUnitParams);
                    } else if (wa > 0.0f) {
                        AscendC::Muls<float, false>(goUbTensor32[rowOff], loUbTensor[rowOff], wa, uint64_t{0}, 1U,
                                                    mergeUnitParams);
                    }
                }
                if (hasBothValid) {
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t r = 0U; r < curRowNum; ++r) {
                        const float wa = wAccUb.GetValue(r);
                        const float wc = wCurUb.GetValue(r);
                        if (wa > 0.0f && wc > 0.0f) {
                            const uint32_t rowOff = r * embedRound;
                            AscendC::Axpy<float, float, false>(goUbTensor32[rowOff], loUbTensor[rowOff], wa,
                                                               uint64_t{0}, 1U, mergeUnitParams);
                        }
                    }
                }
                AscendC::ResetMask();
                AscendC::SetMaskNorm();
                AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);

                if (!l1WriteFinal) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(gPartialO[oOffset], goUbTensor32, curRowNum * embedRound);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::DataCopyPad(gPartialLse[lseOffset], lse32_ubuf_tensor[rowOffsetLoop],
                                         AscendC::DataCopyExtParams(1, curRowNum * sizeof(float), 0, 0, 0));
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                    if constexpr (LSE_MODE == LseMode::OUT_ONLY) {
                        if (isLastRowLoop) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                        }
                    }
                } else {
                    if (std::is_same<ElementOutput, bfloat16_t>::value) {
                        AscendC::Cast<ElementOutput, float, false>(
                            goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_RINT, (uint64_t)0,
                            (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                            AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    } else {
                        AscendC::Cast<ElementOutput, float, false>(
                            goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                            (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                            AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

                    CopyOToGm(gOutput, proTokenIdx, proTokenNum, epiTokenNum, integralHeadNum, qSThisSubBlock, embed,
                              embedRound, oHiddenSize);
                    if constexpr (LSE_MODE == LseMode::OUT_ONLY) {
                        if (isLastRowLoop) {
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                                          lse32_ubuf_tensor.ReinterpretCast<uint32_t>(),
                                          CeilDiv(totalRowNum, FLOAT_BLOCK_SIZE), AscendC::BrcbRepeatParams(1, 8));
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                            if (qNThisSubBlock == 0U) {
                                AscendC::DataCopyPad(gLse, tvUbTensor,
                                                     AscendC::DataCopyExtParams(totalRowNum, sizeof(float), 0,
                                                                                (stride - 1) * sizeof(float), 0));
                            } else {
                                for (uint32_t qNIdx = 0; qNIdx < qNThisSubBlock; qNIdx++) {
                                    AscendC::DataCopyPad(gLse[static_cast<uint64_t>(qNIdx) * lseHeadStride_],
                                                         tvUbTensor[qNIdx * qSBlockSize * FLOAT_BLOCK_SIZE],
                                                         AscendC::DataCopyExtParams(qSBlockSize, sizeof(float), 0,
                                                                                    (stride - 1) * sizeof(float), 0));
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                        }
                    }
                }
            } else if constexpr (IS_FD) {
                AscendC::Ln(lse32_ubuf_tensor[rowOffsetLoop], glUbTensor[rowOffsetLoop], curRowNumRound);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lse32_ubuf_tensor[rowOffsetLoop], lse32_ubuf_tensor[rowOffsetLoop],
                             gmUbTensor[rowOffsetLoop], curRowNumRound);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                const uint64_t oOffset = static_cast<uint64_t>(fdTaskId) * groupSize * embedRound +
                                         static_cast<uint64_t>(groupRowOffset) * embedRound;
                AscendC::DataCopy(gPartialO[oOffset], goUbTensor32, curRowNum * embedRound);
                const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
                const uint64_t lseOffset =
                    static_cast<uint64_t>(fdTaskId) * 2 * fdLseSubStride + subBlockIdx * fdLseSubStride + rowOffsetLoop;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::DataCopyPad(gPartialLse[lseOffset], lse32_ubuf_tensor[rowOffsetLoop],
                                     AscendC::DataCopyExtParams(1, curRowNum * sizeof(float), 0, 0, 0));
                // Wait for partial writes before reusing the Vector UB.
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                if constexpr (LSE_MODE == LseMode::OUT_ONLY) {
                    if (isLastRowLoop) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                    }
                }
            } else {
                // *** go = castfp32to16(go)
                if (std::is_same<ElementOutput, bfloat16_t>::value) {
                    AscendC::Cast<ElementOutput, float, false>(
                        goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_RINT, (uint64_t)0,
                        (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                        AscendC::UnaryRepeatParams(1, 1, 4, 8));
                } else {
                    AscendC::Cast<ElementOutput, float, false>(
                        goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                        (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                        AscendC::UnaryRepeatParams(1, 1, 4, 8));
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

                // ***move O to GM
                if (unionHeads_ != 0U) {
                    for (uint32_t r = 0; r < curRowNum; ++r) {
                        const uint64_t offset =
                            UnionRowOffset(groupRowOffset + r, unionOTokenStride_, outputHeadStride_);
                        AscendC::DataCopyPad(gOutput[offset], goUbTensor16[r * embedRound],
                                             AscendC::DataCopyExtParams(1, embed * sizeof(ElementOutput), 0, 0, 0));
                    }
                } else {
                    CopyOToGm(gOutput, proTokenIdx, proTokenNum, epiTokenNum, integralHeadNum, qSThisSubBlock, embed,
                              embedRound, oHiddenSize);
                }
                if constexpr (LSE_MODE == LseMode::OUT_ONLY) {
                    if (isLastRowLoop) {
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Ln<float, false>(lse32_ubuf_tensor, glUbTensor, (uint64_t)0,
                                                  CeilDiv(totalRowNum, FLOAT_VECTOR_SIZE),
                                                  AscendC::UnaryRepeatParams(1, 1, 8, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add<float, false>(lse32_ubuf_tensor, lse32_ubuf_tensor, gmUbTensor, (uint64_t)0,
                                                   CeilDiv(totalRowNum, FLOAT_VECTOR_SIZE),
                                                   AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                                      lse32_ubuf_tensor.ReinterpretCast<uint32_t>(),
                                      CeilDiv(totalRowNum, FLOAT_BLOCK_SIZE), AscendC::BrcbRepeatParams(1, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                        if (unionHeads_ != 0U) {
                            const uint32_t firstRow = groupRowOffset - rowOffsetLoop;
                            for (uint32_t r = 0; r < totalRowNum; ++r) {
                                const uint64_t offset =
                                    UnionRowOffset(firstRow + r, unionLseTokenStride_, lseHeadStride_);
                                AscendC::DataCopyPad(gLse[offset], tvUbTensor[r * FLOAT_BLOCK_SIZE],
                                                     AscendC::DataCopyExtParams(1, sizeof(float), 0, 0, 0));
                            }
                        } else if (qNThisSubBlock == 0U) {
                            AscendC::DataCopyPad(gLse, tvUbTensor,
                                                 AscendC::DataCopyExtParams(totalRowNum, sizeof(float), 0,
                                                                            (stride - 1) * sizeof(float), 0));
                        } else {
                            for (uint32_t qNIdx = 0; qNIdx < qNThisSubBlock; qNIdx++) {
                                AscendC::DataCopyPad(gLse[static_cast<uint64_t>(qNIdx) * lseHeadStride_],
                                                     tvUbTensor[qNIdx * qSBlockSize * FLOAT_BLOCK_SIZE],
                                                     AscendC::DataCopyExtParams(qSBlockSize, sizeof(float), 0,
                                                                                (stride - 1) * sizeof(float), 0));
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                    }
                }
            }
        } else if (needRowLoop) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::DataCopy(gUpdate, goUbTensor32,
                              AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
    }

    template <bool IS_FD, bool IS_L1 = false>
    __aicore__ inline void Process(AscendC::GlobalTensor<ElementOutput> gOutput,
                                   AscendC::GlobalTensor<ElementInput> gInput,
                                   AscendC::GlobalTensor<ElementUpdate> gUpdate, AscendC::GlobalTensor<ElementLse> gLse,
                                   const LayoutOutput& layoutOutput, const LayoutInput& layoutInput,
                                   const LayoutUpdate& layoutUpdate, const LayoutLse& layoutLse,
                                   GemmCoord actualBlockShape, uint32_t qSBlockSize, uint32_t qNBlockSize,
                                   uint32_t isFirstStackTile, uint32_t isLastStackTile, uint32_t curStackTileMod,
                                   AscendC::GlobalTensor<float>& gPartialO, AscendC::GlobalTensor<float>& gPartialLse,
                                   uint32_t fdTaskId, uint32_t fdLseSubStride, uint32_t partialRowStride = 0U,
                                   bool l1WriteFinal = false)
    {
        uint32_t rowNum = actualBlockShape.m();
        uint32_t embed = actualBlockShape.n();
        const uint32_t fdSlotRows = partialRowStride == 0U ? rowNum : partialRowStride;
        uint32_t embedRound = (layoutInput.stride(0) == 0U) ? BLOCK_SIZE : layoutInput.stride(0);
        uint32_t maxRowNumPerLoop = MAX_UB_O_ELEM_NUM / embedRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        uint32_t qNThisSubBlock = (qNBlockSize == 1U) ? 0 :
                                  (subBlockIdx == 1U) ? (qNBlockSize - qNSplitSubBlock) :
                                                        qNSplitSubBlock;
        uint32_t inRowSplitSubBlock =
            (qNBlockSize == 1U) ? (qSBlockSize / subBlockNum) : (qSBlockSize * qNSplitSubBlock);
        uint32_t inRowActualThisSubBlock = (subBlockIdx == 1U) ? (rowNum - inRowSplitSubBlock) : inRowSplitSubBlock;
        uint32_t inRowOffsetThisSubBlock = subBlockIdx * inRowSplitSubBlock;
        uint32_t outRowOffsetThisSubBlock = (qNBlockSize == 1U) ? inRowOffsetThisSubBlock : 0;
        uint64_t outColOffsetThisSubBlock = (qNBlockSize == 1U) ? 0 : subBlockIdx * qNSplitSubBlock * outputHeadStride_;
        uint32_t qSThisSubBlock = (qNBlockSize == 1U) ? inRowActualThisSubBlock : qSBlockSize;
        int64_t outOffsetSubBlock =
            layoutOutput.GetOffset(MatrixCoord(outRowOffsetThisSubBlock, 0)) + outColOffsetThisSubBlock;

        uint32_t outLseRowOffsetThisSubBlock = (qNBlockSize == 1U) ? inRowOffsetThisSubBlock : 0;
        uint64_t outLseColOffsetThisSubBlock = (qNBlockSize == 1U) ? 0 : subBlockIdx * qNSplitSubBlock;
        outLseColOffsetThisSubBlock *= lseHeadStride_;
        int64_t offsetLse =
            layoutLse.GetOffset(MatrixCoord(outLseRowOffsetThisSubBlock, 0)) + outLseColOffsetThisSubBlock;
        auto gLseThisSubBlock = gLse[unionHeads_ == 0U ? offsetLse : 0];

        if (inRowActualThisSubBlock > 0U) {
            uint32_t rowLoop = CeilDiv(inRowActualThisSubBlock, rowNumTile);
            uint32_t needRowLoop = (rowLoop > 1U) ? 1 : 0;

            // The rows of each cycle consist of multiple heads with several tokens.
            // There are several integral heads, one prologue head, one epilogue head.
            uint32_t proTokenIdx = 0;     // the token idx of the start token of the prologue part
            uint32_t proTokenIdxPre = 0;  // the token idx of the start token of the pre prologue part
            uint32_t proTokenNum = 0;     // the token num of the prologue part
            uint32_t epiTokenNum = 0;     // the token num of the epilogue part
            uint32_t integralHeadNum = 0; // the number of integral heads within a cycle
            uint32_t qSRemian = qSThisSubBlock;
            for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoop; rowLoopIdx++) {
                uint32_t rowOffsetLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetCurLoop = inRowOffsetThisSubBlock + rowOffsetLoop;
                uint32_t rowActualCurLoop =
                    (rowLoopIdx == (rowLoop - 1U)) ? inRowActualThisSubBlock - rowLoopIdx * rowNumTile : rowNumTile;

                int64_t offsetOutput = static_cast<int64_t>(static_cast<uint64_t>(rowLoopIdx) * rowNumTile /
                                                            qSThisSubBlock * outputHeadStride_) +
                                       outOffsetSubBlock;
                auto gOutputCurLoop = gOutput[unionHeads_ == 0U ? offsetOutput : 0];
                auto layoutOutputCurLoop = layoutOutput;
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetCurLoop, 0));
                auto gInputCurLoop = gInput[offsetInput];
                auto layoutInputCurLoop = layoutInput.GetTileLayout(MatrixCoord(rowActualCurLoop, embed));

                int64_t offsetUpdate = layoutUpdate.GetOffset(MatrixCoord(rowOffsetCurLoop, 0));
                auto gUpdateCurLoop = gUpdate[offsetUpdate];
                auto layoutUpdateCurLoop = layoutUpdate.GetTileLayout(MatrixCoord(rowActualCurLoop, embed));

                proTokenIdx = rowOffsetLoop % qSThisSubBlock;
                proTokenNum = AscendC::Std::min(rowActualCurLoop, (qSThisSubBlock - proTokenIdx)) % qSThisSubBlock;
                integralHeadNum = (rowActualCurLoop - proTokenNum) / qSThisSubBlock;
                epiTokenNum = rowActualCurLoop - proTokenNum - integralHeadNum * qSThisSubBlock;

                SubCoreCompute<IS_FD, IS_L1>(
                    gOutputCurLoop, gInputCurLoop, gUpdateCurLoop, gLseThisSubBlock, layoutOutputCurLoop,
                    layoutInputCurLoop, layoutUpdateCurLoop, layoutLse, qNThisSubBlock, qSThisSubBlock,
                    inRowActualThisSubBlock, isFirstStackTile, isLastStackTile, curStackTileMod, needRowLoop,
                    (rowLoopIdx == rowLoop - 1U), rowOffsetLoop, proTokenIdx, proTokenNum, epiTokenNum, integralHeadNum,
                    gPartialO, gPartialLse, fdTaskId, rowOffsetCurLoop, fdSlotRows, fdLseSubStride, l1WriteFinal);
            }
        }
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput,
                                      AscendC::GlobalTensor<ElementUpdate> gUpdate,
                                      AscendC::GlobalTensor<ElementLse> gLse, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, const LayoutUpdate& layoutUpdate,
                                      const LayoutLse& layoutLse, GemmCoord actualBlockShape, uint32_t qSBlockSize,
                                      uint32_t qNBlockSize, uint32_t isFirstStackTile, uint32_t isLastStackTile,
                                      uint32_t curStackTileMod)
    {
        AscendC::GlobalTensor<float> dummyPartialO;
        AscendC::GlobalTensor<float> dummyPartialLse;
        Process<false>(gOutput, gInput, gUpdate, gLse, layoutOutput, layoutInput, layoutUpdate, layoutLse,
                       actualBlockShape, qSBlockSize, qNBlockSize, isFirstStackTile, isLastStackTile, curStackTileMod,
                       dummyPartialO, dummyPartialLse, 0, 0);
    }

    __aicore__ inline void ProcessPartial(AscendC::GlobalTensor<ElementOutput> gOutput,
                                          AscendC::GlobalTensor<ElementInput> gInput,
                                          AscendC::GlobalTensor<ElementUpdate> gUpdate,
                                          AscendC::GlobalTensor<ElementLse> gLse, const LayoutOutput& layoutOutput,
                                          const LayoutInput& layoutInput, const LayoutUpdate& layoutUpdate,
                                          const LayoutLse& layoutLse, GemmCoord actualBlockShape, uint32_t qSBlockSize,
                                          uint32_t qNBlockSize, uint32_t isFirstStackTile, uint32_t isLastStackTile,
                                          uint32_t curStackTileMod, AscendC::GlobalTensor<float>& gPartialO,
                                          AscendC::GlobalTensor<float>& gPartialLse, uint32_t fdTaskId,
                                          uint32_t fdLseSubStride, uint32_t partialRowStride = 0U)
    {
        Process<true, false>(gOutput, gInput, gUpdate, gLse, layoutOutput, layoutInput, layoutUpdate, layoutLse,
                             actualBlockShape, qSBlockSize, qNBlockSize, isFirstStackTile, isLastStackTile,
                             curStackTileMod, gPartialO, gPartialLse, fdTaskId, fdLseSubStride, partialRowStride);
    }

    __aicore__ inline void ProcessL1(AscendC::GlobalTensor<ElementOutput> gOutput,
                                     AscendC::GlobalTensor<ElementInput> gInput,
                                     AscendC::GlobalTensor<ElementUpdate> gUpdate,
                                     AscendC::GlobalTensor<ElementLse> gLse, const LayoutOutput& layoutOutput,
                                     const LayoutInput& layoutInput, const LayoutUpdate& layoutUpdate,
                                     const LayoutLse& layoutLse, GemmCoord actualBlockShape, uint32_t qSBlockSize,
                                     uint32_t qNBlockSize, uint32_t isFirstStackTile, uint32_t isLastStackTile,
                                     uint32_t curStackTileMod, AscendC::GlobalTensor<float>& gPartialO,
                                     AscendC::GlobalTensor<float>& gPartialLse, uint32_t fdTaskId,
                                     uint32_t fdLseSubStride, bool writeFinal)
    {
        Process<false, true>(gOutput, gInput, gUpdate, gLse, layoutOutput, layoutInput, layoutUpdate, layoutLse,
                             actualBlockShape, qSBlockSize, qNBlockSize, isFirstStackTile, isLastStackTile,
                             curStackTileMod, gPartialO, gPartialLse, fdTaskId, fdLseSubStride, 0U, writeFinal);
    }

    __aicore__ inline void WriteNeutralL1Stats(AscendC::GlobalTensor<float>& gPartialLse, uint32_t fdTaskId,
                                               uint32_t groupSize, uint32_t fdLseSubStride)
    {
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        const uint32_t rowSplit = groupSize == 1U ? 0U : groupSize / AscendC::GetSubBlockNum();
        const uint32_t rowNum = subBlockIdx == 0U ? rowSplit : groupSize - rowSplit;
        if (rowNum == 0U) {
            return;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::Duplicate(lse32_ubuf_tensor, L1_EMPTY_LSE, RoundUp(rowNum, FLOAT_BLOCK_SIZE));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        const uint64_t lseOffset = static_cast<uint64_t>(fdTaskId) * 2ULL * fdLseSubStride +
                                   static_cast<uint64_t>(subBlockIdx) * fdLseSubStride;
        AscendC::DataCopyPad(gPartialLse[lseOffset], lse32_ubuf_tensor,
                             AscendC::DataCopyExtParams(1, rowNum * sizeof(float), 0, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }

    __aicore__ inline void StoreFromL1Partial(AscendC::GlobalTensor<ElementOutput> gOutput,
                                              AscendC::GlobalTensor<ElementLse> gLse, uint32_t groupSize,
                                              uint32_t embed, AscendC::GlobalTensor<float>& gPartialO,
                                              AscendC::GlobalTensor<float>& gPartialLse, uint32_t fdTaskId,
                                              uint32_t fdLseSubStride)
    {
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        const uint32_t rowSplit = groupSize == 1U ? 0U : groupSize / AscendC::GetSubBlockNum();
        const uint32_t rowNum = subBlockIdx == 0U ? rowSplit : groupSize - rowSplit;
        const uint32_t rowOffset = subBlockIdx == 0U ? 0U : rowSplit;
        if (rowNum == 0U) {
            return;
        }
        const uint32_t embedRound = RoundUp(embed, BLOCK_SIZE);
        const uint32_t maxRowNumPerLoop = MAX_UB_O_ELEM_NUM / embedRound;
        const uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        const uint32_t rowLoop = CeilDiv(rowNum, rowNumTile);
        const uint32_t rowNumRound = RoundUp(rowNum, FLOAT_BLOCK_SIZE);

        // Drain prior MTE3/V operations before reading partial stats/outputs into shared UB.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);

        const uint64_t lseBase = static_cast<uint64_t>(fdTaskId) * 2ULL * fdLseSubStride +
                                 static_cast<uint64_t>(subBlockIdx) * fdLseSubStride;
        const bool needLsePad = rowNum < rowNumRound;
        AscendC::DataCopyPad(lse32_ubuf_tensor, gPartialLse[lseBase],
                             AscendC::DataCopyExtParams(1, rowNum * sizeof(float), 0, 0, 0),
                             AscendC::DataCopyPadExtParams<float>(
                                 needLsePad, 0, static_cast<uint8_t>(rowNumRound - rowNum), L1_EMPTY_LSE));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        for (uint32_t rowLoopIdx = 0U; rowLoopIdx < rowLoop; ++rowLoopIdx) {
            const uint32_t rowOffsetLoop = rowLoopIdx * rowNumTile;
            const uint32_t curRowNum = (rowLoopIdx + 1U == rowLoop) ? (rowNum - rowOffsetLoop) : rowNumTile;
            bool anyValid = false;
            for (uint32_t r = 0U; r < curRowNum; ++r) {
                if (lse32_ubuf_tensor.GetValue(rowOffsetLoop + r) > L1_EMPTY_LSE) {
                    anyValid = true;
                    break;
                }
            }
            if (anyValid) {
                const uint64_t oOffset = static_cast<uint64_t>(fdTaskId) * groupSize * embedRound +
                                         static_cast<uint64_t>(rowOffset + rowOffsetLoop) * embedRound;
                AscendC::DataCopy(goUbTensor32, gPartialO[oOffset], curRowNum * embedRound);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
                for (uint32_t r = 0U; r < curRowNum; ++r) {
                    if (lse32_ubuf_tensor.GetValue(rowOffsetLoop + r) <= L1_EMPTY_LSE) {
                        AscendC::Duplicate(goUbTensor32[r * embedRound], 0.0f, embedRound);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                if (std::is_same<ElementOutput, bfloat16_t>::value) {
                    AscendC::Cast<ElementOutput, float, false>(
                        goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_RINT, (uint64_t)0,
                        (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                        AscendC::UnaryRepeatParams(1, 1, 4, 8));
                } else {
                    AscendC::Cast<ElementOutput, float, false>(
                        goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                        (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                        AscendC::UnaryRepeatParams(1, 1, 4, 8));
                }
            } else {
                AscendC::Duplicate(goUbTensor16, static_cast<ElementOutput>(0), curRowNum * embedRound);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t r = 0U; r < curRowNum; ++r) {
                const uint64_t offset = static_cast<uint64_t>(rowOffset + rowOffsetLoop + r) * outputHeadStride_;
                AscendC::DataCopyPad(gOutput[offset], goUbTensor16[r * embedRound],
                                     AscendC::DataCopyExtParams(1, embed * sizeof(ElementOutput), 0, 0, 0));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            if (rowLoopIdx + 1U < rowLoop) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
            }
        }
        if constexpr (LSE_MODE == LseMode::OUT_ONLY) {
            AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(), lse32_ubuf_tensor.ReinterpretCast<uint32_t>(),
                          CeilDiv(rowNum, FLOAT_BLOCK_SIZE), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            if (lseHeadStride_ == 1U) {
                AscendC::DataCopyPad(gLse[rowOffset], lse32_ubuf_tensor,
                                     AscendC::DataCopyExtParams(1, rowNum * sizeof(float), 0, 0, 0));
            } else {
                for (uint32_t r = 0U; r < rowNum; ++r) {
                    AscendC::DataCopyPad(gLse[static_cast<uint64_t>(rowOffset + r) * lseHeadStride_],
                                         tvUbTensor[r * FLOAT_BLOCK_SIZE],
                                         AscendC::DataCopyExtParams(1, sizeof(float), 0, 0, 0));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }
    }

    __aicore__ inline void WriteNeutralPartial(AscendC::GlobalTensor<float>& gPartialO,
                                               AscendC::GlobalTensor<float>& gPartialLse, uint32_t fdTaskId,
                                               uint32_t groupSize, uint32_t colNum, uint32_t fdLseSubStride,
                                               uint32_t partialRowStride = 0U)
    {
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        const uint32_t rowSplit = groupSize == 1 ? 0 : groupSize / AscendC::GetSubBlockNum();
        const uint32_t rowNum = subBlockIdx == 0 ? rowSplit : groupSize - rowSplit;
        const uint32_t rowOffset = subBlockIdx == 0 ? 0 : rowSplit;
        if (rowNum == 0) {
            return;
        }
        const uint32_t slotRows = partialRowStride == 0U ? groupSize : partialRowStride;
        const uint32_t colStride = RoundUp(colNum, 16U);
        // A previous task may still be copying from the shared output UB.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        const uint32_t tileElems = AscendC::Std::min(rowNum * colStride, MAX_UB_O_ELEM_NUM);
        AscendC::Duplicate(goUbTensor32, 0.0f, tileElems);
        AscendC::Duplicate(lse32_ubuf_tensor, std::numeric_limits<float>::lowest(), RoundUp(rowNum, FLOAT_BLOCK_SIZE));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t oOffset =
            static_cast<uint64_t>(fdTaskId) * slotRows * colStride + static_cast<uint64_t>(rowOffset) * colStride;
        for (uint32_t offset = 0; offset < rowNum * colStride; offset += tileElems) {
            const uint32_t copyElems = AscendC::Std::min(tileElems, rowNum * colStride - offset);
            AscendC::DataCopy(gPartialO[oOffset + offset], goUbTensor32, copyElems);
        }
        const uint64_t lseOffset = static_cast<uint64_t>(fdTaskId) * 2 * fdLseSubStride + subBlockIdx * fdLseSubStride;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::DataCopyPad(gPartialLse[lseOffset], lse32_ubuf_tensor,
                             AscendC::DataCopyExtParams(1, rowNum * sizeof(float), 0, 0, 0));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }

    __aicore__ inline void WriteEmptyOutput(AscendC::GlobalTensor<ElementOutput> gOutput,
                                            AscendC::GlobalTensor<ElementLse> gLse, uint32_t groupSize, uint32_t embed)
    {
        const uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        const uint32_t rowSplit = groupSize == 1U ? 0U : groupSize / AscendC::GetSubBlockNum();
        const uint32_t rowNum = subBlockIdx == 0U ? rowSplit : groupSize - rowSplit;
        const uint32_t rowOffset = subBlockIdx == 0U ? 0U : rowSplit;
        if (rowNum == 0U) {
            return;
        }
        const uint32_t colStride = RoundUp(embed, BLOCK_SIZE);
        // A previous task may still be copying from the shared output UB.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::Duplicate(goUbTensor16, static_cast<ElementOutput>(0), colStride);
        if constexpr (LSE_MODE == LseMode::OUT_ONLY) {
            AscendC::Duplicate(lse32_ubuf_tensor, -3.402823466e+38F, RoundUp(rowNum, FLOAT_BLOCK_SIZE));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t r = 0; r < rowNum; ++r) {
            const uint32_t row = rowOffset + r;
            const uint64_t offset = unionHeads_ == 0U ? row * outputHeadStride_ :
                                                        UnionRowOffset(row, unionOTokenStride_, outputHeadStride_);
            AscendC::DataCopyPad(gOutput[offset], goUbTensor16,
                                 AscendC::DataCopyExtParams(1, embed * sizeof(ElementOutput), 0, 0, 0));
        }
        if constexpr (LSE_MODE == LseMode::OUT_ONLY) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            if (unionHeads_ != 0U) {
                for (uint32_t r = 0; r < rowNum; ++r) {
                    const uint64_t offset = UnionRowOffset(rowOffset + r, unionLseTokenStride_, lseHeadStride_);
                    AscendC::DataCopyPad(gLse[offset], lse32_ubuf_tensor,
                                         AscendC::DataCopyExtParams(1, sizeof(float), 0, 0, 0));
                }
            } else if (lseHeadStride_ == 1U) {
                AscendC::DataCopyPad(gLse[rowOffset], lse32_ubuf_tensor,
                                     AscendC::DataCopyExtParams(1, rowNum * sizeof(float), 0, 0, 0));
            } else {
                for (uint32_t r = 0; r < rowNum; ++r) {
                    AscendC::DataCopyPad(gLse[static_cast<uint64_t>(rowOffset + r) * lseHeadStride_], lse32_ubuf_tensor,
                                         AscendC::DataCopyExtParams(1, sizeof(float), 0, 0, 0));
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }

private:
    uint32_t unionHeads_ = 0U;
    uint64_t unionOTokenStride_ = 0U;
    uint64_t unionLseTokenStride_ = 0U;
    uint64_t outputHeadStride_ = 0U;
    uint64_t lseHeadStride_ = 1U;
    AscendC::LocalTensor<float> loUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<float> hmUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<ElementOutput> goUbTensor16;
    AscendC::LocalTensor<float> goUbTensor32;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> lse32_ubuf_tensor;
};
} // namespace NpuArch::Epilogue::Block

#endif // EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_HPP
