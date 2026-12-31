/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_EPILOGUE_BLOCK_EPILOGUE_W4A8POST_PER_TOKEN_SWIGLU_HPP
#define CATLASS_EPILOGUE_BLOCK_EPILOGUE_W4A8POST_PER_TOKEN_SWIGLU_HPP

#include <limits>

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/detail/callback.hpp"
#include "const_args.hpp"
#include "gated_activation.hpp"
#include "swiglu_epilogue_common.hpp"
#include "get_tensor_addr.hpp"

namespace Catlass::Epilogue::Block {
namespace detail {
template <bool Enabled, uint32_t UB_STAGES, uint32_t TILE_LENGTH>
struct W4SwigluBatchState {};
template <uint32_t UB_STAGES, uint32_t TILE_LENGTH>
struct W4SwigluBatchState<true, UB_STAGES, TILE_LENGTH> {
    bool auxCacheValid_[UB_STAGES]{};
    uint64_t auxCacheAddress_[UB_STAGES]{};
    uint32_t auxCacheGroup_[UB_STAGES]{};
    uint32_t auxCacheWidth_[UB_STAGES]{};
    uint32_t batchTileLength_{TILE_LENGTH};
    uint32_t batchAuxStride_{TILE_LENGTH};
    bool eightRowsEnabled_{true};
    bool eightRowConfigured_{false};
};
template <bool EnableA3Opt, uint32_t UB_STAGES>
struct W4SwigluA3State {};
template <uint32_t UB_STAGES>
struct W4SwigluA3State<true, UB_STAGES> {
    AscendC::LocalTensor<int32_t> ubExpertCounts_{};
    bool expertCountsCachedA3_{false};
    uint64_t expertCountsAddrA3_{0};
    uint32_t expertCountsEprA3_{0};
    bool expertCursorValidA3_{false};
    uint64_t expertCursorAddrA3_{0};
    uint32_t expertCursorEprA3_{0};
    uint32_t expertCursorGroupA3_{0};
    uint32_t expertCursorGroupStartA3_{0};
    uint32_t expertCursorGroupEndA3_{0};
    bool auxCacheValidA3_[UB_STAGES]{};
    uint64_t auxCacheBasePtr_[UB_STAGES]{};
    int32_t auxCacheListLen_[UB_STAGES]{};
    uint64_t auxCacheAddressA3_[UB_STAGES]{};
    uint32_t auxCacheGroupA3_[UB_STAGES]{};
    uint32_t auxCacheWidthA3_[UB_STAGES]{};
};
} // namespace detail

template <uint32_t UB_STAGES_, class CType_, class LayoutPerTokenScale_, class DType_, class TileElemWiseMuls_,
          class TileCopy_, bool EnableBatched_, bool EnableA3Opt_>
class BlockEpilogue<EpilogueAtlasA2W4A8PostPerTokenDequantSwigluQuant<UB_STAGES_, EnableBatched_, EnableA3Opt_>, CType_,
                    Gemm::GemmType<float, LayoutPerTokenScale_>, DType_, TileElemWiseMuls_, TileCopy_>
    : private detail::W4SwigluBatchState<
          EnableBatched_, UB_STAGES_,
          EpilogueAtlasA2W4A8PostPerTokenDequantSwigluQuant<UB_STAGES_, EnableBatched_, EnableA3Opt_>::TILE_LENGTH>,
      private detail::W4SwigluA3State<EnableA3Opt_, UB_STAGES_> {
public:
    CATLASS_DEVICE void EnableEightRows(bool enabled)
    {
        if constexpr (EnableBatched_) {
            this->eightRowsEnabled_ = enabled;
        } else {
            (void)enabled;
        }
    }
    using DispatchPolicy = EpilogueAtlasA2W4A8PostPerTokenDequantSwigluQuant<UB_STAGES_, EnableBatched_, EnableA3Opt_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using Activation = typename DispatchPolicy::Activation;
    static constexpr uint32_t UB_STAGES = UB_STAGES_;
    static constexpr uint32_t TILE_LENGTH = DispatchPolicy::TILE_LENGTH;
    static constexpr bool ENABLE_A3_OPT = EnableA3Opt_;
    static constexpr uint32_t SCALE_BUFFER_COUNT = 2;
    // 输出侧 scale 缓冲批量：结果 scale 在 UB 中按批累积后写回 GM
    static constexpr uint32_t SCALE_BATCH_COUNT = 256;
    static constexpr uint32_t SCALE_BUFFER_BYTES = (SCALE_BATCH_COUNT + BYTE_PER_BLK / sizeof(float)) * sizeof(float);
    static constexpr uint32_t ROW_MAX_BYTES = BYTE_PER_BLK;
    // 每 stage 的 C 分块数（gate/up 各两个 MSD 行）
    static constexpr uint32_t C_TILES_PER_STAGE = 4;
    // 每 stage 的权重辅助缓冲份数
    static constexpr uint32_t WEIGHT_AUX_COUNT = 2;
    // 权重辅助缓冲步长（float 计）
    static constexpr uint32_t BATCH_AUX_STRIDE = 512;
    // 归约 scratch 的额外元素数
    static constexpr uint32_t BATCH_REDUCE_SCRATCH = 64;
    // 八行批处理的 tile 长度
    static constexpr uint32_t BATCH_TILE_LENGTH = 4096;
    // A3 per-rank expert count UB cache limit (covers expertPerRank <= 256, 1024 B; 0 B on A2).
    static constexpr uint32_t EXPERT_COUNT_CACHE_COUNT = 256;
    static constexpr uint32_t EXPERT_COUNT_CACHE_BYTES =
        ENABLE_A3_OPT ? EXPERT_COUNT_CACHE_COUNT * sizeof(int32_t) : 0U;

    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using ElementPerTokenScale = float;
    using LayoutPerTokenScale = LayoutPerTokenScale_;
    using ElementD = typename DType_::Element;
    using LayoutD = typename DType_::Layout;

    // 输入侧 per-token scale 批量预读：批量加载到 UB，避免逐个标量读 GM（读旧值 + 性能差）
    static constexpr uint32_t SCALE_INPUT_COUNT = 256;
    static_assert(SCALE_INPUT_COUNT % (BYTE_PER_BLK / sizeof(ElementPerTokenScale)) == 0,
                  "The scale input batch must be block aligned");
    static constexpr uint32_t SCALE_INPUT_BYTES = SCALE_INPUT_COUNT * sizeof(float);
    static constexpr size_t BUFFER_SIZE =
        UB_STAGES * (C_TILES_PER_STAGE * TILE_LENGTH * sizeof(ElementC) +
                     WEIGHT_AUX_COUNT * TILE_LENGTH * sizeof(float) + 2 * (TILE_LENGTH / INT4_NUM_PER_BYTE)) +
        3 * TILE_LENGTH * sizeof(float) + TILE_LENGTH * sizeof(ElementD) + INT4_MASK_BYTES_PER_REPEAT +
        SCALE_BUFFER_COUNT * SCALE_BUFFER_BYTES + ROW_MAX_BYTES + SCALE_INPUT_BYTES + EXPERT_COUNT_CACHE_BYTES;
    static_assert(TILE_LENGTH % 256 == 0, "The W4A8 activation tile must be aligned to 256 elements");
    static_assert(UB_STAGES >= 2, "The pipelined W4A8 activation epilogue requires double buffering");
    static_assert(SCALE_BATCH_COUNT % (BYTE_PER_BLK / sizeof(ElementPerTokenScale)) == 0,
                  "The scale batch must be block aligned");
    static_assert(BUFFER_SIZE + Activation::MIN_SHARED_TMP_BYTES <= ArchTag::UB_SIZE,
                  "The tiled W4A8 activation buffers and workspace exceed UB capacity");

    static_assert((std::is_same_v<ElementC, half> || std::is_same_v<ElementC, bfloat16_t>) &&
                      std::is_same_v<ElementD, int8_t>,
                  "The element type template parameters of BlockEpilogue are wrong");
    static_assert(std::is_same_v<LayoutC, layout::RowMajor> &&
                      std::is_same_v<LayoutPerTokenScale, layout::VectorLayout> &&
                      std::is_same_v<LayoutD, layout::RowMajor>,
                  "The layout template parameters of BlockEpilogue are wrong");

    using CopyGmToUbC = typename TileCopy_::CopyGmToUbC;
    using CopyUbToGmDequantScale =
        Epilogue::Tile::CopyUb2Gm<ArchTag, Gemm::GemmType<ElementPerTokenScale, LayoutPerTokenScale>>;

    struct Params {
        __gm__ ElementPerTokenScale* ptrPerTokenScale{nullptr};
        LayoutPerTokenScale layoutPerTokenScale{};
        __gm__ ElementD* ptrD{nullptr};
        LayoutD layoutD{};
        int32_t expertPerRank{0};

        CATLASS_DEVICE Params() {};

        CATLASS_DEVICE
        Params(__gm__ ElementPerTokenScale* ptrPerTokenScale_, LayoutPerTokenScale const& layoutPerTokenScale_,
               __gm__ ElementD* ptrD_, LayoutD const& layoutD_, int32_t expertPerRank_)
            : ptrPerTokenScale(ptrPerTokenScale_),
              layoutPerTokenScale(layoutPerTokenScale_),
              ptrD(ptrD_),
              layoutD(layoutD_),
              expertPerRank(expertPerRank_)
        {}
    };

    CATLASS_DEVICE
    BlockEpilogue(Arch::Resource<ArchTag> const& resource, int32_t n, Params const& params = Params{})
        : params(params)
    {
        (void)n;
        ubOffset = 0;
        int32_t eventVMTE2 = 0;
        int32_t eventMTE2V = 0;
        int32_t eventMTE3V = 0;
        int32_t eventVMTE3 = 0;
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            // Two MSD rows, each containing gate and up tiles.
            ubCList[i] = resource.ubBuf.template GetBufferByByte<ElementC>(ubOffset);
            ubOffset += C_TILES_PER_STAGE * TILE_LENGTH * sizeof(ElementC);
            ubWeightAuxList[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += WEIGHT_AUX_COUNT * TILE_LENGTH * sizeof(float);
            xHighI4TensorList[i] = resource.ubBuf.template GetBufferByByte<int4b_t>(ubOffset);
            ubOffset += TILE_LENGTH / INT4_NUM_PER_BYTE;
            xLowI4TensorList[i] = resource.ubBuf.template GetBufferByByte<int4b_t>(ubOffset);
            ubOffset += TILE_LENGTH / INT4_NUM_PER_BYTE;

            eventUbCVMTE2List[i] = eventVMTE2++;
            eventUbCMTE2VList[i] = eventMTE2V++;
            eventUbWAVMTE2List[i] = eventVMTE2++;
            eventUbWAMTE2VList[i] = eventMTE2V++;
            eventxHighMTE3VList[i] = eventMTE3V++;
            eventxHighVMTE3List[i] = eventVMTE3++;
            eventxLowMTE3VList[i] = eventMTE3V++;
            eventxLowVMTE3List[i] = eventVMTE3++;
            if constexpr (ENABLE_A3_OPT) {
                this->auxCacheValidA3_[i] = false;
                this->auxCacheBasePtr_[i] = 0;
                this->auxCacheListLen_[i] = 0;
                this->auxCacheAddressA3_[i] = 0;
                this->auxCacheGroupA3_[i] = 0;
                this->auxCacheWidthA3_[i] = 0;
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[i]);
        }

        ubGateFp32 = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TILE_LENGTH * sizeof(float);
        ubUpFp32 = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TILE_LENGTH * sizeof(float);
        ubActivation = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += TILE_LENGTH * sizeof(float);
        ubD = resource.ubBuf.template GetBufferByByte<ElementD>(ubOffset);
        ubOffset += TILE_LENGTH * sizeof(ElementD);
        xLowI16Tensor = resource.ubBuf.template GetBufferByByte<int16_t>(ubOffset);
        ubOffset += INT4_MASK_BYTES_PER_REPEAT;
        for (uint32_t i = 0; i < SCALE_BUFFER_COUNT; ++i) {
            ubPerTokenScaleOutputList[i] = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
            ubOffset += SCALE_BUFFER_BYTES;
        }
        ubRowAbsMax = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += ROW_MAX_BYTES;
        ubPerTokenScaleInput = resource.ubBuf.template GetBufferByByte<float>(ubOffset);
        ubOffset += SCALE_INPUT_BYTES;
        if constexpr (ENABLE_A3_OPT) {
            this->ubExpertCounts_ = resource.ubBuf.template GetBufferByByte<int32_t>(ubOffset);
            this->expertCountsCachedA3_ = false;
            this->expertCountsAddrA3_ = 0;
            this->expertCountsEprA3_ = 0;
            ubOffset += EXPERT_COUNT_CACHE_BYTES;
        }
        sharedTmpBuffer = resource.ubBuf.template GetBufferByByte<uint8_t>(ubOffset);
    }

    CATLASS_DEVICE
    void Finalize()
    {
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[i]);
        }
    }

    CATLASS_DEVICE ~BlockEpilogue() {}

    CATLASS_DEVICE
    void UpdateParams(Params const& params_)
    {
        params = params_;
    }

    CATLASS_DEVICE
    void AccumulateSwigluRowMax(AscendC::GlobalTensor<ElementC>& gmTileC, uint32_t branchLength,
                                uint32_t gmmOutPreRowStride, uint32_t tileCount, ElementPerTokenScale perTokenScale,
                                float activationClamp, AscendC::GlobalTensor<float> const& weightAux, float mulScale)
    {
        uint32_t currentStage = 0;
        LoadTile(gmTileC, weightAux, branchLength, 0, TileLength(branchLength, 0), gmmOutPreRowStride, currentStage);
        ResetRowAbsMax();
        for (uint32_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
            uint32_t tileOffset = tileIdx * TILE_LENGTH;
            uint32_t tileLength = TileLength(branchLength, tileOffset);
            uint32_t nextStage = NextStage(currentStage);
            uint32_t nextOffset = tileOffset + TILE_LENGTH;
            if (nextOffset < branchLength) {
                LoadTile(gmTileC, weightAux, branchLength, nextOffset, TileLength(branchLength, nextOffset),
                         gmmOutPreRowStride, nextStage);
            }
            ComputeLoadedTile(currentStage, tileLength, perTokenScale, activationClamp, mulScale);
            AccumulateRowAbsMax(tileLength);
            currentStage = nextStage;
        }
    }

    CATLASS_DEVICE
    void WriteQuantizedSwigluRow(AscendC::GlobalTensor<ElementC>& gmTileC, uint32_t branchLength,
                                 uint32_t gmmOutPreRowStride, AscendC::GlobalTensor<ElementD>& gmTileD,
                                 uint32_t tileCount, ElementPerTokenScale perTokenScale, float activationClamp,
                                 ElementPerTokenScale quantMultiplier, AscendC::GlobalTensor<float> const& weightAux,
                                 float mulScale)
    {
        uint32_t currentStage = 0;
        if (tileCount == 1) {
            // Single-tile fast path: ubActivationList[0] still holds the first-pass activation
            // output, so skip the second LoadTile + reactivation and quantize it directly.
            QuantizeAndCopyTile(0, gmTileD, branchLength, 0, TileLength(branchLength, 0), quantMultiplier);
        } else {
            LoadTile(gmTileC, weightAux, branchLength, 0, TileLength(branchLength, 0), gmmOutPreRowStride,
                     currentStage);
            for (uint32_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
                uint32_t tileOffset = tileIdx * TILE_LENGTH;
                uint32_t tileLength = TileLength(branchLength, tileOffset);
                uint32_t nextStage = NextStage(currentStage);
                uint32_t nextOffset = tileOffset + TILE_LENGTH;
                if (nextOffset < branchLength) {
                    LoadTile(gmTileC, weightAux, branchLength, nextOffset, TileLength(branchLength, nextOffset),
                             gmmOutPreRowStride, nextStage);
                }
                ComputeLoadedTile(currentStage, tileLength, perTokenScale, activationClamp, mulScale);
                QuantizeAndCopyTile(currentStage, gmTileD, branchLength, tileOffset, tileLength, quantMultiplier);
                currentStage = nextStage;
            }
        }
    }

    CATLASS_DEVICE
    AscendC::GlobalTensor<float> GetExpertWeightAux(AscendC::GlobalTensor<int32_t> const& cumsumMM, uint32_t row,
                                                    uint32_t expertPerRank, uint32_t EP, int32_t listLen,
                                                    __gm__ float* gmWeightAux, MatrixCoord const& shapeC,
                                                    uint32_t& weightAuxOffset)
    {
        uint32_t groupIdx = GetGroupIndex(cumsumMM, row, expertPerRank, EP);
        int32_t arrayGroupIdx = listLen == 1 ? 0 : static_cast<int32_t>(groupIdx);
        AscendC::GlobalTensor<float> weightAux;
        weightAux.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
            GetTensorAddr<float>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(gmWeightAux))));
        weightAuxOffset = listLen == 1 ? groupIdx * shapeC.column() : 0;

        return weightAux;
    }

    CATLASS_DEVICE
    void FinishScaleBatches(AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale2,
                            uint32_t scaleBatchStart, uint32_t scaleBatchCount, uint32_t scaleBatchIndex)
    {
        if (scaleBatchCount > 0) {
            FlushScaleBatch(gmPerTokenScale2, scaleBatchStart, scaleBatchCount, scaleBatchIndex % SCALE_BUFFER_COUNT);
            ++scaleBatchIndex;
        }
        DrainScaleBuffers(scaleBatchIndex);
    }

    CATLASS_DEVICE
    void RunScalarSwigluRows(AscendC::GlobalTensor<ElementC> const& gmC,
                             AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale1,
                             AscendC::GlobalTensor<ElementD> const& gmD,
                             AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale2, uint32_t loopStartIdx,
                             uint32_t tasksForIdx, uint32_t branchLength, uint32_t gmmOutPreRowStride,
                             float activationClamp, MatrixCoord const& shapeC, __gm__ float* gmWeightAux,
                             AscendC::GlobalTensor<int32_t> const& cumsumMM, uint32_t MOffset, uint32_t expertPerRank,
                             uint32_t EP, int32_t listLen)
    {
        uint32_t scaleBatchStart = loopStartIdx;
        uint32_t scaleBatchCount = 0;
        uint32_t scaleBatchIndex = 0;
        Duplicate(xLowI16Tensor, INT4_LOW_NIBBLE_MASK, INT4_MASK_ELEMENT_NUM);
        PipeBarrier<PIPE_V>();

        constexpr float DEFAULT_MUL_SCALE = 16.0f;
        for (uint32_t loopIdx = loopStartIdx; loopIdx < loopStartIdx + tasksForIdx; ++loopIdx) {
            auto gmTileC = gmC[static_cast<int64_t>(loopIdx) * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN];
            auto gmTileD = gmD[static_cast<int64_t>(loopIdx) * branchLength];
            uint32_t weightAuxOffset;
            auto weightAux = GetExpertWeightAux(cumsumMM, MOffset + loopIdx, expertPerRank, EP, listLen, gmWeightAux,
                                                shapeC, weightAuxOffset);
            ElementPerTokenScale perTokenScale =
                ::Catlass::Epilogue::Block::detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(
                    ubPerTokenScaleInput, gmPerTokenScale1, loopIdx, loopStartIdx, tasksForIdx);
            uint32_t tileCount = TileCount(branchLength);
            AccumulateSwigluRowMax(gmTileC, branchLength, gmmOutPreRowStride, tileCount, perTokenScale, activationClamp,
                                   weightAux[weightAuxOffset], DEFAULT_MUL_SCALE);
            ElementPerTokenScale rowAbsMax = ReadRowAbsMax();
            uint32_t scaleStage = scaleBatchIndex % SCALE_BUFFER_COUNT;
            // Reuse waits only after both buffers have been launched, allowing scale MTE3 to overlap the next pass.
            if (scaleBatchCount == 0 && scaleBatchIndex >= SCALE_BUFFER_COUNT) {
                WaitScaleBuffer(scaleStage);
            }
            ubPerTokenScaleOutputList[scaleStage].SetValue(scaleBatchCount, rowAbsMax / 127.0f);
            ElementPerTokenScale quantMultiplier = rowAbsMax > 0.0f ? 127.0f / rowAbsMax : 0.0f;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

            WriteQuantizedSwigluRow(gmTileC, branchLength, gmmOutPreRowStride, gmTileD, tileCount, perTokenScale,
                                    activationClamp, quantMultiplier, weightAux[weightAuxOffset], DEFAULT_MUL_SCALE);
            ++scaleBatchCount;
            if (scaleBatchCount == SCALE_BATCH_COUNT) {
                FlushScaleBatch(gmPerTokenScale2, scaleBatchStart, scaleBatchCount, scaleStage);
                scaleBatchStart += scaleBatchCount;
                scaleBatchCount = 0;
                ++scaleBatchIndex;
            }
        }
        FinishScaleBatches(gmPerTokenScale2, scaleBatchStart, scaleBatchCount, scaleBatchIndex);
    }

    CATLASS_DEVICE
    void operator()(AscendC::GlobalTensor<ElementC> const& gmC, MatrixCoord const& shapeC,
                    AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale1, __gm__ float* gmWeightAux,
                    AscendC::GlobalTensor<ElementD> const& gmD, AscendC::GlobalTensor<int32_t> const& cumsumMM,
                    uint32_t MOffset, AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale2,
                    uint32_t expertPerRank, uint32_t EP, int32_t rank, int32_t listLen,
                    Arch::Resource<ArchTag> const& resource, uint32_t epilogueCoreNum = 40,
                    float activationClamp = 0.0f, uint32_t activationCode = 0,
                    float activationParams1 = SwigluOaiActivation::DEFAULT_ALPHA,
                    float activationParams2 = SituActivation::DEFAULT_BETA, uint32_t gmmOutPreRowStride = 1,
                    Callback&& callback = Callback{})
    {
        (void)rank;
        (void)resource;
        activationCode_ = activationCode;
        activationParams1_ = activationParams1;
        activationParams2_ = activationParams2;
        callback();
        uint32_t blockM = shapeC.row();
        uint32_t branchLength = shapeC.column() / 2;
        uint32_t loopStartIdx = 0;
        uint32_t tasksForIdx = 0;
        if (!GetTaskRange(blockM, epilogueCoreNum, loopStartIdx, tasksForIdx)) {
            return;
        }
        if constexpr (ENABLE_A3_OPT) {
            if constexpr (EnableBatched_) {
                if (branchLength >= MIN_BATCH_WIDTH_A3 && branchLength <= MAX_BATCH_WIDTH_A3 &&
                    (branchLength % MIN_BATCH_WIDTH_A3 == 0U) &&
                    (!this->eightRowConfigured_ || branchLength == REDUCE_BATCH_WIDTH)) {
                    if (branchLength == REDUCE_BATCH_WIDTH && this->eightRowsEnabled_ && !this->eightRowConfigured_) {
                        ConfigureEightRows(resource);
                    }
                    RunBatchedRowsA3(gmC, gmPerTokenScale1, gmWeightAux, gmD, cumsumMM, MOffset, gmPerTokenScale2,
                                     expertPerRank, EP, listLen, loopStartIdx, tasksForIdx, branchLength,
                                     gmmOutPreRowStride, activationClamp);
                    return;
                }
            }
            RunScalarSwigluRowsA3(gmC, gmPerTokenScale1, gmD, gmPerTokenScale2, loopStartIdx, tasksForIdx, branchLength,
                                  gmmOutPreRowStride, activationClamp, shapeC, gmWeightAux, cumsumMM, MOffset,
                                  expertPerRank, EP, listLen);
            return;
        } else {
            if constexpr (EnableBatched_) {
                if (branchLength == REDUCE_BATCH_WIDTH || branchLength == FOUR_ROW_BATCH_WIDTH) {
                    if (branchLength == REDUCE_BATCH_WIDTH && this->eightRowsEnabled_ && !this->eightRowConfigured_) {
                        ConfigureEightRows(resource);
                    }
                    RunFourRows(gmC, gmPerTokenScale1, gmWeightAux, gmD, cumsumMM, MOffset, gmPerTokenScale2,
                                expertPerRank, EP, listLen, loopStartIdx, tasksForIdx, branchLength, gmmOutPreRowStride,
                                activationClamp);
                    return;
                }
                for (uint32_t stage = 0; stage < UB_STAGES; ++stage)
                    this->auxCacheValid_[stage] = false;
            }
            RunScalarSwigluRows(gmC, gmPerTokenScale1, gmD, gmPerTokenScale2, loopStartIdx, tasksForIdx, branchLength,
                                gmmOutPreRowStride, activationClamp, shapeC, gmWeightAux, cumsumMM, MOffset,
                                expertPerRank, EP, listLen);
        }
    }

    // Dense shared-expert variant. Bias already points at one expert tensor, so
    // no routed cumsum/group lookup is required.
    CATLASS_DEVICE
    void RunSharedSwigluRows(AscendC::GlobalTensor<ElementC> const& gmC, AscendC::GlobalTensor<ElementD> const& gmD,
                             AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale1,
                             AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale2,
                             AscendC::GlobalTensor<float> const& weightAux, uint32_t loopStartIdx, uint32_t tasksForIdx,
                             uint32_t branchLength, uint32_t gmmOutPreRowStride, float activationClamp)
    {
        uint32_t scaleBatchStart = loopStartIdx;
        uint32_t scaleBatchCount = 0;
        uint32_t scaleBatchIndex = 0;
        Duplicate(xLowI16Tensor, INT4_LOW_NIBBLE_MASK, INT4_MASK_ELEMENT_NUM);
        PipeBarrier<PIPE_V>();

        constexpr float DEFAULT_MUL_SCALE = 16.0f;
        for (uint32_t loopIdx = loopStartIdx; loopIdx < loopStartIdx + tasksForIdx; ++loopIdx) {
            auto gmTileC = gmC[loopIdx * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN];
            auto gmTileD = gmD[loopIdx * branchLength];
            ElementPerTokenScale perTokenScale =
                ::Catlass::Epilogue::Block::detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(
                    ubPerTokenScaleInput, gmPerTokenScale1, loopIdx, loopStartIdx, tasksForIdx);
            uint32_t tileCount = TileCount(branchLength);
            AccumulateSwigluRowMax(gmTileC, branchLength, gmmOutPreRowStride, tileCount, perTokenScale, activationClamp,
                                   weightAux, DEFAULT_MUL_SCALE);

            ElementPerTokenScale rowAbsMax = ReadRowAbsMax();
            uint32_t scaleStage = scaleBatchIndex % SCALE_BUFFER_COUNT;
            if (scaleBatchCount == 0 && scaleBatchIndex >= SCALE_BUFFER_COUNT) {
                WaitScaleBuffer(scaleStage);
            }
            ubPerTokenScaleOutputList[scaleStage].SetValue(scaleBatchCount, rowAbsMax / 127.0f);
            ElementPerTokenScale quantMultiplier = rowAbsMax > 0.0f ? 127.0f / rowAbsMax : 0.0f;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

            WriteQuantizedSwigluRow(gmTileC, branchLength, gmmOutPreRowStride, gmTileD, tileCount, perTokenScale,
                                    activationClamp, quantMultiplier, weightAux, DEFAULT_MUL_SCALE);
            ++scaleBatchCount;
            if (scaleBatchCount == SCALE_BATCH_COUNT) {
                FlushScaleBatch(gmPerTokenScale2, scaleBatchStart, scaleBatchCount, scaleStage);
                scaleBatchStart += scaleBatchCount;
                scaleBatchCount = 0;
                ++scaleBatchIndex;
            }
        }
        FinishScaleBatches(gmPerTokenScale2, scaleBatchStart, scaleBatchCount, scaleBatchIndex);
    }

    CATLASS_DEVICE
    void SharedExpert(AscendC::GlobalTensor<ElementC> const& gmC, MatrixCoord const& shapeC,
                      AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale1,
                      AscendC::GlobalTensor<float> const& weightAux, AscendC::GlobalTensor<ElementD> const& gmD,
                      AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale2,
                      Arch::Resource<ArchTag> const& resource, uint32_t epilogueCoreNum = 40,
                      float activationClamp = 0.0f, uint32_t activationCode = 0,
                      float activationParams1 = SwigluOaiActivation::DEFAULT_ALPHA,
                      float activationParams2 = SituActivation::DEFAULT_BETA, uint32_t gmmOutPreRowStride = 1)
    {
        (void)resource;
        activationCode_ = activationCode;
        activationParams1_ = activationParams1;
        activationParams2_ = activationParams2;
        uint32_t blockM = shapeC.row();
        uint32_t branchLength = shapeC.column() / 2;
        uint32_t loopStartIdx = 0;
        uint32_t tasksForIdx = 0;
        if (!GetTaskRange(blockM, epilogueCoreNum, loopStartIdx, tasksForIdx)) {
            return;
        }
        if constexpr (ENABLE_A3_OPT) {
            RunSharedSwigluRowsA3(gmC, gmD, gmPerTokenScale1, gmPerTokenScale2, weightAux, loopStartIdx, tasksForIdx,
                                  branchLength, gmmOutPreRowStride, activationClamp);
            return;
        }
        RunSharedSwigluRows(gmC, gmD, gmPerTokenScale1, gmPerTokenScale2, weightAux, loopStartIdx, tasksForIdx,
                            branchLength, gmmOutPreRowStride, activationClamp);
    }

private:
    static constexpr float DEFAULT_MUL_SCALE = 16.0f;
    static constexpr uint32_t MIN_BATCH_WIDTH_A3 = detail::VEC_REDUCE_CHUNK_ELEMS;
    static constexpr uint32_t MAX_BATCH_WIDTH_A3 = detail::MAX_BATCH_WIDTH_A3_COMMON;
    static constexpr uint32_t FOUR_ROW_BATCH_WIDTH = 640;
    static constexpr uint32_t FOUR_ROW_BATCH_ROWS = 4;
    static constexpr uint32_t EIGHT_ROW_BATCH_ROWS = 8;
    static constexpr int32_t REDUCE_BATCH_WIDTH = 512;
    static constexpr int32_t REDUCE_CHUNK_ELEMENTS = 64;
    static constexpr int32_t REDUCE_PARTIALS_PER_ROW = REDUCE_BATCH_WIDTH / REDUCE_CHUNK_ELEMENTS;
    static constexpr uint32_t REDUCE_RESULT_STRIDE = BYTE_PER_BLK / sizeof(float);
    static constexpr int32_t REDUCE_CHUNK_STRIDE = REDUCE_CHUNK_ELEMENTS / REDUCE_RESULT_STRIDE;
    static constexpr uint32_t REDUCE_SCRATCH_OFFSET = EIGHT_ROW_BATCH_ROWS * REDUCE_RESULT_STRIDE;

    CATLASS_DEVICE
    bool GetTaskRange(uint32_t blockM, uint32_t epilogueCoreNum, uint32_t& loopStartIdx, uint32_t& tasksForIdx)
    {
        return ::Catlass::Epilogue::Block::detail::SwigluTaskRange(blockM, epilogueCoreNum, loopStartIdx, tasksForIdx);
    }

    CATLASS_DEVICE
    void FlushScaleBatch(AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale, uint32_t gmOffset,
                         uint32_t scaleCount, uint32_t scaleStage)
    {
        ::Catlass::Epilogue::Block::detail::FlushSwigluScaleBatch<LayoutPerTokenScale>(
            gmPerTokenScale, ubPerTokenScaleOutputList[scaleStage], copyUbToGmDequantScale, gmOffset, scaleCount,
            scaleStage);
    }

    CATLASS_DEVICE
    void WaitScaleBuffer(uint32_t scaleStage)
    {
        ::Catlass::Epilogue::Block::detail::WaitSwigluScaleBuffer(scaleStage);
    }

    CATLASS_DEVICE
    void DrainScaleBuffers(uint32_t scaleBatchCount)
    {
        ::Catlass::Epilogue::Block::detail::DrainSwigluScaleBuffers(scaleBatchCount, SCALE_BUFFER_COUNT);
    }

    CATLASS_DEVICE
    static uint32_t TileCount(uint32_t branchLength)
    {
        return ::Catlass::Epilogue::Block::detail::SwigluTileCount<TILE_LENGTH>(branchLength);
    }

    CATLASS_DEVICE
    static uint32_t TileLength(uint32_t branchLength, uint32_t tileOffset)
    {
        return ::Catlass::Epilogue::Block::detail::SwigluTileLength<TILE_LENGTH>(branchLength, tileOffset);
    }

    CATLASS_DEVICE
    static uint32_t NextStage(uint32_t stageId)
    {
        return ::Catlass::Epilogue::Block::detail::SwigluNextStage<UB_STAGES>(stageId);
    }

    CATLASS_DEVICE
    static uint32_t GetGroupIndex(AscendC::GlobalTensor<int32_t> const& cumsumMM, uint32_t globalOffset,
                                  uint32_t expertPerRank, uint32_t EP)
    {
        uint32_t groupIdx = 0;
        uint32_t sum = cumsumMM((EP - 1) * expertPerRank);
        while (globalOffset >= sum && groupIdx < expertPerRank) {
            ++groupIdx;
            sum += cumsumMM((EP - 1) * expertPerRank + groupIdx);
        }
        return groupIdx;
    }

    CATLASS_DEVICE
    void LoadTile(AscendC::GlobalTensor<ElementC> const& gmTileC, AscendC::GlobalTensor<float> const& weightAux,
                  uint32_t branchLength, uint32_t tileOffset, uint32_t tileLength, uint32_t gmRowStride,
                  uint32_t stageId)
    {
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stageId]);
        LayoutC tileLayout{1, tileLength};
        LayoutC gmTileLayout{1, tileLength, gmRowStride};
        copyGmToUbC(ubC, gmTileC[tileOffset], tileLayout, gmTileLayout);
        copyGmToUbC(ubC[TILE_LENGTH], gmTileC[branchLength + tileOffset], tileLayout, gmTileLayout);
        copyGmToUbC(ubC[2 * TILE_LENGTH], gmTileC[gmRowStride + tileOffset], tileLayout, gmTileLayout);
        copyGmToUbC(ubC[3 * TILE_LENGTH], gmTileC[gmRowStride + branchLength + tileOffset], tileLayout, gmTileLayout);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stageId]);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stageId]);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tileLength * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(ubWeightAux, weightAux[tileOffset], copyParams, padParams);
        DataCopyPad(ubWeightAux[TILE_LENGTH], weightAux[branchLength + tileOffset], copyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stageId]);
    }

    CATLASS_DEVICE
    void ComputeLoadedTile(uint32_t stageId, uint32_t tileLength, ElementPerTokenScale perTokenScale,
                           float activationClamp, float reconstructScale)
    {
        if constexpr (ENABLE_A3_OPT) {
            ComputeLoadedTileA3(stageId, tileLength, perTokenScale, activationClamp, reconstructScale);
            return;
        }
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stageId]);
        AscendC::Cast(ubGateFp32, ubC, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubActivation, ubC[2 * TILE_LENGTH], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubGateFp32, ubGateFp32, reconstructScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubGateFp32, ubGateFp32, ubActivation, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubUpFp32, ubC[TILE_LENGTH], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubActivation, ubC[3 * TILE_LENGTH], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stageId]);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubUpFp32, ubUpFp32, reconstructScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubUpFp32, ubUpFp32, ubActivation, tileLength);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stageId]);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubGateFp32, ubGateFp32, ubWeightAux, tileLength);
        AscendC::Add(ubUpFp32, ubUpFp32, ubWeightAux[TILE_LENGTH], tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stageId]);

        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubGateFp32, ubGateFp32, perTokenScale, tileLength);
        AscendC::Muls(ubUpFp32, ubUpFp32, perTokenScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        Activation::Compute(ubActivation, ubGateFp32, ubUpFp32, sharedTmpBuffer, tileLength, activationClamp,
                            activationCode_, activationParams1_, activationParams2_);
    }

    CATLASS_DEVICE
    void ConfigureEightRows(Arch::Resource<ArchTag> const& resource)
    {
        static constexpr size_t C_TILE_BYTES = C_TILES_PER_STAGE * BATCH_TILE_LENGTH * sizeof(ElementC);
        static constexpr size_t WEIGHT_AUX_BYTES = WEIGHT_AUX_COUNT * BATCH_AUX_STRIDE * sizeof(float);
        static constexpr size_t PACKED_TILE_BYTES = BATCH_TILE_LENGTH / INT4_NUM_PER_BYTE;
        static constexpr size_t FP32_TILE_BYTES = BATCH_TILE_LENGTH * sizeof(float);
        static constexpr size_t UP_TILE_BYTES = FP32_TILE_BYTES + BATCH_REDUCE_SCRATCH * sizeof(float);
        static constexpr size_t D_TILE_BYTES = BATCH_TILE_LENGTH * sizeof(ElementD);
        static constexpr size_t EIGHT_BUFFER_BYTES =
            UB_STAGES * (C_TILE_BYTES + WEIGHT_AUX_BYTES + PACKED_TILE_BYTES + PACKED_TILE_BYTES) + FP32_TILE_BYTES +
            UP_TILE_BYTES + FP32_TILE_BYTES + D_TILE_BYTES + INT4_MASK_BYTES_PER_REPEAT +
            SCALE_BUFFER_COUNT * SCALE_BUFFER_BYTES + ROW_MAX_BYTES + SCALE_INPUT_BYTES + EXPERT_COUNT_CACHE_BYTES;
        static_assert(REDUCE_BATCH_WIDTH <= BATCH_AUX_STRIDE, "Eight-row auxiliary weights exceed their UB stride");
        static_assert(EIGHT_BUFFER_BYTES <= BUFFER_SIZE, "Eight-row layout must not exceed default UB footprint");
        static_assert(EIGHT_BUFFER_BYTES + Activation::MIN_SHARED_TMP_BYTES <= ArchTag::UB_SIZE,
                      "Eight-row double buffers exceed UB");
        size_t offset = 0;
        for (uint32_t stage = 0; stage < UB_STAGES; ++stage) {
            ubCList[stage] = resource.ubBuf.template GetBufferByByte<ElementC>(offset);
            offset += C_TILE_BYTES;
            ubWeightAuxList[stage] = resource.ubBuf.template GetBufferByByte<float>(offset);
            offset += WEIGHT_AUX_BYTES;
            xHighI4TensorList[stage] = resource.ubBuf.template GetBufferByByte<int4b_t>(offset);
            offset += PACKED_TILE_BYTES;
            xLowI4TensorList[stage] = resource.ubBuf.template GetBufferByByte<int4b_t>(offset);
            offset += PACKED_TILE_BYTES;
            this->auxCacheValid_[stage] = false;
            if constexpr (ENABLE_A3_OPT) {
                this->auxCacheValidA3_[stage] = false;
                this->auxCacheBasePtr_[stage] = 0;
                this->auxCacheListLen_[stage] = 0;
            }
        }
        ubGateFp32 = resource.ubBuf.template GetBufferByByte<float>(offset);
        offset += FP32_TILE_BYTES;
        ubUpFp32 = resource.ubBuf.template GetBufferByByte<float>(offset);
        offset += UP_TILE_BYTES;
        ubActivation = resource.ubBuf.template GetBufferByByte<float>(offset);
        offset += FP32_TILE_BYTES;
        ubD = resource.ubBuf.template GetBufferByByte<ElementD>(offset);
        offset += D_TILE_BYTES;
        xLowI16Tensor = resource.ubBuf.template GetBufferByByte<int16_t>(offset);
        offset += INT4_MASK_BYTES_PER_REPEAT;
        for (uint32_t stage = 0; stage < SCALE_BUFFER_COUNT; ++stage) {
            ubPerTokenScaleOutputList[stage] = resource.ubBuf.template GetBufferByByte<float>(offset);
            offset += SCALE_BUFFER_BYTES;
        }
        ubRowAbsMax = resource.ubBuf.template GetBufferByByte<float>(offset);
        offset += ROW_MAX_BYTES;
        ubPerTokenScaleInput = resource.ubBuf.template GetBufferByByte<float>(offset);
        offset += SCALE_INPUT_BYTES;
        if constexpr (ENABLE_A3_OPT) {
            this->ubExpertCounts_ = resource.ubBuf.template GetBufferByByte<int32_t>(offset);
            this->expertCountsCachedA3_ = false;
            this->expertCountsAddrA3_ = 0;
            this->expertCountsEprA3_ = 0;
            offset += EXPERT_COUNT_CACHE_BYTES;
        }
        sharedTmpBuffer = resource.ubBuf.template GetBufferByByte<uint8_t>(offset);
        Duplicate(xLowI16Tensor, INT4_LOW_NIBBLE_MASK, INT4_MASK_ELEMENT_NUM);
        AscendC::PipeBarrier<PIPE_V>();
        this->batchTileLength_ = BATCH_TILE_LENGTH;
        this->batchAuxStride_ = BATCH_AUX_STRIDE;
        this->eightRowConfigured_ = true;
    }

    CATLASS_DEVICE
    void ComputeLoadedFourRows(uint32_t stageId, uint32_t tileLength, float const* scales, uint32_t rows,
                               uint32_t width, float activationClamp, float reconstructScale)
    {
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stageId]);
        AscendC::Cast(ubGateFp32, ubC, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubActivation, ubC[2 * this->batchTileLength_], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubGateFp32, ubGateFp32, reconstructScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubGateFp32, ubGateFp32, ubActivation, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubUpFp32, ubC[this->batchTileLength_], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubActivation, ubC[3 * this->batchTileLength_], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stageId]);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubUpFp32, ubUpFp32, reconstructScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubUpFp32, ubUpFp32, ubActivation, tileLength);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stageId]);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Add(ubGateFp32[row * width], ubGateFp32[row * width], ubWeightAux, width);
            AscendC::Add(ubUpFp32[row * width], ubUpFp32[row * width], ubWeightAux[this->batchAuxStride_], width);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stageId]);

        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Muls(ubGateFp32[row * width], ubGateFp32[row * width], scales[row], width);
            AscendC::Muls(ubUpFp32[row * width], ubUpFp32[row * width], scales[row], width);
        }
        AscendC::PipeBarrier<PIPE_V>();
        Activation::Compute(ubActivation, ubGateFp32, ubUpFp32, sharedTmpBuffer, tileLength, activationClamp,
                            activationCode_, activationParams1_, activationParams2_);
    }

    CATLASS_DEVICE
    uint32_t FourRowCount(AscendC::GlobalTensor<int32_t> const& sums, uint32_t offset, uint32_t row, uint32_t end,
                          uint32_t epr, uint32_t ep)
    {
        const uint32_t group = GetGroupIndex(sums, offset + row, epr, ep);
        uint32_t rows = 1;
        const uint32_t maxRows =
            this->batchTileLength_ == BATCH_TILE_LENGTH ? EIGHT_ROW_BATCH_ROWS : FOUR_ROW_BATCH_ROWS;
        while (rows < maxRows && row + rows < end && GetGroupIndex(sums, offset + row + rows, epr, ep) == group)
            ++rows;
        return rows;
    }

    CATLASS_DEVICE
    void LoadFourRows(AscendC::GlobalTensor<ElementC> const& input, __gm__ float* aux, uint32_t group, int32_t listLen,
                      uint32_t row, uint32_t rows, uint32_t width, uint32_t stride, uint32_t stage)
    {
        AscendC::GlobalTensor<float> weights;
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
            GetTensorAddr<float>(listLen == 1 ? 0 : group, reinterpret_cast<GM_ADDR>(aux))));
        const uint32_t base = listLen == 1 ? group * 2 * width : 0;
        const uint64_t auxAddress =
            reinterpret_cast<uint64_t>(weights.GetPhyAddr()) + static_cast<uint64_t>(base) * sizeof(float);
        const bool auxHit = this->auxCacheValid_[stage] && this->auxCacheAddress_[stage] == auxAddress &&
                            this->auxCacheGroup_[stage] == group && this->auxCacheWidth_[stage] == width;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stage]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stage]);
        const uint64_t source = static_cast<uint64_t>(row) * stride * MSD_ROWS_PER_TOKEN;
        LayoutC ubLayout{rows, width};
        LayoutC gmLayout{rows, width, stride * MSD_ROWS_PER_TOKEN};
        copyGmToUbC(ubCList[stage], input[source], ubLayout, gmLayout);
        copyGmToUbC(ubCList[stage][this->batchTileLength_], input[source + width], ubLayout, gmLayout);
        copyGmToUbC(ubCList[stage][2 * this->batchTileLength_], input[source + stride], ubLayout, gmLayout);
        copyGmToUbC(ubCList[stage][3 * this->batchTileLength_], input[source + stride + width], ubLayout, gmLayout);
        if (!auxHit) {
            DataCopyExtParams cp{1, static_cast<uint32_t>(width * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(ubWeightAuxList[stage], weights[base], cp, pad);
            DataCopyPad(ubWeightAuxList[stage][this->batchAuxStride_], weights[base + width], cp, pad);
        }
        this->auxCacheValid_[stage] = true;
        this->auxCacheAddress_[stage] = auxAddress;
        this->auxCacheGroup_[stage] = group;
        this->auxCacheWidth_[stage] = width;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stage]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stage]);
    }

    CATLASS_DEVICE
    void ReduceFourRowAbsMax(uint32_t rows, uint32_t width)
    {
        // One Abs over the batch, with an independent aligned result and scratch per row.
        constexpr uint32_t EIGHT_ROW_REDUCE_ELEMENTS = EIGHT_ROW_BATCH_ROWS * REDUCE_BATCH_WIDTH;
        static_assert(REDUCE_BATCH_WIDTH == REDUCE_CHUNK_ELEMENTS * REDUCE_RESULT_STRIDE,
                      "One UB block must hold all partial maxima for one token");
        static_assert(REDUCE_CHUNK_ELEMENTS % REDUCE_RESULT_STRIDE == 0,
                      "Each partial reduction must start on a UB block boundary");
        static_assert(EIGHT_ROW_REDUCE_ELEMENTS <= BATCH_TILE_LENGTH, "Eight-row reduction input tile bound");
        static_assert(REDUCE_SCRATCH_OFFSET + EIGHT_ROW_REDUCE_ELEMENTS <= BATCH_TILE_LENGTH + BATCH_REDUCE_SCRATCH,
                      "Eight-row reduction scratch bound");
        static_assert(REDUCE_SCRATCH_OFFSET + FOUR_ROW_BATCH_ROWS * FOUR_ROW_BATCH_WIDTH <= TILE_LENGTH,
                      "Four-row reduction scratch bound");
        AscendC::Abs(ubGateFp32, ubActivation, rows * width);
        AscendC::PipeBarrier<PIPE_V>();
        if (width == REDUCE_BATCH_WIDTH) {
            // Eight 64-element partial maxima per token, then one maximum per token.
            AscendC::WholeReduceMax(ubUpFp32[REDUCE_SCRATCH_OFFSET], ubGateFp32, REDUCE_CHUNK_ELEMENTS,
                                    rows * REDUCE_PARTIALS_PER_ROW, 1, 1, REDUCE_CHUNK_STRIDE,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax(ubUpFp32, ubUpFp32[REDUCE_SCRATCH_OFFSET], REDUCE_PARTIALS_PER_ROW, rows, 1, 1, 1,
                                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t j = 0; j < rows; ++j) {
                AscendC::ReduceMax<float>(ubUpFp32[j * REDUCE_RESULT_STRIDE], ubGateFp32[j * width],
                                          ubUpFp32[REDUCE_SCRATCH_OFFSET + j * width], width, false);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    }

    CATLASS_DEVICE
    void PrepareFourRowQuantScales(AscendC::GlobalTensor<float> const& outputScale, uint32_t rows, uint32_t width,
                                   uint32_t& scaleStart, uint32_t& scaleCount, uint32_t& scaleIndex,
                                   float* quantMultipliers)
    {
        for (uint32_t j = 0; j < rows; ++j) {
            const float maximum = ubUpFp32.GetValue(width == REDUCE_BATCH_WIDTH ? j : j * REDUCE_RESULT_STRIDE);
            const uint32_t scaleStage = scaleIndex % SCALE_BUFFER_COUNT;
            if (scaleCount == 0 && scaleIndex >= SCALE_BUFFER_COUNT) {
                WaitScaleBuffer(scaleStage);
            }
            ubPerTokenScaleOutputList[scaleStage].SetValue(scaleCount, maximum / 127.0f);
            quantMultipliers[j] = maximum > 0.0f ? 127.0f / maximum : 0.0f;
            if (++scaleCount == SCALE_BATCH_COUNT) {
                FlushScaleBatch(outputScale, scaleStart, scaleCount, scaleStage);
                scaleStart += scaleCount;
                scaleCount = 0;
                ++scaleIndex;
            }
        }
    }

    CATLASS_DEVICE
    void RunFourRows(AscendC::GlobalTensor<ElementC> const& input, AscendC::GlobalTensor<float> const& inputScale,
                     __gm__ float* aux, AscendC::GlobalTensor<ElementD> const& output,
                     AscendC::GlobalTensor<int32_t> const& sums, uint32_t offset,
                     AscendC::GlobalTensor<float> const& outputScale, uint32_t epr, uint32_t ep, int32_t listLen,
                     uint32_t first, uint32_t count, uint32_t width, uint32_t stride, float clamp)
    {
        if (count == 0)
            return;
        uint32_t row = first, end = first + count, stage = 0;
        uint32_t rows = FourRowCount(sums, offset, row, end, epr, ep);
        LoadFourRows(input, aux, GetGroupIndex(sums, offset + row, epr, ep), listLen, row, rows, width, stride, stage);
        uint32_t scaleStart = first, scaleCount = 0, scaleIndex = 0;
        Duplicate(xLowI16Tensor, INT4_LOW_NIBBLE_MASK, INT4_MASK_ELEMENT_NUM);
        PipeBarrier<PIPE_V>();
        while (row < end) {
            float scales[8];
            for (uint32_t j = 0; j < rows; ++j)
                scales[j] = ::Catlass::Epilogue::Block::detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(
                    ubPerTokenScaleInput, inputScale, row + j, first, count);
            const uint32_t next = row + rows, nextStage = NextStage(stage);
            uint32_t nextRows = 0;
            if (next < end) {
                nextRows = FourRowCount(sums, offset, next, end, epr, ep);
                LoadFourRows(input, aux, GetGroupIndex(sums, offset + next, epr, ep), listLen, next, nextRows, width,
                             stride, nextStage);
            }
            ComputeLoadedFourRows(stage, rows * width, scales, rows, width, clamp, 16.0f);
            ReduceFourRowAbsMax(rows, width);
            float quantMultipliers[8];
            PrepareFourRowQuantScales(outputScale, rows, width, scaleStart, scaleCount, scaleIndex, quantMultipliers);
            QuantizeAndCopyFourRows(stage, output[row * width], width, rows, quantMultipliers);
            row = next;
            rows = nextRows;
            stage = nextStage;
        }
        if (scaleCount > 0) {
            FlushScaleBatch(outputScale, scaleStart, scaleCount, scaleIndex % SCALE_BUFFER_COUNT);
            ++scaleIndex;
        }
        DrainScaleBuffers(scaleIndex);
    }

    CATLASS_DEVICE
    void WriteFourRowLowNibbles(uint32_t stageId, AscendC::GlobalTensor<ElementD> const& gmTileD, uint32_t width,
                                uint32_t tileLength, DataCopyExtParams const& outputCopy)
    {
        auto& xLowI4Tensor = xLowI4TensorList[stageId];
        auto ubQuantF16 = ubGateFp32.template ReinterpretCast<half>();
        auto xLowHalfTensor = ubUpFp32.template ReinterpretCast<half>();
        auto xLowHalfTensor2 = xLowHalfTensor[this->batchTileLength_];
        uint32_t lenVk = tileLength / INT4_MASK_BYTES_PER_REPEAT;
        uint32_t lastLenVk = (tileLength % INT4_MASK_BYTES_PER_REPEAT) / INT4_MASK_ELEMENT_BYTES;
        // A 128-element activation tail has no full 256-element group.
        // Avoid issuing a vector instruction with a zero repeat count.
        if (lenVk > 0) {
            And(xLowHalfTensor.template ReinterpretCast<int16_t>(), ubD.template ReinterpretCast<int16_t>(),
                xLowI16Tensor, INT4_MASK_ELEMENT_NUM, lenVk, {1, 1, 1, 8, 8, 0});
        }
        if (lastLenVk > 0) {
            And(xLowHalfTensor[lenVk * INT4_MASK_ELEMENT_NUM].template ReinterpretCast<int16_t>(),
                ubD[lenVk * INT4_MASK_BYTES_PER_REPEAT].template ReinterpretCast<int16_t>(), xLowI16Tensor, lastLenVk,
                1, {1, 1, 1, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        Cast(xLowHalfTensor2, xLowHalfTensor.template ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE,
             tileLength);
        PipeBarrier<PIPE_V>();
        Adds(ubQuantF16, xLowHalfTensor2, static_cast<half>(INT4_LOW_NIBBLE_BIAS), tileLength);
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
        Cast(xLowI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        DataCopyPad(gmTileD[width / INT4_NUM_PER_BYTE], xLowI4Tensor.template ReinterpretCast<int8_t>(), outputCopy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
    }

    CATLASS_DEVICE
    void QuantizeAndCopyFourRows(uint32_t stageId, AscendC::GlobalTensor<ElementD> const& gmTileD, uint32_t width,
                                 uint32_t rows, float const* multipliers)
    {
        const uint32_t tileLength = rows * width;
        auto ubQuantS32 = ubGateFp32.template ReinterpretCast<int32_t>();
        auto ubQuantF16 = ubGateFp32.template ReinterpretCast<half>();
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Muls(ubGateFp32[row * width], ubActivation[row * width], multipliers[row], width);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubQuantS32, ubGateFp32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::Cast(ubQuantF16, ubQuantS32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubD, ubQuantF16, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();

        auto& xHighI4Tensor = xHighI4TensorList[stageId];
        Cast(ubQuantF16, ubD, AscendC::RoundMode::CAST_NONE, tileLength);
        PipeBarrier<PIPE_V>();
        Muls(ubQuantF16, ubQuantF16, static_cast<half>(INT4_HIGH_NIBBLE_SCALE), tileLength);
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);
        Cast(xHighI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_FLOOR, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        const uint32_t packedRowBytes = width / INT4_NUM_PER_BYTE;
        DataCopyExtParams outputCopy{static_cast<uint16_t>(rows), packedRowBytes, 0, packedRowBytes, 0};
        DataCopyPad(gmTileD, xHighI4Tensor.template ReinterpretCast<int8_t>(), outputCopy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);

        WriteFourRowLowNibbles(stageId, gmTileD, width, tileLength, outputCopy);
    }

    CATLASS_DEVICE
    void QuantizeAndCopyTile(uint32_t stageId, AscendC::GlobalTensor<ElementD> const& gmTileD, uint32_t branchLength,
                             uint32_t tileOffset, uint32_t tileLength, ElementPerTokenScale quantMultiplier)
    {
        if constexpr (ENABLE_A3_OPT) {
            QuantizeAndCopyTileA3(stageId, gmTileD, branchLength, tileOffset, tileLength, quantMultiplier);
            return;
        }
        auto ubQuantS32 = ubGateFp32.template ReinterpretCast<int32_t>();
        auto ubQuantF16 = ubGateFp32.template ReinterpretCast<half>();
        AscendC::Muls(ubGateFp32, ubActivation, quantMultiplier, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubQuantS32, ubGateFp32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::Cast(ubQuantF16, ubQuantS32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubD, ubQuantF16, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();

        auto& xHighI4Tensor = xHighI4TensorList[stageId];
        auto& xLowI4Tensor = xLowI4TensorList[stageId];
        Cast(ubQuantF16, ubD, AscendC::RoundMode::CAST_NONE, tileLength);
        PipeBarrier<PIPE_V>();
        Muls(ubQuantF16, ubQuantF16, static_cast<half>(INT4_HIGH_NIBBLE_SCALE), tileLength);
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);
        Cast(xHighI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_FLOOR, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        DataCopy(gmTileD[tileOffset / INT4_NUM_PER_BYTE], xHighI4Tensor.template ReinterpretCast<int8_t>(),
                 tileLength / INT4_NUM_PER_BYTE);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);

        auto xLowHalfTensor = ubActivation.template ReinterpretCast<half>();
        auto xLowHalfTensor2 = xLowHalfTensor[TILE_LENGTH];
        uint32_t lenVk = tileLength / INT4_MASK_BYTES_PER_REPEAT;
        uint32_t lastLenVk = (tileLength % INT4_MASK_BYTES_PER_REPEAT) / INT4_MASK_ELEMENT_BYTES;
        if (lenVk > 0) {
            And(xLowHalfTensor.template ReinterpretCast<int16_t>(), ubD.template ReinterpretCast<int16_t>(),
                xLowI16Tensor, INT4_MASK_ELEMENT_NUM, lenVk, {1, 1, 1, 8, 8, 0});
        }
        if (lastLenVk > 0) {
            And(xLowHalfTensor[lenVk * INT4_MASK_ELEMENT_NUM].template ReinterpretCast<int16_t>(),
                ubD[lenVk * INT4_MASK_BYTES_PER_REPEAT].template ReinterpretCast<int16_t>(), xLowI16Tensor, lastLenVk,
                1, {1, 1, 1, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        Cast(xLowHalfTensor2, xLowHalfTensor.template ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE,
             tileLength);
        PipeBarrier<PIPE_V>();
        Adds(ubQuantF16, xLowHalfTensor2, static_cast<half>(INT4_LOW_NIBBLE_BIAS), tileLength);
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
        Cast(xLowI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        DataCopy(gmTileD[branchLength / INT4_NUM_PER_BYTE + tileOffset / INT4_NUM_PER_BYTE],
                 xLowI4Tensor.template ReinterpretCast<int8_t>(), tileLength / INT4_NUM_PER_BYTE);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
    }

    CATLASS_DEVICE
    void ResetRowAbsMax()
    {
        ::Catlass::Epilogue::Block::detail::ResetSwigluRowAbsMax(ubRowAbsMax);
    }

    CATLASS_DEVICE
    void AccumulateRowAbsMax(uint32_t tileLength)
    {
        AscendC::Abs(ubGateFp32, ubActivation, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(ubUpFp32, ubGateFp32, ubUpFp32, tileLength, false);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(ubRowAbsMax, ubRowAbsMax, ubUpFp32, 1);
        AscendC::PipeBarrier<PIPE_V>();
    }

    CATLASS_DEVICE
    ElementPerTokenScale ReadRowAbsMax()
    {
        return ::Catlass::Epilogue::Block::detail::ReadSwigluRowAbsMax(ubRowAbsMax);
    }

    CATLASS_DEVICE
    static void ResolveWeightAuxA3(uint32_t groupIdx, int32_t listLen, __gm__ float* gmWeightAux, uint32_t shapeCCol,
                                   uint32_t& cachedGroup, AscendC::GlobalTensor<float>& cachedWeightAux,
                                   uint32_t& cachedWeightAuxOffset, uint64_t& cachedAuxAddress)
    {
        if (groupIdx != cachedGroup) {
            int32_t arrayGroupIdx = listLen == 1 ? 0 : static_cast<int32_t>(groupIdx);
            cachedWeightAux.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                GetTensorAddr<float>(arrayGroupIdx, reinterpret_cast<GM_ADDR>(gmWeightAux))));
            cachedWeightAuxOffset = listLen == 1 ? groupIdx * shapeCCol : 0U;
            cachedAuxAddress = reinterpret_cast<uint64_t>(cachedWeightAux.GetPhyAddr()) +
                               static_cast<uint64_t>(cachedWeightAuxOffset) * sizeof(float);
            cachedGroup = groupIdx;
        }
    }

    CATLASS_DEVICE
    bool LoadExpertCountCacheA3(AscendC::GlobalTensor<int32_t> const& sums, uint32_t ep, uint32_t epr,
                                uint32_t tasksForIdx)
    {
        if (epr > EXPERT_COUNT_CACHE_COUNT) {
            return false;
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(sums[(ep - 1U) * epr].GetPhyAddr());
        if (this->expertCountsCachedA3_ && this->expertCountsAddrA3_ == addr && this->expertCountsEprA3_ == epr) {
            return true;
        }
        constexpr uint32_t MIN_ROWS_FOR_COUNT_CACHE_A3 = 3U;
        if (tasksForIdx < MIN_ROWS_FOR_COUNT_CACHE_A3) {
            return false;
        }
        DataCopyExtParams countCopy{1, static_cast<uint32_t>(epr * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> countPad{false, 0, 0, 0};
        DataCopyPad(this->ubExpertCounts_, sums[(ep - 1U) * epr], countCopy, countPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        this->expertCountsCachedA3_ = true;
        this->expertCountsAddrA3_ = addr;
        this->expertCountsEprA3_ = epr;
        return true;
    }

    CATLASS_DEVICE
    uint32_t ReadCachedExpertCountA3(AscendC::GlobalTensor<int32_t> const& sums, uint32_t ep, uint32_t epr,
                                     uint32_t groupIdx, bool useUb) const
    {
        if (useUb) {
            return static_cast<uint32_t>(this->ubExpertCounts_.GetValue(groupIdx));
        }
        return static_cast<uint32_t>(sums.GetValue((ep - 1U) * epr + groupIdx));
    }

    CATLASS_DEVICE
    void AdvanceExpertCursorA3(AscendC::GlobalTensor<int32_t> const& sums, uint32_t ep, uint32_t epr,
                               uint32_t globalOffset, bool useUb, uint32_t& group, uint32_t& groupStart,
                               uint32_t& groupEnd) const
    {
        while (globalOffset >= groupEnd && group + 1U < epr) {
            groupStart = groupEnd;
            ++group;
            groupEnd += ReadCachedExpertCountA3(sums, ep, epr, group, useUb);
        }
    }

    CATLASS_DEVICE
    void InitExpertCursorA3(AscendC::GlobalTensor<int32_t> const& sums, uint64_t sumsAddr, uint32_t ep, uint32_t epr,
                            uint32_t globalOffset, bool useUb, uint32_t& group, uint32_t& groupStart,
                            uint32_t& groupEnd) const
    {
        if (this->expertCursorValidA3_ && this->expertCursorAddrA3_ == sumsAddr && this->expertCursorEprA3_ == epr &&
            globalOffset >= this->expertCursorGroupStartA3_) {
            group = this->expertCursorGroupA3_;
            groupStart = this->expertCursorGroupStartA3_;
            groupEnd = this->expertCursorGroupEndA3_;
        } else {
            group = 0U;
            groupStart = 0U;
            groupEnd = ReadCachedExpertCountA3(sums, ep, epr, 0U, useUb);
        }
        AdvanceExpertCursorA3(sums, ep, epr, globalOffset, useUb, group, groupStart, groupEnd);
    }

    CATLASS_DEVICE
    void SaveExpertCursorA3(uint64_t sumsAddr, uint32_t epr, uint32_t group, uint32_t groupStart, uint32_t groupEnd)
    {
        this->expertCursorValidA3_ = true;
        this->expertCursorAddrA3_ = sumsAddr;
        this->expertCursorEprA3_ = epr;
        this->expertCursorGroupA3_ = group;
        this->expertCursorGroupStartA3_ = groupStart;
        this->expertCursorGroupEndA3_ = groupEnd;
    }

    CATLASS_DEVICE
    void UpdateAuxCacheA3(uint32_t stageId, uint64_t auxBasePtr, int32_t listLen, uint64_t auxAddress, uint32_t group,
                          uint32_t width)
    {
        this->auxCacheValidA3_[stageId] = true;
        this->auxCacheBasePtr_[stageId] = auxBasePtr;
        this->auxCacheListLen_[stageId] = listLen;
        this->auxCacheAddressA3_[stageId] = auxAddress;
        this->auxCacheGroupA3_[stageId] = group;
        this->auxCacheWidthA3_[stageId] = width;
    }

    CATLASS_DEVICE
    bool CheckAndUpdateAuxCacheA3(uint32_t stageId, uint64_t auxBasePtr, int32_t listLen, uint64_t auxAddress,
                                  uint32_t group, uint32_t width)
    {
        const bool hit = this->auxCacheValidA3_[stageId] && this->auxCacheBasePtr_[stageId] == auxBasePtr &&
                         this->auxCacheListLen_[stageId] == listLen &&
                         this->auxCacheAddressA3_[stageId] == auxAddress && this->auxCacheGroupA3_[stageId] == group &&
                         this->auxCacheWidthA3_[stageId] == width;
        UpdateAuxCacheA3(stageId, auxBasePtr, listLen, auxAddress, group, width);
        return hit;
    }

    CATLASS_DEVICE
    uint32_t BatchRowCountA3(uint32_t offset, uint32_t row, uint32_t end, uint32_t groupEnd, uint32_t width) const
    {
        uint32_t maxRows = this->batchTileLength_ / width;
        if (maxRows > EIGHT_ROW_BATCH_ROWS) {
            maxRows = EIGHT_ROW_BATCH_ROWS;
        }
        if (maxRows == 0U) {
            maxRows = 1U;
        }
        uint32_t rows = end - row;
        if (rows > maxRows) {
            rows = maxRows;
        }
        const uint32_t globalOffset = offset + row;
        if (groupEnd > globalOffset) {
            const uint32_t remainingInExpert = groupEnd - globalOffset;
            if (rows > remainingInExpert) {
                rows = remainingInExpert;
            }
        }
        return rows;
    }

    CATLASS_DEVICE
    void LoadSingleTileRowA3(AscendC::GlobalTensor<ElementC> const& gmTileC,
                             AscendC::GlobalTensor<float> const& weightAux, uint32_t branchLength, uint32_t gmRowStride,
                             uint32_t stageId, bool skipAuxCopy)
    {
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stageId]);
        LayoutC tileLayout{1, branchLength};
        LayoutC gmTileLayout{1, branchLength, gmRowStride};
        copyGmToUbC(ubC, gmTileC, tileLayout, gmTileLayout);
        copyGmToUbC(ubC[TILE_LENGTH], gmTileC[branchLength], tileLayout, gmTileLayout);
        copyGmToUbC(ubC[2 * TILE_LENGTH], gmTileC[gmRowStride], tileLayout, gmTileLayout);
        copyGmToUbC(ubC[3 * TILE_LENGTH], gmTileC[gmRowStride + branchLength], tileLayout, gmTileLayout);
        if (!skipAuxCopy) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(branchLength * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
            DataCopyPad(ubWeightAux, weightAux, copyParams, padParams);
            DataCopyPad(ubWeightAux[TILE_LENGTH], weightAux[branchLength], copyParams, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stageId]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stageId]);
    }

    CATLASS_DEVICE
    void ComputeLoadedTileA3(uint32_t stageId, uint32_t tileLength, ElementPerTokenScale perTokenScale,
                             float activationClamp, float reconstructScale)
    {
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stageId]);
        AscendC::Cast(ubGateFp32, ubC, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubUpFp32, ubC[TILE_LENGTH], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubActivation, ubC[2 * TILE_LENGTH], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubGateFp32, ubGateFp32, reconstructScale, tileLength);
        AscendC::Muls(ubUpFp32, ubUpFp32, reconstructScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubGateFp32, ubGateFp32, ubActivation, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubActivation, ubC[3 * TILE_LENGTH], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stageId]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stageId]);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubUpFp32, ubUpFp32, ubActivation, tileLength);
        AscendC::Add(ubGateFp32, ubGateFp32, ubWeightAux, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubUpFp32, ubUpFp32, ubWeightAux[TILE_LENGTH], tileLength);
        AscendC::Muls(ubGateFp32, ubGateFp32, perTokenScale, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stageId]);

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubUpFp32, ubUpFp32, perTokenScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        Activation::Compute(ubActivation, ubGateFp32, ubUpFp32, sharedTmpBuffer, tileLength, activationClamp,
                            activationCode_, activationParams1_, activationParams2_);
    }

    CATLASS_DEVICE
    void QuantizeAndCopyTileA3(uint32_t stageId, AscendC::GlobalTensor<ElementD> const& gmTileD, uint32_t branchLength,
                               uint32_t tileOffset, uint32_t tileLength, ElementPerTokenScale quantMultiplier)
    {
        auto ubQuantS32 = ubGateFp32.template ReinterpretCast<int32_t>();
        auto ubQuantF16 = ubGateFp32.template ReinterpretCast<half>();
        AscendC::Muls(ubGateFp32, ubActivation, quantMultiplier, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubQuantS32, ubGateFp32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::Cast(ubQuantF16, ubQuantS32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubD, ubQuantF16, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();

        // ubQuantF16 already holds exact integer values in [-127, 127] as half, so skip
        // casting ubD back to fp16 and overlap high-nibble scaling with low-nibble masking.
        auto& xHighI4Tensor = xHighI4TensorList[stageId];
        auto& xLowI4Tensor = xLowI4TensorList[stageId];
        auto xLowHalfTensor = ubActivation.template ReinterpretCast<half>();
        auto xLowHalfTensor2 = xLowHalfTensor[TILE_LENGTH];
        uint32_t lenVk = tileLength / INT4_MASK_BYTES_PER_REPEAT;
        uint32_t lastLenVk = (tileLength % INT4_MASK_BYTES_PER_REPEAT) / INT4_MASK_ELEMENT_BYTES;
        Muls(ubQuantF16, ubQuantF16, static_cast<half>(INT4_HIGH_NIBBLE_SCALE), tileLength);
        if (lenVk > 0) {
            And(xLowHalfTensor.template ReinterpretCast<int16_t>(), ubD.template ReinterpretCast<int16_t>(),
                xLowI16Tensor, INT4_MASK_ELEMENT_NUM, lenVk, {1, 1, 1, 8, 8, 0});
        }
        if (lastLenVk > 0) {
            And(xLowHalfTensor[lenVk * INT4_MASK_ELEMENT_NUM].template ReinterpretCast<int16_t>(),
                ubD[lenVk * INT4_MASK_BYTES_PER_REPEAT].template ReinterpretCast<int16_t>(), xLowI16Tensor, lastLenVk,
                1, {1, 1, 1, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);
        Cast(xHighI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_FLOOR, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        DataCopy(gmTileD[tileOffset / INT4_NUM_PER_BYTE], xHighI4Tensor.template ReinterpretCast<int8_t>(),
                 tileLength / INT4_NUM_PER_BYTE);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);

        Cast(xLowHalfTensor2, xLowHalfTensor.template ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE,
             tileLength);
        PipeBarrier<PIPE_V>();
        Adds(ubQuantF16, xLowHalfTensor2, static_cast<half>(INT4_LOW_NIBBLE_BIAS), tileLength);
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
        Cast(xLowI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        DataCopy(gmTileD[branchLength / INT4_NUM_PER_BYTE + tileOffset / INT4_NUM_PER_BYTE],
                 xLowI4Tensor.template ReinterpretCast<int8_t>(), tileLength / INT4_NUM_PER_BYTE);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
    }

    CATLASS_DEVICE
    void LoadBatchedRowsA3(AscendC::GlobalTensor<ElementC> const& input, __gm__ float* aux, uint32_t group,
                           int32_t listLen, uint32_t row, uint32_t rows, uint32_t width, uint32_t stride,
                           uint32_t stageId)
    {
        const uint64_t auxBasePtr = reinterpret_cast<uint64_t>(aux);
        const bool fastHit = this->auxCacheValidA3_[stageId] && this->auxCacheBasePtr_[stageId] == auxBasePtr &&
                             this->auxCacheListLen_[stageId] == listLen && this->auxCacheGroupA3_[stageId] == group &&
                             this->auxCacheWidthA3_[stageId] == width;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stageId]);
        const uint64_t source = static_cast<uint64_t>(row) * stride * MSD_ROWS_PER_TOKEN;
        LayoutC ubLayout{rows, width};
        LayoutC gmLayout{rows, width, stride * MSD_ROWS_PER_TOKEN};
        copyGmToUbC(ubCList[stageId], input[source], ubLayout, gmLayout);
        copyGmToUbC(ubCList[stageId][this->batchTileLength_], input[source + width], ubLayout, gmLayout);
        copyGmToUbC(ubCList[stageId][2 * this->batchTileLength_], input[source + stride], ubLayout, gmLayout);
        copyGmToUbC(ubCList[stageId][3 * this->batchTileLength_], input[source + stride + width], ubLayout, gmLayout);
        if (!fastHit) {
            AscendC::GlobalTensor<float> weights;
            weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(
                GetTensorAddr<float>(listLen == 1 ? 0 : group, reinterpret_cast<GM_ADDR>(aux))));
            const uint32_t base = listLen == 1 ? group * 2 * width : 0;
            const uint64_t auxAddress =
                reinterpret_cast<uint64_t>(weights.GetPhyAddr()) + static_cast<uint64_t>(base) * sizeof(float);
            UpdateAuxCacheA3(stageId, auxBasePtr, listLen, auxAddress, group, width);
            DataCopyExtParams cp{1, static_cast<uint32_t>(width * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(ubWeightAuxList[stageId], weights[base], cp, pad);
            DataCopyPad(ubWeightAuxList[stageId][this->batchAuxStride_], weights[base + width], cp, pad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stageId]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stageId]);
    }

    CATLASS_DEVICE
    void ComputeLoadedBatchedRowsA3(uint32_t stageId, uint32_t tileLength, float const* scales, uint32_t rows,
                                    uint32_t width, float activationClamp, float reconstructScale)
    {
        auto& ubC = ubCList[stageId];
        auto& ubWeightAux = ubWeightAuxList[stageId];
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbCMTE2VList[stageId]);
        AscendC::Cast(ubGateFp32, ubC, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubUpFp32, ubC[this->batchTileLength_], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::Cast(ubActivation, ubC[2 * this->batchTileLength_], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(ubGateFp32, ubGateFp32, reconstructScale, tileLength);
        AscendC::Muls(ubUpFp32, ubUpFp32, reconstructScale, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubGateFp32, ubGateFp32, ubActivation, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubActivation, ubC[3 * this->batchTileLength_], AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbCVMTE2List[stageId]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventUbWAMTE2VList[stageId]);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(ubUpFp32, ubUpFp32, ubActivation, tileLength);
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Add(ubGateFp32[row * width], ubGateFp32[row * width], ubWeightAux, width);
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Add(ubUpFp32[row * width], ubUpFp32[row * width], ubWeightAux[this->batchAuxStride_], width);
            AscendC::Muls(ubGateFp32[row * width], ubGateFp32[row * width], scales[row], width);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventUbWAVMTE2List[stageId]);

        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Muls(ubUpFp32[row * width], ubUpFp32[row * width], scales[row], width);
        }
        AscendC::PipeBarrier<PIPE_V>();
        Activation::Compute(ubActivation, ubGateFp32, ubUpFp32, sharedTmpBuffer, tileLength, activationClamp,
                            activationCode_, activationParams1_, activationParams2_);
    }

    CATLASS_DEVICE
    void PackAndCopyQuantizedBatchedRowsA3(uint32_t stageId, AscendC::GlobalTensor<ElementD> const& gmTileD,
                                           uint32_t width, uint32_t rows)
    {
        static_assert(EIGHT_ROW_BATCH_ROWS * REDUCE_BATCH_WIDTH <= 2 * (BATCH_TILE_LENGTH / INT4_NUM_PER_BYTE),
                      "Eight-row packed output exceeds contiguous high+low nibble buffers");
        const uint32_t tileLength = rows * width;
        const uint32_t packedRowBytes = width / INT4_NUM_PER_BYTE;
        auto ubQuantS32 = ubGateFp32.template ReinterpretCast<int32_t>();
        auto ubQuantF16 = ubGateFp32.template ReinterpretCast<half>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubQuantS32, ubGateFp32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::Cast(ubQuantF16, ubQuantS32, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(ubD, ubQuantF16, AscendC::RoundMode::CAST_RINT, tileLength);
        AscendC::PipeBarrier<PIPE_V>();

        auto xLowHalfTensor = ubUpFp32.template ReinterpretCast<half>();
        auto xLowHalfTensor2 = xLowHalfTensor[this->batchTileLength_];
        uint32_t lenVk = tileLength / INT4_MASK_BYTES_PER_REPEAT;
        uint32_t lastLenVk = (tileLength % INT4_MASK_BYTES_PER_REPEAT) / INT4_MASK_ELEMENT_BYTES;
        Muls(ubQuantF16, ubQuantF16, static_cast<half>(INT4_HIGH_NIBBLE_SCALE), tileLength);
        if (lenVk > 0) {
            And(xLowHalfTensor.template ReinterpretCast<int16_t>(), ubD.template ReinterpretCast<int16_t>(),
                xLowI16Tensor, INT4_MASK_ELEMENT_NUM, lenVk, {1, 1, 1, 8, 8, 0});
        }
        if (lastLenVk > 0) {
            And(xLowHalfTensor[lenVk * INT4_MASK_ELEMENT_NUM].template ReinterpretCast<int16_t>(),
                ubD[lenVk * INT4_MASK_BYTES_PER_REPEAT].template ReinterpretCast<int16_t>(), xLowI16Tensor, lastLenVk,
                1, {1, 1, 1, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();

        auto& xHighI4Tensor = xHighI4TensorList[stageId];
        auto& xLowI4Tensor = xLowI4TensorList[stageId];
        const DataCopyExtParams outputCopy{static_cast<uint16_t>(rows), packedRowBytes, 0, packedRowBytes, 0};
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);
        Cast(xHighI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_FLOOR, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxHighVMTE3List[stageId]);
        DataCopyPad(gmTileD, xHighI4Tensor.template ReinterpretCast<int8_t>(), outputCopy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxHighMTE3VList[stageId]);

        Cast(xLowHalfTensor2, xLowHalfTensor.template ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE,
             tileLength);
        PipeBarrier<PIPE_V>();
        Adds(ubQuantF16, xLowHalfTensor2, static_cast<half>(INT4_LOW_NIBBLE_BIAS), tileLength);
        PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
        Cast(xLowI4Tensor, ubQuantF16, AscendC::RoundMode::CAST_NONE, tileLength);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventxLowVMTE3List[stageId]);
        DataCopyPad(gmTileD[packedRowBytes], xLowI4Tensor.template ReinterpretCast<int8_t>(), outputCopy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventxLowMTE3VList[stageId]);
    }

    __aicore__ __attribute__((noinline)) void RunBatchedRowsA3(
        AscendC::GlobalTensor<ElementC> const& input, AscendC::GlobalTensor<float> const& inputScale, __gm__ float* aux,
        AscendC::GlobalTensor<ElementD> const& output, AscendC::GlobalTensor<int32_t> const& sums, uint32_t offset,
        AscendC::GlobalTensor<float> const& outputScale, uint32_t epr, uint32_t ep, int32_t listLen, uint32_t first,
        uint32_t count, uint32_t width, uint32_t stride, float clamp)
    {
        if (count == 0U || epr == 0U) {
            return;
        }
        const bool useUbCounts = LoadExpertCountCacheA3(sums, ep, epr, count);
        const uint64_t sumsAddr = reinterpret_cast<uint64_t>(sums[(ep - 1U) * epr].GetPhyAddr());
        uint32_t group = 0U;
        uint32_t groupStart = 0U;
        uint32_t groupEnd = 0U;
        uint32_t row = first;
        uint32_t end = first + count;
        uint32_t stage = 0U;
        InitExpertCursorA3(sums, sumsAddr, ep, epr, offset + row, useUbCounts, group, groupStart, groupEnd);
        uint32_t rows = BatchRowCountA3(offset, row, end, groupEnd, width);
        LoadBatchedRowsA3(input, aux, group, listLen, row, rows, width, stride, stage);
        uint32_t scaleStart = first;
        uint32_t scaleCount = 0U;
        uint32_t scaleIndex = 0U;
        if (!this->eightRowConfigured_) {
            Duplicate(xLowI16Tensor, INT4_LOW_NIBBLE_MASK, INT4_MASK_ELEMENT_NUM);
            PipeBarrier<PIPE_V>();
        }
        while (row < end) {
            float scales[EIGHT_ROW_BATCH_ROWS];
            for (uint32_t j = 0; j < rows; ++j) {
                scales[j] = detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(ubPerTokenScaleInput, inputScale, row + j,
                                                                            first, count);
            }
            const uint32_t next = row + rows;
            const uint32_t nextStage = NextStage(stage);
            uint32_t nextRows = 0U;
            if (next < end) {
                AdvanceExpertCursorA3(sums, ep, epr, offset + next, useUbCounts, group, groupStart, groupEnd);
                nextRows = BatchRowCountA3(offset, next, end, groupEnd, width);
                LoadBatchedRowsA3(input, aux, group, listLen, next, nextRows, width, stride, nextStage);
            }
            ComputeLoadedBatchedRowsA3(stage, rows * width, scales, rows, width, clamp, DEFAULT_MUL_SCALE);
            if (rows == 1U) {
                const float rowAbsMax = detail::ReduceSingleRowAbsMax(ubGateFp32, ubActivation, ubUpFp32, width);
                const float quantMul =
                    detail::CommitSingleSwigluOutputScale<LayoutPerTokenScale, SCALE_BUFFER_COUNT, SCALE_BATCH_COUNT>(
                        outputScale, ubPerTokenScaleOutputList, copyUbToGmDequantScale, rowAbsMax, scaleStart,
                        scaleCount, scaleIndex);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
                AscendC::Muls(ubGateFp32, ubActivation, quantMul, width);
                PackAndCopyQuantizedBatchedRowsA3(stage, output[static_cast<int64_t>(row) * width], width, 1U);
            } else {
                detail::ReduceBatchAbsMaxAndPrepareQuant(ubGateFp32, ubActivation, ubUpFp32, ubRowAbsMax, rows, width);
                detail::ApplyBrcbQuantMul(ubGateFp32, ubActivation, ubUpFp32, rows, width);
                PackAndCopyQuantizedBatchedRowsA3(stage, output[static_cast<int64_t>(row) * width], width, rows);
                detail::CommitVectorSwigluOutputScales<LayoutPerTokenScale, SCALE_BUFFER_COUNT, SCALE_BATCH_COUNT>(
                    outputScale, ubPerTokenScaleOutputList, ubRowAbsMax, copyUbToGmDequantScale, rows, scaleStart,
                    scaleCount, scaleIndex);
            }
            row = next;
            rows = nextRows;
            stage = nextStage;
        }
        SaveExpertCursorA3(sumsAddr, epr, group, groupStart, groupEnd);
        detail::FinishSwigluScaleBatches<LayoutPerTokenScale, SCALE_BUFFER_COUNT>(
            outputScale, ubPerTokenScaleOutputList, copyUbToGmDequantScale, scaleStart, scaleCount, scaleIndex);
    }

    __aicore__ __attribute__((noinline)) void RunScalarSwigluRowsA3(
        AscendC::GlobalTensor<ElementC> const& gmC, AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale1,
        AscendC::GlobalTensor<ElementD> const& gmD, AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale2,
        uint32_t loopStartIdx, uint32_t tasksForIdx, uint32_t branchLength, uint32_t gmmOutPreRowStride,
        float activationClamp, MatrixCoord const& shapeC, __gm__ float* gmWeightAux,
        AscendC::GlobalTensor<int32_t> const& cumsumMM, uint32_t MOffset, uint32_t expertPerRank, uint32_t EP,
        int32_t listLen)
    {
        if (tasksForIdx == 0U || expertPerRank == 0U) {
            return;
        }
        const bool useUbCounts = LoadExpertCountCacheA3(cumsumMM, EP, expertPerRank, tasksForIdx);
        const uint64_t sumsAddr = reinterpret_cast<uint64_t>(cumsumMM[(EP - 1U) * expertPerRank].GetPhyAddr());
        uint32_t group = 0U;
        uint32_t groupStart = 0U;
        uint32_t groupEnd = 0U;
        uint32_t cachedGroup = std::numeric_limits<uint32_t>::max();
        AscendC::GlobalTensor<float> cachedWeightAux;
        uint32_t cachedWeightAuxOffset = 0U;
        uint64_t cachedAuxAddress = 0U;
        const uint64_t auxBasePtr = reinterpret_cast<uint64_t>(gmWeightAux);
        const uint32_t shapeCCol = shapeC.column();

        uint32_t scaleBatchStart = loopStartIdx;
        uint32_t scaleBatchCount = 0U;
        uint32_t scaleBatchIndex = 0U;
        Duplicate(xLowI16Tensor, INT4_LOW_NIBBLE_MASK, INT4_MASK_ELEMENT_NUM);
        PipeBarrier<PIPE_V>();

        const uint32_t tileCount = TileCount(branchLength);
        const uint32_t end = loopStartIdx + tasksForIdx;
        if (tileCount == 1U) {
            uint32_t stage = 0U;
            InitExpertCursorA3(cumsumMM, sumsAddr, EP, expertPerRank, MOffset + loopStartIdx, useUbCounts, group,
                               groupStart, groupEnd);
            ResolveWeightAuxA3(group, listLen, gmWeightAux, shapeCCol, cachedGroup, cachedWeightAux,
                               cachedWeightAuxOffset, cachedAuxAddress);
            const bool skipAuxCopy =
                CheckAndUpdateAuxCacheA3(stage, auxBasePtr, listLen, cachedAuxAddress, group, branchLength);
            LoadSingleTileRowA3(gmC[static_cast<int64_t>(loopStartIdx) * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN],
                                cachedWeightAux[cachedWeightAuxOffset], branchLength, gmmOutPreRowStride, stage,
                                skipAuxCopy);
            for (uint32_t loopIdx = loopStartIdx; loopIdx < end; ++loopIdx) {
                ElementPerTokenScale perTokenScale = detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(
                    ubPerTokenScaleInput, gmPerTokenScale1, loopIdx, loopStartIdx, tasksForIdx);
                const uint32_t nextStage = NextStage(stage);
                if (loopIdx + 1U < end) {
                    AdvanceExpertCursorA3(cumsumMM, EP, expertPerRank, MOffset + loopIdx + 1U, useUbCounts, group,
                                          groupStart, groupEnd);
                    ResolveWeightAuxA3(group, listLen, gmWeightAux, shapeCCol, cachedGroup, cachedWeightAux,
                                       cachedWeightAuxOffset, cachedAuxAddress);
                    const bool nextSkipAux =
                        CheckAndUpdateAuxCacheA3(nextStage, auxBasePtr, listLen, cachedAuxAddress, group, branchLength);
                    LoadSingleTileRowA3(
                        gmC[static_cast<int64_t>(loopIdx + 1U) * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN],
                        cachedWeightAux[cachedWeightAuxOffset], branchLength, gmmOutPreRowStride, nextStage,
                        nextSkipAux);
                }
                ComputeLoadedTileA3(stage, branchLength, perTokenScale, activationClamp, DEFAULT_MUL_SCALE);
                ResetRowAbsMax();
                AccumulateRowAbsMax(branchLength);
                ElementPerTokenScale quantMultiplier =
                    detail::RecordScalarSwigluScaleAndQuantMul<LayoutPerTokenScale, SCALE_BUFFER_COUNT,
                                                               SCALE_BATCH_COUNT>(
                        gmPerTokenScale2, ubPerTokenScaleOutputList, ubRowAbsMax, copyUbToGmDequantScale,
                        scaleBatchStart, scaleBatchCount, scaleBatchIndex);
                QuantizeAndCopyTileA3(stage, gmD[static_cast<int64_t>(loopIdx) * branchLength], branchLength, 0,
                                      branchLength, quantMultiplier);
                stage = nextStage;
            }
            SaveExpertCursorA3(sumsAddr, expertPerRank, group, groupStart, groupEnd);
            detail::FinishSwigluScaleBatches<LayoutPerTokenScale, SCALE_BUFFER_COUNT>(
                gmPerTokenScale2, ubPerTokenScaleOutputList, copyUbToGmDequantScale, scaleBatchStart, scaleBatchCount,
                scaleBatchIndex);
            return;
        }

        InitExpertCursorA3(cumsumMM, sumsAddr, EP, expertPerRank, MOffset + loopStartIdx, useUbCounts, group,
                           groupStart, groupEnd);
        for (uint32_t loopIdx = loopStartIdx; loopIdx < end; ++loopIdx) {
            auto gmTileC = gmC[static_cast<int64_t>(loopIdx) * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN];
            auto gmTileD = gmD[static_cast<int64_t>(loopIdx) * branchLength];
            AdvanceExpertCursorA3(cumsumMM, EP, expertPerRank, MOffset + loopIdx, useUbCounts, group, groupStart,
                                  groupEnd);
            ResolveWeightAuxA3(group, listLen, gmWeightAux, shapeCCol, cachedGroup, cachedWeightAux,
                               cachedWeightAuxOffset, cachedAuxAddress);
            ElementPerTokenScale perTokenScale = detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(
                ubPerTokenScaleInput, gmPerTokenScale1, loopIdx, loopStartIdx, tasksForIdx);
            AccumulateSwigluRowMax(gmTileC, branchLength, gmmOutPreRowStride, tileCount, perTokenScale, activationClamp,
                                   cachedWeightAux[cachedWeightAuxOffset], DEFAULT_MUL_SCALE);
            ElementPerTokenScale quantMultiplier =
                detail::RecordScalarSwigluScaleAndQuantMul<LayoutPerTokenScale, SCALE_BUFFER_COUNT, SCALE_BATCH_COUNT>(
                    gmPerTokenScale2, ubPerTokenScaleOutputList, ubRowAbsMax, copyUbToGmDequantScale, scaleBatchStart,
                    scaleBatchCount, scaleBatchIndex);
            WriteQuantizedSwigluRow(gmTileC, branchLength, gmmOutPreRowStride, gmTileD, tileCount, perTokenScale,
                                    activationClamp, quantMultiplier, cachedWeightAux[cachedWeightAuxOffset],
                                    DEFAULT_MUL_SCALE);
        }
        SaveExpertCursorA3(sumsAddr, expertPerRank, group, groupStart, groupEnd);
        detail::FinishSwigluScaleBatches<LayoutPerTokenScale, SCALE_BUFFER_COUNT>(
            gmPerTokenScale2, ubPerTokenScaleOutputList, copyUbToGmDequantScale, scaleBatchStart, scaleBatchCount,
            scaleBatchIndex);
    }

    __aicore__ __attribute__((noinline)) void RunSharedSwigluRowsA3(
        AscendC::GlobalTensor<ElementC> const& gmC, AscendC::GlobalTensor<ElementD> const& gmD,
        AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale1,
        AscendC::GlobalTensor<ElementPerTokenScale> const& gmPerTokenScale2,
        AscendC::GlobalTensor<float> const& weightAux, uint32_t loopStartIdx, uint32_t tasksForIdx,
        uint32_t branchLength, uint32_t gmmOutPreRowStride, float activationClamp)
    {
        if (tasksForIdx == 0U) {
            return;
        }
        this->expertCursorValidA3_ = false;
        bool sharedAuxLoaded[UB_STAGES]{};
        for (uint32_t stage = 0; stage < UB_STAGES; ++stage) {
            this->auxCacheValidA3_[stage] = false;
        }
        uint32_t scaleBatchStart = loopStartIdx;
        uint32_t scaleBatchCount = 0U;
        uint32_t scaleBatchIndex = 0U;
        Duplicate(xLowI16Tensor, INT4_LOW_NIBBLE_MASK, INT4_MASK_ELEMENT_NUM);
        PipeBarrier<PIPE_V>();

        const uint32_t tileCount = TileCount(branchLength);
        const uint32_t end = loopStartIdx + tasksForIdx;
        if (tileCount == 1U) {
            uint32_t stage = 0U;
            LoadSingleTileRowA3(gmC[static_cast<int64_t>(loopStartIdx) * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN],
                                weightAux, branchLength, gmmOutPreRowStride, stage, sharedAuxLoaded[stage]);
            sharedAuxLoaded[stage] = true;
            for (uint32_t loopIdx = loopStartIdx; loopIdx < end; ++loopIdx) {
                ElementPerTokenScale perTokenScale = detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(
                    ubPerTokenScaleInput, gmPerTokenScale1, loopIdx, loopStartIdx, tasksForIdx);
                const uint32_t nextStage = NextStage(stage);
                if (loopIdx + 1U < end) {
                    LoadSingleTileRowA3(
                        gmC[static_cast<int64_t>(loopIdx + 1U) * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN], weightAux,
                        branchLength, gmmOutPreRowStride, nextStage, sharedAuxLoaded[nextStage]);
                    sharedAuxLoaded[nextStage] = true;
                }
                ComputeLoadedTileA3(stage, branchLength, perTokenScale, activationClamp, DEFAULT_MUL_SCALE);
                ResetRowAbsMax();
                AccumulateRowAbsMax(branchLength);
                ElementPerTokenScale quantMultiplier =
                    detail::RecordScalarSwigluScaleAndQuantMul<LayoutPerTokenScale, SCALE_BUFFER_COUNT,
                                                               SCALE_BATCH_COUNT>(
                        gmPerTokenScale2, ubPerTokenScaleOutputList, ubRowAbsMax, copyUbToGmDequantScale,
                        scaleBatchStart, scaleBatchCount, scaleBatchIndex);
                QuantizeAndCopyTileA3(stage, gmD[static_cast<int64_t>(loopIdx) * branchLength], branchLength, 0,
                                      branchLength, quantMultiplier);
                stage = nextStage;
            }
            detail::FinishSwigluScaleBatches<LayoutPerTokenScale, SCALE_BUFFER_COUNT>(
                gmPerTokenScale2, ubPerTokenScaleOutputList, copyUbToGmDequantScale, scaleBatchStart, scaleBatchCount,
                scaleBatchIndex);
            return;
        }

        for (uint32_t loopIdx = loopStartIdx; loopIdx < end; ++loopIdx) {
            auto gmTileC = gmC[static_cast<int64_t>(loopIdx) * gmmOutPreRowStride * MSD_ROWS_PER_TOKEN];
            auto gmTileD = gmD[static_cast<int64_t>(loopIdx) * branchLength];
            ElementPerTokenScale perTokenScale = detail::ReadSwigluInputScale<SCALE_INPUT_COUNT>(
                ubPerTokenScaleInput, gmPerTokenScale1, loopIdx, loopStartIdx, tasksForIdx);
            AccumulateSwigluRowMax(gmTileC, branchLength, gmmOutPreRowStride, tileCount, perTokenScale, activationClamp,
                                   weightAux, DEFAULT_MUL_SCALE);
            ElementPerTokenScale quantMultiplier =
                detail::RecordScalarSwigluScaleAndQuantMul<LayoutPerTokenScale, SCALE_BUFFER_COUNT, SCALE_BATCH_COUNT>(
                    gmPerTokenScale2, ubPerTokenScaleOutputList, ubRowAbsMax, copyUbToGmDequantScale, scaleBatchStart,
                    scaleBatchCount, scaleBatchIndex);
            WriteQuantizedSwigluRow(gmTileC, branchLength, gmmOutPreRowStride, gmTileD, tileCount, perTokenScale,
                                    activationClamp, quantMultiplier, weightAux, DEFAULT_MUL_SCALE);
        }
        detail::FinishSwigluScaleBatches<LayoutPerTokenScale, SCALE_BUFFER_COUNT>(
            gmPerTokenScale2, ubPerTokenScaleOutputList, copyUbToGmDequantScale, scaleBatchStart, scaleBatchCount,
            scaleBatchIndex);
    }

    Params params;
    AscendC::LocalTensor<ElementC> ubCList[UB_STAGES];
    AscendC::LocalTensor<float> ubWeightAuxList[UB_STAGES];
    AscendC::LocalTensor<int4b_t> xHighI4TensorList[UB_STAGES];
    AscendC::LocalTensor<int4b_t> xLowI4TensorList[UB_STAGES];
    AscendC::LocalTensor<float> ubGateFp32;
    AscendC::LocalTensor<float> ubUpFp32;
    AscendC::LocalTensor<float> ubActivation;
    AscendC::LocalTensor<ElementD> ubD;
    AscendC::LocalTensor<int16_t> xLowI16Tensor;
    AscendC::LocalTensor<float> ubPerTokenScaleOutputList[SCALE_BUFFER_COUNT];
    AscendC::LocalTensor<float> ubRowAbsMax;
    AscendC::LocalTensor<float> ubPerTokenScaleInput;
    AscendC::LocalTensor<uint8_t> sharedTmpBuffer;

    int32_t eventUbCVMTE2List[UB_STAGES];
    int32_t eventUbCMTE2VList[UB_STAGES];
    int32_t eventUbWAVMTE2List[UB_STAGES];
    int32_t eventUbWAMTE2VList[UB_STAGES];
    int32_t eventxHighMTE3VList[UB_STAGES];
    int32_t eventxHighVMTE3List[UB_STAGES];
    int32_t eventxLowMTE3VList[UB_STAGES];
    int32_t eventxLowVMTE3List[UB_STAGES];
    uint32_t activationCode_{0};
    float activationParams1_{SwigluOaiActivation::DEFAULT_ALPHA};
    float activationParams2_{SituActivation::DEFAULT_BETA};
    size_t ubOffset{0};

    CopyGmToUbC copyGmToUbC;
    CopyUbToGmDequantScale copyUbToGmDequantScale;
};

} // namespace Catlass::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_EPILOGUE_W4A8POST_PER_TOKEN_SWIGLU_HPP
