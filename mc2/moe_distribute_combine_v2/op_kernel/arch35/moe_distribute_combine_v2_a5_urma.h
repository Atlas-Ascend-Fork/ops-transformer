/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MOE_DISTRIBUTE_COMBINE_V2_A5_URMA_H
#define MOE_DISTRIBUTE_COMBINE_V2_A5_URMA_H

#if MC2_MOE_A5_URMA_SUPPORTED && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#include "basic_api/kernel_basic_intf.h"
#include "simt_api/asc_simt.h"
#include "basic_api/kernel_operator_atomic_intf.h"
#include "adv_api/hcomm/hcomm.h"
#include "adv_api/reduce/sum.h"
#include "moe_distribute_combine_v2_a5_urma_constant.h"
#include "../moe_distribute_combine_v2_tiling.h"
#include "../moe_distribute_combine_v2_quant.h"
#include "../../../common/op_kernel/mc2_kernel_utils.h"
#include "../../../common/op_kernel/mc2_kernel_context.h"
#include "../../../moe_distribute_dispatch_v2/op_kernel/moe_distribute_elastic.h"
#include "../../../moe_distribute_dispatch_v2/op_kernel/moe_distribute_v2_constant.h"

namespace MoeDistributeCombineV2A5UrmaImpl {
using namespace AscendC;
using namespace MoeCombineA5Urma;

using Mc2Kernel::A5_CYCLES_PER_US;
using Mc2Kernel::EXPAND_IDX_INFO;
using Mc2Kernel::UB_ALIGN;
using Mc2Kernel::URMA_SQ_LIMIT;

// 每对物理卡独立保存跨轮状态。Dispatch 序号区从 960 KiB 处开始。
constexpr uint64_t COMBINE_EPOCH_OFFSET = 896ULL * 1024;
constexpr uint64_t PEER_TABLE_BYTES = Mc2Aclnn::HCCL_MAX_RANK_SIZE * kRowFlagBytes;
constexpr uint64_t COMBINE_ENTER_OFFSET = COMBINE_EPOCH_OFFSET + PEER_TABLE_BYTES;
constexpr uint32_t CLEAR_FLAG_BYTES = 4096U;

constexpr uint32_t HCOMM_INIT_SIZE = 512U;
constexpr uint32_t HCOMM_PLAIN_WRITE_WQE_BYTES = 64U;
constexpr uint32_t HCOMM_BATCH_BUFFER_BYTES = kStageRows * HCOMM_PLAIN_WRITE_WQE_BYTES;
constexpr uint32_t kOverflowCtrlBit = 60U;
// 同一对端通道上的 ENTER 和末段完成通知按序写入。
constexpr UrmaWqeEntry ENTRY_WQE_CONFIG = {.odr = 6, .fence = 1, .se = 0, .cqe = 0, .inlineEn = 0};
constexpr UrmaWqeEntry CHANNEL_FLAG_WQE_CONFIG = {.odr = 6, .fence = 1, .se = 0, .cqe = 1, .inlineEn = 0};

// 各行写入不同的目标槽，段尾用有序写发布进度。
constexpr UrmaWqeEntry PROGRESS_CONFIG = {.odr = 6, .fence = 0, .se = 0, .cqe = 0, .inlineEn = 0};
constexpr UrmaWqeEntry DATA_WQE_CONFIG = {.odr = 1, .fence = 0, .se = 0, .cqe = 0, .inlineEn = 0};

// Dispatch 保证每个（来源卡、token、TopK 序号）组合只有一个写入者。
constexpr uint32_t ROUTE_THREADS = 256U;
__simt_vf__ __aicore__ LAUNCH_BOUND(ROUTE_THREADS) inline void ScatterRoutes(__gm__ int32_t* indices,
                                                                             __gm__ int32_t* routes, uint32_t rows,
                                                                             uint32_t rank, uint32_t slots,
                                                                             uint32_t width, uint32_t ranks)
{
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows; i += blockDim.x * gridDim.x) {
        const auto* index = indices + static_cast<uint64_t>(i) * EXPAND_IDX_INFO;
        const uint32_t peer = index[0];
        if (peer < ranks && peer != rank && static_cast<uint32_t>(index[1]) < slots / width &&
            static_cast<uint32_t>(index[2]) < width) {
            const uint32_t remote = peer - (peer > rank);
            const uint32_t slot = static_cast<uint32_t>(index[1]) * width + index[2];
            routes[static_cast<uint64_t>(remote) * slots + slot] = i + 1U;
        }
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
class MoeDistributeCombineV2A5Urma {
public:
    __aicore__ inline void Init(GM_ADDR mc2Context, GM_ADDR expandX, GM_ADDR expertIds, GM_ADDR expandIdx,
                                GM_ADDR epSendCount, GM_ADDR expertScales, GM_ADDR xActiveMask, GM_ADDR sharedExpertX,
                                GM_ADDR elasticInfo, GM_ADDR oriX, GM_ADDR constExpertAlpha1, GM_ADDR constExpertAlpha2,
                                GM_ADDR constExpertV, GM_ADDR performanceInfo, GM_ADDR XOut, GM_ADDR workspaceGM,
                                TPipe* pipe, const MoeDistributeCombineV2Info* combineV2Info);
    __aicore__ inline void Process();

private:
    using HcommBatchHandle = BatchHandle<ChannelHandle>;

    static constexpr bool kQuantized = QuantMode != Mc2Kernel::UNQUANT;
    static constexpr bool kInt8 = QuantMode == Mc2Kernel::INT8_COMM_QUANT;
    static constexpr bool kMxFp8 = kQuantized && !kInt8;
    static constexpr uint32_t RECV_BATCH_ROWS = 4U;
    static constexpr uint32_t FP32_LANES = Quant::GetVRegSizeDispatch() / sizeof(float);
    static constexpr uint32_t QUANT_FP32_ALIGN_BYTES = 512U;
    static constexpr uint32_t MXFP8_INPUT_ALIGN_ELEMENTS = 256U;
    static constexpr uint32_t MIN_BATCH_RECV_K = 16U;
    // 按批次奇偶交替使用两个 UB 槽，复用同一槽时才等待释放信号。
    static constexpr uint32_t PIPELINE_SLOTS = 2U;
    static constexpr uint32_t SEND_SLOTS = 4U;

    using RowType = typename std::conditional<kQuantized, XType, ExpandXType>::type;

    struct ReceiveBuffers {
        LocalTensor<RowType> rows;
        LocalTensor<XType> output;
        LocalTensor<float> scratch;
        LocalTensor<float> sum;
        LocalTensor<float> scales;
    };

    // UB 容量固定，远端卡较多时分块处理。
    static constexpr uint32_t CHUNK = kQuantized ? kQuantChunk : kPlainChunk;
    uint32_t chunkSlots_ = CHUNK;
    // 量化行已按目标槽顺序打包。非量化直发时在段内按源行排序，改善读取局部性。
    static constexpr uint32_t SORT_ROWS = kPlainChunk;
    uint32_t chunksPerStep_ = 4U;
    TBuf<> orderBuf_;
    __aicore__ inline void SendSortedRows(HcommBatchHandle& batchHandle, GM_ADDR window, uint32_t rows,
                                          uint32_t& queued);
    static constexpr uint32_t LOCAL_ROWS = 256U; // 路由三元组和两组索引复用同一缓冲区。
    static constexpr uint32_t PLAN_BYTES = CHUNK * kPlanBytesPerRow;
    uint32_t slots_ = 0, chunks_ = 0;
    GlobalTensor<int32_t> routes_;
    GlobalTensor<uint32_t> offsets_;
    TBuf<> countBuf_;
    __aicore__ inline uint32_t SelectRows(uint32_t remote, uint32_t chunk, bool send);
    __aicore__ inline void PackRows(LocalTensor<uint32_t> source, uint32_t rows, uint32_t base, bool local);
    __aicore__ inline void PackRemoteRows(uint32_t workers, uint32_t total);
    __aicore__ inline void PackLocalRows(uint32_t worker, uint32_t workers, uint32_t total);
    __aicore__ inline void PackChunk(uint32_t remote, uint32_t chunk, uint32_t& base);
    template <bool RecordTime = false>
    __aicore__ inline void WaitForStep(uint32_t step);
    __aicore__ inline void InitRowSizes();
    __aicore__ inline void PrepareRows();
    __aicore__ inline void DispatchBufferInit();
    __aicore__ inline void AlltoAllCommBuffInit();
    __aicore__ inline void InitElasticInfo(GM_ADDR elasticInfo);
    __aicore__ inline uint32_t PhysicalRank(uint32_t logicalRank);
    __aicore__ inline void BeginPeerEpoch(uint32_t physicalPeer);
    __aicore__ inline void InitWindowState();
    __aicore__ inline uint32_t RouteSlot(const LocalTensor<int32_t>& expandIdxLocal, uint32_t localIndex) const;
    __aicore__ inline void CopyExpandXToWindow(uint32_t tkIndex, GM_ADDR dstAddr);
    __aicore__ inline void LoadSendRows(LocalTensor<uint32_t> source, uint32_t rows, uint32_t i);
    __aicore__ inline void PackSlot(LocalTensor<uint32_t> source, uint32_t rows, uint32_t base, uint32_t i, bool local);
    __aicore__ inline void LoadRoutes(uint32_t begin, uint32_t rows);
    __aicore__ inline void StageRows(uint32_t begin, uint32_t rows);
    __aicore__ inline void PublishControl(HcommBatchHandle& batchHandle, GM_ADDR addr, bool last);
    __aicore__ inline void WaitForEntry(uint32_t peer);
    __aicore__ inline void SendExpertRows(uint32_t peer, GM_ADDR window, HcommBatchHandle& batch);
    __aicore__ inline void ProcessSend();
    __aicore__ inline void SendToRank(uint32_t peer);
    __aicore__ inline void LoadMoeExpert(LocalTensor<RowType>& rowUb, GM_ADDR wAddr, uint32_t count);
    __aicore__ inline bool LoadTokenRouting(uint64_t tokenIndex);
    template <typename T>
    __aicore__ inline void LoadFloatRow(const GlobalTensor<T>& source, uint64_t row, LocalTensor<float> dst);
    __aicore__ inline float CalConstExpertAlpha(const GlobalTensor<ExpandXType>& alpha, uint32_t constExpertIdx,
                                                LocalTensor<float> oriXLocal, LocalTensor<float> weightLocal);
    __aicore__ inline void ProcessConstantExpert(uint32_t constExpertIdx, LocalTensor<float> oriXLocal);
    __aicore__ inline bool ProcessLocalSlot(uint64_t tokenIndex, uint32_t topkId, LocalTensor<float> sum);
    __aicore__ inline void AccumulateWeightedRow(__ubuf__ ExpandXType* row, __ubuf__ float* sum, float weight,
                                                 uint32_t h);
    __aicore__ inline void ReceiveBatch(LocalTensor<RowType>& rows, GM_ADDR address, uint32_t count, uint32_t batch,
                                        uint32_t left);
    __aicore__ inline void AccumulateQuantizedRow(ReceiveBuffers& buffers, uint32_t offset, uint32_t topkId,
                                                  bool weighted);
    __aicore__ inline void AccumulateUnquantizedBatch(ReceiveBuffers& buffers, uint32_t offset, uint32_t topkId,
                                                      uint32_t count, bool weighted);
    __aicore__ inline void ConsumeReadyRows(ReceiveBuffers& buffers, uint64_t first, uint32_t begin, uint32_t end);
    template <bool HasOptionalInputs>
    __aicore__ inline void ReduceToken(ReceiveBuffers& buffers, uint64_t token);
    template <bool HasOptionalInputs>
    __aicore__ inline void LocalWindowCopy();

    __aicore__ inline uint32_t AlignUp(uint32_t bytes, uint32_t alignment) const
    {
        return (bytes + alignment - 1U) / alignment * alignment;
    }

    __aicore__ inline uint32_t AlignUb(uint32_t bytes) const
    {
        return AlignUp(bytes, UB_ALIGN);
    }

    __aicore__ inline GM_ADDR GetWinDataAddr(GM_ADDR window) const
    {
        return window + combineV2Info_->urmaDataOffset;
    }

    __aicore__ inline uint32_t PollBytes() const
    {
        return (epWorldSize_ < kPollPeers ? epWorldSize_ : kPollPeers) * kFlagBytes;
    }

    __aicore__ inline GM_ADDR GetRowFlagAddr(GM_ADDR window, uint64_t slot) const
    {
        return window + combineV2Info_->urmaFlagOffset + slot * kRowFlagBytes;
    }

    __aicore__ inline GM_ADDR GetControlAddr(GM_ADDR window, uint64_t base, uint32_t peer) const
    {
        return window + base + peer * kRowFlagBytes;
    }

    const MoeDistributeCombineV2Info* combineV2Info_ = nullptr;
    __gm__ Mc2Aclnn::Mc2MoeContext* mc2Context_ = nullptr;
    TPipe* tpipe_ = nullptr;
    GM_ADDR localWinBaseAddr_ = nullptr;
    uint32_t coreIdx_ = 0U;
    uint32_t epRankId_ = 0U;
    uint32_t epWorldSize_ = 0U;
    uint32_t sendAivNum_ = 0U;
    uint64_t opCnt_ = 0U;
    GM_ADDR epochAddr_ = nullptr;
    bool scaledDown_ = false;
    GlobalTensor<int32_t> elasticInfoGM_;
    GM_ADDR workspace_ = nullptr;
    uint32_t sendStride_ = 0U;
    uint32_t localExpertNum_ = 0U;
    uint32_t slotsPerToken_ = 0U;
    __gm__ int64_t* performanceInfo_ = nullptr;
    uint64_t performanceTimeStart_ = 0U;
    uint32_t maxBs_ = 0U;
    uint32_t hExpandXTypeSize_ = 0U;
    uint32_t sqUsed_ = 0U;
    uint32_t sendSlots_ = 1U;
    uint32_t rowsPerSlot_ = 1U;
    event_t sendInputReady_[SEND_SLOTS] = {};
    event_t sendInputFree_[SEND_SLOTS] = {};
    event_t sendOutputFree_[SEND_SLOTS] = {};
    uint32_t recvBatchRows_ = 1U;
    bool useRecvPipeline_ = false;
    bool enableSpecialExpert_ = false;
    event_t recvInputReady_[PIPELINE_SLOTS] = {};
    event_t recvInputFree_[PIPELINE_SLOTS] = {};
    uint32_t commDataBytes_ = 0U;
    uint32_t hFloatAlignSize_ = 0U;
    uint32_t scaleNumAlignSize_ = 0U;
    GM_ADDR expandXGMAddr_ = nullptr;
    GlobalTensor<ExpandXType> expandXGM_;
    GlobalTensor<int32_t> expandIdxGM_;
    GlobalTensor<int32_t> epSendCountGM_;
    GlobalTensor<float> expertScalesGM_;
    GlobalTensor<int32_t> expertIdsGM_;
    GlobalTensor<bool> xActiveMaskGM_;
    GlobalTensor<XType> sharedExpertXGM_;
    GlobalTensor<ExpandXType> oriXGM_, constExpertAlpha1GM_, constExpertAlpha2GM_, constExpertVGM_;
    GlobalTensor<XType> expandOutGlobal_;
    TBuf<> dataStateBuf_, flagsBuf_, expandXInBuf_, rowTmpFloatBuf_, sumFloatBuf_, expertScalesBuf_;
    TBuf<> quantResultBuf_, xAbsBuf_, quantScaleBuf_;
    TBuf<> expertIdsBuf_, xActMaskTBuf_, mulBuf_;
    TBuf<> epSendCountBuf_, indexCountsBuf_, hcommBuf_, hcommBatchBuf_;
    Mc2Kernel::MoeDistributeCombineQuant<ExpandXType, XType, int32_t, QuantMode, false> quantInst_;
    Hcomm<COMM_PROTOCOL_UBC_CTP> hcomm_;
};

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::Init(
    GM_ADDR mc2Context, GM_ADDR expandX, GM_ADDR expertIds, GM_ADDR expandIdx, GM_ADDR epSendCount,
    GM_ADDR expertScales, GM_ADDR xActiveMask, GM_ADDR sharedExpertX, GM_ADDR elasticInfo, GM_ADDR oriX,
    GM_ADDR constExpertAlpha1, GM_ADDR constExpertAlpha2, GM_ADDR constExpertV, GM_ADDR performanceInfo, GM_ADDR XOut,
    GM_ADDR workspaceGM, TPipe* pipe, const MoeDistributeCombineV2Info* combineV2Info)
{
    workspace_ = AscendC::GetUserWorkspace(workspaceGM);
    combineV2Info_ = combineV2Info;
    tpipe_ = pipe;
    coreIdx_ = GetBlockIdx();
    mc2Context_ = reinterpret_cast<__gm__ Mc2Aclnn::Mc2MoeContext*>(mc2Context);
    epRankId_ = combineV2Info_->epRankId;
    epWorldSize_ = combineV2Info_->epWorldSize;
    localExpertNum_ = epRankId_ < combineV2Info_->sharedExpertRankNum ? 1U : combineV2Info_->moeExpertPerRankNum;
    slotsPerToken_ =
        combineV2Info_->k + (combineV2Info_->sharedExpertRankNum == 0U ? 0U : combineV2Info_->sharedExpertNum);
    if (combineV2Info_->hasElasticInfo) {
        InitElasticInfo(elasticInfo);
        if (epRankId_ >= epWorldSize_) {
            return;
        }
    }
    const uint32_t halfCores = combineV2Info_->aivNum / 2U;
    sendAivNum_ = epWorldSize_ - 1U < halfCores ? epWorldSize_ - 1U : halfCores;
    sendStride_ = AlignUp(combineV2Info_->urmaWireRowBytes, kQuantRowAlign);
    if (combineV2Info_->isPerformance) {
        performanceInfo_ = reinterpret_cast<__gm__ int64_t*>(performanceInfo);
        performanceTimeStart_ = GetSystemCycle();
    }
    localWinBaseAddr_ = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[combineV2Info_->epRankId]);
    maxBs_ = combineV2Info_->globalBs / combineV2Info_->epWorldSize;
    hExpandXTypeSize_ = combineV2Info_->h * sizeof(ExpandXType);
    InitRowSizes();
    commDataBytes_ = combineV2Info_->urmaWireRowBytes;
    if constexpr (kMxFp8) {
        // E8M0 缩放系数每组只传 1 字节，预留的行距保持不变。
        commDataBytes_ = AlignUp(combineV2Info_->h, MXFP8_INPUT_ALIGN_ELEMENTS) + quantInst_.quantScaleNum_;
    }
    expandXGMAddr_ = expandX;
    expandXGM_.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(expandX));
    expandIdxGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expandIdx));
    epSendCountGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(epSendCount));
    expandOutGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(XOut));
    if (combineV2Info_->hasExpertScales) {
        expertScalesGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expertScales));
    }
    enableSpecialExpert_ = combineV2Info_->zeroExpertNum != 0U || combineV2Info_->copyExpertNum != 0U ||
                           combineV2Info_->constExpertNum != 0U;
    if (enableSpecialExpert_) {
        expertIdsGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expertIds));
    }
    if (combineV2Info_->isTokenMask || combineV2Info_->isExpertMask) {
        xActiveMaskGM_.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(xActiveMask));
    }
    if (combineV2Info_->hasSharedExpertX) {
        sharedExpertXGM_.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(sharedExpertX));
    }
    if (combineV2Info_->copyExpertNum != 0U || combineV2Info_->constExpertNum != 0U) {
        oriXGM_.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(oriX));
    }
    if (combineV2Info_->constExpertNum != 0U) {
        constExpertAlpha1GM_.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(constExpertAlpha1));
        constExpertAlpha2GM_.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(constExpertAlpha2));
        constExpertVGM_.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(constExpertV));
    }

    InitWindowState();
    PrepareRows();
    if (coreIdx_ == 0U && performanceInfo_ != nullptr) {
        AscendC::AtomicMax(performanceInfo_ + combineV2Info_->epRankId,
                           static_cast<int64_t>((GetSystemCycle() - performanceTimeStart_) / A5_CYCLES_PER_US));
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::InitElasticInfo(GM_ADDR elasticInfo)
{
    Mc2Kernel::MoeDistributeElastic elastic;
    elasticInfoGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(elasticInfo));
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(elasticInfoGM_);
    scaledDown_ = elasticInfoGM_.GetValue(0) != 0;
    uint32_t shared = combineV2Info_->sharedExpertRankNum;
    uint32_t experts = combineV2Info_->moeExpertNum;
    elastic.SetElasticInitParams(tpipe_, elasticInfoGM_);
    elastic.InitElasticInfo(scaledDown_, epWorldSize_, shared, experts, epRankId_, localExpertNum_);
    if (epRankId_ < shared) {
        localExpertNum_ = 1U;
    }
    slotsPerToken_ = combineV2Info_->k + (shared == 0U ? 0U : combineV2Info_->sharedExpertNum);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline uint32_t MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PhysicalRank(
    uint32_t logicalRank)
{
    if (!scaledDown_) {
        return logicalRank;
    }
    // 打包、发送和归并阶段切换时，TPipe::Reset 会释放 UB 中的映射表。
    auto rank = elasticInfoGM_[Mc2Kernel::ELASTIC_INFO_OFFSET + combineV2Info_->epWorldSize + logicalRank];
    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(rank);
    return rank.GetValue(0);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::InitRowSizes()
{
    const uint32_t hFloatSize = combineV2Info_->h * sizeof(float);
    hFloatAlignSize_ = kQuantized ? AlignUp(hFloatSize, QUANT_FP32_ALIGN_BYTES) : AlignUb(hFloatSize);
    if constexpr (kQuantized) {
        uint32_t scaleNum = 0U;
        uint32_t hExpandXAlign32Size = AlignUb(hExpandXTypeSize_);
        uint32_t hExpandXAlignSize = 0U;
        uint32_t scaleNumAlignSize = 0U;
        uint32_t tokenScaleCnt = 0U;
        quantInst_.QuantInit(scaleNum, hExpandXAlign32Size, hExpandXAlignSize, scaleNumAlignSize, hFloatAlignSize_,
                             tokenScaleCnt, combineV2Info_->h);
        scaleNumAlignSize_ = scaleNumAlignSize;
        // 仅当 INT8 行对齐、重复次数翻倍不溢出且 UB 能容纳两个双行槽时，才合并两行。
        if constexpr (kInt8) {
            const uint64_t scratchBytes = 3UL * hFloatAlignSize_ + scaleNumAlignSize_;
            const uint64_t slotBytes = AlignUb(hExpandXTypeSize_) + combineV2Info_->urmaRowStride;
            if (quantInst_.axisH_ * sizeof(float) == hFloatAlignSize_ && quantInst_.repeatNum_ <= UINT8_MAX / 2U &&
                UB_ALIGN + PLAN_BYTES + 2U * scratchBytes + 4U * slotBytes <= combineV2Info_->totalUbSize) {
                rowsPerSlot_ = 2U;
            }
        }
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PrepareRows()
{
    const uint32_t cores = combineV2Info_->aivNum;
    tpipe_->InitBuffer(countBuf_, UB_ALIGN);
    LocalTensor<int32_t> last = countBuf_.Get<int32_t>();
    const uint32_t count = localExpertNum_ * epWorldSize_;
    DataCopyPad(last, epSendCountGM_[count - 1U], DataCopyExtParams{1U, 4U, 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE2_S>();
    const uint32_t rows = last.GetValue(0);
    const uint32_t total = rows <= combineV2Info_->a ? rows : 0U;
    const uint32_t begin = static_cast<uint64_t>(total) * coreIdx_ / cores;
    const uint32_t end = static_cast<uint64_t>(total) * (coreIdx_ + 1U) / cores;
    SetCtrlSpr<kOverflowCtrlBit, kOverflowCtrlBit>(0);
    DispatchBufferInit();
    tpipe_->InitBuffer(indexCountsBuf_, PLAN_BYTES);
    if constexpr (kQuantized) {
        asc_vf_call<ScatterRoutes>(dim3(ROUTE_THREADS), (__gm__ int32_t*)expandIdxGM_.GetPhyAddr(),
                                   (__gm__ int32_t*)routes_.GetPhyAddr(), total, epRankId_, slots_, slotsPerToken_,
                                   epWorldSize_);
    } else {
        for (uint32_t row = begin; row < end; row += kStageRows) {
            const uint32_t n = end - row < kStageRows ? end - row : kStageRows;
            LoadRoutes(row, n);
            StageRows(row, n);
            SyncFunc<HardEvent::S_MTE2>();
        }
    }
    PipeBarrier<PIPE_ALL>();
    if (combineV2Info_->aivNum > 1U) {
        SyncAll<true>();
    }
    if constexpr (kQuantized) {
        if (sendAivNum_ == 0U) {
            // 单个 AIV 先打包全部源数据，再负责所有通道的发送。
            uint32_t base = 0;
            for (uint32_t peer = 0; peer + 1U < epWorldSize_; ++peer) {
                for (uint32_t chunk = 0; chunk < chunks_; ++chunk) {
                    PackChunk(peer, chunk, base);
                }
            }
            PackLocalRows(coreIdx_, cores, total);
            if (cores > 1U) {
                SyncAll<true>();
            }
        } else {
            const uint32_t available = (cores - sendAivNum_) / sendAivNum_ * sendAivNum_;
            // 每个准备核在自卡完成标记区独占一个字节。
            const uint32_t workers = available < kFlagBytes ? available : kFlagBytes;
            PackRemoteRows(workers, total);
        }
    }
    PipeBarrier<PIPE_ALL>();
    if constexpr (kQuantized) {
        for (uint32_t slot = 0; slot < sendSlots_; ++slot) {
            tpipe_->ReleaseEventID<HardEvent::MTE2_V>(sendInputReady_[slot]);
            tpipe_->ReleaseEventID<HardEvent::V_MTE2>(sendInputFree_[slot]);
            tpipe_->ReleaseEventID<HardEvent::MTE3_V>(sendOutputFree_[slot]);
        }
    }
    tpipe_->Reset();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::DispatchBufferInit()
{
    uint32_t expandXInSize = kMxFp8 ? AlignUp(combineV2Info_->h, MXFP8_INPUT_ALIGN_ELEMENTS) * sizeof(ExpandXType) :
                                      AlignUb(hExpandXTypeSize_);
    if constexpr (kQuantized) {
        const uint64_t scratchBytes = kInt8 ? 3UL * hFloatAlignSize_ + scaleNumAlignSize_ : hFloatAlignSize_;
        const uint64_t slotBytes = static_cast<uint64_t>(expandXInSize) + combineV2Info_->urmaRowStride;
        if (rowsPerSlot_ == 2U) {
            quantInst_.axisH_ *= 2U;
            quantInst_.hAlign32Size_ *= 2U;
            quantInst_.quantScaleNum_ *= 2U;
            quantInst_.repeatNum_ *= 2U;
        }
        const uint64_t fixed = UB_ALIGN + PLAN_BYTES + scratchBytes * rowsPerSlot_;
        // UB 空间不足时减少槽数，保持流水不变。槽数取 2 的幂，便于用掩码循环选槽。
        while (sendSlots_ < SEND_SLOTS &&
               fixed + 2U * sendSlots_ * rowsPerSlot_ * slotBytes <= combineV2Info_->totalUbSize) {
            sendSlots_ *= 2U;
        }
        for (uint32_t slot = 0; slot < sendSlots_; ++slot) {
            sendInputReady_[slot] = static_cast<event_t>(tpipe_->AllocEventID<HardEvent::MTE2_V>());
            sendInputFree_[slot] = static_cast<event_t>(tpipe_->AllocEventID<HardEvent::V_MTE2>());
            sendOutputFree_[slot] = static_cast<event_t>(tpipe_->AllocEventID<HardEvent::MTE3_V>());
        }
    }
    tpipe_->InitBuffer(expandXInBuf_, sendSlots_ * rowsPerSlot_ * expandXInSize);
    if constexpr (kQuantized) {
        tpipe_->InitBuffer(quantResultBuf_, sendSlots_ * rowsPerSlot_ * combineV2Info_->urmaRowStride);
        tpipe_->InitBuffer(rowTmpFloatBuf_, hFloatAlignSize_ * rowsPerSlot_);
        LocalTensor<float> rowTmpFloatLocal = rowTmpFloatBuf_.Get<float>();
        Duplicate(quantResultBuf_.Get<uint8_t>(), static_cast<uint8_t>(0),
                  sendSlots_ * rowsPerSlot_ * combineV2Info_->urmaRowStride);
        if constexpr (kInt8) {
            tpipe_->InitBuffer(xAbsBuf_, hFloatAlignSize_ * rowsPerSlot_);
            tpipe_->InitBuffer(quantScaleBuf_, scaleNumAlignSize_ * rowsPerSlot_);
            tpipe_->InitBuffer(sumFloatBuf_, hFloatAlignSize_ * rowsPerSlot_);
            LocalTensor<float> absFloatTensor = xAbsBuf_.Get<float>();
            Duplicate(absFloatTensor, 0.0F, hFloatAlignSize_ * rowsPerSlot_ / sizeof(float));
            quantInst_.SetQuantInitParams(rowTmpFloatLocal, xAbsBuf_.Get<half>(), absFloatTensor,
                                          quantScaleBuf_.Get<float>(), sumFloatBuf_.Get<float>());
        } else {
            // MX 量化按整寄存器加载，每次搬入新行后都要保证尾部未用元素为零。
            Duplicate(expandXInBuf_.Get<uint8_t>(), static_cast<uint8_t>(0), sendSlots_ * rowsPerSlot_ * expandXInSize);
            quantInst_.SetQuantInitParams(rowTmpFloatLocal, rowTmpFloatBuf_.Get<half>(), rowTmpFloatLocal,
                                          rowTmpFloatLocal, rowTmpFloatLocal);
        }
        SyncFunc<HardEvent::V_MTE2>();
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::AlltoAllCommBuffInit()
{
    if constexpr (kInt8) {
        InitRowSizes();
    }
    const uint32_t rowBytes = AlignUb(hExpandXTypeSize_);
    const uint32_t scaleBytes = AlignUb(combineV2Info_->k * sizeof(float));
    const uint32_t tokenBytes = hFloatAlignSize_ + PollBytes();
    uint64_t fixed = hFloatAlignSize_ + (combineV2Info_->hasExpertScales ? scaleBytes : 0U);
    if (enableSpecialExpert_) {
        fixed += AlignUb(combineV2Info_->k * sizeof(int32_t));
    }
    if (combineV2Info_->isTokenMask || combineV2Info_->isExpertMask) {
        fixed += AlignUb(combineV2Info_->isExpertMask ? combineV2Info_->k : 1U);
    }
    if (combineV2Info_->constExpertNum != 0U) {
        fixed += hFloatAlignSize_;
    }
    if constexpr (kQuantized) {
        fixed += rowBytes + (kInt8 ? scaleNumAlignSize_ : 0U);
    }
    // Tiling 已单独预留归并临时空间，并保证至少能容纳一行输入和一个 token 的处理区。
    const uint64_t freeBytes = combineV2Info_->urmaRecvUbSize - fixed;
    const uint32_t inputBytes = kQuantized ? combineV2Info_->urmaRowStride : rowBytes;
    const uint64_t inputBudget = freeBytes - tokenBytes;
    useRecvPipeline_ = inputBudget >= PIPELINE_SLOTS * inputBytes && combineV2Info_->k > 1U;
    const uint32_t recvSlots = useRecvPipeline_ ? PIPELINE_SLOTS : 1U;
    if constexpr (!kQuantized) {
        if (combineV2Info_->k >= MIN_BATCH_RECV_K && commDataBytes_ == rowBytes &&
            combineV2Info_->urmaRowStride == rowBytes) {
            while (recvBatchRows_ < RECV_BATCH_ROWS && recvSlots * 2U * recvBatchRows_ * rowBytes <= inputBudget) {
                recvBatchRows_ *= 2U;
            }
        }
    }
    if (useRecvPipeline_) {
        for (uint32_t slot = 0U; slot < PIPELINE_SLOTS; ++slot) {
            recvInputReady_[slot] = static_cast<event_t>(tpipe_->AllocEventID<HardEvent::MTE2_V>());
            recvInputFree_[slot] = static_cast<event_t>(tpipe_->AllocEventID<HardEvent::V_MTE2>());
        }
    }
    tpipe_->InitBuffer(expandXInBuf_, kQuantized ? rowBytes : rowBytes * recvBatchRows_ * recvSlots);
    tpipe_->InitBuffer(rowTmpFloatBuf_, hFloatAlignSize_);
    tpipe_->InitBuffer(sumFloatBuf_, hFloatAlignSize_);
    tpipe_->InitBuffer(flagsBuf_, PollBytes());
    if (combineV2Info_->hasExpertScales) {
        tpipe_->InitBuffer(expertScalesBuf_, AlignUb(combineV2Info_->k * sizeof(float)));
    }
    if (enableSpecialExpert_) {
        tpipe_->InitBuffer(expertIdsBuf_, AlignUb(combineV2Info_->k * sizeof(int32_t)));
    }
    if (combineV2Info_->isTokenMask || combineV2Info_->isExpertMask) {
        tpipe_->InitBuffer(xActMaskTBuf_, AlignUb(combineV2Info_->isExpertMask ? combineV2Info_->k : 1U));
    }
    if (combineV2Info_->constExpertNum != 0U) {
        tpipe_->InitBuffer(mulBuf_, hFloatAlignSize_);
    }
    if constexpr (kQuantized) {
        tpipe_->InitBuffer(quantResultBuf_, recvSlots * combineV2Info_->urmaRowStride);
        LocalTensor<float> scaleDupLocalTensor = rowTmpFloatBuf_.Get<float>();
        LocalTensor<float> scaleDivFloatTensor = scaleDupLocalTensor;
        if constexpr (kInt8) {
            tpipe_->InitBuffer(quantScaleBuf_, scaleNumAlignSize_);
            scaleDivFloatTensor = quantScaleBuf_.Get<float>();
        }
        quantInst_.SetDeQuantInitParams(expandXInBuf_.Get<half>(), scaleDupLocalTensor, scaleDupLocalTensor,
                                        scaleDivFloatTensor);
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::InitWindowState()
{
    slots_ = maxBs_ * slotsPerToken_;
    if constexpr (kQuantized) {
        // 按均衡路由估算每个对端的打包字节数，限制首块发布延迟。
        constexpr uint64_t firstChunkTargetBytes = 256U * 1024U;
        const uint32_t slotsPerCommit = epWorldSize_ * kStageRows;
        const uint32_t workers = combineV2Info_->aivNum - sendAivNum_;
        // Host 按最小块宽预留偏移表，每 1024 个槽预留一组进度记录。
        while (chunkSlots_ > 128U &&
               (static_cast<uint64_t>(slots_) * (epWorldSize_ - 1U) < SEND_SLOTS * workers * chunkSlots_ ||
                slotsPerCommit < chunkSlots_ ||
                static_cast<uint64_t>(chunkSlots_) * commDataBytes_ >
                    epWorldSize_ * firstChunkTargetBytes * rowsPerSlot_)) {
            chunkSlots_ /= 2U;
        }
        // 长序列可增大段宽以减少轮询次数，但每次加宽后至少要保留 16 段。
        uint32_t step = 1024U;
        while (step < 4096U && 2U * step * 16U <= slots_) {
            step *= 2U;
        }
        chunksPerStep_ = step / chunkSlots_;
    }
    chunks_ = 1U + (slots_ - 1U) / chunkSlots_;
    if constexpr (!kQuantized) {
        // 尽量分成两段以重叠收发，段长受均衡路由下的源行排序容量限制。
        const uint32_t half = chunks_ > 1U ? chunks_ / 2U : 1U;
        // 即使整段都发往同一对端，发送队列也要给下一条进度 WQE 留出空间。
        constexpr uint32_t maxChunks = (URMA_SQ_LIMIT - 2U) / CHUNK;
        chunksPerStep_ = half < epWorldSize_ ? half : epWorldSize_;
        chunksPerStep_ = chunksPerStep_ < maxChunks ? chunksPerStep_ : maxChunks;
    }
    const uint64_t steps = (chunks_ + chunksPerStep_ - 1U) / chunksPerStep_;
    // 在标记区依次存放段进度、分块偏移和源行反向索引。
    offsets_.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint32_t*>(GetRowFlagAddr(localWinBaseAddr_, 2U * steps * epWorldSize_)));
    offsets_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    routes_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(GetRowFlagAddr(
        localWinBaseAddr_, 2U * steps * epWorldSize_ + static_cast<uint64_t>(chunks_) * (epWorldSize_ - 1U))));
    TBuf<> clearBuf;
    tpipe_->InitBuffer(clearBuf, CLEAR_FLAG_BYTES);
    LocalTensor<uint32_t> zero = clearBuf.Get<uint32_t>();
    Duplicate(zero, 0U, CLEAR_FLAG_BYTES / sizeof(uint32_t));
    SyncFunc<HardEvent::V_MTE3>();
    GlobalTensor<uint32_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(GetRowFlagAddr(localWinBaseAddr_, 0U)));
    flags.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const uint64_t words = (combineV2Info_->urmaDataOffset - combineV2Info_->urmaFlagOffset) / sizeof(uint32_t);
    constexpr uint32_t block = CLEAR_FLAG_BYTES / sizeof(uint32_t);
    for (uint64_t i = coreIdx_ * block; i < words; i += combineV2Info_->aivNum * block) {
        DataCopy(flags[i], zero, static_cast<uint32_t>(words - i > block ? block : words - i));
    }
    SyncFunc<HardEvent::MTE3_S>();
    if constexpr (kQuantized) {
        if (coreIdx_ == 0U && sendAivNum_ != 0U) {
            GlobalTensor<uint32_t> ready;
            ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace_ + kQuantWorkspaceOffset - kFlagBytes));
            ready.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(ready, zero, kFlagBytes / sizeof(uint32_t));
            SyncFunc<HardEvent::MTE3_S>();
        }
    }
    if (combineV2Info_->aivNum > 1U) {
        SyncAll<true>();
    }
    tpipe_->Reset();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline uint32_t MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::RouteSlot(
    const LocalTensor<int32_t>& expandIdxLocal, uint32_t localIndex) const
{
    const uint32_t baseOffset = localIndex * EXPAND_IDX_INFO;
    const uint32_t tokenId = static_cast<uint32_t>(expandIdxLocal.GetValue(baseOffset + 1U));
    const uint32_t topkId = static_cast<uint32_t>(expandIdxLocal.GetValue(baseOffset + 2U));
    return tokenId < maxBs_ && topkId < slotsPerToken_ ? tokenId * slotsPerToken_ + topkId : slots_;
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::CopyExpandXToWindow(
    uint32_t tkIndex, GM_ADDR dstAddr)
{
    LocalTensor<ExpandXType> expandXInLocal = expandXInBuf_.Get<ExpandXType>();
    const DataCopyExtParams copyParams{1U, hExpandXTypeSize_, 0U, 0U, 0U};
    const DataCopyPadExtParams<ExpandXType> padParams{kQuantized, 0U, 0U, 0};
    DataCopyPad(expandXInLocal, expandXGM_[static_cast<uint64_t>(tkIndex) * combineV2Info_->h], copyParams, padParams);
    GlobalTensor<ExpandXType> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(dstAddr));
    dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    SyncFunc<HardEvent::MTE2_MTE3>();
    DataCopyPad(dst, expandXInLocal, copyParams);
    SyncFunc<HardEvent::MTE3_MTE2>();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::LoadSendRows(
    LocalTensor<uint32_t> source, uint32_t rows, uint32_t i)
{
    const uint32_t slot = i & (sendSlots_ - 1U);
    if (i >= sendSlots_) {
        WaitFlag<HardEvent::V_MTE2>(sendInputFree_[slot]);
    }
    const uint32_t step = kMxFp8 ? AlignUp(combineV2Info_->h, MXFP8_INPUT_ALIGN_ELEMENTS) :
                                   AlignUb(hExpandXTypeSize_) / sizeof(ExpandXType);
    for (uint32_t j = 0; j < rowsPerSlot_; ++j) {
        const uint32_t r = i * rowsPerSlot_ + j;
        const uint32_t begin = source.GetValue(r < rows ? r : rows - 1U) - 1U;
        auto input = expandXInBuf_.Get<ExpandXType>()[(slot * rowsPerSlot_ + j) * step];
        DataCopyPad(input, expandXGM_[static_cast<uint64_t>(begin) * combineV2Info_->h],
                    DataCopyExtParams{1U, hExpandXTypeSize_, 0U, 0U, 0U},
                    DataCopyPadExtParams<ExpandXType>{true, 0U, 0U, 0});
    }
    SetFlag<HardEvent::MTE2_V>(sendInputReady_[slot]);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PackSlot(
    LocalTensor<uint32_t> source, uint32_t rows, uint32_t base, uint32_t i, bool local)
{
    const uint32_t slot = i & (sendSlots_ - 1U);
    const uint32_t step = kMxFp8 ? AlignUp(combineV2Info_->h, MXFP8_INPUT_ALIGN_ELEMENTS) :
                                   AlignUb(hExpandXTypeSize_) / sizeof(ExpandXType);
    auto input = expandXInBuf_.Get<ExpandXType>()[slot * rowsPerSlot_ * step];
    auto output =
        quantResultBuf_.Get<ExpandXType>()[slot * rowsPerSlot_ * (combineV2Info_->urmaRowStride / sizeof(ExpandXType))];
    WaitFlag<HardEvent::MTE2_V>(sendInputReady_[slot]);
    if (i >= sendSlots_) {
        WaitFlag<HardEvent::MTE3_V>(sendOutputFree_[slot]);
    }
    quantInst_.QuantProcess(output, input);
    if constexpr (kMxFp8) {
        SyncFunc<HardEvent::V_MTE3>();
    }
    if ((i + sendSlots_) * rowsPerSlot_ < rows) {
        SetFlag<HardEvent::V_MTE2>(sendInputFree_[slot]);
    }
    for (uint32_t j = 0; j < rowsPerSlot_ && i * rowsPerSlot_ + j < rows; ++j) {
        const uint32_t r = i * rowsPerSlot_ + j;
        const uint64_t pos = local ? source.GetValue(LOCAL_ROWS + r) : base + r;
        GM_ADDR addr = local ? GetWinDataAddr(localWinBaseAddr_) + pos * combineV2Info_->urmaRowStride :
                               workspace_ + kQuantWorkspaceOffset + pos * sendStride_;
        GlobalTensor<ExpandXType> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ ExpandXType*>(addr));
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if (rowsPerSlot_ == 1U) {
            DataCopyPad(dst, output, DataCopyExtParams{1U, commDataBytes_, 0U, 0U, 0U});
        } else {
            // QuantProcess 先连续存放所有 INT8 数据，再存缩放系数。写出时按行重新配对。
            const uint32_t h = combineV2Info_->h;
            const uint32_t scale = commDataBytes_ - h;
            DataCopy(dst, output[j * h / sizeof(ExpandXType)], h / sizeof(ExpandXType));
            DataCopy(dst[h / sizeof(ExpandXType)], output[(2U * h + j * scale) / sizeof(ExpandXType)],
                     scale / sizeof(ExpandXType));
        }
    }
    if ((i + sendSlots_) * rowsPerSlot_ < rows) {
        SetFlag<HardEvent::MTE3_V>(sendOutputFree_[slot]);
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::LoadRoutes(uint32_t begin,
                                                                                               uint32_t rows)
{
    auto indices = indexCountsBuf_.Get<int32_t>();
    const uint32_t bytes = rows * EXPAND_IDX_INFO * sizeof(int32_t);
    DataCopyPad(indices, expandIdxGM_[static_cast<uint64_t>(begin) * EXPAND_IDX_INFO],
                DataCopyExtParams{1U, bytes, 0U, 0U, 0U}, DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    SyncFunc<HardEvent::MTE2_S>();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::StageRows(uint32_t begin,
                                                                                              uint32_t rows)
{
    auto indices = indexCountsBuf_.Get<int32_t>();
    auto ordinals = indexCountsBuf_.Get<int32_t>()[kStageRows * EXPAND_IDX_INFO];
    for (uint32_t i = 0; i < rows; ++i) {
        ordinals.SetValue(i * 8U, begin + i + 1U);
    }
    SyncFunc<HardEvent::S_MTE3>();
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t peer = indices.GetValue(i * EXPAND_IDX_INFO);
        const uint64_t slot = RouteSlot(indices, i);
        if (peer >= epWorldSize_ || slot >= slots_) {
            continue;
        }
        if (peer == epRankId_) {
            CopyExpandXToWindow(begin + i, GetWinDataAddr(localWinBaseAddr_) + slot * combineV2Info_->urmaRowStride);
        } else {
            const uint32_t remote = peer - (peer > epRankId_);
            // 每个目标槽只有一个写入者，表项为 0 表示该槽没有来自本卡的结果。
            DataCopyPad(routes_[static_cast<uint64_t>(remote) * slots_ + slot], ordinals[i * 8U],
                        DataCopyExtParams{1U, 4U, 0U, 0U, 0U});
        }
    }
    SyncFunc<HardEvent::MTE3_S>();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline uint32_t MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::SelectRows(uint32_t remote,
                                                                                                   uint32_t chunk,
                                                                                                   bool send)
{
    const uint32_t start = chunk * chunkSlots_;
    const uint32_t rows = slots_ - start < chunkSlots_ ? slots_ - start : chunkSlots_;
    auto values = indexCountsBuf_.Get<int32_t>();
    auto selected = values[CHUNK];
    auto order = values[2 * CHUNK];
    auto mask = values[3 * CHUNK].template ReinterpretCast<uint8_t>();
    DataCopyPad(values, routes_[static_cast<uint64_t>(remote) * slots_ + start],
                DataCopyExtParams{1U, rows * 4U, 0U, 0U, 0U}, DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE2_V>();
    CompareScalar(mask, values, static_cast<int32_t>(0), CMPMODE::NE, AlignUp(rows, 64U));
    uint64_t valid = 0;
    auto bits = mask.template ReinterpretCast<uint32_t>();
    if (send) {
        CreateVecIndex(order, static_cast<int32_t>(start), rows);
        GatherMask(selected, order, bits, true, rows, {1, 1, 0, 0}, valid);
        if constexpr (!kQuantized) {
            GatherMask(order, values, bits, true, rows, {1, 1, 0, 0}, valid);
        }
    } else {
        GatherMask(selected, values, bits, true, rows, {1, 1, 0, 0}, valid);
    }
    SyncFunc<HardEvent::V_S>();
    return static_cast<uint32_t>(valid);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PackRows(
    LocalTensor<uint32_t> source, uint32_t rows, uint32_t base, bool local)
{
    const uint32_t groups = (rows + rowsPerSlot_ - 1U) / rowsPerSlot_;
    for (uint32_t i = 0; i + 1U < sendSlots_ && i < groups; ++i) {
        LoadSendRows(source, rows, i);
    }
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t next = i + sendSlots_ - 1U;
        if (next < groups) {
            LoadSendRows(source, rows, next);
        }
        PackSlot(source, rows, base, i, local);
    }
    SyncFunc<HardEvent::MTE3_V>();
    SyncFunc<HardEvent::V_MTE2>();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PackLocalRows(uint32_t worker,
                                                                                                  uint32_t workers,
                                                                                                  uint32_t total)
{
    // 每 8 个路由三元组恰好占满整数个 UB 块，各准备核按组交错处理。
    constexpr uint32_t run = UB_ALIGN / sizeof(int32_t);
    constexpr uint32_t bytes = EXPAND_IDX_INFO * sizeof(int32_t);
    auto indices = indexCountsBuf_.Get<int32_t>();
    auto local = indexCountsBuf_.Get<uint32_t>()[LOCAL_ROWS * EXPAND_IDX_INFO];
    for (uint32_t begin = worker * run; begin < total;) {
        const uint32_t width = total - begin < run ? total - begin : run;
        const uint32_t runs = 1U + (total - begin - width) / (workers * run);
        const uint16_t blocks = runs < LOCAL_ROWS / run ? runs : LOCAL_ROWS / run;
        DataCopyPad(indices, expandIdxGM_[static_cast<uint64_t>(begin) * EXPAND_IDX_INFO],
                    DataCopyExtParams{blocks, width * bytes, (workers - 1U) * run * bytes, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
        SyncFunc<HardEvent::MTE2_S>();
        uint32_t count = 0;
        for (uint32_t i = 0; i < blocks * width; ++i) {
            if (indices.GetValue(i * EXPAND_IDX_INFO) == epRankId_) {
                const uint32_t slot = RouteSlot(indices, i);
                if (slot >= slots_) {
                    continue;
                }
                const uint32_t row = begin + i + (i / run) * run * (workers - 1U);
                local.SetValue(count, row + 1U);
                local.SetValue(LOCAL_ROWS + count, slot);
                ++count;
            }
        }
        PackRows(local, count, 0U, true);
        SyncFunc<HardEvent::S_MTE2>();
        begin += blocks * workers * run;
    }
    if (sendAivNum_ == 0U) {
        return;
    }
    GlobalTensor<uint8_t> done;
    done.SetGlobalBuffer(workspace_ + kQuantWorkspaceOffset - kFlagBytes);
    done.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto flag = countBuf_.Get<uint8_t>();
    SyncFunc<HardEvent::MTE3_S>();
    flag.SetValue(0, 1U);
    SyncFunc<HardEvent::S_MTE3>();
    DataCopyPad(done[worker], flag, DataCopyExtParams{1U, 1U, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE3_S>();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PackRemoteRows(uint32_t workers,
                                                                                                   uint32_t total)
{
    // 按实际行数为每个准备核分配连续的 Workspace 区间，适应对端负载不均。
    const uint32_t peers = epWorldSize_ - 1U;
    const uint64_t tasks = static_cast<uint64_t>(chunks_) * peers;
    const uint32_t worker = coreIdx_ - sendAivNum_;
    GlobalTensor<uint32_t> counts;
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace_ + kFlagBytes));
    auto local = indexCountsBuf_.Get<uint32_t>();
    if (worker < workers) {
        uint32_t count = 0;
        for (uint64_t task = worker; task < tasks; task += workers) {
            count += SelectRows(task % peers, task / peers, false);
            SyncFunc<HardEvent::V_MTE2>();
        }
        local.SetValue(0, count);
        SyncFunc<HardEvent::S_MTE3>();
        DataCopyPad(counts[worker], local, DataCopyExtParams{1U, 4U, 0U, 0U, 0U});
        SyncFunc<HardEvent::MTE3_S>();
    }
    if (combineV2Info_->aivNum > 1U) {
        SyncAll<true>();
    }
    if (coreIdx_ < sendAivNum_) {
        return;
    }

    if (worker < workers) {
        DataCopy(local, counts, AlignUp(workers, 8U));
        SyncFunc<HardEvent::MTE2_S>();
        uint32_t base = 0;
        for (uint32_t i = 0; i < worker; ++i) {
            base += local.GetValue(i);
        }
        SyncFunc<HardEvent::S_MTE2>();
        // 先准备首批远端数据，发送期间再准备一批，随后处理自卡行。
        const uint32_t prefix = workers * 2U * epWorldSize_ * kStageRows / chunkSlots_;
        uint64_t task = worker;
        for (; task < tasks && task < prefix; task += workers) {
            PackChunk(task % peers, task / peers, base);
        }
        PackLocalRows(worker, workers, total);
        for (; task < tasks; task += workers) {
            PackChunk(task % peers, task / peers, base);
        }
    }
    // 其他准备核可能仍在写本核要归并的自卡行，发送核无需参与等待。
    GlobalTensor<uint8_t> done;
    done.SetGlobalBuffer(workspace_ + kQuantWorkspaceOffset - kFlagBytes);
    auto ready = indexCountsBuf_.Get<uint8_t>();
    done.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    bool complete;
    do {
        DataCopy(ready, done, kFlagBytes);
        SyncFunc<HardEvent::MTE2_S>();
        complete = true;
        for (uint32_t i = 0; i < workers; ++i) {
            complete &= ready.GetValue(i) != 0;
        }
        SyncFunc<HardEvent::S_MTE2>();
    } while (!complete);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PackChunk(uint32_t remote,
                                                                                              uint32_t chunk,
                                                                                              uint32_t& base)
{
    const uint32_t rows = SelectRows(remote, chunk, false);
    if (rows == 0U) {
        SyncFunc<HardEvent::V_MTE2>();
        return;
    }
    auto source = indexCountsBuf_.Get<uint32_t>()[CHUNK];
    PackRows(source, rows, base, false);
    // 整块量化结果写完后，再发布 Workspace 首行号加一的值。0 表示尚未就绪。
    SyncFunc<HardEvent::MTE3_S>();
    auto record = countBuf_.Get<uint32_t>();
    record.SetValue(0, base + 1U);
    base += rows;
    SyncFunc<HardEvent::S_MTE3>();
    DataCopy(offsets_[(static_cast<uint64_t>(remote) * chunks_ + chunk) * 8U], record, 8);
    SyncFunc<HardEvent::MTE3_S>();
    SyncFunc<HardEvent::S_MTE2>();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::BeginPeerEpoch(
    uint32_t physicalPeer)
{
    // 只有参与通信的卡对才推进轮次，重新加入的卡可能已跳过多轮调用。
    epochAddr_ = GetControlAddr(localWinBaseAddr_, COMBINE_EPOCH_OFFSET, physicalPeer);
    GlobalTensor<uint64_t> state;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(epochAddr_));
    state.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto control = dataStateBuf_.Get<uint64_t>();
    DataCopy(control, state, kRowFlagBytes / sizeof(uint64_t));
    SyncFunc<HardEvent::MTE2_S>();
    // 双方从已清零的窗口开始计数，0 表示尚未发布。
    const uint64_t previous = control.GetValue(0U);
    opCnt_ = previous == UINT64_MAX ? 1UL : previous + 1UL;
    control.SetValue(0U, opCnt_);
    SyncFunc<HardEvent::S_MTE3>();
    DataCopy(state, control, kRowFlagBytes / sizeof(uint64_t));
    SyncFunc<HardEvent::MTE3_S>();
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::PublishControl(
    HcommBatchHandle& batchHandle, GM_ADDR addr, bool last)
{
    if (last) {
        hcomm_.template WriteNbi<CHANNEL_FLAG_WQE_CONFIG>(batchHandle, addr, epochAddr_, sizeof(uint64_t));
    } else {
        hcomm_.template WriteNbi<ENTRY_WQE_CONFIG>(batchHandle, addr, epochAddr_, sizeof(uint64_t));
    }
    hcomm_.BatchCommit(batchHandle);
    if (last) {
        hcomm_.Drain(batchHandle);
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::WaitForEntry(uint32_t peer)
{
    // 双方都要先收到对端的 ENTER 才能发送 DONE。
    // 对端收到本卡有序写入的 DONE 后，下一轮才能复用该 ENTER 槽。
    GlobalTensor<uint64_t> entry;
    entry.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint64_t*>(GetControlAddr(localWinBaseAddr_, COMBINE_ENTER_OFFSET, peer)));
    LocalTensor<uint64_t> local = dataStateBuf_.Get<uint64_t>();
    entry.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    uint64_t observed;
    do {
        DataCopy(local, entry, kRowFlagBytes / sizeof(uint64_t));
        SyncFunc<HardEvent::MTE2_S>();
        observed = local.GetValue(0U);
        SyncFunc<HardEvent::S_MTE2>();
    } while (observed != opCnt_);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::SendSortedRows(
    HcommBatchHandle& batchHandle, GM_ADDR window, uint32_t rows, uint32_t& queued)
{
    auto source = orderBuf_.Get<uint32_t>();
    auto target = source[SORT_ROWS];
    auto keys = orderBuf_.Get<float>()[3U * SORT_ROWS];
    auto index = source[4U * SORT_ROWS];
    auto order = source[5U * SORT_ROWS];
    auto temp = orderBuf_.Get<float>()[6U * SORT_ROWS];
    auto sorted = orderBuf_.Get<float>()[10U * SORT_ROWS];
    const uint32_t repeats = (rows + 31U) / 32U;
    auto ids = source.template ReinterpretCast<int32_t>();
    for (uint32_t i = rows; i < repeats * 32U; ++i) {
        ids.SetValue(i, -1);
    }
    SyncFunc<HardEvent::S_V>();
    Cast(keys, ids, RoundMode::CAST_NONE, repeats * 32U);
    auto sequence = index.template ReinterpretCast<int32_t>();
    CreateVecIndex(sequence, static_cast<int32_t>(0), repeats * 32U);
    LocalTensor<float> concat;
    Concat(concat, keys, temp, repeats);
    Sort<float, true>(sorted, concat, index, temp, repeats);
    Extract(keys, order, sorted, repeats);
    SyncFunc<HardEvent::V_S>();
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t j = order.GetValue(i);
        GM_ADDR src = expandXGMAddr_ + static_cast<uint64_t>(source.GetValue(j)) * hExpandXTypeSize_;
        GM_ADDR dst =
            GetWinDataAddr(window) + static_cast<uint64_t>(target.GetValue(j)) * combineV2Info_->urmaRowStride;
        hcomm_.template WriteNbi<DATA_WQE_CONFIG>(batchHandle, dst, src, commDataBytes_);
        if (++queued == kStageRows) {
            hcomm_.BatchCommit(batchHandle);
            sqUsed_ += queued;
            queued = 0;
        }
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::SendExpertRows(
    uint32_t peer, GM_ADDR window, HcommBatchHandle& batchHandle)
{
    const uint32_t remote = peer - (peer > epRankId_);
    uint32_t queued = 0;
    uint32_t buffered = 0;
    for (uint32_t chunk = 0; chunk < chunks_; ++chunk) {
        const uint32_t rows = SelectRows(remote, chunk, true);
        auto slots = indexCountsBuf_.Get<uint32_t>()[CHUNK];
        auto source = indexCountsBuf_.Get<uint32_t>()[2 * CHUNK];
        if constexpr (!kQuantized) {
            auto src = orderBuf_.Get<uint32_t>();
            for (uint32_t i = 0; i < rows; ++i) {
                const uint32_t row = source.GetValue(i) - 1U;
                src.SetValue(buffered, row);
                src.SetValue(SORT_ROWS + buffered, slots.GetValue(i));
                if (++buffered == SORT_ROWS) {
                    SendSortedRows(batchHandle, window, buffered, queued);
                    buffered = 0;
                }
            }
            if (buffered && ((chunk + 1U) % chunksPerStep_ == 0U || chunk + 1U == chunks_)) {
                SendSortedRows(batchHandle, window, buffered, queued);
                buffered = 0;
            }
        } else {
            auto record = dataStateBuf_.Get<uint32_t>();
            uint32_t base = 0;
            while (rows != 0U && base == 0U) {
                DataCopy(record, offsets_[(static_cast<uint64_t>(remote) * chunks_ + chunk) * 8U], 8);
                SyncFunc<HardEvent::MTE2_S>();
                base = record.GetValue(0);
                SyncFunc<HardEvent::S_MTE2>();
            }
            for (uint32_t i = 0; i < rows; ++i) {
                GM_ADDR src = workspace_ + kQuantWorkspaceOffset + static_cast<uint64_t>(base - 1U + i) * sendStride_;
                const uint64_t slot = slots.GetValue(i);
                GM_ADDR dst = GetWinDataAddr(window) + slot * combineV2Info_->urmaRowStride;
                hcomm_.template WriteNbi<DATA_WQE_CONFIG>(batchHandle, dst, src, commDataBytes_);
                if (++queued == kStageRows) {
                    hcomm_.BatchCommit(batchHandle);
                    sqUsed_ += queued;
                    queued = 0;
                }
            }
        }
        SyncFunc<HardEvent::S_MTE2>();
        if ((chunk + 1U) % chunksPerStep_ == 0U && chunk + 1U < chunks_) {
            GM_ADDR flag = GetRowFlagAddr(
                window, 2ULL * (static_cast<uint64_t>(chunk / chunksPerStep_) * epWorldSize_ + epRankId_));
            bool high = sqUsed_ + queued + chunkSlots_ * chunksPerStep_ + 2U >= URMA_SQ_LIMIT;
            if (high) {
                hcomm_.template WriteNbi<CHANNEL_FLAG_WQE_CONFIG>(batchHandle, flag, epochAddr_, sizeof(uint64_t));
            } else {
                hcomm_.template WriteNbi<PROGRESS_CONFIG>(batchHandle, flag, epochAddr_, sizeof(uint64_t));
            }
            hcomm_.BatchCommit(batchHandle);
            sqUsed_ += queued + 1U;
            queued = 0;
            if (high) {
                hcomm_.Drain(batchHandle);
                sqUsed_ = 0U;
            }
        }
    }
    if (queued != 0U) {
        hcomm_.BatchCommit(batchHandle);
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::SendToRank(uint32_t peer)
{
    const uint32_t physical = PhysicalRank(peer);
    const uint32_t self = combineV2Info_->epRankId;
    if (physical == self || physical >= combineV2Info_->epWorldSize) {
        return;
    }
    GM_ADDR window = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[physical]);
    HcommBatchHandle batchHandle{};
    const uint32_t index = physical - (physical > self);
    ChannelHandle channel = static_cast<ChannelHandle>(mc2Context_->hcommHandle_[index]);
    hcomm_.Lock(channel);
    batchHandle = hcomm_.MakeBatchHandle(channel, hcommBatchBuf_.Get<uint8_t>(), HCOMM_BATCH_BUFFER_BYTES, window);
    BeginPeerEpoch(physical);
    PublishControl(batchHandle, GetControlAddr(window, COMBINE_ENTER_OFFSET, self), false);
    sqUsed_ = 1U;
    WaitForEntry(physical);
    SendExpertRows(peer, window, batchHandle);
    // 即使没有发往该对端的数据，也要用最后一次有序写通知末段完成。
    const uint64_t finalStep = (chunks_ - 1U) / chunksPerStep_;
    PublishControl(batchHandle, GetRowFlagAddr(window, 2ULL * (finalStep * epWorldSize_ + epRankId_)), true);
    hcomm_.Unlock(channel);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::ProcessSend()
{
    tpipe_->InitBuffer(dataStateBuf_, kFlagBytes);
    tpipe_->InitBuffer(indexCountsBuf_, PLAN_BYTES);
    if constexpr (!kQuantized) {
        // 每段 SORT_ROWS 个字，源行、目标槽、预留、键、索引和顺序各占 1 段，暂存占 4 段，排序结果占 2 段。
        tpipe_->InitBuffer(orderBuf_, 12U * SORT_ROWS * sizeof(uint32_t));
    }
    tpipe_->InitBuffer(hcommBuf_, HCOMM_INIT_SIZE);
    tpipe_->InitBuffer(hcommBatchBuf_, HCOMM_BATCH_BUFFER_BYTES);
    Duplicate<uint8_t>(hcommBatchBuf_.Get<uint8_t>(), 0U, HCOMM_BATCH_BUFFER_BYTES);
    SyncFunc<HardEvent::V_S>();
    hcomm_.Init(hcommBuf_.Get<uint8_t>(), HCOMM_INIT_SIZE);
    const uint32_t senders = sendAivNum_ == 0U ? 1U : sendAivNum_;
    for (uint32_t i = coreIdx_; i < epWorldSize_ - 1U; i += senders) {
        SendToRank(i + static_cast<uint32_t>(i >= epRankId_));
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::LoadMoeExpert(
    LocalTensor<RowType>& rowUb, GM_ADDR wAddr, uint32_t count)
{
    GlobalTensor<RowType> rowTmpGlobal;
    rowTmpGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ RowType*>(wAddr));
    rowTmpGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const DataCopyExtParams copyParams{1U, commDataBytes_ * count, 0U, 0U, 0U};
    const DataCopyPadExtParams<RowType> padParams{kQuantized, 0U, 0U, 0};
    DataCopyPad(rowUb, rowTmpGlobal, copyParams, padParams);
}

// 只读取当前 token 的元数据，避免 UB 占用随 BS 增长。
template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline bool MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::LoadTokenRouting(
    uint64_t tokenIndex)
{
    const uint32_t k = combineV2Info_->k;
    if (!enableSpecialExpert_ && !combineV2Info_->isTokenMask && !combineV2Info_->isExpertMask) {
        return true;
    }
    SyncFunc<HardEvent::S_MTE2>();
    if (enableSpecialExpert_) {
        DataCopyExtParams copy{1U, static_cast<uint32_t>(k * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(expertIdsBuf_.Get<int32_t>(), expertIdsGM_[tokenIndex * k], copy,
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    }
    if (combineV2Info_->isTokenMask || combineV2Info_->isExpertMask) {
        const uint32_t count = combineV2Info_->isExpertMask ? k : 1U;
        LocalTensor<bool> mask = xActMaskTBuf_.Get<bool>();
        DataCopyPad(mask, xActiveMaskGM_[tokenIndex * count], DataCopyExtParams{1U, count, 0U, 0U, 0U},
                    DataCopyPadExtParams<bool>{false, 0U, 0U, 0});
        SyncFunc<HardEvent::MTE2_S>();
        for (uint32_t i = 0U; i < count; ++i) {
            if (mask.GetValue(i)) {
                return true;
            }
        }
        // 与 MTE 保持一致，无效 token 即使传入 sharedExpertX 也不写输出。
        return false;
    }
    SyncFunc<HardEvent::MTE2_S>();
    return true;
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
template <typename T>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::LoadFloatRow(
    const GlobalTensor<T>& source, uint64_t row, LocalTensor<float> dst)
{
    const uint32_t h = combineV2Info_->h;
    LocalTensor<T> input = expandXInBuf_.Get<T>();
    SyncFunc<HardEvent::MTE3_MTE2>();
    SyncFunc<HardEvent::V_MTE2>();
    DataCopyPad(input, source[row * h], DataCopyExtParams{1U, hExpandXTypeSize_, 0U, 0U, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, 0});
    SyncFunc<HardEvent::MTE2_V>();
    Cast(dst, input, RoundMode::CAST_NONE, h);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline float MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::CalConstExpertAlpha(
    const GlobalTensor<ExpandXType>& alpha, uint32_t constExpertIdx, LocalTensor<float> oriXLocal,
    LocalTensor<float> weightLocal)
{
    const uint32_t h = combineV2Info_->h;
    LoadFloatRow(alpha, constExpertIdx, weightLocal);
    Mul(weightLocal, weightLocal, oriXLocal, h);
    SumParams params{1, AlignUb(h * sizeof(float)) / static_cast<uint32_t>(sizeof(float)), h};
    Sum(weightLocal, weightLocal, params);
    SyncFunc<HardEvent::V_S>();
    const float value = weightLocal.GetValue(0);
    SyncFunc<HardEvent::S_V>();
    return value;
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::ProcessConstantExpert(
    uint32_t constExpertIdx, LocalTensor<float> oriXLocal)
{
    const uint32_t h = combineV2Info_->h;
    LocalTensor<float> weightLocal = mulBuf_.Get<float>();
    float alpha1 = CalConstExpertAlpha(constExpertAlpha1GM_, constExpertIdx, oriXLocal, weightLocal);
    float alpha2 = CalConstExpertAlpha(constExpertAlpha2GM_, constExpertIdx, oriXLocal, weightLocal);
    const float maxAlpha = alpha1 > alpha2 ? alpha1 : alpha2;
    weightLocal.SetValue(0, alpha1 - maxAlpha);
    weightLocal.SetValue(1, alpha2 - maxAlpha);
    SyncFunc<HardEvent::S_V>();
    Exp(weightLocal, weightLocal, 2U);
    SyncFunc<HardEvent::V_S>();
    alpha1 = weightLocal.GetValue(0);
    alpha2 = weightLocal.GetValue(1);
    const float denom = alpha1 + alpha2;
    SyncFunc<HardEvent::S_V>();
    LoadFloatRow(constExpertVGM_, constExpertIdx, weightLocal);
    Muls(oriXLocal, oriXLocal, alpha1 / denom, h);
    Muls(weightLocal, weightLocal, alpha2 / denom, h);
    Add(oriXLocal, oriXLocal, weightLocal, h);
}

// 被屏蔽的槽和本核处理的特殊专家槽没有入站写入，无需等待就绪标记。
template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline bool MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::ProcessLocalSlot(
    uint64_t tokenIndex, uint32_t topkId, LocalTensor<float> sum)
{
    if (combineV2Info_->isExpertMask && !xActMaskTBuf_.Get<bool>().GetValue(topkId)) {
        return true;
    }
    if (!enableSpecialExpert_) {
        return false;
    }
    const uint32_t expertId = static_cast<uint32_t>(expertIdsBuf_.Get<int32_t>().GetValue(topkId));
    if (expertId < combineV2Info_->moeExpertNum) {
        return false;
    }
    const uint32_t specialIdx = expertId - combineV2Info_->moeExpertNum;
    if (specialIdx < combineV2Info_->zeroExpertNum) {
        return true;
    }
    const uint32_t copyOrConstIdx = specialIdx - combineV2Info_->zeroExpertNum;
    const bool isConst = copyOrConstIdx >= combineV2Info_->copyExpertNum;
    if (isConst && copyOrConstIdx - combineV2Info_->copyExpertNum >= combineV2Info_->constExpertNum) {
        return true;
    }
    LocalTensor<float> row = rowTmpFloatBuf_.Get<float>();
    LoadFloatRow(oriXGM_, tokenIndex, row);
    if (isConst) {
        ProcessConstantExpert(copyOrConstIdx - combineV2Info_->copyExpertNum, row);
    }
    if (combineV2Info_->hasExpertScales) {
        Muls(row, row, expertScalesBuf_.Get<float>().GetValue(topkId), combineV2Info_->h);
    }
    Add(sum, sum, row, combineV2Info_->h);
    SyncFunc<HardEvent::V_MTE2>();
    return true;
}

// 仅处理连续且向量对齐的行。转换结果保留在寄存器中，按 FP32 先乘后加。
template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::AccumulateWeightedRow(
    __ubuf__ ExpandXType* row, __ubuf__ float* sum, float weight, uint32_t h)
{
    static constexpr Reg::CastTrait castFp32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    const uint16_t repeats = static_cast<uint16_t>(h / FP32_LANES);
    __VEC_SCOPE__
    {
        Reg::RegTensor<ExpandXType> input;
        Reg::RegTensor<float> value, acc;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        for (uint16_t i = 0; i < repeats; ++i) {
            const uint32_t offset = i * FP32_LANES;
            Reg::LoadAlign<ExpandXType, Reg::LoadDist::DIST_UNPACK_B16>(input, row + offset);
            Reg::LoadAlign(acc, sum + offset);
            Reg::Cast<float, ExpandXType, castFp32>(value, input, mask);
            Reg::Muls(value, value, weight, mask);
            Reg::Add(acc, acc, value, mask);
            Reg::StoreAlign(sum + offset, acc, mask);
        }
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::ReceiveBatch(
    LocalTensor<RowType>& rows, GM_ADDR address, uint32_t count, uint32_t batch, uint32_t left)
{
    if (!useRecvPipeline_) {
        LoadMoeExpert(rows, address, count);
        SyncFunc<HardEvent::MTE2_V>();
        return;
    }
    // 每个就绪区间从槽 0 开始搬入，预取不得越过已发布进度的范围。
    const uint32_t slot = batch & 1U;
    if (batch == 0U) {
        LoadMoeExpert(rows, address, count);
        SetFlag<HardEvent::MTE2_V>(recvInputReady_[0]);
    }
    if (left > 0U) {
        const uint32_t nextSlot = slot ^ 1U;
        if (batch != 0U) {
            WaitFlag<HardEvent::V_MTE2>(recvInputFree_[nextSlot]);
        }
        const uint32_t slotElements = recvBatchRows_ * combineV2Info_->urmaRowStride / sizeof(RowType);
        LocalTensor<RowType> nextBatch = rows[nextSlot * slotElements];
        LoadMoeExpert(nextBatch, address + count * combineV2Info_->urmaRowStride,
                      left < recvBatchRows_ ? left : recvBatchRows_);
        SetFlag<HardEvent::MTE2_V>(recvInputReady_[nextSlot]);
    }
    WaitFlag<HardEvent::MTE2_V>(recvInputReady_[slot]);
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::AccumulateQuantizedRow(
    ReceiveBuffers& buffers, uint32_t offset, uint32_t topkId, bool weighted)
{
    LocalTensor<XType> quantRow = buffers.rows[offset];
    if constexpr (kInt8) {
        // 缩放系数和 FP32 累加缓冲按完整向量预留，最终只写回 H 个元素。
        constexpr uint32_t lanes = FP32_LANES * Mc2Kernel::INT8_DIVIVE;
        quantInst_.axisH_ = (combineV2Info_->h + lanes - 1U) & ~(lanes - 1U);
    }
    if (weighted) {
        quantInst_.DeQuantProcess(quantRow, buffers.output, buffers.scratch, buffers.sum,
                                  buffers.scales.GetValue(topkId));
    } else {
        quantInst_.DeQuantProcessWithoutExpertScale(quantRow, buffers.output, buffers.scratch, buffers.sum);
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::AccumulateUnquantizedBatch(
    ReceiveBuffers& buffers, uint32_t offset, uint32_t topkId, uint32_t count, bool weighted)
{
    const uint32_t h = combineV2Info_->h;
    const bool fuseWeightedRows = std::is_same<ExpandXType, bfloat16_t>::value && weighted && h % FP32_LANES == 0U;
    auto batchUb = buffers.rows[offset];
    for (uint32_t row = 0; row < count; ++row) {
        if (fuseWeightedRows) {
            AccumulateWeightedRow((__ubuf__ ExpandXType*)batchUb[row * h].GetPhyAddr(),
                                  (__ubuf__ float*)buffers.sum.GetPhyAddr(), buffers.scales.GetValue(topkId + row), h);
            continue;
        }
        Cast(buffers.scratch, batchUb[row * h], RoundMode::CAST_NONE, h);
        if (weighted) {
            Muls(buffers.scratch, buffers.scratch, buffers.scales.GetValue(topkId + row), h);
        }
        Add(buffers.sum, buffers.sum, buffers.scratch, h);
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::ConsumeReadyRows(
    ReceiveBuffers& buffers, uint64_t first, uint32_t begin, uint32_t end)
{
    const bool weighted = begin < combineV2Info_->k && combineV2Info_->hasExpertScales;
    uint32_t batch = 0U;
    for (uint32_t id = begin; id < end; ++batch) {
        const uint32_t count = end - id < recvBatchRows_ ? end - id : recvBatchRows_;
        const uint32_t left = end - id - count;
        GM_ADDR address = GetWinDataAddr(localWinBaseAddr_) + (first + id) * combineV2Info_->urmaRowStride;
        const uint32_t slot = useRecvPipeline_ ? (batch & 1U) : 0U;
        ReceiveBatch(buffers.rows, address, count, batch, left);
        if constexpr (kQuantized) {
            AccumulateQuantizedRow(buffers, slot * combineV2Info_->urmaRowStride / sizeof(XType), id, weighted);
        } else {
            const uint32_t offset = slot * recvBatchRows_ * combineV2Info_->urmaRowStride / sizeof(ExpandXType);
            AccumulateUnquantizedBatch(buffers, offset, id, count, weighted);
        }
        if (!useRecvPipeline_ || left == 0U) {
            SyncFunc<HardEvent::V_MTE2>();
        } else if (left > recvBatchRows_) {
            // 仅当第 i+2 批还要复用第 i 批的输入槽时，才发送释放信号。
            SetFlag<HardEvent::V_MTE2>(recvInputFree_[slot]);
        }
        id += count;
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
template <bool HasOptionalInputs>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::ReduceToken(ReceiveBuffers& buffers,
                                                                                                uint64_t token)
{
    const uint32_t k = combineV2Info_->k;
    const uint32_t h = combineV2Info_->h;
    uint32_t cursor = 0;
    if constexpr (HasOptionalInputs) {
        if (!LoadTokenRouting(token)) {
            return;
        }
    }
    if (combineV2Info_->hasExpertScales && cursor < k) {
        SyncFunc<HardEvent::S_MTE2>();
        DataCopyPad(buffers.scales, expertScalesGM_[token * k],
                    DataCopyExtParams{1U, static_cast<uint32_t>(k * sizeof(float)), 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0});
        SyncFunc<HardEvent::MTE2_S>();
    }
    buffers.sum = sumFloatBuf_.Get<float>();
    while (cursor < slotsPerToken_) {
        if constexpr (HasOptionalInputs) {
            if (cursor < k && ProcessLocalSlot(token, cursor, buffers.sum)) {
                ++cursor;
                continue;
            }
        }
        // 分开处理路由专家和共享专家的结果，确保共享专家的权重始终为 1。
        const uint32_t limit =
            cursor >= k ? slotsPerToken_ : ((enableSpecialExpert_ || combineV2Info_->isExpertMask) ? cursor + 1U : k);
        ConsumeReadyRows(buffers, token * slotsPerToken_, cursor, limit);
        cursor = limit;
    }
    if constexpr (HasOptionalInputs) {
        if (combineV2Info_->hasSharedExpertX) {
            LoadFloatRow(sharedExpertXGM_, token, buffers.scratch);
            Add(buffers.sum, buffers.sum, buffers.scratch, h);
        }
    }
    // 量化输入使用独立缓冲区，只有最后的类型转换才会覆盖上一行输出。
    SyncFunc<HardEvent::MTE3_V>();
    Cast(buffers.output, buffers.sum, RoundMode::CAST_RINT, h);
    SyncFunc<HardEvent::V_MTE3>();
    DataCopyPad(expandOutGlobal_[token * h], buffers.output, DataCopyExtParams{1U, hExpandXTypeSize_, 0U, 0U, 0U});
    if constexpr (!kQuantized) {
        SyncFunc<HardEvent::MTE3_MTE2>();
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
template <bool RecordTime>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::WaitForStep(uint32_t step)
{
    // 本卡在发布 ENTER 前清零进度区，对端收到本轮 ENTER 后才能写入进度。
    // 因此，读到非零进度就表示对端已完成本轮对应段的写入。
    GM_ADDR addr = GetRowFlagAddr(localWinBaseAddr_, 2ULL * step * epWorldSize_);
    GlobalTensor<uint64_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(addr));
    global.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    auto flags = flagsBuf_.Get<uint64_t>();
    constexpr uint32_t words = kFlagBytes / sizeof(uint64_t);
    for (uint32_t first = 0U; first < epWorldSize_; first += kPollPeers) {
        const uint32_t left = epWorldSize_ - first;
        const uint32_t width = left < kPollPeers ? left : kPollPeers;
        uint64_t pending = (1ULL << width) - 1ULL;
        if (epRankId_ >= first && epRankId_ < first + width) {
            pending &= ~(1ULL << (epRankId_ - first));
        }
        while (pending != 0U) {
            DataCopy(flags, global[first * words], width * words);
            SyncFunc<HardEvent::MTE2_S>();
            const int64_t us = RecordTime ? (GetSystemCycle() - performanceTimeStart_) / A5_CYCLES_PER_US : 0;
            for (uint32_t i = 0U; i < width; ++i) {
                if ((pending & (1ULL << i)) != 0U && flags.GetValue(i * words) != 0UL) {
                    if constexpr (RecordTime) {
                        const uint32_t peer = PhysicalRank(first + i);
                        if (peer < combineV2Info_->epWorldSize) {
                            AscendC::AtomicMax(performanceInfo_ + peer, us);
                        }
                    }
                    pending &= ~(1ULL << i);
                }
            }
            SyncFunc<HardEvent::S_MTE2>();
        }
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
template <bool HasOptionalInputs>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::LocalWindowCopy()
{
    ReceiveBuffers buffers;
    buffers.output = expandXInBuf_.Get<XType>();
    buffers.scratch = rowTmpFloatBuf_.Get<float>();
    if constexpr (kQuantized) {
        buffers.rows = quantResultBuf_.Get<RowType>();
    } else {
        buffers.rows = expandXInBuf_.Get<RowType>();
    }
    if (combineV2Info_->hasExpertScales) {
        buffers.scales = expertScalesBuf_.Get<float>();
    }
    const uint32_t cores = combineV2Info_->aivNum - sendAivNum_;
    uint32_t progress = 0;
    for (uint32_t token = coreIdx_ - sendAivNum_; token < combineV2Info_->bs; token += cores) {
        const uint32_t step = ((token + 1U) * slotsPerToken_ - 1U) / (chunkSlots_ * chunksPerStep_);
        while (progress <= step) {
            WaitForStep(progress++);
        }
        Duplicate(sumFloatBuf_.Get<float>(), 0.0F, hFloatAlignSize_ / sizeof(float));
        ReduceToken<HasOptionalInputs>(buffers, token);
    }
    SyncFunc<HardEvent::MTE3_S>();
    // 本卡 BS 较小时，归并结束后，其他卡可能还未发布末段进度。
    // 复用标记区前先等齐末段进度，避免上一轮的写入覆盖下一轮的标记。
    if (coreIdx_ == sendAivNum_ && combineV2Info_->bs < maxBs_ && progress * chunksPerStep_ < chunks_) {
        WaitForStep((chunks_ - 1U) / chunksPerStep_);
    }
    if (useRecvPipeline_) {
        for (uint32_t slot = 0U; slot < PIPELINE_SLOTS; ++slot) {
            tpipe_->ReleaseEventID<HardEvent::MTE2_V>(recvInputReady_[slot]);
            tpipe_->ReleaseEventID<HardEvent::V_MTE2>(recvInputFree_[slot]);
        }
    }
}

template <typename ExpandXType, typename XType, uint8_t QuantMode>
__aicore__ inline void MoeDistributeCombineV2A5Urma<ExpandXType, XType, QuantMode>::Process()
{
    if (epRankId_ >= epWorldSize_) {
        return;
    }
    const bool serialSend = combineV2Info_->aivNum == 1U && epWorldSize_ > 1U;
    if (coreIdx_ < sendAivNum_ || serialSend) {
        SetCtrlSpr<kOverflowCtrlBit, kOverflowCtrlBit>(0);
        ProcessSend();
        PipeBarrier<PIPE_ALL>();
        if (coreIdx_ == 0U && performanceInfo_ != nullptr) {
            tpipe_->Reset();
            tpipe_->InitBuffer(flagsBuf_, PollBytes());
            WaitForStep<true>((chunks_ - 1U) / chunksPerStep_);
        }
        if (!serialSend) {
            return;
        }
        tpipe_->Reset();
    }
    AlltoAllCommBuffInit();
    if (enableSpecialExpert_ || combineV2Info_->isTokenMask || combineV2Info_->isExpertMask ||
        combineV2Info_->hasSharedExpertX) {
        LocalWindowCopy<true>();
    } else {
        LocalWindowCopy<false>();
    }
}

} // namespace MoeDistributeCombineV2A5UrmaImpl

#endif
#endif // MOE_DISTRIBUTE_COMBINE_V2_A5_URMA_H
