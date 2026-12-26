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
 * \file engram_fetch_grad_tiling.h
 * \brief EngramFetchGrad tiling
 */

#ifndef MC2_ENGRAM_FETCH_GRAD_TILING_H
#define MC2_ENGRAM_FETCH_GRAD_TILING_H

#include <string>
#include <cstdint>
#include <algorithm>
#include <vector>
#include "exe_graph/runtime/tiling_context.h"
#include "graph/utils/type_utils.h"
#include "mc2_log.h"
#include "../../../op_kernel/engram_fetch_grad_tiling_data.h"
#include "../../../op_kernel/engram_fetch_grad_tiling_key.h"

namespace Mc2Tiling {
class EngramFetchGradTiling {
public:
    explicit EngramFetchGradTiling(gert::TilingContext* context)
        : context_(context)
    {}
    ~EngramFetchGradTiling() = default;

    ge::graphStatus DoTiling();

private:
    static constexpr uint32_t IN_COMM_CONTEXT = 0U;
    static constexpr uint32_t IN_GRAD_FETCHED = 1U;
    static constexpr uint32_t IN_PERM = 2U;
    static constexpr uint32_t IN_SEND_COUNTS = 3U;
    static constexpr uint32_t IN_RECV_COUNTS = 4U;
    static constexpr uint32_t IN_RECV_LOCAL_ENTRY = 5U;
    static constexpr uint32_t IN_NUM_RECV = 6U;
    static constexpr uint32_t OUT_GRAD_UNIQUE = 0U;
    static constexpr uint32_t OUT_UNIQUE_LOCAL_ENTRY = 1U;
    static constexpr uint32_t OUT_NUM_UNIQUE = 2U;

    static constexpr uint32_t ATTR_NUM_ENTRIES_PER_RANK = 0U;
    static constexpr uint32_t ATTR_COMM_BUFFER_SIZE = 1U;
    static constexpr uint32_t ATTR_RANKS_PER_SUPERNODE = 2U;

    static constexpr uint32_t DIM_ONE = 1U;
    static constexpr uint32_t DIM_TWO = 2U;
    static constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16U * 1024 * 1024;
    static constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024LL;
    static constexpr uint32_t gradSubBatchCap = 64U;
    static constexpr uint64_t SORT_MIN_TILE_ELEMS = 64U;
    static constexpr uint32_t TILES_PER_SORT_CORE = 2U;
    static constexpr uint32_t RAIL_SORT_CORE_DIVISOR = 2U;
    static constexpr uint32_t SORT_CORE_DIVISOR = 4U;
    static constexpr uint32_t SORT_CORE_DIVISOR_MULTI_STAGE = 2U; // 分阶段落地：sort 核占比 1/2

    static constexpr int64_t BUFFER_ALIGNMENT = 2 * 1024 * 1024;
    static constexpr uint32_t MIN_AIV_NUM = 4U;
    static constexpr uint32_t DOUBLE_BUFFER_NUM = 2U;
    static constexpr uint32_t HALF_DTYPE_BYTES = 2U;
    static constexpr uint32_t DUAL_SEG_NUM = 2U;
    static constexpr uint32_t SCHEDULE_MODE_BATCH = 1U;
    static constexpr uint32_t A2A_COPY_BUFFER_NUM = 2U;
    static constexpr uint32_t SORT_CALIB_ENTRY_BATCH_NUM = 2U;

    static constexpr uint32_t SEND_COUNTS_ALIGN_FACTOR = 8U;
    static constexpr int64_t DISPATCH_DEFAULT_RANKS_PER_SUPERNODE = 128;

    static inline const std::vector<ge::DataType> GRAD_DTYPE_LIST = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT};

    static int64_t CeilDiv(int64_t x, int64_t y)
    {
        return (x + y - 1) / y;
    }

    static int64_t AlignTo(int64_t x, int64_t y)
    {
        return CeilDiv(x, y) * y;
    }

    static bool IsContains(const std::vector<ge::DataType>& list, ge::DataType value)
    {
        return std::find(list.begin(), list.end(), value) != list.end();
    }

    struct RailTopology {
        uint32_t ranksPerSupernode{0};
        uint32_t supernodeCnt{0};
        uint32_t railCnt{0};
        uint64_t winHead{0};
        uint64_t areas{0};
    };

    static RailTopology DeriveRailTopology(uint32_t ranksPerSupernode, uint32_t world)
    {
        RailTopology topo;
        topo.ranksPerSupernode = ranksPerSupernode;
        topo.supernodeCnt = (ranksPerSupernode > 0U) ? world / ranksPerSupernode : 0U;
        topo.railCnt = (topo.supernodeCnt > 0U) ? topo.supernodeCnt - 1U : 0U;
        topo.areas = static_cast<uint64_t>(topo.supernodeCnt) + ranksPerSupernode;
        topo.winHead = (topo.areas + Mc2Kernel::EPOCH_SLOT_TAIL) * static_cast<uint64_t>(Mc2Kernel::STATE_OFFSET);
        return topo;
    }

    // 分轨分发判断的输入
    struct RailDispatchInfo {
        bool attrSensed{false};
        int64_t ranksPerSupernode{0};
        int64_t railCtxElems{0};
        int64_t railWorld{-1};
    };

    // 判断是否走分轨模板
    static ge::graphStatus DeriveRailDispatchInfo(const gert::TilingContext* context, const char* nodeName,
                                                  uint32_t commContextIdx, uint32_t sendCountsIdx,
                                                  bool sendCountsIsOutput, const char* sendCountsName,
                                                  uint32_t ranksPerSupernodeAttrIdx, RailDispatchInfo& info)
    {
        auto railAttrs = context->GetAttrs();
        OP_TILING_CHECK(railAttrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);
        // attr 无效时 ranksPerSupernode 取 128
        auto ranksPerSupernodePtr = railAttrs->GetAttrPointer<int64_t>(ranksPerSupernodeAttrIdx);
        info.attrSensed = ranksPerSupernodePtr != nullptr && *ranksPerSupernodePtr > 0 &&
                          *ranksPerSupernodePtr <= static_cast<int64_t>(Mc2Kernel::MAX_QP_SIZE);
        info.ranksPerSupernode = info.attrSensed ? *ranksPerSupernodePtr : DISPATCH_DEFAULT_RANKS_PER_SUPERNODE;
        const gert::StorageShape* railCtxShape = context->GetInputShape(commContextIdx);
        OP_TILING_CHECK(railCtxShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "commContext"),
                        return ge::GRAPH_FAILED);
        info.railCtxElems = railCtxShape->GetStorageShape().GetDim(0);
        const gert::StorageShape* railSendShape =
            sendCountsIsOutput ? context->GetOutputShape(sendCountsIdx) : context->GetInputShape(sendCountsIdx);
        OP_TILING_CHECK(railSendShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, sendCountsName),
                        return ge::GRAPH_FAILED);
        int64_t railSendDim0 = railSendShape->GetStorageShape().GetDim(0);
        info.railWorld = (railSendDim0 > 0 && railSendDim0 % SEND_COUNTS_ALIGN_FACTOR == 0) ?
                             railSendDim0 / SEND_COUNTS_ALIGN_FACTOR :
                             -1;
        return ge::GRAPH_SUCCESS;
    }

    static bool IsRailAlignedDispatch(const RailDispatchInfo& info)
    {
        return info.railWorld > info.ranksPerSupernode && info.railCtxElems == Mc2Kernel::CTX_RAIL_ELEMS;
    }

    // 校验：world > ranksPerSupernode 时 commContext 必须是 rail 布局（长度 ≠ CTX_RAIL_ELEMS）
    static ge::graphStatus CheckRailCtxMismatch(const RailDispatchInfo& info, const char* nodeName)
    {
        OP_TILING_CHECK(info.railWorld > info.ranksPerSupernode && info.railCtxElems != Mc2Kernel::CTX_RAIL_ELEMS &&
                            info.railCtxElems != 0 &&
                            (info.attrSensed || info.railCtxElems != Mc2Kernel::CTX_LEGACY_ELEMS),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            nodeName, "comm_context", std::to_string(info.railCtxElems).c_str(),
                            (std::string("world=") + std::to_string(info.railWorld) +
                             " (>ranks_per_supernode=" + std::to_string(info.ranksPerSupernode) +
                             ") requires flat rail ctx " + std::to_string(Mc2Kernel::CTX_RAIL_ELEMS) +
                             " int32; rebuild ElasticBuffer under rail-aligned link setup (allow_hybrid_mode=True)")
                                .c_str()),
                        return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    static uint64_t SortLibMinBudget(uint64_t minTileElems)
    {
        return Mc2Kernel::SORT_LIB_FIXED_BYTES + minTileElems * Mc2Kernel::SORT_BYTES_PER_ELEM;
    }

    static void CalcSortLibTileParams(uint64_t budget, int64_t totalElems, int64_t numTileTarget, uint32_t minTileElems,
                                      uint32_t& sortNumTileData, uint32_t& sortTileCount, uint32_t& sortTmpUbSize)
    {
        uint32_t numTile = static_cast<uint32_t>(numTileTarget);
        uint32_t ubCap =
            static_cast<uint32_t>((budget - Mc2Kernel::SORT_LIB_FIXED_BYTES) / Mc2Kernel::SORT_BYTES_PER_ELEM);
        if (numTile < minTileElems) {
            numTile = minTileElems;
        }
        if (numTile > ubCap) {
            numTile = ubCap;
        }
        sortNumTileData = numTile;
        sortTileCount =
            static_cast<uint32_t>((totalElems + static_cast<int64_t>(numTile) - 1) / static_cast<int64_t>(numTile));
        uint32_t roundTile = (numTile + Mc2Kernel::SORT_TMP_GROUP_TILES - 1U) / Mc2Kernel::SORT_TMP_GROUP_TILES *
                             Mc2Kernel::SORT_TMP_GROUP_TILES;
        sortTmpUbSize =
            static_cast<uint32_t>(Mc2Kernel::SORT_TMP_HEAD_BYTES + Mc2Kernel::SORT_TMP_BYTES_PER_GROUP * roundTile +
                                  Mc2Kernel::SORT_TMP_TAIL_BYTES);
    }

    static int64_t CalcRadixSortSegsBytes(uint32_t sortTileCount, uint32_t sortNumTileData, int64_t count)
    {
        constexpr int64_t kRadixRounds = Mc2Kernel::SORT_RADIX_ROUNDS;
        constexpr int64_t kRadixBinNum = Mc2Kernel::SORT_RADIX_BIN_NUM;
        constexpr int64_t kRadixCountBytes = Mc2Kernel::SORT_RADIX_COUNT_BYTES;
        constexpr int64_t kRadixHistArrayNum = Mc2Kernel::SORT_RADIX_HIST_ARRAY_NUM;
        constexpr int64_t kRadixHistElemBytes = Mc2Kernel::SORT_RADIX_HIST_ELEM_BYTES;
        int64_t slSeg0 = AlignTo(kRadixBinNum * kRadixRounds * kRadixCountBytes, Mc2Kernel::UB_ALIGN);
        int64_t slSeg1 = AlignTo(static_cast<int64_t>(sortTileCount) * kRadixBinNum * kRadixRounds * kRadixCountBytes,
                                 Mc2Kernel::UB_ALIGN);
        int64_t slSeg2 = AlignTo(count * kRadixCountBytes, Mc2Kernel::UB_ALIGN);
        int64_t slSeg3 =
            kRadixHistArrayNum *
            AlignTo(static_cast<int64_t>(sortTileCount) * kRadixBinNum * kRadixHistElemBytes, Mc2Kernel::UB_ALIGN);
        int64_t slSeg4 = AlignTo(static_cast<int64_t>(sortTileCount) * sortNumTileData, Mc2Kernel::UB_ALIGN);
        int64_t slSeg5 = AlignTo(count * kRadixCountBytes, Mc2Kernel::UB_ALIGN);
        return slSeg0 + slSeg1 + slSeg2 + slSeg3 + slSeg4 + slSeg5;
    }

    static void CalcRailStatusTempBytes(uint32_t aivNum, uint32_t& statusBytes, uint32_t& tempBytes)
    {
        statusBytes =
            static_cast<uint32_t>(AlignTo(Mc2Kernel::RAIL_STATUS_SLOT_NUM * Mc2Kernel::STATE_OFFSET +
                                              static_cast<int64_t>(aivNum) * Mc2Kernel::RAIL_STATUS_PER_CORE_BYTES,
                                          Mc2Kernel::UB_ALIGN));
        uint32_t coreArrayBytes =
            static_cast<uint32_t>(AlignTo(AlignTo(static_cast<int64_t>(aivNum) * sizeof(int32_t), Mc2Kernel::UB_ALIGN) +
                                              static_cast<int64_t>(aivNum) * sizeof(int32_t),
                                          Mc2Kernel::UB_ALIGN));
        tempBytes = statusBytes;
        if (tempBytes < Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t)) {
            tempBytes = Mc2Kernel::ENTRY_BATCH_CAP * sizeof(int32_t);
        }
        if (tempBytes < coreArrayBytes) {
            tempBytes = coreArrayBytes;
        }
    }

    // unique 池预算（整行/分块模式共用）
    struct UniquePoolLayout {
        uint32_t maxByPong;
        uint32_t accumNeed;
        uint64_t availableForPool;
        uint32_t uniqueEntryBytes;
        uint32_t fp32RowStride;
        bool needCast;
        bool fullRowFits;
    };

    // 写者槽数 W = owner 槽数 + 轨道槽数（与 kernel RailTopo::writerSlots 相同）

    struct RailWorkSpaceSegs {
        int64_t gradSorted{0};
        int64_t ownerSorted{0};
        int64_t bucketSeg{0};
        int64_t relay{0};
        int64_t relayCtl{0};
        int64_t collectEntry{0};
        int64_t collectRows{0};
        int64_t counterScratch{0};
        int64_t recvPrefix{0};
        int64_t sendPrefix{0};
        int64_t flagScratch{0};
        int64_t segCount{0};
        int64_t coreStart{0};
        int64_t poolCtl{0};
        int64_t sortTotal{0};
    };
    ge::graphStatus CheckTensorPtrNullptr(const gert::TilingContext* context);
    ge::graphStatus CheckCommContextDtype(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckGradFetchedDtype(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckCountsDtype(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckEntryDtype(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckGradUniqueDtype(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckUniqueOutputsDtype(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckTensorDataType(const gert::TilingContext* context);
    ge::graphStatus CheckCommContextShape(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckGradShape(const gert::TilingContext* context, const char* nodeName, int64_t& numTokens,
                                   int64_t& hiddenDim);
    ge::graphStatus CheckPermShape(const gert::TilingContext* context, const char* nodeName, int64_t numTokens);
    ge::graphStatus CheckSendCountsShape(const gert::TilingContext* context, const char* nodeName, uint32_t& rankSize);
    ge::graphStatus CheckRecvCountsShape(const gert::TilingContext* context, const char* nodeName, uint32_t rankSize);
    ge::graphStatus CheckRecvLocalEntryShape(const gert::TilingContext* context, const char* nodeName,
                                             int64_t& totalRecv);
    ge::graphStatus CheckNumRecvShape(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckGradUniqueOutShape(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckOutputEntryShapes(const gert::TilingContext* context, const char* nodeName);
    // grad_unique_out / unique_local_entry_out 的 dim0 均须覆盖 unique 行数上界 min(totalRecv, numEntriesPerRank)
    ge::graphStatus CheckOutputCapacity(const gert::TilingContext* context, const char* nodeName, int64_t totalRecv,
                                        int32_t numEntriesPerRank);
    ge::graphStatus CheckTensorDim(const gert::TilingContext* context, int64_t& numTokens, uint32_t& rankSize,
                                   int64_t& totalRecv, int64_t& hiddenDim);
    ge::graphStatus CheckMainInputsFormat(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckAuxInputsFormat(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckOutputsFormat(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckTensorFormat(const gert::TilingContext* context);
    ge::graphStatus TilingCheckEngramFetchGrad(const gert::TilingContext* context, int64_t& numTokens,
                                               uint32_t& rankSize, int64_t& totalRecv, int64_t& hiddenDim);
    ge::graphStatus CheckAttrs(const gert::TilingContext* context);
    void PrintEngramFetchGradTilingData(const EngramFetchGradTilingData* tilingData, const char* nodeName);
    ge::graphStatus SetPlatformInfo(gert::TilingContext* context, EngramFetchGradTilingData& tilingData,
                                    uint32_t minAivNum);
    ge::graphStatus CalcHiddenBytesLayout(const gert::TilingContext* context, const char* nodeName,
                                          EngramFetchGradTilingData& tilingData, int64_t& bytesPerElem);
    void CalcUbPermanentLayout(uint32_t rankSize, const EngramFetchGradTilingData& tilingData, uint32_t& statusBytes,
                               uint32_t& tempBytes, uint32_t& indicesBytes, uint64_t& permanentUb);
    UniquePoolLayout CalcUniquePoolLayout(const EngramFetchGradTilingData& tilingData, uint64_t permanentUb);
    void ReportPlatformTilingFailure(const char* nodeName, const std::string& reason);
    ge::graphStatus SolveChunkElems(const char* nodeName, int64_t bytesPerElem, int64_t hiddenDim,
                                    uint64_t availableForPool, uint32_t& chunkElems, uint32_t& gradSubBatch);
    ge::graphStatus CalcGradSubBatch(const char* nodeName, int64_t bytesPerElem, const UniquePoolLayout& pool,
                                     EngramFetchGradTilingData& tilingData);
    ge::graphStatus CalcSortLibTiling(const char* nodeName, int64_t totalRecv, uint64_t sortTileCalibReserve,
                                      uint32_t sortCoreDivisor, EngramFetchGradTilingData& tilingData);
    ge::graphStatus SetTilingData(const gert::TilingContext* context, EngramFetchGradTilingData& tilingData,
                                  int64_t numTokens, uint32_t rankSize, int64_t totalRecv, int64_t hiddenDim);
    void SetTilingKey(gert::TilingContext* context);
    ge::graphStatus CheckWorkSpaceOverflow(const char* nodeName, int64_t numTokens, int64_t hiddenBytes,
                                           int64_t totalRecv, int64_t hiddenDim);
    int64_t CalcSortWorkspaceBytes(const EngramFetchGradTilingData& tilingData, int64_t count);
    ge::graphStatus CalcSortWorkspaceTotal(const char* nodeName, const EngramFetchGradTilingData& tilingData,
                                           int64_t totalRecv, int64_t& sortTotal);
    ge::graphStatus SetWorkSpace(gert::TilingContext* context, const EngramFetchGradTilingData& tilingData);
    ge::graphStatus CheckRailInt32NdInput(const gert::TilingContext* context, const char* nodeName, uint32_t idx,
                                          const char* name);
    ge::graphStatus CheckRailInt32Inputs(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckRailGradDesc(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckRailGradUniqueDesc(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckRailInt32Outputs(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckRailTensorDataType(const gert::TilingContext* context);
    ge::graphStatus CheckRailCommContextShape(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckRailPermShape(const gert::TilingContext* context, const char* nodeName, int64_t numTokens);
    ge::graphStatus CheckRailSendCountsShape(const gert::TilingContext* context, const char* nodeName, int64_t& world,
                                             uint32_t& worldSize);
    ge::graphStatus CheckRailRecvCountsShape(const gert::TilingContext* context, const char* nodeName, int64_t world);
    ge::graphStatus CheckRailRecvLocalEntryShape(const gert::TilingContext* context, const char* nodeName,
                                                 int64_t& totalRecv);
    ge::graphStatus CheckRailNumRecvShape(const gert::TilingContext* context, const char* nodeName);
    ge::graphStatus CheckRailGradUniqueShape(const gert::TilingContext* context, const char* nodeName,
                                             int64_t& gradUniqueRows);
    ge::graphStatus CheckRailOutputShapes(const gert::TilingContext* context, const char* nodeName,
                                          int64_t& uniqueLocalEntryRows);
    ge::graphStatus CheckRailTensorDim(const gert::TilingContext* context, int64_t& numTokens, uint32_t& worldSize,
                                       int64_t& totalRecv, int64_t& hiddenDim, int64_t& gradUniqueRows,
                                       int64_t& uniqueLocalEntryRows);
    ge::graphStatus CheckRailEntryAttrs(const gert::RuntimeAttrs* attrs, const char* nodeName);
    ge::graphStatus GetRailRanksPerSupernode(const gert::RuntimeAttrs* attrs, const char* nodeName,
                                             int64_t& ranksPerSupernode);
    ge::graphStatus CalcRailTopoAttr(const gert::TilingContext* context, const char* nodeName,
                                     int64_t ranksPerSupernode, RailTopology& topoAttr);
    ge::graphStatus CheckRailAttrs(const gert::TilingContext* context, RailTopology& topoAttr);
    ge::graphStatus EngramFetchGradRailAlignedTilingFunc(gert::TilingContext* context);
    ge::graphStatus SetRailBaseLayout(const gert::TilingContext* context, const char* nodeName,
                                      EngramFetchGradTilingData& tilingData, uint32_t worldSize, int64_t& bytesPerElem);
    ge::graphStatus CalcRailWinRows(const char* nodeName, const RailTopology& topo,
                                    EngramFetchGradTilingData& tilingData, uint32_t& rowStride, uint32_t& batchRows);
    ge::graphStatus CheckRailCollectCap(const char* nodeName, const EngramFetchGradTilingData& tilingData,
                                        int64_t totalRecv, int64_t gradUniqueRows, int64_t uniqueLocalEntryRows,
                                        int64_t& cap);
    ge::graphStatus CalcRailCorePartition(const char* nodeName, EngramFetchGradTilingData& tilingData);
    ge::graphStatus CalcRailPermanentUb(const char* nodeName, const EngramFetchGradTilingData& tilingData,
                                        uint32_t rowStride, uint32_t batchRows, uint32_t& statusBytes,
                                        uint64_t& permanentUb);
    ge::graphStatus SetRailTilingData(const gert::TilingContext* context, EngramFetchGradTilingData& tilingData,
                                      const RailTopology& topoArg, int64_t numTokens, uint32_t worldSize,
                                      int64_t totalRecv, int64_t hiddenDim, int64_t gradUniqueRows,
                                      int64_t uniqueLocalEntryRows);
    int64_t RailWriterSlots(const EngramFetchGradTilingData& tilingData);
    ge::graphStatus CalcRailRowStride(const char* nodeName, int64_t hiddenBytes, uint32_t& rowStride);
    ge::graphStatus CheckRailWorkSpaceOverflow(const char* nodeName, int64_t numTokens, int64_t hiddenBytes,
                                               int64_t cap, int64_t hiddenDim);
    void CalcRailTransferSegs(const EngramFetchGradTilingData& tilingData, const RailTopology& topo, uint32_t rowStride,
                              RailWorkSpaceSegs& segs);
    ge::graphStatus CalcRailSortSegs(const char* nodeName, const EngramFetchGradTilingData& tilingData, int64_t cap,
                                     RailWorkSpaceSegs& segs);
    ge::graphStatus SetRailWorkSpace(gert::TilingContext* context, const EngramFetchGradTilingData& tilingData);

    gert::TilingContext* context_{nullptr};
};
} // namespace Mc2Tiling
#endif // MC2_ENGRAM_FETCH_GRAD_TILING_H
