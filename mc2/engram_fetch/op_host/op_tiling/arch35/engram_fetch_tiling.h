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
 * \file engram_fetch_tiling.h
 * \brief EngramFetch tiling
 */

#ifndef MC2_ENGRAM_FETCH_TILING_H
#define MC2_ENGRAM_FETCH_TILING_H

#include <string>
#include <cstdint>
#include <algorithm>
#include <vector>
#include "exe_graph/runtime/tiling_context.h"
#include "graph/utils/type_utils.h"
#include "mc2_log.h"
#include "../../../op_kernel/engram_fetch_tiling_data.h"
#include "../../../op_kernel/engram_fetch_tiling_key.h"
#include "../../../../engram_fetch_grad/op_kernel/engram_fetch_grad_tiling_data.h"

namespace Mc2Tiling {
class EngramFetchTiling {
public:
    explicit EngramFetchTiling(gert::TilingContext* context)
        : context_(context)
    {}
    ~EngramFetchTiling() = default;

    ge::graphStatus DoTiling();

private:
    void ParseEngramFetchAttrs(const gert::TilingContext* context, bool& isTraining, int64_t& hybridMode);
    ge::graphStatus ResolveEngramFetchRailAligned(const gert::TilingContext* context, bool isTraining,
                                                  bool& railAligned);

    // 输入 / 输出 / attr 下标
    static constexpr uint32_t IN_COMM_CONTEXT = 0U;
    static constexpr uint32_t IN_INDICES = 1U;
    static constexpr uint32_t IN_LOCAL_STORAGE_ADDR = 2U;
    static constexpr uint32_t IN_SF_TABLE = 3U;
    static constexpr uint32_t OUT_FETCHED = 0U;
    static constexpr uint32_t OUT_PERM = 1U;
    static constexpr uint32_t OUT_SEND_COUNTS = 2U;
    static constexpr uint32_t OUT_RECV_COUNTS = 3U;
    static constexpr uint32_t OUT_RECV_LOCAL_ENTRY = 4U;
    static constexpr uint32_t OUT_NUM_RECV = 5U;
    static constexpr uint32_t OUT_FETCHED_SF = 6U;

    static constexpr uint32_t ATTR_HIDDEN_SIZE = 0U;
    static constexpr uint32_t ATTR_NUM_ENTRIES_PER_RANK = 1U;
    static constexpr uint32_t ATTR_NUM_MAX_TOKENS_PER_RANK = 2U;
    static constexpr uint32_t ATTR_COMM_BUFFER_SIZE = 3U;
    static constexpr uint32_t ATTR_WITH_GRAD = 4U;
    static constexpr uint32_t ATTR_HYBRID_MODE = 5U;
    // 拓扑 attr（host 自动填入）
    static constexpr uint32_t ATTR_RANKS_PER_SUPERNODE = 6U; // 每超节点卡数
    static constexpr int64_t RAIL_MODE_ALIGNED = 1;

    static constexpr uint32_t DIM_ONE = 1U;
    static constexpr uint32_t DIM_TWO = 2U;
    static constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16U * 1024 * 1024;

    static constexpr uint32_t SEND_COUNTS_ALIGN_FACTOR = 8U; // send_counts_out 每项 32B，world = dim0 / 8
    static constexpr int64_t SIMT_DCACHE_SIZE = 64 * 1024LL; // SortLib SIMT dcache 预留
    // SortLib numTileData 下界：outValueQueue_ 按 numTileData 字节分配，至少 512
    static constexpr uint64_t SORT_MIN_TILE_ELEMS = 512U;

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

    static constexpr int64_t BUFFER_ALIGNMENT = 2 * 1024 * 1024;
    // 分轨模式要求的 vector 核数下限
    static constexpr uint32_t MIN_AIV_NUM = 4U;

    static inline const std::vector<ge::DataType> FETCH_DTYPE_LIST = {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT,
                                                                      ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};

    static constexpr int64_t DISPATCH_DEFAULT_RANKS_PER_SUPERNODE = 128;

    struct RailTopology {
        uint32_t ranksPerSupernode{0}; // 每超节点卡数
        uint32_t supernodeCnt{0};      // 超节点数 = world/ranksPerSupernode
        uint32_t railCnt{0};           // 轨道对端数 = 超节点数 - 1
        uint64_t winHead{0};           // WIN 头部字节数 = (W+1)×32
        uint64_t areas{0};             // 收件区数 W = 轨道格 + owner 格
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
        bool attrSensed{false};       // attr 是否有效
        int64_t ranksPerSupernode{0}; // 每超节点卡数
        int64_t railCtxElems{0};      // commContext.dim0
        int64_t railWorld{-1};        // send_counts.dim0 / 8，非法为 -1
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

    // 校验：world > ranksPerSupernode 时 commContext 必须是 rail 布局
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

    // SortLib 参数计算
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

    static bool IsEmptySfPlaceholder(const gert::CompileTimeTensorDesc* desc, const gert::StorageShape* shape)
    {
        if (desc == nullptr || shape == nullptr) {
            return true;
        }
        const auto& storageShape = shape->GetStorageShape();
        return storageShape.GetDimNum() == DIM_ONE && storageShape.GetDim(0) == 0;
    }

    struct RailTilingCtx {
        RailTopology topo;
        int64_t sfBytes{0};
        int64_t rowStrideReq{0};
        int64_t rowStrideResp{0};
        int64_t headBudget{0};
        int64_t perDestBytes{0};
        int64_t nFit{0};
        uint32_t rowBlockBytes{0};
        uint32_t statusBytes{0};
        uint32_t tempBytes{0};
        uint32_t indicesBytes{0};
        uint32_t flowBytes{0};
    };
    struct RailWorkspaceCtx {
        int64_t numTokens{0};
        int64_t world{0};
        uint32_t aivNum{1U};
        int64_t cap{0};
        int64_t slots{0};
        int64_t ringStride{0};
        int64_t ranksPerSupernode{0}; // 每超节点卡数
        int64_t supernodeCnt{0};      // 超节点数 = world / ranksPerSupernode
    };
    ge::graphStatus CheckTensorPtrNullptr(const gert::TilingContext* context);
    ge::graphStatus CheckTensorDataType(const gert::TilingContext* context);
    ge::graphStatus CheckCommContextDim(const gert::TilingContext* context);
    ge::graphStatus CheckIndicesDim(const gert::TilingContext* context, int64_t& numTokens);
    ge::graphStatus CheckFetchedDim(const gert::TilingContext* context, int64_t numTokens);
    ge::graphStatus CheckLocalStorageAddrDim(const gert::TilingContext* context);
    ge::graphStatus CheckTensorDim(const gert::TilingContext* context, int64_t& numTokens);
    ge::graphStatus CheckTensorFormat(const gert::TilingContext* context);
    ge::graphStatus TilingCheckEngramFetch(const gert::TilingContext* context, int64_t& numTokens);
    ge::graphStatus CheckAttrPtrNullptr(const gert::TilingContext* context);
    ge::graphStatus CheckAttrParams(const gert::TilingContext* context);
    ge::graphStatus CheckTrainingAttrs(const gert::TilingContext* context, int64_t numTokens);
    ge::graphStatus CheckPermOutDim(const gert::TilingContext* context, int64_t numTokens);
    ge::graphStatus CheckSendCountsOutDim(const gert::TilingContext* context);
    ge::graphStatus CheckRecvCountsOutDim(const gert::TilingContext* context);
    ge::graphStatus CheckRecvLocalEntryOutDim(const gert::TilingContext* context, int64_t& totalRecv);
    ge::graphStatus CheckNumRecvOutDim(const gert::TilingContext* context);
    ge::graphStatus CheckTrainingParams(const gert::TilingContext* context, int64_t numTokens);
    ge::graphStatus CheckAttrs(const gert::TilingContext* context);
    bool IsSfValueDtype(ge::DataType dtype);
    ge::graphStatus CheckFetchedSf(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
                                   const gert::StorageShape* shape, int64_t numTokens, int64_t& dim1);
    ge::graphStatus CheckTrainingSfTable(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
                                         const gert::StorageShape* shape);
    ge::graphStatus CheckInferenceSfTable(const char* nodeName, const gert::CompileTimeTensorDesc* desc,
                                          const gert::StorageShape* shape, int64_t fetchedSfDim1,
                                          ge::DataType fetchedSfDtype, int64_t numEntriesPerRank);
    ge::graphStatus CheckSfTensors(const gert::TilingContext* context, bool isTraining, int64_t numTokens,
                                   int64_t numEntriesPerRank);
    ge::graphStatus CheckEngramFetchTensorsAndAttrs(const gert::TilingContext* context, bool isTraining,
                                                    int64_t& numTokens);
    void PrintEngramFetchTilingData(const EngramFetchTilingData* tilingData, const char* nodeName);
    ge::graphStatus SetPlatformInfo(gert::TilingContext* context, EngramFetchTilingData& tilingData, bool isTraining);
    ge::graphStatus SetCommonTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                        int64_t numTokens);
    ge::graphStatus SetSfPacksTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData);
    ge::graphStatus CheckSfRowSize(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                   bool isTraining);
    ge::graphStatus SetUbSizeTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                        bool isTraining);
    ge::graphStatus SetTrainingTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData);
    ge::graphStatus SetSortLibTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData);
    ge::graphStatus SetTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                  int64_t numTokens, bool isTraining);
    void SetTilingKey(gert::TilingContext* context, bool isTraining, int64_t hybridMode);
    ge::graphStatus CalcTrainingStagingWorkSpace(const gert::TilingContext* context,
                                                 const EngramFetchTilingData& tilingData, int64_t& wsBeforeSort);
    ge::graphStatus CalcTrainingSortWorkSpace(const gert::TilingContext* context,
                                              const EngramFetchTilingData& tilingData, int64_t wsBeforeSort,
                                              int64_t& wsSortTotal);
    ge::graphStatus SetWorkSpace(gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                 bool isTraining);
    ge::graphStatus CheckRailCommDtype(const gert::TilingContext* context);
    ge::graphStatus CheckRailIndicesDtype(const gert::TilingContext* context);
    ge::graphStatus CheckRailLocalStorageDtype(const gert::TilingContext* context);
    ge::graphStatus CheckRailFetchedDtype(const gert::TilingContext* context);
    ge::graphStatus CheckRailInt32OutputDtype(const gert::TilingContext* context);
    ge::graphStatus CheckRailTensorDataType(const gert::TilingContext* context);
    ge::graphStatus CheckRailIndicesDim(const gert::TilingContext* context, int64_t& numTokens);
    ge::graphStatus CheckRailFetchedDim(const gert::TilingContext* context, int64_t numTokens, int64_t& hiddenDim);
    ge::graphStatus CheckRailPermOutDim(const gert::TilingContext* context, int64_t numTokens);
    ge::graphStatus CheckRailWorldFromSendCounts(const gert::TilingContext* context, uint32_t& worldSize,
                                                 int64_t& world);
    ge::graphStatus CheckRailRecvCountsDim(const gert::TilingContext* context, int64_t world);
    ge::graphStatus CheckRailNumRecvDim(const gert::TilingContext* context);
    ge::graphStatus CheckRailSfPairDim(const gert::TilingContext* context, int64_t numTokens, int64_t& numSfPacks);
    ge::graphStatus CheckRailTensorDim(const gert::TilingContext* context, int64_t& numTokens, uint32_t& worldSize,
                                       int64_t& totalRecv, int64_t& hiddenDim, int64_t& numSfPacks);
    ge::graphStatus CheckRailBasicAttrs(const gert::TilingContext* context);
    ge::graphStatus CheckRailRanksPerSupernode(const gert::TilingContext* context, int64_t& ranksPerSupernode);
    ge::graphStatus CheckRailWorldTopology(const gert::TilingContext* context, int64_t ranksPerSupernode,
                                           RailTopology& topoAttr);
    ge::graphStatus CheckRailAttrs(const gert::TilingContext* context, RailTopology& topoAttr);
    ge::graphStatus SetRailPlatformInfo(gert::TilingContext* context, EngramFetchTilingData& tilingData);
    void SetRailAlignedTilingKey(gert::TilingContext* context);
    ge::graphStatus SplitRailCoreCnt(EngramFetchTilingData& tilingData, const char* nodeName);
    ge::graphStatus EngramFetchRailAlignedTilingFunc(gert::TilingContext* context);
    ge::graphStatus SetRailBaseTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                          int64_t numTokens, uint32_t worldSize, int64_t totalRecv, int64_t hiddenDim,
                                          int64_t numSfPacks);
    ge::graphStatus SetRailSfTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                        int64_t numSfPacks, const RailTopology& topo);
    ge::graphStatus CalcRailRowStride(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                      int64_t numSfPacks, RailTilingCtx& ctx);
    ge::graphStatus CheckRailWinBudget(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                       RailTilingCtx& ctx);
    ge::graphStatus SetRailBatchRows(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                     const RailTilingCtx& ctx);
    void CalcRailUbSegments(const EngramFetchTilingData& tilingData, RailTilingCtx& ctx);
    ge::graphStatus CheckRailUbBudget(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                      const RailTilingCtx& ctx);
    ge::graphStatus SetRailTilingData(const gert::TilingContext* context, EngramFetchTilingData& tilingData,
                                      const RailTopology& topoArg, int64_t numTokens, uint32_t worldSize,
                                      int64_t totalRecv, int64_t hiddenDim, int64_t numSfPacks);
    void SetRailRelayRingMult(EngramFetchTilingData& tilingData, const RailTilingCtx& ctx);
    ge::graphStatus PrepareRailWorkspace(const gert::TilingContext* context, const EngramFetchTilingData& tilingData,
                                         RailWorkspaceCtx& ws);
    int64_t CalcRailWorkspaceSegs(const EngramFetchTilingData& tilingData, const RailWorkspaceCtx& ws);
    int64_t CalcRailSortWorkspace(const EngramFetchTilingData& tilingData, int64_t numTokens);
    ge::graphStatus SetRailWorkSpace(gert::TilingContext* context, const EngramFetchTilingData& tilingData);

    gert::TilingContext* context_{nullptr};
};
} // namespace Mc2Tiling
#endif // MC2_ENGRAM_FETCH_TILING_H
