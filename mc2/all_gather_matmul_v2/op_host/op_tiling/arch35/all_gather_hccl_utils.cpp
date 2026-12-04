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
 * \file all_gather_hccl_utils.cpp
 * \brief HCCL limit adjustment utilities implementation
 */

#include "all_gather_hccl_utils.h"
#include "mc2_log.h"
#include "common/include/op_host/op_const_def_transformer.h"
#include "graph/utils/type_utils.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace optiling {

/*!
 * \brief 应用tileM切分结果，计算主块和尾块，更新cutRes
 *
 * \param [inout] cutRes    切分结果（将被更新）
 * \param [in] mValue       M维大小
 * \param [in] tileM        最终确定的tileM
 * \param [in] commSize     K维大小与数据类型大小（字节）
 * \param [in] opName       算子名称（用于日志）
 *
 * \details 算法步骤：
 *   1. 计算切分：numLongTile = floor(M / tileM)，tailM = M - numLongTile × tileM
 *   2. 边界处理：若 numLongTile == 0（M < tileM），调整为单块切分
 *   3. 验证单块 per-pair 256MB限制（防御性校验）
 *   4. 更新 cutRes 各字段：
 *      - longTileLen = tileM（主块长度）
 *      - numLongTile（主块数量）
 *      - shortTileLen = tailM（尾块长度）
 *      - numShortTile = (tailM > 0) ? 1 : 0
 *      - totalTileCnt = numLongTile + numShortTile
 *      - shortTileAtBack 保持原始值
 */
void ApplyTileSplit(CutResult& cutRes, uint64_t mValue, uint64_t tileM, const CommSizeInfo& commSize,
                    const std::string& opName)
{
    uint64_t numLongTile = mValue / tileM;
    uint64_t tailM = mValue - numLongTile * tileM;
    if (numLongTile == 0) {
        numLongTile = 1;
        tileM = mValue;
        tailM = 0;

        uint64_t newCommSize = tileM * commSize.kValue * commSize.dtypeSize;
        if (newCommSize > HCCL_MEM_LIMIT) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName.c_str(), "newCommSize", std::to_string(newCommSize).c_str(),
                                                  "The value of newCommSize must not exceed the HCCL limit");
            return;
        }
    }

    cutRes.longTileLen = tileM;
    cutRes.numLongTile = numLongTile;
    cutRes.shortTileLen = tailM;
    cutRes.numShortTile = (tailM > 0) ? 1 : 0;
    cutRes.totalTileCnt = numLongTile + cutRes.numShortTile;

    uint64_t newCommSize = tileM * commSize.kValue * commSize.dtypeSize;
    double newCommMB = static_cast<double>(newCommSize) / (1024.0 * 1024.0);
    OP_LOGD(opName.c_str(),
            "HCCL adjusted cut: tileM=%lu, numLongTile=%lu, tailM=%lu, "
            "totalTileCnt=%lu, shortTileAtBack=%d, perPairCommSize=%.2fMB",
            tileM, numLongTile, tailM, cutRes.totalTileCnt, cutRes.shortTileAtBack, newCommMB);
    if (tailM == 0) {
        OP_LOGD(opName.c_str(), "Perfect split: no tail block, all tiles aligned");
    }
}

/*!
 * \brief CCU per-pair 256MB限制调整主函数
 *
 * \param [inout] cutRes    公式化切分的原始结果（将被调整）
 * \param [in] mValue       M维大小
 * \param [in] commSize     K维大小与数据类型大小（字节）
 * \param [in] opName       算子名称（用于日志）
 *
 * \details 计算 per-pair 帽并按候选粒度量化 tileM(rankDim>=16 叠加首轮掩盖降档帽,
 *          见 CalcMaskingCapTileM)；M ≤ tileM 时保留模型配平切分；
 *          否则等长重切（轮次预算 ceil(M/tileM) ≤ 62，超限回退到 62 轮均分对齐块，
 *          向后兼容历史兜底行为；回退块仍超帽则置失败标记）。
 * \note 失败透传约定：无法给出满足约束的切分时置 cutRes.totalTileCnt = 0（合法切分恒 ≥ 1），
 *       DoSplitMTiling 据此拒绝本次 tiling。掩盖降档后预算回退在 16P 大 M 场景可达，
 *       为 62 轮合法切分兜底；预算回退块保证轮次 ≤ 62 且 per-pair ≤ 256MB，同为合法切分。
 */
void AdjustCutResultForCCU(CutResult& cutRes, uint64_t mValue, const CommSizeInfo& commSize, const std::string& opName)
{
    uint64_t maxTileM = CalcCcuMaxRoundRows(commSize.kValue * commSize.dtypeSize);
    if (maxTileM == 0) {
        // K×dtypeSize 为 0 或超过 1MB: 对齐后无有效块长, 无法给出满足约束的切分
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName.c_str(), "x1 row size", std::to_string(commSize.kValue * commSize.dtypeSize).c_str(),
            "single-row bytes must be in (0, 1MB] to yield a 256-row-aligned CCU tile under the 256MB "
            "per-pair limit");
        cutRes.totalTileCnt = 0; // 失败标记
        return;
    }

    uint64_t tileM = SelectCcuCandidateTileM(std::min(maxTileM, CalcMaskingCapTileM(commSize.rankDim)));
    if (mValue <= tileM) {
        // 单轮即可容纳 M, 保留模型配平切分
        return;
    }

    if ((mValue + tileM - 1) / tileM > HCCL_MAX_TOTAL_TILES) {
        // 候选块长无法满足 62 轮预算: 回退到 62 轮均分的 256 对齐块(合法切分,
        // 向后兼容历史 DetermineFinalTileMWithLimit 兜底行为, 牺牲粒度保任务预算)
        uint64_t budgetTileM = (mValue + HCCL_MAX_TOTAL_TILES - 1) / HCCL_MAX_TOTAL_TILES;
        budgetTileM = (budgetTileM + CCU_TILE_M_ALIGN_LEN - 1) / CCU_TILE_M_ALIGN_LEN * CCU_TILE_M_ALIGN_LEN;
        if (budgetTileM > maxTileM) {
            // 62 轮均分对齐块仍超 per-pair 帽: 无满足约束的切分
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                opName.c_str(), "HCCL tile size", std::to_string(budgetTileM).c_str(),
                "The value of HCCL tile size must satisfy the communication task limit");
            cutRes.totalTileCnt = 0; // 失败标记
            return;
        }
        OP_LOGI(opName.c_str(),
                "Candidate tileM %lu exceeds the communication task limit, "
                "fall back to budget tileM %lu (rounds <= %lu).",
                tileM, budgetTileM, HCCL_MAX_TOTAL_TILES);
        tileM = budgetTileM;
    }

    ApplyTileSplit(cutRes, mValue, tileM, commSize, opName);
}

/*!
 * \brief AICPU通信模式减少切分，降低通信固定开销
 *
 * \param [inout] cutRes         公式化切分的原始结果（将被调整）
 * \param [in] mValue            M维大小
 * \param [in] baseM             Matmul基本块M，用于tileM对齐
 * \param [in] opName            算子名称（用于日志）
 *
 * \details 整体流程：
 *   1. 判断当前tile数是否已满足AICPU_TARGET_TILE_CNT，若是则直接返回
 *   2. 计算目标tileM = ceil(M / AICPU_TARGET_TILE_CNT)，向上对齐到baseM
 *   3. 取max(对齐后tileM, 原始longTileLen)，确保不减少切分粒度
 *   4. 重新切分并更新cutRes
 *
 */
void AdjustCutResultForAICPU(CutResult& cutRes, uint64_t mValue, uint64_t baseM, const std::string& opName)
{
    uint64_t currentTileCnt = cutRes.numLongTile + cutRes.numShortTile;
    if (currentTileCnt <= AICPU_TARGET_TILE_CNT) {
        OP_LOGD(opName.c_str(), "AICPU: currentTileCnt=%lu <= target=%lu, no adjustment needed", currentTileCnt,
                AICPU_TARGET_TILE_CNT);
        return;
    }

    uint64_t idealTileM = (mValue + AICPU_TARGET_TILE_CNT - 1) / AICPU_TARGET_TILE_CNT;
    uint64_t alignedTileM = idealTileM;
    if (baseM > 0) {
        alignedTileM = ((idealTileM + baseM - 1) / baseM) * baseM;
    }

    uint64_t newTileM = std::max(alignedTileM, cutRes.longTileLen);
    uint64_t numLongTile = mValue / newTileM;
    uint64_t tailM = mValue - numLongTile * newTileM;
    if (numLongTile == 0) {
        numLongTile = 1;
        newTileM = mValue;
        tailM = 0;
    }

    cutRes.longTileLen = newTileM;
    cutRes.numLongTile = numLongTile;
    cutRes.shortTileLen = tailM;
    cutRes.numShortTile = (tailM > 0) ? 1 : 0;
    cutRes.totalTileCnt = numLongTile + cutRes.numShortTile;

    OP_LOGD(opName.c_str(),
            "AICPU adjusted: tileM=%lu, numLongTile=%lu, tailM=%lu, "
            "totalTileCnt=%lu (was %lu), shortTileAtBack=%d",
            newTileM, numLongTile, tailM, cutRes.totalTileCnt, currentTileCnt, cutRes.shortTileAtBack);
}

constexpr int64_t CMP_MAX_LEN = 7;
constexpr int GET_SIZE_BY_DATATYPE_THRESHOLD = 1000;
constexpr uint64_t SINGLE_BYTE_BIT_LENGTH = 8;
constexpr uint64_t FP4_ELEMENTS_PER_BYTE = 2; // fp4/hif4: 2 元素打包 1 字节(与 quant 侧 EVEN_ALIGN 同义)

ge::graphStatus CheckHCCLSize(const mc2tiling::TilingArgs& args, const char* commMode, const std::string& opName)
{
    if (std::strncmp(commMode, "ccu", CMP_MAX_LEN) != 0) {
        return ge::GRAPH_SUCCESS;
    }
    uint64_t sizeOfSingleM = 0;
    if (args.geAType == ge::DT_FLOAT4_E2M1 || args.geAType == Ops::Transformer::DT_HIFLOAT4) {
        // fp4/hif4 每行 k/2 字节(2 元素打包 1 字节), 与重切侧 GetTilingResult 的行宽口径逐字同源;
        // 目标版本 ge 枚举已注册 DT_HIFLOAT4=42, 分支不依赖 GetSizeByDataType 返回值, 保持口径同源与防御性
        sizeOfSingleM = args.kValue / FP4_ELEMENTS_PER_BYTE;
    } else {
        int64_t dtSize = ge::GetSizeByDataType(args.geAType);
        if (dtSize <= 0) {
            // dtype 尺寸取值失败: 显式报错, 避免负值回绕成巨值误判为体积超限
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                opName, "x1 dtype size", std::to_string(dtSize).c_str(),
                "data type size must be positive to compute the CCU per-round communication size");
            return ge::GRAPH_FAILED;
        }
        if (dtSize < GET_SIZE_BY_DATATYPE_THRESHOLD) { // 多字节类型: dtSize 即每元素字节数
            sizeOfSingleM = args.kValue * static_cast<uint64_t>(dtSize);
        } else {
            // 子字节类型返回值为1000+bit位数，先按bit累乘再向上取整换算为字节，避免整数除法截断为0
            uint64_t bitsPerElem =
                static_cast<uint64_t>(dtSize) - static_cast<uint64_t>(GET_SIZE_BY_DATATYPE_THRESHOLD);
            sizeOfSingleM = (args.kValue * bitsPerElem + SINGLE_BYTE_BIT_LENGTH - 1) / SINGLE_BYTE_BIT_LENGTH;
        }
    }
    OP_TILING_CHECK(sizeOfSingleM > mc2tiling::ALL_GATHER_HCCL_MEM_LIMIT,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName, "x1 size", std::to_string(sizeOfSingleM).c_str(),
                        "The value of x1 size must not exceed 256MB even after splitting into (1, k)"),
                    return ge::GRAPH_FAILED);

    // 预检按未量化 per-pair 帽拦截(不含候选量化/掩盖档位帽, 避免误拒大 M):
    // budgetRows <= 帽(256 对齐) ⟹ align256(budgetRows) <= 帽, 重切预算回退必成功, 轮次恒 <= 62
    uint64_t maxRoundRows = CalcCcuMaxRoundRows(sizeOfSingleM);
    uint64_t budgetRows = (args.mValue + HCCL_MAX_TOTAL_TILES - 1) / HCCL_MAX_TOTAL_TILES;
    OP_TILING_CHECK(budgetRows > maxRoundRows,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName, "x1 size", (std::to_string(budgetRows) + " rows").c_str(),
                        "The rows of x1 after splitting M into 62 parts must not exceed the CCU per-pair "
                        "256MB aligned tile limit"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
