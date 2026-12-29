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
 * \file moe_finalize_routing_v2_hif4_h_full_load.h
 * \brief
 */

#ifndef __MOE_FINALIZE_ROUTING_V2_HIF4_H_FULL_LOAD_H__
#define __MOE_FINALIZE_ROUTING_V2_HIF4_H_FULL_LOAD_H__
#include "moe_finalize_routing_v2_base.h"

namespace MoeFinalizeRoutingV2Regbase {
using namespace AscendC;
using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;

template <int32_t DROP_PAD_MODE>
class MoeFinalizeRoutingV2Hif4HFullLoad {
public:
    __aicore__ MoeFinalizeRoutingV2Hif4HFullLoad(TPipe* pipe, const MoeFinalizeRoutingV2RegbaseTilingData* data)
        : pipe_(pipe),
          data_(data)
    {
        coreIdx_ = GetBlockIdx();
        coreNum_ = GetBlockNum();
        isTailCore_ = (coreIdx_ == coreNum_ - 1);
    }

    __aicore__ void Init(GM_ADDR expandedX, GM_ADDR expandedRowIdx, GM_ADDR x1, GM_ADDR x2, GM_ADDR bias,
                         GM_ADDR expandedXScale, GM_ADDR routingWeights, GM_ADDR expertIdx, GM_ADDR y,
                         GM_ADDR workspace)
    {
        hasX1_ = x1 != nullptr;
        hasX2_ = x2 != nullptr;
        hasBiasAndExpertIdx_ = (bias != nullptr) && (expertIdx != nullptr);
        hasRoutingWeights_ = routingWeights != nullptr;
        columnMajor_ = DROP_PAD_MODE == DROPLESS_COLUMN || DROP_PAD_MODE == DROP_PAD_COLUMN;
        expandedXGm_.SetGlobalBuffer((__gm__ uint8_t*)expandedX);
        x1Gm_.SetGlobalBuffer((__gm__ bfloat16_t*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ bfloat16_t*)x2);
        biasGm_.SetGlobalBuffer((__gm__ bfloat16_t*)bias);
        // 反量化scale与expandedX按物理行对齐，Float32载体按uint32_t位模式提取Ea、Eb、Ec
        scalesGm_.SetGlobalBuffer((__gm__ uint32_t*)expandedXScale);
        yGm_.SetGlobalBuffer((__gm__ bfloat16_t*)y);

        // 计算各TQue单元宽度，前提条件h是64的倍数，因此h、h/2天然对齐32B，只有scalesRow不满足天然对齐
        // InnerLoop每次搬运
        scalesRowElemNum = static_cast<uint32_t>(data_->h / HIF4_BLOCK_SIZE);
        scalesRowLenAligned = CeilAlign(scalesRowElemNum * SIZEOF_B32, UBBLOCKSIZE);
        scalesRowElemNumAligned = scalesRowLenAligned / SIZEOF_B32;
        auto scalesLen = static_cast<uint32_t>(data_->kFactor) * scalesRowLenAligned;
        auto expandedXLen = static_cast<uint32_t>(data_->kFactor * data_->h / NUM_FP4_IN_BYTE);
        auto biasLen = static_cast<uint32_t>(data_->kFactor * data_->h * sizeof(bfloat16_t));
        // // OuterLoop每次搬运
        auto rowsLen = static_cast<uint32_t>(data_->rowFactor * data_->h * sizeof(bfloat16_t));

        // // 初始化Que
        pipe_->InitBuffer(expandedXQue_, DOUBLE_BUFFER, expandedXLen);
        pipe_->InitBuffer(scalesQue_, DOUBLE_BUFFER, scalesLen);
        if (hasX1_) {
            pipe_->InitBuffer(x1Que_, DOUBLE_BUFFER, rowsLen);
        }
        if (hasX2_) {
            pipe_->InitBuffer(x2Que_, DOUBLE_BUFFER, rowsLen);
        }
        if (hasBiasAndExpertIdx_) {
            pipe_->InitBuffer(biasQue_, DOUBLE_BUFFER, biasLen);
        }
        pipe_->InitBuffer(yQue_, DOUBLE_BUFFER, rowsLen);
        if (hasRoutingWeights_) {
            // 按有效路由压缩后的BF16路由权重
            pipe_->InitBuffer(routeWeightsBuf_,
                              static_cast<uint32_t>(
                                  CeilAlign(static_cast<uint32_t>(data_->kFactor * sizeof(uint16_t)), UBBLOCKSIZE)));
        }
        // 路由元信息（物理行号、专家号、路由权重）按窗口批量搬入UB，循环中不再逐条路由读取GM
        routeMeta_.Init(pipe_, hasBiasAndExpertIdx_, hasRoutingWeights_, expandedRowIdx, expertIdx, routingWeights);
    }

    __aicore__ void Process()
    {
        // ub大循环取tiling算的rowLoop
        int64_t rowOuterLoop = isTailCore_ ? data_->rowLoopOfTailBlock : data_->rowLoopOfFormerBlock;
        int64_t tailRowFactor = isTailCore_ ? data_->tailRowFactorOfTailBlock : data_->tailRowFactorOfFormerBlock;

        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; ++rowOuterIdx) {
            // 内部小循环取tiling算的ubFactor，即一次ub大循环能处理几行tokens（这里是以输出的y的行为基准）
            int64_t rowInnerLoop = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : data_->rowFactor;
            int64_t elemOffset = (coreIdx_ * data_->rowOfFormerBlock + rowOuterIdx * data_->rowFactor) *
                                 data_->h;             // 大循环处理的行的起始位置
            int64_t elemLen = rowInnerLoop * data_->h; // 一次大循环处理的元素个数（行数*每行长度h）

            // ub大循环负责拷入x1、x2
            if (hasX1_) {
                LocalTensor<bfloat16_t> x1Local = x1Que_.AllocTensor<bfloat16_t>();
                CopyIn<bfloat16_t>(x1Gm_[elemOffset], x1Local, 1, elemLen);
                x1Que_.EnQue(x1Local);
            }
            if (hasX2_) {
                LocalTensor<bfloat16_t> x2Local = x2Que_.AllocTensor<bfloat16_t>();
                CopyIn<bfloat16_t>(x2Gm_[elemOffset], x2Local, 1, elemLen);
                x2Que_.EnQue(x2Local);
            }
            // ub大循环负责构造y=0或y=x1或y=x1+x2
            ProcessX1AndX2BF16(static_cast<uint32_t>(elemLen));
            // 内循环用rowInnerLoop*k行expandedX、scales、bias来计算rowInnerLoop行的y
            InnerLoopProcessInput(rowOuterIdx, rowInnerLoop);
            // 拷出y
            LocalTensor<bfloat16_t> yLocal = yQue_.DeQue<bfloat16_t>();
            CopyOut<bfloat16_t>(yLocal, yGm_[elemOffset], 1, elemLen);
            yQue_.FreeTensor(yLocal);
        }
    }

private:
    __aicore__ void ProcessX1AndX2BF16(uint32_t elemNum)
    {
        LocalTensor<bfloat16_t> x1Local, x2Local;
        LocalTensor<bfloat16_t> yLocal = yQue_.AllocTensor<bfloat16_t>();
        __local_mem__ bfloat16_t* x1LocalAddr;
        __local_mem__ bfloat16_t* x2LocalAddr;
        __local_mem__ bfloat16_t* yLocalAddr = (__local_mem__ bfloat16_t*)yLocal.GetPhyAddr();

        uint32_t vfLoopNum = CeilDiv(elemNum, VL_B16);
        if (hasX1_ && hasX2_) {
            x1Local = x1Que_.DeQue<bfloat16_t>();
            x2Local = x2Que_.DeQue<bfloat16_t>();
            x1LocalAddr = (__local_mem__ bfloat16_t*)x1Local.GetPhyAddr();
            x2LocalAddr = (__local_mem__ bfloat16_t*)x2Local.GetPhyAddr();
            VF_CALL<VFComputeYWithX1AndX2BF16<true>>(yLocalAddr, x1LocalAddr, x2LocalAddr, elemNum, vfLoopNum);
            x1Que_.FreeTensor(x1Local);
            x2Que_.FreeTensor(x2Local);
        } else if (hasX1_) {
            x1Local = x1Que_.DeQue<bfloat16_t>();
            x1LocalAddr = (__local_mem__ bfloat16_t*)x1Local.GetPhyAddr();
            VF_CALL<VFComputeYWithX1AndX2BF16<false>>(yLocalAddr, x1LocalAddr, x2LocalAddr, elemNum, vfLoopNum);
            x1Que_.FreeTensor(x1Local);
        } else { // x1和x2都没有
            AscendC::Duplicate(yLocal, static_cast<bfloat16_t>(0), elemNum);
        }
        yQue_.EnQue(yLocal);
    }

    __aicore__ void InnerLoopProcessInput(int64_t rowOuterIdx, int64_t rowInnerLoop)
    {
        LocalTensor<bfloat16_t> yLocal = yQue_.DeQue<bfloat16_t>();
        // 小循环负责每次搬入k行expandedX/scales/bias。
        // 路由元信息按“若干行 × 若干条路由”的窗口搬入UB。先按K分块，再在每块内按窗口处理各行；
        // 对同一行，各块、各窗口的路由按先后顺序依次累加到y，结果与逐条路由累加相同。
        const int64_t rowStart = coreIdx_ * data_->rowOfFormerBlock + rowOuterIdx * data_->rowFactor;
        for (int64_t kOuterIdx = 0; kOuterIdx < data_->kLoop; kOuterIdx += 1) {
            // K 块起点必须使用累计偏移 kOuterIdx * kFactor；curKFactor 在最后一个不满块时会变成
            // tailKFactor，只用于控制块内循环的次数，不能用于计算块起点，否则尾批会重复读取前面的路由。
            const int64_t routeBase = kOuterIdx * data_->kFactor;
            const int64_t curKFactor = kOuterIdx == data_->kLoop - 1 ? data_->tailKFactor : data_->kFactor;
            int64_t rowOffset = 0;
            while (rowOffset < rowInnerLoop) {
                int64_t rowsInWindow = 0;
                int64_t maxRoutesInWindow = 0;
                Hif4RouteMetaCache::GetWindowSize(rowInnerLoop - rowOffset, curKFactor, columnMajor_, rowsInWindow,
                                                  maxRoutesInWindow);
                int64_t routeOffset = 0;
                while (routeOffset < curKFactor) {
                    const int64_t remainRoutes = curKFactor - routeOffset;
                    const int64_t routesInWindow = remainRoutes < maxRoutesInWindow ? remainRoutes : maxRoutesInWindow;
                    routeMeta_.Load(rowStart + rowOffset, rowsInWindow, routeBase + routeOffset, routesInWindow,
                                    data_->row, data_->k, columnMajor_);
                    for (int64_t r = 0; r < rowsInWindow; ++r) {
                        // 拷入expandedX、bias和scales，算出这些路由中有效的行数validK
                        uint32_t validK = CopyInExpandedXScaleBias(r, routesInWindow);
                        // 计算反量化
                        ComputeDequantize(yLocal[(rowOffset + r) * data_->h], validK);
                    }
                    routeOffset += routesInWindow;
                }
                rowOffset += rowsInWindow;
            }
        }
        yQue_.EnQue(yLocal);
    }

    // 解析一条路由并判断它是否有效。rowOffset、routeOffset 为相对于当前路由元信息窗口起始行、起始路由的偏移。
    // 返回这条路由在 expandedX 中的物理行号 gatherRowIdx；传入 bias 时同时取出专家号 expertIdxVal，
    // 范围校验通过后直接用于 bias 的偏移。物理行号或专家号越界时返回 false，该路由整路跳过。
    __aicore__ bool ResolveRoute(int64_t rowOffset, int64_t routeOffset, int64_t& gatherRowIdx, int64_t& expertIdxVal)
    {
        gatherRowIdx = routeMeta_.GetGatherRowIdx(rowOffset, routeOffset);
        if constexpr (DROP_PAD_MODE == DROP_PAD_COLUMN || DROP_PAD_MODE == DROP_PAD_ROW) {
            if (gatherRowIdx < 0 || gatherRowIdx >= data_->e * data_->c) {
                return false;
            }
        } else {
            if (gatherRowIdx < 0 || gatherRowIdx >= data_->activeNum) {
                return false;
            }
        }
        if (hasBiasAndExpertIdx_) {
            expertIdxVal = routeMeta_.GetExpertIdx(rowOffset, routeOffset);
            if (expertIdxVal < 0 || expertIdxVal >= data_->e) {
                return false;
            }
        }
        return true;
    }

    // 搬入一个窗口内（routesInWindow 条路由）的 expandedX、scale、bias 和路由权重，按有效路由压缩。
    // rowOffset 为这一行相对于窗口起始行的偏移。返回有效的路由数。
    __aicore__ uint32_t CopyInExpandedXScaleBias(int64_t rowOffset, int64_t routesInWindow)
    {
        LocalTensor<uint8_t> expandedXLocal = expandedXQue_.AllocTensor<uint8_t>();
        LocalTensor<uint32_t> scalesLocal = scalesQue_.AllocTensor<uint32_t>();
        LocalTensor<bfloat16_t> biasLocal;
        if (hasBiasAndExpertIdx_) {
            biasLocal = biasQue_.AllocTensor<bfloat16_t>();
        }
        uint32_t validK = 0;
        int64_t expertIdxVal = 0;
        for (int64_t kIdx = 0; kIdx < routesInWindow; ++kIdx) {
            int64_t gatherRowIdx = 0;
            if (!ResolveRoute(rowOffset, kIdx, gatherRowIdx, expertIdxVal)) {
                continue;
            }
            // 从gatherRowIdx位置拷入expandedX
            uint32_t expandedXRowBytes =
                static_cast<uint32_t>(data_->h / NUM_FP4_IN_BYTE); // fp4要拷贝的数据量是元素个数的一半，h/2天然对齐到UB
            DataCopyPad<uint8_t>(
                expandedXLocal[validK * expandedXRowBytes], expandedXGm_[gatherRowIdx * expandedXRowBytes],
                DataCopyExtParams{1, expandedXRowBytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            // 拷入scale：反量化scale与expandedX按物理行对齐，与数据使用同一个gatherRowIdx取数
            DataCopyPad<uint32_t>(scalesLocal[validK * scalesRowElemNumAligned],
                                  scalesGm_[gatherRowIdx * scalesRowElemNum],
                                  DataCopyExtParams{1, scalesRowElemNum * SIZEOF_B32, 0, 0, 0},
                                  DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
            // 拷入bias
            if (hasBiasAndExpertIdx_) {
                int64_t biasGmOffset = expertIdxVal * data_->h;
                CopyIn(biasGm_[biasGmOffset], biasLocal[validK * data_->h], 1, data_->h);
            }
            // 路由权重与expert_idx一样按逻辑行号取数，随有效路由一并压缩
            if (hasRoutingWeights_) {
                routeWeightsBuf_.Get<uint16_t>().SetValue(validK, routeMeta_.GetRouteWeight(rowOffset, kIdx));
            }
            validK++;
        }
        expandedXQue_.EnQue(expandedXLocal);
        scalesQue_.EnQue(scalesLocal);
        if (hasBiasAndExpertIdx_) {
            biasQue_.EnQue(biasLocal);
        }
        return validK;
    }

    __aicore__ void ComputeDequantize(LocalTensor<bfloat16_t> yLocal, uint32_t validK)
    {
        LocalTensor<uint8_t> expandedXLocal = expandedXQue_.DeQue<uint8_t>();
        LocalTensor<uint32_t> scalesLocal = scalesQue_.DeQue<uint32_t>();
        LocalTensor<bfloat16_t> biasLocal;
        if (hasBiasAndExpertIdx_) {
            biasLocal = biasQue_.DeQue<bfloat16_t>();
        }

        // 计算
        __local_mem__ bfloat16_t* yLocalAddr = (__local_mem__ bfloat16_t*)yLocal.GetPhyAddr();
        __local_mem__ fp4x2_e1m2_t* expandedXLocalAddr = (__local_mem__ fp4x2_e1m2_t*)expandedXLocal.GetPhyAddr();
        __local_mem__ uint32_t* scalesLocalAddr = (__local_mem__ uint32_t*)scalesLocal.GetPhyAddr();
        __local_mem__ bfloat16_t* biasLocalAddr = (__local_mem__ bfloat16_t*)biasLocal.GetPhyAddr();

        uint32_t rowElemNum = static_cast<uint32_t>(data_->h); // row总是对齐访问的
        uint32_t rowLoopNum = rowElemNum / VL_B16;
        uint32_t tailElemNum = rowElemNum - rowLoopNum * VL_B16;
        uint32_t tailLoopNum = CeilDiv(tailElemNum, VL_B16);
        LocalTensor<uint16_t> routeWeightBits;
        if (hasRoutingWeights_) {
            routeWeightBits = routeWeightsBuf_.Get<uint16_t>();
        }
        if (hasBiasAndExpertIdx_) {
            Hif4AccumulateRoutes<true>(yLocalAddr, expandedXLocalAddr, scalesLocalAddr, biasLocalAddr, routeWeightBits,
                                       hasRoutingWeights_, validK, rowElemNum, scalesRowElemNumAligned, rowLoopNum,
                                       tailElemNum, tailLoopNum);
        } else {
            Hif4AccumulateRoutes<false>(yLocalAddr, expandedXLocalAddr, scalesLocalAddr, biasLocalAddr, routeWeightBits,
                                        hasRoutingWeights_, validK, rowElemNum, scalesRowElemNumAligned, rowLoopNum,
                                        tailElemNum, tailLoopNum);
        }

        expandedXQue_.FreeTensor(expandedXLocal);
        scalesQue_.FreeTensor(scalesLocal);
        if (hasBiasAndExpertIdx_) {
            biasQue_.FreeTensor(biasLocal);
        }
    }

    TPipe* pipe_{nullptr};
    const MoeFinalizeRoutingV2RegbaseTilingData* data_{nullptr};
    int64_t coreIdx_{0};
    int64_t coreNum_{0};
    bool isTailCore_{false};

    GlobalTensor<uint8_t> expandedXGm_; // 用uint8_t包装fp4x2_e1m2_t
    GlobalTensor<bfloat16_t> x1Gm_;
    GlobalTensor<bfloat16_t> x2Gm_;
    GlobalTensor<bfloat16_t> biasGm_;
    GlobalTensor<uint32_t> scalesGm_;
    GlobalTensor<bfloat16_t> yGm_;

    TQue<QuePosition::VECIN, 1> expandedXQue_;

    TQue<QuePosition::VECIN, 1> biasQue_;
    TQue<QuePosition::VECIN, 1> x1Que_;
    TQue<QuePosition::VECIN, 1> x2Que_;
    TQue<QuePosition::VECIN, 1> scalesQue_;
    TQue<QuePosition::VECOUT, 1> yQue_;

    bool hasX1_{false};
    bool hasX2_{false};
    bool hasBiasAndExpertIdx_{false};
    bool hasRoutingWeights_{false};
    bool columnMajor_{false};
    TBuf<QuePosition::VECCALC> routeWeightsBuf_;
    // 路由元信息（物理行号、专家号、路由权重）的UB缓存
    Hif4RouteMetaCache routeMeta_;

    uint32_t scalesRowLenAligned{0};
    uint32_t scalesRowElemNum{0};
    uint32_t scalesRowElemNumAligned{0};
};
} // namespace MoeFinalizeRoutingV2Regbase

#endif
