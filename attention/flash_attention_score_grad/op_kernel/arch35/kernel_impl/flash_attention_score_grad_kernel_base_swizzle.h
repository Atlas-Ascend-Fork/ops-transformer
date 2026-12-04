/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_KERNEL_BASE_SWIZZLE_H_
#define FLASH_ATTENTION_SCORE_GRAD_KERNEL_BASE_SWIZZLE_H_

namespace FagBaseApi {

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline int64_t
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::GetNextValidIdxForTndSwizzleDense(
    FagRunInfo& runInfo, int64_t loopIdx)
{
    bool isEnd = true;
    for (int64_t bIdx = 0; bIdx < constInfo.bSize; bIdx++) {
        if (loopIdx < tilingData->tndSwizzleParam.tndS2BlockPrefixSum[bIdx + 1]) {
            int64_t actualS1Len = 0;
            int64_t actualS2Len = 0;
            GetSeqQlenKvlenByBidx(bIdx, actualS1Len, actualS2Len);
            int64_t s1OuterTmp = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
            int64_t s2OuterTmp = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
            int64_t delta = loopIdx - tilingData->tndSwizzleParam.tndS2BlockPrefixSum[bIdx] + deltaCnt;
            // 更正delta
            if (delta < 0) {
                deltaCnt += (-delta);
                delta = 0;
            }
            int64_t s1Idx = delta % s1OuterTmp;
            // delta / s1OuterTmp表示在此bIdx下，s2的绝对idx
            int64_t s2IdxTmp = delta / s1OuterTmp * constInfo.aicCoreNum + cBlockIdx;
            if (s2IdxTmp >= s2OuterTmp * constInfo.commonConstInfo.n2G) {
                continue;
            }
            int64_t n1Idx = s2IdxTmp / s2OuterTmp;
            int64_t s2Idx = s2IdxTmp - s2OuterTmp * n1Idx;
            SetAxisRunInfo(runInfo, s2Idx * CUBE_BASEN, min((s2Idx + 1) * CUBE_BASEN, actualS2Len), bIdx,
                           n1Idx / constInfo.commonConstInfo.gSize, n1Idx % constInfo.commonConstInfo.gSize, s1Idx,
                           s2Idx);
            runInfo.commonRunInfo.actualS1Size = actualS1Len;
            runInfo.commonRunInfo.actualS2Size = actualS2Len;
            isEnd = false;
            break;
        }
    }
    if (isEnd) {
        return -1;
    }
    return loopIdx;
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline int64_t
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::GetNextValidIdxForTndSwizzleCasual(
    FagRunInfo& runInfo, int64_t loopIdx)
{
    bool isEnd = true;
    int64_t halfN1 = constInfo.commonConstInfo.n2G >> 1;
    int64_t s1OuterTmp = 0;
    int64_t s2OuterTmp = 0;
    for (int64_t bIdx = 0; bIdx < constInfo.bSize; bIdx++) {
        if (loopIdx < tilingData->tndSwizzleParam.tndS2BlockPrefixSum[bIdx + 1]) {
            int64_t actualS1Len = 0;
            int64_t actualS2Len = 0;
            GetSeqQlenKvlenByBidx(bIdx, actualS1Len, actualS2Len);
            int64_t s1Outer = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
            int64_t s2Outer = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
            // 处理无效列场景
            if (constInfo.sparseMode == LEFT_UP_CAUSAL && s1Outer < s2Outer) {
                s2Outer = s1Outer;
            } else if (constInfo.sparseMode == RIGHT_DOWN_CAUSAL && s1Outer > s2Outer) {
                s1Outer = s2Outer;
            }
            s1OuterTmp = s1Outer;
            s2OuterTmp = s2Outer;
            if (constInfo.sparseMode == RIGHT_DOWN_CAUSAL) {
                s2OuterTmp = (s2Outer << 1) - s1Outer + 1;
            } else {
                s1OuterTmp = (s1Outer << 1) - s2Outer + 1;
            }
            int64_t delta = loopIdx - tilingData->tndSwizzleParam.tndS2BlockPrefixSum[bIdx] + deltaCnt;
            // 更正delta
            if (delta < 0) {
                deltaCnt += (-delta);
                delta = 0;
            }
            int64_t s1Idx = delta % s1OuterTmp;
            // delta / s1OuterTmp表示在此bIdx下，s2的idx
            int64_t s2IdxTmp = delta / s1OuterTmp * constInfo.aicCoreNum + cBlockIdx;
            if (s2IdxTmp >= s2OuterTmp * halfN1) {
                continue;
            }
            int64_t n1Idx = s2IdxTmp / s2OuterTmp;
            int64_t s2Idx = s2IdxTmp - s2OuterTmp * n1Idx; // 相邻N拼起来后的s2Idx

            if (constInfo.sparseMode == RIGHT_DOWN_CAUSAL) {
                if (s2Idx >= s1Idx + s2Outer - s1Outer + 1) {
                    n1Idx = (n1Idx << 1) + 1;
                    if (s2Idx < s2Outer) {
                        s2Idx = (s2Outer << 1) - s1Outer - s2Idx;
                        s1Idx = s1Idx + s2Idx - s2Outer + s1Outer;
                    } else {
                        s2Idx = (s2Outer << 1) - s1Outer - s2Idx;
                    }
                } else {
                    n1Idx = (n1Idx << 1);
                }
            } else {
                if (s1Idx >= s2Idx + s1Outer - s2Outer + 1) {
                    s1Idx = s1Idx - (s1Outer - s2Outer + 1);
                    n1Idx = (n1Idx << 1) + 1;
                } else {
                    s1Idx = s1Outer - 1 - s1Idx;
                    s2Idx = s2Outer - 1 - s2Idx;
                    n1Idx = n1Idx << 1;
                }
            }
            SetAxisRunInfo(runInfo, s2Idx * CUBE_BASEN, min((s2Idx + 1) * CUBE_BASEN, actualS2Len), bIdx,
                           n1Idx / constInfo.commonConstInfo.gSize, n1Idx % constInfo.commonConstInfo.gSize, s1Idx,
                           s2Idx);
            runInfo.commonRunInfo.actualS1Size = actualS1Len;
            runInfo.commonRunInfo.actualS2Size = actualS2Len;
            isEnd = false;
            break;
        }
    }
    if (isEnd) {
        return -1;
    }
    return loopIdx;
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline int64_t
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::GetNextValidIdxForTndSwizzleBand(
    FagRunInfo& runInfo, int64_t loopIdx)
{
    int64_t oriPreTokenBlock = (attenMaskInfo.preTokens + CUBE_BASEM - 1) / CUBE_BASEM + 1;
    int64_t oriNextTokenBlock = (attenMaskInfo.nextTokens + CUBE_BASEN - 1) / CUBE_BASEN + 1;
    int64_t preTokenBlock = 0;
    int64_t nextTokenBlock = 0;
    int64_t s2IncreaseValidBlockLen = 0;
    int64_t s2EqualValidBlockLen = 0;
    int64_t s2DecreaseValidBlockLen = 0;
    int64_t s2MaxValidBlockLen = 0;
    int64_t n1Idx = 0;
    int64_t s1Idx = 0;
    int64_t s2Idx = 0;
    int64_t s1IdxTmp = 0;
    int64_t s2IdxTmp1;
    int64_t s2IdxTmp2;
    int64_t lastBIdx = 0;
    int64_t s1Outer = 0;
    int64_t s2Outer = 0;
    int64_t s1OuterTmp = 0;
    int64_t s2OuterTmp = 0;
    // while循环跳过可能的轮空
    while (true) {
        bool isEnd = true;
        for (int64_t bIdx = lastBIdx; bIdx < constInfo.bSize; bIdx++) {
            if (bandLoopIdx < tilingData->tndSwizzleParam.tndS2BlockPrefixSum[bIdx + 1]) {
                int64_t actualS1Len = 0;
                int64_t actualS2Len = 0;
                GetSeqQlenKvlenByBidx(bIdx, actualS1Len, actualS2Len);
                s1Outer = (actualS1Len + CUBE_BASEM - 1) / CUBE_BASEM;
                s2Outer = (actualS2Len + CUBE_BASEN - 1) / CUBE_BASEN;
                preTokenBlock = oriPreTokenBlock > s1Outer ? s1Outer : oriPreTokenBlock;
                nextTokenBlock = oriNextTokenBlock > s2Outer ? s2Outer : oriNextTokenBlock;
                int64_t delta = bandLoopIdx - tilingData->tndSwizzleParam.tndS2BlockPrefixSum[bIdx] + deltaCnt;
                // 更正delta
                if (delta < 0) {
                    deltaCnt += (-delta);
                    delta = 0;
                }
                if (preTokenBlock + nextTokenBlock <= s1Outer) {
                    // s2方向有效块递增序列的宽度
                    s2IncreaseValidBlockLen = nextTokenBlock - 1;
                    // s2方向有效块相等序列的宽度
                    s2EqualValidBlockLen =
                        Min(s2Outer - nextTokenBlock + 1, s1Outer + NUM_TWO - preTokenBlock - nextTokenBlock);
                    // s2方向有效块递减序列的宽度
                    s2DecreaseValidBlockLen =
                        Max(0, Min(preTokenBlock + s2Outer - s1Outer - 1, preTokenBlock + nextTokenBlock - NUM_TWO));
                    if (s2DecreaseValidBlockLen == 0) {
                        s1OuterTmp = preTokenBlock + nextTokenBlock + s2EqualValidBlockLen - NUM_TWO;
                    } else {
                        s1OuterTmp = s1Outer;
                    }
                    s2OuterTmp = s2IncreaseValidBlockLen + s2EqualValidBlockLen + s2DecreaseValidBlockLen;
                    // batch内最长的列的有效长度
                    s2MaxValidBlockLen = preTokenBlock + nextTokenBlock - 1;
                    s2IdxTmp1 = delta / s2MaxValidBlockLen * constInfo.aicCoreNum + cBlockIdx;
                    // 无法斜向拼接
                    if (s2DecreaseValidBlockLen == 0 || s2OuterTmp - s1OuterTmp < 1) {
                        s1Idx = delta % s2MaxValidBlockLen;
                        if (s2IdxTmp1 >= s2OuterTmp * constInfo.commonConstInfo.n2G) {
                            continue;
                        }
                        n1Idx = s2IdxTmp1 / s2OuterTmp;
                        s2Idx = s2IdxTmp1 - s2OuterTmp * n1Idx;
                        s1Idx += (s2Idx - nextTokenBlock + 1);
                    }
                    // 斜向拼接
                    if (s2DecreaseValidBlockLen > 0 && s2OuterTmp - s1OuterTmp >= 1) {
                        s2IdxTmp2 = delta % s2MaxValidBlockLen;
                        s1IdxTmp = s2IdxTmp2 + s2IdxTmp1 + 1 - nextTokenBlock;
                        if (s1IdxTmp < 0) {
                            n1Idx = constInfo.commonConstInfo.n2G - 1;
                            s2Idx = s1IdxTmp + s1OuterTmp;
                            s1Idx = s2IdxTmp1 + s1OuterTmp;
                        } else {
                            n1Idx = s1IdxTmp / s1OuterTmp;
                            s1Idx = s1IdxTmp % s1OuterTmp;
                            s2Idx = s1Idx + nextTokenBlock - 1 - s2IdxTmp2;
                            if (n1Idx == constInfo.commonConstInfo.n2G - 1 && s2Idx >= s1OuterTmp) {
                                continue;
                            }
                        }
                    }
                } else {
                    s1OuterTmp = s1Outer;
                    s2OuterTmp = Min(s1Outer - 1 + nextTokenBlock, s2Outer);

                    s1Idx = delta % s1OuterTmp;
                    s2IdxTmp1 = delta / s1OuterTmp * constInfo.aicCoreNum + cBlockIdx;
                    if (s2IdxTmp1 >= s2OuterTmp * constInfo.commonConstInfo.n2G) {
                        continue;
                    }
                    n1Idx = s2IdxTmp1 / s1OuterTmp;
                    s2Idx = s2IdxTmp1 - s2OuterTmp * n1Idx;
                }

                SetAxisRunInfo(runInfo, s2Idx * CUBE_BASEN, min((s2Idx + 1) * CUBE_BASEN, actualS2Len), bIdx,
                               n1Idx / constInfo.commonConstInfo.gSize, n1Idx % constInfo.commonConstInfo.gSize, s1Idx,
                               s2Idx);
                runInfo.commonRunInfo.actualS1Size = actualS1Len;
                runInfo.commonRunInfo.actualS2Size = actualS2Len;
                isEnd = false;
                lastBIdx = bIdx;
                break;
            }
        }
        bandLoopIdx++;
        if (isEnd) {
            return -1;
        }
        if (s1Idx < 0 || s2Idx < 0 || s1Idx >= s1Outer || s2Idx >= s2Outer || s1Idx - s2Idx >= preTokenBlock ||
            s2Idx - s1Idx >= nextTokenBlock) {
            continue;
        } else {
            break;
        }
    }
    return loopIdx;
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline int64_t
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::GetNextValidIdxForSwizzleDense(
    FagRunInfo& runInfo, int64_t loopIdx)
{
    int64_t m = constInfo.s1Outer;
    int64_t k = constInfo.aicCoreNum;
    if (loopIdx >= constInfo.swizzleMaxRound) {
        return -1;
    }

    // Keep a complete logical (B, N2, G, S2) column on one core. Rotating S1 by S2 spreads the dQ atomic
    // updates across rows when m is large enough; unlike deterministic scheduling, duplicate rows remain legal.
    int64_t localColumnIdx = loopIdx / m;
    int64_t rowPhase = loopIdx % m;
    int64_t flatColumn = localColumnIdx * k + cBlockIdx;
    int64_t flatBatchCount = constInfo.bSize * constInfo.commonConstInfo.n2G;
    if (flatColumn >= flatBatchCount * constInfo.s2Outer) {
        return -1;
    }

    int64_t flatBatchIdx = flatColumn / constInfo.s2Outer;
    int64_t s2Idx = flatColumn % constInfo.s2Outer;
    int64_t s1Idx = (s2Idx + rowPhase) % m;
    runInfo.s2CvBegin = s2Idx * CUBE_BASEN;
    runInfo.s2CvEnd = runInfo.s2CvBegin + CUBE_BASEN;
    if (s2Idx == constInfo.s2Outer - 1) {
        runInfo.s2CvEnd = runInfo.s2CvBegin + constInfo.s2Tail;
    }
    runInfo.commonRunInfo.boIdx = flatBatchIdx / constInfo.commonConstInfo.n2G;
    int64_t bDimTail = flatBatchIdx % constInfo.commonConstInfo.n2G;
    runInfo.commonRunInfo.n2oIdx = bDimTail / constInfo.commonConstInfo.gSize;
    runInfo.commonRunInfo.goIdx = bDimTail % constInfo.commonConstInfo.gSize;
    runInfo.commonRunInfo.s1oIdx = s1Idx;
    runInfo.s2oIdx = s2Idx;
    return 0;
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline int64_t
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::GetNextValidIdxForSwizzleCasual(
    FagRunInfo& runInfo, int64_t loopIdx)
{
    int64_t m = constInfo.s1Outer;
    int64_t k = constInfo.aicCoreNum;
    if (loopIdx >= constInfo.swizzleMaxRound) {
        return -1;
    }

    int64_t flatBatchCount = constInfo.bSize * constInfo.commonConstInfo.n2G;
    int64_t pairColumnCount = (flatBatchCount >> 1) * (m + 1);
    int64_t ownedPairColumnCount = pairColumnCount <= cBlockIdx ? 0 : (pairColumnCount - 1 - cBlockIdx) / k + 1;
    int64_t pairedTaskCount = ownedPairColumnCount * m;
    int64_t flatBatchIdx = 0;
    int64_t s1Idx = 0;
    int64_t s2Idx = 0;

    if (loopIdx < pairedTaskCount) {
        int64_t localColumnIdx = loopIdx / m;
        int64_t rowPhase = loopIdx % m;
        int64_t virtualColumn = localColumnIdx * k + cBlockIdx;
        int64_t pairIdx = virtualColumn / (m + 1);
        int64_t virtualS2Idx = virtualColumn % (m + 1);
        // Rotate the virtual row as in deterministic Causal Swizzle to reduce dQ atomic hot spots.
        int64_t virtualS1Idx = (virtualS2Idx + rowPhase) % m;
        if (virtualS2Idx <= virtualS1Idx) {
            flatBatchIdx = pairIdx * NUM_TWO;
            s1Idx = virtualS1Idx;
            s2Idx = virtualS2Idx;
        } else {
            flatBatchIdx = pairIdx * NUM_TWO + 1;
            s1Idx = m - 1 - virtualS1Idx;
            s2Idx = m - virtualS2Idx;
        }
    } else {
        if ((flatBatchCount & 1) == 0) {
            return -1;
        }

        int64_t tailOwnerStart = pairColumnCount % k;
        int64_t residue = (cBlockIdx - tailOwnerStart + k) % k;
        if (residue >= m) {
            return -1;
        }
        int64_t tailColumnCount = (m - residue + k - 1) / k;
        int64_t tailTaskCount = tailColumnCount * (m - residue) - k * tailColumnCount * (tailColumnCount - 1) / NUM_TWO;
        int64_t tailTaskIdx = loopIdx - pairedTaskCount;
        if (tailTaskIdx >= tailTaskCount) {
            return -1;
        }

        // prefix(q) = q * (m - residue) - k * q * (q - 1) / 2. Binary search keeps the inverse exact.
        int64_t left = 0;
        int64_t right = tailColumnCount;
        while (left + 1 < right) {
            int64_t middle = (left + right) >> 1;
            int64_t prefix = middle * (m - residue) - k * middle * (middle - 1) / NUM_TWO;
            if (prefix <= tailTaskIdx) {
                left = middle;
            } else {
                right = middle;
            }
        }
        int64_t prefix = left * (m - residue) - k * left * (left - 1) / NUM_TWO;
        s2Idx = residue + left * k;
        s1Idx = s2Idx + tailTaskIdx - prefix;
        flatBatchIdx = flatBatchCount - 1;
    }

    runInfo.s2CvBegin = s2Idx * CUBE_BASEN;
    runInfo.s2CvEnd = runInfo.s2CvBegin + CUBE_BASEN;
    if (s2Idx == constInfo.s2Outer - 1) {
        runInfo.s2CvEnd = runInfo.s2CvBegin + constInfo.s2Tail;
    }
    runInfo.commonRunInfo.boIdx = flatBatchIdx / constInfo.commonConstInfo.n2G;
    int64_t bDimTail = flatBatchIdx % constInfo.commonConstInfo.n2G;
    runInfo.commonRunInfo.n2oIdx = bDimTail / constInfo.commonConstInfo.gSize;
    runInfo.commonRunInfo.goIdx = bDimTail % constInfo.commonConstInfo.gSize;
    runInfo.commonRunInfo.s1oIdx = s1Idx;
    runInfo.s2oIdx = s2Idx;
    return 0;
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline void
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::DecodeCausalSwizzleBlock(int64_t& gDimTail,
                                                                                                     int64_t& s2Idx,
                                                                                                     int64_t& s1Idx)
{
    float sqrt_delta = 0.0;
    bool isRightDownCasualAndS1LessThanS2 = constInfo.sparseMode == RIGHT_DOWN_CAUSAL &&
                                            constInfo.commonConstInfo.s1Size < constInfo.commonConstInfo.s2Size;
    if (isRightDownCasualAndS1LessThanS2) {
        int64_t rectangleNum = constInfo.s1Outer * (constInfo.s2Outer - constInfo.s1Outer + 1);
        if (gDimTail < rectangleNum) {
            s1Idx = gDimTail % constInfo.s1Outer;
            s2Idx = gDimTail / constInfo.s1Outer;
        } else {
            gDimTail = gDimTail - rectangleNum;
            sqrt_delta = sqrt(((constInfo.s1Outer << 1) - 1) * (((constInfo.s1Outer << 1) - 1)) +
                              ((constInfo.s1Outer - 1 - gDimTail) << kShiftToMultiplyByEight));
            s2Idx = Ceil<int64_t>(((constInfo.s1Outer << 1) - 1) - sqrt_delta, NUM_TWO);
            s1Idx = gDimTail - ((((constInfo.s1Outer << 1) - 1 - s2Idx) * s2Idx) >> 1);
            s2Idx = s2Idx + constInfo.s2Outer - constInfo.s1Outer + 1;
        }
    } else {
        sqrt_delta = sqrt(((constInfo.s1Outer << 1) - 1) * (((constInfo.s1Outer << 1) - 1)) +
                          ((constInfo.s1Outer - 1 - gDimTail) << kShiftToMultiplyByEight));
        s2Idx = Ceil<int64_t>(((constInfo.s1Outer << 1) - 1) - sqrt_delta, NUM_TWO);
        s1Idx = gDimTail - ((((constInfo.s1Outer << 1) - 1 - s2Idx) * s2Idx) >> 1);
    }
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline void
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::DecodeBandSwizzleBlock(int64_t& gDimTail,
                                                                                                   int64_t& s2Idx,
                                                                                                   int64_t& s1Idx,
                                                                                                   int64_t& tmp)
{
    if (constInfo.firstValidColBlockNum + constInfo.firstValidRowBlockNum > constInfo.actualS1Outer) {
        if (gDimTail < constInfo.s2FirstBlockNum) {
            tmp = (constInfo.firstValidColBlockNum << 1) - 1;
            s2Idx = (sqrt(tmp * tmp + (gDimTail << NUM_THREE)) - tmp) >> 1;
            s1Idx = gDimTail - (((tmp + s2Idx) * s2Idx) >> 1);
        } else if (constInfo.s2FirstBlockNum <= gDimTail &&
                   gDimTail < constInfo.s2FirstBlockNum + constInfo.s2SecondBlockNum) {
            gDimTail = gDimTail - constInfo.s2FirstBlockNum;
            s2Idx = gDimTail / constInfo.actualS1Outer + constInfo.s2FirstWidth;
            s1Idx = gDimTail % constInfo.actualS1Outer;
        } else {
            gDimTail = gDimTail - constInfo.s2FirstBlockNum - constInfo.s2SecondBlockNum;
            tmp = (constInfo.actualS1Outer << 1) - 1;
            s2Idx = Ceil<int64_t>((tmp - sqrt(tmp * tmp + ((constInfo.actualS1Outer - 1 - gDimTail) << NUM_THREE))),
                                  NUM_TWO);
            s1Idx = gDimTail - (((tmp - s2Idx) * s2Idx) >> 1);
            s2Idx = s2Idx + constInfo.firstValidRowBlockNum - 1;
        }
    } else {
        if (gDimTail < constInfo.s2FirstBlockNum) {
            tmp = (constInfo.firstValidColBlockNum << 1) - 1;
            s2Idx = (sqrt(tmp * tmp + (gDimTail << NUM_THREE)) - tmp) >> 1;
            s1Idx = gDimTail - (((tmp + s2Idx) * s2Idx) >> 1);
        } else if (constInfo.s2FirstBlockNum <= gDimTail &&
                   gDimTail < constInfo.s2FirstBlockNum + constInfo.s2SecondBlockNum) {
            gDimTail = gDimTail - constInfo.s2FirstBlockNum;
            s2Idx = gDimTail / (constInfo.firstValidColBlockNum + constInfo.firstValidRowBlockNum - 1);
            s1Idx = gDimTail % (constInfo.firstValidColBlockNum + constInfo.firstValidRowBlockNum - 1) + s2Idx;
            s2Idx = s2Idx + constInfo.s2FirstWidth;
        } else {
            gDimTail = gDimTail - constInfo.s2FirstBlockNum - constInfo.s2SecondBlockNum;
            int64_t s1OuterTmp = constInfo.firstValidColBlockNum + constInfo.firstValidRowBlockNum - NUM_TWO;
            tmp = (s1OuterTmp << 1) - 1;
            s2Idx = Ceil<int64_t>((tmp - sqrt(tmp * tmp + ((s1OuterTmp - 1 - gDimTail) << NUM_THREE))), NUM_TWO);
            s1Idx = gDimTail - (((tmp - s2Idx) * s2Idx) >> 1) + constInfo.s2SecondWidth;
            s2Idx = s2Idx + constInfo.s2FirstWidth + constInfo.s2SecondWidth;
        }
    }
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline bool
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::DecodeSwizzleCoordinates(uint8_t sparseType,
                                                                                                     int64_t& gDimTail,
                                                                                                     int64_t& s2Idx,
                                                                                                     int64_t& s1Idx)
{
    if constexpr (!IS_ATTEN_MASK) {
        s2Idx = gDimTail / constInfo.s1Outer;
        s1Idx = gDimTail % constInfo.s1Outer;
    } else {
        if (sparseType == static_cast<uint8_t>(SparseType::DENSE)) {
            s2Idx = gDimTail / constInfo.s1Outer;
            s1Idx = gDimTail % constInfo.s1Outer;
        } else if (sparseType == static_cast<uint8_t>(SparseType::CASUAL)) {
            DecodeCausalSwizzleBlock(gDimTail, s2Idx, s1Idx);
        } else {
            int64_t tmp = 0;
            DecodeBandSwizzleBlock(gDimTail, s2Idx, s1Idx, tmp);
            s1Idx += constInfo.mGap;
            s2Idx += constInfo.nGap;
            if (s1Idx >= constInfo.s1Outer || s2Idx >= constInfo.s2Outer) {
                return false;
            }
        }
    }

    return true;
}

template <typename ChildClass, typename CubeBlockType, typename VecBlockType>
__aicore__ inline int64_t
FlashAttentionScoreGradKernelBase<ChildClass, CubeBlockType, VecBlockType>::GetNextValidIdxForSwizzle(
    FagRunInfo& runInfo, int64_t loopIdx)
{
    if (enableDenseSwizzle) {
        return GetNextValidIdxForSwizzleDense(runInfo, loopIdx);
    } else if (enableCasualSwizzle) {
        return GetNextValidIdxForSwizzleCasual(runInfo, loopIdx);
    } else {
        int64_t blockGroupIdx = loopIdx / constInfo.continuousBlockNum;      // 第几组
        int64_t blockGroupInnerIdx = loopIdx % constInfo.continuousBlockNum; // 组内第几个

        int64_t globalIdx = constInfo.aicCoreNum * constInfo.continuousBlockNum * blockGroupIdx +
                            cBlockIdx * constInfo.continuousBlockNum + blockGroupInnerIdx;
        int64_t totalPerBatchNum = static_cast<int64_t>(tilingData->s1s2BNGS1S2BaseParams.totalPerBatchNum);
        uint8_t sparseType = static_cast<uint8_t>(tilingData->s1s2BNGS1S2BaseParams.sparseType);

        int64_t bIdx = globalIdx / totalPerBatchNum;
        if (bIdx >= constInfo.bSize * constInfo.n2Size * constInfo.commonConstInfo.gSize) {
            return -1;
        }

        int64_t gDimTail = globalIdx % totalPerBatchNum;
        int64_t s2Idx = 0;
        int64_t s1Idx = 0;
        if (!DecodeSwizzleCoordinates(sparseType, gDimTail, s2Idx, s1Idx)) {
            return -1;
        }
        runInfo.s2CvBegin = s2Idx * CUBE_BASEN;
        runInfo.s2CvEnd = runInfo.s2CvBegin + CUBE_BASEN; // 非尾块s2按照+CUBE_BASEN处理
        if (s2Idx == constInfo.s2Outer - 1) {             // 默认s2 cv tail相等
            runInfo.s2CvEnd = runInfo.s2CvBegin + constInfo.s2Tail;
        }
        runInfo.commonRunInfo.boIdx = bIdx / constInfo.commonConstInfo.n2G;
        int64_t bDimTail = bIdx % constInfo.commonConstInfo.n2G;
        runInfo.commonRunInfo.n2oIdx = bDimTail / constInfo.commonConstInfo.gSize;
        runInfo.commonRunInfo.goIdx = bDimTail % constInfo.commonConstInfo.gSize;
        runInfo.commonRunInfo.s1oIdx = s1Idx;
        runInfo.s2oIdx = s2Idx;
        return bIdx * constInfo.s1Outer * constInfo.s2Outer + s2Idx * constInfo.s1Outer + s1Idx;
    }
}

} // namespace FagBaseApi

#endif // FLASH_ATTENTION_SCORE_GRAD_KERNEL_BASE_SWIZZLE_H_
