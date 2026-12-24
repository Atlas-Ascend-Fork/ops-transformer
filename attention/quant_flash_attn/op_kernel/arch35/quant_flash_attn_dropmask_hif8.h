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
 * \file quant_flash_attn_dropmask_hif8.h
 * \brief HIF8 DN dropout 位图生成（仅 QuantFlashAttn 使用）
 */

#ifndef QUANT_FLASH_ATTN_DROPMASK_HIF8_H_
#define QUANT_FLASH_ATTN_DROPMASK_HIF8_H_

#include "kernel_operator.h"
#include "adv_api/math/philox.h"
#include "../../../common/op_kernel/arch35/util_regbase.h"
#include "quant_flash_attn_common_def.h"

namespace NsQuantFlashAttnDropout {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr static uint32_t PHILOX_CONST_MUL_0 = 0xD2511F53;
constexpr static uint32_t PHILOX_CONST_MUL_1 = 0xCD9E8D57;
constexpr static uint32_t PHILOX_CONST_KEY_ADD_0 = 0x9E3779B9;
constexpr static uint32_t PHILOX_CONST_KEY_ADD_1 = 0xBB67AE85;
constexpr static uint16_t PHILOX_ROUNDS = 7; // Philox4x32-7 的轮数
// Philox4x32 每个 counter 生成 16 字节随机数
constexpr static uint64_t PHILOX_COUNTER_BYTES = 4ULL * sizeof(uint32_t);
// 32bit 字位宽与掩码, 用于把 uint64 seed/offset 拆成高低 32 位
constexpr static uint32_t WORD_BITS = 32U;
constexpr static uint32_t WORD_MASK = 0xFFFFFFFFu;
// 按字节提取 uint32 随机数: 字节掩码 + 字节内起始比特 (设备不支持 uint32 右移)
constexpr static uint32_t BYTE_MASK = 0xFFu;
constexpr static uint32_t BYTE0_SHIFT = 0u;
constexpr static uint32_t BYTE1_SHIFT = 8u;
constexpr static uint32_t BYTE2_SHIFT = 16u;
constexpr static uint32_t BYTE3_SHIFT = 24u;
// 每个 uint32 包含 4 个 uint8 随机字节
constexpr static uint32_t UINT32_UINT8_RATIO = 4U;
// 位图 bit 位序号(低 16 位有效): bit = 随机字第几位 * uint32Uint8Ratio + 字内第几个字节
constexpr static uint32_t BIT_POS_WORD0 = 0U;
constexpr static uint32_t BIT_POS_WORD1 = UINT32_UINT8_RATIO;
constexpr static uint32_t BIT_POS_WORD2 = UINT32_UINT8_RATIO * 2U;
constexpr static uint32_t BIT_POS_WORD3 = UINT32_UINT8_RATIO * 3U;
constexpr static uint32_t BIT_OFFSET_BYTE0 = 0U;
constexpr static uint32_t BIT_OFFSET_BYTE1 = 1U;
constexpr static uint32_t BIT_OFFSET_BYTE2 = 2U;
constexpr static uint32_t BIT_OFFSET_BYTE3 = 3U;
// 位图布局: 每组覆盖 1 个 counter 的 16 个随机字节(即 16 个 S2 列), 每组 64 lane
constexpr static uint32_t BITMAP_COLUMNS_PER_GROUP = 4U * sizeof(uint32_t);
constexpr static uint32_t BITMAP_LANES_PER_GROUP = 64U;
// 每 S2 列的位图字节数 = BITMAP_LANES_PER_GROUP * sizeof(uint32_t) / BITMAP_COLUMNS_PER_GROUP
constexpr static uint32_t DROP_MASK_BYTES_PER_S2 = BITMAP_LANES_PER_GROUP * sizeof(uint32_t) / BITMAP_COLUMNS_PER_GROUP;

// 将单个随机字节与阈值比较，把保留位写入位图寄存器对应 bit
__simd_callee__ inline void UpdateDropBitmapBit(RegTensor<uint32_t>& bitmap, RegTensor<uint32_t>& randomWord,
                                                RegTensor<uint32_t>& byteMask, RegTensor<uint32_t>& byteThreshold,
                                                const uint32_t bitIdx, RegTensor<uint32_t>& byteMasked,
                                                MaskReg& keepMask, RegTensor<uint32_t>& bitValue,
                                                RegTensor<uint32_t>& selectedBit, RegTensor<uint32_t>& zeroVec,
                                                MaskReg& allMask)
{
    And(byteMasked, randomWord, byteMask, allMask);
    Compare<uint32_t, CMPMODE::LE>(keepMask, byteMasked, byteThreshold, allMask);
    Duplicate(bitValue, static_cast<uint32_t>(1U << bitIdx));
    Select(selectedBit, bitValue, zeroVec, keepMask);
    Or(bitmap, bitmap, selectedBit, allMask);
}

// @ingroup GenDropMaskBitmapVF
// @brief HIF8 DN dropout: 通过 group 和 lane 取出来的 uint32 数值位图，高 16 位不适用，低 16 位的 bit 代表保留
// bit 是 0（丢弃）还是 1（保留）。 group: S2 方向坐标，group = s2_local / 16 (s2BaseSize=256 时 16 组)，每 group
// 64 lane，每组 256B，共 4KB。 lane: S1 方向坐标，一个 group 有 0~63，bitmap[group][lane] 取出随机位图的 U32
// 只使用 bitmap 低 16 位，表示该 lane 在对应 16 个 Key 列的保留 bit 是 0（丢弃）还是 1（保留）; 高 16 位固定为 0。
// counter 代表 Philox 随机数据流的第几个 16 字节 counter(group,lane) = counterBase + group + lane*(Align16(klen)/16)。
__simd_vf__ inline void GenDropMaskBitmapVF(__ubuf__ uint32_t* bmpDst, const uint32_t key0, const uint32_t key1,
                                            const uint64_t counterBase, const uint32_t laneStep,
                                            const uint32_t s2BaseSize, const uint8_t probValueUint8Scalar)
{
    // mask模式位全开工
    MaskReg pg = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg preg;
    MaskReg pd;

    RegTensor<uint32_t> keyVec0;
    RegTensor<uint32_t> keyVec1;
    RegTensor<uint32_t> zeroVec;
    RegTensor<uint32_t> constMulVec0;
    RegTensor<uint32_t> constMulVec1;
    // 按照Philox4x32的输入要求，把用户输入的随机种子拆成上写两个key获取固定的随机序列
    Duplicate(keyVec0, key0);
    Duplicate(keyVec1, key1);
    Duplicate(zeroVec, 0x0u);
    // Philox4x32输入要求固定魔术字
    Duplicate(constMulVec0, static_cast<uint32_t>(PHILOX_CONST_MUL_0));
    Duplicate(constMulVec1, static_cast<uint32_t>(PHILOX_CONST_MUL_1));

    // lane * laneStep 的高低位
    // 按字节提取: 用 And 掩码 + Compare，避开 uint32 ShiftRights(设备不支持)
    RegTensor<uint32_t> byteMask0;
    RegTensor<uint32_t> byteMask1;
    RegTensor<uint32_t> byteMask2;
    RegTensor<uint32_t> byteMask3;
    RegTensor<uint32_t> byteThreshold0;
    RegTensor<uint32_t> byteThreshold1;
    RegTensor<uint32_t> byteThreshold2;
    RegTensor<uint32_t> byteThreshold3;
    Duplicate(byteMask0, BYTE_MASK << BYTE0_SHIFT);
    Duplicate(byteMask1, BYTE_MASK << BYTE1_SHIFT);
    Duplicate(byteMask2, BYTE_MASK << BYTE2_SHIFT);
    Duplicate(byteMask3, BYTE_MASK << BYTE3_SHIFT);
    const uint32_t probU32 = static_cast<uint32_t>(probValueUint8Scalar);
    Duplicate(byteThreshold0, probU32 << BYTE0_SHIFT);
    Duplicate(byteThreshold1, probU32 << BYTE1_SHIFT);
    Duplicate(byteThreshold2, probU32 << BYTE2_SHIFT);
    Duplicate(byteThreshold3, probU32 << BYTE3_SHIFT);
    RegTensor<int32_t> lane;
    RegTensor<uint32_t> stepVec;
    RegTensor<uint32_t> stepLow;
    RegTensor<uint32_t> stepHigh;
    Arange(lane, 0);
    Duplicate(stepVec, laneStep);
    // lane * laneStep，定位当前的lane是在第几个16位随机字节counter，laneStep是一行KV能有几个16位随机字节
    Mull(stepLow, stepHigh, (RegTensor<uint32_t>&)lane, stepVec, pg);
    // S2拆成16个一个Group，按照每个Group处理
    const uint16_t groups = static_cast<uint16_t>(s2BaseSize / BITMAP_COLUMNS_PER_GROUP);
    for (uint16_t g = 0; g < groups; ++g) {
        // 计算counter值，128bit，counterBase + lane*step（跨过了几行的counter）+ g（目标行的第几个counter）
        // counter = (counterBase + g) + lane*step, 完整 128-bit 进位
        const uint64_t cg = counterBase + (uint64_t)g;
        RegTensor<uint32_t> baseLow;
        RegTensor<uint32_t> baseHigh;
        Duplicate(baseLow, static_cast<uint32_t>(cg & static_cast<uint64_t>(WORD_MASK)));
        Duplicate(baseHigh, static_cast<uint32_t>(cg >> WORD_BITS));

        RegTensor<uint32_t> ctr0;
        RegTensor<uint32_t> ctr1;
        RegTensor<uint32_t> ctr2;
        RegTensor<uint32_t> ctr3;
        // 128bit进位计算，最后获得（C0, C1, C2, C3）的128bit counter坐标
        // counter是128位是因为Philox4x32的格式输入限制
        AddCarryOut(pd, ctr0, baseLow, stepLow, pg);
        AddCarryOuts(pd, ctr1, baseHigh, stepHigh, pd, pg);
        AddCarryOuts(pd, ctr2, zeroVec, zeroVec, pd, pg);
        Duplicate(ctr3, 0x0u);

        RegTensor<uint32_t> keyState0 = keyVec0;
        RegTensor<uint32_t> keyState1 = keyVec1;
        // Philox4x32根据counter和key计算随机数流，算法与非量化保持一致，因为随机数后续的打包，消费，布局都与非量化不同，因此重新实现不复用
        for (uint16_t j = 0; j < PHILOX_ROUNDS; j++) {
            RegTensor<uint32_t> mulLow0;
            RegTensor<uint32_t> mulHigh0;
            RegTensor<uint32_t> mulLow1;
            RegTensor<uint32_t> mulHigh1;
            Mull(mulLow0, mulHigh0, ctr0, constMulVec0, pg);
            Mull(mulLow1, mulHigh1, ctr2, constMulVec1, pg);
            Xor(mulHigh1, mulHigh1, ctr1, pg);
            Xor(ctr0, mulHigh1, keyState0, pg);
            Xor(mulHigh0, mulHigh0, ctr3, pg);
            Xor(ctr2, mulHigh0, keyState1, pg);
            ctr1 = mulLow1;
            ctr3 = mulLow0;
            Adds(keyState0, keyState0, static_cast<uint32_t>(PHILOX_CONST_KEY_ADD_0), pg);
            Adds(keyState1, keyState1, static_cast<uint32_t>(PHILOX_CONST_KEY_ADD_1), pg);
        }

        RegTensor<uint32_t> bitmap;
        RegTensor<uint32_t> byteMasked;
        RegTensor<uint32_t> bitValue;
        RegTensor<uint32_t> selectedBit;
        MaskReg keepMask;
        Duplicate(bitmap, 0x0u);
        // 随机数和阈值比，决定dropBit是0还是1
        // 设备不支持移位，按照掩码取DropBit
        UpdateDropBitmapBit(bitmap, ctr0, byteMask0, byteThreshold0, BIT_POS_WORD0 + BIT_OFFSET_BYTE0, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr0, byteMask1, byteThreshold1, BIT_POS_WORD0 + BIT_OFFSET_BYTE1, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr0, byteMask2, byteThreshold2, BIT_POS_WORD0 + BIT_OFFSET_BYTE2, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr0, byteMask3, byteThreshold3, BIT_POS_WORD0 + BIT_OFFSET_BYTE3, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr1, byteMask0, byteThreshold0, BIT_POS_WORD1 + BIT_OFFSET_BYTE0, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr1, byteMask1, byteThreshold1, BIT_POS_WORD1 + BIT_OFFSET_BYTE1, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr1, byteMask2, byteThreshold2, BIT_POS_WORD1 + BIT_OFFSET_BYTE2, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr1, byteMask3, byteThreshold3, BIT_POS_WORD1 + BIT_OFFSET_BYTE3, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr2, byteMask0, byteThreshold0, BIT_POS_WORD2 + BIT_OFFSET_BYTE0, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr2, byteMask1, byteThreshold1, BIT_POS_WORD2 + BIT_OFFSET_BYTE1, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr2, byteMask2, byteThreshold2, BIT_POS_WORD2 + BIT_OFFSET_BYTE2, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr2, byteMask3, byteThreshold3, BIT_POS_WORD2 + BIT_OFFSET_BYTE3, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr3, byteMask0, byteThreshold0, BIT_POS_WORD3 + BIT_OFFSET_BYTE0, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr3, byteMask1, byteThreshold1, BIT_POS_WORD3 + BIT_OFFSET_BYTE1, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr3, byteMask2, byteThreshold2, BIT_POS_WORD3 + BIT_OFFSET_BYTE2, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        UpdateDropBitmapBit(bitmap, ctr3, byteMask3, byteThreshold3, BIT_POS_WORD3 + BIT_OFFSET_BYTE3, byteMasked,
                            keepMask, bitValue, selectedBit, zeroVec, pg);
        // 保存bmp随机bit向量到UB
        StoreAlign<uint32_t>((__ubuf__ uint32_t*)(bmpDst + (uint64_t)g * BITMAP_LANES_PER_GROUP), bitmap, pg);
    }
    // 同步，向量写完后，才对向量读消费可见
    mem_bar(VST_VLD);
}

// 生成位图封装对外接口
__aicore__ inline void GenDropMaskBitmap(const LocalTensor<uint32_t>& bmpBuf, const uint32_t seedLow,
                                         const uint32_t seedHigh, const uint64_t counterBase, const uint32_t laneStep,
                                         const uint32_t s2BaseSize, const uint8_t probValueUint8Scalar)
{
    __ubuf__ uint32_t* bmpPtr = (__ubuf__ uint32_t*)bmpBuf.GetPhyAddr();
    GenDropMaskBitmapVF(bmpPtr, seedLow, seedHigh, counterBase, laneStep, s2BaseSize, probValueUint8Scalar);
}

// KV 实际长度解析器: 供 dropout 变长前缀 prefix(b) 计算使用, 统一兼容
// seqUsed(含单元素广播) / cu_seqlens 差分(TND) / 静态默认长度(非 TND 未传 seqUsed)
class DropoutKvSeqParser {
public:
    __aicore__ inline void Init(__gm__ uint8_t* cuSeqLensAddr, uint32_t cuSeqLensSize, __gm__ uint8_t* seqUsedAddr,
                                uint32_t seqUsedSize, uint64_t defaultVal)
    {
        if (cuSeqLensAddr != nullptr && cuSeqLensSize > 0U) {
            cuSeqLensGm_.SetGlobalBuffer((__gm__ int32_t*)cuSeqLensAddr, cuSeqLensSize);
            cuSeqLensSize_ = cuSeqLensSize;
        } else {
            cuSeqLensSize_ = 0U;
        }
        if (seqUsedAddr != nullptr && seqUsedSize > 0U) {
            seqUsedGm_.SetGlobalBuffer((__gm__ int32_t*)seqUsedAddr, seqUsedSize);
            seqUsedSize_ = seqUsedSize;
        } else {
            seqUsedSize_ = 0U;
        }
        defaultVal_ = defaultVal;
    }

    __aicore__ inline uint64_t GetActualSeqLength(uint32_t bIdx) const
    {
        if (seqUsedSize_ != 0U) {
            return static_cast<uint64_t>(seqUsedGm_.GetValue(seqUsedSize_ == 1U ? 0U : bIdx));
        }
        if (cuSeqLensSize_ > 1U) {
            return static_cast<uint64_t>(cuSeqLensGm_.GetValue(bIdx + 1U)) -
                   static_cast<uint64_t>(cuSeqLensGm_.GetValue(bIdx));
        }
        return defaultVal_;
    }

private:
    GlobalTensor<int32_t> cuSeqLensGm_;
    GlobalTensor<int32_t> seqUsedGm_;
    uint32_t cuSeqLensSize_ = 0U;
    uint32_t seqUsedSize_ = 0U;
    uint64_t defaultVal_ = 0U;
};

// HIF8 DN dropout 特性层：UB 位图分配、随机空间 counter 前缀与位图生成
template <LayOutTypeEnum layout, uint32_t s2BaseSize, bool isFp8, bool hasDropFlag>
class DropoutFeatureHif8 {
public:
    static constexpr bool HAS_DROP = hasDropFlag;
    // dropout [s2BaseSize][64 s1] 按位打包, 每 s2 占 16 字节（uint32 仅低 16 bit 有效）
    // uint32 位图: (s2BaseSize/16) 组 × 64 lane × 4B；s2BaseSize=256 时 4096B
    static constexpr uint32_t UB_DROP_MASK_BIT_BYTES = s2BaseSize * DROP_MASK_BYTES_PER_S2;

    __aicore__ inline void InitKvSeqParser(__gm__ uint8_t* cuSeqLensAddr, uint32_t cuSeqLensSize,
                                           __gm__ uint8_t* seqUsedAddr, uint32_t seqUsedSize, uint64_t defaultVal)
    {
        kvActSeqLensParser_.Init(cuSeqLensAddr, cuSeqLensSize, seqUsedAddr, seqUsedSize, defaultVal);
    }

    // 持久区字节数: 仅 HIF8 且开启 dropout 时占用 UB, 关闭时瞬态区前移复用该区间
    static __aicore__ inline constexpr uint32_t GetPersistUbSize()
    {
        return (isFp8 && HAS_DROP) ? UB_DROP_MASK_BIT_BYTES : 0U;
    }

    __aicore__ inline uint32_t InitBuffer(uint32_t addr)
    {
        if constexpr (isFp8 && HAS_DROP) {
            dropMaskBitBuf_ =
                LocalTensor<uint32_t>(TPosition::VECCALC, addr, UB_DROP_MASK_BIT_BYTES / sizeof(uint32_t));
            return addr + UB_DROP_MASK_BIT_BYTES;
        }
        return addr;
    }

    // 生成当前 block 的 dropout 位图并返回其 UB 地址; invKeep 为 inverted dropout 缩放系数
    template <typename QSeqParserType>
    __aicore__ inline const __ubuf__ uint32_t* PrepareDropMask(const RunInfoX& runInfo, const ConstInfo_t& constInfo,
                                                               const QSeqParserType& qParser, float& invKeep)
    {
        if constexpr (!isFp8 || !HAS_DROP) {
            invKeep = 1.0f;
            return nullptr;
        } else {
            GenerateDropMaskDn(runInfo, constInfo, qParser);
            // keepProb 由 Host 保证 > 0(p<1); 内核侧再兜底, 避免异常 tiling 触发除零
            invKeep = (constInfo.keepProb > 0.0f) ? (1.0f / constInfo.keepProb) : 1.0f;
            return (const __ubuf__ uint32_t*)dropMaskBitBuf_.GetPhyAddr();
        }
    }

private:
    template <typename QSeqParserType>
    __aicore__ inline void GenerateDropMaskDn(const RunInfoX& runInfo, const ConstInfo_t& constInfo,
                                              const QSeqParserType& qParser)
    {
        // 直接按 counter 单位计算 ceil(offset/16)，避免 offset+15 溢出。
        const uint64_t stride =
            (static_cast<uint64_t>(runInfo.actS2Size) + PHILOX_COUNTER_BYTES - 1ULL) / PHILOX_COUNTER_BYTES;
        const uint64_t offset = constInfo.offset;
        const uint64_t alignedCounter = offset / PHILOX_COUNTER_BYTES + (offset % PHILOX_COUNTER_BYTES != 0ULL);
        const int64_t s1Base = static_cast<int64_t>(runInfo.gS1Idx) + static_cast<int64_t>(runInfo.vecMbaseIdx);
        // 随机空间 counter prefix(b) = Nq * sum_{i<b}(qlen_i * ceil(klen_i/16)), 支持 TND 变长
        // 同一 bIdx 的多个 S2 tile/M 块复用缓存; bIdx 递增时增量累加, 回退时整体重算
        uint32_t prefixStart = (dropPrefixBIdx_ <= runInfo.bIdx) ? dropPrefixBIdx_ : 0U;
        uint64_t prefix = (dropPrefixBIdx_ <= runInfo.bIdx) ? dropPrefixCount_ : 0U;
        for (uint32_t i = prefixStart; i < runInfo.bIdx; ++i) {
            const uint64_t qlenI = static_cast<uint64_t>(qParser.GetActualSeqLength(i));           // S1
            const uint64_t klenI = kvActSeqLensParser_.GetActualSeqLength(i);                      // S2
            const uint64_t strideI = (klenI + PHILOX_COUNTER_BYTES - 1ULL) / PHILOX_COUNTER_BYTES; // 每行 counter 数
            prefix += qlenI * strideI;                                                             // 总 counter 数
        }
        dropPrefixBIdx_ = runInfo.bIdx;
        dropPrefixCount_ = prefix;
        prefix *= static_cast<uint64_t>(constInfo.realN2Size); // Nq个头
        uint64_t pos = alignedCounter + prefix;
        pos += static_cast<uint64_t>(runInfo.realN2Idx) * static_cast<uint64_t>(runInfo.actS1Size) * stride;
        pos += static_cast<uint64_t>(s1Base) * stride + static_cast<uint64_t>(runInfo.s2Idx) / PHILOX_COUNTER_BYTES;
        // pos 已经是 counter 坐标，不再累加可能溢出的字节偏移
        const uint64_t counter = pos;
        // 一行KV占几个16个随机字节，后续可以使用直接定位到随机位置
        const uint32_t laneStep = static_cast<uint32_t>(stride);
        const uint64_t seed = constInfo.seed;
        // 生成随机位图
        GenDropMaskBitmap(dropMaskBitBuf_, static_cast<uint32_t>(seed & WORD_MASK),
                          static_cast<uint32_t>(seed >> WORD_BITS), counter, laneStep, s2BaseSize,
                          constInfo.keepProbUint8);
    }

    static constexpr uint32_t INVALID_BATCH_IDX = 0xFFFFFFFFU;
    DropoutKvSeqParser kvActSeqLensParser_;
    LocalTensor<uint32_t> dropMaskBitBuf_;
    // dropout 随机空间 counter prefix 缓存: 同一 bIdx 的多个 S2 tile/M 块复用, 避免重复 GM 标量读
    uint32_t dropPrefixBIdx_ = INVALID_BATCH_IDX;
    uint64_t dropPrefixCount_ = 0U;
};

} // namespace NsQuantFlashAttnDropout

#endif // QUANT_FLASH_ATTN_DROPMASK_HIF8_H_
