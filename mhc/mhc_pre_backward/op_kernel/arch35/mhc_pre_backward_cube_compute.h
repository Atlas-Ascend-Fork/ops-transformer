/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MHC_PRE_BACKWARD_CUBE_COMPUTE_H
#define MHC_PRE_BACKWARD_CUBE_COMPUTE_H
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "mhc_pre_backward_utils.h"
#include "mhc_pre_backward_schedule_constants.h"

namespace MhcPreBackward {
using namespace AscendC;
using namespace MhcPreBackwardUtils;

constexpr uint32_t CUBE_L0_EVENT_BASE = 3U;
constexpr uint32_t CUBE_BLOCK_BYTES = 32U;
constexpr FixpipeConfig C0_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};
enum class MhcPreMatmulStage : uint8_t {
    C0,
    C1
};

template <bool USE_HF32>
class MhcPreBackwardCubeCompute {
public:
    __aicore__ inline void Init(TPipe* pipe, const MhcPreBackwardTilingData* tiling);

    __aicore__ inline void ProcessC0(const MMConfig& config, const GlobalTensor<float>& a, const GlobalTensor<float>& b,
                                     uint32_t m, uint32_t n, uint32_t k, uint32_t bGmStride, bool reuseWaveA = false,
                                     uint32_t waveTile = 0U);

    __aicore__ inline void ProcessC1(const MMConfig& config, const GlobalTensor<float>& a, const GlobalTensor<float>& c,
                                     uint32_t m, uint32_t n, uint32_t k, uint32_t cGmStride, bool atomicAdd,
                                     uint32_t sharedBOffset, bool precisionPartials);

    __aicore__ inline uint32_t PreparePhiForC0(const MMConfig& config, const GlobalTensor<float>& b, uint32_t n,
                                               uint32_t k, uint32_t bGmStride, bool reuseWaveA, uint32_t waveTile);

    __aicore__ inline void End();

    __aicore__ inline bool HasCachedHmixGrad(const GlobalTensor<float>& hmixGrad) const
    {
        return FindHmixCacheSlot(reinterpret_cast<uint64_t>(hmixGrad.GetPhyAddr())) != INVALID_HMIX_SLOT;
    }

private:
    static constexpr uint32_t INVALID_HMIX_SLOT = HMIX_CACHE_SLOT_COUNT;
    struct HmixC0Access {
        uint32_t slot{INVALID_HMIX_SLOT};
        bool needsLoad{true};
    };
    struct C0InputPanels {
        HmixC0Access hmix;
        uint32_t phiOffset;
    };

    __aicore__ inline void InitCubeBuffers(const MhcPreBackwardTilingData* tiling);

    __aicore__ inline void InitEventTokens();

    __aicore__ inline HmixC0Access PrepareHmixCache(const MMConfig& config, const GlobalTensor<float>& a,
                                                    uint32_t tokens, bool reuseAcrossNd);

    __aicore__ inline uint32_t FindHmixCacheSlot(uint64_t address) const;

    __aicore__ inline void EmitDirectC0Tile(const LocalTensor<float>& currentC, uint32_t m, uint32_t n,
                                            uint32_t cBufferIndex, uint32_t rowOffset);

    __aicore__ inline void ComputeTileC0(const MMConfig& config, const GlobalTensor<float>& a, uint32_t m, uint32_t n,
                                         uint32_t k, uint32_t rowOffset, const C0InputPanels& inputs);

    struct C0L1Panel {
        LocalTensor<float> a;
        LocalTensor<float> b;
        uint32_t channel;
    };

    __aicore__ inline C0L1Panel PrepareC0L1Panel(const MMConfig& config, const GlobalTensor<float>& a, uint32_t m,
                                                 uint32_t currentK, uint32_t gmStride, uint32_t offsetK,
                                                 uint32_t rowOffset, const C0InputPanels& inputs);

    __aicore__ inline void ComputeC0PacketPanel(const MMConfig& config, const GlobalTensor<float>& a, uint32_t m,
                                                uint32_t n, uint32_t k, uint32_t rowOffset,
                                                const C0InputPanels& inputs);

    __aicore__ inline void ProcessKRangeC0(const MMConfig& config, const LocalTensor<float>& currentC,
                                           const GlobalTensor<float>& a, uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t rowOffset, const C0InputPanels& inputs);

    __aicore__ inline void ProcessKRangeC1(const MMConfig& config, const LocalTensor<float>& currentC,
                                           const GlobalTensor<float>& a, uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t sharedBOffset, uint32_t hmixSlot, const GlobalTensor<float>& c,
                                           uint32_t cGmStride, bool atomicAdd, uint32_t cBufferIndex, bool splitKOutput,
                                           uint64_t partialPlaneElements);

    template <MhcPreMatmulStage STAGE>
    __aicore__ inline void ProcessL0KRange(const MMConfig& config, const LocalTensor<float>& currentC,
                                           const LocalTensor<float>& currentA1, const LocalTensor<float>& currentB1,
                                           uint32_t m, uint32_t n, uint32_t currentKL1, uint32_t aL1Rows,
                                           uint32_t bL1Rows, bool initC, bool unitSync, bool lastL1);

    __aicore__ inline void FinishTile(const GlobalTensor<float>& c, const LocalTensor<float>& currentC, uint32_t m,
                                      uint32_t n, uint32_t cGmStride, bool atomicAdd, uint32_t cBufferIndex,
                                      bool unitSync = false);

    __aicore__ inline void PreloadB1(const MMConfig& config, const GlobalTensor<float>& b, uint32_t n, uint32_t k,
                                     uint32_t bGmStride, uint32_t phiOffset);

    __aicore__ inline void CopyInL1Nz(const LocalTensor<float>& dst, const GlobalTensor<float>& src, uint32_t cols,
                                      uint32_t k, uint32_t gmStride, uint32_t colAlignment = BLOCK_CUBE);

    __aicore__ inline void CopyInA2(const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t m,
                                    uint32_t k, uint32_t sourceRows);

    __aicore__ inline void CopyInL0Trans(const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t cols,
                                         uint32_t k, uint32_t kL1);

    __aicore__ inline void Compute(const LocalTensor<float>& c, const LocalTensor<float>& a,
                                   const LocalTensor<float>& b, uint32_t m, uint32_t n, uint32_t k, bool initC,
                                   uint8_t unitFlag = 0);

    __aicore__ inline void CopyOut(const GlobalTensor<float>& dst, const LocalTensor<float>& src, uint32_t m,
                                   uint32_t n, uint32_t dstStride, uint8_t unitFlag = 0U);

    __aicore__ inline bool UseC0UnitFlag(uint32_t rows) const
    {
        return USE_HF32 && rows <= C0UbTileRows();
    }

    bool hmixCacheEnabled_{false};
    bool hmixTailScratch_{false};
    uint32_t hmixScratchOffset_{0};
    uint32_t hmixScratchRows_{MATMUL_WRITE_OFFSET_M};
    struct HmixCacheSlot {
        uint64_t address{0U};
        uint32_t panelRows{0U}; // 为零表示槽无效。
    };
    HmixCacheSlot hmixCacheSlots_[HMIX_CACHE_SLOT_COUNT]{};
    uint32_t hmixCachePitch_{0};
    uint32_t hmixCacheNext_{0};
    uint64_t phiAddress_{0};
    uint32_t phiColumns_{0};
    uint32_t phiWaveSlots_{0};
    uint32_t phiWaveTileElems_{0};
    uint64_t phiWaveValid_{0};
    TBuf<TPosition::A1> l1Buf_;
    LocalTensor<float> aL1Local_;
    LocalTensor<float> bL1Local_;
    LocalTensor<float> aL0Local_;
    LocalTensor<float> bL0Local_;
    LocalTensor<float> cL0Local_;
    uint32_t l1PingPongID_{0};
    uint32_t l0PingPongID_{0};
    uint32_t cl0PingPongID_{0};
    uint32_t maxBufferDepth_{0};
    uint32_t l1SingleBufferElems_{0};
    uint32_t l0ABSingleBufferElems_{0};
    uint32_t l0CSingleBufferElems_{0};
};

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::Init(TPipe* pipe, const MhcPreBackwardTilingData* tiling)
{
    maxBufferDepth_ = tiling->maxBufferDepth;
    l1SingleBufferElems_ = tiling->l1SingleBufferElems;
    hmixCachePitch_ = tiling->hmixCachePitch;
    hmixCacheEnabled_ = tiling->hmixCacheEnabled != 0U;
    hmixScratchRows_ = tiling->hmixScratchRows;
    hmixScratchOffset_ = tiling->hmixScratchOffsetElems;
    hmixTailScratch_ = hmixCacheEnabled_ && tiling->totalLength % BS_BLOCK_SIZE != 0U;
    phiWaveSlots_ = tiling->phiWaveSlots;
    phiWaveTileElems_ = tiling->phiWaveTileElems;
    l0ABSingleBufferElems_ = tiling->l0ABSingleBufferElems;
    l0CSingleBufferElems_ = tiling->l0CSingleBufferElems;
    pipe->InitBuffer(l1Buf_, tiling->l1UsedBytes);
    aL1Local_ = l1Buf_.Get<float>();
    bL1Local_ = aL1Local_[tiling->hmixPhiOffsetElems];
    InitCubeBuffers(tiling);
    InitEventTokens();
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::InitCubeBuffers(const MhcPreBackwardTilingData* tiling)
{
    aL0Local_ = LocalTensor<float>(TPosition::A2, 0, tiling->l0ABUsedBytes / sizeof(float));
    bL0Local_ = LocalTensor<float>(TPosition::B2, 0, tiling->l0ABUsedBytes / sizeof(float));
    cL0Local_ = LocalTensor<float>(TPosition::CO1, 0, tiling->l0CUsedBytes / sizeof(float));
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::InitEventTokens()
{
    for (uint32_t bufferIndex = 0; bufferIndex < maxBufferDepth_; ++bufferIndex) {
        SetFlag<HardEvent::MTE1_MTE2>(bufferIndex);
        SetFlag<HardEvent::M_MTE1>(CUBE_L0_EVENT_BASE + bufferIndex);
        SetFlag<HardEvent::FIX_M>(bufferIndex);
    }
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::ProcessC0(const MMConfig& config,
                                                                      const GlobalTensor<float>& a,
                                                                      const GlobalTensor<float>& b, uint32_t m,
                                                                      uint32_t n, uint32_t k, uint32_t bGmStride,
                                                                      bool reuseWaveA, uint32_t waveTile)
{
    const auto hmix = PrepareHmixCache(config, a, m, reuseWaveA);
    const C0InputPanels inputs{hmix, PreparePhiForC0(config, b, n, k, bGmStride, reuseWaveA, waveTile)};
    uint32_t tileM = config.baseM;
    if (hmixTailScratch_ && hmix.slot == INVALID_HMIX_SLOT && tileM > hmixScratchRows_) {
        tileM = hmixScratchRows_;
    }
    for (uint32_t row = 0U; row < m; row += tileM) {
        ComputeTileC0(config, a[row * k], Min(tileM, m - row), n, k, row, inputs);
    }
}

template <bool USE_HF32>
__aicore__ inline uint32_t MhcPreBackwardCubeCompute<USE_HF32>::FindHmixCacheSlot(uint64_t address) const
{
    // 同一次 tiling 中，BS 起点唯一确定有效行数和缓存面板行距。
    for (uint32_t slot = 0U; slot < HMIX_CACHE_SLOT_COUNT; ++slot) {
        const auto& tag = hmixCacheSlots_[slot];
        if (tag.panelRows != 0U && tag.address == address) {
            return slot;
        }
    }
    return INVALID_HMIX_SLOT;
}

template <bool USE_HF32>
__aicore__ inline typename MhcPreBackwardCubeCompute<USE_HF32>::HmixC0Access
MhcPreBackwardCubeCompute<USE_HF32>::PrepareHmixCache(const MMConfig& config, const GlobalTensor<float>& a,
                                                      uint32_t tokens, bool reuseAcrossNd)
{
    // HF32 仅在 BS 主序缓存短尾，避免挤掉下一 ND 块要读的整组。
    const bool cacheShortTail = USE_HF32 && reuseAcrossNd && tokens <= C0UbTileRows();
    if (!hmixCacheEnabled_ || (tokens != BS_BLOCK_SIZE && !cacheShortTail)) {
        return {};
    }
    const uint64_t address = reinterpret_cast<uint64_t>(a.GetPhyAddr());
    const uint32_t slot = FindHmixCacheSlot(address);
    if (slot != INVALID_HMIX_SLOT) {
        return {slot, false};
    }
    // 覆盖缓存前等待所有 L1 A 通道完成 LoadData。
    for (uint32_t channel = 0; channel < config.depthA1; ++channel) {
        WaitFlag<HardEvent::MTE1_MTE2>(channel);
    }
    SetFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    for (uint32_t channel = 0; channel < config.depthA1; ++channel) {
        SetFlag<HardEvent::MTE1_MTE2>(channel);
    }
    const uint32_t replacement = hmixCacheNext_++ % HMIX_CACHE_SLOT_COUNT;
    const uint32_t panelRows =
        cacheShortTail ? MhcPreBackwardUtils::CeilAlign(tokens, uint32_t(BLOCK_CUBE)) : config.baseM;
    hmixCacheSlots_[replacement] = {address, panelRows};
    return {replacement, true};
}

template <bool USE_HF32>
__aicore__ inline uint32_t MhcPreBackwardCubeCompute<USE_HF32>::PreparePhiForC0(const MMConfig& config,
                                                                                const GlobalTensor<float>& b,
                                                                                uint32_t n, uint32_t k,
                                                                                uint32_t bGmStride, bool reuseWaveA,
                                                                                uint32_t waveTile)
{
    const bool wavePhi = reuseWaveA && waveTile < phiWaveSlots_ && n <= config.baseN && k <= config.l1K;
    if (wavePhi) {
        const uint32_t phiOffset = waveTile * phiWaveTileElems_;
        const uint64_t mask = 1ULL << waveTile;
        if ((phiWaveValid_ & mask) == 0U) {
            PreloadB1(config, b, n, k, bGmStride, phiOffset);
            phiWaveValid_ |= mask;
        }
        phiColumns_ = 0U;
        return phiOffset;
    }

    const uint64_t phiAddress = reinterpret_cast<uint64_t>(b.GetPhyAddr());
    phiWaveValid_ = 0U;
    const bool fitsB1 = static_cast<uint64_t>(k) <= static_cast<uint64_t>(config.l1K) * config.depthB1;
    // K、GM 行距和 C0 的 L1 分片配置由同一次 tiling 固定，列宽为零表示单槽失效。
    const bool samePhi = phiColumns_ == n && phiAddress_ == phiAddress;
    if (!fitsB1 || !samePhi) {
        PreloadB1(config, b, n, k, bGmStride, 0U);
        phiAddress_ = phiAddress;
    }
    phiColumns_ = fitsB1 ? n : 0U;
    return 0U;
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::ProcessC1(
    const MMConfig& config, const GlobalTensor<float>& a, const GlobalTensor<float>& c, uint32_t m, uint32_t n,
    uint32_t k, uint32_t cGmStride, bool atomicAdd, uint32_t sharedBOffset, bool precisionPartials)
{
    // 缓存开启时，整组在 C1 读取前仍有效，未命中的尾组使用独立暂存。
    const uint32_t hmixSlot = FindHmixCacheSlot(reinterpret_cast<uint64_t>(a.GetPhyAddr()));
    const uint64_t partialPlaneElements = !USE_HF32 && precisionPartials ? uint64_t(m) * cGmStride : 0U;
    const uint32_t slot = cl0PingPongID_ % config.dbL0C;
    auto currentC = cL0Local_[slot * l0CSingleBufferElems_];
    WaitFlag<HardEvent::FIX_M>(slot);
    // FP32保留每个L1K分段的部分和；HF32整组BS累加后写回。
    const bool splitKOutput = !USE_HF32 && k > config.l1K;
    ProcessKRangeC1(config, currentC, a, m, n, k, sharedBOffset, hmixSlot, c, cGmStride, atomicAdd, slot, splitKOutput,
                    partialPlaneElements);
    if (!splitKOutput) {
        FinishTile(c, currentC, m, n, cGmStride, atomicAdd, slot);
    }
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::End()
{
    for (uint32_t bufferIndex = 0; bufferIndex < maxBufferDepth_; ++bufferIndex) {
        WaitFlag<HardEvent::MTE1_MTE2>(bufferIndex);
        WaitFlag<HardEvent::M_MTE1>(CUBE_L0_EVENT_BASE + bufferIndex);
        WaitFlag<HardEvent::FIX_M>(bufferIndex);
    }
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::ComputeTileC0(const MMConfig& config,
                                                                          const GlobalTensor<float>& a, uint32_t m,
                                                                          uint32_t n, uint32_t k, uint32_t rowOffset,
                                                                          const C0InputPanels& inputs)
{
    if (m > C0UbTileRows() && k <= config.l1K) {
        ComputeC0PacketPanel(config, a, m, n, k, rowOffset, inputs);
        return;
    }
    const uint32_t slot = cl0PingPongID_ % config.dbL0C;
    auto currentC = cL0Local_[slot * l0CSingleBufferElems_];
    WaitFlag<HardEvent::FIX_M>(slot);
    ProcessKRangeC0(config, currentC, a, m, n, k, rowOffset, inputs);
    EmitDirectC0Tile(currentC, MhcPreBackwardUtils::CeilAlign(m, DIRECT_TOKEN_ALIGNMENT), n, slot, rowOffset);
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::EmitDirectC0Tile(const LocalTensor<float>& currentC,
                                                                             uint32_t m, uint32_t n,
                                                                             uint32_t cBufferIndex, uint32_t rowOffset)
{
    const bool unitSync = UseC0UnitFlag(m);
    if (!unitSync) {
        SetFlag<HardEvent::M_FIX>(cBufferIndex);
        WaitFlag<HardEvent::M_FIX>(cBufferIndex);
    }
    const uint32_t tileRows = C0UbTileRows();
    const uint32_t firstSlot = (rowOffset / tileRows) % C0_UB_SLOT_COUNT;
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p;
    p.nSize = n;
    p.mSize = tileRows;
    p.srcStride = MhcPreBackwardUtils::CeilAlign<uint64_t>(m, BLOCK_CUBE);
    p.dstStride = n;
    p.dualDstCtl = static_cast<uint8_t>(McgShfMode::DUAL_DST_SPLIT_M);
    p.subBlockId = 0;
    p.quantPre = QuantMode_t::NoQuant;
    p.unitFlag = unitSync ? 3U : 0U;
    p.params.ndNum = 1;
    p.params.srcNdStride = 0;
    p.params.dstNdStride = 0;
    for (uint32_t packet = 0U; packet < CeilDiv(m, tileRows); ++packet) {
        p.mSize = Min(tileRows, m - packet * tileRows);
        const uint32_t slot = (firstSlot + packet) % C0_UB_SLOT_COUNT;
        C0WaitFreeSlot<PIPE_FIX>(slot);
        LocalTensor<float> dst(TPosition::VECIN, C0UbSlotOffset(slot), C0UbSlotBytes() / sizeof(float));
        Fixpipe<float, float, C0_ROW_MAJOR_UB>(dst, currentC[packet * tileRows * BLOCK_CUBE], p);
        C0PublishReady<PIPE_FIX>();
    }
    SetFlag<HardEvent::FIX_M>(cBufferIndex);
    ++cl0PingPongID_;
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::FinishTile(const GlobalTensor<float>& c,
                                                                       const LocalTensor<float>& currentC, uint32_t m,
                                                                       uint32_t n, uint32_t cGmStride, bool atomicAdd,
                                                                       uint32_t cBufferIndex, bool unitSync)
{
    if (!unitSync) {
        SetFlag<HardEvent::M_FIX>(cBufferIndex);
        WaitFlag<HardEvent::M_FIX>(cBufferIndex);
    }
    if (atomicAdd) {
        // 后续C1分段写同一gradPhi前仅等待上一条Fixpipe完成，固定AtomicAdd顺序；
        // 等待发生在当前MMAD结束后，继续保留L0C双槽和MMAD/Fixpipe重叠。
        PipeBarrier<PIPE_FIX>();
        SetAtomicAdd<float>();
    }
    CopyOut(c, currentC, m, n, cGmStride, unitSync ? 3U : 0U);
    if (atomicAdd) {
        SetAtomicNone();
    }
    SetFlag<HardEvent::FIX_M>(cBufferIndex);
    ++cl0PingPongID_;
}

template <bool USE_HF32>
__aicore__ inline typename MhcPreBackwardCubeCompute<USE_HF32>::C0L1Panel
MhcPreBackwardCubeCompute<USE_HF32>::PrepareC0L1Panel(const MMConfig& config, const GlobalTensor<float>& a, uint32_t m,
                                                      uint32_t currentK, uint32_t gmStride, uint32_t offsetK,
                                                      uint32_t rowOffset, const C0InputPanels& inputs)
{
    const auto& hmix = inputs.hmix;
    const bool cached = hmix.slot != INVALID_HMIX_SLOT;
    const bool scratchInput = hmixTailScratch_ && !cached;
    // 单临时面板的所有K片固定使用事件通道0，避免切换通道导致过早覆盖。
    uint32_t l1BufferIndex = scratchInput ? 0U : (offsetK / config.l1K) % config.depthA1;
    const uint32_t aOffset = scratchInput ? hmixScratchOffset_ : l1BufferIndex * l1SingleBufferElems_;
    LocalTensor<float> currentA1 = aL1Local_[aOffset];
    LocalTensor<float> currentB1 = bL1Local_[inputs.phiOffset + l1BufferIndex * l1SingleBufferElems_];

    WaitFlag<HardEvent::MTE1_MTE2>(l1BufferIndex);
    if (cached) {
        currentA1 = aL1Local_[(hmix.slot * BS_BLOCK_SIZE + rowOffset) * hmixCachePitch_];
    }
    if (hmix.needsLoad) {
        const uint32_t colAlignment = cached ? BLOCK_CUBE : AuxGetC0Size<float>();
        CopyInL1Nz(currentA1, a[offsetK], currentK, m, gmStride, colAlignment);
        SetFlag<HardEvent::MTE2_MTE1>(l1BufferIndex);
        WaitFlag<HardEvent::MTE2_MTE1>(l1BufferIndex);
    }
    return {currentA1, currentB1, l1BufferIndex};
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::ComputeC0PacketPanel(const MMConfig& config,
                                                                                 const GlobalTensor<float>& a,
                                                                                 uint32_t m, uint32_t n, uint32_t k,
                                                                                 uint32_t rowOffset,
                                                                                 const C0InputPanels& inputs)
{
    const auto panel = PrepareC0L1Panel(config, a, m, k, k, 0U, rowOffset, inputs);
    const uint32_t physicalRows = MhcPreBackwardUtils::CeilAlign(m, DIRECT_TOKEN_ALIGNMENT);
    for (uint32_t row = 0U; row < physicalRows; row += C0UbTileRows()) {
        const uint32_t rows = Min(C0UbTileRows(), physicalRows - row);
        const uint32_t slot = cl0PingPongID_ % config.dbL0C;
        auto currentC = cL0Local_[slot * l0CSingleBufferElems_];
        WaitFlag<HardEvent::FIX_M>(slot);
        // A1保留面板物理行距，A2只打包当前发布包。
        ProcessL0KRange<MhcPreMatmulStage::C0>(config, currentC, panel.a[row * AuxGetC0Size<float>()], panel.b, rows, n,
                                               k, physicalRows, k, true, UseC0UnitFlag(rows), true);
        EmitDirectC0Tile(currentC, rows, n, slot, rowOffset + row);
    }
    SetFlag<HardEvent::MTE1_MTE2>(panel.channel);
    ++l1PingPongID_;
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::ProcessKRangeC0(const MMConfig& config,
                                                                            const LocalTensor<float>& currentC,
                                                                            const GlobalTensor<float>& a, uint32_t m,
                                                                            uint32_t n, uint32_t k, uint32_t rowOffset,
                                                                            const C0InputPanels& inputs)
{
    uint32_t l1K = config.l1K;
    for (uint32_t offsetKL1 = 0; offsetKL1 < k; offsetKL1 += l1K) {
        uint32_t remainKL1 = k - offsetKL1;
        uint32_t currentKL1 = remainKL1 < l1K ? remainKL1 : l1K;
        const auto panel = PrepareC0L1Panel(config, a, m, currentKL1, k, offsetKL1, rowOffset, inputs);
        // FP32 分行写回使用 M_FIX；其他直达 UB 路径使用 unitFlag。
        // CopyInA1仅读取m个有效行并清零对齐行；Fixpipe将偶数物理行均分给两个AIV。
        const uint32_t computeM = MhcPreBackwardUtils::CeilAlign(m, DIRECT_TOKEN_ALIGNMENT);
        ProcessL0KRange<MhcPreMatmulStage::C0>(config, currentC, panel.a, panel.b, computeM, n, currentKL1, computeM,
                                               currentKL1, offsetKL1 == 0U, UseC0UnitFlag(computeM),
                                               offsetKL1 + currentKL1 == k);

        SetFlag<HardEvent::MTE1_MTE2>(panel.channel);
        ++l1PingPongID_;
    }
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::ProcessKRangeC1(
    const MMConfig& config, const LocalTensor<float>& currentC, const GlobalTensor<float>& a, uint32_t m, uint32_t n,
    uint32_t k, uint32_t sharedBOffset, uint32_t hmixSlot, const GlobalTensor<float>& c, uint32_t cGmStride,
    bool atomicAdd, uint32_t cBufferIndex, bool splitKOutput, uint64_t partialPlaneElements)
{
    const uint32_t l1K = config.l1K;
    const uint32_t publishedRows = MATMUL_WRITE_OFFSET_M;
    const uint32_t nzBlock = AuxGetC0Size<float>();
    const bool cachedHmix = hmixSlot != INVALID_HMIX_SLOT;
    const uint32_t cacheRows = cachedHmix ? hmixCacheSlots_[hmixSlot].panelRows : 0U;
    const bool scratchInput = hmixTailScratch_ && !cachedHmix;
    // 24 行对应四头融合宽度 N*(N+2)，单元标志只用于已验证的完整组双缓冲写出。
    const bool unitSync = !USE_HF32 && splitKOutput && partialPlaneElements == 0U && m == 24U && k == BS_BLOCK_SIZE &&
                          config.dbL0C == DOUBLE_BUFFER;
    for (uint32_t offsetKL1 = 0; offsetKL1 < k; offsetKL1 += l1K) {
        if (offsetKL1 % publishedRows == 0U) {
            CrossCoreWaitFlag(CROSS_CORE_WAIT_FLAG_C1);
        }
        const uint32_t currentKL1 = Min(k - offsetKL1, l1K);
        const uint32_t l1BufferIndex = scratchInput ? 0U : l1PingPongID_ % config.depthA1;
        const uint32_t bOffset =
            (offsetKL1 / publishedRows) * publishedRows * ND_BLOCK_SIZE + (offsetKL1 % publishedRows) * nzBlock;
        const uint32_t bSpan = ((n + nzBlock - 1U) / nzBlock - 1U) * publishedRows * nzBlock + currentKL1 * nzBlock;
        LocalTensor<float> currentB1(TPosition::A1, sharedBOffset + bOffset * sizeof(float), bSpan);

        LocalTensor<float> currentA1;
        if (cachedHmix) {
            // 命中时按 C0 面板的物理行距读取。
            const uint32_t cacheOffset =
                (offsetKL1 / cacheRows) * cacheRows * hmixCachePitch_ + (offsetKL1 % cacheRows) * nzBlock;
            currentA1 = aL1Local_[hmixSlot * BS_BLOCK_SIZE * hmixCachePitch_ + cacheOffset];
        } else {
            const uint32_t aOffset = scratchInput ? hmixScratchOffset_ : l1BufferIndex * l1SingleBufferElems_;
            currentA1 = aL1Local_[aOffset];
            WaitFlag<HardEvent::MTE1_MTE2>(l1BufferIndex);
            CopyInL1Nz(currentA1, a[offsetKL1 * m], m, currentKL1, m);
            SetFlag<HardEvent::MTE2_MTE1>(l1BufferIndex);
            WaitFlag<HardEvent::MTE2_MTE1>(l1BufferIndex);
        }

        uint32_t partialSlot = cBufferIndex;
        LocalTensor<float> partialC = currentC;
        if (splitKOutput && offsetKL1 != 0U) {
            partialSlot = cl0PingPongID_ % config.dbL0C;
            partialC = cL0Local_[partialSlot * l0CSingleBufferElems_];
            WaitFlag<HardEvent::FIX_M>(partialSlot);
        }
        ProcessL0KRange<MhcPreMatmulStage::C1>(config, partialC, currentA1, currentB1, m, n, currentKL1,
                                               cachedHmix ? cacheRows : currentKL1, publishedRows,
                                               splitKOutput || offsetKL1 == 0U, unitSync, unitSync);
        if ((offsetKL1 + currentKL1) % publishedRows == 0U || offsetKL1 + currentKL1 == k) {
            // 该 L1 分片的所有 LoadData 读取都已在 MTE1 上发出。
            // 生产者获准覆盖该分片后，MMAD 仍可继续执行。
            C1PublishSliceFree<PIPE_MTE1>(offsetKL1 / publishedRows);
        }

        if (!cachedHmix) {
            SetFlag<HardEvent::MTE1_MTE2>(l1BufferIndex);
        }
        if (splitKOutput) {
            if (partialPlaneElements != 0U) {
                FinishTile(c[(offsetKL1 / l1K) * partialPlaneElements], partialC, m, n, cGmStride, false, partialSlot);
            } else {
                FinishTile(c, partialC, m, n, cGmStride, atomicAdd || offsetKL1 != 0U, partialSlot, unitSync);
            }
        }
        ++l1PingPongID_;
    }
}

template <bool USE_HF32>
template <MhcPreMatmulStage STAGE>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::ProcessL0KRange(
    const MMConfig& config, const LocalTensor<float>& currentC, const LocalTensor<float>& currentA1,
    const LocalTensor<float>& currentB1, uint32_t m, uint32_t n, uint32_t currentKL1, uint32_t aL1Rows,
    uint32_t bL1Rows, bool initC, bool unitSync, bool lastL1)
{
    uint32_t baseK = config.baseK;
    uint32_t l0Depth = config.dbL0A;
    for (uint32_t offsetKL0 = 0; offsetKL0 < currentKL1; offsetKL0 += baseK) {
        uint32_t remainKL0 = currentKL1 - offsetKL0;
        uint32_t currentKL0 = remainKL0 < baseK ? remainKL0 : baseK;
        uint32_t l0BufferIndex = l0PingPongID_ % l0Depth;
        uint32_t l0Offset = l0BufferIndex * l0ABSingleBufferElems_;
        LocalTensor<float> currentA2 = aL0Local_[l0Offset];
        LocalTensor<float> currentB2 = bL0Local_[l0Offset];

        WaitFlag<HardEvent::M_MTE1>(CUBE_L0_EVENT_BASE + l0BufferIndex);
        if constexpr (STAGE == MhcPreMatmulStage::C1) {
            CopyInL0Trans(currentA2, currentA1[offsetKL0 * AuxGetC0Size<float>()], m, currentKL0, aL1Rows);
        } else {
            CopyInA2(currentA2, currentA1[offsetKL0 * MhcPreBackwardUtils::CeilAlign<uint64_t>(aL1Rows, BLOCK_CUBE)], m,
                     currentKL0, aL1Rows);
        }
        CopyInL0Trans(currentB2, currentB1[offsetKL0 * AuxGetC0Size<float>()], n, currentKL0, bL1Rows);
        SetFlag<HardEvent::MTE1_M>(l0BufferIndex);
        WaitFlag<HardEvent::MTE1_M>(l0BufferIndex);

        uint8_t unitFlag = unitSync ? (lastL1 && offsetKL0 + currentKL0 == currentKL1 ? 3U : 2U) : 0U;
        Compute(currentC, currentA2, currentB2, m, n, currentKL0, initC && offsetKL0 == 0U, unitFlag);
        SetFlag<HardEvent::M_MTE1>(CUBE_L0_EVENT_BASE + l0BufferIndex);
        ++l0PingPongID_;
    }
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::PreloadB1(const MMConfig& config,
                                                                      const GlobalTensor<float>& b, uint32_t n,
                                                                      uint32_t k, uint32_t bGmStride,
                                                                      uint32_t phiOffset)
{
    for (uint32_t offsetKL1 = 0; offsetKL1 < k; offsetKL1 += config.l1K) {
        uint32_t remainKL1 = k - offsetKL1;
        uint32_t currentKL1 = remainKL1 < config.l1K ? remainKL1 : config.l1K;
        uint32_t l1BufferIndex = (offsetKL1 / config.l1K) % config.depthB1;
        LocalTensor<float> currentB1 = bL1Local_[phiOffset + l1BufferIndex * l1SingleBufferElems_];

        WaitFlag<HardEvent::MTE1_MTE2>(l1BufferIndex);
        CopyInL1Nz(currentB1, b[offsetKL1 * bGmStride], n, currentKL1, bGmStride);
        SetFlag<HardEvent::MTE2_MTE1>(l1BufferIndex);
        WaitFlag<HardEvent::MTE2_MTE1>(l1BufferIndex);
        SetFlag<HardEvent::MTE1_MTE2>(l1BufferIndex);
    }
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::CopyInL1Nz(const LocalTensor<float>& dst,
                                                                       const GlobalTensor<float>& src, uint32_t cols,
                                                                       uint32_t k, uint32_t gmStride,
                                                                       uint32_t colAlignment)
{
    uint32_t alignedCols = MhcPreBackwardUtils::CeilAlign<uint64_t>(cols, colAlignment);
    uint32_t alignedK = MhcPreBackwardUtils::CeilAlign<uint64_t>(k, BLOCK_CUBE);
    constexpr uint32_t NZ_C0 = CUBE_BLOCK_BYTES / sizeof(float);
    if (alignedCols == cols && alignedK != k) {
        InitConstValueParams<float> padding(static_cast<uint16_t>(cols / NZ_C0), static_cast<uint16_t>(alignedK - k),
                                            static_cast<uint16_t>(k), 0.0f);
        Fill(dst[k * NZ_C0], padding);
        PipeBarrier<PIPE_MTE2>();
    } else if (alignedK == k && cols % NZ_C0 == 0U && alignedCols != cols) {
        const uint16_t blocks = static_cast<uint16_t>((alignedCols - cols) * alignedK / NZ_C0);
        InitConstValueParams<float> padding(1, blocks, 0, 0.0f);
        InitConstValue(dst[cols * alignedK], padding);
        PipeBarrier<PIPE_MTE2>();
    } else if (alignedCols != cols || alignedK != k) {
        uint16_t blockNum = static_cast<uint16_t>(alignedCols * alignedK * sizeof(float) / CUBE_BLOCK_BYTES);
        InitConstValueParams<float> zeroParams(1, blockNum, 0, 0.0f);
        InitConstValue(dst, zeroParams);
        PipeBarrier<PIPE_MTE2>();
    }
    Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = k;
    p.dValue = cols;
    p.srcNdMatrixStride = 1;
    p.srcDValue = gmStride;
    p.dstNzC0Stride = alignedK;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 1;
    DataCopy(dst, src, p);
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::CopyInA2(const LocalTensor<float>& dst,
                                                                     const LocalTensor<float>& src, uint32_t m,
                                                                     uint32_t k, uint32_t sourceRows)
{
    LoadData2DParamsV2 p;
    p.mStartPosition = 0;
    p.kStartPosition = 0;
    p.mStep = MhcPreBackwardUtils::CeilDiv<uint64_t>(m, BLOCK_CUBE);
    p.kStep = MhcPreBackwardUtils::CeilDiv<uint64_t>(k, AuxGetC0Size<float>());
    p.srcStride = MhcPreBackwardUtils::CeilDiv<uint64_t>(sourceRows, BLOCK_CUBE);
    p.dstStride = p.mStep;
    p.ifTranspose = false;
    LoadData<float>(dst, src, p);
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::CopyInL0Trans(const LocalTensor<float>& dst,
                                                                          const LocalTensor<float>& src, uint32_t cols,
                                                                          uint32_t k, uint32_t kL1)
{
    LoadData2DParamsV2 p;
    p.mStartPosition = 0;
    p.kStartPosition = 0;
    p.mStep = MhcPreBackwardUtils::CeilDiv<uint64_t>(k, BLOCK_CUBE);
    p.kStep = MhcPreBackwardUtils::CeilDiv<uint64_t>(cols, BLOCK_CUBE) * NUMBER_TWO;
    p.dstStride = p.kStep >> 1U;
    p.srcStride = MhcPreBackwardUtils::CeilDiv<uint64_t>(kL1, BLOCK_CUBE);
    p.ifTranspose = true;
    LoadData<float>(dst, src, p);
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::Compute(const LocalTensor<float>& c,
                                                                    const LocalTensor<float>& a,
                                                                    const LocalTensor<float>& b, uint32_t m, uint32_t n,
                                                                    uint32_t k, bool initC, uint8_t unitFlag)
{
    MmadParams p;
    p.m = m;
    p.n = n;
    p.k = k;
    p.disableGemv = true;
    p.cmatrixInitVal = initC;
    p.cmatrixSource = false;
    // 使用 unitFlag 时，中间 K 使用 2，分片最终累加使用 3。
    p.unitFlag = unitFlag;
    Mmad(c, a, b, p);
}

template <bool USE_HF32>
__aicore__ inline void MhcPreBackwardCubeCompute<USE_HF32>::CopyOut(const GlobalTensor<float>& dst,
                                                                    const LocalTensor<float>& src, uint32_t m,
                                                                    uint32_t n, uint32_t dstStride, uint8_t unitFlag)
{
    DataCopyCO12DstParams p;
    p.nSize = n;
    p.mSize = m;
    p.dstStride = dstStride;
    p.srcStride = MhcPreBackwardUtils::CeilAlign<uint64_t>(m, BLOCK_CUBE);
    p.quantPre = QuantMode_t::NoQuant;
    p.nz2ndEn = true;
    p.unitFlag = unitFlag;
    SetFixpipeNz2ndFlag(1, 1, 1);
    DataCopy(dst, src, p);
}

} // namespace MhcPreBackward
#endif
