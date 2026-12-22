/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ARCH35_CHUNK_KDA_FWD_PREPARE_CUBE_H
#define ARCH35_CHUNK_KDA_FWD_PREPARE_CUBE_H

#include <cstdint>
#include "kernel_operator.h"

#include "chunk_kda_fwd_prepare_policy.h"
#include "../../chunk_kda_fwd_struct.h"
#include "chunk_kda_fwd_prepare_utils.h"

namespace KdaPrepare::Arch35 {

template <AscendC::TPosition Position>
class PrepareBuffer {
public:
    __aicore__ inline void Init(AscendC::TPipe& pipe, uint32_t bytes)
    {
        pipe.InitBuffer(storage_, bytes);
    }

    template <typename T>
    __aicore__ inline AscendC::LocalTensor<T> GetBufferByByte(uint32_t offset)
    {
        return storage_.template Get<uint8_t>()[offset].template ReinterpretCast<T>();
    }

private:
    AscendC::TBuf<Position> storage_;
};

// The pipeline owns this phase's TPipe. Do not construct a nested pipe, which
// would replace the block-local GetTPipePtr() target before this phase retires.
// Address spaces and capacities include the AIC view of the peer UB used
// by Fixpipe. Stage buffers use fixed byte offsets within these allocations.
struct PrepareResource {
    PrepareBuffer<AscendC::TPosition::A1> l1Buf;
    PrepareBuffer<AscendC::TPosition::A2> l0ABuf;
    PrepareBuffer<AscendC::TPosition::B2> l0BBuf;
    PrepareBuffer<AscendC::TPosition::CO1> l0CBuf;
    PrepareBuffer<AscendC::TPosition::VECCALC> ubBuf;

    __aicore__ inline void Init(AscendC::TPipe& pipe, const PrepareRuntimeTiling& tiling)
    {
        l1Buf.Init(pipe, tiling.l1Size);
        l0ABuf.Init(pipe, tiling.l0ASize);
        l0BBuf.Init(pipe, tiling.l0BSize);
        l0CBuf.Init(pipe, tiling.l0CSize);
        ubBuf.Init(pipe, tiling.ubSize);
    }
};

constexpr AscendC::FixpipeConfig kFixpipeRowMajorUb = {AscendC::CO2Layout::ROW_MAJOR, true};
constexpr AscendC::FixpipeConfig kFixpipeNzL1 = {AscendC::CO2Layout::NZ, false};

template <typename CompilePolicy>
class ChunkKdaFwdPrepareCube {
public:
    __aicore__ inline void Init(const PrepareKernelArgs& args, AscendC::TPipe& pipe)
    {
        resource_.Init(pipe, args.tiling);
        args_ = args;
        workgroup_ = WorkgroupId();
        akkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.akk));
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.w));
        uGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args.u));
    }

    __aicore__ inline void Process()
    {
        WorkgroupTaskRange taskRange = MakeWorkgroupTaskRange(args_, workgroup_);
        ChunkRange chunk{};
        uint32_t headBegin = 0;
        uint32_t headEnd = 0;
        while (NextWorkgroupChunkHeadRange(args_, taskRange, chunk, headBegin, headEnd)) {
            ProcessChunkHeadRange(chunk, headBegin, headEnd);
        }
    }

private:
    __aicore__ inline void ProcessChunkHeadRange(const ChunkRange& chunk, uint32_t headBegin, uint32_t headEnd)
    {
        // AIC 视角下四个 local head 的固定核间编号。AIV1 的本地编号 N
        // 在 AIC 侧映射为 16+N（ready 0/1→16/17，下同）。
        // AIC→AIV 方向有三条通道，每条只服务一个消费者 stage
        // （同一旗号的 wait 只在一条 pipe 上，保证信用 FIFO）：
        //   free 4/5            C7 之后槽位可复用 → V0
        //   scoreReady 2/3      C2 写完 raw Aqk/Akk → V3
        //   payloadRepurpose 6/7 C4 读完 payload → V6
        constexpr uint16_t kAivToAicPayloadReadyFlagId[4] = {0, 1, 16, 17};
        constexpr uint16_t kAicToAivSlotReusableFlagId[4] = {4, 5, 20, 21};
        constexpr uint16_t kAicToAivScoreReadyFlagId[4] = {2, 3, 18, 19};
        constexpr uint16_t kAicToAivPayloadRepurposeFlagId[4] = {6, 7, 22, 23};
        for (uint32_t groupBegin = headBegin; groupBegin < headEnd;) {
            uint32_t activeHeads = headEnd - groupBegin;
            if (activeHeads > Shape::kHeadsPerGroup) {
                activeHeads = Shape::kHeadsPerGroup;
            }
            // free[localHead] 初始只发布一次。以后每一组的 V0 会消费
            // 上一组 C7 发布的 free，不能在组首重复 set 同一个计数器。
            for (uint32_t localHead = 0; localHead < Shape::kHeadsPerGroup; ++localHead) {
                if (localHead >= activeHeads || freeInitialized_[localHead]) {
                    continue;
                }
                AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(kAicToAivSlotReusableFlagId[localHead]);
                freeInitialized_[localHead] = true;
            }

            // C2：逐 HEAD 等 V1 的 72 KiB 分数操作数。一次装入 L1 后，
            // 尾块只提交有效 sub-chunk 的 32x128 @ 128xN MMAD。
            for (uint32_t localHead = 0; localHead < Shape::kHeadsPerGroup; ++localHead) {
                if (localHead >= activeHeads) {
                    continue;
                }
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(kAivToAicPayloadReadyFlagId[localHead]);
                StageComputeRawBandScores(chunk, localHead);
                // C2 完成：raw Aqk/Akk 已写回、V1 payload 不再被读 → 通知 V3。
                AscendC::CrossCoreSetFlag<0x4, PIPE_FIX>(kAicToAivScoreReadyFlagId[localHead]);
            }

            // 先为所有有效 HEAD 提交 Schur 中间项 T = (-X1) * B，再统一提交 X10 = T * X0。
            // 若逐 HEAD 交替提交，MTE1 会等待同 HEAD 的 Fixpipe 写完 T 并阻塞后续 HEAD；
            // 两轮提交允许下一 HEAD 的 MTE1/MMAD 与上一 HEAD 的 Fixpipe 排空重叠。
            for (uint32_t localHead = 0; localHead < Shape::kHeadsPerGroup; ++localHead) {
                if (localHead >= activeHeads) {
                    continue;
                }
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(kAivToAicPayloadReadyFlagId[localHead]);
                const uint32_t valueHead = groupBegin + localHead;
                StageComputeSchurIntermediate(chunk, valueHead, localHead, kAicToAivPayloadRepurposeFlagId[localHead]);
            }
            for (uint32_t localHead = 0; localHead < Shape::kHeadsPerGroup; ++localHead) {
                if (localHead >= activeHeads) {
                    continue;
                }
                const uint32_t valueHead = groupBegin + localHead;
                StageFinishBlockInverse(chunk, valueHead, localHead);
            }

            // 计算 WY 因子 W = Akk * R^K 与 U = Akk * (R^{V,hi} + R^{V,lo})，最后归还槽位。
            for (uint32_t localHead = 0; localHead < Shape::kHeadsPerGroup; ++localHead) {
                if (localHead >= activeHeads) {
                    continue;
                }
                const uint32_t valueHead = groupBegin + localHead;
                AscendC::CrossCoreWaitFlag<0x4, PIPE_MTE2>(kAivToAicPayloadReadyFlagId[localHead]);
                StageComputeWYFactors(chunk, valueHead, localHead, kAicToAivSlotReusableFlagId[localHead]);
            }
            groupBegin += activeHeads;
        }
    }

    // Stage (Cube): Banded raw Gram products S^{qk}_b = Q^+_b (K^-_b)^T and S^{kk}_b = K^+_b (K^-_b)^T.
    __aicore__ inline void StageComputeRawBandScores(const ChunkRange& chunk, uint32_t localHead)
    {
        const int64_t slot = WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride);
        const uint32_t lane = L1::kHeadLane[localHead];
        const uint8_t l1Mutex = static_cast<uint8_t>(localHead); // 0..3
        const uint8_t operandMutex = 4;
        const uint8_t l0cMutex = static_cast<uint8_t>(5 + localHead); // 5..8
        const uint8_t ownerAiv = static_cast<uint8_t>(localHead / 2);
        const uint32_t localSlot = localHead % 2;
        const uint32_t l0cLane = localHead * 64 * 1024;

        AscendC::GlobalTensor<InputT> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kPayload));
        // 每个矩阵直接绑定自己的 L1 字节基址，避免元素偏移与
        // LOAD_L1_2D 的地址编码单位混用。
        auto qPlusL1 = resource_.l1Buf.template GetBufferByByte<InputT>(lane + ScorePayload::kQPlus);
        auto kPlusL1 = resource_.l1Buf.template GetBufferByByte<InputT>(lane + ScorePayload::kKPlus);

        // Stage 入口把 Qplus、Kplus 和四个 Kminus 前缀一次性搬完，共 72 KiB。
        // 这里的 DataCopy 是 GM(ND)->L1(NZ)，后面的四次 MMAD 不再读 GM。
        AscendC::Mutex::Lock<PIPE_MTE2>(l1Mutex);
        AscendC::Nd2NzParams qkCopy{};
        qkCopy.ndNum = 1;
        qkCopy.nValue = Shape::kChunkRows;
        qkCopy.dValue = Shape::kHeadDim;
        qkCopy.srcDValue = Shape::kHeadDim;
        qkCopy.srcNdMatrixStride = 0;
        qkCopy.dstNzNStride = 1;
        qkCopy.dstNzC0Stride = Shape::kChunkRows;
        qkCopy.dstNzMatrixStride = 0;
        // BF16 zN 的 C0 为 16，dstNzC0Stride 以元素计，取常驻矩阵的 M。
        AscendC::DataCopy(qPlusL1, payload[ScorePayload::kQPlus / sizeof(InputT)], qkCopy);
        AscendC::DataCopy(kPlusL1, payload[ScorePayload::kKPlus / sizeof(InputT)], qkCopy);
        for (uint32_t s = 0; s < Shape::kSubChunkCount; ++s) {
            AscendC::Nd2NzParams prefixCopy = qkCopy;
            prefixCopy.nValue = Shape::kPrefixRows[s];
            prefixCopy.dstNzC0Stride = Shape::kPrefixRows[s];
            auto kMinusL1 = resource_.l1Buf.template GetBufferByByte<InputT>(lane + ScorePayload::kKMinus[s]);
            AscendC::DataCopy(kMinusL1, payload[ScorePayload::kKMinus[s] / sizeof(InputT)], prefixCopy);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(l1Mutex);

        auto qkL0 = resource_.l0ABuf.template GetBufferByByte<InputT>(0);
        auto kPlusL0 = resource_.l0ABuf.template GetBufferByByte<InputT>(Shape::kSubChunkRows * 16 * sizeof(InputT));
        auto kMinusL0 = resource_.l0BBuf.template GetBufferByByte<InputT>(0);
        // Ascend950 提供 256 KiB L0C。四个 HEAD 各占一条 64 KiB 通道，
        // 与 Mutex 5..8/9..12 一一对应，独立流水不共享物理地址。
        auto rawL0c = resource_.l0CBuf.template GetBufferByByte<float>(l0cLane);
        uint32_t stackedElements = 0;
        const uint32_t active = CeilDiv(chunk.validRows, Shape::kSubChunkRows);
        for (uint32_t s = 0; s < active; ++s) {
            const uint32_t n = Shape::kPrefixRows[s];

            AscendC::Mutex::Lock<PIPE_MTE1>(l1Mutex);
            AscendC::Mutex::Lock<PIPE_MTE1>(operandMutex);
            AscendC::LoadData2DParamsV2 loadQ{};
            loadQ.mStartPosition = s;
            loadQ.kStartPosition = 0;
            loadQ.mStep = 1;
            loadQ.kStep = Shape::kHeadDim / Shape::kFractalSize;
            loadQ.srcStride = Shape::kChunkRows / Shape::kFractalSize;
            loadQ.dstStride = Shape::kStackedGramCount;
            loadQ.ifTranspose = false;
            loadQ.sid = 0;
            AscendC::LoadData(qkL0, qPlusL1, loadQ);
            // Ascend950 的 L0A 为 zN。每个 K 分形内先放 Qplus 的 16 行，
            // 再放 Kplus 的 16 行，因此第二个起点只偏移一个分形。
            AscendC::LoadData(kPlusL0, kPlusL1, loadQ);

            AscendC::LoadData2DParamsV2 loadKMinus{};
            loadKMinus.mStartPosition = 0;
            loadKMinus.kStartPosition = 0;
            loadKMinus.mStep = n / Shape::kFractalSize;
            loadKMinus.kStep = Shape::kHeadDim / Shape::kFractalSize;
            loadKMinus.srcStride = n / Shape::kFractalSize;
            loadKMinus.dstStride = n / Shape::kFractalSize;
            loadKMinus.ifTranspose = false;
            loadKMinus.sid = 0;
            // L1 中的源是 [n,128] NZ。作为 B 矩阵时，非转置加载会按
            // [n,k] 解释为数学上的 [k,n]，与 Qplus @ Kminus^T 一致。
            auto kMinusL1 = resource_.l1Buf.template GetBufferByByte<InputT>(lane + ScorePayload::kKMinus[s]);
            AscendC::LoadData(kMinusL0, kMinusL1, loadKMinus);
            AscendC::Mutex::Unlock<PIPE_MTE1>(operandMutex);
            AscendC::Mutex::Unlock<PIPE_MTE1>(l1Mutex);

            AscendC::Mutex::Lock<PIPE_M>(operandMutex);
            AscendC::Mutex::Lock<PIPE_M>(l0cMutex);
            AscendC::MmadParams mmad{};
            mmad.m = Shape::kStackedGramCount * Shape::kSubChunkRows;
            mmad.n = n;
            mmad.k = Shape::kHeadDim;
            mmad.cmatrixInitVal = true;
            mmad.cmatrixSource = false;
            mmad.unitFlag = 0;
            // 一次 API 提交包含两个数学乘积：
            // 上 16 行 Qplus_s@Kminus_s^T，下 16 行 Kplus_s@Kminus_s^T。
            AscendC::Mmad(rawL0c, qkL0, kMinusL0, mmad);
            AscendC::Mutex::Unlock<PIPE_M>(l0cMutex);
            AscendC::Mutex::Unlock<PIPE_M>(operandMutex);

            AscendC::Mutex::Lock<PIPE_FIX>(l0cMutex);
            AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> fix{};
            fix.nSize = n;
            fix.mSize = Shape::kStackedGramCount * Shape::kSubChunkRows;
            fix.srcStride = Shape::kStackedGramCount * Shape::kSubChunkRows;
            fix.dstStride = n;
            fix.quantPre = QuantMode_t::NoQuant;
            fix.reluEn = false;
            fix.unitFlag = 0;
            fix.dualDstCtl = 0;
            fix.subBlockId = ownerAiv;
            auto rawScoreBlockUb = resource_.ubBuf.template GetBufferByByte<float>(
                Arch35Ub::kComputeSlotBase[localSlot] + Arch35Ub::kRawScore + stackedElements * sizeof(float));
            AscendC::Fixpipe<float, float, kFixpipeRowMajorUb>(rawScoreBlockUb, rawL0c, fix);
            AscendC::Mutex::Unlock<PIPE_FIX>(l0cMutex);

            stackedElements += Shape::kStackedGramCount * Shape::kSubChunkRows * n;
        }
    }

    // Stage (Cube): Load B=L10, X0, -X1, Akk into L1, release payload channel, and compute Schur term T = (-X1) * B.
    __aicore__ inline void StageComputeSchurIntermediate(const ChunkRange& chunk, uint32_t valueHead,
                                                         uint32_t localHead, uint16_t slotReusableFlagId)
    {
        const int64_t slot = WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride);
        const uint32_t lane = L1::kHeadLane[localHead];
        const uint8_t l1Mutex = static_cast<uint8_t>(localHead); // 0..3
        const uint8_t operandMutex = 4;
        const uint8_t l0cMutex = static_cast<uint8_t>(5 + localHead); // 5..8
        const uint32_t l0cLane = localHead * 64 * 1024;

        AscendC::GlobalTensor<float> payload;
        payload.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args_.workspace + slot + Workspace::kPayload));
        // 复用当前 HEAD/chunk 的 W 前 16 行作为 4 KiB 临时中转区。
        // C4 仅在有效行数大于 32 时执行，C7 会在算子返回前完整覆盖该区域。
        auto tRelay =
            wGm_[HeadTensorOffset(args_.tiling, chunk, valueHead, Shape::kHeadDim)].template ReinterpretCast<float>();
        AscendC::GlobalTensor<InputT> akkSource;
        akkSource.SetGlobalBuffer(
            reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kPayload + Workspace::kAkk));

        auto bL1 = resource_.l1Buf.template GetBufferByByte<float>(lane);
        auto x0L1 = resource_.l1Buf.template GetBufferByByte<float>(L1::kX0 + localHead * L1::kQuadrantStride);
        auto negX1L1 = resource_.l1Buf.template GetBufferByByte<float>(L1::kNegX1 + localHead * L1::kQuadrantStride);
        auto tL1 = resource_.l1Buf.template GetBufferByByte<float>(L1::kT + localHead * L1::kQuadrantStride);
        auto akkL1 = resource_.l1Buf.template GetBufferByByte<InputT>(L1::kAkk + localHead * L1::kAkkStride);

        // V3 写出的所有后续 Cube 输入只在这里搬一次。即使 M<=32，Akk
        // 仍须进入最终 L1 常驻地址，C7 直接复用；B/X0/negX1 则无需搬入。
        AscendC::Mutex::Lock<PIPE_MTE2>(l1Mutex);
        AscendC::Nd2NzParams akkCopy{};
        akkCopy.ndNum = 1;
        akkCopy.nValue = Shape::kChunkRows;
        akkCopy.dValue = Shape::kChunkRows;
        akkCopy.srcDValue = Shape::kChunkRows;
        akkCopy.srcNdMatrixStride = 0;
        akkCopy.dstNzNStride = 1;
        akkCopy.dstNzC0Stride = Shape::kChunkRows;
        akkCopy.dstNzMatrixStride = 0;
        // DataCopy 生成标准 64x64 zN；q10 从 (M1=2,N1=0) 开始，
        // C5 可原址写入，C7 可直接按 64x64 装入 L0A。
        AscendC::DataCopy(akkL1, akkSource, akkCopy);

        if (chunk.validRows > Shape::kQuadrantDim) {
            AscendC::Nd2NzParams quadrantCopy{};
            quadrantCopy.ndNum = 1;
            quadrantCopy.nValue = Shape::kQuadrantDim;
            quadrantCopy.dValue = Shape::kQuadrantDim;
            quadrantCopy.srcDValue = Shape::kQuadrantDim;
            quadrantCopy.srcNdMatrixStride = 0;
            quadrantCopy.dstNzNStride = 1;
            quadrantCopy.dstNzC0Stride = Shape::kQuadrantDim;
            quadrantCopy.dstNzMatrixStride = 0;
            AscendC::DataCopy(bL1, payload[Workspace::kB / sizeof(float)], quadrantCopy);
            AscendC::DataCopy(x0L1, payload[Workspace::kX0 / sizeof(float)], quadrantCopy);
            AscendC::DataCopy(negX1L1, payload[Workspace::kNegX1 / sizeof(float)], quadrantCopy);
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(l1Mutex);

        // 载荷已完全离开 workspace，立即允许 AIV 在同一地址生成 V6 RHS。
        AscendC::CrossCoreSetFlag<0x4, PIPE_MTE2>(slotReusableFlagId);
        if (chunk.validRows <= Shape::kQuadrantDim) {
            return;
        }

        auto l0A = resource_.l0ABuf.template GetBufferByByte<float>(0);
        auto l0B = resource_.l0BBuf.template GetBufferByByte<float>(0);
        auto l0C = resource_.l0CBuf.template GetBufferByByte<float>(l0cLane);

        AscendC::Mutex::Lock<PIPE_MTE1>(l1Mutex);
        AscendC::Mutex::Lock<PIPE_MTE1>(operandMutex);
        AscendC::LoadData2DParamsV2 load{};
        load.mStartPosition = 0;
        load.kStartPosition = 0;
        load.mStep = Shape::kFp32FractalM;
        load.kStep = Shape::kFp32FractalK;
        load.srcStride = Shape::kFp32FractalM;
        load.dstStride = Shape::kFp32FractalM;
        load.ifTranspose = false;
        load.sid = 0;
        // FP32 zN 的 C0 为 8；32x32 对应 M=2、K/N=4 个分形。
        AscendC::LoadData(l0A, bL1, load);
        load.ifTranspose = true;
        AscendC::LoadData(l0B, x0L1, load);
        AscendC::Mutex::Unlock<PIPE_MTE1>(operandMutex);
        AscendC::Mutex::Unlock<PIPE_MTE1>(l1Mutex);

        AscendC::Mutex::Lock<PIPE_M>(operandMutex);
        AscendC::Mutex::Lock<PIPE_M>(l0cMutex);
        AscendC::SetHF32Mode(false);
        AscendC::MmadParams mmad{};
        mmad.m = Shape::kQuadrantDim;
        mmad.n = Shape::kQuadrantDim;
        mmad.k = Shape::kQuadrantDim;
        mmad.cmatrixInitVal = true;
        mmad.cmatrixSource = false;
        mmad.unitFlag = 0;
        AscendC::Mmad(l0C, l0A, l0B, mmad); // 计算 T=B@X0。
        AscendC::Mutex::Unlock<PIPE_M>(l0cMutex);
        AscendC::Mutex::Unlock<PIPE_M>(operandMutex);

        AscendC::Mutex::Lock<PIPE_FIX>(l0cMutex);
        AscendC::Mutex::Lock<PIPE_FIX>(l1Mutex);
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> fix{};
        fix.nSize = Shape::kQuadrantDim;
        fix.mSize = Shape::kQuadrantDim;
        fix.srcStride = Shape::kQuadrantDim;
        fix.dstStride = Shape::kQuadrantDim * Shape::kFp32BlockElems;
        fix.quantPre = QuantMode_t::NoQuant;
        fix.isChannelSplit = true;
        // Ascend950 的 FP32 L0C 不能以 channel-split 格式直写 L1。
        // 先写 W 的临时中转区，再按相同 NZ 字节布局搬入 C5 的 L1 输入。
        AscendC::Fixpipe<float, float, kFixpipeNzL1>(tRelay, l0C, fix);
        AscendC::Mutex::Unlock<PIPE_FIX>(l1Mutex);
        AscendC::Mutex::Unlock<PIPE_FIX>(l0cMutex);

        AscendC::Mutex::Lock<PIPE_MTE2>(l1Mutex);
        AscendC::DataCopy(tL1, tRelay,
                          AscendC::DataCopyParams(1, Shape::kQuadrantElems / Shape::kFp32BlockElems, 0, 0));
        AscendC::Mutex::Unlock<PIPE_MTE2>(l1Mutex);
    }

    // Stage (Cube): Finish 64x64 block inverse off-diagonal block X10 = T * X0 -> L1 Akk and GM akk[32:rows, 0:32].
    __aicore__ inline void StageFinishBlockInverse(const ChunkRange& chunk, uint32_t valueHead, uint32_t localHead)
    {
        if (chunk.validRows <= Shape::kQuadrantDim) {
            return;
        }

        const uint8_t l1Mutex = static_cast<uint8_t>(localHead); // 0..3
        const uint8_t operandMutex = 4;
        const uint8_t l0cMutex = static_cast<uint8_t>(5 + localHead); // 5..8
        const uint32_t l0cLane = localHead * 64 * 1024;
        auto negX1L1 = resource_.l1Buf.template GetBufferByByte<float>(L1::kNegX1 + localHead * L1::kQuadrantStride);
        auto tL1 = resource_.l1Buf.template GetBufferByByte<float>(L1::kT + localHead * L1::kQuadrantStride);
        auto akkQ10L1 = resource_.l1Buf.template GetBufferByByte<InputT>(L1::kAkk + localHead * L1::kAkkStride +
                                                                         L1::kAkkQ10Elements * sizeof(InputT));
        auto l0A = resource_.l0ABuf.template GetBufferByByte<float>(0);
        auto l0B = resource_.l0BBuf.template GetBufferByByte<float>(0);
        // C5 使用当前 HEAD 通道的第二个 4 KiB 区域，避免和 C4 的 T
        // Fixpipe 源发生物理重叠。
        auto l0C = resource_.l0CBuf.template GetBufferByByte<float>(l0cLane + Shape::kQuadrantFp32Bytes);

        AscendC::Mutex::Lock<PIPE_MTE1>(l1Mutex);
        AscendC::Mutex::Lock<PIPE_MTE1>(operandMutex);
        AscendC::LoadData2DParamsV2 load{};
        load.mStartPosition = 0;
        load.kStartPosition = 0;
        load.mStep = Shape::kFp32FractalM;
        load.kStep = Shape::kFp32FractalK;
        load.srcStride = Shape::kFp32FractalM;
        load.dstStride = Shape::kFp32FractalM;
        load.ifTranspose = false;
        load.sid = 0;
        AscendC::LoadData(l0A, negX1L1, load);
        load.ifTranspose = true;
        AscendC::LoadData(l0B, tL1, load);
        AscendC::Mutex::Unlock<PIPE_MTE1>(operandMutex);
        AscendC::Mutex::Unlock<PIPE_MTE1>(l1Mutex);

        AscendC::Mutex::Lock<PIPE_M>(operandMutex);
        AscendC::Mutex::Lock<PIPE_M>(l0cMutex);
        AscendC::SetHF32Mode(false);
        AscendC::MmadParams mmad{};
        mmad.m = Shape::kQuadrantDim;
        mmad.n = Shape::kQuadrantDim;
        mmad.k = Shape::kQuadrantDim;
        mmad.cmatrixInitVal = true;
        mmad.cmatrixSource = false;
        mmad.unitFlag = 0;
        AscendC::Mmad(l0C, l0A, l0B, mmad); // 计算 Akk 的 q10=negX1@T。
        AscendC::Mutex::Unlock<PIPE_M>(l0cMutex);
        AscendC::Mutex::Unlock<PIPE_M>(operandMutex);

        AscendC::Mutex::Lock<PIPE_FIX>(l0cMutex);
        AscendC::Mutex::Lock<PIPE_FIX>(l1Mutex);
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::NZ> l1Fix{};
        l1Fix.nSize = Shape::kQuadrantDim;
        l1Fix.mSize = Shape::kQuadrantDim;
        l1Fix.srcStride = Shape::kQuadrantDim;
        l1Fix.dstStride = Shape::kChunkRows * Shape::kFractalSize;
        l1Fix.isChannelSplit = false;
        l1Fix.quantPre = OutputQuantMode;
        // q10 在两字节 NZ 中从 (N1=0,M1=2) 开始，即 32*16 个元素。
        // dstStride=64*16 个元素跨过完整 64 行 M 轴。
        AscendC::Fixpipe<InputT, float, kFixpipeNzL1>(akkQ10L1, l0C, l1Fix);
        AscendC::Mutex::Unlock<PIPE_FIX>(l1Mutex);

        {
            const uint32_t bottomRows = chunk.validRows - 32;
            auto gmFix = AscendC::FixpipeParamsV220(32, bottomRows, 32, Shape::kChunkRows, false);
            gmFix.quantPre = OutputQuantMode;
            AscendC::Fixpipe<InputT, float, AscendC::CFG_ROW_MAJOR>(
                akkGm_[AOutputOffset(args_.tiling, chunk, valueHead) + 32 * Shape::kChunkRows], l0C, gmFix);
        }
        // 启用公开 Akk 时，V3 已写回 q00/q01/q11；本次 q10 Fixpipe
        // 完成后四个象限全部为最终值，不需要再从 GM 回读或重复 MMAD。
        AscendC::Mutex::Unlock<PIPE_FIX>(l0cMutex);
    }

    // Stage (Cube): Compute WY factors W = Akk * R^K and U = Akk * R^{V,hi} + Akk * R^{V,lo} in one FP32 L0C.
    __aicore__ inline void StageComputeWYFactors(const ChunkRange& chunk, uint32_t valueHead, uint32_t localHead,
                                                 uint16_t slotReusableFlagId)
    {
        const uint32_t m = chunk.validRows > 32 ? 64 : 32;
        const int64_t slot = WorkspaceSlotBase(workgroup_, localHead, Workspace::kArch35WorkgroupStride);
        const uint32_t lane = L1::kHeadLane[localHead];
        const uint8_t l1Mutex = static_cast<uint8_t>(localHead); // 0..3
        const uint8_t operandMutex = 4;
        const uint8_t wL0cMutex = static_cast<uint8_t>(5 + localHead); // 5..8
        const uint8_t uL0cMutex = static_cast<uint8_t>(9 + localHead); // 9..12
        const uint32_t l0cLane = localHead * 64 * 1024;

        AscendC::GlobalTensor<InputT> kBetaRelay;
        AscendC::GlobalTensor<InputT> vBetaRelay;
        kBetaRelay.SetGlobalBuffer(
            reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kPayload + Workspace::kKBetaG));
        vBetaRelay.SetGlobalBuffer(
            reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kPayload + Workspace::kVBeta));

        auto akkL1 = resource_.l1Buf.template GetBufferByByte<InputT>(L1::kAkk + localHead * L1::kAkkStride);
        auto kBetaL1 = resource_.l1Buf.template GetBufferByByte<InputT>(lane);
        auto vBetaL1 = resource_.l1Buf.template GetBufferByByte<InputT>(lane + Shape::kBf16MatrixBytes);
        auto residualL1 = resource_.l1Buf.template GetBufferByByte<InputT>(lane + 2 * Shape::kBf16MatrixBytes);
        AscendC::GlobalTensor<InputT> residualRelay;
        residualRelay.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(args_.workspace + slot + Workspace::kQInput));

        // K, V-high and V-low occupy three independent 16-KiB planes
        // inside the existing score lane; no L1 capacity change.
        AscendC::Mutex::Lock<PIPE_MTE2>(l1Mutex);
        AscendC::Nd2NzParams rhsCopy{};
        rhsCopy.ndNum = 1;
        rhsCopy.nValue = m;
        rhsCopy.dValue = Shape::kHeadDim;
        rhsCopy.srcDValue = Shape::kHeadDim;
        rhsCopy.srcNdMatrixStride = 0;
        rhsCopy.dstNzNStride = 1;
        rhsCopy.dstNzC0Stride = m;
        rhsCopy.dstNzMatrixStride = 0;
        // Every RHS plane keeps the fixed 64x128 BF16 physical shape.
        AscendC::DataCopy(kBetaL1, kBetaRelay, rhsCopy);
        AscendC::DataCopy(vBetaL1, vBetaRelay, rhsCopy);
        AscendC::DataCopy(residualL1, residualRelay, rhsCopy);
        AscendC::Mutex::Unlock<PIPE_MTE2>(l1Mutex);
        // 三个 RHS 已完整进入 L1，后续 Cube 不再读取 workspace；立即归还
        // 当前 slot，使下一组 V0/V1 与本组 C7 的 MMAD/Fixpipe 重叠。
        AscendC::CrossCoreSetFlag<0x4, PIPE_MTE2>(slotReusableFlagId);

        auto akkL0 = resource_.l0ABuf.template GetBufferByByte<InputT>(0);
        auto kBetaL0 = resource_.l0BBuf.template GetBufferByByte<InputT>(0);
        auto vBetaL0 = resource_.l0BBuf.template GetBufferByByte<InputT>(Shape::kBf16MatrixBytes);
        auto residualL0 = resource_.l0BBuf.template GetBufferByByte<InputT>(2 * Shape::kBf16MatrixBytes);
        auto wL0c = resource_.l0CBuf.template GetBufferByByte<float>(l0cLane);
        auto uL0c = resource_.l0CBuf.template GetBufferByByte<float>(l0cLane + 32 * 1024);

        AscendC::Mutex::Lock<PIPE_MTE1>(l1Mutex);
        AscendC::Mutex::Lock<PIPE_MTE1>(operandMutex);
        AscendC::LoadData2DParamsV2 loadA{};
        loadA.mStartPosition = 0;
        loadA.kStartPosition = 0;
        loadA.mStep = m / Shape::kFractalSize;
        loadA.kStep = m / Shape::kFractalSize;
        loadA.srcStride = Shape::kChunkRows / Shape::kFractalSize;
        loadA.dstStride = m / Shape::kFractalSize;
        loadA.ifTranspose = false;
        loadA.sid = 0;
        // Akk 始终按 64x64 zN 常驻；srcStride=4 允许 m=32/64
        // 直接抽取左上 m x m，不在 L1 内重排。
        AscendC::LoadData(akkL0, akkL1, loadA);

        AscendC::LoadData2DParamsV2 loadRhs{};
        loadRhs.mStartPosition = 0;
        loadRhs.kStartPosition = 0;
        loadRhs.mStep = m / Shape::kFractalSize;
        loadRhs.kStep = Shape::kHeadDim / Shape::kFractalSize;
        loadRhs.srcStride = m / Shape::kFractalSize;
        // L0B nZ 的 K 行分形间隔由 N=128 决定，与 m 无关。
        loadRhs.dstStride = Shape::kHeadDim / Shape::kFractalSize;
        loadRhs.ifTranspose = true;
        loadRhs.sid = 0;
        AscendC::LoadData(kBetaL0, kBetaL1, loadRhs);
        AscendC::LoadData(vBetaL0, vBetaL1, loadRhs);
        AscendC::LoadData(residualL0, residualL1, loadRhs);
        AscendC::Mutex::Unlock<PIPE_MTE1>(operandMutex);
        AscendC::Mutex::Unlock<PIPE_MTE1>(l1Mutex);

        AscendC::MmadParams mmad{};
        mmad.m = m;
        mmad.n = Shape::kHeadDim;
        mmad.k = m;
        mmad.cmatrixInitVal = true;
        mmad.cmatrixSource = false;
        mmad.unitFlag = 0;

        AscendC::Mutex::Lock<PIPE_M>(operandMutex);
        AscendC::Mutex::Lock<PIPE_M>(wL0cMutex);
        AscendC::Mmad(wL0c, akkL0, kBetaL0, mmad); // 计算 W=Akk@K_beta_g。
        AscendC::Mutex::Unlock<PIPE_M>(wL0cMutex);
        AscendC::Mutex::Unlock<PIPE_M>(operandMutex);

        AscendC::Mutex::Lock<PIPE_M>(operandMutex);
        AscendC::Mutex::Lock<PIPE_M>(uL0cMutex);
        AscendC::Mmad(uL0c, akkL0, vBetaL0, mmad); // U high component.
        mmad.cmatrixInitVal = false;
        // Guard back-to-back L0C accumulation on short m=32 tiles against RAW/WAW hazard.
        AscendC::PipeBarrier<PIPE_M>();
        AscendC::Mmad(uL0c, akkL0, residualL0, mmad); // Accumulate before the only output cast.
        AscendC::Mutex::Unlock<PIPE_M>(uL0cMutex);
        AscendC::Mutex::Unlock<PIPE_M>(operandMutex);

        const int64_t outputOffset = HeadTensorOffset(args_.tiling, chunk, valueHead, Shape::kHeadDim);
        AscendC::Mutex::Lock<PIPE_FIX>(wL0cMutex);
        // C4 从 W 临时中转区搬出 T 后才允许 C7 覆盖，避免 FIX 写与
        // 前序 MTE2 读形成跨 pipe 的 WAR 冲突。
        AscendC::Mutex::Lock<PIPE_FIX>(l1Mutex);
        auto wFix = AscendC::FixpipeParamsV220(Shape::kHeadDim, chunk.validRows, m, Shape::kHeadDim, false);
        wFix.quantPre = OutputQuantMode;
        AscendC::Fixpipe<InputT, float, AscendC::CFG_ROW_MAJOR>(wGm_[outputOffset], wL0c, wFix);
        AscendC::Mutex::Unlock<PIPE_FIX>(l1Mutex);
        AscendC::Mutex::Unlock<PIPE_FIX>(wL0cMutex);

        AscendC::Mutex::Lock<PIPE_FIX>(uL0cMutex);
        auto uFix = AscendC::FixpipeParamsV220(Shape::kValueDim, chunk.validRows, m, Shape::kValueDim, false);
        uFix.quantPre = OutputQuantMode;
        AscendC::Fixpipe<InputT, float, AscendC::CFG_ROW_MAJOR>(uGm_[outputOffset], uL0c, uFix);
        AscendC::Mutex::Unlock<PIPE_FIX>(uL0cMutex);
    }

    PrepareKernelArgs args_{};
    uint32_t workgroup_ = 0;
    bool freeInitialized_[Shape::kHeadsPerGroup] = {false, false, false, false};
    PrepareResource resource_{};
    AscendC::GlobalTensor<InputT> akkGm_{};
    AscendC::GlobalTensor<InputT> wGm_{};
    AscendC::GlobalTensor<InputT> uGm_{};
};

} // namespace KdaPrepare::Arch35

#endif // ARCH35_CHUNK_KDA_FWD_PREPARE_CUBE_H
