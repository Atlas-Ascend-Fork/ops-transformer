/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "utils/chunk_gated_delta_rule_context_arch92.h"
#include "utils/chunk_gated_delta_rule_cube_utils_arch92.h"
#include "utils/chunk_gated_delta_rule_peer.h"
#include "utils/chunk_gated_delta_rule_sync_arch92.h"

namespace ChunkGatedDeltaRuleArch92 {

using namespace AscendC;

// A6 1 AIC + 1 AIV：AIC 处理同一 (batch,valueHead,valueSlice) 的全部 chunk。
// 保持原有 BF16 舍入点；切 Dv 时两组各算完整 Gram、各处理64个 value 行，
// 不切 Dv 时一组处理完整128个物理 value 行。矩阵乘主体由两条路径共用。
template <typename stateType, bool hasGamma>
class CubeCompute : private FusedLayout {
public:
    __aicore__ inline explicit CubeCompute(const KernelContext<stateType>& context)
        : context_(context)
    {}

    // BasicBlock 已选择融合路径；本函数完成当前 head 的全部 chunk 和跨核握手收尾。
    // 缓冲区绑定及临时矩阵仅在本类内部使用，不向调度层传递。
    __aicore__ inline void Run(const WorkItem& task)
    {
        if (task.seqLength == 0) {
            return;
        }
        const uint32_t qkHead = context_.QueryKeyHead(task.valueHead);
        const uint64_t chunkNum = ChunkNum(task.seqLength);
        l0abStage_ = 0;
        // Grant L1 reuse on the pipe that last read P/Z, even across head boundaries.
        NotifyVector<PIPE_MTE1, CubeToVectorEvent::ChunkSlotFree>(0);
        if (chunkNum > 1) {
            NotifyVector<PIPE_MTE1, CubeToVectorEvent::ChunkSlotFree>(1);
        }
        CopyPrefixQkGmToL1(qkHead, 0, task.tokenStart, ChunkValidRows(task.seqLength, 0));
        ComputeKeyKeyAndQueryKeyScores(0);
        for (uint64_t chunk = 0; chunk < chunkNum; ++chunk) {
            ComputeCubeChunk(task, qkHead, chunk);
        }
        DrainHead(chunkNum);
    }

private:
    // L1 完整槽图见 FusedLayout；本类私有区按实际容量衔接：
    // Q:[0,16)KiB -> K:[16,32)KiB -> 公共A:[32,40)KiB -> lowerTimesInverse:[40,42)KiB。
    // lowerTimesInverse 是紧凑 BF16[32,32]，只占2KiB；到 rawKcd 起点48KiB之间的6KiB当前未使用。
    static constexpr uint32_t L1_Q_OFFSET = 0;
    static constexpr uint32_t L1_K_OFFSET = L1_Q_OFFSET + L1_TILE_BYTES;
    static constexpr uint32_t L1_LOWER_TIMES_INVERSE_OFFSET = L1_INVERSE_OFFSET + CHUNK * CHUNK * sizeof(bfloat16_t);

    // L0C FP32 布局（半开区间，KiB）：
    // [  0, 64) 临时结果，M -> FIX；求逆[32,32](4KiB)、前缀(32KiB)、stateDelta[D,D](64KiB)复用
    // [ 32, 64) 联合投影的 Kcd:[C,D]，由 TMP 锁保护；FIX 量化 BF16 后不再保留
    // [ 64, 96) A vBeta -> Z:[C,D]，跨 MMAD 保留，最终 FIX -> BF16 L1
    // [ 96,128) Q' S_in.T -> O:[C,D]，跨 MMAD 原地累加，最终 FIX -> GM
    // 大于128KiB的L0C部分不使用；三块独立活动区不能因不同 chunk 槽而重叠。
    // 起点由前一区域最大shape推导；不是要求按64/96KiB对齐。
    static constexpr uint32_t L0C_RESIDUAL_OFFSET = DIM * DIM * sizeof(float);
    static constexpr uint32_t L0C_JOINT_PRODUCTS_OFFSET = L0C_RESIDUAL_OFFSET - CHUNK * DIM * sizeof(float);
    static constexpr uint32_t L0C_OUTPUT_OFFSET = L0C_RESIDUAL_OFFSET + CHUNK * DIM * sizeof(float);

    // These are v1 contracts, not an inference from the number of AIVs. In particular
    // HALF_CHUNK remains the mathematical inverse block size, not an AIV row slice.
    static_assert(CHUNK == 64 && DIM == 128 && HALF_CHUNK == 32, "arch92 v1 requires C64/D128/inverse32");
    static_assert(STATE_SLICE_ELEMS == DIM * DIM, "the maximum state buffer must hold a complete [128,128] product");
    static_assert(SCORE_SLICE_ELEMS == CHUNK * CHUNK, "the unique AIV must own each complete Gram matrix");
    static_assert(UB_PREFIX_DIRECT_BYTES >= 2 * CHUNK * CHUNK * sizeof(bfloat16_t),
                  "one AIV Gram slot must hold full KKT and QKT");
    static_assert(UB_STAGE1_SLOT_BYTES >= DIM * DIM * sizeof(float),
                  "one AIV Stage must hold the full FP32 state product");
    static_assert(UB_STATE_DELTA_BF16_OFFSET + DIM * DIM * sizeof(bfloat16_t) <= UB_STAGE1_PUB0_OFFSET,
                  "full BF16 state-product receive buffer overlaps Stage0");

    // L0A/L0B 各64KiB，均分 [0,32)/[32,64) 两个stage，MTE1装入 -> M消费。
    // 每stage最多 BF16[D,D]=32KiB；按MMAD步骤轮换，stage编号不等于chunk槽编号。
    // ComputeResidualAndStateOutput 的两次MMAD共用一份L0B状态，第二次完成才释放。
    static constexpr uint32_t L0AB_STAGES = 2;
    static constexpr uint32_t L0A_STAGE_BYTES = 32 * 1024;
    static constexpr uint32_t L0B_STAGE_BYTES = 32 * 1024;
    static_assert(L0AB_STAGES * L0A_STAGE_BYTES <= ArchTag::L0A_SIZE, "arch92 needs 64KiB L0A");
    static_assert(L0AB_STAGES * L0B_STAGE_BYTES <= ArchTag::L0B_SIZE, "arch92 needs 64KiB L0B");
    // 固定 ID 直接使用 MutexID；BASE + stage/slot 经整数提升，仅动态组合处显式转换。
    // stage/slot 均为 0/1：L0AB 使用 0/1，QK 使用 5/6。
    static constexpr MutexID AIC_L0AB_MUTEX_BASE = 0;
    static constexpr MutexID AIC_L0C_TMP_MUTEX = 2;
    static constexpr MutexID AIC_L0C_RESIDUAL_MUTEX = 3;
    static constexpr MutexID AIC_L0C_OUTPUT_MUTEX = 4;
    static constexpr MutexID AIC_L1_QK_MUTEX_BASE = 5;
    static constexpr MutexID AIC_L1_FIX_MUTEX = 7;

    static_assert(L1_Q_OFFSET + CHUNK * DIM * sizeof(bfloat16_t) <= L1_K_OFFSET, "AIC Q scratch overlaps K scratch");
    static_assert(L1_K_OFFSET + CHUNK * DIM * sizeof(bfloat16_t) <= L1_INVERSE_OFFSET,
                  "AIC Q/K scratch overlaps the shared inverse matrix");
    static_assert(L1_INVERSE_OFFSET + CHUNK * CHUNK * sizeof(bfloat16_t) <= L1_LOWER_TIMES_INVERSE_OFFSET,
                  "AIC inverse product overlaps the shared inverse matrix");
    static_assert(L1_LOWER_TIMES_INVERSE_OFFSET + HALF_CHUNK * HALF_CHUNK * sizeof(bfloat16_t) <= L1_RAW_KCD_OFFSET,
                  "AIC inverse product overlaps shared rawKcd");
    static_assert(CHUNK * 2 * DIM * sizeof(bfloat16_t) <= L0A_STAGE_BYTES,
                  "arch92 v1 L0A tile exceeds one ping-pong stage");
    static_assert(DIM * DIM * sizeof(bfloat16_t) <= L0B_STAGE_BYTES, "arch92 v1 L0B tile exceeds one ping-pong stage");
    static_assert(CHUNK * (DIM + DIM) * sizeof(bfloat16_t) <= L0B_STAGE_BYTES,
                  "joint rawKcd/vBeta must fit one L0B stage for unsplit Dv128");
    static_assert(L0C_JOINT_PRODUCTS_OFFSET + CHUNK * DIM * sizeof(float) == L0C_RESIDUAL_OFFSET,
                  "the joint result's U columns must start at the retained residual address");
    static_assert(L0C_JOINT_PRODUCTS_OFFSET + CHUNK * (DIM + DIM) * sizeof(float) <= L0C_OUTPUT_OFFSET,
                  "the largest joint result must not overwrite O");
    static_assert(DIM * DIM * sizeof(float) <= L0C_RESIDUAL_OFFSET, "AIC temporary accumulator overlaps residual");
    static_assert(L0C_RESIDUAL_OFFSET + CHUNK * DIM * sizeof(float) <= L0C_OUTPUT_OFFSET,
                  "AIC residual accumulator overlaps output");
    static_assert(L0C_OUTPUT_OFFSET + CHUNK * DIM * sizeof(float) <= ArchTag::L0C_SIZE,
                  "AIC accumulators exceed L0C capacity");
    static_assert(AIC_L1_FIX_MUTEX < MUTEX_COUNT, "arch92 v1 AIC mutex layout exceeds its allocation");

    // 一个 chunk 的内部工作集；shape 为补零后的计算范围，不分配缓冲区。
    struct ChunkMatrices {
        LocalTensor<bfloat16_t> inverse;           // A:[C,C]，由 A00/A11/-L10 逐步补齐
        LocalTensor<bfloat16_t> lowerTimesInverse; // (-L10)@A00:[C/2,C/2]
        LocalTensor<bfloat16_t> rawKcd;            // -beta*exp(G)*K:[C,DIM]
        LocalTensor<bfloat16_t> vBeta;             // beta*V:[C,valueTileRows]
        LocalTensor<bfloat16_t> kcdQPrime;    // [A rawKcd;Q']:[2*C,DIM] 父NZ；逻辑两片，物理按16列带交织
        LocalTensor<bfloat16_t> state;        // S:[valueTileRows,DIM]，每组持有本片 value 行
        LocalTensor<bfloat16_t> residualBf16; // R:[C,valueTileRows] 的 Cube 输入副本
        LocalTensor<bfloat16_t> kg;           // Kg:[C,DIM]
        LocalTensor<bfloat16_t> maskedQkt;    // M:[C,C]
        LocalTensor<float> residual;          // A vBeta -> Z:[C,valueTileRows]，同一FP32 L0C
        LocalTensor<float> output;            // Q' S_in.T -> O:[C,valueTileRows]，同一FP32 L0C
    };

    __aicore__ inline ChunkMatrices BindChunkMatrices(uint64_t chunk)
    {
        const uint32_t base = (chunk & 1) * L1_SLOT_STRIDE_BYTES;
        return {BufferViews::L1<bfloat16_t>(base + L1_INVERSE_OFFSET),
                BufferViews::L1<bfloat16_t>(base + L1_LOWER_TIMES_INVERSE_OFFSET),
                BufferViews::L1<bfloat16_t>(base + L1_RAW_KCD_OFFSET),
                BufferViews::L1<bfloat16_t>(base + L1_VBETA_OFFSET),
                BufferViews::L1<bfloat16_t>(base + L1_KCD_QPRIME_OFFSET),
                BufferViews::L1<bfloat16_t>(L1_STATE_OFFSET),
                BufferViews::L1<bfloat16_t>(base + L1_RESIDUAL_OFFSET),
                BufferViews::L1<bfloat16_t>(base + L1_KG_OFFSET),
                BufferViews::L1<bfloat16_t>(base + L1_MASKED_QKT_OFFSET),
                BufferViews::L0C<float>(L0C_RESIDUAL_OFFSET),
                BufferViews::L0C<float>(L0C_OUTPUT_OFFSET)};
    }

    // The peer publishes compact NZ, not row-major ND: each 16-column band
    // contains precisely 32 rows. Insert those bands into the final L1 parent.
    // Q' uses a 128-row [Kcd;Q'] parent; all other packet matrices use 64 rows.
    template <uint32_t cols, uint32_t fullRows>
    __aicore__ inline void CopyPeerRowsGmToL1(GlobalTensor<bfloat16_t> src, LocalTensor<bfloat16_t> dst,
                                              uint32_t rowBegin)
    {
        static_assert(cols % MM_NZ_FRACTAL == 0 && fullRows >= HALF_CHUNK, "peer NZ half must fit its L1 parent");
        DataCopyParams copy{static_cast<uint16_t>(cols / MM_NZ_FRACTAL), static_cast<uint16_t>(HALF_CHUNK), 0,
                            static_cast<uint16_t>(fullRows - HALF_CHUNK)};
        DataCopy(dst[GetZnOffset(rowBegin, 0, fullRows)], src, copy);
    }

    __aicore__ inline void ImportPeerPacket(const WorkItem& task, uint32_t slot, const ChunkMatrices& x)
    {
        const uint32_t slice = task.valueBegin / (DIM / 2);
        const uint32_t group = context_.PairedGroup(task);
        const uint32_t peerRowBegin = (1 - slice) * HALF_CHUNK;
        PairedWorkspace workspace(context_.peerWorkspace, context_.params.aiCoreNum);
        auto packet = workspace.Packet(group ^ 1U, slot);
        // InverseInputsReady includes the local Vec's wait for peer publication.
        // The existing Q/K mutex is idle after Gram has consumed this slot; use
        // it to order these MTE2 writes before the next MTE1 reads, not to merge
        // the peer GM-slot lifetime with this group's L1 chunk-slot lifetime.
        const MutexID importMutex = static_cast<MutexID>(AIC_L1_QK_MUTEX_BASE + slot);
        Mutex::Lock<PIPE_MTE2>(importMutex);
        CopyPeerRowsGmToL1<DIM, CHUNK>(packet[PairedWorkspace::RAW], x.rawKcd, peerRowBegin);
        CopyPeerRowsGmToL1<DIM, DIM>(packet[PairedWorkspace::QPRIME], x.kcdQPrime, CHUNK + peerRowBegin);
        CopyPeerRowsGmToL1<DIM, CHUNK>(packet[PairedWorkspace::KG], x.kg, peerRowBegin);
        CopyPeerRowsGmToL1<CHUNK, CHUNK>(packet[PairedWorkspace::P], x.maskedQkt, peerRowBegin);
        CopyPeerRowsGmToL1<CHUNK, CHUNK>(packet[PairedWorkspace::INVERSE], x.inverse, peerRowBegin);
        Mutex::Unlock<PIPE_MTE2>(importMutex);
        // P3 consumes this in the state loop before its software ACK. P4
        // consumes it in Prepare(next), before the merged hardware phase;
        // the final chunk's notice is explicitly drained by Vector Run.
        NotifyVector<PIPE_MTE2, CubeToVectorEvent::PeerPacketReadDone>();
        Mutex::Lock<PIPE_MTE1>(importMutex);
        Mutex::Unlock<PIPE_MTE1>(importMutex);
    }

    __aicore__ inline void ComputeCubeChunk(const WorkItem& task, uint32_t qkHead, uint64_t chunk)
    {
        const auto x = BindChunkMatrices(chunk);
        const uint32_t slot = chunk & 1;
        if (chunk + 1 < ChunkNum(task.seqLength)) {
            // 优化方案：前缀只依赖 Q/K，预取下块并与 AIV 求逆、当前状态递推重叠。
            CopyPrefixQkGmToL1(qkHead, chunk + 1, task.tokenStart + (chunk + 1) * CHUNK,
                               ChunkValidRows(task.seqLength, chunk + 1));
            ComputeKeyKeyAndQueryKeyScores(chunk + 1);
        }

        WaitForVector<VectorToCubeEvent::InverseInputsReady>(slot);
        if (context_.valueSlices == PairedConfig::VALUE_SLICES) {
            ImportPeerPacket(task, slot, x);
        }
        CompleteBlockLowerInverse(x);      // MMAD 2/3: A10=A11@((-L10)@A00).
        ComputeInverseWeightedProducts(x); // MMAD 4: A@[rawKcd|vBeta] -> [Kcd|U].
        WaitForVector<VectorToCubeEvent::StateReady>();
        ComputeResidualAndStateOutput(x); // MMAD 5/6: Z=U+Kcd S.T; Q'S.T.
        // Z goes directly through FIX to BF16 L1. MMAD 7 waits on the local FIX -> MTE1 handoff.
        ComputeResidualKeyStateDelta(x, chunk); // MMAD 7: Z.T@Kg; not the final S_out.
        WaitForVector<VectorToCubeEvent::CausalScoresReady>(slot);
        AccumulateCausalResidualOutput(x); // MMAD 8: O=Q'S.T+PZ, using the existing FP32 accumulator.

        if (chunk + 2 < ChunkNum(task.seqLength)) {
            // L1 操作数已进入 L0，chunk+2 可复用当前槽；独立 L0C/FIX 继续完成 O 的写回。
            NotifyVector<PIPE_MTE1, CubeToVectorEvent::ChunkSlotFree>(slot);
        }
        const uint64_t tokenStart = task.tokenStart + chunk * CHUNK;
        CopyOutputL0CToGm(task, tokenStart, ChunkValidRows(task.seqLength, chunk), x.output);
    }

    __aicore__ inline void DrainHead(uint64_t chunkNum)
    {
        // N nonempty chunks produce N ProductFree notifications. Publishing chunks
        // 1..N-1 consumed N-1 of them; the final notification is still outstanding.
        WaitForVector<VectorToCubeEvent::StateDeltaBufferFree>();
        // Reusing Gram slots consumed max(N-2,0) returns. Drain exactly one return
        // for each used slot; never wait for slot1 on a single-chunk head.
        // Every group publishes its own complete Gram to its local Vec. Each
        // Vec consumes only its token half, then returns the local UB credit.
        WaitForVector<VectorToCubeEvent::PrefixScoresBufferFree>(0);
        if (chunkNum > 1) {
            WaitForVector<VectorToCubeEvent::PrefixScoresBufferFree>(1);
        }
    }

    struct CubeOperands {
        LocalTensor<bfloat16_t> lhs;
        LocalTensor<bfloat16_t> rhs;
        MutexID mutex;
    };
    __aicore__ inline uint32_t NextL0AbStage()
    {
        const uint32_t stage = l0abStage_;
        l0abStage_ ^= 1;
        return stage;
    }

    __aicore__ inline void CopyStateDeltaL0CToUb(LocalTensor<float> result, uint64_t chunk)
    {
        const MutexID resultMutex = AIC_L0C_TMP_MUTEX;
        // ComputeResidualKeyStateDelta 已结束 M 的使用期；此处成对管理 FIX 读取。
        Mutex::Lock<PIPE_FIX>(resultMutex);
        if (chunk != 0) {
            // This is the previous chunk's global return. Vec must emit it only
            // after MTE3 finishes reading the aliased BF16 S publication source.
            // It is intentionally NOT a gate for the next Gram/Prepare work.
            WaitForVector<VectorToCubeEvent::StateDeltaBufferFree>();
        }
        // FP32 接口直接传 FP32；BF16 接口先量化 stateDelta，再由 AIV 升为 FP32 与主状态累加。
        const uint32_t stateDeltaOffset = STATE_FP32 ? PrefixTransformsUbOffset(chunk & 1) : UB_STATE_DELTA_BF16_OFFSET;
        auto stateDelta = BufferViews::Ub<stateType>(stateDeltaOffset);
        // A6唯一AIV接收本片 [valueTileRows,128]；FP32接口NoQuant，BF16接口保留量化边界。
        // Fixpipe 的 L0C 源行跨度随 MMAD 的 M=valueTileRows 缩小，不沿用最大128行。
        CopyResultRowsL0CToUb(stateDelta, result, context_.valueTileRows, DIM);
        NotifyVector<PIPE_FIX, CubeToVectorEvent::StateDeltaReady>();
        Mutex::Unlock<PIPE_FIX>(resultMutex);
    }

    __aicore__ inline void CopyPrefixScoresL0CToUb(LocalTensor<float> result, uint32_t slot, bool waitReusable)
    {
        const MutexID resultMutex = AIC_L0C_TMP_MUTEX;
        // MatmulKeyKeyAndQueryKeyScores 已持有 PIPE_M；此处只释放一次，再取得 FIX 所有权。
        Mutex::Unlock<PIPE_M>(resultMutex);
        Mutex::Lock<PIPE_FIX>(resultMutex);
        if (waitReusable) {
            WaitForVector<VectorToCubeEvent::PrefixScoresBufferFree>(slot);
        }
        // [K全64行;Q全64行]@K.T()：唯一AIV收到完整KKT/QKT，各[64,64]。
        auto scores = BufferViews::Ub<bfloat16_t>(PrefixDirectOffset(slot));
        CopyResultRowsL0CToUb(scores, result, CHUNK * 2, CHUNK);
        NotifyVector<PIPE_FIX, CubeToVectorEvent::PrefixScoresReady>(slot);
        Mutex::Unlock<PIPE_FIX>(resultMutex);
    }

    __aicore__ inline void CopyResultL0CToL1(LocalTensor<bfloat16_t> dst, LocalTensor<float> l0c, uint32_t m,
                                             uint32_t n, uint32_t fullRows, MutexID l0cMutex, uint32_t rowStart = 0,
                                             uint32_t colStart = 0)
    {
        // 顺序不可交换：先占用 L1 目标，再结束 MMAD，最后允许 FIX 读取 L0C。
        Mutex::Lock<PIPE_FIX>(AIC_L1_FIX_MUTEX);
        Mutex::Unlock<PIPE_M>(l0cMutex);
        Mutex::Lock<PIPE_FIX>(l0cMutex);
        CopyTileL0CToL1(dst[GetZnOffset(rowStart, colStart, fullRows)], l0c, m, n, fullRows);
        Mutex::Unlock<PIPE_FIX>(l0cMutex);
        Mutex::Unlock<PIPE_FIX>(AIC_L1_FIX_MUTEX);
    }

    __aicore__ inline void CopyOutputL0CToGm(const WorkItem& task, uint64_t tokenStart, uint32_t validRows,
                                             LocalTensor<float> l0c)
    {
        const MutexID outputMutex = AIC_L0C_OUTPUT_MUTEX;
        Mutex::Unlock<PIPE_M>(outputMutex);
        Mutex::Lock<PIPE_FIX>(outputMutex);
        const uint64_t outputOffset = tokenStart * context_.params.nv * context_.params.dv +
                                      task.valueHead * context_.params.dv + task.valueBegin;
        // GM 仍按全局 Dv 排列；局部输出宽度不改变每个 token 的行跨度。
        CopyRowsL0CToGm(context_.params.out[outputOffset], l0c, validRows, task.valueCount, CHUNK,
                        context_.params.nv * context_.params.dv);
        // The next head must acquire this same L0C slot on M before accumulating O.
        Mutex::Unlock<PIPE_FIX>(outputMutex);
    }

    // 只绑定下一组 L0A/L0B 双缓冲；搬运与计算的 Lock/Unlock 由各阶段显式安排。
    __aicore__ inline CubeOperands NextOperands()
    {
        const uint32_t stage = NextL0AbStage();
        return {BufferViews::L0A<bfloat16_t>(stage * L0A_STAGE_BYTES),
                BufferViews::L0B<bfloat16_t>(stage * L0B_STAGE_BYTES),
                static_cast<MutexID>(AIC_L0AB_MUTEX_BASE + stage)};
    }

    // [5a/5b, Cube] 一次 A@[rawKcd|vBeta] -> [Kcd|U]，两路共用相同 A 和 K=64。
    // Dv64/128 使用同一实现：L0B [64,192/256]，L0C [64,192/256]。
    // NZ L0C 的每个16列带是连续的：前128列 Kcd 位于[32,64)KiB，U 自动接在原64KiB地址。
    // 只将 Kcd 独立 FIX 为 BF16；U 保留原始 FP32 累加量，后面原地加 Kcd@S.T。
    __aicore__ inline void ComputeInverseWeightedProducts(const ChunkMatrices& x)
    {
        const auto operands = NextOperands();
        const uint32_t valueRows = context_.valueTileRows;
        const uint32_t jointCols = DIM + valueRows;
        auto result = BufferViews::L0C<float>(L0C_JOINT_PRODUCTS_OFFSET);
        Mutex::Lock<PIPE_MTE1>(operands.mutex);
        // CompleteBlockLowerInverse 的 FIX 刚写回 A；在读取该 L1 区域前等待它完成。
        Mutex::Lock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
        CopyL1ToL0<false>(operands.lhs, x.inverse, CHUNK, CHUNK, CHUNK);
        CopyColumnsL1ToL0B(operands.rhs, x.rawKcd, CHUNK, DIM, CHUNK, jointCols, 0);
        CopyColumnsL1ToL0B(operands.rhs, x.vBeta, CHUNK, valueRows, CHUNK, jointCols, DIM);
        Mutex::Unlock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
        Mutex::Unlock<PIPE_MTE1>(operands.mutex);

        Mutex::Lock<PIPE_M>(operands.mutex);
        // 一条 MMAD 同时写两个活动区，必须同时取得 TMP 和 RESIDUAL 的所有权。
        Mutex::Lock<PIPE_M>(AIC_L0C_TMP_MUTEX);
        Mutex::Lock<PIPE_M>(AIC_L0C_RESIDUAL_MUTEX);
        Mmad(result, operands.lhs, operands.rhs, CHUNK, jointCols, CHUNK);
        Mutex::Unlock<PIPE_M>(operands.mutex);
        // 仅结束 Kcd 的 TMP/M 使用期；CopyResult 只读前128列，不读 U。
        // RESIDUAL 的 M 锁继续保留给 [6a]，其原有 BF16 舍入仍发生在 Z 计算完后。
        CopyResultL0CToL1(x.kcdQPrime, result, CHUNK, DIM, DIM, AIC_L0C_TMP_MUTEX);
    }

    // [8, Cube] O=O_inter+M@R16：[C,C] @ [C,Dv] -> [C,Dv]。
    // x.output 由 [6b] 的 O_inter 原地变为 O；沿用其 FP32 L0C 和 M 锁，不重新初始化累加器。
    __aicore__ inline void AccumulateCausalResidualOutput(const ChunkMatrices& x)
    {
        const auto operands = NextOperands();
        const uint32_t valueRows = context_.valueTileRows;
        // CausalScoresReady 保证 M 就绪；[7] 已等待 R 的 L1 FIX->MTE1 交接。
        Mutex::Lock<PIPE_MTE1>(operands.mutex);
        CopyL1ToL0<false>(operands.lhs, x.maskedQkt, CHUNK, CHUNK, CHUNK);
        CopyL1ToL0<true>(operands.rhs, x.residualBf16, CHUNK, valueRows, CHUNK);
        Mutex::Unlock<PIPE_MTE1>(operands.mutex);

        Mutex::Lock<PIPE_M>(operands.mutex);
        Mmad(x.output, operands.lhs, operands.rhs, CHUNK, valueRows, CHUNK, false);
        Mutex::Unlock<PIPE_M>(operands.mutex);
        // CopyOutputL0CToGm 负责释放 output 的 M 锁并取得 FIX 锁。
    }

    // [7, Cube -> Vector] stateDelta=R16.T@Kg：[valueTileRows,C] @ [C,DIM]。
    // R16 来自 FIX [6c]，Kg 来自 [2b]；CopyStateDeltaL0CToUb + StateDeltaReady 交接到 [9a]。
    __aicore__ inline void ComputeResidualKeyStateDelta(const ChunkMatrices& x, uint64_t chunk)
    {
        const auto operands = NextOperands();
        const uint32_t valueRows = context_.valueTileRows;
        auto result = BufferViews::L0C<float>(0);
        const MutexID resultMutex = AIC_L0C_TMP_MUTEX;
        Mutex::Lock<PIPE_MTE1>(operands.mutex);
        // 等待 FIX [6c] 写完 R16，再由 MTE1 读取同一份 L1 NZ 数据。
        Mutex::Lock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
        // A 的 true 表示 R.T()；B 的 true 是 NZ -> L0B 的装载方式，Kg 数学上不转置。
        CopyL1ToL0<true>(operands.lhs, x.residualBf16, CHUNK, valueRows, CHUNK);
        CopyL1ToL0<true>(operands.rhs, x.kg, CHUNK, DIM, CHUNK);
        Mutex::Unlock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
        Mutex::Unlock<PIPE_MTE1>(operands.mutex);

        Mutex::Lock<PIPE_M>(operands.mutex);
        Mutex::Lock<PIPE_M>(resultMutex);
        Mmad(result, operands.lhs, operands.rhs, valueRows, DIM, CHUNK);
        Mutex::Unlock<PIPE_M>(operands.mutex);
        Mutex::Unlock<PIPE_M>(resultMutex);
        CopyStateDeltaL0CToUb(result, chunk); // FIX完整发送到唯一AIV。
    }

    __aicore__ inline void CopyResidualL0CToL1(const ChunkMatrices& matrices)
    {
        // Z/R 的消费者只需要 BF16 副本，没有 FP32 低位补偿或其他 Vector 运算。
        // fullRows=CHUNK：NZ 为 [valueTileRows/16,CHUNK,16]，保留一次 BF16 舍入。
        CopyResultL0CToL1(matrices.residualBf16, matrices.residual, CHUNK, context_.valueTileRows, CHUNK,
                          AIC_L0C_RESIDUAL_MUTEX);
        // Hardware-paired Vec uses flag14 for its all-AIV phase barrier, so
        // this path must not publish a local mode-2 credit with the same ID.
        // StateDeltaReady is later than Z's FIX -> MTE1 -> delta MMAD -> FIX,
        // and already covers residual readiness. Keep the legacy notification
        // only where Vec still consumes it.
        if (!context_.hardwarePaired) {
            NotifyVector<PIPE_FIX, CubeToVectorEvent::ResidualReady>();
        }
    }

    // [6a/6b, Cube] 两个结果共享同一个本片 S:[valueTileRows,DIM]；在同一函数中管理 L0B 锁。
    // 结果 R32 经 FIX 直接转 BF16 写 L1 [6c]；O_inter 留 L0C，等待 [8] 累加 M@R16。
    __aicore__ inline void ComputeResidualAndStateOutput(const ChunkMatrices& matrices)
    {
        auto l0cResidual = matrices.residual;
        auto l0cOutput = matrices.output;
        auto l1KcdQPrime = matrices.kcdQPrime;
        auto l1State = matrices.state;
        const uint32_t valueRows = context_.valueTileRows;
        // 优化方案：两次 MMAD 共用 L0B 中的 S:[Dv,Dk]，减少一次状态装载。
        // 输入 l0cResidual=U:[C,Dv]，原地累加为 R=U+Kcd*S^T；l0cOutput=Q'*S^T:[C,Dv]。
        // STATE_FREE 在 L1->L0B 完成后即可发出；L0B 的 Mutex 则保持到两次矩阵乘均结束。
        const uint32_t stateStage = NextL0AbStage();
        const uint32_t outputStage = NextL0AbStage();
        const MutexID stateMutex = static_cast<MutexID>(AIC_L0AB_MUTEX_BASE + stateStage);
        const MutexID outputMutex = static_cast<MutexID>(AIC_L0AB_MUTEX_BASE + outputStage);
        auto l0aKcd = BufferViews::L0A<bfloat16_t>(stateStage * L0A_STAGE_BYTES);
        auto l0aQPrime = BufferViews::L0A<bfloat16_t>(outputStage * L0A_STAGE_BYTES);
        auto l0bState = BufferViews::L0B<bfloat16_t>(stateStage * L0B_STAGE_BYTES);

        Mutex::Lock<PIPE_MTE1>(stateMutex);
        Mutex::Lock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
        CopyL1ToL0<false>(l0aKcd, l1KcdQPrime, CHUNK, DIM, DIM, 0, 0);
        // S 数学上为 [valueRows,DIM]，其 NZ 父行跨度同为 valueRows；B 端按 S.T 读取。
        CopyL1ToL0<false>(l0bState, l1State, valueRows, DIM, valueRows);
        Mutex::Unlock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
        NotifyVector<PIPE_MTE1, CubeToVectorEvent::StateBufferFree>();
        Mutex::Unlock<PIPE_MTE1>(stateMutex);
        Mutex::Lock<PIPE_M>(stateMutex);
        // [6a] R=U+Kcd@S.T；累加到 [5b] 的 U，不清零 L0C。
        Mmad(l0cResidual, l0aKcd, l0bState, CHUNK, valueRows, DIM, false);
        CopyResidualL0CToL1(matrices);

        Mutex::Lock<PIPE_MTE1>(outputMutex);
        CopyL1ToL0<false>(l0aQPrime, l1KcdQPrime, CHUNK, DIM, DIM, CHUNK, 0);
        Mutex::Unlock<PIPE_MTE1>(outputMutex);
        Mutex::Lock<PIPE_M>(outputMutex);
        Mutex::Lock<PIPE_M>(AIC_L0C_OUTPUT_MUTEX);
        // [6b] O_inter=Q'@S.T；新的输出累加器，S 的 L0B 副本仍来自 [6a]。
        Mmad(l0cOutput, l0aQPrime, l0bState, CHUNK, valueRows, DIM, true);
        // 两次 MMAD 均完成后，先归还共享 S 所在的槽，再归还 output 操作数所在的槽。
        Mutex::Unlock<PIPE_M>(stateMutex);
        Mutex::Unlock<PIPE_M>(outputMutex);
        // output 的 M 锁继续保留，供 AccumulateCausalResidualOutput 累加，最后由 CopyOutputL0CToGm 释放。
    }

    // [1, Cube -> Vector] 计算 KKT/QKT:[C,C]；FIX -> UB 后以 PrefixScoresReady 交给 Vector [3a]。
    __aicore__ inline void MatmulKeyKeyAndQueryKeyScores(LocalTensor<bfloat16_t> l1Q, LocalTensor<bfloat16_t> l1K,
                                                         uint32_t prefixSlot, bool waitDirectFree)
    {
        // A6唯一Vec：L0A按[K全64行;Q全64行]拼接，不能沿用A5四段32行顺序。
        // 一次[2*C,DIM]@K.T产生[2*C,C]；FIX完整写UB，上64行KKT、下64行QKT。
        // 这里只改打包/路由，不增加MMAD，也不跨value-head共享分数。
        const auto operands = NextOperands();
        const MutexID qkMutex = static_cast<MutexID>(AIC_L1_QK_MUTEX_BASE + prefixSlot);
        auto l0c = BufferViews::L0C<float>(0);

        Mutex::Lock<PIPE_MTE1>(operands.mutex);
        Mutex::Lock<PIPE_MTE1>(qkMutex);
        CopyRowsL1ToL0A(operands.lhs, l1K, CHUNK, DIM, CHUNK, 0, CHUNK * 2, 0);
        CopyRowsL1ToL0A(operands.lhs, l1Q, CHUNK, DIM, CHUNK, 0, CHUNK * 2, CHUNK);
        CopyL1ToL0<false>(operands.rhs, l1K, CHUNK, DIM, CHUNK);
        Mutex::Unlock<PIPE_MTE1>(qkMutex);
        Mutex::Unlock<PIPE_MTE1>(operands.mutex);
        Mutex::Lock<PIPE_M>(operands.mutex);
        Mutex::Lock<PIPE_M>(AIC_L0C_TMP_MUTEX);
        Mmad(l0c, operands.lhs, operands.rhs, CHUNK * 2, CHUNK, DIM);
        Mutex::Unlock<PIPE_M>(operands.mutex);
        CopyPrefixScoresL0CToUb(l0c, prefixSlot, waitDirectFree);
    }

    __aicore__ inline void CopyPrefixQkGmToL1(uint32_t qkHead, uint64_t chunk, uint64_t tokenStart, uint32_t validRows)
    {
        const uint32_t slot = chunk & 1;
        const uint32_t slotBase = slot * L1_SLOT_STRIDE_BYTES;
        const uint64_t qkOffset = tokenStart * context_.params.nk * context_.params.dk + qkHead * context_.params.dk;
        auto l1Q = BufferViews::L1<bfloat16_t>(slotBase + L1_Q_OFFSET);
        auto l1K = BufferViews::L1<bfloat16_t>(slotBase + L1_K_OFFSET);

        const MutexID qkMutex = static_cast<MutexID>(AIC_L1_QK_MUTEX_BASE + slot);
        Mutex::Lock<PIPE_MTE2>(qkMutex);
        if (validRows < CHUNK || context_.params.dk < DIM) {
            // 先清完整物理 Q/K，再覆盖有效矩形；尾部零值保证 padding token 不影响分数和状态。
            constexpr uint16_t L1_QK_BLOCKS = CHUNK * DIM * sizeof(bfloat16_t) / BLOCK_SIZE;
            InitConstValueParams<bfloat16_t> zeroParams{1, L1_QK_BLOCKS, 0, static_cast<bfloat16_t>(0)};
            Fill(l1Q, zeroParams);
            Fill(l1K, zeroParams);
        }
        CopyGmToL1(context_.params.query[qkOffset], l1Q, validRows, context_.params.dk,
                   context_.params.nk * context_.params.dk, CHUNK);
        CopyGmToL1(context_.params.key[qkOffset], l1K, validRows, context_.params.dk,
                   context_.params.nk * context_.params.dk, CHUNK);
        Mutex::Unlock<PIPE_MTE2>(qkMutex);
    }

    // [1] 只依赖本块 Q/K，可在当前块状态递推期间提前计算下一块；数学上仍是下一块的分数。
    __aicore__ inline void ComputeKeyKeyAndQueryKeyScores(uint64_t chunk)
    {
        const uint32_t slot = chunk & 1;
        const uint32_t slotBase = slot * L1_SLOT_STRIDE_BYTES;
        auto l1Q = BufferViews::L1<bfloat16_t>(slotBase + L1_Q_OFFSET);
        auto l1K = BufferViews::L1<bfloat16_t>(slotBase + L1_K_OFFSET);

        MatmulKeyKeyAndQueryKeyScores(l1Q, l1K, slot, chunk >= 2);
    }

    // [4, Cube] 接 Vector [3b]：A=(I+L)^(-1)，两个 [32,32] 对角块 A00/A11 已在 L1。
    // x.inverse 的左下块暂存 -L10；本步骤结束后才是完整 A，右上块保持 0。
    // A10 = A11 @ ((-L10) @ A00)。两次矩乘分别写回 BF16，不能合并而改变舍入点。
    __aicore__ inline void CompleteBlockLowerInverse(const ChunkMatrices& x)
    {
        auto result = BufferViews::L0C<float>(0);
        const MutexID resultMutex = AIC_L0C_TMP_MUTEX;
        {
            // [4a] tmp=(-L10)@A00:[32,32]；FIX 为 BF16 写回 lowerTimesInverse。
            const auto operands = NextOperands();
            // 输入由 ComputeCubeChunk 的 InverseInputsReady 保证，此处没有前置 FIX 写回。
            Mutex::Lock<PIPE_MTE1>(operands.mutex);
            // 子块 shape 均为 [32,32]，但父矩阵 NZ 的物理行跨度仍为 C=64。
            CopyL1ToL0<false>(operands.lhs, x.inverse, HALF_CHUNK, HALF_CHUNK, CHUNK, HALF_CHUNK, 0);
            CopyL1ToL0<true>(operands.rhs, x.inverse, HALF_CHUNK, HALF_CHUNK, CHUNK, 0, 0);
            Mutex::Unlock<PIPE_MTE1>(operands.mutex);
            Mutex::Lock<PIPE_M>(operands.mutex);
            Mutex::Lock<PIPE_M>(resultMutex);
            Mmad(result, operands.lhs, operands.rhs, HALF_CHUNK, HALF_CHUNK, HALF_CHUNK);
            Mutex::Unlock<PIPE_M>(operands.mutex);
            CopyResultL0CToL1(x.lowerTimesInverse, result, HALF_CHUNK, HALF_CHUNK, HALF_CHUNK, resultMutex);
        }
        {
            // [4b] A10=A11@tmp:[32,32]；FIX 为 BF16 覆盖原先 -L10，完成完整逆矩阵。
            const auto operands = NextOperands();
            Mutex::Lock<PIPE_MTE1>(operands.mutex);
            // 等待上一步 FIX 写完 lowerTimesInverse，再加载 A11 和这个紧凑 [32,32] 中间积。
            Mutex::Lock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
            CopyL1ToL0<false>(operands.lhs, x.inverse, HALF_CHUNK, HALF_CHUNK, CHUNK, HALF_CHUNK, HALF_CHUNK);
            CopyL1ToL0<true>(operands.rhs, x.lowerTimesInverse, HALF_CHUNK, HALF_CHUNK, HALF_CHUNK);
            Mutex::Unlock<PIPE_MTE1>(AIC_L1_FIX_MUTEX);
            Mutex::Unlock<PIPE_MTE1>(operands.mutex);
            Mutex::Lock<PIPE_M>(operands.mutex);
            Mutex::Lock<PIPE_M>(resultMutex);
            Mmad(result, operands.lhs, operands.rhs, HALF_CHUNK, HALF_CHUNK, HALF_CHUNK);
            Mutex::Unlock<PIPE_M>(operands.mutex);
            // A10 覆盖原来的 -L10；目标仍保留父矩阵的 NZ 行跨度。
            CopyResultL0CToL1(x.inverse, result, HALF_CHUNK, HALF_CHUNK, CHUNK, resultMutex, HALF_CHUNK, 0);
        }
    }

    static constexpr bool STATE_FP32 = std::is_same_v<stateType, float>;
    const KernelContext<stateType>& context_;
    uint32_t l0abStage_ = 0;
};

} // namespace ChunkGatedDeltaRuleArch92
