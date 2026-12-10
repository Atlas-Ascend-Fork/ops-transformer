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
 * \file quant_flash_attn_block_cube_mxfp8_softmax_fp16.h
 * \brief MxFP8 Softmax FP16 Cube Block（AIC 侧）：C1（Q·Kᵀ → S）与 C2（P·V → pv）
 */

#ifndef CRA_LFD_QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_SOFTMAX_FP16_H_
#define CRA_LFD_QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_SOFTMAX_FP16_H_

#include "kernel_operator.h"
#include "quant_flash_attn_common_def_mxfp8_softmax_fp16.h"
#include "../common/op_kernel/memcopy/attn/fa_gm_tensor.h"
#include "../common/op_kernel/memcopy/attn/gm_coord.h"
#include "../common/op_kernel/memcopy/attn/parser.h"

using namespace AscendC;

#include "../common/op_kernel/memcopy/attn/attn_copy_gm_to_l1.h"
#include "../common/op_kernel/memcopy/attn/fa_l1_tensor.h"

namespace CraLatestFdKernel {
using namespace CraLatestFdTiling;
using namespace CraLatestAttentionCommon;

template <typename QUANT_T, typename SCALE_T>
class QuantFlashAttnBlockCubeMxfp8SoftmaxFp16 {
public:
    __aicore__ inline explicit QuantFlashAttnBlockCubeMxfp8SoftmaxFp16(ConstInfo& constInfo)
        : constInfo_(constInfo)
    {}

private:
    using QSeqParserType = ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>;
    using KvSeqParserType = ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>;

    const ConstInfo& constInfo_;

    // ===== GM 输入：FaGmTensor 自带 OffsetCalculator（含变长寻址）=====
    // Q 用折叠头维 BNGSD：head 索引 realN2 = n2 * G（GQA 的 g 靠它寻址）
    FaGmTensor<QUANT_T, GmFormat::BNGSD, int32_t> queryGm_;
    FaGmTensor<SCALE_T, GmFormat::BNGSD, int32_t> queryScaleGm_;
    FaGmTensor<QUANT_T, GmFormat::BNSD, int32_t> keyGm_;
    FaGmTensor<SCALE_T, GmFormat::BNSD, int32_t> keyScaleGm_;
    FaGmTensor<QUANT_T, GmFormat::BNSD, int32_t> valueGm_;
    FaGmTensor<SCALE_T, GmFormat::BNSD, int32_t> valueScaleGm_;

    // ===== L1 缓冲（基址/缓冲数见 common_def 的 L1_*）=====
    // L1 与 GM 同为 QUANT_T；L0A/L0B 用 mx_fp8_e4m3_t（Mx LoadData 要求）
    // common 层搬运仿函数：GM 偏移/折叠头/变长由 offsetCalculator 统一处理
    CopyQueryGmToL1<QUANT_T, GmFormat::BNGSD, L1Format::NZ> copyQueryGmToL1_;
    CopyQueryScaleGmToL1<SCALE_T, GmFormat::BNGSD> copyQueryScaleGmToL1_;

    LocalTensor<QUANT_T> qL1_;
    LocalTensor<SCALE_T> qScaleL1_;
    LocalTensor<QUANT_T> kL1_;
    LocalTensor<SCALE_T> kScaleL1_;
    LocalTensor<QUANT_T> vL1_;
    LocalTensor<SCALE_T> vScaleL1_;
    LocalTensor<QUANT_T> pL1_;
    LocalTensor<SCALE_T> pScaleL1_;

    // ===== L0 缓冲（LoadData-Mx 要求 dst 为 mx_fp8_e4m3_t）=====
    LocalTensor<mx_fp8_e4m3_t> qL0A_; // C1 左矩阵：Q [128,128]
    LocalTensor<mx_fp8_e4m3_t> pL0A_; // C2 左矩阵：P 的 256 列（与 qL0A_ 共用 L0A 两缓冲）
    LocalTensor<mx_fp8_e4m3_t> kL0B_; // C1 右矩阵：Kᵀ 的 256 列
    LocalTensor<mx_fp8_e4m3_t> vL0B_; // C2 右矩阵：V 的 256 行
    LocalTensor<float> l0c_;          // L0C：[128,256] fp32，2 个缓冲（乒乓）

    // ===== UB（AIV）：Fixpipe 的输出缓冲，只做视图不做管理 =====
    using SoftmaxType = half;
    LocalTensor<SoftmaxType> mm1ResUB_;
    LocalTensor<float> mm2ResObj_;
    LocalTensor<float> accObj_; // V2 输出累加结果缓冲：本行块首个 S2 块由 Fixpipe 直写

    // Fixpipe 输出到 UB：FixpipeConfig 第二字段 isToUB = true（本 CANN 无现成常量）
    static constexpr FixpipeConfig QFA_CFG_NZ_UB = {CO2Layout::NZ, true};
    // C1 用 NZ 布局直写；C2 用 ROW_MAJOR（NZ→ND）
    static constexpr FixpipeConfig QFA_CFG_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

    // ===== 核内事件（按流水对编号；三条流水互相独立，id 可重号）=====
    static constexpr uint32_t K_L1_EVENT0 = 0U;
    static constexpr uint32_t K_L1_EVENT1 = 1U;
    static constexpr uint32_t Q_L1_EVENT0 = 2U;
    static constexpr uint32_t Q_L1_EVENT1 = 3U;
    static constexpr uint32_t V_L1_EVENT0 = 4U;
    static constexpr uint32_t V_L1_EVENT1 = 5U;
    static constexpr uint32_t L0AB_EVENT0 = 0U;
    static constexpr uint32_t L0AB_EVENT1 = 1U;
    static constexpr uint32_t L0C_EVENT0 = 0U;
    // ===== C2（P·V）：与 C1 共用 L0 缓冲与事件 id，不新开 id =====
    // L0AB/L0C 缓冲沿用 C1 的 event id：L0AB_EVENT0+l0XBufId_、L0C_EVENT0+l0cBufId_
    // P 装 L0A、V 装 L0B，轮末切换缓冲号；V 的 L1 缓冲由 vCore0 搬入、vCore1 归还
    static constexpr uint32_t L0C_EVENT1 = 1U;
    uint32_t l0aBufId_ = 0; // L0A 缓冲（C1：Q；C2：P）
    uint32_t l0bBufId_ = 0; // L0B 缓冲（C1：K；C2：V）
    uint32_t l0cBufId_ = 0;

    // ===== 搬运 / MX scale 常量（消除硬编码数值；取值与既有布局强绑定）=====
    static constexpr uint32_t FILL_UNIT_BYTES = 32U; // Fill 的 repeat 单位：32B
    static constexpr uint32_t ALIGN_64 = 64U;        // C2 的 K 方向 64 对齐

    static constexpr uint32_t AlignUp64(uint32_t v)
    {
        return (v + ALIGN_64 - 1U) / ALIGN_64 * ALIGN_64;
    }

    static constexpr uint32_t MX_SCALE_BF16_PER_ROW = 2U; // Q/K scale 每行 2 个 bf16（D=128：4 个 e8m0）
    static constexpr uint32_t VSCALE_BF16_PER_ROW = 8U;   // V scale 每行 8 个 bf16（D=128：16 个 e8m0）
    static constexpr uint32_t PSCALE_Y_STEP = 4U;
    static constexpr uint32_t PSCALE_SRC_STRIDE = 5U;  // pscale 网格：4 个 y 单元 + 1 pad
    static constexpr uint16_t E8M0_ONE_PAIR = 0x7F7FU; // 两个 e8m0 的 1.0（2^0）打包

public:
    // ===== unitFlag 相关约束（编译期 static_assert）=====
    // nSize 必须是 16 的倍数（AlignUp16 后恒成立）；dstStride(NZ) 不能为 0
    static_assert((S2_SUB_LOOP_NUM % 16U) == 0U, "fixpipe nSize must be a multiple of 16");
    static_assert((MM1_M_TILE_NUM * 16U) != 0U, "fixpipe dstStride(NZ) must be non-zero");
    // 1 次 Mmad + 2 次 Fixpipe（subBlockId 0/1）各自带 unitFlag 可用
    static_assert(QFA_C1_UNIT_FLAG == 0U || QFA_C1_UNIT_FLAG == 3U,
                  "QFA_C1_UNIT_FLAG must be 0 or 3: uf=2 deadlocks with 1 Mmad : 2 Fixpipe");

    // ===== block 层接口（C1: ComputeMm1/FixpipeMm1；C2: LoadPToL0A/ComputeMm2/FixpipeMm2）=====

    // 把 GM 指针交给 FaGmTensor，并由 OffsetCalculator 记录形状/步长/变长信息
    // 只做视图与算术：不划分缓冲、不搬数据、不分配事件 ID
    __aicore__ inline void InitInput(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                     __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                     __gm__ uint8_t* dequantScaleValue, QSeqParserType& qSeqParser,
                                     KvSeqParserType& kvSeqParser)
    {
        InitQBuffer(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize, constInfo_.s1Size, constInfo_.dSize,
                    queryGm_, query, qSeqParser);
        InitQScaleBuffer(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize, constInfo_.s1Size,
                         constInfo_.dSize / MX_GROUP, queryScaleGm_, dequantScaleQuery, qSeqParser);
        InitKBuffer(constInfo_.bSize, constInfo_.n2Size, constInfo_.s2Size, constInfo_.dSize, keyGm_, key, kvSeqParser);
        InitKScaleBuffer(constInfo_.bSize, constInfo_.n2Size, constInfo_.s2Size, constInfo_.dSize / MX_GROUP,
                         keyScaleGm_, dequantScaleKey, kvSeqParser);
        InitVBuffer(constInfo_.bSize, constInfo_.n2Size, constInfo_.s2Size, constInfo_.dSize, valueGm_, value,
                    kvSeqParser);
        // V 的 scale 按 64 行一组打包：行数 = ceil(S2/64)，每行 2*D 字节
        InitVScaleBuffer(constInfo_.bSize, constInfo_.n2Size, ((constInfo_.s2Size + 63U) / 64U * 64U) / (2U * MX_GROUP),
                         2U * constInfo_.dSize, valueScaleGm_, dequantScaleValue, kvSeqParser);
    }

    // ===== 六个 Init*Buffer：SetGlobalBuffer + OffsetCalculator.Init =====
    __aicore__ inline void InitQBuffer(uint32_t b, uint32_t n2, uint32_t g, uint32_t s1, uint32_t d,
                                       FaGmTensor<QUANT_T, GmFormat::BNGSD, int32_t>& qGmTensor, __gm__ uint8_t* gm,
                                       QSeqParserType& qSeqParser)
    {
        qGmTensor.gmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ QUANT_T*>(gm));
        qGmTensor.offsetCalculator.Init(b, n2, g, s1, d, qSeqParser);
    }

    __aicore__ inline void InitQScaleBuffer(uint32_t b, uint32_t n2, uint32_t g, uint32_t s1, uint32_t d,
                                            FaGmTensor<SCALE_T, GmFormat::BNGSD, int32_t>& qScaleGmTensor,
                                            __gm__ uint8_t* gm, QSeqParserType& qSeqParser)
    {
        qScaleGmTensor.gmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ SCALE_T*>(gm));
        qScaleGmTensor.offsetCalculator.Init(b, n2, g, s1, d, qSeqParser);
    }

    __aicore__ inline void InitKBuffer(uint32_t b, uint32_t n2, uint32_t s2, uint32_t d,
                                       FaGmTensor<QUANT_T, GmFormat::BNSD, int32_t>& kgmTensor, __gm__ uint8_t* gm,
                                       KvSeqParserType& kvSeqParser)
    {
        kgmTensor.gmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ QUANT_T*>(gm));
        kgmTensor.offsetCalculator.Init(b, n2, s2, d, kvSeqParser);
    }

    __aicore__ inline void InitKScaleBuffer(uint32_t b, uint32_t n2, uint32_t s2, uint32_t d,
                                            FaGmTensor<SCALE_T, GmFormat::BNSD, int32_t>& kScaleGmTensor,
                                            __gm__ uint8_t* gm, KvSeqParserType& kvSeqParser)
    {
        kScaleGmTensor.gmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ SCALE_T*>(gm));
        kScaleGmTensor.offsetCalculator.Init(b, n2, s2, d, kvSeqParser);
    }

    __aicore__ inline void InitVBuffer(uint32_t b, uint32_t n2, uint32_t s2, uint32_t d,
                                       FaGmTensor<QUANT_T, GmFormat::BNSD, int32_t>& vGmTensor, __gm__ uint8_t* gm,
                                       KvSeqParserType& kvSeqParser)
    {
        vGmTensor.gmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ QUANT_T*>(gm));
        vGmTensor.offsetCalculator.Init(b, n2, s2, d, kvSeqParser);
    }

    __aicore__ inline void InitVScaleBuffer(uint32_t b, uint32_t n2, uint32_t s2, uint32_t d,
                                            FaGmTensor<SCALE_T, GmFormat::BNSD, int32_t>& vScaleGmTensor,
                                            __gm__ uint8_t* gm, KvSeqParserType& kvSeqParser)
    {
        vScaleGmTensor.gmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ SCALE_T*>(gm));
        vScaleGmTensor.offsetCalculator.Init(b, n2, s2, d, kvSeqParser);
    }

    // C1：一个 task 的 subLoop —— Q[M,D] × Kᵀ[D,256] → S[M,256]
    // Q 每行首个 S2 块搬一次、行内各 task 复用；K 每 task 搬一次，按 subLoopIdx 取 256 列
    __aicore__ inline void ComputeMm1(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t subLoopIdx, bool isLastSubLoop)
    {
        const uint32_t qBufId = runInfo.mloop % L1_Q_BUFCNT;
        const uint32_t kBufId = runInfo.loop % L1_K_BUFCNT;
        const bool firstSub = (subLoopIdx == 0U);

        // Q 的 L1：每行搬一次，行内各 task 复用
        if (unlikely(firstSub && runInfo.isFirstS2Loop)) {
            WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_EVENT0 + qBufId);
            CopyQGmToL1(runInfo);
            CopyQScaleGmToL1(runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_EVENT0 + qBufId);
            WaitFlag<HardEvent::MTE2_MTE1>(Q_L1_EVENT0 + qBufId);
        }
        // K 的 L1：每 task 搬一次；两个 subLoop 的切片在 LoadKToL0B 按缓冲内偏移寻址
        if (firstSub) {
            WaitFlag<HardEvent::MTE1_MTE2>(K_L1_EVENT0 + kBufId);
            CopyKGmToL1(runInfo);
            CopyKScaleGmToL1(runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(K_L1_EVENT0 + kBufId);
        }
        // Q 进 L0A：每 subLoop 一次，缓冲号随 subLoop 轮转
        WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + l0aBufId_);
        LoadQToL0A(runInfo);
        if (isLastSubLoop && runInfo.isLastS2Loop) { // 本行最后一次读 Q，L1 缓冲可覆盖
            SetFlag<HardEvent::MTE1_MTE2>(Q_L1_EVENT0 + qBufId);
        }
        // K 切片进 L0B：每 subLoop 一次；把等 K 搬运完成放到 LoadQToL0A 之后，让 64KB 搬运与 Q→L0A 重叠
        if (firstSub) {
            WaitFlag<HardEvent::MTE2_MTE1>(K_L1_EVENT0 + kBufId);
        }
        LoadKToL0B(runInfo, subLoopIdx);
        SetFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + l0aBufId_);
        if (isLastSubLoop) { // 本 task 最后一次读 K
            SetFlag<HardEvent::MTE1_MTE2>(K_L1_EVENT0 + kBufId);
        }
        WaitFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + l0aBufId_);
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + l0cBufId_); // L0C 缓冲空闲才能发下一次 QK Mmad
        const uint32_t actK = (subLoopIdx + 1U == CeilDiv(runInfo.actSingleLoopS2Size, S2_SUB_LOOP_NUM)) ?
                                  runInfo.actSingleLoopS2Size - subLoopIdx * S2_SUB_LOOP_NUM :
                                  S2_SUB_LOOP_NUM;
        MatmulQK(runInfo, actK);
        SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + l0aBufId_);
        l0aBufId_ ^= 1U; // C1：两个缓冲号一起切换；C2 起各自按依赖轮转
        l0bBufId_ ^= 1U;
    }

    // ===== ComputeMm1 的子步骤 =====
    // Q：GM → L1（MTE2，ND→NZ），[B, realN2, S1, D] 取 [actM, D] 一块
    __aicore__ inline void CopyQGmToL1(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        uint32_t l1BaseOffset = (runInfo.mloop % L1_Q_BUFCNT) * L1_Q_SLOT_SIZE;
        // rowCount = align16(actM)：作为 NZ 的 dstNzC0Stride，与 LoadQToL0A 的 srcStride 同源
        uint32_t dstStride = runInfo.actMSizeAlign16;
        FaL1Tensor<QUANT_T, L1Format::NZ> l1Tensor{.tensor = qL1_[l1BaseOffset], .rowCount = dstStride};

        GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                .n2Idx = runInfo.realN2Idx, // 折叠头索引（BNGSD）
                                .gS1Idx = runInfo.gS1Idx,
                                .dIdx = 0U,
                                .gS1DealSize = runInfo.actMSize,
                                .dDealSize = constInfo_.dSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    // Q 的 e8m0 scale：GM → L1（MTE2，DN→NZ）；D=128 时每行 2 个 bf16（4 个 e8m0）
    __aicore__ inline void CopyQScaleGmToL1(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        uint32_t l1BaseOffset = (runInfo.mloop % L1_QSCALE_BUFCNT) * L1_QSCALE_SLOT_SIZE;
        uint32_t dstStride = runInfo.actMSizeAlign16;
        uint32_t dDealSize = constInfo_.dSize / MX_GROUP;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = qScaleL1_[l1BaseOffset], .rowCount = dstStride};

        GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                .n2Idx = runInfo.realN2Idx,
                                .gS1Idx = runInfo.gS1Idx,
                                .dIdx = 0U,
                                .gS1DealSize = runInfo.actMSize,
                                .dDealSize = dDealSize};
        copyQueryScaleGmToL1_(l1Tensor, queryScaleGm_, gmCoord);
    }

    // K：GM → L1 某缓冲（MTE2，ND→NZ），[B, n2Size, S2, D] 取 [actS2, D] 一块
    __aicore__ inline void CopyKGmToL1(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        Nd2NzParams params;
        params.ndNum = 1U;
        params.nValue = runInfo.actSingleLoopS2Size;
        params.dValue = constInfo_.dSize;
        params.srcDValue = constInfo_.dSize; // GM 行跨步（BNSD 连续）
        params.dstNzC0Stride =
            S2_BASE_NUM; // 固定 512 行跨步：L1 缓冲按 S2_BASE=512 行布局，尾块只写前 actS2 行，不读未写入区域
        params.dstNzNStride = 1U;
        params.srcNdMatrixStride = 0U;
        params.dstNzMatrixStride = 0U;
        // runInfo.n2Idx 是折叠头索引（realN2 = n2Size×G），K 的 GM 按 KV 头索引，故除以 G
        const uint64_t offset =
            ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.n2Size + runInfo.n2Idx / constInfo_.gSize) *
                 constInfo_.s2Size +
             runInfo.s2Idx) *
            constInfo_.dSize;
        DataCopy(kL1_[runInfo.loop % L1_K_BUFCNT * L1_K_SLOT_SIZE], keyGm_.gmTensor[offset], params);
    }
    // ===== C2：V：GM → L1（MTE2，B1 视图 + DN2NZ → Zn 布局）=====
    __aicore__ inline void CopyVGmToL1(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t kvBuf)
    {
        // V 的 GM 是 [S2][D] 行主序 ≡ [D][S2] 列主序，随路转成 L0B 需要的 Zn 布局
        // 目标位置用 B1，得到 Zn 布局。
        LocalTensor<QUANT_T> vb1(TPosition::B1, L1_V_BASE + kvBuf * L1_V_SLOT_SIZE, L1_V_SLOT_SIZE);
        Dn2NzParams params;
        params.dnNum = 1U;
        params.nValue = constInfo_.dSize;
        params.dValue = runInfo.actSingleLoopS2Size;
        params.srcDnMatrixStride = 0U;
        params.srcDValue = constInfo_.dSize;
        params.dstNzC0Stride = static_cast<uint32_t>((constInfo_.dSize + 15U) / 16U * 16U);
        params.dstNzNStride = 1U;
        params.dstNzMatrixStride = 0U;
        const uint64_t offset =
            ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.n2Size + runInfo.n2Idx / constInfo_.gSize) *
                 constInfo_.s2Size +
             runInfo.s2Idx) *
            constInfo_.dSize;
        DataCopy(vb1, valueGm_.gmTensor[offset], params);
    }

    // V 的 e8m0 scale（64 行一组、每行 2*D 字节）：[B, n2Size, ceil(S2/64), D/16] → L1
    __aicore__ inline void CopyVScaleGmToL1(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t kvBuf)
    {
        const uint32_t groups = (runInfo.actSingleLoopS2Size + 63U) / 64U;
        Nd2NzParams params;
        params.ndNum = 1U;
        params.nValue = groups;
        params.dValue = constInfo_.dSize;
        params.srcDValue = constInfo_.dSize;
        params.dstNzC0Stride = VSCALE_BF16_PER_ROW;
        params.dstNzNStride = 1U;
        params.srcNdMatrixStride = 0U;
        params.dstNzMatrixStride = groups;
        const uint64_t offset =
            ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.n2Size + runInfo.n2Idx / constInfo_.gSize) *
                 ((constInfo_.s2Size + 63U) / 64U) +
             runInfo.s2Idx / 64U) *
            (2U * constInfo_.dSize);
        GlobalTensor<bfloat16_t> src;
        src.SetGlobalBuffer((__gm__ bfloat16_t*)valueScaleGm_.gmTensor[offset].GetPhyAddr());
        DataCopy(vScaleL1_[kvBuf * L1_VSCALE_SLOT_SIZE].template ReinterpretCast<bfloat16_t>(), src, params);
    }

    // K 的 e8m0 scale：GM → L1（MTE2，DN→NZ），[B, n2Size, S2, D/32] → [D/32][rows]
    __aicore__ inline void CopyKScaleGmToL1(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        Dn2NzParams params;
        params.dnNum = 1U;
        params.nValue = MX_SCALE_BF16_PER_ROW;
        params.dValue = runInfo.actSingleLoopS2Size;
        params.srcDnMatrixStride = 0U;
        params.srcDValue = MX_SCALE_BF16_PER_ROW;
        params.dstNzC0Stride = MX_SCALE_BF16_PER_ROW;
        params.dstNzNStride = 1U;
        // 单位是 bf16 元素（不是字节）：nValue/srcDValue/dstNzC0Stride 填 2；dnNum>1 时才生效
        params.dstNzMatrixStride = params.nValue;
        const uint64_t offset =
            ((static_cast<uint64_t>(runInfo.bIdx) * constInfo_.n2Size + runInfo.n2Idx / constInfo_.gSize) *
                 constInfo_.s2Size +
             runInfo.s2Idx) *
            (constInfo_.dSize / MX_GROUP); // 4 字节/行（4 个 e8m0）
        GlobalTensor<bfloat16_t> src;
        src.SetGlobalBuffer((__gm__ bfloat16_t*)keyScaleGm_.gmTensor[offset].GetPhyAddr());
        DataCopy(
            kScaleL1_[(runInfo.loop % L1_KSCALE_BUFCNT) * L1_KSCALE_SLOT_SIZE].template ReinterpretCast<bfloat16_t>(),
            src, params);
    }
    // Q（L1 NZ [actM,128]）→ L0A，作为 A 矩阵（M=S1, K=D），不转置
    __aicore__ inline void LoadQToL0A(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        const uint32_t actMAlign16 = runInfo.actMSizeAlign16;

        LoadData2DParamsV2 dataParams;
        dataParams.mStartPosition = 0U;
        dataParams.kStartPosition = 0U;
        dataParams.mStep = actMAlign16 / 16U;           // M 方向 16 行/单元
        dataParams.kStep = constInfo_.dSize / MX_GROUP; // K 方向 32B/单元（128 → 4）
        dataParams.srcStride = dataParams.mStep; // 与 CopyQGmToL1 的 dstNzC0Stride 同源（align16(actM)/16）
        dataParams.dstStride = dataParams.mStep;
        dataParams.ifTranspose = false;

        LoadData2DMxParams scaleParams;
        scaleParams.xStartPosition = 0U;
        scaleParams.yStartPosition = 0U;
        scaleParams.xStep = dataParams.mStep;
        scaleParams.yStep = MX_SCALE_BF16_PER_ROW;
        scaleParams.srcStride = scaleParams.yStep;
        scaleParams.dstStride = scaleParams.yStep;

        const uint32_t slot = runInfo.mloop % L1_Q_BUFCNT;
        // 缓冲偏移 sub0→缓冲0 / sub1→缓冲1；L0A_SLOT_SIZE 为字节，mx_fp8 为 1 字节/元素
        LoadData(qL0A_[l0aBufId_ * L0A_SLOT_SIZE], qL1_[slot * L1_Q_SLOT_SIZE], qScaleL1_[slot * L1_QSCALE_SLOT_SIZE],
                 dataParams, scaleParams);
    }
    // K（L1 NZ [actS2,128]）的第 subLoopIdx 个 256 行切片 → L0B，作为 B 操作数（数学上 B = Kᵀ）。
    // ifTranspose=false：转置已由 L1 的 NZ 布局与描述符完成。
    __aicore__ inline void LoadKToL0B(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t subLoopIdx)
    {
        const uint32_t actK = (subLoopIdx + 1U == CeilDiv(runInfo.actSingleLoopS2Size, S2_SUB_LOOP_NUM)) ?
                                  runInfo.actSingleLoopS2Size - subLoopIdx * S2_SUB_LOOP_NUM :
                                  S2_SUB_LOOP_NUM;
        const uint32_t actKAlign16 = (actK + 15U) / 16U * 16U;

        LoadData2DParamsV2 dataParams;
        dataParams.mStartPosition = subLoopIdx * (S2_SUB_LOOP_NUM / 16U); // m 沿 S2：切片起点
        dataParams.kStartPosition = 0U;
        dataParams.mStep = actKAlign16 / 16U;
        dataParams.kStep = constInfo_.dSize / MX_GROUP;
        dataParams.srcStride = S2_BASE_NUM / 16U; // L1 K 缓冲每 C0 块固定 512 行 / 16
        dataParams.dstStride = actKAlign16 / 16U;
        dataParams.ifTranspose = false;
        LoadData2DMxParams scaleParams;
        scaleParams.xStartPosition = subLoopIdx * (S2_SUB_LOOP_NUM / 16U);
        scaleParams.yStartPosition = 0U;
        scaleParams.xStep = actKAlign16 / 16U;
        scaleParams.yStep = MX_SCALE_BF16_PER_ROW;
        scaleParams.srcStride = scaleParams.yStep;
        scaleParams.dstStride = scaleParams.yStep;

        const uint32_t slot = runInfo.loop % L1_K_BUFCNT;
        LoadData(kL0B_[l0bBufId_ * L0B_SLOT_SIZE], kL1_[slot * L1_K_SLOT_SIZE], kScaleL1_[slot * L1_KSCALE_SLOT_SIZE],
                 dataParams, scaleParams);
    }
    // S = Q × Kᵀ 的一次 MMAD：M=S1, N=S2(本 subLoop), K=D，结果写入 L0C
    __aicore__ inline void MatmulQK(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t actK)
    {
        SetMMRowMajor();
        MmadParams mmadParams;
        mmadParams.unitFlag = QFA_C1_UNIT_FLAG; // 必须与 Fixpipe 同源（硬件接管 M->FIX；FIX->M 仍靠 FIX_M）
        mmadParams.m = runInfo.actMSizeAlign16; // M = S1（align16：与 Fixpipe 的 srcStride 同源）
        // N 取 align16：Fixpipe 的 nSize 必须是 16 的倍数，两边同值才能一一对应
        mmadParams.n = AlignUp16(actK);  // N = 本 subLoop 的 S2 列数
        mmadParams.k = constInfo_.dSize; // K = D
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        // L0C 缓冲偏移按 float 元素算（L0C_SLOT_SIZE 是字节）；L0A/L0B 取当前 subLoop 的缓冲
        Mmad(l0c_[l0cBufId_ * (L0C_SLOT_SIZE / sizeof(float))], qL0A_[l0aBufId_ * L0A_SLOT_SIZE],
             kL0B_[l0bBufId_ * L0B_SLOT_SIZE], mmadParams);
    }

    // ===== C2：V→L0B、P→L0A；O = V × P 一次 MMAD（M=D, N=S1, K=S2），两轮 K 累加 =====
    __aicore__ inline void MatmulPV(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t k, bool clear)
    {
        // 本轮 K 最多 256（两轮各 256，合计 512）
        const uint32_t remainK = (runInfo.actSingleLoopS2Size > k * S2_SUB_LOOP_NUM) ?
                                     (runInfo.actSingleLoopS2Size - k * S2_SUB_LOOP_NUM) :
                                     0U;
        const uint32_t actSubK = (remainK > S2_SUB_LOOP_NUM) ? S2_SUB_LOOP_NUM : remainK;
        SetMMRowMajor();
        MmadParams mmadParams;
        // 最后一轮 unitFlag=3：与 FixpipeMm2 同源，硬件保证 M→FIX 依赖

        const uint32_t kRounds = (runInfo.actSingleLoopS2Size + S2_SUB_LOOP_NUM - 1U) / S2_SUB_LOOP_NUM;
        mmadParams.unitFlag = (k + 1U == kRounds) ? 3U : 0U;
        mmadParams.m = S1_BASE_NUM; // M = S1（固定 128，SplitM 需要）
        mmadParams.n = constInfo_.dSize;
        mmadParams.k = AlignUp64(actSubK); // K = align64(S2 切片)
        mmadParams.cmatrixInitVal = clear; // 第 0 轮清 C，其后累加
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        Mmad(l0c_[l0cBufId_ * (L0C_SLOT_SIZE / sizeof(float))], qL0A_[(l0aBufId_ ^ k) * L0A_SLOT_SIZE],
             kL0B_[(l0bBufId_ ^ k) * L0B_SLOT_SIZE], mmadParams);
    }

    __aicore__ inline void FixpipeMm1(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t subLoopIdx, uint32_t subBlockId)
    {
        // 一个 subLoop 的 S 由两次 Fixpipe 搬进两个 AIV 的 UB（各 64 行），共用同一份 L0C
        // unitFlag=3 保证 Mmad→Fixpipe 依赖；FIX_M 归还 L0C

        const uint32_t actK = (subLoopIdx + 1U == CeilDiv(runInfo.actSingleLoopS2Size, S2_SUB_LOOP_NUM)) ?
                                  runInfo.actSingleLoopS2Size - subLoopIdx * S2_SUB_LOOP_NUM :
                                  S2_SUB_LOOP_NUM;
        // NZ2NZ：S 在 UB 里保持 NZ 排布 [N/16 个分形列][64 行][16 元素]
        FixpipeParamsArch3510<CO2Layout::NZ> fixpipeParams;
        // ① nSize 必须是 16 的倍数（不开 channelSplit），与 MatmulQK 的 n 同值
        fixpipeParams.nSize = static_cast<uint16_t>(AlignUp16(actK));
        // ② mSize = 本 subBlockId 的有效行数：无对齐要求，0 即 NOP（不写）
        const uint32_t validRows = (subBlockId == 0U) ?
                                       ((runInfo.actMSize < MM1_M_TILE_NUM) ? runInfo.actMSize : MM1_M_TILE_NUM) :
                                       ((runInfo.actMSize > MM1_M_TILE_NUM) ? runInfo.actMSize - MM1_M_TILE_NUM : 0U);
        fixpipeParams.mSize = static_cast<uint16_t>(validRows);
        // ③ srcStride = align16(Mmad.m)，【不能】写成 align16(mSize)
        fixpipeParams.srcStride = static_cast<uint16_t>(runInfo.actMSizeAlign16);
        fixpipeParams.dstStride = MM1_M_TILE_NUM * 16U;
        fixpipeParams.quantPre = QuantMode_t::QF322F16_PRE; // F32 → half，带 deqScalar
        fixpipeParams.deqScalar = static_cast<uint64_t>(*reinterpret_cast<const int32_t*>(&constInfo_.scaleValue));
        fixpipeParams.dualDstCtl = 0U;                 // 随路量化 ⇒ 必须单目标
        fixpipeParams.subBlockId = (subBlockId != 0U); // 0→SUB BLOCK0(AIV0)、1→SUB BLOCK1(AIV1)
        fixpipeParams.unitFlag = QFA_C1_UNIT_FLAG;
        fixpipeParams.params = 0U;

        // 缓冲偏移按元素算（UB_MM1RES_SLOT_SIZE 是字节，mm1ResUB_ 是 half）
        const uint32_t ubBase = (runInfo.loop % UB_MM1RES_BUFCNT) * (UB_MM1RES_SLOT_SIZE / sizeof(SoftmaxType)) +
                                subLoopIdx * (S2_SUB_LOOP_NUM * S1_SUB_BLOCK_NUM);
        // 16 分形列 × 64 行 × 16 元素 = 16384 元素 = 32 KB（半个缓冲）
        const uint32_t l0cBase = l0cBufId_ * (L0C_SLOT_SIZE / sizeof(float)) + // float 元素为单位
                                 subBlockId * (MM1_M_TILE_NUM * 16U);          // 后 64 行的 L0C 偏移
        // mSize=0 时 Fixpipe 是 NOP，照常调用以保持事件计数简单
        Fixpipe<SoftmaxType, float, QFA_CFG_NZ_UB>(mm1ResUB_[ubBase], l0c_[l0cBase], fixpipeParams);

        // 一个 Mmad 结果被 2 次 Fixpipe 搬完后归还 L0C
        if (subBlockId + 1U == MM1_FIX_PER_MMAD) {
            SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + l0cBufId_);
            l0cBufId_ = (l0cBufId_ + 1U) % 2U;
        }
    }

    // P 搬进 L0A 后其 L1 缓冲即可释放（kernel 返回后发 P_FREE）；V→L0B 第 k 轮取 S2 的 [k*256, k*256+256)
    __aicore__ inline void LoadVToL0B(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t kv, uint32_t k)
    {
        const uint32_t remainK = (runInfo.actSingleLoopS2Size > k * S2_SUB_LOOP_NUM) ?
                                     (runInfo.actSingleLoopS2Size - k * S2_SUB_LOOP_NUM) :
                                     0U;
        const uint32_t actSubK = (remainK > S2_SUB_LOOP_NUM) ? S2_SUB_LOOP_NUM : remainK;
        const uint32_t kAlign64 = AlignUp64(actSubK);

        LoadData2DParamsV2 dataParams;
        // L1 已按 Zn 布局：[K/32][N/16][16 个 D][32 个连续 K]；16 元素轴 = N、32B 轴 = K
        // mStep = N/16、kStep = K/32、srcStride = N/16、dstStride = N/16、ifTranspose = false
        dataParams.mStartPosition = 0U;
        dataParams.kStartPosition = static_cast<uint16_t>(k * (S2_SUB_LOOP_NUM / 32U));
        dataParams.mStep = static_cast<uint16_t>(constInfo_.dSize / 16U);
        dataParams.kStep = static_cast<uint16_t>(kAlign64 / 32U);
        dataParams.srcStride = static_cast<uint16_t>(constInfo_.dSize / 16U);
        dataParams.dstStride = static_cast<uint16_t>(constInfo_.dSize / 16U);
        dataParams.ifTranspose = false;

        LoadData2DMxParams scaleParams;
        scaleParams.xStartPosition = 0U;
        scaleParams.yStartPosition = static_cast<uint16_t>(k * (S2_SUB_LOOP_NUM / 64U));
        scaleParams.xStep = static_cast<uint16_t>((constInfo_.dSize + 15U) / 16U);
        scaleParams.yStep = static_cast<uint16_t>((kAlign64 + 63U) / 64U);
        scaleParams.srcStride = VSCALE_BF16_PER_ROW;
        scaleParams.dstStride = scaleParams.yStep;

        LoadData(kL0B_[(l0bBufId_ ^ k) * L0B_SLOT_SIZE], vL1_[kv * L1_V_SLOT_SIZE], vScaleL1_[kv * L1_VSCALE_SLOT_SIZE],
                 dataParams, scaleParams);
    }

    __aicore__ inline void LoadPToL0A(const RunInfoMxfp8SoftmaxFp16& runInfo, uint32_t k)
    {
        // P → L0A：A[M=S1=128][K=256]，第 k 轮取 S2 的 [k*256, k*256+256)
        // L1 布局：pSlot + k*L1_P_ROUND_SIZE + cg*2048 + subBlockIdx*1024（见 CopyPUbToL1）
        const uint32_t remainK = (runInfo.actSingleLoopS2Size > k * S2_SUB_LOOP_NUM) ?
                                     (runInfo.actSingleLoopS2Size - k * S2_SUB_LOOP_NUM) :
                                     0U;
        const uint32_t actSubK = (remainK > S2_SUB_LOOP_NUM) ? S2_SUB_LOOP_NUM : remainK;
        const uint32_t kAlign64 = AlignUp64(actSubK);

        LoadData2DParamsV2 dataParams;
        dataParams.mStartPosition = 0U;
        dataParams.kStartPosition = 0U;
        dataParams.mStep = S1_BASE_NUM / 16U; // M=128 -> 8 个 16 行单元
        dataParams.kStep = kAlign64 / 32U;    // K -> 32B 单元（256 -> 8）
        dataParams.srcStride = S1_BASE_NUM / 16U;
        dataParams.dstStride = S1_BASE_NUM / 16U;
        dataParams.ifTranspose = false;

        LoadData2DMxParams scaleParams;
        scaleParams.xStartPosition = 0U;
        scaleParams.yStartPosition = 0U;
        scaleParams.xStep = static_cast<uint16_t>(S1_BASE_NUM / 16U);
        scaleParams.yStep = PSCALE_Y_STEP;
        scaleParams.srcStride = PSCALE_SRC_STRIDE;
        scaleParams.dstStride = PSCALE_Y_STEP;

        const uint32_t roundOff = k * L1_P_ROUND_SIZE;
        LoadData(qL0A_[(l0aBufId_ ^ k) * L0A_SLOT_SIZE], pL1_[runInfo.pSlot * L1_P_SLOT_SIZE + roundOff],
                 pScaleL1_[runInfo.pSlot * L1_PSCALE_SLOT_SIZE + k * (L1_PSCALE_SLOT_SIZE / 2U)], dataParams,
                 scaleParams);
    }

    __aicore__ inline void ComputeMm2(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        // ===== C2：P·V（M=S1=128, N=DV=128, K 每轮 256，两轮累加 → 一次 SplitM Fixpipe）=====
        const uint32_t rounds = (runInfo.actSingleLoopS2Size + S2_SUB_LOOP_NUM - 1U) / S2_SUB_LOOP_NUM;
        const uint32_t kv = runInfo.loop % L1_V_BUFCNT;

        WaitFlag<HardEvent::MTE1_MTE2>(V_L1_EVENT0 + kv);
        // V 尾块：L1 里 data 只写前 actS2 行、scale 按 64 行组写，pad 行仍是上一 task 的残留数据
        // （fp8 可能 NaN、e8m0 可能 0xFF），末轮 k=align64(actSubK) 会读 pad 行；故先清零 V 缓冲、scale 置 E8M0 1.0
        if (unlikely(runInfo.actSingleLoopS2Size < S2_BASE_NUM)) {
            InitConstValueParams<uint16_t> vDataInitParams(1U, static_cast<uint16_t>(L1_V_SLOT_SIZE / FILL_UNIT_BYTES),
                                                           0U, static_cast<uint16_t>(0U));
            Fill(vL1_[kv * L1_V_SLOT_SIZE].template ReinterpretCast<uint16_t>(), vDataInitParams);
            InitConstValueParams<uint16_t> vScaleInitParams(
                1U, static_cast<uint16_t>(L1_VSCALE_SLOT_SIZE / FILL_UNIT_BYTES), 0U,
                static_cast<uint16_t>(E8M0_ONE_PAIR));
            Fill(vScaleL1_[kv * L1_VSCALE_SLOT_SIZE].template ReinterpretCast<uint16_t>(), vScaleInitParams);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        CopyVGmToL1(runInfo, kv);
        CopyVScaleGmToL1(runInfo, kv);
        SetFlag<HardEvent::MTE2_MTE1>(
            V_L1_EVENT0 + kv); // 每轮内完成「申请缓冲→装 P/V→Mmad→释放缓冲」，峰值只占 1 个 L0 缓冲，避免与 C1 争缓冲
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + l0cBufId_);
        for (uint32_t k = 0U; k < rounds; ++k) {
            const uint32_t slot = l0aBufId_ ^ k;
            WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + slot); // 申请缓冲
            LoadPToL0A(runInfo, k);
            if (k == 0U) {
                WaitFlag<HardEvent::MTE2_MTE1>(V_L1_EVENT0 + kv); // 只等一次
            }
            LoadVToL0B(runInfo, kv, k);
            SetFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + slot); // 本轮装载完成

            WaitFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + slot);
            MatmulPV(runInfo, k, k == 0U);                  // 装完立刻算
            SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + slot); // 读完即释放（不等算完）
        }
        SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + l0cBufId_);

        SetFlag<HardEvent::MTE1_MTE2>(V_L1_EVENT0 + kv); // 无条件归还
    }

    __aicore__ inline void FixpipeMm2(const RunInfoMxfp8SoftmaxFp16& runInfo)
    {
        // ===== C2：一次 Fixpipe、SplitM 双目标（AIV0/AIV1 各 64 行×128 列，NZ→ND）=====
        WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + l0cBufId_);
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = static_cast<uint16_t>(constInfo_.dSize);
        fixpipeParams.mSize = static_cast<uint16_t>(S1_BASE_NUM); // M = 128（SplitM 不按尾块缩）
        fixpipeParams.srcStride = static_cast<uint16_t>((S1_BASE_NUM + 15U) / 16U * 16U);
        fixpipeParams.dstStride = static_cast<uint16_t>(constInfo_.dSize);
        fixpipeParams.quantPre = QuantMode_t::NoQuant;
        fixpipeParams.unitFlag = 3U; // 与 MatmulPV 最后一轮的 unitFlag 同源
        fixpipeParams.dualDstCtl = 1U;
        fixpipeParams.subBlockId = 0U;
        fixpipeParams.params.ndNum = 1U;
        fixpipeParams.params.srcNdStride = 0U;
        fixpipeParams.params.dstNdStride = 0U;
        // pv 双缓冲：按 loop % 2 选择缓冲；ComputeVec2 比 Phase1 晚 PRELOAD_N 个 task，单缓冲会被覆写
        const uint32_t pvSlot = runInfo.loop % UB_MM2RES_BUFCNT;
        if (runInfo.isFirstS2Loop) {
            // 本行块首个 S2 块：o_acc 即 pv，Fixpipe 直接写入 acc（省 32KB 读写）
            Fixpipe<float, float, QFA_CFG_ROW_MAJOR_UB>(accObj_, l0c_[l0cBufId_ * (L0C_SLOT_SIZE / sizeof(float))],
                                                        fixpipeParams);
        } else {
            Fixpipe<float, float, QFA_CFG_ROW_MAJOR_UB>(mm2ResObj_[pvSlot * (UB_MM2RES_SLOT_SIZE / sizeof(float))],
                                                        l0c_[l0cBufId_ * (L0C_SLOT_SIZE / sizeof(float))],
                                                        fixpipeParams);
        }
        SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + l0cBufId_);
        l0cBufId_ ^= 1U;
    }

    // block 层资源初始化：事件计数（Alloc/Free）与 Tensor 基址（Init/Release），基址见 common_def
    __aicore__ inline void AllocEventID()
    {
        SetFlag<HardEvent::MTE1_MTE2>(K_L1_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(K_L1_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(Q_L1_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(Q_L1_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(V_L1_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(V_L1_EVENT1);
        SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
        SetFlag<HardEvent::M_MTE1>(L0AB_EVENT1);
        SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
        SetFlag<HardEvent::FIX_M>(L0C_EVENT1);
    }

    // 收尾：等待剩余的「缓冲空闲」事件（与 AllocEventID 一一对应）
    __aicore__ inline void FreeEventID()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(K_L1_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(K_L1_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(V_L1_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(V_L1_EVENT1);
        WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT1);
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);
    }

    __aicore__ inline void InitTensors()
    {
        AllocEventID();
        qL1_ = LocalTensor<QUANT_T>(TPosition::A1, L1_Q_BASE, L1_Q_BUFCNT * L1_Q_SLOT_SIZE);
        qScaleL1_ = LocalTensor<SCALE_T>(TPosition::A1, L1_QSCALE_BASE, L1_QSCALE_BUFCNT * L1_QSCALE_SLOT_SIZE);
        kL1_ = LocalTensor<QUANT_T>(TPosition::A1, L1_K_BASE, L1_K_BUFCNT * L1_K_SLOT_SIZE);
        kScaleL1_ = LocalTensor<SCALE_T>(TPosition::A1, L1_KSCALE_BASE, L1_KSCALE_BUFCNT * L1_KSCALE_SLOT_SIZE);
        vL1_ = LocalTensor<QUANT_T>(TPosition::A1, L1_V_BASE, L1_V_BUFCNT * L1_V_SLOT_SIZE);
        mm2ResObj_ = LocalTensor<float>(TPosition::VECCALC, UB_MM2RES_BASE,
                                        UB_MM2RES_BUFCNT * (UB_MM2RES_SLOT_SIZE / sizeof(float)));
        accObj_ = LocalTensor<float>(TPosition::VECCALC, UB_ACC_BASE, UB_ACC_SIZE / sizeof(float));
        vScaleL1_ = LocalTensor<SCALE_T>(TPosition::A1, L1_VSCALE_BASE, L1_VSCALE_BUFCNT * L1_VSCALE_SLOT_SIZE);
        pL1_ = LocalTensor<QUANT_T>(TPosition::A1, L1_P_BASE, L1_P_BUFCNT * L1_P_SLOT_SIZE);
        pScaleL1_ = LocalTensor<SCALE_T>(TPosition::A1, L1_PSCALE_BASE, L1_PSCALE_BUFCNT * L1_PSCALE_SLOT_SIZE);
        // pscale 网格恒为 E8M0 127（指数基准恒定：k_i == k_final），一次性填满 L1 的 3 个 pSlot，
        // 此后 LoadPToL0A 只读。
        // E8M0_ONE_PAIR 在 32B block 内重复 → 全部字节 0x7F = E8M0 的 127（=2^0=1.0）。
        InitConstValueParams<uint16_t> pScaleInitParams(
            1U, static_cast<uint16_t>(L1_PSCALE_BUFCNT * L1_PSCALE_SLOT_SIZE / FILL_UNIT_BYTES), 0U,
            static_cast<uint16_t>(E8M0_ONE_PAIR));
        Fill(pScaleL1_.template ReinterpretCast<uint16_t>(), pScaleInitParams);
        AscendC::PipeBarrier<PIPE_MTE2>();
        // Fill 走 MTE2，首次 LoadPToL0A 的 MTE1 LoadData 需要显式 MTE2→MTE1 同步；
        // 在 Init 内成对 Set/Wait 同步等待（一次性，不占用任务期信用）。
        SetFlag<HardEvent::MTE2_MTE1>(K_L1_EVENT0);
        WaitFlag<HardEvent::MTE2_MTE1>(K_L1_EVENT0);
        static_assert(L1_TOTAL_SIZE <= 512U * 1024U, "L1 overflow");

        // L0：Q 与 P 共用 L0A 的那对缓冲，K 与 V 共用 L0B 的那对缓冲
        qL0A_ = LocalTensor<mx_fp8_e4m3_t>(TPosition::A2, 0U, L0A_TOTAL_SIZE);
        pL0A_ = LocalTensor<mx_fp8_e4m3_t>(TPosition::A2, 0U, L0A_TOTAL_SIZE);
        kL0B_ = LocalTensor<mx_fp8_e4m3_t>(TPosition::B2, 0U, L0B_TOTAL_SIZE);
        vL0B_ = LocalTensor<mx_fp8_e4m3_t>(TPosition::B2, 0U, L0B_TOTAL_SIZE);
        // LocalTensor 第三参是「元素个数」：L0C 是 float，必须除以 sizeof(float)
        l0c_ = LocalTensor<float>(TPosition::CO1, 0U, L0C_TOTAL_SIZE / sizeof(float));
        mm1ResUB_ = LocalTensor<SoftmaxType>(TPosition::VECCALC, UB_MM1RES_BASE,
                                             UB_MM1RES_BUFCNT * (UB_MM1RES_SLOT_SIZE / sizeof(SoftmaxType)));
        static_assert(L0C_TOTAL_SIZE <= 256U * 1024U, "L0C overflow");
    }

    __aicore__ inline void ReleaseTensors()
    {
        FreeEventID();
    }
};

} // namespace CraLatestFdKernel

#endif // CRA_LFD_QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_SOFTMAX_FP16_H_
