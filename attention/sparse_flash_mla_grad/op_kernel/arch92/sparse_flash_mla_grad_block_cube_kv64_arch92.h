/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sparse_flash_mla_grad_block_cube_kv64_arch92.h
 * \brief
 */

#ifndef SPARSE_FLASH_MLA_GRAD_BLOCK_CUBE_KV64_ARCH92_H
#define SPARSE_FLASH_MLA_GRAD_BLOCK_CUBE_KV64_ARCH92_H

#include "sparse_flash_mla_grad_block_cube_arch92.h"

namespace SfagBaseApi {

// Both LoadData operations use MTE1. The B completion event covers both,
// matching the common MatmulK/MatmulN protocol. Preserve both backward events.
template <typename A, typename B, typename C, uint32_t baseM, uint32_t baseN, uint32_t baseK, ABLayout AL, ABLayout BL,
          typename L0AType, typename L0BType>
__aicore__ inline void Kv64Matmul(const LocalTensor<A>& a, const LocalTensor<B>& b, L0AType& aBuffers,
                                  L0BType& bBuffers, const LocalTensor<C>& c, MMParam& param)
{
    if (param.singleN > baseN) {
        MatmulN<A, B, C, baseM, baseN, baseK, AL, BL>(a, b, aBuffers, bBuffers, c, param);
    } else {
        auto ab = aBuffers.Get();
        ab.template Wait<HardEvent::M_MTE1>();
        auto at = ab.template GetTensor<A>();
        LoadDataToL0A(at, a, param, 0, GetLoadK(param), param.singleM);
        auto bb = bBuffers.Get();
        bb.template Wait<HardEvent::M_MTE1>();
        auto bt = bb.template GetTensor<B>();
        LoadDataToL0B(bt, b, param, 0, GetLoadK(param), GetLoadN(param));
        bb.template Set<HardEvent::MTE1_M>();
        bb.template Wait<HardEvent::MTE1_M>();
        MmadParams mp;
        mp.m = param.singleM == 1 ? 16 : param.singleM;
        mp.n = param.singleN;
        mp.k = param.singleK;
        mp.cmatrixInitVal = param.isOutKFisrt;
        mp.cmatrixSource = false;
        mp.unitFlag = param.unitFlag;
        Mmad(c, at, bt, mp);
        ab.template Set<HardEvent::M_MTE1>();
        bb.template Set<HardEvent::M_MTE1>();
    }
}

TEMPLATES_DEF
class FAGBlockCubeKv64 {
public:
    static_assert(PathTraits<Path>::kv64 && !IsDETER && !IsOriKVSparse && !IsCmpKVSparse &&
                  (uint32_t)s2TemplateType == 64 && (uint32_t)dTemplateType == 512);
    static constexpr uint32_t CUBE_BASEM = 128;
    static constexpr uint32_t CUBE_BASEN = 64;
    static constexpr uint32_t CUBE_BASEK = 256;
    static constexpr uint32_t HEAD_DIM_ALIGN = 512;
    static constexpr uint32_t L0_SINGLE_BUFFER_SIZE = 32 * 1024;

    // GM input tensors
    GlobalTensor<INPUT_TYPE> queryGm, oriKVGm, cmpKVGm, dyGm;

    TPipe* pipe;
    // L1 buffer ownership
    BufferManager<BufferType::L1>* l1BufferManagerPtr;

    BuffersPolicySingleBuffer<BufferType::L1> qL1Buf[2];
    BuffersPolicySingleBuffer<BufferType::L1> dYL1Buf[2];
    BuffersPolicySingleBuffer<BufferType::L1> kvTileL1Buf[3];
    // Double-buffered L0A and L0B
    BufferManager<BufferType::L0A> l0aBufferManager;
    BufferManager<BufferType::L0B> l0bBufferManager;
    BuffersPolicyDB<BufferType::L0A> l0aBuf;
    BuffersPolicyDB<BufferType::L0B> l0bBuf;

    BufferManager<BufferType::L0C> l0cBufferManager;
    BuffersPolicyDB<BufferType::L0C> commonl0CBuf;
    BuffersPolicySingleBuffer<BufferType::L0C> dqResidentBuf;

    __aicore__ inline void SetCubeBlockParams(TPipe* pipe, SFagTilingType tilingData,
                                              BufferManager<BufferType::L1>* l1BuffMgr);
    __aicore__ inline void InitGlobalBuffer(GM_ADDR query, GM_ADDR ori_kv, GM_ADDR cmp_kv, GM_ADDR d_out,
                                            GM_ADDR workspace);
    __aicore__ inline void InitCubeBuffer(FagConstInfo& constInfo);
    __aicore__ inline void UnInitBuffers();
    __aicore__ inline void IterateMmDyV(LocalTensor<CALC_TYPE>& mm1ResTensor,
                                        const GlobalTensor<INPUT_TYPE>& selectedVWorkSpaceGm, FagConstInfo& constInfo,
                                        FagRunInfo& runInfo); // mm1
    __aicore__ inline void IterateMmQK(LocalTensor<CALC_TYPE>& mm2ResTensor,
                                       const GlobalTensor<INPUT_TYPE>& selectedKWorkSpaceGm, FagConstInfo& constInfo,
                                       FagRunInfo& runInfo); // mm2
    template <typename T, bool IS_WRITE_UB>
    __aicore__ inline void IterateMmDsK(typename DqkvResPos<T, IS_WRITE_UB>::PosType outTensor,
                                        const GlobalTensor<INPUT_TYPE>& selectedKWorkSpaceGm,
                                        BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& dSL1Buf,
                                        FagConstInfo& constInfo, FagRunInfo& runInfo); // mm3 dq
    template <typename T, bool IS_WRITE_UB>
    __aicore__ inline void IterateMmDsQ(typename DqkvResPos<T, IS_WRITE_UB>::PosType outTensor,
                                        BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& dSL1Buf,
                                        FagConstInfo& constInfo, FagRunInfo& runInfo); // mm4 dk
    template <typename T, bool IS_WRITE_UB>
    __aicore__ inline void IterateMmPDy(typename DqkvResPos<T, IS_WRITE_UB>::PosType outTensor,
                                        BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& pL1Buf,
                                        FagConstInfo& constInfo, FagRunInfo& runInfo); // mm5 dv
    __aicore__ inline void GetCubeVecSharedParams(FagRunInfo& runInfo);
    // Caller uses the opposite query slot after the previous query's last dK/dV.
    __aicore__ inline void PrefetchQueryDy(int64_t queryIndex, uint32_t slot);
    __aicore__ inline void PrefetchKV(const GlobalTensor<INPUT_TYPE>& selectedKWorkSpaceGm, FagConstInfo& constInfo,
                                      FagRunInfo& runInfo);

private:
    template <bool first>
    __aicore__ inline void ComputeScores(LocalTensor<CALC_TYPE>& out, FagRunInfo& run);
    template <bool key, typename T, bool writeUb>
    __aicore__ inline void ComputeKvGrad(typename DqkvResPos<T, writeUb>::PosType out,
                                         BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& weights,
                                         FagRunInfo& run);
};

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::SetCubeBlockParams(TPipe* pipe, SFagTilingType tilingData,
                                                                           BufferManager<BufferType::L1>* l1BuffMgr)
{
    this->pipe = pipe;
    this->l1BufferManagerPtr = l1BuffMgr;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::InitGlobalBuffer(GM_ADDR query, GM_ADDR ori_kv, GM_ADDR cmp_kv,
                                                                         GM_ADDR d_out, GM_ADDR workspace)
{
    queryGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)query);
    oriKVGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)ori_kv);
    cmpKVGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)cmp_kv);
    dyGm.SetGlobalBuffer((__gm__ INPUT_TYPE*)d_out);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::InitCubeBuffer(FagConstInfo& constInfo)
{
    SetMMRowMajor();
    // Q and dY have two G64 slots each. Each KV tile stays in L1 through dQ.
    for (uint32_t slot = 0; slot < 2; ++slot) {
        qL1Buf[slot].Init(*l1BufferManagerPtr, 64 * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
        dYL1Buf[slot].Init(*l1BufferManagerPtr, 64 * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
    }

    for (uint32_t i = 0; i < 3; ++i) {
        kvTileL1Buf[i].Init(*l1BufferManagerPtr, CUBE_BASEN * HEAD_DIM_ALIGN * sizeof(INPUT_TYPE));
    }

    // init l0a l0b buffer
    l0aBufferManager.Init(pipe, L0_MAX_SIZE);
    l0bBufferManager.Init(pipe, L0_MAX_SIZE);
    l0aBuf.Init(l0aBufferManager, L0_SINGLE_BUFFER_SIZE);
    l0bBuf.Init(l0bBufferManager, L0_SINGLE_BUFFER_SIZE);

    // init l0c buffer
    l0cBufferManager.Init(pipe, L0C_MAX_SIZE); // 256 * 1024
    commonl0CBuf.Init(l0cBufferManager, L0C_MAX_SIZE / 4);
    dqResidentBuf.Init(l0cBufferManager, L0C_MAX_SIZE / 2);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::UnInitBuffers()
{
    // Called once after the main pipeline drains, while its TPipe is still active.
    // Only owning policies release events; Buffer copies share those event IDs.
    dqResidentBuf.Uninit(l0cBufferManager);
    commonl0CBuf.Uninit(l0cBufferManager);
    l0aBuf.Uninit(l0aBufferManager);
    l0bBuf.Uninit(l0bBufferManager);

    for (uint32_t i = 0; i < 3; ++i) {
        kvTileL1Buf[i].Uninit(*l1BufferManagerPtr);
    }

    for (uint32_t slot = 0; slot < 2; ++slot) {
        qL1Buf[slot].Uninit(*l1BufferManagerPtr);
        dYL1Buf[slot].Uninit(*l1BufferManagerPtr);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::PrefetchQueryDy(int64_t queryIndex, uint32_t slot)
{
    // queryIndex identifies a contiguous G64 row, including the two head
    // halves of a physical G128 query. KV/mask indexing remains physical.
    // Preserve each slot until its last dK/dV L1->L0 load has completed.
    auto dyBuffer = dYL1Buf[slot].Get();
    auto qBuffer = qL1Buf[slot].Get();
    Nd2NzParams params;
    params.ndNum = 1;
    params.nValue = 64;
    params.dValue = 512;
    params.srcNdMatrixStride = 0;
    params.srcDValue = 512;
    params.dstNzC0Stride = 64;
    params.dstNzNStride = 1;
    params.dstNzMatrixStride = 0;
    int64_t offset = queryIndex * 64 * 512;
    dyBuffer.template Wait<HardEvent::MTE1_MTE2>();
    DataCopy(dyBuffer.template GetTensor<INPUT_TYPE>(), dyGm[offset], params);
    dyBuffer.template Set<HardEvent::MTE2_MTE1>();
    qBuffer.template Wait<HardEvent::MTE1_MTE2>();
    DataCopy(qBuffer.template GetTensor<INPUT_TYPE>(), queryGm[offset], params);
    qBuffer.template Set<HardEvent::MTE2_MTE1>();
    // The first dOV/QK consumer waits on MTE2_MTE1 in the following query.
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::PrefetchKV(const GlobalTensor<INPUT_TYPE>& selectedKWorkSpaceGm,
                                                                   FagConstInfo& constInfo, FagRunInfo& runInfo)
{
    if (runInfo.commonRunInfo.s2RealSize == 0) {
        return;
    }
    auto kvBuffer = kvTileL1Buf[runInfo.kvL1Slot].Get();
    kvBuffer.template Wait<HardEvent::MTE1_MTE2>();

    Nd2NzParams kvParams;
    kvParams.ndNum = 1;
    kvParams.nValue = runInfo.commonRunInfo.s2RealSize;
    kvParams.dValue = 512;
    kvParams.srcNdMatrixStride = 0;
    kvParams.srcDValue = constInfo.commonConstInfo.mm1Kb;
    kvParams.dstNzC0Stride = AlignTo16(runInfo.commonRunInfo.s2RealSize);
    kvParams.dstNzNStride = 1;
    kvParams.dstNzMatrixStride = 0;
    auto kvGlobalTensor = runInfo.isOriKV ? oriKVGm : cmpKVGm;
    DataCopy(kvBuffer.template GetTensor<INPUT_TYPE>(), kvGlobalTensor[runInfo.kSelectedWsAddr], kvParams);
    kvBuffer.template Set<HardEvent::MTE2_MTE1>();
    // The dOV consumer waits one pipeline iteration later. dQ releases the slot.
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::GetCubeVecSharedParams(FagRunInfo& runInfo) {}

TEMPLATES_DEF_NO_DEFAULT
template <bool first>
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::ComputeScores(LocalTensor<CALC_TYPE>& out, FagRunInfo& run)
{
    auto left = first ? dYL1Buf[run.sTaskIdMod2].Get() : qL1Buf[run.sTaskIdMod2].Get();
    if (!run.isS1IdxNoChange) {
        left.template Wait<HardEvent::MTE2_MTE1>();
    }
    const uint32_t rows = run.commonRunInfo.s2RealSize;
    if (rows == 0) {
        return;
    }
    auto acc = commonl0CBuf.Get();
    acc.template Wait<HardEvent::FIX_M>();
    auto kv = kvTileL1Buf[run.kvL1Slot].Get();
    if constexpr (first) {
        kv.template Wait<HardEvent::MTE2_MTE1>();
    }
#pragma unroll 2
    for (uint32_t k = 0; k < HEAD_DIM_ALIGN; k += CUBE_BASEK) {
        MMParam param = {64, rows, CUBE_BASEK, false, true, true, k == 0};
        param.unitFlag = UNITFLAG_DISABLE;
        Kv64Matmul<INPUT_TYPE, INPUT_TYPE, CALC_TYPE, CUBE_BASEM, CUBE_BASEN, CUBE_BASEK, ABLayout::MK, ABLayout::KN>(
            left.template GetTensor<INPUT_TYPE>()[64 * k], kv.template GetTensor<INPUT_TYPE>()[AlignTo16(rows) * k],
            l0aBuf, l0bBuf, acc.template GetTensor<CALC_TYPE>(), param);
    }
    acc.template Set<HardEvent::M_FIX>();
    acc.template Wait<HardEvent::M_FIX>();
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fix;
    fix.unitFlag = UNITFLAG_DISABLE;
    fix.nSize = (rows + 7) >> 3 << 3;
    fix.mSize = 64;
    fix.srcStride = 64;
    fix.dstStride = 128; // Vector kernels use a 128-element row pitch.
    fix.dualDstCtl = 0;
    fix.subBlockId = 0;
    fix.params.ndNum = 1;
    fix.params.srcNdStride = 0;
    fix.params.dstNdStride = 0;
    Fixpipe<CALC_TYPE, CALC_TYPE, PFA_CFG_ROW_MAJOR_UB>(out, acc.template GetTensor<CALC_TYPE>(), fix);
    acc.template Set<HardEvent::FIX_M>();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::IterateMmDyV(
    LocalTensor<CALC_TYPE>& mm1ResTensor, const GlobalTensor<INPUT_TYPE>& selectedVWorkSpaceGm, FagConstInfo& constInfo,
    FagRunInfo& runInfo)
{
    ComputeScores<true>(mm1ResTensor, runInfo);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::IterateMmQK(
    LocalTensor<CALC_TYPE>& mm2ResTensor, const GlobalTensor<INPUT_TYPE>& selectedKWorkSpaceGm, FagConstInfo& constInfo,
    FagRunInfo& runInfo)
{
    ComputeScores<false>(mm2ResTensor, runInfo);
}

TEMPLATES_DEF_NO_DEFAULT
template <typename T, bool IS_WRITE_UB>
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::IterateMmDsK(
    typename DqkvResPos<T, IS_WRITE_UB>::PosType outTensor, const GlobalTensor<INPUT_TYPE>& selectedKWorkSpaceGm,
    BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& dSL1Buf, FagConstInfo& constInfo, FagRunInfo& runInfo)
{
    static_assert(IsSameType<T, bfloat16_t>::value && !IS_WRITE_UB);
    auto acc = dqResidentBuf.Get();
    if (!runInfo.isS1IdxNoChange) {
        acc.template Wait<HardEvent::FIX_M>();
    }
    const uint32_t rows = runInfo.commonRunInfo.s2RealSize;
    if (rows != 0) {
        auto kv = kvTileL1Buf[runInfo.kvL1Slot].Get();
        MMParam param = {64, HEAD_DIM_ALIGN, rows, false, false, true, !runInfo.isS1IdxNoChange};
        Kv64Matmul<INPUT_TYPE, INPUT_TYPE, CALC_TYPE, CUBE_BASEM, 256, 128, ABLayout::MK, ABLayout::KN>(
            dSL1Buf.Get().template GetTensor<INPUT_TYPE>(), kv.template GetTensor<INPUT_TYPE>(), l0aBuf, l0bBuf,
            acc.template GetTensor<CALC_TYPE>(), param);
        kv.template Set<HardEvent::MTE1_MTE2>();
    }
    if (runInfo.isNextS1IdxNoChange) {
        return;
    }

    acc.template Set<HardEvent::M_FIX>();
    acc.template Wait<HardEvent::M_FIX>();
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fix;
    fix.nSize = HEAD_DIM_ALIGN;
    fix.mSize = 64;
    fix.srcStride = 64;
    fix.dstStride = HEAD_DIM_ALIGN;
    fix.dualDstCtl = 0;
    fix.params.ndNum = 1;
    fix.params.srcNdStride = 0;
    fix.params.dstNdStride = 0;
    float scale = static_cast<float>(constInfo.scaleValue);
    fix.quantPre = QuantMode_t::QF322BF16_PRE;
    fix.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t*>(&scale));
    static constexpr FixpipeConfig config = {CO2Layout::ROW_MAJOR, false};
    Fixpipe<T, CALC_TYPE, config>(outTensor[runInfo.commonRunInfo.queryOffset], acc.template GetTensor<CALC_TYPE>(),
                                  fix);
    acc.template Set<HardEvent::FIX_M>();
}

TEMPLATES_DEF_NO_DEFAULT
template <bool key, typename T, bool writeUb>
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::ComputeKvGrad(
    typename DqkvResPos<T, writeUb>::PosType out, BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& weights,
    FagRunInfo& run)
{
    auto query = key ? qL1Buf[run.sTaskIdMod2].Get() : dYL1Buf[run.sTaskIdMod2].Get();
    const uint32_t rows = run.commonRunInfo.s2RealSize;
    if (rows != 0) {
        constexpr uint32_t columns = 256;
        const auto outputOffset = key ? run.mm4ResWsAddr : run.mm5ResWsAddr;
        SetAtomicAdd<CALC_TYPE>();
#pragma unroll 2
        for (uint32_t n = 0; n < HEAD_DIM_ALIGN; n += columns) {
            auto acc = commonl0CBuf.Get();
            acc.template Wait<HardEvent::FIX_M>();
            MMParam param = {rows, columns, 64, true, false, true, true};
            param.unitFlag = UNITFLAG_DISABLE;
            Kv64Matmul<INPUT_TYPE, INPUT_TYPE, CALC_TYPE, CUBE_BASEM, columns, 128, ABLayout::MK, ABLayout::KN>(
                weights.Get().template GetTensor<INPUT_TYPE>(), query.template GetTensor<INPUT_TYPE>()[64 * n], l0aBuf,
                l0bBuf, acc.template GetTensor<CALC_TYPE>(), param);
            acc.template Set<HardEvent::M_FIX>();
            acc.template Wait<HardEvent::M_FIX>();
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> fix;
            fix.unitFlag = UNITFLAG_DISABLE;
            fix.nSize = columns;
            fix.mSize = rows;
            fix.srcStride = AlignTo16(rows);
            fix.dstStride = HEAD_DIM_ALIGN;
            fix.dualDstCtl = 0;
            fix.params.ndNum = 1;
            fix.params.srcNdStride = 0;
            fix.params.dstNdStride = 0;
            static constexpr FixpipeConfig config = {CO2Layout::ROW_MAJOR, writeUb};
            Fixpipe<T, CALC_TYPE, config>(out[outputOffset + n], acc.template GetTensor<CALC_TYPE>(), fix);
            acc.template Set<HardEvent::FIX_M>();
        }
        SetAtomicNone();
    }
    if (!run.isNextS1IdxNoChange) {
        query.template Set<HardEvent::MTE1_MTE2>();
    }
}

TEMPLATES_DEF_NO_DEFAULT
template <typename T, bool IS_WRITE_UB>
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::IterateMmDsQ(
    typename DqkvResPos<T, IS_WRITE_UB>::PosType outTensor,
    BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& dSL1Buf, FagConstInfo& constInfo, FagRunInfo& runInfo)
{
    ComputeKvGrad<true, T, IS_WRITE_UB>(outTensor, dSL1Buf, runInfo);
}

TEMPLATES_DEF_NO_DEFAULT
template <typename T, bool IS_WRITE_UB>
__aicore__ inline void FAGBlockCubeKv64<TEMPLATE_ARGS>::IterateMmPDy(
    typename DqkvResPos<T, IS_WRITE_UB>::PosType outTensor,
    BuffersPolicySingleBuffer<BufferType::L1, SyncType::NO_SYNC>& pL1Buf, FagConstInfo& constInfo, FagRunInfo& runInfo)
{
    ComputeKvGrad<false, T, IS_WRITE_UB>(outTensor, pL1Buf, runInfo);
}

DEFINE_CUBE_BLOCK_TRAITS(FAGBlockCubeKv64);
} // namespace SfagBaseApi
#endif
