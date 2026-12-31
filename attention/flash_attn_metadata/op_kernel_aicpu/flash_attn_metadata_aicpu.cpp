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
 * \file flash_attn_metadata_aicpu.cpp
 * \brief
 */

#include "flash_attn_metadata_aicpu.h"
#include <cmath>
#include <cstdio>
#include <numeric>
#include <algorithm>
#include "log.h"
#include "status.h"
#include "flash_attn_grad_metadata_impl.h"
#include "arch35/flash_attn_grad_metadata_split.h"
#include "arch92/flash_attn_grad_metadata_split_arch92.h"
#include "../../common/op_kernel/aicpu_common.h"
#include "../../flash_attn/op_host/arch35/flash_attn_kernel_config_arch35.h"
#include "../../flash_attn/op_host/arch92/fa_adjust_sinner_souter_arch92.h"

namespace aicpu::fa_metadata {
using namespace optiling;

namespace {
// FAG uses cu_seqlens exclusively for physical packed offsets, and seqused
// (when present) for the effective attention rectangle within each batch.
bool CheckFagSequence(const std::vector<int64_t>& cu, const std::vector<int64_t>& used, int64_t batchSize,
                      int64_t maxSeqlen, bool isTnd, const char* name)
{
    if (!isTnd) {
        if (!cu.empty()) {
            KERNEL_LOG_ERROR("FAG %s cu_seqlens is supported only for TND layout", name);
            return false;
        }
        if (used.empty()) {
            return true;
        }
        // Optional per the interface doc (seqused or max_seqlen, one of the
        // two): when this side provides seqused, max_seqlen may be omitted.
        // Skip the upper-bound check in that case; the missing-side
        // requirement (max as the default fill source) is enforced in
        // ParamsCheck.
        if (batchSize <= 0 || used.size() != static_cast<size_t>(batchSize)) {
            KERNEL_LOG_ERROR("FAG %s seqused requires B entries", name);
            return false;
        }
        for (size_t i = 0; i < used.size(); ++i) {
            if (used[i] < 0 || (maxSeqlen >= 0 && used[i] > maxSeqlen)) {
                KERNEL_LOG_ERROR("FAG %s seqused at batch %zu must be in [0, physical S]", name, i);
                return false;
            }
        }
        return true;
    }
    if (batchSize <= 0 || maxSeqlen < 0 || cu.size() != static_cast<size_t>(batchSize) + 1 || cu[0] != 0) {
        KERNEL_LOG_ERROR("FAG %s requires B+1 cumulative lengths starting at zero and non-negative max_seqlen", name);
        return false;
    }
    if (!used.empty() && used.size() != static_cast<size_t>(batchSize)) {
        KERNEL_LOG_ERROR("FAG %s seqused must have exactly B entries", name);
        return false;
    }
    for (size_t i = 0; i < static_cast<size_t>(batchSize); ++i) {
        if (cu[i + 1] < cu[i] || cu[i + 1] - cu[i] > maxSeqlen) {
            KERNEL_LOG_ERROR("FAG %s physical length at batch %zu must be in [0, max_seqlen]", name, i);
            return false;
        }
        if (!used.empty() && (used[i] < 0 || used[i] > cu[i + 1] - cu[i])) {
            KERNEL_LOG_ERROR("FAG %s seqused at batch %zu must be in [0, physical length]", name, i);
            return false;
        }
    }
    return true;
}
} // namespace

uint32_t FlashAttnMetadataCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_LOG_INFO("FlashAttnMetadata Compute enter.");
    bool success = Prepare(ctx);
    KERNEL_CHECK_FALSE(success, FA_KERNEL_STATUS_PARAM_INVALID, "Prepare data failed!");

    LoadBalance::SectionStreamKResult splitRes{};
    success = BalanceSchedule(splitRes);
    KERNEL_CHECK_FALSE(success, FA_KERNEL_STATUS_PARAM_INVALID, "Schedule load balance failed!");

    success = GenMetadata(splitRes);
    KERNEL_CHECK_FALSE(success, FA_KERNEL_STATUS_PARAM_INVALID, "Generate balance result failed!");

    const uint32_t fagStatus = ComputeFagMetadata(splitRes);
    if (fagStatus != FA_KERNEL_STATUS_OK) {
        return fagStatus;
    }

    KERNEL_LOG_INFO("FlashAttnMetadata Compute success.");
    return FA_KERNEL_STATUS_OK;
}

bool FlashAttnMetadataCpuKernel::GenFagMetadataArch92(uint32_t sectionNum)
{
    KERNEL_CHECK_FALSE(aicCoreNum_ > 0 && aicCoreNum_ <= fag_arch92::MAX_CORES && aivCoreNum_ == aicCoreNum_, false,
                       "arch92 FAG requires 1..80 core pairs and AIC:AIV=1:1");
    const bool isTnd = (layoutQ_ == "TND");
    KERNEL_CHECK_FALSE(
        (isTnd || layoutQ_ == "BSND" || layoutQ_ == "BNSD") && layoutKv_ == layoutQ_ && layoutOut_ == layoutQ_, false,
        "arch92 FAG requires matching BSND/BNSD/TND layouts");
    KERNEL_CHECK_FALSE(numHeadsQ_ > 0 && numHeadsKv_ > 0 && numHeadsQ_ % numHeadsKv_ == 0, false,
                       "arch92 FAG requires positive N1/N2 and N1 divisible by N2");
    // D/Dv 口径与 flash_attn_grad 的 IsSupportedHeadDimPair 一致：一般 Dv==D，
    // 唯一例外是 rope 组合 D=192/Dv=128。FAG 的分核 metadata 本身与 D 无关。
    const bool fagHeadDimOk =
        headDim_ > 0 && headDim_ <= 768 && (headDimV_ == headDim_ || (headDim_ == 192 && headDimV_ == 128));
    KERNEL_CHECK_FALSE(fagHeadDimOk, false, "arch92 FAG requires 0<D=Dv<=768, or the pair D=192/Dv=128");
    auto hasData = [](Tensor* tensor) { return tensor != nullptr && tensor->NumElements() > 0; };
    KERNEL_CHECK_FALSE(isTnd == (hasData(cuSeqlensQ_) && hasData(cuSeqlensKv_)), false,
                       "arch92 FAG cu_seqlens must be present exactly for TND");
    if (isTnd) {
        KERNEL_CHECK_FALSE(batchSize_ > 0, false, "arch92 TND requires B > 0");
        const auto cuQ = GetTensorDataAsInt64(cuSeqlensQ_);
        const auto cuK = GetTensorDataAsInt64(cuSeqlensKv_);
        KERNEL_CHECK_FALSE(
            cuQ.size() == static_cast<size_t>(batchSize_) + 1 && cuK.size() == static_cast<size_t>(batchSize_) + 1,
            false, "arch92 TND cu_seqlens size mismatch");
        int64_t maxS1 = 0;
        int64_t maxS2 = 0;
        int64_t allNonEmpty = 1;
        for (int64_t i = 0; i < batchSize_; ++i) {
            const int64_t sq = static_cast<int64_t>(cuQ[i + 1]) - static_cast<int64_t>(cuQ[i]);
            const int64_t sk = static_cast<int64_t>(cuK[i + 1]) - static_cast<int64_t>(cuK[i]);
            KERNEL_CHECK_FALSE(sq >= 0 && sk >= 0, false, "arch92 TND cu_seqlens must be nondecreasing");
            maxS1 = std::max(maxS1, sq);
            maxS2 = std::max(maxS2, sk);
            if (sq <= 0 || sk <= 0) {
                allNonEmpty = 0;
            }
        }
        KERNEL_CHECK_FALSE(maxS1 > 0 && maxS2 > 0, false, "arch92 TND requires non-empty sequences");
        // arch92 TND uses the dense B*N1*maxS1Outer*maxS2Outer task grid, like
        // BSND. Per-batch real lengths only prune invalid blocks in the kernel.
        const int64_t offset =
            static_cast<int64_t>(METADATA_STRIDE) +
            static_cast<int64_t>(sectionNum) * (static_cast<int64_t>(aicCoreNum_) + aivCoreNum_) * METADATA_STRIDE;
        KERNEL_CHECK_FALSE(metadata_ != nullptr && metadata_->GetData() != nullptr && offset <= fag_arch92::MAX_I32 &&
                               metadata_->NumElements() >= offset + fag_arch92::ELEMENTS2,
                           false, "arch92 FAG output needs an additional 586 int32 elements after FA/FD");
        auto* base = static_cast<FA_METADATA_T*>(metadata_->GetData());
        fag_arch92::Params params{batchSize_,  numHeadsQ_, numHeadsKv_, maxS1,    maxS2,
                                  aicCoreNum_, maskMode_,  winLeft_,    winRight_};
        params.d = headDim_;
        params.dv = headDimV_;
        params.tnd = true;
        params.hasSeqused = hasData(sequsedQ_) || hasData(sequsedKv_);
        fag_arch92::Split split{};
        // Balance valid blocks across cores for variable TND; the deterministic
        // kernel ignores these intervals (closed-form on-device schedule).
        // A present seqused tensor (host-validated, per tensor) refines the
        // per-batch length the split cost model sees, like the kernel.
        std::vector<int64_t> sequsedQ;
        std::vector<int64_t> sequsedKv;
        if (hasData(sequsedQ_)) {
            sequsedQ = GetTensorDataAsInt64(sequsedQ_);
        }
        if (hasData(sequsedKv_)) {
            sequsedKv = GetTensorDataAsInt64(sequsedKv_);
        }
        KERNEL_CHECK_FALSE((sequsedQ.empty() || sequsedQ.size() == static_cast<size_t>(batchSize_)) &&
                               (sequsedKv.empty() || sequsedKv.size() == static_cast<size_t>(batchSize_)),
                           false, "arch92 TND seqused size mismatch");
        KERNEL_CHECK_FALSE(fag_arch92::BuildTnd(params, cuQ, cuK, sequsedQ, sequsedKv, split), false,
                           "Invalid arch92 TND split parameters");
        fag_arch92::Params swzParams = params;
        swzParams.mask = (maskMode_ == 4 && winLeft_ == -1 && winRight_ == -1) ? 0 : maskMode_;
        fag_arch92::SwizzleMeta swz = fag_arch92::BuildTndSwizzleMeta(swzParams, split, cuQ, cuK, sequsedQ, sequsedKv);
        // Prefer the newer TND swizzle whenever it is eligible; otherwise keep
        // the legacy column-swizzle prefix (large causal/window/seqused cases).
        fag_arch92::Split writeSplit = split;
        if (swz.eligible != 0) {
            writeSplit.swzTotal = 0;
        }
        // TND workspaces are compact [totalTokens, N, D]; the pre-zero row
        // intervals must span the compact rows only, not B*N*Smax.
        fag_arch92::Write(params, writeSplit, FAG_INPUT_FORMAT_TND, base + offset,
                          static_cast<fag_arch92::Index>(cuQ.back()), static_cast<fag_arch92::Index>(cuK.back()));
        auto* dst = base + offset;
        for (fag_arch92::Index c = split.used; c < fag_arch92::MAX_CORES; ++c) {
            dst[fag_arch92::STARTS + c] = 0;
            dst[fag_arch92::ENDS + c] = 0;
        }
        // Prologue-free geometry for the kernel: true cu maxes, the s2
        // 8-alignment flag (seqused refines the per-batch length) and the
        // "no empty batch" flag (TND single-writer zero-fill skip needs it).
        dst[fag_arch92::S1MAX_REAL] = static_cast<fag_arch92::Index>(maxS1);
        dst[fag_arch92::S2MAX_REAL] = static_cast<fag_arch92::Index>(maxS2);
        int64_t s2aligned = 1;
        for (int64_t i = 0; i < batchSize_; ++i) {
            const int64_t usedSk = !sequsedKv.empty() ? sequsedKv[i] : cuK[i + 1] - cuK[i];
            if (usedSk % 8 != 0) {
                s2aligned = 0;
            }
        }
        dst[fag_arch92::S2_ALIGNED] = static_cast<fag_arch92::Index>(s2aligned);
        dst[fag_arch92::S1S2_NONEMPTY] = static_cast<fag_arch92::Index>(allNonEmpty);
        // New SwizzleMeta fields live after the legacy geometry tail and do
        // not alias the TND_STARTS legacy column-swizzle prefix.
        fag_arch92::WriteSwizzleMeta(dst, swz);
        base[HEAD_FAG_START_OFFSET_INDEX] = static_cast<FA_METADATA_T>(offset);
        return true;
    }
    const int64_t s1 = static_cast<int64_t>(maxSeqlenQ_);
    const int64_t s2 = static_cast<int64_t>(maxSeqlenKv_);
    // Keep the FA/FD prefix and its dynamic core/section strides unchanged.
    const int64_t offset =
        static_cast<int64_t>(METADATA_STRIDE) +
        static_cast<int64_t>(sectionNum) * (static_cast<int64_t>(aicCoreNum_) + aivCoreNum_) * METADATA_STRIDE;
    KERNEL_CHECK_FALSE(metadata_ != nullptr && metadata_->GetData() != nullptr && offset <= fag_arch92::MAX_I32 &&
                           metadata_->NumElements() >= offset + fag_arch92::ELEMENTS2,
                       false, "arch92 FAG output needs an additional 586 int32 elements after FA/FD");
    fag_arch92::Params params{batchSize_, numHeadsQ_, numHeadsKv_, s1, s2, aicCoreNum_, maskMode_, winLeft_, winRight_};
    params.d = headDim_;
    params.dv = headDimV_;
    params.tnd = false;
    params.hasSeqused = hasData(sequsedQ_) || hasData(sequsedKv_);
    fag_arch92::Split split{};
    KERNEL_CHECK_FALSE(fag_arch92::Build(params, split), false, "Invalid arch92 FAG split parameters");
    auto* base = static_cast<FA_METADATA_T*>(metadata_->GetData());
    fag_arch92::Write(params, split, layoutQ_ == "BNSD" ? FAG_INPUT_FORMAT_BN2GS2D : FAG_INPUT_FORMAT_BS2N2GD,
                      base + offset);
    // Non-TND kernels keep the dense geometry; record it for uniformity.
    base[offset + fag_arch92::S1MAX_REAL] = static_cast<FA_METADATA_T>(s1);
    base[offset + fag_arch92::S2MAX_REAL] = static_cast<FA_METADATA_T>(s2);
    base[offset + fag_arch92::S2_ALIGNED] = static_cast<FA_METADATA_T>(s2 % 8 == 0 ? 1 : 0);
    base[offset + fag_arch92::S1S2_NONEMPTY] = static_cast<FA_METADATA_T>(1);
    fag_arch92::Params swzParams = params;
    swzParams.mask = (maskMode_ == 4 && winLeft_ == -1 && winRight_ == -1) ? 0 : maskMode_;
    fag_arch92::SwizzleMeta swz = fag_arch92::BuildNonTndSwizzleMeta(swzParams, split);
    fag_arch92::WriteSwizzleMeta(base + offset, swz);
    base[HEAD_FAG_START_OFFSET_INDEX] = static_cast<FA_METADATA_T>(offset);
    return true;
}

// arch92 (Ascend960) deterministic plan: same host-side scalars as AscendC
// arch92 host tiling (deterPrefix0/1/2, deterPrefix, deterPrefixAlign,
// deterMaxRound, coreDivide, deterPrefixStep, start/endNeedSyncRound,
// separateDkOffset). Planning stays in the metadata operator; the FAG kernel
// reads these fields directly instead of recomputing from cu_seqlens on device.
// Written after the arch92 FAG suffix (fag_arch92::ELEMENTS), directory at
// metadata[10]/[11]. Invalid/absent plan => kernel falls back to on-device calc.
bool FlashAttnMetadataCpuKernel::GenFagDeterMetadataArch92()
{
    auto* metadata = static_cast<uint32_t*>(metadata_->GetData());
    const uint64_t capacity = metadata_->GetDataSize() / sizeof(int32_t);
    if (metadata == nullptr || capacity <= 11) {
        return true;
    }
    metadata[10] = 0;
    metadata[11] = 0;
    const bool allTnd = (layoutQ_ == "TND" && layoutKv_ == "TND" && layoutOut_ == "TND");
    if (numHeadsQ_ <= 0 || numHeadsKv_ <= 0 || numHeadsQ_ % numHeadsKv_ != 0) {
        return true;
    }
    // FillAttenMaskInfo: window mask with both windows open is dense.
    const int64_t effectiveMask = (maskMode_ == 4 && winLeft_ == -1 && winRight_ == -1) ? 0 : maskMode_;
    if (effectiveMask != 0 && effectiveMask != 3 && effectiveMask != 4) {
        return true;
    }
    auto present = [](Tensor* t) { return t != nullptr && t->GetData() != nullptr && t->NumElements() > 0; };
    int64_t b = batchSize_;
    int64_t maxQ = 0;
    int64_t maxKv = 0;
    int64_t totalQ = 0;
    int64_t totalKv = 0;
    fag_arch92::deter::Output deter;
    if (allTnd) {
        if (!present(cuSeqlensQ_) || !present(cuSeqlensKv_)) {
            return true;
        }
        // arch92 ConfigureDeterMetadata returns before the host batch>2048 check,
        // so large-B det=1 reaches the kernel. prefixStep keeps the sliced prefix
        // arrays bounded, so only b>0 is required here.
        if (b <= 0) {
            return true;
        }
        const auto* cuQ = static_cast<const int32_t*>(cuSeqlensQ_->GetData());
        const auto* cuKv = static_cast<const int32_t*>(cuSeqlensKv_->GetData());
        if (cuQ == nullptr || cuKv == nullptr || cuQ[0] != 0 || cuKv[0] != 0) {
            return true;
        }
        const std::vector<int64_t> usedQ =
            present(sequsedQ_) ? GetTensorDataAsInt64(sequsedQ_) : std::vector<int64_t>{};
        const std::vector<int64_t> usedKv =
            present(sequsedKv_) ? GetTensorDataAsInt64(sequsedKv_) : std::vector<int64_t>{};
        if ((!usedQ.empty() && static_cast<int64_t>(usedQ.size()) != b) ||
            (!usedKv.empty() && static_cast<int64_t>(usedKv.size()) != b)) {
            return true;
        }
        std::vector<int64_t> aq(static_cast<size_t>(b));
        std::vector<int64_t> akv(static_cast<size_t>(b));
        for (int64_t i = 0; i < b; ++i) {
            const int64_t physQ = static_cast<int64_t>(cuQ[i + 1]) - static_cast<int64_t>(cuQ[i]);
            const int64_t physKv = static_cast<int64_t>(cuKv[i + 1]) - static_cast<int64_t>(cuKv[i]);
            if (physQ < 0 || physKv < 0) {
                return true;
            }
            // Effective (seqused) lengths drive the deterministic grid, matching
            // kernel tnd_sequence_length; packed cu still carries GM offsets.
            const int64_t sq = usedQ.empty() ? physQ : usedQ[static_cast<size_t>(i)];
            const int64_t sk = usedKv.empty() ? physKv : usedKv[static_cast<size_t>(i)];
            if (sq < 0 || sk < 0) {
                return true;
            }
            aq[static_cast<size_t>(i)] = sq;
            akv[static_cast<size_t>(i)] = sk;
            maxQ = std::max(maxQ, sq);
            maxKv = std::max(maxKv, sk);
            totalQ += sq;
            totalKv += sk;
        }
        if (maxQ <= 0 || maxKv <= 0) {
            return true;
        }
        // Deterministic arch92 currently routes to GS1S2(BN2 is excluded from det)
        // det=1 always routes to GS1S2 and needs the plan even for S<=128.
        // Uniform TND without seqused has tndVariable==0: the kernel uses the
        // non-TND closed-form mapper, so publish the non-TND bound there.
        const bool uniformTnd = usedQ.empty() && usedKv.empty() && totalQ == b * maxQ && totalKv == b * maxKv;
        if (uniformTnd) {
            int64_t nt1 = fag_arch92::deter::kInt32Max;
            int64_t nt2 = fag_arch92::deter::kInt32Max;
            if (effectiveMask == 3) {
                nt1 = fag_arch92::deter::kInt32Max + maxQ - maxKv;
                nt2 = 0 - maxQ + maxKv;
            } else if (effectiveMask == 4) {
                nt1 = ((winLeft_ == -1) ? fag_arch92::deter::kInt32Max : winLeft_) + maxQ - maxKv;
                nt2 = ((winRight_ == -1) ? fag_arch92::deter::kInt32Max : winRight_) - maxQ + maxKv;
            }
            fag_arch92::deter::NonTndParams params;
            params.b = b;
            params.n1 = numHeadsQ_;
            params.n2 = numHeadsKv_;
            params.g = numHeadsQ_ / numHeadsKv_;
            params.aicNum = aicCoreNum_;
            params.s1 = maxQ;
            params.s2 = maxKv;
            params.maskMode = effectiveMask;
            params.s1Token = nt1;
            params.s2Token = nt2;
            fag_arch92::deter::NonTndRounds rounds;
            if (!fag_arch92::deter::BuildNonTnd(params, rounds)) {
                return true;
            }
            deter.s1Inner = fag_arch92::deter::kS1Inner;
            deter.s2Inner = fag_arch92::deter::kS2Inner;
            deter.s1CvRatio = fag_arch92::deter::kCvRatio;
            deter.s2CvRatio = fag_arch92::deter::kCvRatio;
            deter.s1Token = nt1;
            deter.s2Token = nt2;
            deter.deterType = rounds.deterType;
            deter.sparseType = rounds.deterType == 2 ? 0 : (rounds.deterType == 3 ? 1 : 2);
            deter.maxRound = rounds.maxRound;
            deter.prefixStep = 1;
            deter.s1Outer = rounds.s1Outer;
            deter.s2Outer = rounds.s2Outer;
        } else {
            // ProcessTokensInfo for variable TND: mask 3 -> (INT32_MAX, 0); mask 4
            // keeps window bounds (-1 means +inf); no mask -> both +inf.
            int64_t s1Token = fag_arch92::deter::kInt32Max;
            int64_t s2Token = fag_arch92::deter::kInt32Max;
            if (effectiveMask == 3) {
                s2Token = 0;
            } else if (effectiveMask == 4) {
                s1Token = (winLeft_ == -1) ? fag_arch92::deter::kInt32Max : winLeft_;
                s2Token = (winRight_ == -1) ? fag_arch92::deter::kInt32Max : winRight_;
            }
            fag_arch92::deter::Params params;
            params.aq = &aq;
            params.akv = &akv;
            params.n1 = numHeadsQ_;
            params.n2 = numHeadsKv_;
            params.aicNum = aicCoreNum_;
            params.s1 = maxQ;
            params.s2 = maxKv;
            params.d = headDim_;
            params.maskMode = effectiveMask;
            params.s1Token = s1Token;
            params.s2Token = s2Token;
            params.isSparse = (effectiveMask == 3 || effectiveMask == 4);
            if (!fag_arch92::deter::Build(params, deter)) {
                return true;
            }
        }
    } else {
        // Non-TND: AscendC only publishes ``deterMaxRound`` on host (causal/band);
        // pypto also needs the dense bound. Reproduce pypto's device bound here so
        // the kernel can drop its copy. Lengths are seqused or uniform maxima.
        if (b <= 0) {
            return true;
        }
        const std::vector<int64_t> usedQ =
            present(sequsedQ_) ? GetTensorDataAsInt64(sequsedQ_) : std::vector<int64_t>{};
        const std::vector<int64_t> usedKv =
            present(sequsedKv_) ? GetTensorDataAsInt64(sequsedKv_) : std::vector<int64_t>{};
        int64_t s1 = maxSeqlenQ_;
        int64_t s2 = maxSeqlenKv_;
        if (!usedQ.empty()) {
            if (static_cast<int64_t>(usedQ.size()) != b) {
                return true;
            }
            if (s1 <= 0) {
                s1 = *std::max_element(usedQ.begin(), usedQ.end());
            }
        }
        if (!usedKv.empty()) {
            if (static_cast<int64_t>(usedKv.size()) != b) {
                return true;
            }
            if (s2 <= 0) {
                s2 = *std::max_element(usedKv.begin(), usedKv.end());
            }
        }
        if (s1 <= 0 || s2 <= 0) {
            return true;
        }
        maxQ = s1;
        maxKv = s2;
        totalQ = usedQ.empty() ? b * s1 : std::accumulate(usedQ.begin(), usedQ.end(), static_cast<int64_t>(0));
        totalKv = usedKv.empty() ? b * s2 : std::accumulate(usedKv.begin(), usedKv.end(), static_cast<int64_t>(0));
        // pypto FagCorrectSparseTokens (non-TND, right aligned).
        int64_t s1Token = fag_arch92::deter::kInt32Max;
        int64_t s2Token = fag_arch92::deter::kInt32Max;
        if (effectiveMask == 3) {
            s1Token = fag_arch92::deter::kInt32Max + s1 - s2;
            s2Token = 0 - s1 + s2;
        } else if (effectiveMask == 4) {
            s1Token = ((winLeft_ == -1) ? fag_arch92::deter::kInt32Max : winLeft_) + s1 - s2;
            s2Token = ((winRight_ == -1) ? fag_arch92::deter::kInt32Max : winRight_) - s1 + s2;
        }
        fag_arch92::deter::NonTndParams params;
        params.b = b;
        params.n1 = numHeadsQ_;
        params.n2 = numHeadsKv_;
        params.g = numHeadsQ_ / numHeadsKv_;
        params.aicNum = aicCoreNum_;
        params.s1 = s1;
        params.s2 = s2;
        params.maskMode = effectiveMask;
        params.s1Token = s1Token;
        params.s2Token = s2Token;
        fag_arch92::deter::NonTndRounds rounds;
        if (!fag_arch92::deter::BuildNonTnd(params, rounds)) {
            return true;
        }
        deter.s1Inner = fag_arch92::deter::kS1Inner;
        deter.s2Inner = fag_arch92::deter::kS2Inner;
        deter.s1CvRatio = fag_arch92::deter::kCvRatio;
        deter.s2CvRatio = fag_arch92::deter::kCvRatio;
        deter.s1Token = s1Token;
        deter.s2Token = s2Token;
        deter.deterType = rounds.deterType;
        deter.sparseType = rounds.deterType == 2 ? 0 : (rounds.deterType == 3 ? 1 : 2);
        deter.maxRound = rounds.maxRound;
        deter.prefixStep = 1;
        deter.s1Outer = rounds.s1Outer;
        deter.s2Outer = rounds.s2Outer;
    }

    const uint64_t oldEnd =
        static_cast<uint64_t>(metadata[HEAD_FAG_START_OFFSET_INDEX]) + static_cast<uint64_t>(fag_arch92::ELEMENTS2);
    const uint64_t off = (oldEnd + 15) / 16 * 16;
    namespace fd = optiling::fag_deter;
    if (off > UINT32_MAX || off > capacity || fd::METADATA_I32_WORDS > capacity - off) {
        return true;
    }

    fd::PlanWords plan;
    fd::InitializePlan(plan);
    fd::At(plan, fd::Field::status) = static_cast<int64_t>(fd::PlanStatus::READY);
    fd::At(plan, fd::Field::compiledFamily) = static_cast<int64_t>(fd::Split::BN2S2);
    fd::At(plan, fd::Field::initialSplit) = static_cast<int64_t>(fd::Split::BN2S2);
    fd::At(plan, fd::Field::logicalSplit) = static_cast<int64_t>(fd::Split::GS);
    fd::At(plan, fd::Field::batch) = b;
    fd::At(plan, fd::Field::totalQ) = totalQ;
    fd::At(plan, fd::Field::totalKv) = totalKv;
    fd::At(plan, fd::Field::maxQ) = maxQ;
    fd::At(plan, fd::Field::maxKv) = maxKv;
    fd::At(plan, fd::Field::headsQ) = numHeadsQ_;
    fd::At(plan, fd::Field::headsKv) = numHeadsKv_;
    fd::At(plan, fd::Field::dimQ) = headDim_;
    fd::At(plan, fd::Field::dimV) = headDimV_;
    fd::At(plan, fd::Field::alignQ) = (headDim_ + 63) / 64 * 64;
    fd::At(plan, fd::Field::alignV) = (headDimV_ + 63) / 64 * 64;
    fd::At(plan, fd::Field::supportedDtypeMask) = fd::SUPPORTED_DTYPE_MASK;
    fd::At(plan, fd::Field::maskMode) = effectiveMask;
    fd::At(plan, fd::Field::windowLeft) = winLeft_;
    fd::At(plan, fd::Field::windowRight) = winRight_;
    fd::At(plan, fd::Field::aicNum) = aicCoreNum_;
    fd::At(plan, fd::Field::aivNum) = aivCoreNum_;
    fd::At(plan, fd::Field::effectiveLayout) = allTnd ? FAG_INPUT_FORMAT_TND : 0;
    fd::At(plan, fd::Field::sparseType) = deter.sparseType;
    fd::At(plan, fd::Field::deterType) = deter.deterType;
    fd::At(plan, fd::Field::s1Token) = deter.s1Token;
    fd::At(plan, fd::Field::s2Token) = deter.s2Token;
    fd::At(plan, fd::Field::s1Inner) = deter.s1Inner;
    fd::At(plan, fd::Field::s2Inner) = deter.s2Inner;
    fd::At(plan, fd::Field::s1CvRatio) = deter.s1CvRatio;
    fd::At(plan, fd::Field::s2CvRatio) = deter.s2CvRatio;
    fd::At(plan, fd::Field::scheduleKind) = deter.deterType;
    fd::At(plan, fd::Field::coreDivide) = deter.coreDivide;
    fd::At(plan, fd::Field::maxRound) = deter.maxRound;
    fd::At(plan, fd::Field::prefixStep) = deter.prefixStep;
    fd::At(plan, fd::Field::s1Outer) = deter.s1Outer;
    fd::At(plan, fd::Field::s2Outer) = deter.s2Outer;
    for (int64_t i = 0; i < fag_arch92::deter::kPrefixCapacity; ++i) {
        fd::At(plan, fd::Field::deterPrefix, static_cast<size_t>(i)) = deter.prefix[i];
        fd::At(plan, fd::Field::deterPrefixAlign, static_cast<size_t>(i)) = deter.prefixAlign[i];
        fd::At(plan, fd::Field::deterPrefix0, static_cast<size_t>(i)) = deter.prefix0[i];
        fd::At(plan, fd::Field::deterPrefix1, static_cast<size_t>(i)) = deter.prefix1[i];
        fd::At(plan, fd::Field::deterPrefix2, static_cast<size_t>(i)) = deter.prefix2[i];
    }

    fd::MetadataWords wire{};
    wire[0] = fd::METADATA_MAGIC;
    wire[1] = fd::METADATA_VERSION;
    wire[2] = static_cast<int64_t>(fd::METADATA_BYTES);
    wire[4] = fd::PLAN_VERSION;
    wire[5] = static_cast<int64_t>(fd::METADATA_ARRAY_WORDS);
    wire[6] = static_cast<int64_t>(fd::METADATA_SCALAR_WORDS);
    wire[7] = static_cast<int64_t>(fd::METADATA_BANK_COUNT);
    wire[8] = static_cast<int64_t>(fd::METADATA_SINK_VARIANTS);
    wire[9] = fd::SUPPORTED_DTYPE_MASK;
    wire[10] = static_cast<int64_t>(fd::METADATA_BANK_WORDS);
    for (size_t mask = 0; mask < fd::METADATA_BANK_COUNT; ++mask) {
        if (mask != 0 && effectiveMask == 0) {
            continue;
        }
        const size_t bank = fd::METADATA_HEADER_WORDS + mask * fd::METADATA_BANK_WORDS;
        std::copy(plan.begin() + fd::METADATA_ARRAY_BEGIN, plan.begin() + fd::METADATA_ARRAY_END,
                  wire.begin() + static_cast<std::ptrdiff_t>(bank));
        for (size_t sink = 0; sink < fd::METADATA_SINK_VARIANTS; ++sink) {
            const size_t scalar = bank + fd::METADATA_ARRAY_WORDS + sink * fd::METADATA_SCALAR_WORDS;
            std::copy(plan.begin(), plan.begin() + fd::METADATA_ARRAY_BEGIN,
                      wire.begin() + static_cast<std::ptrdiff_t>(scalar));
            std::copy(plan.begin() + fd::METADATA_ARRAY_END, plan.end(),
                      wire.begin() + static_cast<std::ptrdiff_t>(scalar + fd::METADATA_ARRAY_BEGIN));
        }
    }
    wire[3] = static_cast<int64_t>(fd::PlanStatus::READY);
    std::memcpy(metadata + off, wire.data(), fd::METADATA_BYTES);
    metadata[10] = static_cast<uint32_t>(off);
    metadata[11] = static_cast<uint32_t>(fd::METADATA_HEAD_MAGIC);
    return true;
}

bool FlashAttnMetadataCpuKernel::Prepare(CpuKernelContext& ctx)
{
    // input
    cuSeqlensQ_ = ctx.Input(static_cast<uint32_t>(ParamId::cuSeqlensQ));
    cuSeqlensKv_ = ctx.Input(static_cast<uint32_t>(ParamId::cuSeqlensKv));
    sequsedQ_ = ctx.Input(static_cast<uint32_t>(ParamId::sequsedQ));
    sequsedKv_ = ctx.Input(static_cast<uint32_t>(ParamId::sequsedKv));
    // output
    metadata_ = ctx.Output(static_cast<uint32_t>(ParamId::metaData));

    KERNEL_CHECK_FALSE((metadata_ != nullptr && metadata_->GetData() != nullptr), false, "metadata is empty");

    bool requiredAttrs =
        GetAttrValue(ctx, "num_heads_q", numHeadsQ_) && GetAttrValue(ctx, "num_heads_kv", numHeadsKv_) &&
        GetAttrValue(ctx, "head_dim", headDim_) && GetAttrValue(ctx, "soc_version", socVersion_) &&
        GetAttrValue(ctx, "aic_core_num", aicCoreNum_) && GetAttrValue(ctx, "aiv_core_num", aivCoreNum_);
    KERNEL_CHECK_FALSE(requiredAttrs, false, "Missing Required attrs missing!");

    // attributes optional
    GetAttrValueOpt(ctx, "batch_size", batchSize_);
    GetAttrValueOpt(ctx, "max_seqlen_q", maxSeqlenQ_);
    GetAttrValueOpt(ctx, "max_seqlen_kv", maxSeqlenKv_);
    GetAttrValueOpt(ctx, "mask_mode", maskMode_);
    GetAttrValueOpt(ctx, "win_left", winLeft_);
    GetAttrValueOpt(ctx, "win_right", winRight_);
    GetAttrValueOpt(ctx, "layout_q", layoutQ_);
    GetAttrValueOpt(ctx, "layout_kv", layoutKv_);
    GetAttrValueOpt(ctx, "layout_out", layoutOut_);
    GetAttrValueOpt(ctx, "head_dim_v", headDimV_);
    // head_dim_v 未指定(-1)时, v 的 head_dim 等于 head_dim
    if (headDimV_ == -1) {
        headDimV_ = headDim_;
    }
    GetAttrValueOpt(ctx, "is_grad_enabled", fagIsGradEnabled_);
    GetAttrValueOpt(ctx, "batch_head_consistency", batchHeadConsistency_);
    fagDeterMaxQ_ = maxSeqlenQ_;
    fagDeterMaxKv_ = maxSeqlenKv_;
    auto dropoutPAttr = ctx.GetAttr("dropout_p");
    dropoutP_ = dropoutPAttr == nullptr ? 0.0f : dropoutPAttr->GetFloat();

    KERNEL_CHECK_FALSE(ParamsCheck(), false, "Params check failed");
    return ParamsInit();
}

bool FlashAttnMetadataCpuKernel::GenFagTndMetadata()
{
    namespace fd = optiling::fag_deter;
    namespace ft = fag_pto_tnd;
    auto* metadata = static_cast<uint32_t*>(metadata_->GetData());
    const uint64_t capacity = metadata_->GetDataSize() / sizeof(int32_t);
    KERNEL_CHECK_FALSE(capacity > ft::HEAD_MAGIC, false, "FAG TND metadata header is truncated");
    std::fill(metadata + ft::HEAD_OFFSET, metadata + ft::HEAD_MAGIC + 1, uint32_t{0});
    if (layoutQ_ != "TND" || layoutKv_ != "TND") {
        return true;
    }
    const uint64_t baseEnd = static_cast<uint64_t>(metadata[HEAD_FAG_START_OFFSET_INDEX]) + FAG_METADATA_SIZE;
    // Reserve the entire WJF plan even when its admission is false. Publishing
    // either descriptor never changes the other extension's address or contents.
    const uint64_t wjfOffset = (baseEnd + 15) / 16 * 16;
    const uint64_t offset = (wjfOffset + fd::METADATA_I32_WORDS + 15) / 16 * 16;
    const int64_t required = ft::WordCount(batchSize_);
    KERNEL_CHECK_FALSE(batchSize_ > 0 && batchSize_ <= 65536 && required > 0 && offset <= UINT32_MAX &&
                           offset <= capacity && static_cast<uint64_t>(required) <= capacity - offset,
                       false, "FAG metadata output is too small for independent TND extension");
    auto plan = ft::Build(actualSeqlenQ_, actualSeqlenKv_, numHeadsKv_, fagG_, headDim_, headDimV_, aicCoreNum_,
                          maskMode_, winLeft_, winRight_, fagBlockOuter_);
    KERNEL_CHECK_FALSE(plan.status == 0, false, "FAG TND schedule input is outside the supported range");
    const bool prefixFits = batchSize_ < fag_pto_normal_swizzle::PREFIX_COUNT ||
                            (!fagHasSeqused_ && !FagHasDropout(dropoutP_) && maskMode_ == 0);
    const bool finalBn2s2Tnd = fagSplitAxis_ == FAG_SPLIT_AXIS_BN2S2 && fagLayoutType_ == FAG_INPUT_FORMAT_TND &&
                               !fagFallbackToGs_ && fagG_ == 1 && prefixFits &&
                               (!fagIsSeqExistZero_ || (maskMode_ == 0 && !fagIsSparse_));
    plan.normalSwizzle = fag_pto_normal_swizzle::Build(actualSeqlenQ_, actualSeqlenKv_, numHeadsQ_, headDim_,
                                                       aicCoreNum_, maskMode_, winLeft_, winRight_, fagIsSparse_,
                                                       finalBn2s2Tnd, fagBlockOuter_, fagBlockStarts_, fagBlockEnds_);
    KERNEL_CHECK_FALSE(ft::Serialize(plan, aicCoreNum_, metadata + offset, capacity - offset), false,
                       "FAG TND schedule serialization failed");
    metadata[ft::HEAD_OFFSET] = static_cast<uint32_t>(offset);
    metadata[ft::HEAD_SIZE] = static_cast<uint32_t>(required);
    metadata[ft::HEAD_VERSION] = ft::VERSION;
    metadata[ft::HEAD_MAGIC] = ft::MAGIC;
    return true;
}

bool FlashAttnMetadataCpuKernel::GenFagDeterMetadata()
{
    namespace fd = optiling::fag_deter;
    // The extension is optional for legacy FA/FD callers, including forward
    // callers that request the original FAG metadata for a later backward.
    auto* metadata = static_cast<uint32_t*>(metadata_->GetData());
    const uint64_t capacity = metadata_->GetDataSize() / sizeof(int32_t);
    if (capacity <= fd::METADATA_HEAD_MAGIC_INDEX) {
        KERNEL_LOG_ERROR("FAG metadata output lacks capacity for the original header");
        return false;
    }
    std::fill(metadata + fd::METADATA_HEAD_OFFSET_INDEX, metadata + fd::METADATA_HEAD_MAGIC_INDEX + 1, 0);
    const uint64_t oldEnd = static_cast<uint64_t>(metadata[HEAD_FAG_START_OFFSET_INDEX]) + FAG_METADATA_SIZE;
    if (oldEnd > capacity) {
        KERNEL_LOG_ERROR("FAG metadata output lacks capacity for the original FAG region");
        return false;
    }
    // The candidate plan is independent of the later FAG execution mode.
    const bool supportsDeterPlan = socVersion_.find("Ascend950") == 0 || socVersion_.find("Ascend350") == 0;
    if (!supportsDeterPlan || layoutQ_ != "TND" || layoutKv_ != "TND" || layoutOut_ != "TND") {
        return true;
    }
    fd::PlanInputs inputs;
    auto& schedule = inputs.schedule;
    auto& route = schedule.route;
    route.batch = batchSize_;
    route.maxQ = fagDeterMaxQ_;
    route.maxKv = fagDeterMaxKv_;
    route.headsQ = numHeadsQ_;
    route.headsKv = numHeadsKv_;
    route.dimQ = headDim_;
    route.dimV = headDimV_;
    route.dtype = fd::DType::F16_ANY;
    route.maskMode = maskMode_ == 4 && winLeft_ == -1 && winRight_ == -1 ? 0 : maskMode_;
    route.allLayoutsTnd = true;
    route.deterministic = true;
    auto present = [](Tensor* tensor) {
        // AICPU may retain a shape placeholder for an absent optional input.
        // Match GetTensorDataAsInt64: only a nonempty input with data is present.
        return tensor != nullptr && tensor->GetData() != nullptr && tensor->NumElements() > 0;
    };
    route.hasSequsedQ = present(sequsedQ_);
    route.hasSequsedKv = present(sequsedKv_);
    auto validCu = [&](Tensor* tensor) {
        return tensor != nullptr && tensor->GetData() != nullptr && tensor->GetTensorShape() != nullptr &&
               tensor->GetTensorShape()->GetDims() == 1 && tensor->NumElements() == route.batch + 1 &&
               tensor->GetDataSize() >= static_cast<uint64_t>(route.batch + 1) * sizeof(int32_t);
    };
    if (route.batch <= 0 || !validCu(cuSeqlensQ_) || !validCu(cuSeqlensKv_)) {
        KERNEL_LOG_ERROR("Invalid FAG metadata cumulative sequence descriptors");
        return false;
    }
    const auto* cuQ = static_cast<const int32_t*>(cuSeqlensQ_->GetData());
    const auto* cuKv = static_cast<const int32_t*>(cuSeqlensKv_->GetData());
    auto readMaximum = [&](const int32_t* cu, int64_t declaredMax, int64_t& actualMax) -> bool {
        if (cu[0] != 0) {
            return false;
        }
        actualMax = 0;
        for (int64_t i = 0; i < route.batch; ++i) {
            if (cu[i + 1] < cu[i]) {
                return false;
            }
            actualMax = std::max(actualMax, static_cast<int64_t>(cu[i + 1]) - cu[i]);
        }
        return declaredMax < 0 || actualMax <= declaredMax;
    };
    int64_t actualMaxQ = 0;
    int64_t actualMaxKv = 0;
    if (!readMaximum(cuQ, route.maxQ, actualMaxQ) || !readMaximum(cuKv, route.maxKv, actualMaxKv)) {
        KERNEL_LOG_ERROR("Invalid FAG metadata cumulative sequence values or declared maximum");
        return false;
    }
    route.hasDrop = FagHasDropout(dropoutP_);
    route.totalQ = cuQ[route.batch];
    route.totalKv = cuKv[route.batch];
    // Legacy metadata accepts max_seqlen upper bounds, larger batches and
    // windows. Only the deterministic extension requires exact physical maxima
    // and the scheduler's bounded domain; do not reject valid forward callers.
    if (fd::Admit(route) != fd::Admission::ELIGIBLE || actualMaxQ != route.maxQ || actualMaxKv != route.maxKv ||
        route.batch > 2048 || winLeft_ < -1 || winRight_ < -1 || winLeft_ > INT32_MAX || winRight_ > INT32_MAX) {
        return true;
    }
    const uint64_t offset = (oldEnd + 15) / 16 * 16;
    if (offset > UINT32_MAX || offset > capacity || fd::METADATA_I32_WORDS > capacity - offset) {
        return true; // An original-sized output remains valid without the optional extension.
    }
    schedule.aicNum = aicCoreNum_;
    schedule.aivNum = aivCoreNum_;
    schedule.windowLeft = winLeft_;
    schedule.windowRight = winRight_;
    schedule.l2Bytes = fd::PLAN_L2_ESTIMATE_BYTES;
    inputs.ubBytes = fd::ASCEND950_UB_BYTES;
    fd::MetadataWords output;
    const auto result = fd::BuildMetadataPlans(inputs, cuQ, route.batch + 1, cuKv, route.batch + 1, output);
    if (result.error != fd::PlanError::OK) {
        KERNEL_LOG_ERROR("FAG deterministic metadata planning failed: plan=%d schedule=%d",
                         static_cast<int>(result.error), static_cast<int>(result.scheduleError));
        return false;
    }
    std::memcpy(metadata + offset, output.data(), fd::METADATA_BYTES);
    // Publish the extension directory only after the entire payload is ready.
    metadata[fd::METADATA_HEAD_OFFSET_INDEX] = static_cast<uint32_t>(offset);
    metadata[fd::METADATA_HEAD_MAGIC_INDEX] = fd::METADATA_HEAD_MAGIC;
    return true;
}

bool FlashAttnMetadataCpuKernel::ParamsInit()
{
    InitBaseInfo();
    InitLoadBalanceParams();
    InitDeviceInfo();
    return true;
}

bool FlashAttnMetadataCpuKernel::ParamsCheck()
{
    KERNEL_CHECK_FALSE(std::isfinite(dropoutP_) && dropoutP_ >= 0.0f && dropoutP_ < 1.0f, false,
                       "dropout_p must be finite and in [0, 1)");
    KERNEL_CHECK_FALSE(dropoutP_ == 0.0f || (layoutKv_ != "PA_BBND" && layoutKv_ != "PA_BNBD" && layoutKv_ != "PA_NZ"),
                       false, "dropout does not support paged KV cache (PA_BBND/PA_BNBD/PA_NZ)");
    KERNEL_CHECK_FALSE(CheckActualQuerySeq(), false, "Check query sequence failed");
    KERNEL_CHECK_FALSE(CheckActualKvSeq(), false, "Check kv sequence failed");
    // Non-TND layouts: metadata has no q/k/v tensors, so a side without
    // seqused can only derive its physical length (default fill in
    // InitFagActualSeqlen and the split grid) from max_seqlen. When that side
    // provides seqused, max_seqlen is optional per the interface doc.
    // TND layouts derive max_seqlen from cu_seqlens (see CheckActual*Seq).
    if (fagIsGradEnabled_ && (layoutQ_ != "TND" || layoutKv_ != "TND")) {
        KERNEL_CHECK_FALSE(batchSize_ > 0, false, "FAG metadata requires B > 0");
    }
    return true;
}

bool FlashAttnMetadataCpuKernel::CheckActualQuerySeq()
{
    isActualSeqlenQAccum_ = false;
    actualSeqlenQ_.clear();
    std::vector<int64_t> cuSeqlensQ{};
    std::vector<int64_t> sequsedQ{};

    cuSeqlensQ = GetTensorDataAsInt64(cuSeqlensQ_);
    sequsedQ = GetTensorDataAsInt64(sequsedQ_);
    // Optional per the interface doc: under TND layout, max_seqlen_q may be
    // omitted (<0) and is derived from cu_seqlens_q. Use the packed token
    // total (cu.back()) so host (q.shape T-dim fallback) and AICPU share the
    // same derived value in grid/split formulas.
    if (fagIsGradEnabled_ && layoutQ_ == "TND" && maxSeqlenQ_ < 0 && !cuSeqlensQ.empty()) {
        maxSeqlenQ_ = static_cast<int32_t>(cuSeqlensQ.back());
    }
    if (fagIsGradEnabled_ &&
        !CheckFagSequence(cuSeqlensQ, sequsedQ, batchSize_, maxSeqlenQ_, layoutQ_ == "TND", "query")) {
        return false;
    }
    fagPhysicalTokensQ_ = cuSeqlensQ.empty() ? 0 : cuSeqlensQ.back();
    fagHasSeqused_ = !sequsedQ.empty();

    for (size_t i = 0; i < sequsedQ.size(); ++i) {
        if (sequsedQ[i] < 0) {
            KERNEL_LOG_ERROR("The elements of sequsedQ must be non-negative, but %zuth element is %ld", i, sequsedQ[i]);
            return false;
        }
    }

    if (!cuSeqlensQ.empty()) {
        if (cuSeqlensQ[0] != 0) {
            KERNEL_LOG_ERROR("The first element of cuSeqlensQ must be 0, but got %ld", cuSeqlensQ[0]);
            return false;
        }
    }

    for (size_t i = 1; i < cuSeqlensQ.size(); ++i) {
        if (cuSeqlensQ[i] < cuSeqlensQ[i - 1]) {
            KERNEL_LOG_ERROR(
                "The %zuth element of cuSeqlensQ must not be less than the %zuth element, but got %ld and %ld", i,
                i - 1, cuSeqlensQ[i], cuSeqlensQ[i - 1]);
            return false;
        }
    }

    if (!sequsedQ.empty()) {
        isActualSeqlenQAccum_ = false;
        actualSeqlenQ_ = sequsedQ;
    } else if (!cuSeqlensQ.empty()) {
        isActualSeqlenQAccum_ = true;
        actualSeqlenQ_.assign(cuSeqlensQ.begin() + 1, cuSeqlensQ.end());
    }

    return true;
}

bool FlashAttnMetadataCpuKernel::CheckActualKvSeq()
{
    isActualSeqlenKvAccum_ = false;
    actualSeqlenKv_.clear();
    std::vector<int64_t> cuSeqlensKv{};
    std::vector<int64_t> sequsedKv{};

    cuSeqlensKv = GetTensorDataAsInt64(cuSeqlensKv_);
    sequsedKv = GetTensorDataAsInt64(sequsedKv_);
    // Optional per the interface doc: under TND layout, max_seqlen_kv may be
    // omitted (<0) and is derived from cu_seqlens_kv (packed token total).
    if (fagIsGradEnabled_ && layoutKv_ == "TND" && maxSeqlenKv_ < 0 && !cuSeqlensKv.empty()) {
        maxSeqlenKv_ = static_cast<int32_t>(cuSeqlensKv.back());
    }
    if (fagIsGradEnabled_ &&
        !CheckFagSequence(cuSeqlensKv, sequsedKv, batchSize_, maxSeqlenKv_, layoutKv_ == "TND", "kv")) {
        return false;
    }
    fagPhysicalTokensKv_ = cuSeqlensKv.empty() ? 0 : cuSeqlensKv.back();
    fagHasSeqused_ = fagHasSeqused_ || !sequsedKv.empty();

    for (size_t i = 0; i < sequsedKv.size(); ++i) {
        if (sequsedKv[i] < 0) {
            KERNEL_LOG_ERROR("The elements of sequsedKv must be non-negative, but %zuth element is %ld", i,
                             sequsedKv[i]);
            return false;
        }
    }

    if (!cuSeqlensKv.empty()) {
        if (cuSeqlensKv[0] != 0) {
            KERNEL_LOG_ERROR("The first element of cuSeqlensKv must be 0, but got %ld", cuSeqlensKv[0]);
            return false;
        }
    }

    for (size_t i = 1; i < cuSeqlensKv.size(); ++i) {
        if (cuSeqlensKv[i] < cuSeqlensKv[i - 1]) {
            KERNEL_LOG_ERROR(
                "The %zuth element of cuSeqlensKv must not be less than the %zuth element, but got %ld and %ld", i,
                i - 1, cuSeqlensKv[i], cuSeqlensKv[i - 1]);
            return false;
        }
    }

    if (!sequsedKv.empty()) {
        isActualSeqlenKvAccum_ = false;
        actualSeqlenKv_ = sequsedKv;
    } else if (!cuSeqlensKv.empty()) {
        isActualSeqlenKvAccum_ = true;
        actualSeqlenKv_.assign(cuSeqlensKv.begin() + 1, cuSeqlensKv.end());
    }

    return true;
}

void FlashAttnMetadataCpuKernel::InitDeviceInfo()
{
    // Keep aicCoreNum_/aivCoreNum_ unchanged: they define metadata strides and the FAG layout.
    // 核数已在 InitLoadBalanceParams 里与基本块/模板一起算出, 这里直接使用。
    uint32_t maxUsedAivCores = maxUsedAicCores_ * (aivCoreNum_ / aicCoreNum_);
    deviceInfo.aicCoreMaxNum = maxUsedAicCores_;
    deviceInfo.aivCoreMaxNum = maxUsedAivCores;
    deviceInfo.aicCoreMinNum = maxUsedAicCores_;
    deviceInfo.aivCoreMinNum = maxUsedAivCores;
}

int64_t FlashAttnMetadataCpuKernel::CostFunc(uint32_t basicM, uint32_t basicS2)
{
    const uint32_t mAlignCoef = 16U;
    const uint32_t s2AlignCoef = 64U;
    const float mCoef = -0.037f;
    const float s2Coef = 0.11f;
    const float constant = 3.45f;

    float alignBasicM = static_cast<float>(LoadBalance::CeilDiv(basicM, mAlignCoef));
    float alignBasicS2 = static_cast<float>(LoadBalance::CeilDiv(basicS2, s2AlignCoef));

    return static_cast<int64_t>(mCoef * alignBasicM + s2Coef * alignBasicS2 + constant);
}

void FlashAttnMetadataCpuKernel::InitLoadBalanceParams()
{
    uint32_t cvRatio = static_cast<uint32_t>(aivCoreNum_ / aicCoreNum_);
    uint32_t gSize = static_cast<uint32_t>(numHeadsQ_ / numHeadsKv_);
    bool dnUnmergedRouted = false;
    if (socVersion_.find("Ascend960") != std::string::npos) {
        uint32_t templateId = 0;
        optiling::flash_attn::fa_tiling_util::GetConfigInfo(static_cast<uint32_t>(headDim_),
                                                            static_cast<uint32_t>(headDimV_), maskMode_, maxSeqlenQ_,
                                                            templateId, mBaseSize_, s2BaseSize_, batchHeadConsistency_);
        maxUsedAicCores_ = optiling::flash_attn::fa_tiling_util::GetMaxUsedAicCores(
            aicCoreNum_, baseInfo.batchSize, numHeadsKv_, gSize, maxSeqlenQ_, maxSeqlenKv_, mBaseSize_ * cvRatio,
            s2BaseSize_);
        dnUnmergedRouted = (templateId == FA_Template_DN_Unmerged || templateId == FA_Template_DN_Unmerged_Arch92 ||
                            templateId == FA_Template_DN_Unmerged_Arch92_D192);
        param.costFunc = nullptr;
    } else {
        // 与 host tiling 同一个入口: 模板 -> 基本块 -> 核数, 一次算出。
        optiling::flash_attn::fa_tiling_util::FaKernelParamArch35 kernelParam{
            .aicNum = aicCoreNum_,
            .cvRatio = cvRatio,
            .batchSize = static_cast<uint32_t>(batchSize_),
            .kvHeads = static_cast<uint32_t>(numHeadsKv_),
            .gSize = gSize,
            .qkHeadDim = static_cast<uint32_t>(headDim_),
            .vHeadDim = static_cast<uint32_t>(headDimV_),
            .maskMode = maskMode_,
            .maxSeqlenQ = maxSeqlenQ_,
            .maxSeqlenKv = maxSeqlenKv_,
            .winLeft = baseInfo.preToken,
            .winRight = baseInfo.nextToken,
            .hasDrop = dropoutP_ > 0.0f,
            .batchHeadConsistency = batchHeadConsistency_,
        };
        optiling::flash_attn::fa_tiling_util::FaKernelConfigArch35 kernelConfig{};
        optiling::flash_attn::fa_tiling_util::CalcFaKernelConfigArch35::CalcConfig(kernelParam, kernelConfig);

        mBaseSize_ = kernelConfig.sOuter;
        s2BaseSize_ = kernelConfig.sInner;
        maxUsedAicCores_ = kernelConfig.usedCoreNum;
        dnUnmergedRouted = (kernelConfig.templateId == FA_Template_DN_Unmerged ||
                            kernelConfig.templateId == FA_Template_DN_Unmerged_Arch92 ||
                            kernelConfig.templateId == FA_Template_DN_Unmerged_Arch92_D192);
        param.costFunc = FlashAttnMetadataCpuKernel::CostFunc;
        if (!actualSeqlenKv_.empty() || !actualSeqlenQ_.empty()) {
            param.isConsiderHbm = true;
            param.hbmCostFunc = [](uint32_t a, uint32_t b) -> int64_t {
                return FlashAttnMetadataCpuKernel::CostFunc(a, b) / 4; // 4: 经验值
            };
        }
    }
    mBaseSize_ *= (aivCoreNum_ / aicCoreNum_);
    param.mBaseSize = mBaseSize_;
    param.s2BaseSize = s2BaseSize_;
    // Reserve one quarter of Ascend350's 64 MiB L2, matching the existing 950 budget ratio.
    const uint32_t l2BudgetMiB = socVersion_.find("Ascend350") != std::string::npos ? 48U : 96U;
    param.l2Byte = l2BudgetMiB * 1024U * 1024U;
    param.fdTolerance = 10; // 10: tolerance block
    param.fdLeastBlock = 3; // 3: least block
    // 一致性模式下，每个 query 行的 KV 归约由一个核完成。
    param.fdOn = !batchHeadConsistency_;
    param.kernelSplitMode =
        dnUnmergedRouted ? LoadBalance::KernelSplitMode::BN1_S1_S2 : LoadBalance::KernelSplitMode::BN2_S1G_S2;
    KERNEL_LOG_DEBUG("InitLoadBalanceParams: mBaseSize=%u, s2BaseSize=%u, kernelSplitMode=%u", param.mBaseSize,
                     param.s2BaseSize, static_cast<uint32_t>(param.kernelSplitMode));
}

void FlashAttnMetadataCpuKernel::InitBaseInfo()
{
    baseInfo.batchSize = (actualSeqlenQ_.empty()) ? batchSize_ : actualSeqlenQ_.size();
    baseInfo.querySeqSize = maxSeqlenQ_;
    baseInfo.queryHeadNum = numHeadsQ_;
    baseInfo.kvSeqSize = maxSeqlenKv_;
    baseInfo.kvHeadNum = numHeadsKv_;
    baseInfo.headDimQk = headDim_;
    baseInfo.headDimV = headDimV_;
    LoadBalance::SparseMode maskMode = LoadBalance::SparseMode::BUTT;
    if (maskMode_ != 0) {
        maskMode = static_cast<LoadBalance::SparseMode>(maskMode_);
    }
    baseInfo.attenMaskFlag = (maskMode != LoadBalance::SparseMode::BUTT);
    baseInfo.sparseMode = static_cast<uint32_t>(maskMode);
    baseInfo.preToken = (winLeft_ == -1) ? static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) : winLeft_;
    baseInfo.nextToken = (winRight_ == -1) ? static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) : winRight_;
    baseInfo.layoutQuery = LoadBalance::ConvertToLayout(layoutQ_);
    baseInfo.layoutKv = LoadBalance::ConvertToLayout(layoutKv_);
    baseInfo.queryType = LoadBalance::DataType::FP16;
    baseInfo.kvType = LoadBalance::DataType::FP16;
    baseInfo.isCumulativeKvSeq = isActualSeqlenKvAccum_;
    baseInfo.actualKvSeqSize = actualSeqlenKv_;
    baseInfo.isCumulativeQuerySeq = isActualSeqlenQAccum_;
    baseInfo.actualQuerySeqSize = actualSeqlenQ_;
    KERNEL_LOG_DEBUG("InitBaseInfo: batchSize=%u, querySeqSize=%u, kvSeqSize=%u, queryHeadNum=%u, kvHeadNum=%u",
                     baseInfo.batchSize, baseInfo.querySeqSize, baseInfo.kvSeqSize, baseInfo.queryHeadNum,
                     baseInfo.kvHeadNum);
    KERNEL_LOG_DEBUG("InitBaseInfo: headDimQk=%u, headDimV=%u, attenMaskFlag=%d, sparseMode=%u, preToken=%ld, "
                     "nextToken=%ld",
                     baseInfo.headDimQk, baseInfo.headDimV, static_cast<int32_t>(baseInfo.attenMaskFlag),
                     baseInfo.sparseMode, baseInfo.preToken, baseInfo.nextToken);
    KERNEL_LOG_DEBUG("InitBaseInfo: layoutQuery=%u, layoutKv=%u, isCumulativeQuerySeq=%d, isCumulativeKvSeq=%d",
                     static_cast<uint32_t>(baseInfo.layoutQuery), static_cast<uint32_t>(baseInfo.layoutKv),
                     static_cast<int32_t>(baseInfo.isCumulativeQuerySeq),
                     static_cast<int32_t>(baseInfo.isCumulativeKvSeq));
}

bool FlashAttnMetadataCpuKernel::BalanceSchedule(LoadBalance::SectionStreamKResult& splitRes)
{
    bool success = LoadBalance::SectionStreamK::Compute(deviceInfo, baseInfo, param, splitRes) ==
                   LoadBalance::SECTION_STREAM_K_SUCCESS;
    KERNEL_LOG_DEBUG("BalanceSchedule: sectionNum=%u", splitRes.sectionNum);
    return success;
}

bool FlashAttnMetadataCpuKernel::GenMetadata(LoadBalance::SectionStreamKResult& splitRes)
{
    const auto shape = metadata_->GetTensorShape();
    const int64_t words = shape != nullptr && shape->GetDims() == 1 ? shape->GetDimSize(0) : 0;
    const int64_t required = METADATA_STRIDE +
                             static_cast<int64_t>(splitRes.sectionNum) *
                                 (static_cast<int64_t>(aicCoreNum_) + static_cast<int64_t>(aivCoreNum_)) *
                                 METADATA_STRIDE +
                             (fagIsGradEnabled_ ? FAG_METADATA_SIZE : 0);
    KERNEL_CHECK_FALSE(words >= required, false, "metadata storage is too short for the generated sections");
    detail::FaMetadata faMetadata(aicCoreNum_, aivCoreNum_, splitRes.sectionNum, metadata_->GetData());
    faMetadata.Clear(); // set to all 0

    SetMetadataHead(splitRes, faMetadata);
    SetMetadataFa(splitRes, faMetadata);
    SetMetadataFd(splitRes, faMetadata);
    return true;
}

bool FlashAttnMetadataCpuKernel::CheckNeedInitOutput(uint32_t& uniformQLen) const
{
    // For padded layouts, the kernel must compare the uniform used Q length with physical S.
    const bool checkUniformQ = layoutQ_ != "TND" && !actualSeqlenQ_.empty();
    uniformQLen = 0;
    // seqused may leave physical query rows without a scheduled task.
    const auto cuSeqlensQ = GetTensorDataAsInt64(cuSeqlensQ_);
    for (uint32_t batchIdx = 0; batchIdx < baseInfo.batchSize; ++batchIdx) {
        const int64_t qLen = baseInfo.GetQuerySeqSize(batchIdx);
        const int64_t kvLen = baseInfo.GetKvSeqSize(batchIdx);
        if (checkUniformQ) {
            if (batchIdx == 0) {
                uniformQLen = static_cast<uint32_t>(qLen);
            } else if (qLen != uniformQLen) {
                return true;
            }
        } else {
            int64_t physicalQLen = maxSeqlenQ_;
            if (layoutQ_ == "TND") {
                if (cuSeqlensQ.size() <= static_cast<size_t>(batchIdx) + 1) {
                    return true; // Physical coverage cannot be established.
                }
                physicalQLen = cuSeqlensQ[batchIdx + 1] - cuSeqlensQ[batchIdx];
            }
            if (physicalQLen < 0 || qLen < physicalQLen) {
                return true;
            }
        }
        if (qLen == 0) {
            continue; // Physical Q coverage is checked separately; no KV is needed for zero effective Q.
        }
        if (kvLen == 0) {
            return true;
        }
        if (maskMode_ == static_cast<int32_t>(LoadBalance::SparseMode::RIGHT_DOWN_CAUSAL) && qLen > kvLen) {
            return true;
        }
        if (maskMode_ == static_cast<int32_t>(LoadBalance::SparseMode::BAND) && winRight_ != -1 &&
            qLen - kvLen > winRight_) {
            return true;
        }
    }
    return false;
}

bool FlashAttnMetadataCpuKernel::ShouldDisableKvL2() const
{
    // Unmerged query heads reuse the same K/V across separate tasks.
    if (param.kernelSplitMode != LoadBalance::KernelSplitMode::BN2_S1G_S2) {
        return false;
    }
    const uint32_t group = baseInfo.GetGroupSize();
    bool hasWork = false;
    for (uint32_t b = 0; b < baseInfo.batchSize; ++b) {
        const auto qLen = baseInfo.GetQuerySeqSize(b);
        if (qLen == 0 || baseInfo.GetKvSeqSize(b) == 0) {
            continue;
        }
        if (static_cast<uint64_t>(qLen) * group > mBaseSize_) {
            return false;
        }
        hasWork = true;
    }
    return hasWork;
}

void FlashAttnMetadataCpuKernel::SetMetadataHead(const LoadBalance::SectionStreamKResult& splitRes,
                                                 detail::FaMetadata& faMetadata)
{
    faMetadata.SetHeadMetadata(HEAD_SECTION_NUM_INDEX, splitRes.sectionNum);
    uint32_t uniformQLen = 0;
    uint32_t skipInitOutput = 0;
    if (!CheckNeedInitOutput(uniformQLen)) {
        // Mode 2 requires a physical-Q check in the kernel; older kernels conservatively initialize.
        skipInitOutput = (layoutQ_ != "TND" && !actualSeqlenQ_.empty()) ? 2U : 1U;
    }
    // head[8]: bits 0-1 encode the output initialization mode; bit 2 disables L2 caching for K/V.
    const uint32_t flags = skipInitOutput | (ShouldDisableKvL2() ? DISABLE_KV_L2_MASK : 0U);
    faMetadata.SetHeadMetadata(HEAD_FORWARD_FLAGS_INDEX, flags);
    faMetadata.SetHeadMetadata(HEAD_UNIFORM_Q_LEN_INDEX, skipInitOutput == 2U ? uniformQLen : 0U);
    faMetadata.SetHeadMetadata(HEAD_M_BASE_SIZE_INDEX, mBaseSize_);
    faMetadata.SetHeadMetadata(HEAD_S2_BASE_SIZE_INDEX, s2BaseSize_);
    if (std::any_of(splitRes.sectionFdResult.begin(), splitRes.sectionFdResult.end(),
                    [](LoadBalance::SectionStreamKFdResult result) { return result.usedVecNum > 0U; })) {
        faMetadata.SetHeadMetadata(HEAD_IS_FD_INDEX, 1U);
        KERNEL_LOG_INFO("FlashDecode is enabled.");
    }
    faMetadata.SetHeadMetadata(HEAD_AIC_NUM_INDEX, aicCoreNum_);
    faMetadata.SetHeadMetadata(HEAD_AIV_NUM_INDEX, aivCoreNum_);
    faMetadata.SetHeadMetadata(HEAD_OUTPUT_LAYOUT_INDEX, static_cast<FA_METADATA_T>(param.kernelSplitMode));
}

void FlashAttnMetadataCpuKernel::SetMetadataFa(const LoadBalance::SectionStreamKResult& splitRes,
                                               detail::FaMetadata& faMetadata)
{
    LoadBalance::SectionStreamKFaResult dummyHead{static_cast<uint32_t>(aicCoreNum_)}; // all zeror dummy head
    for (uint32_t secIdx = 0; secIdx < splitRes.sectionNum; ++secIdx) {
        auto& faRes = splitRes.sectionFaResult[secIdx];
        for (uint32_t aicIdx = 0; aicIdx < faRes.usedCoreNum; ++aicIdx) {
            auto& prevFaRes = (secIdx == 0U) ? dummyHead : splitRes.sectionFaResult[secIdx - 1U];
            auto prevLastCore = (secIdx == 0U) ? 0U : prevFaRes.usedCoreNum - 1U;
            FA_METADATA_T bnStart = (aicIdx == 0) ? prevFaRes.bNEnd[prevLastCore] : faRes.bNEnd[aicIdx - 1U];
            FA_METADATA_T mStart = (aicIdx == 0) ? prevFaRes.mEnd[prevLastCore] : faRes.mEnd[aicIdx - 1U];
            FA_METADATA_T s2Start = (aicIdx == 0) ? prevFaRes.s2End[prevLastCore] : faRes.s2End[aicIdx - 1U];

            faMetadata.SetFaMetadata(secIdx, aicIdx, FA_BN_START_INDEX, bnStart);
            faMetadata.SetFaMetadata(secIdx, aicIdx, FA_M_START_INDEX, mStart);
            faMetadata.SetFaMetadata(secIdx, aicIdx, FA_S2_START_INDEX, s2Start);
            faMetadata.SetFaMetadata(secIdx, aicIdx, FA_BN_END_INDEX, faRes.bNEnd[aicIdx]);
            faMetadata.SetFaMetadata(secIdx, aicIdx, FA_M_END_INDEX, faRes.mEnd[aicIdx]);
            faMetadata.SetFaMetadata(secIdx, aicIdx, FA_S2_END_INDEX, faRes.s2End[aicIdx]);
            faMetadata.SetFaMetadata(secIdx, aicIdx, FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX,
                                     faRes.firstFdDataWorkspaceIdx[aicIdx]);
        }
    }
}

void FlashAttnMetadataCpuKernel::SetMetadataFd(const LoadBalance::SectionStreamKResult& splitRes,
                                               detail::FaMetadata& faMetadata)
{
    for (uint32_t secIdx = 0; secIdx < splitRes.sectionNum; ++secIdx) {
        auto& fdRes = splitRes.sectionFdResult[secIdx];
        for (uint32_t aivIdx = 0; aivIdx < fdRes.usedVecNum; ++aivIdx) {
            uint32_t t = fdRes.taskIdx[aivIdx];
            faMetadata.SetFdMetadata(secIdx, aivIdx, FD_BN_IDX_INDEX, fdRes.bNIdx[t]);
            faMetadata.SetFdMetadata(secIdx, aivIdx, FD_M_IDX_INDEX, fdRes.mIdx[t]);
            faMetadata.SetFdMetadata(secIdx, aivIdx, FD_WORKSPACE_IDX_INDEX, fdRes.workspaceIdx[t]);
            faMetadata.SetFdMetadata(secIdx, aivIdx, FD_WORKSPACE_NUM_INDEX, fdRes.s2SplitNum[t]);
            faMetadata.SetFdMetadata(secIdx, aivIdx, FD_M_START_INDEX, fdRes.mStart[aivIdx]);
            faMetadata.SetFdMetadata(secIdx, aivIdx, FD_M_NUM_INDEX, fdRes.mLen[aivIdx]);
        }
    }
}

namespace {
static const char* kernelType = "FlashAttnMetadata";
REGISTER_CPU_KERNEL(kernelType, FlashAttnMetadataCpuKernel);
} // namespace

} // namespace aicpu::fa_metadata
