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
 * \file dequant_rope_quant_kvcache.h
 * \brief
 */
#ifndef DEQUANT_ROPE_QUANT_KVCACHE_DEQUANT_ROPE_QUANT_KVCACHE_H
#define DEQUANT_ROPE_QUANT_KVCACHE_DEQUANT_ROPE_QUANT_KVCACHE_H

namespace DequantRopeQuantKvcache {

using namespace AscendC;

constexpr int64_t BUFFER_NUM = 1;
constexpr int64_t DOUBLE_BUFFER_NUM = 1;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t MAX_UINT8 = 255;
constexpr int64_t ROPE_LAST_DIM_SPLIT = 2;
constexpr int64_t FP16_ONE_BLOCK_NUM = 16;
constexpr int64_t FP32_ONE_BLOCK_NUM = 8;
constexpr int64_t ONE_REPEAT_SIZE = 256;
constexpr int64_t FP16_ONE_REPEAT_NUM = 128;
constexpr int64_t FP32_ONE_REPEAT_NUM = 64;
constexpr int64_t INDICES_MAX__NUM = 512;
constexpr int64_t OFFSET_OVERRIDE = 2;

template <typename T>
__aicore__ inline T GetDiv(const T& value1, const T& value2)
{
    if (value2 == 0) {
        return value2;
    }
    return (value1) / value2;
}

template <typename T>
__aicore__ inline T GetCeilInt(const T& value1, const T& value2)
{
    if (value2 == 0) {
        return value2;
    }
    return (value1 + value2 - 1) / value2;
}

template <typename T>
__aicore__ inline T GetRem(const T& value1, const T& value2)
{
    if (value2 == 0) {
        return value2;
    }
    return value1 % value2;
}
template <class T>
struct queType {
    using type = float;
};
template <>
struct queType<half> {
    using type = half;
};

template <typename XTYPE, typename BIASTYPE, typename COSTYPE>
class RopeQuantKvcacheV2 {
public:
    using RopeT = typename queType<COSTYPE>::type;

    __aicore__ inline RopeQuantKvcacheV2(const DequantRopeQuantKvcacheTilingData* tilingData)
    {
        this->cacheSeqlen = tilingData->cacheSeqlen;
        this->seqlen = tilingData->seqlen;
        this->qHeadNum = tilingData->qHeadNum;
        this->kvHeadNum = tilingData->kvHeadNum;
        this->hiddenSize = tilingData->hiddenSize;
        this->qHiddenSize = tilingData->qHiddenSize;
        this->kHiddenSize = tilingData->kHiddenSize;
        this->vHiddenSize = tilingData->vHiddenSize;
        this->realCoreNum = tilingData->realCoreNum;
        this->frontCoreNum = tilingData->frontCoreNum;
        this->blockFactor = tilingData->blockFactor;
        this->tailCoreBlockFactor = tilingData->tailCoreBlockFactor;
        this->hasOffsetK = tilingData->hasOffsetK;
        this->hasOffsetV = tilingData->hasOffsetV;
        this->hiddenSizeFp32Align = tilingData->hiddenSizeFp32Align;
        this->hiddenSizeFp16Align = tilingData->hiddenSizeFp16Align;
        this->hiddenSizeInt8Align = tilingData->hiddenSizeInt8Align;
        this->OnceUBMaxS = tilingData->OnceUBMaxS;
        this->inputHiddenSize = this->qHiddenSize + this->kHiddenSize + this->vHiddenSize;
        this->isPA = tilingData->isPA;
        this->ifKVout = tilingData->ifKVout;
        this->hasBias = tilingData->hasBias;
        this->hasAS = tilingData->hasAS;
        this->batch = tilingData->batch;
    }

    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR indice,
                                GM_ADDR weight_scale, GM_ADDR activation_scale, GM_ADDR bias, GM_ADDR quant_scale_k,
                                GM_ADDR quant_scale_v, GM_ADDR quant_offset_k, GM_ADDR quant_offset_v, GM_ADDR q_out,
                                GM_ADDR k_out, GM_ADDR v_out, GM_ADDR k_cache_out, GM_ADDR v_cache_out)
    {
        auto blockIdx = GetBlockIdx();
        if (blockIdx > this->frontCoreNum - 1) {
            sCoreOffset =
                this->blockFactor * this->frontCoreNum + (blockIdx - this->frontCoreNum) * this->tailCoreBlockFactor;
            coreCalcSNum = this->tailCoreBlockFactor;
        } else {
            sCoreOffset = this->blockFactor * blockIdx;
            coreCalcSNum = this->blockFactor;
        }
        bOffset = GetDiv(sCoreOffset, this->seqlen);
        coreCalcSLoop = GetCeilInt(coreCalcSNum, OnceUBMaxS);
        coreCalcSLastNum = coreCalcSNum - (coreCalcSLoop - 1) * OnceUBMaxS;
        uint64_t onceB = GetCeilInt(OnceUBMaxS, seqlen);
        uint64_t kvDataNum = OnceUBMaxS * this->kvHeadNum * this->hiddenSize; // 8*128
        halfSize = hiddenSize / ROPE_LAST_DIM_SPLIT;
        const int64_t ropeBlockElems = BLOCK_SIZE / static_cast<int64_t>(sizeof(RopeT));
        this->halfSizeAlign = GetCeilInt(static_cast<int64_t>(halfSize), ropeBlockElems) * ropeBlockElems;
        this->ropeHeadStride = ROPE_LAST_DIM_SPLIT * this->halfSizeAlign;
        this->ropePadMode = (this->halfSizeAlign != static_cast<int64_t>(halfSize));
        this->qRopeHidden = this->qHeadNum * this->ropeHeadStride;
        this->kRopeHidden = this->kvHeadNum * this->ropeHeadStride;
        uint64_t qRopeDataNum = OnceUBMaxS * this->qRopeHidden;
        uint64_t kvRopeDataNum = OnceUBMaxS * this->kRopeHidden;
        this->cacheRowElems = this->kvHeadNum * this->hiddenSize;
        this->cacheRowAlign = GetCeilInt(this->cacheRowElems, BLOCK_SIZE) * BLOCK_SIZE;
        uint64_t cacheBufNum = OnceUBMaxS * this->cacheRowAlign;
        uint64_t qkvBlockOffset = sCoreOffset * (this->qHiddenSize + this->kHiddenSize + this->vHiddenSize);
        uint64_t cossinBlockOffset = sCoreOffset * this->hiddenSize;
        uint64_t kvCacheBlockOffset = bOffset * this->cacheSeqlen * this->kvHeadNum * this->hiddenSize;
        uint64_t indiceOffset = bOffset;
        this->indiceUbNum = ((onceB + 1 + FP32_ONE_BLOCK_NUM - 1) / FP32_ONE_BLOCK_NUM) * FP32_ONE_BLOCK_NUM;
        uint64_t qDataNum = OnceUBMaxS * this->qHeadNum * this->hiddenSize;
        uint64_t qBlockOffset = blockIdx * qDataNum;
        inputGm.SetGlobalBuffer((__gm__ XTYPE*)qkv + qkvBlockOffset);
        cosGm.SetGlobalBuffer((__gm__ COSTYPE*)cos + cossinBlockOffset, this->blockFactor * this->hiddenSize);
        cosGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        sinGm.SetGlobalBuffer((__gm__ COSTYPE*)sin + cossinBlockOffset, this->blockFactor * this->hiddenSize);
        sinGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        quantScaleKGm.SetGlobalBuffer((__gm__ float*)quant_scale_k, this->kHiddenSize);
        quantScaleKGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        quantScaleVGm.SetGlobalBuffer((__gm__ float*)quant_scale_v, this->kHiddenSize);
        quantScaleVGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);

        if (this->hasOffsetK == true) {
            quantOffsetKGm.SetGlobalBuffer((__gm__ float*)quant_offset_k, this->kHiddenSize);
            quantOffsetKGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            pipe.InitBuffer(offsetKQueue, this->kHiddenSize * sizeof(float));
        }

        if (this->hasOffsetV == true) {
            quantOffsetVGm.SetGlobalBuffer((__gm__ float*)quant_offset_v, this->kHiddenSize);
            quantOffsetVGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            pipe.InitBuffer(offsetVQueue, this->kHiddenSize * sizeof(float));
        }

        indiceGm.SetGlobalBuffer((__gm__ int32_t*)indice);
        indiceGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        outputGm.SetGlobalBuffer((__gm__ COSTYPE*)q_out + sCoreOffset * this->qHiddenSize);
        outputKGm.SetGlobalBuffer((__gm__ COSTYPE*)k_out + sCoreOffset * this->kHiddenSize);
        outputVGm.SetGlobalBuffer((__gm__ COSTYPE*)v_out + sCoreOffset * this->vHiddenSize);
        vCacheGm.SetGlobalBuffer((__gm__ int8_t*)v_cache_out);
        kCacheGm.SetGlobalBuffer((__gm__ int8_t*)k_cache_out);

        if constexpr (IsSameType<XTYPE, int32_t>::value) {
            if (this->hasBias == true) {
                biasGM.SetGlobalBuffer((__gm__ BIASTYPE*)bias);
            }
            if (this->hasAS == true) {
                asGM.SetGlobalBuffer((__gm__ float*)activation_scale + sCoreOffset);
            }
            wsGM.SetGlobalBuffer((__gm__ float*)weight_scale);
        }

        if constexpr (IsSameType<COSTYPE, half>::value && !IsSameType<XTYPE, int32_t>::value) {
            pipe.InitBuffer(qQueue, BUFFER_NUM, qRopeDataNum * sizeof(half));
            pipe.InitBuffer(kQueue, BUFFER_NUM, kvRopeDataNum * sizeof(half));
            pipe.InitBuffer(vQueue, BUFFER_NUM, kvDataNum * sizeof(half));
        } else {
            pipe.InitBuffer(qQueue, BUFFER_NUM, qDataNum * sizeof(float));
            pipe.InitBuffer(kQueue, BUFFER_NUM, kvDataNum * sizeof(float));
            pipe.InitBuffer(vQueue, BUFFER_NUM, kvDataNum * sizeof(float));
        }
        if constexpr (IsSameType<COSTYPE, bfloat16_t>::value) {
            cosUbOffset = OnceUBMaxS * this->hiddenSize;
        } else {
            cosUbOffset = 0;
        }
        if constexpr (IsSameType<XTYPE, bfloat16_t>::value) {
            qUbOffset = qDataNum;
            kUbOffset = kvDataNum;
        } else {
            qUbOffset = 0;
            kUbOffset = 0;
        }

        if constexpr (IsSameType<XTYPE, int32_t>::value) {
            if (this->hasBias == true) {
                pipe.InitBuffer(biasQueue, this->inputHiddenSize * sizeof(int32_t));
            }

            if (this->hasAS == true) {
                // as需要32字节对齐，ws和bias已对齐
                int64_t asUbNum = (OnceUBMaxS + FP32_ONE_BLOCK_NUM - 1) / FP32_ONE_BLOCK_NUM * FP32_ONE_BLOCK_NUM;
                pipe.InitBuffer(asQueue, BUFFER_NUM, asUbNum * sizeof(float));
                this->asOffset = 0;
            }
            pipe.InitBuffer(wsQueue, this->inputHiddenSize * sizeof(float));
        }

        pipe.InitBuffer(sinQueue, BUFFER_NUM, OnceUBMaxS * this->ropeHeadStride * sizeof(RopeT));
        pipe.InitBuffer(cosQueue, BUFFER_NUM, OnceUBMaxS * this->ropeHeadStride * sizeof(RopeT));
        pipe.InitBuffer(qOutQueue, BUFFER_NUM, qRopeDataNum * sizeof(RopeT));

        pipe.InitBuffer(scaleKQueue, this->kHiddenSize * sizeof(float));
        pipe.InitBuffer(scaleVQueue, this->kHiddenSize * sizeof(float));

        pipe.InitBuffer(indiceQueue, BUFFER_NUM, this->indiceUbNum * sizeof(int32_t));

        pipe.InitBuffer(tmpBuf0, kvDataNum * sizeof(float));

        pipe.InitBuffer(kCacheOutQueue, BUFFER_NUM, cacheBufNum * sizeof(int8_t));
        pipe.InitBuffer(vCacheOutQueue, BUFFER_NUM, cacheBufNum * sizeof(int8_t));

        eventIdMTE2ToS = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>());
        eventIdSToMTE2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_MTE2>());
        eventIdVToMTE3V = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
        eventIdVToMTE3K = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
        eventIdMTE3ToMTE2K = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
        eventIdMTE2ToMTE3V = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>());
        eventIdMTE3ToMTE2V = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
        oneRepeatNum = ONE_REPEAT_SIZE / sizeof(RopeT);
        repeatStride = this->ropeHeadStride * static_cast<int64_t>(sizeof(RopeT)) / BLOCK_SIZE;
        hRepeatTime = this->kvHeadNum * hiddenSize / FP32_ONE_REPEAT_NUM;
        hRepeatAligned = (this->kvHeadNum * hiddenSize % FP32_ONE_REPEAT_NUM == 0) ? 1 : 0;
        repeatStrideF = this->kvHeadNum * hiddenSize * static_cast<int64_t>(sizeof(float)) / BLOCK_SIZE;
    }

    __aicore__ inline void Process()
    {
        quantScaleKUb = scaleKQueue.Get<float>();
        quantScaleVUb = scaleVQueue.Get<float>();

        DataCopy(quantScaleKUb, quantScaleKGm, this->kHiddenSize);
        DataCopy(quantScaleVUb, quantScaleVGm, this->kHiddenSize);

        if (this->hasOffsetK == true) {
            offsetKUb = offsetKQueue.Get<float>();
            DataCopy(offsetKUb, quantOffsetKGm, this->kHiddenSize);
        }
        if (this->hasOffsetV == true) {
            offsetVUb = offsetVQueue.Get<float>();
            DataCopy(offsetVUb, quantOffsetVGm, this->kHiddenSize);
        }

        if constexpr (IsSameType<XTYPE, int32_t>::value) {
            wsUb = wsQueue.Get<float>();
            DataCopy(wsUb, wsGM, inputHiddenSize);
            qWsUb = wsUb;
            kWsUb = wsUb[qHiddenSize];
            vWsUb = wsUb[qHiddenSize + kHiddenSize];
            if (this->hasBias == true) {
                biasUb = biasQueue.Get<BIASTYPE>();
                if constexpr (IsSameType<BIASTYPE, bfloat16_t>::value || IsSameType<BIASTYPE, half>::value) {
                    biasUbOffset = inputHiddenSize;
                } else {
                    biasUbOffset = 0;
                }

                DataCopy(biasUb[biasUbOffset], biasGM, inputHiddenSize);
            }
        }

        PipeBarrier<PIPE_ALL>();

        if (IsSameType<XTYPE, int32_t>::value && IsSameType<BIASTYPE, float>::value == false &&
            IsSameType<BIASTYPE, int32_t>::value == false && this->hasBias == true) {
            LocalTensor<float> biasInUb = biasUb.template ReinterpretCast<float>();
            Cast(biasInUb, biasUb[biasUbOffset], RoundMode::CAST_NONE, inputHiddenSize);
        }

        if (IsSameType<XTYPE, int32_t>::value && this->hasBias == true) {
            qBiasUb = biasUb;
            if constexpr (IsSameType<BIASTYPE, bfloat16_t>::value || IsSameType<BIASTYPE, half>::value) {
                kBiasUb = biasUb[qHiddenSize * OFFSET_OVERRIDE];
                vBiasUb = biasUb[(qHiddenSize + kHiddenSize) * OFFSET_OVERRIDE];
            } else {
                kBiasUb = biasUb[qHiddenSize];
                vBiasUb = biasUb[qHiddenSize + kHiddenSize];
            }
        }

        if (this->ifKVout == true) {
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2K);
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2V);
        }

        dataCopyParamsK_ = {(uint16_t)OnceUBMaxS, static_cast<uint32_t>(this->kHiddenSize * sizeof(XTYPE)),
                            static_cast<uint32_t>((this->vHiddenSize + this->qHiddenSize) * sizeof(XTYPE)), 0, 0};
        dataCopyParamsQ_ = {(uint16_t)OnceUBMaxS, static_cast<uint32_t>(this->qHiddenSize * sizeof(XTYPE)),
                            static_cast<uint32_t>((this->kHiddenSize + this->vHiddenSize) * sizeof(XTYPE)), 0, 0};
        dataCopyParamsV_ = {(uint16_t)OnceUBMaxS, static_cast<uint32_t>(this->vHiddenSize * sizeof(XTYPE)),
                            static_cast<uint32_t>((this->qHiddenSize + this->kHiddenSize) * sizeof(XTYPE)), 0, 0};

        for (uint32_t ubLoopIndex = 0; ubLoopIndex < coreCalcSLoop - 1; ubLoopIndex++) {
            computeQKV(OnceUBMaxS);
        }

        dataCopyParamsK_ = {(uint16_t)coreCalcSLastNum, static_cast<uint32_t>(this->kHiddenSize * sizeof(XTYPE)),
                            static_cast<uint32_t>((this->vHiddenSize + this->qHiddenSize) * sizeof(XTYPE)), 0, 0};
        dataCopyParamsQ_ = {(uint16_t)coreCalcSLastNum, static_cast<uint32_t>(this->qHiddenSize * sizeof(XTYPE)),
                            static_cast<uint32_t>((this->kHiddenSize + this->vHiddenSize) * sizeof(XTYPE)), 0, 0};
        dataCopyParamsV_ = {(uint16_t)coreCalcSLastNum, static_cast<uint32_t>(this->vHiddenSize * sizeof(XTYPE)),
                            static_cast<uint32_t>((this->qHiddenSize + this->kHiddenSize) * sizeof(XTYPE)), 0, 0};
        computeQKV(coreCalcSLastNum);
        if (this->ifKVout == true) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2K);
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2V);
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(eventIdMTE2ToS);
        GetTPipePtr()->ReleaseEventID<HardEvent::S_MTE2>(eventIdSToMTE2);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(eventIdVToMTE3V);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(eventIdVToMTE3K);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2K);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(eventIdMTE2ToMTE3V);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2V);
    }

private:
    __aicore__ inline void CastCache(LocalTensor<int8_t> dst, LocalTensor<half> src, int64_t onceS)
    {
        if (this->cacheRowAlign == this->cacheRowElems) {
            Cast(dst, src, RoundMode::CAST_NONE, onceS * this->cacheRowElems);
            return;
        }
        for (int64_t r = 0; r < onceS; ++r) {
            Cast(dst[r * this->cacheRowAlign], src[r * this->cacheRowElems], RoundMode::CAST_NONE, this->cacheRowElems);
        }
    }

    __aicore__ inline void AddRopeHalfHeads(LocalTensor<RopeT> dst, LocalTensor<RopeT> src0, LocalTensor<RopeT> src1,
                                            int64_t totalHalves)
    {
        if (totalHalves <= 0) {
            return;
        }
        const int64_t halfStrideBlk = this->halfSizeAlign * static_cast<int64_t>(sizeof(RopeT)) / BLOCK_SIZE;
        if (halfSize <= oneRepeatNum && halfStrideBlk <= MAX_UINT8) {
            AscendC::SetMaskNorm();
            SetVectorMask<RopeT>(halfSize);
            const uint8_t repStride = static_cast<uint8_t>(halfStrideBlk);
            for (int64_t done = 0; done < totalHalves; done += MAX_UINT8) {
                int64_t cnt = AscendC::Std::min(totalHalves - done, MAX_UINT8);
                int64_t off = done * this->halfSizeAlign;
                Add<RopeT, false>(dst[off], src0[off], src1[off], halfSize, static_cast<uint8_t>(cnt),
                                  {1, 1, 1, repStride, repStride, repStride});
            }
        } else {
            for (int64_t h = 0; h < totalHalves; ++h) {
                int64_t off = h * this->halfSizeAlign;
                Add(dst[off], src0[off], src1[off], halfSize);
            }
        }
    }

    __aicore__ inline void copyCacheRows(GlobalTensor<int8_t>& cacheGm, const LocalTensor<int8_t>& src,
                                         int64_t dstOffset, int64_t srcIndex, int64_t sNum)
    {
        if (sNum <= 0) {
            return;
        }
        if (this->cacheRowAlign == this->cacheRowElems) {
            DataCopy(cacheGm[dstOffset], src[srcIndex * this->cacheRowAlign], sNum * this->cacheRowElems);
            return;
        }
        DataCopyExtParams cacheCopyParams = {static_cast<uint16_t>(sNum), static_cast<uint32_t>(this->cacheRowElems), 0,
                                             0, 0};
        DataCopyPad(cacheGm[dstOffset], src[srcIndex * this->cacheRowAlign], cacheCopyParams);
    }

    __aicore__ inline void copyOutcache(int64_t bIndex, int64_t sNum, int64_t sIndex, int64_t sIndexUb,
                                        LocalTensor<int8_t> vOut, LocalTensor<int8_t> kOut)
    {
        int64_t index = indiceUb.GetValue(bIndex);
        if (this->isPA == true) {
            if (index >= 0) {
                bool hasLaterSameBlock = false;
                int64_t curToken = this->sCoreOffset + sIndexUb;
                for (int64_t j = curToken + sNum; j < this->batch; j++) {
                    if (indiceGm.GetValue(j) == index) {
                        hasLaterSameBlock = true;
                        break;
                    }
                }
                if (!hasLaterSameBlock) {
                    copyCacheRows(vCacheGm, vOut, index * this->cacheRowElems, sIndexUb, sNum);
                    copyCacheRows(kCacheGm, kOut, index * this->cacheRowElems, sIndexUb, sNum);
                }
            }
        } else {
            int64_t dstOffset = ((bOffset + bIndex) * this->cacheSeqlen + index + sIndex) * this->cacheRowElems;
            copyCacheRows(vCacheGm, vOut, dstOffset, sIndexUb, sNum);
            copyCacheRows(kCacheGm, kOut, dstOffset, sIndexUb, sNum);
        }
    }

    __aicore__ inline void computeQKV(int64_t onceS)
    {
        int64_t cosOffset = sOffset * this->hiddenSize;

        LocalTensor<COSTYPE> cosInUb = cosQueue.AllocTensor<COSTYPE>();
        LocalTensor<COSTYPE> sinInUb = sinQueue.AllocTensor<COSTYPE>();

        if (this->ropePadMode) {
            if constexpr (IsSameType<COSTYPE, half>::value) {
                DataCopyExtParams cosPadParams = {static_cast<uint16_t>(onceS * ROPE_LAST_DIM_SPLIT),
                                                  static_cast<uint32_t>(this->halfSize * sizeof(half)), 0, 0, 0};
                DataCopyPadExtParams<COSTYPE> cosPadExt{};
                DataCopyPad(cosInUb, cosGm[cosOffset], cosPadParams, cosPadExt);
                DataCopyPad(sinInUb, sinGm[cosOffset], cosPadParams, cosPadExt);
            }
        } else {
            DataCopy(cosInUb[cosUbOffset], cosGm[cosOffset], onceS * this->hiddenSize);
            DataCopy(sinInUb[cosUbOffset], sinGm[cosOffset], onceS * this->hiddenSize);
        }

        sinQueue.EnQue(sinInUb);
        cosQueue.EnQue(cosInUb);
        sinInUb = sinQueue.DeQue<COSTYPE>();
        cosInUb = cosQueue.DeQue<COSTYPE>();

        indiceUb = indiceQueue.AllocTensor<int32_t>();
        this->bOffset = GetDiv(sCoreOffset, seqlen);
        int64_t actualOnceB = GetDiv(sCoreOffset + onceS - 1, seqlen) - this->bOffset + 1;
        int64_t batchRemain = this->batch - this->bOffset;
        int64_t indiceCopyNum = AscendC::Std::min(actualOnceB, AscendC::Std::min(batchRemain, this->indiceUbNum));
        dataCopyParamsIndice_ = {1, static_cast<uint32_t>(indiceCopyNum * static_cast<int64_t>(sizeof(int32_t))), 0, 0,
                                 0};

        DataCopyPad(indiceUb, indiceGm[this->bOffset], dataCopyParamsIndice_, padParamsIndice_);
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2ToS);

        if (IsSameType<XTYPE, int32_t>::value && this->hasAS == true) {
            DataCopyExtParams dataCopyParamsAs;
            DataCopyPadExtParams<float> padParamsAs;
            dataCopyParamsAs.blockCount = 1;
            dataCopyParamsAs.blockLen = onceS * sizeof(float);
            dataCopyParamsAs.srcStride = 0;
            dataCopyParamsAs.dstStride = 0;
            padParamsAs.isPad = false;
            padParamsAs.paddingValue = static_cast<float>(0);
            padParamsAs.leftPadding = 0;
            padParamsAs.rightPadding = 0;
            asUb = asQueue.AllocTensor<float>();
            DataCopyPad(asUb, asGM[asOffset], dataCopyParamsAs, padParamsAs);
        }

        LocalTensor<XTYPE> qCopyInUb = qQueue.AllocTensor<XTYPE>();
        if (this->ropePadMode && IsSameType<XTYPE, half>::value && IsSameType<COSTYPE, half>::value) {
            if constexpr (IsSameType<XTYPE, half>::value) {
                if (this->qHeadNum > 0) {
                    DataCopyExtParams qRowPad = {static_cast<uint16_t>(this->qHeadNum * ROPE_LAST_DIM_SPLIT),
                                                 static_cast<uint32_t>(this->halfSize * sizeof(half)), 0, 0, 0};
                    for (int64_t r = 0; r < onceS; ++r) {
                        DataCopyPad(qCopyInUb[r * this->qRopeHidden], inputGm[(sOffset + r) * inputHiddenSize], qRowPad,
                                    padParamsQ_);
                    }
                }
            }
        } else {
            DataCopyPad(qCopyInUb[qUbOffset], inputGm[sOffset * inputHiddenSize], dataCopyParamsQ_, padParamsQ_);
        }

        if (this->ifKVout == true) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2K);
        }

        LocalTensor<XTYPE> kCopyInUb = kQueue.AllocTensor<XTYPE>();
        if (this->ropePadMode && IsSameType<XTYPE, half>::value && IsSameType<COSTYPE, half>::value) {
            if constexpr (IsSameType<XTYPE, half>::value) {
                if (this->kvHeadNum > 0) {
                    DataCopyExtParams kRowPad = {static_cast<uint16_t>(this->kvHeadNum * ROPE_LAST_DIM_SPLIT),
                                                 static_cast<uint32_t>(this->halfSize * sizeof(half)), 0, 0, 0};
                    for (int64_t r = 0; r < onceS; ++r) {
                        DataCopyPad(kCopyInUb[r * this->kRopeHidden],
                                    inputGm[(sOffset + r) * inputHiddenSize + qHiddenSize], kRowPad, padParamsK_);
                    }
                }
            }
        } else {
            DataCopyPad(kCopyInUb[kUbOffset], inputGm[sOffset * inputHiddenSize + qHiddenSize], dataCopyParamsK_,
                        padParamsK_);
        }

        kQueue.EnQue(kCopyInUb);
        qQueue.EnQue(qCopyInUb);

        LocalTensor<typename queType<COSTYPE>::type> cosUb =
            cosInUb.template ReinterpretCast<typename queType<COSTYPE>::type>();
        LocalTensor<typename queType<COSTYPE>::type> sinUb =
            sinInUb.template ReinterpretCast<typename queType<COSTYPE>::type>();
        if constexpr (IsSameType<COSTYPE, bfloat16_t>::value) {
            Cast(sinUb, sinInUb[cosUbOffset], RoundMode::CAST_NONE, onceS * this->hiddenSize);
            Cast(cosUb, cosInUb[cosUbOffset], RoundMode::CAST_NONE, onceS * this->hiddenSize);
            PipeBarrier<PIPE_V>();
        }

        if (this->hiddenSize > ROPE_LAST_DIM_SPLIT * oneRepeatNum || repeatStride > MAX_UINT8 || onceS > MAX_UINT8) {
            for (uint64_t r = 0; r < onceS; r++) {
                Muls(sinUb[r * this->ropeHeadStride], sinUb[r * this->ropeHeadStride], (RopeT)-1.0, halfSize);
            }
        } else {
            const uint8_t repStride = static_cast<uint8_t>(repeatStride);
            Muls(sinUb, sinUb, (RopeT)-1.0, halfSize, onceS, {1, 1, repStride, repStride});
        }
        int64_t firstS = GetRem(sCoreOffset, seqlen);
        int64_t firstStepSeq = seqlen - firstS < onceS ? seqlen - firstS : onceS;
        int64_t seqLoop = GetDiv((onceS - firstStepSeq), seqlen);
        int64_t lastStepSeq = GetRem((onceS - firstStepSeq), seqlen);
        int64_t sIndexUb = 0;
        PipeBarrier<PIPE_V>();

        kCopyInUb = kQueue.DeQue<XTYPE>();
        qCopyInUb = qQueue.DeQue<XTYPE>();

        LocalTensor<float> tmpBufFP32 = tmpBuf0.Get<float>();
        LocalTensor<RopeT> qOutUb = qOutQueue.AllocTensor<RopeT>();

        if constexpr (IsSameType<XTYPE, int32_t>::value) {
            dequantUb(kCopyInUb[kUbOffset], kBiasUb, kWsUb, onceS, this->kHiddenSize);
            dequantUb(qCopyInUb[qUbOffset], qBiasUb, qWsUb, onceS, this->qHiddenSize);

            if constexpr (IsSameType<COSTYPE, half>::value) {
                LocalTensor<COSTYPE> kInUb = kCopyInUb.template ReinterpretCast<COSTYPE>();
                LocalTensor<COSTYPE> qInUb = qCopyInUb.template ReinterpretCast<COSTYPE>();
                LocalTensor<float> kInF32Ub = kCopyInUb.template ReinterpretCast<float>();
                LocalTensor<float> qInF32Ub = qCopyInUb.template ReinterpretCast<float>();
                PipeBarrier<PIPE_V>();
                if (this->ropePadMode) {
                    // Cast compact FP32 half-heads into disjoint zero-initialized padded FP16 buffers, then copy back.
                    LocalTensor<half> kTmpF16 = tmpBufFP32.template ReinterpretCast<half>();
                    Duplicate<half>(kTmpF16, static_cast<half>(0), onceS * this->kRopeHidden);
                    Duplicate<half>(qOutUb, static_cast<half>(0), onceS * this->qRopeHidden);
                    PipeBarrier<PIPE_V>();
                    const int64_t totalKHalves = onceS * this->kvHeadNum * ROPE_LAST_DIM_SPLIT;
                    for (int64_t h = 0; h < totalKHalves; ++h) {
                        Cast(kTmpF16[h * this->halfSizeAlign], kInF32Ub[h * halfSize], RoundMode::CAST_RINT, halfSize);
                    }
                    const int64_t totalQHalves = onceS * this->qHeadNum * ROPE_LAST_DIM_SPLIT;
                    for (int64_t h = 0; h < totalQHalves; ++h) {
                        Cast(qOutUb[h * this->halfSizeAlign], qInF32Ub[h * halfSize], RoundMode::CAST_RINT, halfSize);
                    }
                    PipeBarrier<PIPE_V>();
                    DataCopy(kInUb, kTmpF16, onceS * this->kRopeHidden);
                    DataCopy(qInUb, qOutUb, onceS * this->qRopeHidden);
                } else {
                    Cast(kInUb, kInF32Ub, RoundMode::CAST_RINT, onceS * this->kHiddenSize);
                    Cast(qInUb, qInF32Ub, RoundMode::CAST_RINT, onceS * this->qHiddenSize);
                }
                PipeBarrier<PIPE_V>();
            }
        }
        LocalTensor<RopeT> kInUb = kCopyInUb.template ReinterpretCast<RopeT>();
        LocalTensor<RopeT> qInUb = qCopyInUb.template ReinterpretCast<RopeT>();
        if constexpr (IsSameType<XTYPE, bfloat16_t>::value) {
            Cast(kInUb, kCopyInUb[kUbOffset], RoundMode::CAST_NONE, onceS * this->kHiddenSize);
            Cast(qInUb, qCopyInUb[qUbOffset], RoundMode::CAST_NONE, onceS * this->qHiddenSize);
            PipeBarrier<PIPE_V>();
        }

        // k rope
        LocalTensor<RopeT> kOutUbF16 = tmpBufFP32.template ReinterpretCast<RopeT>();

        if (halfSize <= oneRepeatNum && kvHeadNum == 1 && repeatStride < MAX_UINT8 && onceS < MAX_UINT8) {
            AscendC::SetMaskNorm();
            SetVectorMask<RopeT>(halfSize);
            const uint8_t repStride = static_cast<uint8_t>(repeatStride);

            Mul<RopeT, false>(kOutUbF16, kInUb[this->halfSizeAlign], sinUb, halfSize, onceS,
                              {1, 1, 1, repStride, repStride, repStride});
            Mul<RopeT, false>(kOutUbF16[this->halfSizeAlign], kInUb, sinUb[this->halfSizeAlign], halfSize, onceS,
                              {1, 1, 1, repStride, repStride, repStride});
            PipeBarrier<PIPE_V>();
            Mul<RopeT, false>(kInUb, kInUb, cosUb, halfSize, onceS, {1, 1, 1, repStride, repStride, repStride});
            Mul<RopeT, false>(kInUb[this->halfSizeAlign], kInUb[this->halfSizeAlign], cosUb[this->halfSizeAlign],
                              halfSize, onceS, {1, 1, 1, repStride, repStride, repStride});
        } else {
            for (uint64_t loopS = 0; loopS < onceS; loopS++) {
                int64_t cosBase = static_cast<int64_t>(loopS) * this->ropeHeadStride;
                for (uint64_t loopH = 0; loopH < this->kvHeadNum; loopH++) {
                    int64_t base = static_cast<int64_t>(loopS * this->kvHeadNum + loopH) * this->ropeHeadStride;
                    Mul(kOutUbF16[base], kInUb[base + this->halfSizeAlign], sinUb[cosBase], halfSize);
                    Mul(kOutUbF16[base + this->halfSizeAlign], kInUb[base], sinUb[cosBase + this->halfSizeAlign],
                        halfSize);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint64_t loopS = 0; loopS < onceS; loopS++) {
                int64_t cosBase = static_cast<int64_t>(loopS) * this->ropeHeadStride;
                for (uint64_t loopH = 0; loopH < this->kvHeadNum; loopH++) {
                    int64_t base = static_cast<int64_t>(loopS * this->kvHeadNum + loopH) * this->ropeHeadStride;
                    if (this->ropePadMode) {
                        Mul(kInUb[base], kInUb[base], cosUb[cosBase], halfSize);
                        Mul(kInUb[base + this->halfSizeAlign], kInUb[base + this->halfSizeAlign],
                            cosUb[cosBase + this->halfSizeAlign], halfSize);
                    } else {
                        Mul(kInUb[base], kInUb[base], cosUb[cosBase], hiddenSize);
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();

        if constexpr (IsSameType<RopeT, float>::value) {
            Add(tmpBufFP32, kOutUbF16, kInUb, onceS * this->kHiddenSize);
        } else {
            if (this->ropePadMode) {
                AddRopeHalfHeads(kInUb, kOutUbF16, kInUb, onceS * this->kvHeadNum * ROPE_LAST_DIM_SPLIT);
            } else {
                Add(kInUb, kOutUbF16, kInUb, onceS * this->kHiddenSize);
            }
            PipeBarrier<PIPE_V>();
            if (this->ropePadMode) {
                const int64_t totalKHalves = onceS * this->kvHeadNum * ROPE_LAST_DIM_SPLIT;
                for (int64_t h = 0; h < totalKHalves; ++h) {
                    Cast(tmpBufFP32[h * halfSize], kInUb[h * this->halfSizeAlign], RoundMode::CAST_NONE, halfSize);
                }
            } else {
                Cast(tmpBufFP32, kInUb, RoundMode::CAST_NONE, onceS * this->kHiddenSize);
            }
        }

        if (this->ifKVout == true) {
            auto kRealOut = kInUb.template ReinterpretCast<COSTYPE>();
            if constexpr (IsSameType<COSTYPE, bfloat16_t>::value) {
                PipeBarrier<PIPE_V>();
                Cast(kRealOut, tmpBufFP32, RoundMode::CAST_RINT, onceS * this->kHiddenSize);
            }
            SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3K);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3K);
            if (this->ropePadMode) {
                if constexpr (IsSameType<COSTYPE, half>::value) {
                    if (this->kvHeadNum > 0) {
                        DataCopyExtParams kOutPad = {
                            static_cast<uint16_t>(onceS * this->kvHeadNum * ROPE_LAST_DIM_SPLIT),
                            static_cast<uint32_t>(this->halfSize * sizeof(half)), 0, 0, 0};
                        DataCopyPad(outputKGm[sOffset * this->kHiddenSize], kRealOut, kOutPad);
                    }
                }
            } else {
                DataCopy(outputKGm[sOffset * this->kHiddenSize], kRealOut, onceS * this->kHiddenSize);
            }
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2K);
        }
        // k quant

        kQueue.FreeTensor(kInUb);

        PipeBarrier<PIPE_V>();

        if (onceS * this->kvHeadNum < MAX_UINT8 && repeatStrideF < MAX_UINT8 && this->hRepeatAligned == 1) {
            AscendC::SetMaskNorm();
            SetVectorMask<float>(FP32_ONE_REPEAT_NUM);
            for (uint32_t r = 0; r < hRepeatTime; r++) {
                Div<float, false>(
                    tmpBufFP32[r * FP32_ONE_REPEAT_NUM], tmpBufFP32[r * FP32_ONE_REPEAT_NUM],
                    quantScaleKUb[r * FP32_ONE_REPEAT_NUM], FP32_ONE_REPEAT_NUM, onceS,
                    {1, 1, 1, static_cast<uint8_t>(repeatStrideF), static_cast<uint8_t>(repeatStrideF), 0});
            }
            PipeBarrier<PIPE_V>();
            if (this->hasOffsetK == true) {
                for (uint32_t r = 0; r < hRepeatTime; r++) {
                    Add<float, false>(
                        tmpBufFP32[r * FP32_ONE_REPEAT_NUM], tmpBufFP32[r * FP32_ONE_REPEAT_NUM],
                        offsetKUb[r * FP32_ONE_REPEAT_NUM], FP32_ONE_REPEAT_NUM, onceS,
                        {1, 1, 1, static_cast<uint8_t>(repeatStrideF), static_cast<uint8_t>(repeatStrideF), 0});
                }
            }
        } else {
            for (uint32_t r = 0; r < onceS; r++) {
                Div(tmpBufFP32[r * this->hiddenSize * this->kvHeadNum],
                    tmpBufFP32[r * this->hiddenSize * this->kvHeadNum], quantScaleKUb,
                    this->hiddenSize * this->kvHeadNum);
            }
            PipeBarrier<PIPE_V>();
            if (this->hasOffsetK == true) {
                for (uint32_t r = 0; r < onceS; r++) {
                    Add(tmpBufFP32[r * this->hiddenSize * this->kvHeadNum],
                        tmpBufFP32[r * this->hiddenSize * this->kvHeadNum], offsetKUb,
                        this->hiddenSize * this->kvHeadNum);
                }
            }
        }

        PipeBarrier<PIPE_V>();
        LocalTensor<half> kOutF16 = tmpBufFP32.template ReinterpretCast<half>();
        LocalTensor<int8_t> kOutUbS8 = kCacheOutQueue.AllocTensor<int8_t>();

        LocalTensor<int16_t> kOutUbS16 = tmpBufFP32.template ReinterpretCast<int16_t>();
        Cast(kOutUbS16, tmpBufFP32, RoundMode::CAST_RINT, onceS * this->kHiddenSize);
        PipeBarrier<PIPE_V>();
        Cast(kOutF16, kOutUbS16, RoundMode::CAST_NONE, onceS * this->kHiddenSize);
        PipeBarrier<PIPE_V>();
        CastCache(kOutUbS8, kOutF16, onceS);
        PipeBarrier<PIPE_V>();
        kCacheOutQueue.EnQue(kOutUbS8);
        LocalTensor<int8_t> kOut = kCacheOutQueue.DeQue<int8_t>();

        if (this->ifKVout == true) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2V);
        }
        LocalTensor<XTYPE> vCopyInUb = vQueue.AllocTensor<XTYPE>();
        DataCopyPad(vCopyInUb, inputGm[sOffset * inputHiddenSize + this->qHiddenSize + this->kHiddenSize],
                    dataCopyParamsV_, padParamsV_);
        if (this->ifKVout == true) {
            SetFlag<HardEvent::MTE2_MTE3>(eventIdMTE2ToMTE3V);
        }
        vQueue.EnQue(vCopyInUb);

        // q rope

        if (halfSize <= oneRepeatNum && repeatStride < MAX_UINT8 && this->qHeadNum < MAX_UINT8) {
            AscendC::SetMaskNorm();
            SetVectorMask<RopeT>(halfSize);
            const uint8_t repStride = static_cast<uint8_t>(repeatStride);
            for (uint64_t r = 0; r < onceS; r++) {
                Mul<RopeT, false>(qOutUb[r * this->qRopeHidden], qInUb[r * this->qRopeHidden + this->halfSizeAlign],
                                  sinUb[r * this->ropeHeadStride], halfSize, this->qHeadNum,
                                  {1, 1, 1, repStride, repStride, 0});
                Mul<RopeT, false>(qOutUb[r * this->qRopeHidden + this->halfSizeAlign], qInUb[r * this->qRopeHidden],
                                  sinUb[r * this->ropeHeadStride + this->halfSizeAlign], halfSize, this->qHeadNum,
                                  {1, 1, 1, repStride, repStride, 0});
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < onceS; r++) {
                Mul<RopeT, false>(qInUb[r * this->qRopeHidden], qInUb[r * this->qRopeHidden],
                                  cosUb[r * this->ropeHeadStride], halfSize, this->qHeadNum,
                                  {1, 1, 1, repStride, repStride, 0});
                Mul<RopeT, false>(qInUb[r * this->qRopeHidden + this->halfSizeAlign],
                                  qInUb[r * this->qRopeHidden + this->halfSizeAlign],
                                  cosUb[r * this->ropeHeadStride + this->halfSizeAlign], halfSize, this->qHeadNum,
                                  {1, 1, 1, repStride, repStride, 0});
            }
        } else {
            for (uint64_t loopS = 0; loopS < onceS; loopS++) {
                int64_t cosBase = static_cast<int64_t>(loopS) * this->ropeHeadStride;
                for (uint64_t loopH = 0; loopH < this->qHeadNum; loopH++) {
                    int64_t base = static_cast<int64_t>(loopS * this->qHeadNum + loopH) * this->ropeHeadStride;
                    Mul(qOutUb[base], qInUb[base + this->halfSizeAlign], sinUb[cosBase], halfSize);
                    Mul(qOutUb[base + this->halfSizeAlign], qInUb[base], sinUb[cosBase + this->halfSizeAlign],
                        halfSize);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint64_t loopS = 0; loopS < onceS; loopS++) {
                int64_t cosBase = static_cast<int64_t>(loopS) * this->ropeHeadStride;
                for (uint64_t loopH = 0; loopH < this->qHeadNum; loopH++) {
                    int64_t base = static_cast<int64_t>(loopS * this->qHeadNum + loopH) * this->ropeHeadStride;
                    if (this->ropePadMode) {
                        Mul(qInUb[base], qInUb[base], cosUb[cosBase], halfSize);
                        Mul(qInUb[base + this->halfSizeAlign], qInUb[base + this->halfSizeAlign],
                            cosUb[cosBase + this->halfSizeAlign], halfSize);
                    } else {
                        Mul(qInUb[base], qInUb[base], cosUb[cosBase], hiddenSize);
                    }
                }
            }
        }
        sinQueue.FreeTensor(sinUb);
        cosQueue.FreeTensor(cosUb);
        PipeBarrier<PIPE_V>();
        if (this->ropePadMode) {
            AddRopeHalfHeads(qOutUb, qOutUb, qInUb, onceS * this->qHeadNum * ROPE_LAST_DIM_SPLIT);
        } else {
            Add(qOutUb, qOutUb, qInUb, onceS * this->qHiddenSize);
        }
        LocalTensor<COSTYPE> qRealOut = qOutUb.template ReinterpretCast<COSTYPE>();
        if constexpr (IsSameType<COSTYPE, bfloat16_t>::value) {
            PipeBarrier<PIPE_V>();
            Cast(qRealOut, qOutUb, RoundMode::CAST_RINT, onceS * this->qHiddenSize);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        qQueue.FreeTensor(qInUb);
        qOutQueue.EnQue(qOutUb);
        auto qOut = qOutQueue.DeQue<RopeT>();
        qRealOut = qOut.template ReinterpretCast<COSTYPE>();

        if (this->ropePadMode) {
            if constexpr (IsSameType<COSTYPE, half>::value) {
                if (this->qHeadNum > 0) {
                    DataCopyExtParams qOutPad = {static_cast<uint16_t>(onceS * this->qHeadNum * ROPE_LAST_DIM_SPLIT),
                                                 static_cast<uint32_t>(this->halfSize * sizeof(half)), 0, 0, 0};
                    DataCopyPad(outputGm[sOffset * this->qHiddenSize], qRealOut, qOutPad);
                }
            }
        } else {
            DataCopy(outputGm[sOffset * this->qHiddenSize], qRealOut, onceS * this->qHiddenSize);
        }
        qOutQueue.FreeTensor(qOut);

        // v quant
        LocalTensor<int8_t> vOutUbS8 = vCacheOutQueue.AllocTensor<int8_t>();
        vCopyInUb = vQueue.DeQue<XTYPE>();
        if constexpr (IsSameType<XTYPE, int32_t>::value) {
            dequantUb(vCopyInUb, vBiasUb, vWsUb, onceS, this->vHiddenSize);
        }
        if (IsSameType<XTYPE, int32_t>::value && this->hasAS == true) {
            asQueue.FreeTensor(asUb);
            this->asOffset += onceS;
        }
        if constexpr (IsSameType<XTYPE, int32_t>::value) {
            PipeBarrier<PIPE_V>();
            LocalTensor<float> vFloatUb = vCopyInUb.template ReinterpretCast<float>();
            DataCopy(tmpBufFP32, vFloatUb, onceS * this->vHiddenSize);
            PipeBarrier<PIPE_V>();
        }
        if (this->ifKVout == true) {
            WaitFlag<HardEvent::MTE2_MTE3>(eventIdMTE2ToMTE3V);
            LocalTensor<COSTYPE> vCopyOutUb = vCopyInUb.template ReinterpretCast<COSTYPE>();

            if constexpr (IsSameType<XTYPE, int32_t>::value) {
                LocalTensor<float> vFloatUb = vCopyInUb.template ReinterpretCast<float>();
                Cast(vCopyOutUb, vFloatUb, RoundMode::CAST_RINT, onceS * this->vHiddenSize);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3V);
                WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3V);
            }
            DataCopy(outputVGm[sOffset * this->vHiddenSize], vCopyOutUb, onceS * this->vHiddenSize);
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2V);
        }
        PipeBarrier<PIPE_V>();
        LocalTensor<COSTYPE> vCopyOutUb = vCopyInUb.template ReinterpretCast<COSTYPE>();
        if constexpr (!IsSameType<XTYPE, int32_t>::value) {
            Cast(tmpBufFP32, vCopyOutUb, RoundMode::CAST_NONE, onceS * this->vHiddenSize);
        }

        vQueue.FreeTensor(vCopyInUb);
        PipeBarrier<PIPE_V>();

        if (onceS * this->kvHeadNum < MAX_UINT8 && repeatStrideF < MAX_UINT8 && this->hRepeatAligned == 1) {
            AscendC::SetMaskNorm();
            SetVectorMask<float>(FP32_ONE_REPEAT_NUM);
            for (uint32_t r = 0; r < hRepeatTime; r++) {
                Div<float, false>(
                    tmpBufFP32[r * FP32_ONE_REPEAT_NUM], tmpBufFP32[r * FP32_ONE_REPEAT_NUM],
                    quantScaleVUb[r * FP32_ONE_REPEAT_NUM], FP32_ONE_REPEAT_NUM, onceS,
                    {1, 1, 1, static_cast<uint8_t>(repeatStrideF), static_cast<uint8_t>(repeatStrideF), 0});
            }
            PipeBarrier<PIPE_V>();
            if (this->hasOffsetV == true) {
                for (uint32_t r = 0; r < hRepeatTime; r++) {
                    Add<float, false>(
                        tmpBufFP32[r * FP32_ONE_REPEAT_NUM], tmpBufFP32[r * FP32_ONE_REPEAT_NUM],
                        offsetVUb[r * FP32_ONE_REPEAT_NUM], FP32_ONE_REPEAT_NUM, onceS,
                        {1, 1, 1, static_cast<uint8_t>(repeatStrideF), static_cast<uint8_t>(repeatStrideF), 0});
                }
            }
        } else {
            for (uint32_t r = 0; r < onceS; r++) {
                Div(tmpBufFP32[r * this->hiddenSize * this->kvHeadNum],
                    tmpBufFP32[r * this->hiddenSize * this->kvHeadNum], quantScaleVUb,
                    this->hiddenSize * this->kvHeadNum);
            }
            PipeBarrier<PIPE_V>();
            if (this->hasOffsetV == true) {
                for (uint32_t r = 0; r < onceS; r++) {
                    Add(tmpBufFP32[r * this->hiddenSize * this->kvHeadNum],
                        tmpBufFP32[r * this->hiddenSize * this->kvHeadNum], offsetVUb,
                        this->hiddenSize * this->kvHeadNum);
                }
            }
        }

        PipeBarrier<PIPE_V>();

        LocalTensor<int16_t> vOutUbS16 = tmpBufFP32.template ReinterpretCast<int16_t>();
        Cast(vOutUbS16, tmpBufFP32, RoundMode::CAST_RINT, onceS * this->kvHeadNum * this->hiddenSize);
        PipeBarrier<PIPE_V>();
        LocalTensor<half> vOutUbF16 = tmpBufFP32.template ReinterpretCast<half>();
        Cast(vOutUbF16, vOutUbS16, RoundMode::CAST_NONE, onceS * this->kvHeadNum * this->hiddenSize);
        PipeBarrier<PIPE_V>();
        CastCache(vOutUbS8, vOutUbF16, onceS);
        PipeBarrier<PIPE_V>();
        vCacheOutQueue.EnQue(vOutUbS8);
        LocalTensor<int8_t> vOut = vCacheOutQueue.DeQue<int8_t>();

        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2ToS);

        copyOutcache(0, firstStepSeq, firstS, sIndexUb, vOut, kOut);
        sIndexUb += firstStepSeq;

        for (uint32_t seqLoopIndex = 1; seqLoopIndex < seqLoop + 1; seqLoopIndex++) {
            copyOutcache(seqLoopIndex, seqlen, 0, sIndexUb, vOut, kOut);
            sIndexUb += seqlen;
        }
        if (lastStepSeq != 0) {
            copyOutcache(seqLoop + 1, lastStepSeq, 0, sIndexUb, vOut, kOut);
        }

        SetFlag<HardEvent::S_MTE2>(eventIdSToMTE2);
        WaitFlag<HardEvent::S_MTE2>(eventIdSToMTE2);
        indiceQueue.FreeTensor(indiceUb);
        kCacheOutQueue.FreeTensor(kOut);
        vCacheOutQueue.FreeTensor(vOut);

        sCoreOffset += onceS;
        sOffset += onceS;
    }

    __aicore__ inline void dequantUb(LocalTensor<XTYPE> copyInUb, LocalTensor<BIASTYPE> curBiasUb,
                                     LocalTensor<float> curWsUb, int64_t onceS, int64_t calcSize)
    {
        int64_t offset = 0;
        PipeBarrier<PIPE_ALL>();
        if (this->hasBias == true) {
            if constexpr (IsSameType<BIASTYPE, int32_t>::value) {
                for (uint32_t r = 0; r < onceS; r++) {
                    offset = calcSize * r;
                    Add(copyInUb[offset], copyInUb[offset], curBiasUb, calcSize);
                }

                PipeBarrier<PIPE_V>();

                LocalTensor<float> copyInFloatUb = copyInUb.template ReinterpretCast<float>();
                Cast(copyInFloatUb, copyInUb, RoundMode::CAST_RINT, onceS * calcSize);
                PipeBarrier<PIPE_V>();

                for (uint32_t r = 0; r < onceS; r++) {
                    offset = calcSize * r;
                    Mul(copyInFloatUb[offset], copyInFloatUb[offset], curWsUb, calcSize);
                }
                PipeBarrier<PIPE_V>();

                if (this->hasAS == true) {
                    for (uint32_t r = 0; r < onceS; r++) {
                        offset = calcSize * r;
                        Muls(copyInFloatUb[offset], copyInFloatUb[offset], asUb.GetValue(r), calcSize);
                    }
                }
                PipeBarrier<PIPE_V>();
            } else {
                LocalTensor<float> copyInFloatUb = copyInUb.template ReinterpretCast<float>();
                Cast(copyInFloatUb, copyInUb, RoundMode::CAST_RINT, onceS * calcSize);
                PipeBarrier<PIPE_V>();

                for (uint32_t r = 0; r < onceS; r++) {
                    offset = calcSize * r;
                    Mul(copyInFloatUb[offset], copyInFloatUb[offset], curWsUb, calcSize);
                }
                PipeBarrier<PIPE_V>();

                if (this->hasAS == true) {
                    for (uint32_t r = 0; r < onceS; r++) {
                        offset = calcSize * r;
                        Muls(copyInFloatUb[offset], copyInFloatUb[offset], asUb.GetValue(r), calcSize);
                    }
                }
                PipeBarrier<PIPE_V>();
                LocalTensor<float> curBiasFloatUb = curBiasUb.template ReinterpretCast<float>();
                if (this->hasBias == true) {
                    for (uint32_t r = 0; r < onceS; r++) {
                        offset = calcSize * r;
                        Add(copyInFloatUb[offset], copyInFloatUb[offset], curBiasFloatUb, calcSize);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
        } else {
            LocalTensor<float> copyInFloatUb = copyInUb.template ReinterpretCast<float>();

            Cast(copyInFloatUb, copyInUb, RoundMode::CAST_RINT, onceS * calcSize);

            PipeBarrier<PIPE_V>();

            for (uint32_t r = 0; r < onceS; r++) {
                offset = calcSize * r;
                Mul(copyInFloatUb[offset], copyInFloatUb[offset], curWsUb, calcSize);
            }
            PipeBarrier<PIPE_V>();

            if (this->hasAS == true) {
                for (uint32_t r = 0; r < onceS; r++) {
                    offset = calcSize * r;
                    Muls(copyInFloatUb[offset], copyInFloatUb[offset], asUb.GetValue(r), calcSize);
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }

    /* global memory address */
    GlobalTensor<XTYPE> inputGm;

    GlobalTensor<COSTYPE> cosGm;
    GlobalTensor<COSTYPE> sinGm;

    GlobalTensor<int32_t> indiceGm;

    GlobalTensor<BIASTYPE> biasGM;
    GlobalTensor<float> asGM;
    GlobalTensor<float> wsGM;

    GlobalTensor<float> quantScaleKGm;
    GlobalTensor<float> quantScaleVGm;
    GlobalTensor<float> quantOffsetKGm;
    GlobalTensor<float> quantOffsetVGm;

    GlobalTensor<COSTYPE> outputGm;
    GlobalTensor<COSTYPE> outputKGm;
    GlobalTensor<COSTYPE> outputVGm;

    GlobalTensor<int8_t> kCacheGm;
    GlobalTensor<int8_t> vCacheGm;
    LocalTensor<float> quantScaleKUb;
    LocalTensor<float> quantScaleVUb;

    LocalTensor<float> offsetKUb;
    LocalTensor<float> offsetVUb;
    LocalTensor<int32_t> indiceUb;
    LocalTensor<BIASTYPE> biasUb;
    LocalTensor<BIASTYPE> qBiasUb;
    LocalTensor<BIASTYPE> kBiasUb;
    LocalTensor<BIASTYPE> vBiasUb;
    LocalTensor<float> asUb;
    LocalTensor<float> wsUb;
    LocalTensor<float> qWsUb;
    LocalTensor<float> kWsUb;
    LocalTensor<float> vWsUb;

    /* variable */
    uint64_t halfSize;
    int64_t halfSizeAlign;
    int64_t ropeHeadStride;
    int64_t qRopeHidden;
    int64_t kRopeHidden;
    bool ropePadMode;
    int64_t repeatStride;
    int64_t cacheSeqlen;
    int64_t seqlen;
    int64_t frontCoreNum;
    int64_t qHeadNum;
    int64_t kvHeadNum;
    int64_t inputHiddenSize;
    int64_t hiddenSize;
    int64_t qHiddenSize;
    int64_t kHiddenSize;
    int64_t vHiddenSize;
    int64_t realCoreNum;
    int64_t blockFactor;
    int64_t tailCoreBlockFactor;
    int64_t hasOffsetK;
    int64_t hasOffsetV;
    int64_t indiceUbNum;
    int64_t hiddenSizeFp32Align;
    int64_t hiddenSizeFp16Align;
    int64_t hiddenSizeInt8Align;
    int64_t OnceUBMaxS;
    int64_t sOffset = 0;
    int64_t bOffset;
    int64_t coreCalcSNum;
    int64_t coreCalcSLastNum;
    int64_t coreCalcSLoop;
    int64_t LastLoopS;
    int64_t sCoreOffset;
    int64_t oneRepeatNum;
    int64_t qUbOffset;
    int64_t kUbOffset;
    int64_t cosUbOffset;
    int64_t asOffset;
    int64_t biasUbOffset;
    int64_t hRepeatTime;
    int64_t hRepeatAligned;
    int64_t repeatStrideF;
    int64_t cacheRowElems;
    int64_t cacheRowAlign;
    int64_t ifKVout;
    int64_t isPA;
    int64_t hasBias;
    int64_t hasAS;
    int64_t batch;

    int64_t indicesArray[INDICES_MAX__NUM];

    event_t eventIdMTE2ToS;
    event_t eventIdSToMTE2;
    event_t eventIdVToMTE3K;
    event_t eventIdMTE3ToMTE2K;
    event_t eventIdMTE2ToMTE3V;
    event_t eventIdMTE3ToMTE2V;
    event_t eventIdVToMTE3V;
    event_t eventIdMTE3ToVV;
    /* ascendc variable */
    TPipe pipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> qQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> kQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> vQueue;

    TQue<QuePosition::VECIN, 1> sinQueue;
    TQue<QuePosition::VECIN, 1> cosQueue;
    TBuf<TPosition::VECCALC> scaleKQueue;
    TBuf<TPosition::VECCALC> scaleVQueue;
    TBuf<TPosition::VECCALC> offsetKQueue;
    TBuf<TPosition::VECCALC> offsetVQueue;
    TBuf<TPosition::VECCALC> biasQueue;
    TBuf<TPosition::VECCALC> wsQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> asQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> indiceQueue;

    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> qOutQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> kCacheOutQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> vCacheOutQueue;

    TBuf<TPosition::VECCALC> tmpBuf0;

    DataCopyExtParams dataCopyParamsIndice_;
    DataCopyPadExtParams<int32_t> padParamsIndice_{false, static_cast<int32_t>(0), 0, 0};

    DataCopyExtParams dataCopyParamsQ_;
    DataCopyPadExtParams<XTYPE> padParamsQ_;

    DataCopyExtParams dataCopyParamsK_;
    DataCopyPadExtParams<XTYPE> padParamsK_;

    DataCopyExtParams dataCopyParamsV_;
    DataCopyPadExtParams<XTYPE> padParamsV_;
};
} // namespace DequantRopeQuantKvcache
#endif // DEQUANT_ROPE_QUANT_KVCACHE_DEQUANT_ROPE_QUANT_KVCACHE_H
