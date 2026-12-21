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
 * \file kv_compress_epilog_tiling_arch35.h
 * \brief Architecture-specific tiling for KvCompressEpilog quant_mode=0/1/2/3/4/5/6/7/8 (arch35: ascend950 /
 * ascend960dt / ascend350)。本文件与 arch22 实现相互独立，仅依赖架构无关的公共头 kv_compress_epilog_tiling.h。
 */

#ifndef KV_COMPRESS_EPILOG_TILING_ARCH35_H
#define KV_COMPRESS_EPILOG_TILING_ARCH35_H

#include "../kv_compress_epilog_tiling.h"

namespace optiling {

// ---------- arch35 (quant_mode=0/1/2) Constants ----------
constexpr int64_t QUANT_MODE_GROUP_QUANT_BF16 = 0;
constexpr int64_t QUANT_MODE_GROUP_QUANT_E8M0 = 1;
// quant_mode=2: rope 段 hifloat8 静态量化(x_scale) + nope 段 per-group FLOAT4_E2M1 动态量化(bf16 scale)
constexpr int64_t QUANT_MODE_HIF8_FP4 = 2;

constexpr int64_t KV_CACHE_ROW_ALIGN = 128;
// mode2: rope hifloat8 输出字节数(64 个元素 x 1B)
constexpr int64_t ROPE_HIF8_BYTES = 64;
// mode2: nope FLOAT4_E2M1 每个 scale 以 bf16(2B) 写出
constexpr int64_t FP4_SCALE_BYTES = 2;
// mode2 三套特化 VF: 每 64-元素块在行内 scratch 中占用的 bf16 槽位数 (32B 对齐, 前 4 槽有效 = 4 个 16-lane datablock)
constexpr int64_t FP4_SCRATCH_SLOTS_PER_CHUNK = 16;
// mode2 仅支持的三种 per-group 量化粒度
constexpr int64_t FP4_GROUP_SIZE_16 = 16;
constexpr int64_t FP4_GROUP_SIZE_32 = 32;
constexpr int64_t FP4_GROUP_SIZE_64 = 64;
constexpr int64_t D_LENGTH_FULL_LOAD = 8192;

// ---------- mode 5/6 (HiF4/HiF8) 共用常量 ----------
// 尾轴模板以 64 元素（128B bf16）为矢量粒度：mode5 同时是 per-group 量化粒度（quant_group_size 须等于该值），
// mode6 为整行静态量化，64 仅作矢量对齐要求，与 quant_group_size 属性无关
constexpr int64_t HIF_GROUP_ELE_NUM = 64;
// 每 group scale 字节数（fp32 槽位）
constexpr int64_t HIF_GROUP_SCALE_BYTES = 4;
// 每 group 输入的 UB 记账（64 元素 x bf16）
constexpr int64_t HIFP_ONE_GROUP_INPUT_BYTES = 64 * 2;
// 输入/输出队列深度统一为 2（MTE2 预取下一批 / MTE3 延迟一批散写）
constexpr int64_t HIFP_QUE_DEPTH = 2;
// scale 输出槽内单行 scale 在 UB 中的 32B 对齐粒度（DataCopyPad UB 源地址约束）
constexpr int64_t HIF_SCALE_ROW_ALIGN = 32;

// ---------- mode 5 (HiF4) Constants ----------
// 每 group data 输出字节数（64 元素 x 0.5B）
constexpr int64_t HIF4_GROUP_DATA_BYTES = 32;
// kernel 批 group 数的 256 对齐粒度（alignGroupNum；256 对齐蕴含 128 对齐）
constexpr int64_t HIF4_GROUP_ALIGN = 256;
// 紧凑 scale 暂存尾部预留（RepackScale 非对齐读的越界预读，见 kernel 侧同名常量）
constexpr int64_t HIF4_SCALE_PACK_SLACK_BYTES = 512;
// 每 group 的 UB 记账
constexpr int64_t HIFP4_ONE_GROUP_OUTPUT_BYTES = 32; // fp4: 64 * 0.5B
// 中间结果缓冲：maxper8 16B + max64Raw 2B + e8 2B + EaRec 2B + e1p8 4B + e1p16 2B + tmpScale 64B
constexpr int64_t HIFP4_ONE_GROUP_CCE_MID_UB_RES_BYTES = 92;
// 与 alignGroupNum 成正比的部分（不含依赖行数的 32B 行距 scale 输出槽，其按批内行数另算）
constexpr int64_t HIFP4_ONE_GROUP_UB_BYTES = HIFP_QUE_DEPTH * HIFP_ONE_GROUP_INPUT_BYTES +
                                             HIFP_QUE_DEPTH * HIFP4_ONE_GROUP_OUTPUT_BYTES + HIF_GROUP_SCALE_BYTES +
                                             HIFP4_ONE_GROUP_CCE_MID_UB_RES_BYTES;
constexpr int64_t HIF4_RESERVED_UB_SIZE = 4096;

// ---------- mode 6 (HiF8) Constants ----------
// 单行在 UB 中的 32B 对齐粒度
constexpr int64_t HIF8_ROW_ALIGN = 32;
// HiF8 预留空间
constexpr int64_t HIF8_RESERVED_UB_SIZE = 256;

constexpr int64_t REPEAT_SIZE = 256;
constexpr int64_t TMP_BUFFER_ALIGN = 8;
// per_block量化,每128个f16需要量化出一个scale, 因此切分尾轴时，以128为factor进行切分

// ------- quant_mode 7/8 使用常量
constexpr int64_t QUANT_MODE_ROW_FP4_E8M0 = 7;
constexpr int64_t QUANT_MODE_ROW_FP8_E8M0 = 8;
constexpr int64_t ROW_FP_E8M0_D_ALIGNMENT = 64;
constexpr int64_t ROW_FP_E8M0_GROUP_SIZE_128 = 128;
constexpr int64_t ROW_FP_E8M0_SLOTS_PER_ROW = 8;
constexpr int64_t VECTOR_REG_BYTES = 256;

// ---------- arch35 Tiling Class ----------
class KvCompressEpilogTilingArch35 {
public:
    explicit KvCompressEpilogTilingArch35(gert::TilingContext* context)
        : context_(context)
    {}
    ~KvCompressEpilogTilingArch35() = default;

    ge::graphStatus RunTiling();

protected:
    // Main tiling workflow methods
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetShapeAttrsInfo();
    ge::graphStatus DoOpTiling();
    ge::graphStatus PostTiling();

    // Helper methods
    ge::graphStatus GetInputShapes();
    ge::graphStatus GetAttributes();
    ge::graphStatus GetDtypeInfo();
    ge::graphStatus GetKvCacheLayout();
    bool GetCacheViewLayout(size_t inputIdx, int64_t& blockSize, int64_t& rowStride, int64_t& blockStride);
    void CountTilingKey();

    // Validation
    ge::graphStatus ValidateShapes();
    ge::graphStatus ValidateDtypes();

    // mode 3/4 (MXFP8/MXFP4) 路径
    bool IsMxfpMode() const;
    ge::graphStatus GetMxfpCacheLayout();
    ge::graphStatus DoMxfpTiling();
    uint64_t GetMxfpTilingKey() const;

    // mode 5 (HiF4) 路径（仅 9201/9202 芯片）
    bool IsHif4Mode() const;
    bool IsHif4SupportedSoc() const;
    ge::graphStatus DoHif4Tiling();
    uint64_t GetHif4TilingKey() const;

    // mode6 (HiF8) 路径
    bool IsHif8Mode() const;
    ge::graphStatus DoHif8Tiling();
    uint64_t GetHif8TilingKey() const;

    // mode 7/8 (FP4/FP8 E8M0) 路径
    bool IsFullRowFpE8m0() const;
    ge::graphStatus ValidateRowFpE8m0Shapes();
    ge::graphStatus GetRowFpE8m0CacheLayout();
    ge::graphStatus DoFullRowFpE8m0Tiling();

    // Utilities
    uint64_t GetTilingKey() const;
    void DumpTilingInfo();

private:
    // Context
    gert::TilingContext* context_ = nullptr;
    KvCompressEpilogTilingData tilingData_;
    uint64_t tilingKey_ = 0;

    // Platform info
    uint64_t coreNum_ = 0;
    uint64_t workspaceSize_ = 0;
    uint64_t usedCoreNums_ = 0;
    uint64_t ubSize_ = 0;

    // Shape info from inputs
    int64_t bs_ = 0;                 // First dimension of x (to be partitioned)
    int64_t d_ = 0;                  // Second dimension of x
    int64_t kvCacheCol_ = 0;         // kvCache cols (bytes written per token row == headDim)
    int64_t kvCacheRowStride_ = 0;   // within-block per-token row stride (physical headDim)
    int64_t kvCacheBlockSize_ = 1;   // tokens per block (logical); 1 for the 2D layout
    int64_t kvCacheBlockStride_ = 0; // physical stride between consecutive blocks (non-contiguous blockNum)
    int64_t scaleCol_ = 0;           // scale cols

    int64_t rowOfFormerBlock_ = 0;
    int64_t rowOfTailBlock_ = 0;
    int64_t rowLoopOfFormerBlock_ = 0;
    int64_t rowLoopOfTailBlock_ = 0;
    int64_t rowFactor_ = 0;
    int64_t tailRowFactorOfFormerBlock_ = 0;
    int64_t tailRowFactorOfTailBlock_ = 0;
    // mode 5 (HiF4) 专用：group 容量公式产出
    int64_t alignGroupNum_ = 0; // 整批 group 数 = RoundUp(rowUbCap, 256)

    // mode 3～8 全行量化路径
    int64_t layout_ = 0;                 // 0=legacy(不写) 1=layout1(2D) 2=layout2(4D)
    int64_t cacheRows_ = 0;              // cache 逻辑总行数（token 槽位）
    int64_t dataCol_ = 0;                // 量化数据字节数（fp8=d / fp4=hif4=d/2）
    int64_t scaleBytes_ = 0;             // scale 总字节数（mxfp: scaleCol*2 / hif4: scaleCol*4 / hif8: 0）
    int64_t layout2TokenBundleSize_ = 0; // layout2 单 token bundle 大小 = dataCol + scaleBytes（hif8 即 d）
    int64_t layout2CacheCol_ = 0;        // layout2 cache dim3 物理列宽

    // Attributes
    int64_t quantGroupSize_ = DEFAULT_QUANT_GROUP_SIZE;
    int64_t quantMode_ = 1;
    int64_t roundScale_ = 1;
    float scalesAttr_ = 0;

    // Data types
    ge::DataType xDtype_ = ge::DT_BF16;
    ge::DataType slotMappingDtype_ = ge::DT_INT32;
    ge::DataType kvCacheDtype_ = ge::DT_FLOAT8_E5M2;
    ge::DataType cacheDtype_ = ge::DT_UINT8;
};

} // namespace optiling

#endif // KV_COMPRESS_EPILOG_TILING_ARCH35_H
