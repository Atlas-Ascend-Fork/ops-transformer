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
 * \file quant_compressor_tiling.h
 * \brief
 */

#ifndef QUANT_COMPRESSOR_TILING_H
#define QUANT_COMPRESSOR_TILING_H

#include <cstdint>
#include <string>
#include <vector>
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "../../op_kernel/arch35/quant_compressor_template_tiling_key.h"
#include "../../op_kernel/arch35/quant_compressor_tiling_data.h"
#include "platform/platform_info.h"

#ifdef ASCENDC_OP_TEST
#define CMP_EXTERN_C extern "C"
#else
#define CMP_EXTERN_C
#endif

namespace optiling {
namespace {

// INPUT
constexpr uint32_t TOKEN_X_INPUT_INDEX = 0;
constexpr uint32_t WEIGHT_KV_INPUT_INDEX = 1;
constexpr uint32_t WEIGHT_WGATE_INPUT_INDEX = 2;
constexpr uint32_t STATE_CACHE_INPUT_INDEX = 3;
constexpr uint32_t APE_INPUT_INDEX = 4;

// INPUT(OPTION)
constexpr uint32_t X_DESCALE_INPUT_INDEX = 5;
constexpr uint32_t WKV_DESCALE_INPUT_INDEX = 6;
constexpr uint32_t WGATE_DESCALE_INPUT_INDEX = 7;
constexpr uint32_t STATE_BLOCK_TABLE_INPUT_INDEX = 8;
constexpr uint32_t CU_SEQ_LEN_INPUT_INDEX = 9;
constexpr uint32_t SEQ_USED_INPUT_INDEX = 10;
constexpr uint32_t START_POS_INPUT_INDEX = 11;

// ATTR
constexpr uint32_t QUANT_MODE_ATTR_INDEX = 0;
constexpr uint32_t CMP_RATIO_ATTR_INDEX = 1;
constexpr uint32_t COFF_ATTR_INDEX = 2;
constexpr uint32_t CACHE_MODE_ATTR_INDEX = 3;
constexpr uint32_t STATE_CACHE_STRIDE_DIM0_ATTR_INDEX = 4;

// OUTPUT
constexpr uint32_t CMP_KV_OUTPUT_INDEX = 0;

constexpr uint32_t COMPRESSOR_DIM_NUM_1 = 1;
constexpr uint32_t COMPRESSOR_DIM_NUM_2 = 2;
constexpr uint32_t COMPRESSOR_DIM_NUM_3 = 3;
constexpr uint32_t COMPRESSOR_DIM_INDEX_0 = 0;
constexpr uint32_t COMPRESSOR_DIM_INDEX_1 = 1;
constexpr uint32_t COMPRESSOR_DIM_INDEX_2 = 2;
constexpr uint32_t COMPRESSOR_DIM_INDEX_3 = 3;

// CONSTRAINTS
constexpr uint32_t MAX_HIDDEN_SIZE = 10240;
constexpr uint32_t MIN_HIDDEN_SIZE = 1024;
constexpr uint32_t ALIGN_FACTOR_HIDDEN_SIZE = 512;
constexpr uint32_t MIN_BLOCK_SIZE = 1;
constexpr uint32_t MAX_BLOCK_SIZE = 1024;
constexpr uint32_t MAX_CMPRATIO_SIZE = 128;
constexpr uint32_t MIN_CMPRATIO_SIZE = 2;
constexpr uint32_t DB_WORKSPACE_RATIO = 2;
constexpr uint32_t COFF_VALUE_2 = 2;
constexpr uint32_t STATE_CACHE_NUM = 2;
constexpr uint32_t FULL_LOAD_MAX_SEQ_SIZE = 4;
constexpr uint32_t FULL_LOAD_MAX_TOKEN_SIZE = 256;

constexpr uint32_t BATCH_MODE_SCHEDULE = 1;

// 参数名（与 def 注册名一致）：cu_seqlens 的首维恒等于 batchSize + 1
constexpr char X_NAME[] = "x";
constexpr char WKV_NAME[] = "wkv";
constexpr char WGATE_NAME[] = "wgate";
constexpr char STATE_CACHE_NAME[] = "state_cache";
constexpr char APE_NAME[] = "ape";
constexpr char X_DESCALE_NAME[] = "x_descale";
constexpr char WKV_DESCALE_NAME[] = "wkv_descale";
constexpr char WGATE_DESCALE_NAME[] = "wgate_descale";
constexpr char STATE_BLOCK_TABLE_NAME[] = "state_block_table";
constexpr char CU_SEQLENS_NAME[] = "cu_seqlens";
constexpr char SEQUSED_NAME[] = "seqused";
constexpr char START_POS_NAME[] = "start_pos";
constexpr char CMP_RATIO_NAME[] = "cmp_ratio";
constexpr char COFF_NAME[] = "coff";
constexpr char CACHE_MODE_NAME[] = "cache_mode";
constexpr char STATE_CACHE_STRIDE_DIM0_NAME[] = "state_cache_stride_dim0";
constexpr char QUANT_MODE_NAME[] = "quant_mode";
constexpr char CMP_KV_NAME[] = "cmp_kv";

enum class CACHE_MODE : uint8_t {
    LINEAR_BUFFER = 1,
    RING_BUFFER = 2
};

enum class QUANT_MODE : uint8_t {
    A8W8_A_HIFP8_PER_TENSOR_W_HIFP8_PER_CHANNEL = 1
};

struct QuantCompressorCompileInfo {
    int64_t coreNum;
};

struct RequiredParaInfo {
    const gert::CompileTimeTensorDesc* desc;
    const gert::StorageShape* shape;
};

struct OptionalParaInfo {
    const gert::CompileTimeTensorDesc* desc;
    const gert::StorageShape* shape;
    const gert::Tensor* tensor;
};

enum class LayoutType {
    LAYOUT_BSH,
    LAYOUT_TH
};

enum class TemplateId : uint8_t {
    EMPTY_X = 0,
    NORMAL = 1,
    FULL_LOAD = 2
};

// 跨参数 shape 一致性校验的一条期望：某参数的某一维应等于某个值
struct DimExpectation {
    const char* name;
    const gert::StorageShape* shape;
    uint32_t dimIdx;
    uint64_t value;
    const char* expectName;
};

struct QuantCompressorContext {
    const char* opName = nullptr;
    const char* opType = nullptr;
    fe::PlatFormInfos* platformInfo = nullptr;
    int batchConsistency = 0;

    RequiredParaInfo x;
    RequiredParaInfo wkv;
    RequiredParaInfo wgate;
    RequiredParaInfo stateCache;
    RequiredParaInfo ape;
    OptionalParaInfo xDescale;
    OptionalParaInfo wkvDescale;
    OptionalParaInfo wgateDescale;
    OptionalParaInfo stateBlockTable;
    OptionalParaInfo cuSeqlens;
    OptionalParaInfo seqUsed;
    OptionalParaInfo startPos;
    RequiredParaInfo cmpKv;

    // 属性值：ConvertContext 里一次性读取（判空 + 取值），后续范围校验与使用只读这里
    int64_t quantMode = 0;
    int64_t coff = 1;
    int64_t cmpRatio = 0;
    int64_t cacheMode = 0;
    int64_t stateCacheStrideDim0 = 0;
    TemplateId templateId = TemplateId::NORMAL;

    ge::DataType dtype = ge::DT_BF16;
    LayoutType layout = LayoutType::LAYOUT_BSH;

    size_t* workSpaces = nullptr;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
};

class QuantCompressorTiling {
public:
    explicit QuantCompressorTiling(QuantCompressorContext* context)
        : context_(context)
    {}
    ~QuantCompressorTiling() = default;

    static ge::graphStatus ConvertContext(gert::TilingContext& context, QuantCompressorContext& quantCompressorContext);
    ge::graphStatus SetAttrInfo();
    ge::graphStatus RunBigKernelTiling(QuantCompressorTilingData* tilingData);

private:
    static ge::graphStatus ConvertRequiredParams(gert::TilingContext& context,
                                                 QuantCompressorContext& quantCompressorContext);

    static void ConvertOptionalParams(gert::TilingContext& context, QuantCompressorContext& quantCompressorContext);
    ge::graphStatus GetNpuInfo();
    ge::graphStatus SetBaseInfo() const;
    ge::graphStatus SetPageAttentionInfo() const;
    ge::graphStatus SetWorkSpaceInfo() const;
    ge::graphStatus SetTemplateId() const;
    ge::graphStatus SetInnerSplitInfo() const;
    ge::graphStatus SetFullLoadSplitInfo() const;
    ge::graphStatus SetNormalSplitInfo() const;
    ge::graphStatus CalcWorkSpace();
    ge::graphStatus GenTilingKey() const;
    // ================================通用检查辅助函数==================================
    ge::graphStatus CheckDimNumInLayoutSupport(const std::string& layout, const gert::StorageShape* shape,
                                               const std::string& name) const;
    ge::graphStatus CheckDtypeSupport(const gert::CompileTimeTensorDesc* desc, const std::string& name) const;
    void LogErrorDtypeSupport(const std::vector<ge::DataType>& expectDtypeList, const ge::DataType& actualDtype,
                              const std::string& name) const;
    ge::graphStatus CheckDimNumSupport(const gert::StorageShape* shape, const std::string& name) const;
    // ================================Check functions==================================
    // 总入口
    ge::graphStatus CheckSinglePara() const;

    // 必选输入检查
    ge::graphStatus CheckSingleParaX() const;
    ge::graphStatus CheckSingleParaWkv() const;
    ge::graphStatus CheckSingleParaWgate() const;
    ge::graphStatus CheckSingleParaStateCache() const;
    ge::graphStatus CheckSingleParaApe() const;
    ge::graphStatus CheckSingleParaCmpKv() const;

    // 可选输入检查
    ge::graphStatus CheckSingleParaXDescale() const;
    ge::graphStatus CheckSingleParaWkvDescale() const;
    ge::graphStatus CheckSingleParaWgateDescale() const;
    ge::graphStatus CheckSingleParaStateBlockTable() const;
    ge::graphStatus CheckSingleParaCuSeqlens() const;
    ge::graphStatus CheckSingleParaSeqused() const;
    ge::graphStatus CheckSingleParaStartPos() const;

    // 属性检查：非空 + 取值范围，统一在 CheckAttrs 完成
    ge::graphStatus CheckAttrs() const;

    // 综合检查
    ge::graphStatus CheckRequiredParaExistence() const;
    ge::graphStatus CheckRequiredInOutExistence() const;
    std::vector<DimExpectation> GetInputDimExpectations() const;
    void SetBshOutputDimExpectations(std::vector<DimExpectation>& expectList) const;
    void SetThOutputDimExpectations(std::vector<DimExpectation>& expectList) const;
    ge::graphStatus CheckShapeConsistency() const;

    ge::graphStatus CheckMultiParaConsistency() const;
    ge::graphStatus CheckDimNumConsistency() const;
    ge::graphStatus CheckEmptyTensor() const;
    ge::graphStatus CheckBlockDimConstrain() const;

    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    size_t libapiSize_ = 0;
    size_t workspaceSize_ = 0;
    // 属性值：SetAttrInfo() 做一次窄化赋值，后续一律使用这些成员
    uint8_t coff_ = 1;
    int32_t cmpRatio_ = 0;
    int32_t cacheMode_ = 0;
    uint64_t stateCacheStrideDim0_ = 0;
    int32_t quantMode_ = 0;

    QuantCompressorContext* context_ = nullptr;
    QuantCompressorBaseParams* baseParams_ = nullptr;
    QuantCompressorPageAttentionParams* pageAttentionParams_ = nullptr;
    QuantCompressorInnerSplitParams* innerSplitParams_ = nullptr;
    QuantCompressorWorkspaceParams* workspaceParams_ = nullptr;
};

} // namespace

CMP_EXTERN_C ge::graphStatus TilingQuantCompressorArch35(gert::TilingContext* context);
} // namespace optiling

#endif
