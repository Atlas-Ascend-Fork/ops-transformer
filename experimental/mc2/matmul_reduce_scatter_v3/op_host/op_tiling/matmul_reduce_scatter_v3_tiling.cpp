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
 * \file matmul_reduce_scatter_v3_tiling.cpp
 * \brief host侧tiling实现
 */

#include <cstring>
#include <register/op_def_registry.h>
#include "util/math_util.h"
#include "apace/tiling/matmul_tiling/quant_matmul_tiling_data.h"
#include "../../op_kernel/matmul_reduce_scatter_v3_tiling_key.h"
#include "apace/tiling/matmul_tiling/quant_matmul_tiling.h"

#include "mc2_log.h"
#include "mc2_log_compat.h"
using namespace AscendC;
using namespace ge;
namespace MC2Tiling {
constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16U * 1024 * 1024;
constexpr uint64_t CUBE_BLOCK_NUM = 16;
constexpr uint64_t MAX_BASIC_BLOCK_SIZE = 256;
constexpr uint64_t BASE_M_MIN = 64;
constexpr uint64_t MAX_DB_L0C_BASE_M = 128; // baseN=256 时保 dbL0c=2 的 baseM 上限
constexpr uint64_t UB_TOTAL_BYTES = 248UL * 1024UL;
// ReduceAdd 阶段 UB 每元素字节数：sum fp32(4B) + scratch fp32(4B) + 输出 bf16(2B) = 10B，
// rankSize<=4 时每个来源再占 1 份输入 bf16(2B)；rankSize>4 走双缓冲固定 2 份输入（4B）。
constexpr uint64_t UB_COST_BASE = 10UL;
constexpr uint64_t UB_COST_PER_RANK = 2UL;
constexpr uint64_t UB_COST_DOUBLE_BUFFER = 14UL;
constexpr uint32_t UB_FULL_PREFETCH_RANK_MAX = 4U;

constexpr size_t X1_INDEX = 1;
constexpr size_t X2_INDEX = 2;
constexpr size_t BIAS_INDEX = 3;
constexpr size_t X1_SCALE_INDEX = 4;
constexpr size_t X2_SCALE_INDEX = 5;
constexpr size_t OUTPUT_INDEX = 0;
constexpr uint64_t MX_SCALE_GROUP = 64UL;  // MX 分组宽度（与 device 侧 MXFP_DIVISOR 一致）
constexpr uint64_t MX_SCALE_SUB_DIM = 2UL; // scale 末维：64 组内两个 32 子组

constexpr size_t REDUCE_OP_INDEX = 1;
constexpr size_t HCCL_BUFFER_SIZE_INDEX = 2;
constexpr size_t IS_TRANS_A_INDEX = 3;
constexpr size_t IS_TRANS_B_INDEX = 4;
constexpr size_t RANK_SIZE_INDEX = 5;
constexpr size_t GROUP_SIZE_INDEX = 6;
constexpr size_t Y_DTYPE_INDEX = 7;
constexpr size_t COMM_MODE_INDEX = 8;
constexpr size_t DIM_ZERO = 0;
constexpr size_t DIM_ONE = 1;
constexpr size_t DIM_TWO = 2;
constexpr size_t DIM_THREE = 3;
constexpr size_t DIM_FOUR = 4;
constexpr uint64_t NZ_FRACTAL_ROW = 16UL;
constexpr uint64_t NZ_FRACTAL_COL = 32UL;

// shape 范围：M [1, 8192]，K/N [256, 10240]；M 整除 rank_size 后即 per-rank m >= 1
constexpr int64_t K_MIN_VAL = 256;
constexpr int64_t K_MAX_VAL = 10240;
constexpr int64_t M_MIN_VAL = 1;
constexpr int64_t M_MAX_VAL = 8192;
constexpr int64_t N_MIN_VAL = 256;
constexpr int64_t N_MAX_VAL = 10240;

constexpr uint32_t BATCH_MODE_SCHEDULE = 1; // batch mode：所有核同时启动
constexpr uint32_t AIV_NUM_PER_AIC = 2U;    // kernel 声明 MIX_AIC_1_2，要求 AIV:AIC = 2:1（1:2）
constexpr uint64_t C_TYPE_BYTES = 2UL;      // CType（bf16/fp16）元素字节宽
constexpr uint64_t UB_ALIGN_UNIT = 32UL;    // UB/DMA 搬运 32 字节对齐单位
constexpr uint64_t M_SPLIT_HALVES = 2UL;    // M 对半切分（L0C2UB DUAL_DST 双半区 / baseM 回退取半）

// x1/x2 均只支持 e4m3
static bool IsSupportedX1Dtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN;
}

/**
 * @brief 校验 x1/x2/scale/y 的 dtype 与 format：
 *        x1 为 e4m3 + ND，x2 为 e4m3 + NZ，scale 为 e8m0 + 稠密 ND，y 为 bf16/fp16
 */
static ge::graphStatus CheckDtypeAndFormat(gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto x1Desc = context->GetInputDesc(X1_INDEX);
    auto x2Desc = context->GetInputDesc(X2_INDEX);
    OP_TILING_CHECK(x1Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x1"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2Desc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x2"), return ge::GRAPH_FAILED);
    ge::DataType x1Dtype = x1Desc->GetDataType();
    ge::DataType x2Dtype = x2Desc->GetDataType();
    OP_TILING_CHECK(!IsSupportedX1Dtype(x1Dtype),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "x1", std::to_string(static_cast<int>(x1Dtype)),
                                                          "expect FP8_E4M3FN only (fp4 and e5m2 x1 are not supported)"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2Dtype != ge::DT_FLOAT8_E4M3FN,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "x2", std::to_string(static_cast<int>(x2Dtype)),
                                                          "expect FP8_E4M3FN only (fp4 and e5m2 x2 are not supported)"),
                    return ge::GRAPH_FAILED);

    ge::Format x1Format = static_cast<ge::Format>(ge::GetPrimaryFormat(x1Desc->GetStorageFormat()));
    ge::Format x2Format = static_cast<ge::Format>(ge::GetPrimaryFormat(x2Desc->GetStorageFormat()));
    OP_TILING_CHECK(x1Format != ge::FORMAT_ND,
                    OP_LOGE_FOR_INVALID_FORMAT(nodeName, "x1", std::to_string(static_cast<int>(x1Format)), "ND"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2Format != ge::FORMAT_FRACTAL_NZ,
                    OP_LOGE_FOR_INVALID_FORMAT(nodeName, "x2", std::to_string(static_cast<int>(x2Format)),
                                               "FRACTAL_NZ (ND x2 is not supported)"),
                    return ge::GRAPH_FAILED);

    auto x1ScaleDesc = context->GetInputDesc(X1_SCALE_INDEX);
    auto x2ScaleDesc = context->GetInputDesc(X2_SCALE_INDEX);
    OP_TILING_CHECK(x1ScaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x1_scale"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2ScaleDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x2_scale"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        x1ScaleDesc->GetDataType() != ge::DT_FLOAT8_E8M0 || x2ScaleDesc->GetDataType() != ge::DT_FLOAT8_E8M0,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(nodeName, "x1_scale, x2_scale",
                                               (std::to_string(static_cast<int>(x1ScaleDesc->GetDataType())) + ", " +
                                                std::to_string(static_cast<int>(x2ScaleDesc->GetDataType())))
                                                   .c_str(),
                                               "scale dtype must be FP8_E8M0"),
        return ge::GRAPH_FAILED);
    // scale 只接受稠密格式（ND/NCL，torch_npu 的 3D 稠密张量会标成 NCL）
    OP_TILING_CHECK(
        static_cast<ge::Format>(ge::GetPrimaryFormat(x1ScaleDesc->GetStorageFormat())) != ge::FORMAT_ND &&
            static_cast<ge::Format>(ge::GetPrimaryFormat(x1ScaleDesc->GetStorageFormat())) != ge::FORMAT_NCL,
        OP_LOGE_FOR_INVALID_FORMAT(
            nodeName, "x1_scale",
            std::to_string(static_cast<int>(ge::GetPrimaryFormat(x1ScaleDesc->GetStorageFormat()))),
            "ND (dense layout)"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<ge::Format>(ge::GetPrimaryFormat(x2ScaleDesc->GetStorageFormat())) != ge::FORMAT_ND &&
            static_cast<ge::Format>(ge::GetPrimaryFormat(x2ScaleDesc->GetStorageFormat())) != ge::FORMAT_NCL,
        OP_LOGE_FOR_INVALID_FORMAT(
            nodeName, "x2_scale",
            std::to_string(static_cast<int>(ge::GetPrimaryFormat(x2ScaleDesc->GetStorageFormat()))),
            "ND (dense layout)"),
        return ge::GRAPH_FAILED);

    auto yDesc = context->GetOutputDesc(OUTPUT_INDEX);
    OP_TILING_CHECK(yDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "y"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(yDesc->GetDataType() != ge::DT_BF16 && yDesc->GetDataType() != ge::DT_FLOAT16,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        nodeName, "y", std::to_string(static_cast<int>(yDesc->GetDataType())), "expect BF16 or FP16"),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 设置tilingKey, TPL 模板实参方式生成
 *        TRANSB 由 attr is_trans_b 决定（对应 def 的 Attr(4)），而非 x2 format：
 *        is_trans_b=true  → x2 为转置右矩阵 [N,K]（ND/DN） → LayoutB=DNExt，key=GET_TPL_TILING_KEY(false)
 *        is_trans_b=false → x2 为 [K,N]（NZ）             → LayoutB=NZ，    key=GET_TPL_TILING_KEY(true)
 * @param context: 框架根据input，output，attrs等信息生成tiling需要的context
 * @param transposeX2: attr is_trans_b（B 是否转置）
 */
// hccl_buffer_size attr 校验：> 0（通信 buffer 容量）
static ge::graphStatus CheckHcclBufferSizeAttr(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto hcclBufferSizePtr = context->GetAttrs()->GetAttrPointer<int64_t>(HCCL_BUFFER_SIZE_INDEX);
    OP_TILING_CHECK(hcclBufferSizePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "hccl_buffer_size"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        *hcclBufferSizePtr <= 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "hccl_buffer_size", std::to_string(*hcclBufferSizePtr), "positive integer"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// group_size 校验（三种合法输入）：
//   ① 空/0（全自动）；② 显式 [1,1,32]（位打包 M<<32|N<<16|K 透传）；③ 字段级混合
//   （0 的维度自动从 scale shape 反推，非 0 的维度透传）。
//   无论哪种输入，最终生效分组必须收敛到 [1,1,32]（本算子仅支持 MX 量化）。
//   注意 K 维自动推导用整除语义（K % (kd*2) == 0，隐含 K 为 64 整倍数）；
//   K 非整倍数的场景（如 K=4095 的 K 尾）须显式传 [1,1,32] 跳过推导。
static ge::graphStatus CheckGroupSizeAttr(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto groupSizePtr = context->GetAttrs()->GetAttrPointer<int64_t>(GROUP_SIZE_INDEX);
    OP_TILING_CHECK(groupSizePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "group_size"),
                    return ge::GRAPH_FAILED);
    constexpr uint64_t GROUP_MNK_BITS = 0xFFFFUL;
    constexpr uint64_t GROUP_N_OFFSET = 16UL;
    constexpr uint64_t GROUP_M_OFFSET = 32UL;
    constexpr uint64_t MX_GROUP_M = 1UL;
    constexpr uint64_t MX_GROUP_N = 1UL;
    constexpr uint64_t MX_GROUP_K = 32UL;
    const uint64_t gs = static_cast<uint64_t>(*groupSizePtr);
    uint64_t gsK = gs & GROUP_MNK_BITS;
    uint64_t gsN = (gs >> GROUP_N_OFFSET) & GROUP_MNK_BITS;
    uint64_t gsM = (gs >> GROUP_M_OFFSET) & GROUP_MNK_BITS;

    // 自动推导：值为 0 的维度从 scale shape 反推
    if (gsM == 0 || gsN == 0 || gsK == 0) {
        const gert::StorageShape* x1Shape = context->GetInputShape(X1_INDEX);
        const gert::StorageShape* outputShape = context->GetOutputShape(OUTPUT_INDEX);
        const gert::StorageShape* x1ScaleShape = context->GetOptionalInputShape(X1_SCALE_INDEX);
        const gert::StorageShape* x2ScaleShape = context->GetOptionalInputShape(X2_SCALE_INDEX);
        OP_TILING_CHECK(
            x1Shape == nullptr || outputShape == nullptr || x1ScaleShape == nullptr || x2ScaleShape == nullptr,
            OP_LOGE_WITH_INVALID_INPUT(nodeName, "x1_scale/x2_scale (required for group_size auto-infer)"),
            return ge::GRAPH_FAILED);
        const uint64_t mValue = x1Shape->GetStorageShape().GetDim(DIM_ZERO);
        const uint64_t kValue = x1Shape->GetStorageShape().GetDim(DIM_ONE);
        const uint64_t nValue = outputShape->GetStorageShape().GetDim(DIM_ONE); // y = [M/rankSize, N]
        if (gsM == 0) {
            const uint64_t scaleM = static_cast<uint64_t>(x1ScaleShape->GetStorageShape().GetDim(DIM_ZERO));
            OP_TILING_CHECK(scaleM == 0, OP_LOGE_FOR_INVALID_VALUE(nodeName, "x1_scale M", "0", "non-zero"),
                            return ge::GRAPH_FAILED);
            OP_TILING_CHECK(mValue % scaleM != 0,
                            OP_LOGE_FOR_INVALID_VALUE(nodeName, "x1 M / x1_scale M",
                                                      (std::to_string(mValue) + " / " + std::to_string(scaleM)).c_str(),
                                                      "divisible"),
                            return ge::GRAPH_FAILED);
            gsM = mValue / scaleM;
        }
        if (gsN == 0) {
            // x2_scale：转置 [N, kd, 2]、非转置 [kd, N, 2]（与 CheckScaleShape 同构）
            const bool transX2 = *context->GetAttrs()->GetAttrPointer<bool>(IS_TRANS_B_INDEX);
            const uint64_t scaleN = static_cast<uint64_t>(transX2 ? x2ScaleShape->GetStorageShape().GetDim(DIM_ZERO) :
                                                                    x2ScaleShape->GetStorageShape().GetDim(DIM_ONE));
            OP_TILING_CHECK(scaleN == 0, OP_LOGE_FOR_INVALID_VALUE(nodeName, "x2_scale N", "0", "non-zero"),
                            return ge::GRAPH_FAILED);
            OP_TILING_CHECK(nValue % scaleN != 0,
                            OP_LOGE_FOR_INVALID_VALUE(nodeName, "y N / x2_scale N",
                                                      (std::to_string(nValue) + " / " + std::to_string(scaleN)).c_str(),
                                                      "divisible"),
                            return ge::GRAPH_FAILED);
            gsN = nValue / scaleN;
        }
        if (gsK == 0) {
            // mxfp scale shape [M, CeilDiv(K,64), 2]：K 组数 = K / (kd × 2)
            const uint64_t scaleKValue =
                static_cast<uint64_t>(x1ScaleShape->GetStorageShape().GetDim(DIM_ONE)) * MX_SCALE_SUB_DIM;
            OP_TILING_CHECK(scaleKValue == 0, OP_LOGE_FOR_INVALID_VALUE(nodeName, "x1_scale K dim", "0", "non-zero"),
                            return ge::GRAPH_FAILED);
            OP_TILING_CHECK(kValue % scaleKValue != 0,
                            OP_LOGE_FOR_INVALID_VALUE(
                                nodeName, "x1 K / x1_scale K",
                                (std::to_string(kValue) + " / " + std::to_string(scaleKValue)).c_str(), "divisible"),
                            return ge::GRAPH_FAILED);
            gsK = kValue / scaleKValue;
        }
        OP_LOGI(nodeName, "group_size: attr=[%lu,%lu,%lu], inferred [M=%lu N=%lu K=%lu]",
                (gs >> GROUP_M_OFFSET) & GROUP_MNK_BITS, (gs >> GROUP_N_OFFSET) & GROUP_MNK_BITS, gs & GROUP_MNK_BITS,
                gsM, gsN, gsK);
    }
    OP_TILING_CHECK(gsM != MX_GROUP_M || gsN != MX_GROUP_N || gsK != MX_GROUP_K,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "group_size",
                                              (std::string("[") + std::to_string(gsM) + "," + std::to_string(gsN) +
                                               "," + std::to_string(gsK) + "]")
                                                  .c_str(),
                                              "[1,1,32]"),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckCommModeAttr(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto commModePtr = context->GetAttrs()->GetAttrPointer<char>(COMM_MODE_INDEX);
    OP_TILING_CHECK(commModePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "comm_mode"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(std::string(commModePtr) != "aiv",
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "comm_mode", commModePtr, "aiv"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 平台核数比约束：kernel 入口声明 KERNEL_TYPE_MIX_AIC_1_2，要求 AIV:AIC 核数比为 2:1（1:2）
static ge::graphStatus CheckCoreRatio(gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfoPtr == nullptr, OP_LOGE(nodeName, "failed to get platform info for core ratio check."),
                    return ge::GRAPH_FAILED);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfoPtr);
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_TILING_CHECK(
        aicNum == 0 || aivNum != aicNum * AIV_NUM_PER_AIC,
        OP_LOGE(nodeName, "AIC/AIV core ratio must be 1:2 (aivNum == 2 * aicNum), but got aicNum=%u, aivNum=%u.",
                aicNum, aivNum),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// TeamBarrier 跨卡软同步要求至少 rankSize 个 AIV 核参与
static ge::graphStatus CheckAivNumForRankSize(gert::TilingContext* context, uint32_t rankSize)
{
    const char* nodeName = context->GetNodeName();
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_TILING_CHECK(platformInfoPtr == nullptr, OP_LOGE(nodeName, "failed to get platform info for rank_size check."),
                    return ge::GRAPH_FAILED);
    const uint32_t aivNum = platform_ascendc::PlatformAscendC(platformInfoPtr).GetCoreNumAiv();
    OP_TILING_CHECK(
        aivNum < rankSize,
        OP_LOGE(nodeName, "AIV core count must be >= rank_size for TeamBarrier, but got aivNum=%u, rankSize=%u.",
                aivNum, rankSize),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 固定语义 attr 的契约校验：reduce_op 仅支持 "sum"（ReduceScatter 求和归约）；
// is_trans_a 仅支持 false（A 恒为 [M,K] 非转置）；y_dtype（可选）须与 y 输出
// desc 的实际 dtype 一致——dtype 路由以 y 输出为准，attr 仅作显式声明。
static ge::graphStatus CheckAlignedAttrs(const gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    const char* reduceOp = attrs->GetAttrPointer<char>(REDUCE_OP_INDEX);
    OP_TILING_CHECK(reduceOp == nullptr || std::strcmp(reduceOp, "sum") != 0,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "reduce_op", reduceOp == nullptr ? "null" : reduceOp, "sum"),
                    return ge::GRAPH_FAILED);
    const bool* isTransA = attrs->GetAttrPointer<bool>(IS_TRANS_A_INDEX);
    OP_TILING_CHECK(isTransA != nullptr && *isTransA,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "is_trans_a", "true", "false"), return ge::GRAPH_FAILED);
    const int64_t* yDtype = attrs->GetAttrPointer<int64_t>(Y_DTYPE_INDEX);
    if (yDtype != nullptr) {
        const ge::DataType declared = static_cast<ge::DataType>(*yDtype);
        auto yDesc = context->GetOutputDesc(OUTPUT_INDEX);
        OP_TILING_CHECK(yDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "y"), return ge::GRAPH_FAILED);
        OP_TILING_CHECK(declared != yDesc->GetDataType(),
                        OP_LOGE_FOR_INVALID_VALUE(nodeName, "y_dtype", std::to_string(*yDtype).c_str(),
                                                  std::to_string(static_cast<int>(yDesc->GetDataType())).c_str()),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static void SetTilingKey(gert::TilingContext* context, const bool transposeX2)
{
    context->SetTilingKey(GET_TPL_TILING_KEY(transposeX2));
}

static ge::graphStatus SetWorkSpace(gert::TilingContext* context)
{
    const char* nodeName = context->GetNodeName();

    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "workspace"), return ge::GRAPH_FAILED);

    workSpaces[0] = SYSTEM_NEED_WORKSPACE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseMNK(gert::TilingContext* context, const bool transposeX2, uint64_t& M, uint64_t& K,
                                uint64_t& N)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* x1Shape = context->GetInputShape(X1_INDEX);
    const gert::StorageShape* x2Shape = context->GetInputShape(X2_INDEX);
    const gert::StorageShape* outputShape = context->GetOutputShape(OUTPUT_INDEX);

    OP_TILING_CHECK(x1Shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x1"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2Shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x2"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(outputShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "y"), return ge::GRAPH_FAILED);

    M = x1Shape->GetStorageShape().GetDim(DIM_ZERO);
    K = x1Shape->GetStorageShape().GetDim(DIM_ONE);
    N = 0;

    ge::Format x2Format =
        static_cast<ge::Format>(ge::GetPrimaryFormat(context->GetInputDesc(X2_INDEX)->GetStorageFormat()));
    if (x2Format == ge::FORMAT_ND) {
        if (transposeX2) {
            // DN：x2 为 [N,K] 物理存储（[K,N] 的 .t() 视图），N = storage dim(0)
            N = x2Shape->GetStorageShape().GetDim(DIM_ZERO);
        } else {
            // ND：x2 为 [K,N] 连续，N = dim(1)
            N = x2Shape->GetStorageShape().GetDim(DIM_ONE);
        }
        uint64_t kX2 =
            (transposeX2 ? x2Shape->GetStorageShape().GetDim(DIM_ONE) : x2Shape->GetStorageShape().GetDim(DIM_ZERO));
        OP_TILING_CHECK(
            kX2 != K,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                nodeName, "x1, x2", (std::to_string(K) + ", " + std::to_string(kX2)).c_str(), "x1.K must equal x2.K"),
            return ge::GRAPH_FAILED);
    } else if (x2Format == ge::FORMAT_FRACTAL_NZ) {
        // NZ/ZN：N 从 output shape 取（与转置无关）
        N = static_cast<uint64_t>(outputShape->GetStorageShape().GetDim(DIM_ONE));
        // 4D FRACTAL_NZ storage 的 N 轴（16/32 行分形块数）必须与 y.N 一致；
        // 转置 [ceil(K/32), ceil(N/16), 16, 32] 取 dim1，非转置 [ceil(N/32), ceil(K/16), 16, 32] 取 dim0。
        if (x2Shape->GetStorageShape().GetDimNum() == DIM_FOUR) {
            const uint64_t nzNBlocks = static_cast<uint64_t>(transposeX2 ? x2Shape->GetStorageShape().GetDim(DIM_ONE) :
                                                                           x2Shape->GetStorageShape().GetDim(DIM_ZERO));
            const uint64_t expectedNBlocks =
                transposeX2 ? (N + NZ_FRACTAL_ROW - 1UL) / NZ_FRACTAL_ROW : (N + NZ_FRACTAL_COL - 1UL) / NZ_FRACTAL_COL;
            OP_TILING_CHECK(
                nzNBlocks != expectedNBlocks,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    nodeName, "x2, y", (std::to_string(nzNBlocks) + ", " + std::to_string(expectedNBlocks)).c_str(),
                    "x2 FRACTAL_NZ N-axis blocks must match y.N"),
                return ge::GRAPH_FAILED);
        }
    } else {
        OP_LOGE_FOR_INVALID_FORMAT(nodeName, "x2", std::to_string(static_cast<int>(x2Format)), "ND or FRACTAL_NZ");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckScaleShape(gert::TilingContext* context, const uint64_t M, const uint64_t N,
                                       const uint64_t K, const bool transposeX2)
{
    const char* nodeName = context->GetNodeName();
    const gert::StorageShape* x1ScaleShape = context->GetOptionalInputShape(X1_SCALE_INDEX);
    const gert::StorageShape* x2ScaleShape = context->GetOptionalInputShape(X2_SCALE_INDEX);
    OP_TILING_CHECK(x1ScaleShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x1_scale (required for MX)"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2ScaleShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "x2_scale (required for MX)"),
                    return ge::GRAPH_FAILED);
    // kd 从 x1_scale 形状取（逻辑 K 粒度 ceil(K/64)，fp4 打包无关，与 aclnn 推断一致）
    OP_TILING_CHECK(x1ScaleShape->GetStorageShape().GetDimNum() != DIM_THREE,
                    OP_LOGE_FOR_INVALID_SHAPE(nodeName, "x1_scale", "mismatch", "must be 3D [M, kd, 2]"),
                    return ge::GRAPH_FAILED);
    const uint64_t kd = static_cast<uint64_t>(x1ScaleShape->GetStorageShape().GetDim(DIM_ONE));
    const uint64_t kdExpected = (K + MX_SCALE_GROUP - 1UL) / MX_SCALE_GROUP;
    OP_TILING_CHECK(kd != kdExpected,
                    OP_LOGE_FOR_INVALID_SHAPE(nodeName, "x1_scale", "mismatch",
                                              ("kd must be Ceil(K/64) = " + std::to_string(kdExpected)).c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x1ScaleShape->GetStorageShape().GetDim(DIM_ZERO) != M ||
                        x1ScaleShape->GetStorageShape().GetDim(DIM_TWO) != MX_SCALE_SUB_DIM,
                    OP_LOGE_FOR_INVALID_SHAPE(nodeName, "x1_scale", "mismatch",
                                              ("[" + std::to_string(M) + "," + std::to_string(kd) + ",2]").c_str()),
                    return ge::GRAPH_FAILED);
    if (transposeX2) {
        // 转置（DN/ZN）：scale 语义 [N, kd, 2]
        OP_TILING_CHECK(x2ScaleShape->GetStorageShape().GetDimNum() != DIM_THREE ||
                            x2ScaleShape->GetStorageShape().GetDim(DIM_ZERO) != N ||
                            x2ScaleShape->GetStorageShape().GetDim(DIM_ONE) != kd ||
                            x2ScaleShape->GetStorageShape().GetDim(DIM_TWO) != MX_SCALE_SUB_DIM,
                        OP_LOGE_FOR_INVALID_SHAPE(nodeName, "x2_scale", "mismatch (transposed)",
                                                  ("[" + std::to_string(N) + "," + std::to_string(kd) + ",2]").c_str()),
                        return ge::GRAPH_FAILED);
    } else {
        // 非转置（ND/NZ）：scale 语义 [kd, N, 2]
        OP_TILING_CHECK(x2ScaleShape->GetStorageShape().GetDimNum() != DIM_THREE ||
                            x2ScaleShape->GetStorageShape().GetDim(DIM_ZERO) != kd ||
                            x2ScaleShape->GetStorageShape().GetDim(DIM_ONE) != N ||
                            x2ScaleShape->GetStorageShape().GetDim(DIM_TWO) != MX_SCALE_SUB_DIM,
                        OP_LOGE_FOR_INVALID_SHAPE(nodeName, "x2_scale", "mismatch (non-transposed)",
                                                  ("[" + std::to_string(kd) + "," + std::to_string(N) + ",2]").c_str()),
                        return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

static uint64_t RowsBaseM(const uint64_t M, const uint64_t rows)
{
    const uint64_t perRow = (M + rows - 1) / rows;
    return std::max<uint64_t>((perRow + CUBE_BLOCK_NUM - 1) / CUBE_BLOCK_NUM * CUBE_BLOCK_NUM, CUBE_BLOCK_NUM);
}

static uint64_t FitRowsBaseM(const uint64_t M, const uint64_t nBlockCnt, const uint32_t aicNum, const uint64_t rows)
{
    uint64_t baseM = RowsBaseM(M, rows);
    baseM = std::max<uint64_t>(baseM, BASE_M_MIN);
    baseM = std::min<uint64_t>(baseM, MAX_DB_L0C_BASE_M);
    while (baseM > BASE_M_MIN && ((M + baseM - 1) / baseM) * nBlockCnt < aicNum) {
        baseM -= CUBE_BLOCK_NUM;
    }
    return baseM;
}

// maxBaseM 决策（ubmem 融合路径的通信-计算掩盖导向）
//   通信量 ∝ M×N（与 K 无关），matmul 计算量 ∝ M×N×K，故通信/计算负载比的主导项是 K。
//   Step1: M ≤ 128 单 M 行——B 矩阵仅按 nBlockCnt 装载一轮，通信完全被计算掩盖；
//          若 M > 64 且单行块数 < aicNum（将触发引擎 AdjustBasicBlock 产生非 256 的
//          奇形 baseN 块且每核仅 1 块，无重叠空间），则取最小 r∈[2,4] 行使
//          r×nBlockCnt ≥ aicNum 规避；更小的 N 退回单行由引擎兜底。
//   Step2: M > 128 按 K 分档。
//          K < 3072 通信墙主导取 6 行（更细粒度的块让 AllToAll 提前启动、流水更平滑）。
//          K ≥ 3072 计算墙主导按块数阶梯调度（nBlockCnt ≤ 24 时）：2 行 48 块（M ≤ 184，
//          Step1 例外区上延）→ 3 行 72 块（M ≤ 344）→ 4 行 96 块（M ≤ 404）→
//          7 行 168 块（6.0 整波，M > 404；16 对齐不可达 7 行时自然落 6 行 144 块）。
//          实测依据：块数是最贵的资源（每块 scalar 同步 + fixpipe 启动固定开销），但
//          大 M 需要更多块摊薄尾波；5 行 120 块为系统性波谷形态须跳过；块数 > 168
//          实测崩塌，故阶梯上限取 7 行且仅对 nBlockCnt ≤ 24（7×24=168）开放，
//          更大的 N（nBlk ≥ 25）维持 3 行。
//   Step3: baseM 上限 128——baseN=256 时 baseM×baseN×8B ≤ L0C，保 L0C 双缓冲（dbL0c=2）；
//          下限 64——块数过多时每块固定开销（核间同步 + fixpipe 启动）反噬。
//   Step4: 若块数仍 < aicNum（同样触发引擎 adjust 奇形），逐级降 baseM 增行至 ≥ aicNum。
//   始终规避的形态：mBlk=1 且块数 < aicNum（单波，计算与通信零重叠）。
static uint64_t ComputeDynMaxBaseM(const uint64_t M, const uint64_t N, const uint64_t K, const uint32_t aicNum)
{
    constexpr uint64_t K_LIGHT = 3072UL;
    constexpr uint64_t TWO_ROW_M_MAX = 184UL;      // 2 行 48 块区上界（Step1 例外上延）
    constexpr uint64_t THREE_ROW_M_MAX = 344UL;    // 3 行 72 块区上界
    constexpr uint64_t FOUR_ROW_M_MAX = 404UL;     // 4 行 96 块区上界（>404 进入 7 行区）
    constexpr uint64_t FINE_SPLIT_NBLK_MAX = 24UL; // 细分段开放条件：7 行 × nBlk ≤ 168 块
    if (aicNum == 0 || M == 0) {
        return std::min<uint64_t>(MAX_BASIC_BLOCK_SIZE, M);
    }
    const uint64_t baseN = std::max<uint64_t>(1, std::min<uint64_t>(N, MAX_BASIC_BLOCK_SIZE));
    const uint64_t nBlockCnt = (N + baseN - 1) / baseN;

    // Step1：小 M（≤128）单行；块数不足 aicNum 时取最小 r∈[2,4] 行规避引擎 adjust 奇形
    if (M <= MAX_DB_L0C_BASE_M) {
        if (M > BASE_M_MIN && nBlockCnt < aicNum) {
            uint64_t rows = 2UL;
            while (rows < 4UL && rows * nBlockCnt < aicNum) {
                ++rows;
            }
            if (rows * nBlockCnt >= aicNum && rows * CUBE_BLOCK_NUM <= M) {
                const uint64_t perRow = (M + rows - 1UL) / rows; // ceil(M/rows)
                return std::max<uint64_t>((perRow + CUBE_BLOCK_NUM - 1UL) / CUBE_BLOCK_NUM * CUBE_BLOCK_NUM,
                                          CUBE_BLOCK_NUM);
            }
        }
        const uint64_t alignedSingleRow = (M / CUBE_BLOCK_NUM) * CUBE_BLOCK_NUM;
        return alignedSingleRow != 0 ? std::min<uint64_t>(alignedSingleRow, MAX_BASIC_BLOCK_SIZE) :
                                       std::min<uint64_t>(MAX_BASIC_BLOCK_SIZE, M);
    }

    // Step2：按 K 分档的 M 行数目标（通信/计算负载比）
    if (K < K_LIGHT) {
        return FitRowsBaseM(M, nBlockCnt, aicNum, 6UL);
    }

    if (nBlockCnt <= FINE_SPLIT_NBLK_MAX) {
        if (M <= TWO_ROW_M_MAX && nBlockCnt * 2UL >= aicNum) {
            return RowsBaseM(M, 2UL);
        }
        const uint64_t mBlkTarget = (M <= THREE_ROW_M_MAX) ? 3UL : (M <= FOUR_ROW_M_MAX) ? 4UL : 7UL;
        return FitRowsBaseM(M, nBlockCnt, aicNum, mBlkTarget);
    }
    return FitRowsBaseM(M, nBlockCnt, aicNum, 3UL);
}

static ge::graphStatus GetMatmulTilingData(gert::TilingContext* context, const uint64_t M, const uint64_t N,
                                           const uint64_t K, const bool transB, const uint64_t dynMaxBaseM,
                                           QuantMatmulTilingData* tilingData)
{
    if (context->GetInputDesc(X1_INDEX)->GetDataType() == ge::DT_FLOAT4_E2M1) {
        QuantMatmulTilingSwat<mm::DataType::DT_FLOAT4_E2M1, mm::DataType::DT_FLOAT4_E2M1, mm::BiasDataType::DT_FLOAT>
            tilingEngine;
        tilingEngine.SetMaxBaseM(dynMaxBaseM);
        tilingEngine.GetTilingData(M, N, K, false, transB, *tilingData);
    } else {
        QuantMatmulTilingSwat<mm::DataType::DT_FLOAT8_E4M3FN, mm::DataType::DT_FLOAT8_E4M3FN,
                              mm::BiasDataType::DT_FLOAT>
            tilingEngine;
        tilingEngine.SetMaxBaseM(dynMaxBaseM);
        tilingEngine.GetTilingData(M, N, K, false, transB, *tilingData);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckUbBudget(const QuantMatmulTilingData* tilingData, const uint64_t N, const uint32_t rankSize,
                                     const char* nodeName)
{
    const uint64_t mmHalfRows = (static_cast<uint64_t>(tilingData->baseM) + 1UL) / M_SPLIT_HALVES;
    const uint64_t mmAlignNF32 =
        (static_cast<uint64_t>(tilingData->baseN) + UB_ALIGN_UNIT - 1UL) & ~(UB_ALIGN_UNIT - 1UL);
    const uint64_t mmPadRowBytes =
        Ops::Base::CeilDiv(static_cast<uint64_t>(tilingData->baseN) * C_TYPE_BYTES, UB_ALIGN_UNIT) * UB_ALIGN_UNIT;
    const uint64_t mmUbCost = mmHalfRows * mmAlignNF32 * sizeof(float) + mmHalfRows * mmPadRowBytes;
    if (mmUbCost > UB_TOTAL_BYTES) {
        OP_LOGE(nodeName, "Exceeds UB limit in matmul stage: baseM=%u baseN=%u cost=%lu", tilingData->baseM,
                tilingData->baseN, mmUbCost);
        return ge::GRAPH_FAILED;
    }

    const uint64_t rowPaddingBytes =
        Ops::Base::CeilDiv(static_cast<uint64_t>(N) * C_TYPE_BYTES, static_cast<uint64_t>(UB_ALIGN_UNIT)) *
        UB_ALIGN_UNIT;
    const uint64_t paddingN = rowPaddingBytes / C_TYPE_BYTES;
    const uint64_t ubCostFactor = (rankSize <= UB_FULL_PREFETCH_RANK_MAX) ?
                                      (UB_COST_BASE + UB_COST_PER_RANK * static_cast<uint64_t>(rankSize)) :
                                      UB_COST_DOUBLE_BUFFER;
    const uint64_t ubTotalCost = paddingN * ubCostFactor;
    if (ubTotalCost > UB_TOTAL_BYTES) {
        OP_LOGE(nodeName, "Exceeds UB limit when N = %lu (rankSize=%u, costFactor=%lu)", N, rankSize, ubCostFactor);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetTilingData(gert::TilingContext* context, QuantMatmulTilingData* tilingData,
                                     const bool transposeX2)
{
    const char* nodeName = context->GetNodeName();

    uint64_t M = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    OP_TILING_CHECK(ParseMNK(context, transposeX2, M, K, N) != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "ParseMNK failed."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckScaleShape(context, M, N, K, transposeX2) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "CheckScaleShape failed."), return ge::GRAPH_FAILED);

    OP_LOGD(nodeName, "Input shape: M=%lu, K=%lu, N=%lu", M, K, N);

    const gert::StorageShape* x1ScaleShapeForK = context->GetOptionalInputShape(X1_SCALE_INDEX);
    OP_TILING_CHECK(x1ScaleShapeForK == nullptr,
                    OP_LOGE(nodeName, "x1_scale is required for MX quantization but shape is null."),
                    return ge::GRAPH_FAILED);
    // shape 范围检查（M 整除 rank_size 保证 per-rank m >= 1）
    OP_TILING_CHECK(
        K < static_cast<uint64_t>(K_MIN_VAL) || K > static_cast<uint64_t>(K_MAX_VAL),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            nodeName, "K", std::to_string(K),
            (std::string("must be in range [") + std::to_string(K_MIN_VAL) + ", " + std::to_string(K_MAX_VAL) + "]")
                .c_str()),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        M < static_cast<uint64_t>(M_MIN_VAL) || M > static_cast<uint64_t>(M_MAX_VAL) ||
            N < static_cast<uint64_t>(N_MIN_VAL) || N > static_cast<uint64_t>(N_MAX_VAL),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "M/N", (std::to_string(M) + "/" + std::to_string(N)),
                                              "M in [1, 8192], N in [256, 10240]"),
        return ge::GRAPH_FAILED);

    // 使用 SWAT tiling engine 计算 matmul tiling 参数
    const uint32_t* rankSizePtr = context->GetAttrs()->GetAttrPointer<uint32_t>(RANK_SIZE_INDEX);
    OP_TILING_CHECK(rankSizePtr == nullptr,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "rank_size", "nullptr", "required attr"),
                    return ge::GRAPH_FAILED);
    uint32_t rankSize = *rankSizePtr;
    OP_TILING_CHECK(rankSize == 0, OP_LOGE_FOR_INVALID_VALUE(nodeName, "rank_size", "0", "positive integer"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(rankSize != 2U && rankSize != 4U && rankSize != 8U,
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "rank_size", std::to_string(rankSize).c_str(), "2, 4 or 8"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAivNumForRankSize(context, rankSize) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check aiv count for rank_size failed."), return ge::GRAPH_FAILED);

    // transB 由 attr is_trans_b 决定（与 x2 format 正交，对应 kernel 侧 TRANSB 模板参数）：
    //   转置 DN/ZN → true（B [N,K]）；非转置 ND/NZ → false（B [K,N]）
    bool transB = transposeX2;
    OP_TILING_CHECK(
        M % rankSize != 0,
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "M", (std::to_string(M) + " % " + std::to_string(rankSize)).c_str(),
                                  "divisible by rank_size"),
        return ge::GRAPH_FAILED);
    const gert::StorageShape* outputShapeForY = context->GetOutputShape(OUTPUT_INDEX);
    OP_TILING_CHECK(outputShapeForY == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "y"), return ge::GRAPH_FAILED);
    const uint64_t yM = M / rankSize;
    OP_TILING_CHECK(outputShapeForY->GetStorageShape().GetDimNum() != DIM_TWO ||
                        outputShapeForY->GetStorageShape().GetDim(DIM_ZERO) != yM ||
                        outputShapeForY->GetStorageShape().GetDim(DIM_ONE) != N,
                    OP_LOGE_FOR_INVALID_SHAPE(nodeName, "y", "mismatch",
                                              ("[" + std::to_string(yM) + "," + std::to_string(N) + "]").c_str()),
                    return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platInfoForBaseM = context->GetPlatformInfo();
    OP_TILING_CHECK(platInfoForBaseM == nullptr, OP_LOGE(nodeName, "failed to get platform info for baseM derivation."),
                    return ge::GRAPH_FAILED);
    const uint32_t aicNumForBaseM = platform_ascendc::PlatformAscendC(platInfoForBaseM).GetCoreNumAic();
    const uint64_t dynMaxBaseM = ComputeDynMaxBaseM(M, N, K, aicNumForBaseM);

    OP_TILING_CHECK(GetMatmulTilingData(context, M, N, K, transB, dynMaxBaseM, tilingData) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "GetMatmulTilingData failed."), return ge::GRAPH_FAILED);

    OP_LOGD(nodeName, "QuantMatmulTilingSwat computed tiling data successfully");
    OP_LOGD(nodeName, "  tilingData.m=%u, n=%u, k=%u", tilingData->m, tilingData->n, tilingData->k);
    OP_LOGD(nodeName, "  tilingData.baseM=%u, baseN=%u, baseK=%u", tilingData->baseM, tilingData->baseN,
            tilingData->baseK);
    OP_LOGD(nodeName, "  tilingData.usedCoreNum=%u", tilingData->usedCoreNum);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    platform_ascendc::PlatformAscendC ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    context->SetScheduleMode(BATCH_MODE_SCHEDULE);
    context->SetBlockDim(ascendcPlatform.GetCoreNumAic());

    OP_LOGD(nodeName, "Custom tiling parameters filled: rankSize=%u, baseM=%u, baseN=%u", rankSize, tilingData->baseM,
            tilingData->baseN);

    OP_TILING_CHECK(CheckUbBudget(tilingData, N, rankSize, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "CheckUbBudget failed."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief matmul_reduce_scatter_v3算子的tiling函数
 * @param context: 框架根据input，output，attrs等信息生成tiling需要的context
 * @return
 */
static ge::graphStatus MatmulReduceScatterV3TilingFunc(gert::TilingContext* context)
{
    OP_LOGD("MatmulReduceScatterV3 tiling start.");
    OP_TILING_CHECK(context == nullptr,
                    OP_LOGE("matmul_reduce_scatter_v3", "failed to get tiling context in matmul_reduce_scatter_v3."),
                    return ge::GRAPH_FAILED);
    const char* nodeName = context->GetNodeName();
    OP_TILING_CHECK(nodeName == nullptr,
                    OP_LOGE("matmul_reduce_scatter_v3", "failed to get nodeName in matmul_reduce_scatter_v3."),
                    return ge::GRAPH_FAILED);

    QuantMatmulTilingData* tilingData = context->GetTilingData<QuantMatmulTilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE(nodeName, "tilingData is nullptr in matmul_reduce_scatter_v3."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(CheckCoreRatio(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check core ratio failed in matmul_reduce_scatter_v3."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckDtypeAndFormat(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check dtype/format failed in matmul_reduce_scatter_v3."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckHcclBufferSizeAttr(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check hccl_buffer_size attr failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckGroupSizeAttr(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check group_size attr failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckCommModeAttr(context) != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "check comm_mode attr failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAlignedAttrs(context) != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "check aligned attrs failed."),
                    return ge::GRAPH_FAILED);

    // tiling参数设置
    auto transposeX2Ptr = context->GetAttrs()->GetAttrPointer<bool>(IS_TRANS_B_INDEX);
    OP_TILING_CHECK(transposeX2Ptr == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "is_trans_b"),
                    return ge::GRAPH_FAILED);
    const bool transposeX2 = *transposeX2Ptr;
    OP_LOGD(nodeName, "attr is_trans_b = %d, x2Format = %d", static_cast<int>(transposeX2),
            static_cast<int>(ge::GetPrimaryFormat(context->GetInputDesc(X2_INDEX)->GetStorageFormat())));
    SetWorkSpace(context);
    OP_TILING_CHECK(SetTilingData(context, tilingData, transposeX2) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "SetTilingData failed."), return ge::GRAPH_FAILED);
    SetTilingKey(context, transposeX2);
    OP_LOGD("MatmulReduceScatterV3 tiling end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParseForMatmulReduceScatterV3(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}
struct MatmulReduceScatterV3CompileInfo {};

IMPL_OP_OPTILING(MatmulReduceScatterV3)
    .Tiling(MatmulReduceScatterV3TilingFunc)
    .TilingParse<MatmulReduceScatterV3CompileInfo>(TilingParseForMatmulReduceScatterV3);

} // namespace MC2Tiling
