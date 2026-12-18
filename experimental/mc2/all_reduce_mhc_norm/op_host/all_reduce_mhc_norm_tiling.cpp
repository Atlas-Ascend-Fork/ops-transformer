/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file all_reduce_mhc_norm_tiling.cpp
 * \brief
 */

#include "all_reduce_mhc_norm_tiling.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include "mc2_log.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"

namespace {

constexpr uint32_t kMaxTokens = 8U;
constexpr uint32_t kWidth = 5120U;
constexpr uint32_t kMhcN = 4U;
constexpr uint32_t kMaxRanks = 8U;
constexpr uint32_t kMinAivNum = 56U;
constexpr uint32_t kSplits = 27U;
constexpr uint32_t kWorkspaceAlign = 128U;
constexpr uint32_t Align128(uint32_t bytes)
{
    return (bytes + kWorkspaceAlign - 1U) / kWorkspaceAlign * kWorkspaceAlign;
}
// Keep the workspace layout fixed at the maximum supported token capacity.
constexpr uint32_t kMaxDataElems = kMaxTokens * kWidth;
constexpr uint32_t kMaxAccBytes = kMaxDataElems * sizeof(float);
constexpr uint32_t kPartialBytes = 16U * kSplits * 64U * sizeof(float);
constexpr uint32_t kSquareBytes = kSplits * kMaxTokens * sizeof(float);
constexpr uint32_t kPartialOffset = Align128(kMaxAccBytes);
constexpr uint32_t kSquareOffset = kPartialOffset + Align128(kPartialBytes);
constexpr uint32_t kWorkspaceBytes = Align128(kSquareOffset + kSquareBytes);
static_assert(kWorkspaceBytes == 275328U, "all-reduce mHC workspace ABI changed");

template <typename ShapeT>
std::string ShapeToString(const ShapeT& shape)
{
    std::string result = "[";
    for (size_t index = 0U; index < shape.GetDimNum(); ++index) {
        if (index != 0U) {
            result += ", ";
        }
        result += std::to_string(shape.GetDim(index));
    }
    result += "]";
    return result;
}

std::string ShapeToString(std::initializer_list<int64_t> shape)
{
    std::string result = "[";
    size_t index = 0U;
    for (int64_t dim : shape) {
        if (index++ != 0U) {
            result += ", ";
        }
        result += std::to_string(dim);
    }
    result += "]";
    return result;
}

ge::graphStatus CheckShape(const gert::StorageShape* shape, std::initializer_list<int64_t> expected,
                           const char* nodeName, const char* tensorName)
{
    OP_TILING_CHECK(shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, tensorName), return ge::GRAPH_FAILED);
    const auto& storageShape = shape->GetStorageShape();
    OP_TILING_CHECK(storageShape.GetDimNum() != expected.size(),
                    OP_LOGE_FOR_INVALID_SHAPE(nodeName, tensorName, ShapeToString(storageShape).c_str(),
                                              ShapeToString(expected).c_str()),
                    return ge::GRAPH_FAILED);
    bool mismatch = false;
    size_t index = 0U;
    for (int64_t dim : expected) {
        if (storageShape.GetDim(index++) != dim) {
            mismatch = true;
            break;
        }
    }
    OP_TILING_CHECK(mismatch,
                    OP_LOGE_FOR_INVALID_SHAPE(nodeName, tensorName, ShapeToString(storageShape).c_str(),
                                              ShapeToString(expected).c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetTokenCount(gert::TilingContext* context, const char* nodeName, uint32_t& tokenCount)
{
    const auto* h = context->GetInputShape(1);
    OP_TILING_CHECK(h == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "h_out"), return ge::GRAPH_FAILED);
    const auto& hShape = h->GetStorageShape();
    OP_TILING_CHECK(hShape.GetDimNum() != 2U,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, "h_out", std::to_string(hShape.GetDimNum()).c_str(), "2"),
                    return ge::GRAPH_FAILED);
    const int64_t tokens = hShape.GetDim(0);
    OP_TILING_CHECK(tokens != 6 && tokens != static_cast<int64_t>(kMaxTokens),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "h_out.shape[0]", std::to_string(tokens).c_str(), "6 or 8"),
                    return ge::GRAPH_FAILED);
    tokenCount = static_cast<uint32_t>(tokens);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateInputs(gert::TilingContext* context, uint32_t tokenCount, const char* nodeName)
{
    // comm_context, h_out, residual, comb, post, fn, scale, base, pre, weight.
    OP_TILING_CHECK(CheckShape(context->GetInputShape(0), {258}, nodeName, "comm_context") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input comm_context shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(1), {tokenCount, 5120}, nodeName, "h_out") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input h_out shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckShape(context->GetInputShape(2), {tokenCount, 4, 5120}, nodeName, "residual") != ge::GRAPH_SUCCESS,
        OP_LOGE(nodeName, "check input residual shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(3), {tokenCount, 4, 4}, nodeName, "comb") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input comb shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(4), {tokenCount, 4}, nodeName, "post") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input post shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(5), {24, 20480}, nodeName, "fn") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input fn shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(6), {3}, nodeName, "scale") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input scale shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(7), {24}, nodeName, "base") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input base shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(8), {tokenCount, 4}, nodeName, "pre") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input pre shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetInputShape(9), {5120}, nodeName, "weight") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check input weight shape failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateOutputs(gert::TilingContext* context, uint32_t tokenCount, const char* nodeName)
{
    // reduced, z, y, new_post, new_comb, new_pre, norm.
    OP_TILING_CHECK(
        CheckShape(context->GetOutputShape(0), {tokenCount, 5120}, nodeName, "reduced") != ge::GRAPH_SUCCESS,
        OP_LOGE(nodeName, "check output reduced shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetOutputShape(1), {tokenCount, 4, 5120}, nodeName, "z") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check output z shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetOutputShape(2), {tokenCount, 5120}, nodeName, "y") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check output y shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetOutputShape(3), {tokenCount, 4}, nodeName, "new_post") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check output new_post shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckShape(context->GetOutputShape(4), {tokenCount, 4, 4}, nodeName, "new_comb") != ge::GRAPH_SUCCESS,
        OP_LOGE(nodeName, "check output new_comb shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetOutputShape(5), {tokenCount, 4}, nodeName, "new_pre") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check output new_pre shape failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape(context->GetOutputShape(6), {tokenCount, 5120}, nodeName, "norm") != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "check output norm shape failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace optiling {

ge::graphStatus Tiling(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const char* nodeName = context->GetNodeName();
    uint32_t tokenCount = 0U;
    OP_TILING_CHECK(GetTokenCount(context, nodeName, tokenCount) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "resolve token count failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ValidateInputs(context, tokenCount, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "validate inputs failed"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ValidateOutputs(context, tokenCount, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "validate outputs failed"), return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "attrs"), return ge::GRAPH_FAILED);
    const int64_t* worldSize = attrs->GetAttrPointer<int64_t>(0);
    const float* normEps = attrs->GetAttrPointer<float>(1);
    const float* hcEps = attrs->GetAttrPointer<float>(2);
    const int64_t* hcMult = attrs->GetAttrPointer<int64_t>(3);
    const int64_t* sinkhornIters = attrs->GetAttrPointer<int64_t>(4);
    auto platformInfo = context->GetPlatformInfo();
    OP_TILING_CHECK(worldSize == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "world_size"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(normEps == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "norm_eps"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(hcEps == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "hc_eps"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(hcMult == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "hc_mult"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(sinkhornIters == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "sinkhorn_iters"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(platformInfo == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "platform_info"),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    OP_TILING_CHECK((*worldSize < 2 || *worldSize > static_cast<int64_t>(kMaxRanks)),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "world_size", std::to_string(*worldSize).c_str(), "[2, 8]"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(*hcMult != static_cast<int64_t>(kMhcN),
                    OP_LOGE_FOR_INVALID_VALUE(nodeName, "hc_mult", std::to_string(*hcMult).c_str(), "4"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        (*sinkhornIters <= 0 || *sinkhornIters > 20),
        OP_LOGE_FOR_INVALID_VALUE(nodeName, "sinkhorn_iters", std::to_string(*sinkhornIters).c_str(), "[1, 20]"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!std::isfinite(*normEps) || *normEps <= 0.0f,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "norm_eps", std::to_string(*normEps).c_str(),
                                                          "must be finite and greater than 0"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!std::isfinite(*hcEps) || *hcEps <= 0.0f,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "hc_eps", std::to_string(*hcEps).c_str(),
                                                          "must be finite and greater than 0"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(aivNum < kMinAivNum || (aivNum & 1U) != 0U,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "aiv_num", std::to_string(aivNum).c_str(),
                                                          "must be even and at least 56"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(aicNum == 0U, OP_LOGE_FOR_INVALID_VALUE(nodeName, "aic_num", "0", "greater than 0"),
                    return ge::GRAPH_FAILED);

    AllReduceMhcNormTilingData tiling;
    tiling.set_worldSize(static_cast<uint32_t>(*worldSize));
    tiling.set_normEps(*normEps);
    tiling.set_hcEps(*hcEps);
    tiling.set_hcMult(static_cast<uint32_t>(*hcMult));
    tiling.set_sinkhornIters(static_cast<uint32_t>(*sinkhornIters));
    tiling.set_tokenCount(tokenCount);
    tiling.set_aivNum(static_cast<uint32_t>(std::min<uint32_t>(aicNum, aivNum / 2U) * 2U));
    auto* rawTiling = context->GetRawTilingData();
    OP_TILING_CHECK(rawTiling == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "raw_tiling"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(rawTiling->GetData() == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "raw_tiling_data"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(rawTiling->GetCapacity() < tiling.GetDataSize(),
                    OP_LOGE(nodeName, "raw tiling capacity %zu is smaller than required %zu", rawTiling->GetCapacity(),
                            tiling.GetDataSize()),
                    return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());

    // One MIX(1, 2) block owns one AIC and its two AIV sub-blocks. Let the
    // platform scheduler select the supported number of mixed blocks.
    const uint32_t numBlocks = ascendcPlatform.CalcTschNumBlocks(aivNum, aicNum, aivNum);
    OP_TILING_CHECK(numBlocks == 0U,
                    OP_LOGE(nodeName, "CalcTschNumBlocks returned 0 for aiv_num=%u, aic_num=%u", aivNum, aicNum),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(context->SetSimdNumBlocks(numBlocks) != ge::GRAPH_SUCCESS,
                    OP_LOGE(nodeName, "SetSimdNumBlocks failed, num_blocks=%u", numBlocks), return ge::GRAPH_FAILED);
    context->SetTilingKey(0U);
    const uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_TILING_CHECK(sysWorkspaceSize == std::numeric_limits<uint32_t>::max() ||
                        static_cast<uint64_t>(sysWorkspaceSize) + kWorkspaceBytes > std::numeric_limits<size_t>::max(),
                    OP_LOGE(nodeName, "invalid system workspace size=%u, fused workspace size=%u", sysWorkspaceSize,
                            kWorkspaceBytes),
                    return ge::GRAPH_FAILED);
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspace == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "workspace_sizes"),
                    return ge::GRAPH_FAILED);
    workspace[0] = static_cast<size_t>(sysWorkspaceSize) + kWorkspaceBytes;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AllReduceMhcNorm).Tiling(Tiling).TilingParse<int32_t>(TilingParse);

} // namespace optiling
