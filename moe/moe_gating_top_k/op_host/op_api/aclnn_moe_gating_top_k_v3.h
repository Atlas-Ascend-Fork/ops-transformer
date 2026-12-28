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
 * \file aclnn_moe_gating_top_k_v3.h
 * \brief
 */

#ifndef OP_API_INC_MOE_GATING_TOP_K_V3_H_
#define OP_API_INC_MOE_GATING_TOP_K_V3_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMoeGatingTopKV3的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能：对MoE门控输入执行激活、Top-K选择和可选的重新归一化，输出Top-K权重、专家索引和激活结果。
 * @param [in] x: MoE门控输入，二维Tensor，shape为(B*S, E)，其中B*S为token数，E为专家数。
 * 支持FLOAT16、BFLOAT16和FLOAT32，E应能被groupCount整除，E不大于2048。
 * @param [in] biasOptional: 专家偏置，可传nullptr。传入时为一维Tensor，shape为(E)，数据类型须与x相同。
 * @param [in] inputIdsOptional: 哈希模式下的输入索引，可传nullptr。传入时为一维Tensor，shape为(B*S)，
 * 支持INT32和INT64。启用哈希模式时须同时传入inputIdsOptional和tid2eidOptional。
 * @param [in] tid2eidOptional: 哈希映射表，可传nullptr。传入时为二维Tensor，shape为(numKeys, k)，
 * 其中k须与参数k相等，支持INT32和INT64。启用哈希模式时须同时传入tid2eidOptional和inputIdsOptional。
 * @param [in] additionalBias: 可选的专家偏置，为一维Tensor，shape为(E)，数据类型须与x相同。
 * @param [in] tokenMask: 可选的token掩码，为一维BOOL Tensor，shape为(B*S)。同时提供additionalBias和tokenMask时，
 * tokenMask为true的行使用additionalBias进行专家排序，false的行使用bias进行专家排序。
 * @param [in] k: Top-K选择的专家数，须大于0且不超过(E / groupCount) * kGroup。
 * @param [in] kGroup: 每个专家组选择的Top-K组数，须不小于1且不大于groupCount，默认值为1。
 * @param [in] groupCount: 专家组数量，须不小于1，E须能被groupCount整除，E / groupCount须大于groupSelectMode，
 * 且groupCount * align_32(E / groupCount)不大于2048，默认值为1。
 * @param [in] groupSelectMode: 专家组选择模式。0表示按组内最大值排序，1表示按组内Top-2值之和排序，默认值为0。
 * @param [in] renorm: 是否进行L1重新归一化。normType为0或3时，0表示不归一化，1表示归一化；
 * normType为1或2时该参数忽略并始终进行归一化，默认值为0。
 * @param [in] normType: 归一化类型。0表示使用Softmax，1表示使用带归一化的Sigmoid，2表示使用带归一化的
 * sqrt Softplus，3表示使用由renorm控制是否归一化的Sigmoid。normType为3仅支持Ascend 950PR/950DT，
 * Atlas A2/A3仅支持0、1和2，默认值为0。
 * @param [in] outFlag: 是否输出激活结果。true表示输出，false表示不输出，默认值为false。
 * @param [in] routedScalingFactor: 路由权重的缩放系数，默认值为1.0。
 * @param [in] eps: 计算中使用的epsilon系数，默认值为1e-20。
 * @param [out] yOut: 调用方提供的Top-K权重输出Tensor，shape为(B*S, k)，数据类型须与x相同。
 * @param [out] expertIdxOut: 调用方提供的Top-K专家索引输出Tensor，shape为(B*S, k)，数据类型为INT32。
 * @param [out] outOut: 调用方提供的激活结果输出Tensor，shape为(B*S, E)，数据类型为FLOAT32。
 * @param [out] workspaceSize: 返回需要在NPU Device侧申请的workspace大小，单位为字节。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnMoeGatingTopKV3GetWorkspaceSize(
    const aclTensor* x, const aclTensor* biasOptional, const aclTensor* inputIdsOptional,
    const aclTensor* tid2eidOptional, const aclTensor* additionalBias, const aclTensor* tokenMask, int64_t k,
    int64_t kGroup, int64_t groupCount, int64_t groupSelectMode, int64_t renorm, int64_t normType, bool outFlag,
    double routedScalingFactor, double eps, const aclTensor* yOut, const aclTensor* expertIdxOut,
    const aclTensor* outOut, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnMoeGatingTopKV3的第二段接口，用于执行计算。
 * @param [in] workspace: 在NPU Device侧申请的workspace起始地址。workspaceSize为0时可传nullptr。
 * @param [in] workspaceSize: workspace大小，由第一段接口aclnnMoeGatingTopKV3GetWorkspaceSize获取。
 * @param [in] executor: 第一段接口返回的op执行器。
 * @param [in] stream: 执行算子所用的ACL Stream。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnMoeGatingTopKV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
