/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_BANDWIDTH_TEST_
#define OP_API_INC_BANDWIDTH_TEST_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * 算子功能：实现BandwidthTest功能，测试带宽性能的调度算子。
 * @brief aclnnBandwidthTest的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 * @param [in] context: 调用方创建并持有的通信上下文，1维int32 Tensor；必须存活到执行及图重放完成。
 * @param [in] x:
 * 计算输入，Tensor，数据类型float16、bfloat16（x与y须一致），必须为2维，数据格式支持ND。输入的token数据。
 * @param [in] dstRankId: 计算输入，Tensor，数据类型int32，必须为1维，数据格式支持ND。每个token的目标rank索引。
 * @param [in] group: 计算输入，str。通信域名称。
 * @param [in] worldSize: 计算输入，int。通信域size。
 * @param [in] maxBs: 计算输入，int。最大batch size大小。
 * @param [in] mode: 计算输入，int。模式0/1/2/3/4/5，算法及共享Jetty约束由tiling校验；mode 5为RTT时延测量。
 * @param [in] cclBufferSize: context注册的通信窗口大小，单位为字节。
 * @param [in] commAlg: 计算输入，str。通信方式，空字符串或mte、urma；必须与context一致。
 * @param [in] aivNum: 计算输入，int。使用的AIV核数，-1表示使用平台核数。
 * @param [in] batchTokens: 计算输入，int。每批token数量，0表示自动选择。
 * @param [in] sharedJetty: 计算输入，bool。是否使用调用方创建的URMA共享Jetty context。
 * @param [in] sharedJettyNum: 计算输入，int。共享Jetty数量。
 * @param [in] drainThreshold: 计算输入，int。每次Drain前最多提交的WQE数量。
 * @param [in] peersPerJetty: 计算输入，int。共享URMA mode 3每个Jetty的远端数，0表示所有远端。
 * @param [out] y: 计算输出，Tensor，必选输出，数据类型float16、bfloat16（与输入x一致），仅支持2维，数据格式支持ND。
 * mode 5 时前12字节以uint32视图复用为RTT结果（[0..1]为原始cycle数(uint64拆为两个uint32)，[2]为单次写入字节数），
 * 要求 y 首行（dim1 * dtypeSize）不低于16字节，容量由tiling校验。
 * @param [out] receiveCnt:
 * 计算输出，Tensor，必选输出，数据类型int32，仅支持1维，数据格式支持ND。从各rank接收的token数。
 * @param [out] workspaceSize: 出参，返回需要在npu device侧申请的workspace大小。
 * @param [out] executor: 出参，返回op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回值，返回状态码
 *
 */
ACLNN_API aclnnStatus aclnnBandwidthTestGetWorkspaceSize(
    const aclTensor* context, const aclTensor* x, const aclTensor* dstRankId, char* group, int64_t worldSize,
    int64_t maxBs, int64_t mode, int64_t cclBufferSize, char* commAlg, int64_t aivNum, int64_t batchTokens,
    bool sharedJetty, int64_t sharedJettyNum, int64_t drainThreshold, int64_t peersPerJetty, aclTensor* y,
    aclTensor* receiveCnt, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnBandwidthTest的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnBandwidthTestGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnBandwidthTest(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif // OP_API_INC_BANDWIDTH_TEST_
