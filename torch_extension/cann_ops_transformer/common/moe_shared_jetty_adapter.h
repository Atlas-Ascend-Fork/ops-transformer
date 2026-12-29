/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MC2_MOE_SHARED_JETTY_ADAPTER_H
#define MC2_MOE_SHARED_JETTY_ADAPTER_H

#include <cstdint>
#include <string>
#include <vector>

#include "hccl/hccl_res.h"
#include "hccl/hcomm_res_defs.h"

namespace at {
class Tensor;
}

namespace Mc2Api {
constexpr char MOE_COMM_ALG_AUTO[] = "auto";
constexpr const char* MOE_COMM_ALG_DEFAULT = MOE_COMM_ALG_AUTO;
constexpr char MOE_COMM_ALG_CLOS_ONLY[] = "clos_only";

at::Tensor BuildMoeSharedJettyContext(const std::string& groupName, uint64_t requiredBufferSize);

std::vector<ChannelHandle> BuildEngramSharedJettyPool(HcclComm comm, HcclMemHandle memHandle,
                                                      const std::string& contextTag, int32_t requestedLayer,
                                                      uint32_t poolSize, uint32_t trainingGroups, uint64_t* handles);

std::vector<ChannelHandle> CreateMoeClosCombineQueues(HcclComm comm, const std::string& tag, HcclMemHandle* memHandle,
                                                      uint32_t count, uint64_t* queueHandles);

HcclResult CreateMoeMultiChannelHandle(HcclComm comm, const char* queueTag, const HcclChannelDesc* descs,
                                       uint32_t channelNum, uint64_t* handle);
} // namespace Mc2Api

#endif // MC2_MOE_SHARED_JETTY_ADAPTER_H
