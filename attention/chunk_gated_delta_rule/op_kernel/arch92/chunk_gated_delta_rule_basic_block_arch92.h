/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "chunk_gated_delta_rule_cube_compute_arch92.h"
#include "chunk_gated_delta_rule_vector_compute_arch92.h"
namespace ChunkGatedDeltaRuleArch92 {
template <typename stateType, bool hasGamma>
class BasicBlock {
public:
    __aicore__ inline explicit BasicBlock(const KernelContext<stateType>& context)
        : cube_(context),
          vector_(context)
    {
        if ASCEND_IS_AIC {
            SetLoadDataPaddingValue<bfloat16_t>(static_cast<bfloat16_t>(0));
        }
    }
    __aicore__ inline void Run(const WorkItem& task)
    {
        if ASCEND_IS_AIC {
            // A zero-length head has no Gram, no slot seeding and no chunk-event drain.
            if (task.seqLength != 0) {
                cube_.Run(task);
            }
        } else {
            // Vector's zero-length branch only copies initialState to finalState. All
            // nonempty heads use the full chunk path; v1 never falls into arch35 streaming.
            vector_.Run(task);
        }
    }

private:
    CubeCompute<stateType, hasGamma> cube_;
    VectorCompute<stateType, hasGamma> vector_;
};
} // namespace ChunkGatedDeltaRuleArch92
