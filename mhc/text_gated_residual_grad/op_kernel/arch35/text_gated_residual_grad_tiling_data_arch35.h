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
 * \file text_gated_residual_grad_tiling_data_arch35.h
 * \brief TextGatedResidualGrad tiling data shared between host and device.
 */

#ifndef TEXT_GATED_RESIDUAL_GRAD_TILING_DATA_ARCH35_H
#define TEXT_GATED_RESIDUAL_GRAD_TILING_DATA_ARCH35_H

#include <cstdint>
#include "../text_gated_residual_grad_constants.h"

class TextGatedResidualGradTilingDataArch35 {
public:
    // Runtime token batch shared by host, Cube, Vector and workspace.
    int64_t taskRows{TextGatedResidualGrad::HC_GRAD_TASK_ROWS};
    int64_t fullBatchRows{0};   // Aligned capacity of a chunk; the tail uses its actual row count.
    int64_t recomputeDirect{0}; // A2 full-batch V6 rebuilds direct from grad_mixed/up.
    int64_t lowpDx{0};          // Preserve the tiling-data ABI. The host requests FP32 intermediate DX.
    int64_t reservedWeightOutput{0};
    int64_t n{0};
    int64_t c{0};
    int64_t h{0};
    int64_t r{0};
    int64_t d{0};
    int64_t taskCount{0};
    int64_t workspaceSlots{0};
    int64_t splitkFactor{0};
    int64_t hasGamma{0};
    int64_t hasGate{0};
    int64_t aicNum{0};
    int64_t aivNum{0};
    int64_t reservedScheduleBeatCount{0};
    int64_t workspaceSize{0};
    int64_t vectorUbBytes{0};       // Detected platform UB capacity in bytes.
    int64_t pipeStages{0};          // 0 = serial blocks; 2 = input/output ping-pong stages.
    int64_t vectorRowBlock{1};      // V1/V6 rows per block, computed by the host UB budget.
    uint64_t weightPackOffset{0};   // First packed Cube operand on A2. Zero selects dense copies.
    uint32_t xnPanelRows{0};        // Row pitch of A2 Xn column panels. Zero selects row-major storage.
    uint8_t panelG56{0};            // V1 writes contiguous Xn panels for the weight gradient.
    uint8_t preparedG56{0};         // V3 writes one projection shared by DX and G56.
    uint8_t c1aToUb{0};             // C1a hands paired rows directly to V3 via Fixpipe.
    uint8_t duplicateV1Operands{0}; // Allocate two banks to overlap V1 with the previous chunk.
    uint8_t denseDx{0};             // Stage the logical R+C columns in their own operand.
    int64_t scheduleMode{0};        // Empty input or the shared chunk schedule.
};

#endif // TEXT_GATED_RESIDUAL_GRAD_TILING_DATA_ARCH35_H
