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
 * \file vf_comm_quant_compressor_arch92.h
 * \brief quant_compressor VF 公共常量（arch92）
 */

#ifndef VF_COMM_QUANT_COMPRESSOR_ARCH92_H
#define VF_COMM_QUANT_COMPRESSOR_ARCH92_H

#include <cstdint>

// VF 一条向量指令处理的元素数（FP32 寄存器的 lane 数）
inline constexpr uint32_t VF_FLOAT_REP_SIZE = 64;

// VF 计算按 D 方向基块分档
inline constexpr uint32_t VF_D_SIZE_8 = 8;
inline constexpr uint32_t VF_D_SIZE_16 = 16;
inline constexpr uint32_t VF_D_SIZE_32 = 32;
inline constexpr uint32_t VF_D_SIZE_64 = 64;
inline constexpr uint32_t VF_D_SIZE_128 = 128;
inline constexpr uint32_t VF_D_SIZE_256 = 256;
inline constexpr uint32_t VF_D_SIZE_512 = 512;

// 一个循环体内并行的寄存器组数（= 基块 / VF_FLOAT_REP_SIZE）
inline constexpr uint32_t VF_REG_GROUP_2 = 2;
inline constexpr uint32_t VF_REG_GROUP_4 = 4;
inline constexpr uint32_t VF_REG_GROUP_8 = 8;

// softmax 反向：一次搬入的组数与归约方向并路数
inline constexpr uint32_t BASE_DEAL_SIZE = 4;
inline constexpr uint32_t BASE_REDUCE_SIZE = 2;

// FP32 元素字节数
inline constexpr uint32_t VF_FLOAT_BYTE = 4;

#endif // VF_COMM_QUANT_COMPRESSOR_ARCH92_H
