/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KV_COMPRESS_EPILOG_QUANT_HIF_COMMON_H
#define KV_COMPRESS_EPILOG_QUANT_HIF_COMMON_H

#include "kernel_operator.h"

// HiF4(mode5) / HiF8(mode6) 尾轴量化模板共用的编译期常量。
namespace KvCompressEpilogHifCommon {
using namespace AscendC;

// 每 group 固定 64 元素（= 128B bf16 输入），与 host 侧 HIF_GROUP_ELE_NUM 一致
static constexpr int64_t KCE_HIF_GROUP_ELE_NUM = 64;
// UB->GM DataCopyPad 的本地源地址必须 32B 对齐
static constexpr int64_t KCE_HIF_SCALE_ROW_ALIGN = 32;
// 输入/输出队列深度统一为 2（MTE2 预取下一批 / MTE3 延迟一批散写）
static constexpr int32_t KCE_HIF_QUE_DEPTH = 2;
// 一个 VL 的 uint32_t lane 数
static constexpr uint32_t KCE_HIF_VL_U32 = 64;

} // namespace KvCompressEpilogHifCommon

#endif
