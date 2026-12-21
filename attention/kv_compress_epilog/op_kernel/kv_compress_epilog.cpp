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
 * \file kv_compress_epilog.cpp
 * \brief KV compress epilog kernel 统一入口，按编译目标 arch 预处理器分派（mixed_quant_sparse_flash_mla
 *        同此约定）：
 *        - __CCE_AICORE__ == 220 (DAV_2201: A2 ascend910b / A3 ascend910_93) → arch22/ 下
 *          quant_mode=1 (int8) kernel，KERNEL_TYPE_AIV_ONLY；
 *        - 其余 (arch35: ascend950/ascend960dt/ascend350) → arch35/ 下 mode 0/1/2/3/4/5/6/7/8 kernel。
 *        两个分支互斥编译，arch22 kernel 不引用任何 arch35 头文件，
 *        删除 op_kernel/arch35 不影响 arch22 (quant_mode=1) 的编译与运行。
 */

#if (__CCE_AICORE__ == 220)
#include "arch22/kv_compress_epilog_kernel_arch22.h"
#else
#include "arch35/kv_compress_epilog_kernel.h"
#include "arch35/kv_compress_epilog_layout2d.h"
#include "arch35/kv_compress_epilog_layout4d.h"
#include "arch35/kv_compress_epilog_quant_hif8.h"
// hif4 量化模板（quant_mode=5）仅 9201/9202 芯片支持（依赖 fp4x2_e1m2/ReciprocalCast 等
// hif4 指令），其余芯片整体缺席编译，不参与 TilingKey 分发。
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
#include "arch35/kv_compress_epilog_quant_hif4.h"
#endif
#include "arch35/kv_compress_epilog_fp4_e8m0.h"
#include "arch35/kv_compress_epilog_fp8_e8m0.h"
#endif

using namespace AscendC;

// TilingKey 分发矩阵：
//   key 0            -> legacy mode 0/1/2（rope/nope 拆分量化，uint8 cache 4D）
//   key 2000/2100    -> mode 3 MXFP8  全行量化（2D 平铺 / 4D 分页）
//   key 2001/2101    -> mode 4 MXFP4-g32 全行量化
//   key 2002/2102    -> mode 4 MXFP4-g16 全行量化
//   key 3000/3100    -> mode 5 HiF4 尾轴量化（仅 9201/9202，2D 平铺 / 4D 分页）
//   key 4000/4100    -> mode 6 HiF8 尾轴量化（所有 arch35 芯片，2D 平铺 / 4D 分页）
//   key 2003/2103    -> mode 7 MXFP4_E8M0
//   key 2004/2104    -> mode 8 MXFP8_E8M0
extern "C" __global__ __aicore__ void kv_compress_epilog(GM_ADDR cache, GM_ADDR x, GM_ADDR slot_mapping,
                                                         GM_ADDR cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
#if (__CCE_AICORE__ == 220)
    (void)cache_out;
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    TPipe pipe;

    // Get tiling data
    GET_TILING_DATA_WITH_STRUCT(KvCompressEpilogTilingData, tilingDataIn, tiling);
    const KvCompressEpilogTilingData* __restrict__ tilingData = &tilingDataIn;

#if (__CCE_AICORE__ == 220)
    if (TILING_KEY_IS(0)) {
        KvCompressEpilogOps::KvCompressEpilogArch22<DTYPE_X, DTYPE_SLOT_MAPPING, DTYPE_CACHE> op(&pipe);
        op.Init(x, slot_mapping, cache, tilingData);
        op.Process();
    }
#else
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    if (TILING_KEY_IS(0)) {
        // legacy mode 0/1/2：仅 uint8 cache 组合的实例化包含本路径；fp8 组合由 tiling
        // 校验保证不会下发 key 0（mode 0/1/2 要求 cache 为 uint8）。
#if !defined(ORIG_DTYPE_CACHE) || (ORIG_DTYPE_CACHE == DT_UINT8)
        KvCompressEpilogOps::KvCompressEpilog<DTYPE_X, DTYPE_SLOT_MAPPING, DTYPE_CACHE> op(&pipe);
        op.Init(x, slot_mapping, cache, tilingData);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2000)) {
        KvCompressEpilogMxfpOps::KvCompressEpilogLayout2dFp8Kernel<DTYPE_X, DTYPE_SLOT_MAPPING, DTYPE_CACHE> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2001)) {
        KvCompressEpilogMxfpOps::KvCompressEpilogLayout2dFp4G32Kernel<DTYPE_X, DTYPE_SLOT_MAPPING> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2002)) {
        KvCompressEpilogMxfpOps::KvCompressEpilogLayout2dFp4G16Kernel<DTYPE_X, DTYPE_SLOT_MAPPING> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2100)) {
        KvCompressEpilogMxfpOps::KvCompressEpilogLayout4dFp8Kernel<DTYPE_X, DTYPE_SLOT_MAPPING, DTYPE_CACHE> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2101)) {
        KvCompressEpilogMxfpOps::KvCompressEpilogLayout4dFp4G32Kernel<DTYPE_X, DTYPE_SLOT_MAPPING> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2102)) {
        KvCompressEpilogMxfpOps::KvCompressEpilogLayout4dFp4G16Kernel<DTYPE_X, DTYPE_SLOT_MAPPING> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(4000)) {
        KvCompressEpilogHif8Ops::KvCompressEpilogHif8Kernel<DTYPE_X, DTYPE_SLOT_MAPPING, 1> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(4100)) {
        KvCompressEpilogHif8Ops::KvCompressEpilogHif8Kernel<DTYPE_X, DTYPE_SLOT_MAPPING, 2> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    }
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    else if (TILING_KEY_IS(3000)) {
        KvCompressEpilogHif4Ops::KvCompressEpilogHif4Kernel<DTYPE_X, DTYPE_SLOT_MAPPING, 1> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(3100)) {
        KvCompressEpilogHif4Ops::KvCompressEpilogHif4Kernel<DTYPE_X, DTYPE_SLOT_MAPPING, 2> op(&pipe);
        op.Init(cache, x, slot_mapping, tilingData);
        op.Process();
    }
#endif
    else if (TILING_KEY_IS(2003)) {
        KvCompressEpilogMx::MxFp4E8m0<DTYPE_SLOT_MAPPING, false> op;
        op.Init(x, slot_mapping, cache, tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2103)) {
        KvCompressEpilogMx::MxFp4E8m0<DTYPE_SLOT_MAPPING, true> op;
        op.Init(x, slot_mapping, cache, tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2004)) {
        KvCompressEpilogMx::MxFp8E8m0<DTYPE_CACHE, DTYPE_SLOT_MAPPING, false> op;
        op.Init(x, slot_mapping, cache, tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2104)) {
        KvCompressEpilogMx::MxFp8E8m0<DTYPE_CACHE, DTYPE_SLOT_MAPPING, true> op;
        op.Init(x, slot_mapping, cache, tilingData, &pipe);
        op.Process();
    }
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
}
