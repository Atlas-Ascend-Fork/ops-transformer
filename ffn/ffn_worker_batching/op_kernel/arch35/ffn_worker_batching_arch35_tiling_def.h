/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ffn_worker_batching_arch35_tiling_def.h
 * \brief arch35 (Ascend950 / DAV_3510) kernel 侧平铺 TilingData struct，host/kernel 共用 ABI。
 *        host 经 context_->GetTilingData<FfnWorkerBatchingArch35TilingData>() 直写；
 *        kernel 经 GET_TILING_DATA_WITH_STRUCT(FfnWorkerBatchingArch35TilingData, ...) 读取。
 *
 *        原则：**kernel 侧不自算任何切分与地址**。核间/UB 切分、各阶段单次搬运量、
 *        workspace 各段偏移全部在此下发；kernel 只按下发值取用。
 */
#ifndef FFN_WB_ARCH35_TILING_DEF_H
#define FFN_WB_ARCH35_TILING_DEF_H

struct FfnWorkerBatchingArch35TilingData {
    // ---- 形状与平台 ----
    int64_t Y{0};          // A*BS*K
    int64_t H{0};          // hidden size（max_out_shape[3]）
    int64_t tokenDtype{0}; // 0:FP16 1:BF16 2:dynamic_quant_int8
    int64_t expertNum{0};
    int64_t coreNum{0}; // 运行时 GetCoreNumAiv 取值
    int64_t ubSize{0};  // 运行时 GetCoreMemSize(UB) 取值

    // ---- 段内排序（VBS）----
    // 扁平 expert_id 的元素数：NORM 为 Y；RECV 每个 session 的 BS*K 需按数据块补齐，
    // 故为 A*align(BS*K)，与 gather 解码下标时用的 bskProduct 口径一致。
    int64_t flatElements{0};
    int64_t preparePerLoopRows{0}; // phase0 每轮搬多少个 session 行(由运行时 UB 推导)
    int64_t sortSegNum{0};         // 序列切成多少段
    int64_t sortPerSegElements{0}; // 每段元素数
    int64_t sortLenPerSeg{0};      // 每段 proposal 对区的 float 个数
    int64_t expertStart{0}; // 有效 expert_id 的上界（= expert_num），不在 [0, expertStart) 内者视为被 mask

    // ---- 段间归并（VMS）----
    int64_t mergeRounds{0};          // 归并轮数 = ceil(log4(sortSegNum))
    int64_t mergeOneLoopElements{0}; // 单路单次载入 UB 的元素数

    // ---- 归并收尾（Extract）----
    int64_t extractPerLoopElements{0}; // 单次拆包元素数（Sort32 粒度整数倍）

    // ---- group_list ----
    int64_t glRowsPerLoop{0}; // 写出时每块拼多少行（每行 16B）

    // ---- workspace 段偏移（以 int32 word 计，相对 userWorkspace 起始）----
    int64_t wsFlatIds{0};   // 归一后的扁平 expert_id：Y 个 int32
    int64_t wsPairA{0};     // 排序/归并工作区 A：sortSegNum*sortLenPerSeg 个 float
    int64_t wsPairB{0};     // 排序/归并工作区 B（与 A 乒乓）
    int64_t wsSegCnt{0};    // 各段有效元素数：每段一个 32B 槽
    int64_t wsSortedIds{0}; // 有序 expert_id：Y 个 int32
    // 与 tokenDtype 正交，不增加 tiling key；kernel 仅在 RECV 路径解释此值。
    bool syncFlag{false}; // false: wait all; true: consume ready (RECV only)
    // 单位为 int32 word，相对 userWorkspace；仅异步 RECV 使用。
    // 头块存 uint64 selectedMb；后续每块存一个 int32 flag，其余字节为对齐填充。
    int64_t wsReady{0};     // selected micro batch block + A padded flag blocks
    int64_t wsGatherIdx{0}; // gather_idx：Y 个 int32
    // 新字段只在尾部追加。Host/kernel 必须使用同一构建产物。
    int64_t preparePerLoopElements{0};  // ID 缓冲的元素容量；大行按此值分块
    int64_t mergeCountCacheSegments{0}; // 段计数缓存的槽数，每槽占 32B
    int64_t layerNum{0};                // 仅异步RECV使用；追加字段，Host/kernel需配套构建
};

#endif // FFN_WB_ARCH35_TILING_DEF_H
