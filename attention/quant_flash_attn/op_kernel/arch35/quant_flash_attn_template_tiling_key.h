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
 * \file quant_flash_attn_template_tiling_key.h
 * \brief QuantFlashAttn TilingKey定义（量化：MXFP8_FP32_PREFILL/DECODE、GQA_FP8_FULLQUANT、HIF8_FP32）
 */

#ifndef TEMPLATE_TILING_KEY_QUANT_FLASH_ATTN_H_
#define TEMPLATE_TILING_KEY_QUANT_FLASH_ATTN_H_

#include "ascendc/host_api/tiling/template_argument.h"
#include "quant_flash_attn_common_def.h"
#include "quant_flash_attn_tiling_data.h"

ASCENDC_TPL_ARGS_DECL(QuantFlashAttn,
                      //    InOutLayoutType (8-bit)
                      //    0: InOutLayoutType_BSND_BSND
                      //    1: InOutLayoutType_BNSD_BNSD
                      //    2: InOutLayoutType_TND_TND
                      //    3: InOutLayoutType_NTD_TND（仅 GQA FP8 使用）
                      ASCENDC_TPL_UINT_DECL(InOutLayoutType, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 255),
                      //    Config (10-bit)
                      //    0: Config_S1Aligned128_S2Aligned512_DAligned64_DVAligned64
                      //    1: Config_S1Aligned128_S2Aligned512_DAligned128_DVAligned128
                      //    2: Config_S1Aligned128_S2Aligned256_DAligned128_DVAligned128
                      //    3: Config_S1Aligned128_S2Aligned256_DAligned256_DVAligned256
                      //    4: Config_S1Aligned128_S2Aligned512_DAligned72_DVAligned72
                      //    5: Config_S1Aligned128_S2Aligned512_DAligned192_DVAligned128（D/Dv 非对称）
                      //    6: Config_S1Aligned128_S2Aligned512_DAligned512_DVAligned512
                      //    7: Config_S1Aligned64_S2Aligned512_DAligned512_DVAligned512
                      ASCENDC_TPL_UINT_DECL(Config, ASCENDC_TPL_10_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 1023),
                      //    QuantMode (5-bit)
                      //    0: QFA_HIF8_FP32
                      //    1: QFA_MXFP8_FP32_PREFILL
                      //    2: QFA_MXFP8_FP32_DECODE
                      //    6: QFA_GQA_FP8_FULLQUANT
                      ASCENDC_TPL_UINT_DECL(QuantMode, ASCENDC_TPL_5_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 31),
                      //    HasAttenMask
                      //    0 / 1
                      ASCENDC_TPL_BOOL_DECL(HasAttenMask, 0, 1),
                      //    KvLayoutType (2-bit)
                      //    0: KvLayoutType_NO_PA
                      //    1: KvLayoutType_PA_BBND
                      //    2: KvLayoutType_PA_BNBD
                      //    3: KvLayoutType_PA_NZ
                      ASCENDC_TPL_UINT_DECL(KvLayoutType, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_RANGE, 1, 0, 3),
                      //    IsFd
                      //    0 / 1
                      ASCENDC_TPL_BOOL_DECL(IsFd, 0, 1),
                      //    HasVTail (V尾块高精窗口)
                      //    0 / 1, 仅 MXFP8 的 PA 场景支持 1
                      ASCENDC_TPL_BOOL_DECL(HasVTail, 0, 1),
                      //    HasSink (attention sink 可选输入)
                      //    0 / 1, MXFP8 / GQA FP8 / HIF8 均支持 1
                      ASCENDC_TPL_BOOL_DECL(HasSink, 0, 1),
                      //    HasDrop (dropout 开关，仅 HIF8 前向支持；追加在最高位，HasDrop=0 时已有 key 数值不变)
                      //    0 / 1
                      ASCENDC_TPL_BOOL_DECL(HasDrop, 0, 1));

ASCENDC_TPL_SEL(
    // 注意: BNSD 仅支持 prefill 模板(useDn=1), 不会路由到 DECODE;
    // 故 PREFILL 块含 BNSD, DECODE 块仅含 TND/BSND, 避免生成 BNSD+DECODE 冗余 key。
    // MXFP8 PREFILL: 方案A — 尾task全程DN范式(不切ND): VF 用ProcessVec1VfDnQfaMxfp8
    // <T,bfloat16_t>现成bf16分支直出, A尾区改行主序布局(尾片乘isLeftTranspose=USE_DN)
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND,
                                              InOutLayoutType_BNSD_BNSD, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned128_S2Aligned512_DAligned64_DVAligned64,
                                              Config_S1Aligned128_S2Aligned512_DAligned128_DVAligned128,
                                              Config_S1Aligned128_S2Aligned256_DAligned256_DVAligned256,
                                              Config_S1Aligned128_S2Aligned512_DAligned192_DVAligned128),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_PREFILL),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_NO_PA,
                                              KvLayoutType_PA_BBND, KvLayoutType_PA_BNBD, KvLayoutType_PA_NZ),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 0),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 D=512 PREFILL (DN)：Q 和输出仅支持 TND 布局。
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned128_S2Aligned512_DAligned512_DVAligned512),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_PREFILL),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_NO_PA,
                                              KvLayoutType_PA_BBND, KvLayoutType_PA_BNBD, KvLayoutType_PA_NZ),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 0),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 D=512 PREFILL (DN)：BF16 V 尾块仅支持 PA 模式。
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned128_S2Aligned512_DAligned512_DVAligned512),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_PREFILL),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BBND,
                                              KvLayoutType_PA_BNBD, KvLayoutType_PA_NZ),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 1),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 D=512 DECODE (ND)：Q 和输出仅支持 TND 布局。
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned64_S2Aligned512_DAligned512_DVAligned512),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_DECODE),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_NO_PA,
                                              KvLayoutType_PA_BBND, KvLayoutType_PA_BNBD, KvLayoutType_PA_NZ),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 0),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 D=512 DECODE (ND)：BF16 V 尾块仅支持 PA 模式。
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned64_S2Aligned512_DAligned512_DVAligned512),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_DECODE),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BBND,
                                              KvLayoutType_PA_BNBD, KvLayoutType_PA_NZ),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 1),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 DECODE(ND): 仅 TND/BSND(BNSD 不支持 decode)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND, InOutLayoutType_TND_TND),
        ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, Config_S1Aligned128_S2Aligned512_DAligned64_DVAligned64,
                             Config_S1Aligned128_S2Aligned512_DAligned128_DVAligned128,
                             Config_S1Aligned128_S2Aligned256_DAligned256_DVAligned256,
                             Config_S1Aligned128_S2Aligned512_DAligned192_DVAligned128),
        ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_DECODE),
        ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
        ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_NO_PA, KvLayoutType_PA_BBND,
                             KvLayoutType_PA_BNBD, KvLayoutType_PA_NZ),
        ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 0), ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1),
        ASCENDC_TPL_BOOL_SEL(HasDrop, 0), ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 PREFILL + v_tail(非 D=72 config): v_tail 仅 PA 场景(checker 限定), 故不含 KvLayoutType_NO_PA
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND,
                                              InOutLayoutType_BNSD_BNSD, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned128_S2Aligned512_DAligned64_DVAligned64,
                                              Config_S1Aligned128_S2Aligned512_DAligned128_DVAligned128,
                                              Config_S1Aligned128_S2Aligned256_DAligned256_DVAligned256,
                                              Config_S1Aligned128_S2Aligned512_DAligned192_DVAligned128),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_PREFILL),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BBND,
                                              KvLayoutType_PA_BNBD, KvLayoutType_PA_NZ),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 1),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 DECODE + v_tail(非 D=72 config): 仅 TND/BSND
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND, InOutLayoutType_TND_TND),
        ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, Config_S1Aligned128_S2Aligned512_DAligned64_DVAligned64,
                             Config_S1Aligned128_S2Aligned512_DAligned128_DVAligned128,
                             Config_S1Aligned128_S2Aligned256_DAligned256_DVAligned256,
                             Config_S1Aligned128_S2Aligned512_DAligned192_DVAligned128),
        ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_DECODE),
        ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
        ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BBND, KvLayoutType_PA_BNBD,
                             KvLayoutType_PA_NZ),
        ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 1), ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1),
        ASCENDC_TPL_BOOL_SEL(HasDrop, 0), ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 PREFILL D=72 config: v_tail 不支持 PA_NZ(要求 D%16==0, 72%16!=0), 故 PA 布局只保留 BBND/BNBD
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND,
                                              InOutLayoutType_BNSD_BNSD, InOutLayoutType_TND_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned128_S2Aligned512_DAligned72_DVAligned72),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_PREFILL),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_NO_PA,
                                              KvLayoutType_PA_BBND, KvLayoutType_PA_BNBD),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 0),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 DECODE D=72 config: 仅 TND/BSND
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND, InOutLayoutType_TND_TND),
        ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, Config_S1Aligned128_S2Aligned512_DAligned72_DVAligned72),
        ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_DECODE),
        ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
        ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_NO_PA, KvLayoutType_PA_BBND,
                             KvLayoutType_PA_BNBD),
        ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 0), ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1),
        ASCENDC_TPL_BOOL_SEL(HasDrop, 0), ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 PREFILL D=72 config + v_tail: 仅 PA_BBND / PA_BNBD(NZ 被 D%16 限制拦截)
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND, InOutLayoutType_BNSD_BNSD,
                             InOutLayoutType_TND_TND),
        ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, Config_S1Aligned128_S2Aligned512_DAligned72_DVAligned72),
        ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_PREFILL),
        ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
        ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BBND, KvLayoutType_PA_BNBD),
        ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 1), ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1),
        ASCENDC_TPL_BOOL_SEL(HasDrop, 0), ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // MXFP8 DECODE D=72 config + v_tail: 仅 TND/BSND, 仅 PA_BBND / PA_BNBD
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND, InOutLayoutType_TND_TND),
        ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, Config_S1Aligned128_S2Aligned512_DAligned72_DVAligned72),
        ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_MXFP8_FP32_DECODE),
        ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
        ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BBND, KvLayoutType_PA_BNBD),
        ASCENDC_TPL_BOOL_SEL(IsFd, 1), ASCENDC_TPL_BOOL_SEL(HasVTail, 1), ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1),
        ASCENDC_TPL_BOOL_SEL(HasDrop, 0), ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // FP8
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_NTD_TND),
                         ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST,
                                              Config_S1Aligned128_S2Aligned256_DAligned128_DVAligned128),
                         ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_GQA_FP8_FULLQUANT),
                         ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
                         ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_PA_BNBD),
                         ASCENDC_TPL_BOOL_SEL(IsFd, 0), ASCENDC_TPL_BOOL_SEL(HasVTail, 0),
                         ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)),
    // HIF8 恒含 FD 能力: host 侧 flashDecodeFlag_ 恒为 1, 仅注册 IsFd=1;
    // 是否实际执行 FD 由运行期 metadata 的 enableFlashDecode 决定。
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(InOutLayoutType, ASCENDC_TPL_UI_LIST, InOutLayoutType_BSND_BSND, InOutLayoutType_BNSD_BNSD,
                             InOutLayoutType_TND_TND),
        ASCENDC_TPL_UINT_SEL(Config, ASCENDC_TPL_UI_LIST, Config_S1Aligned128_S2Aligned256_DAligned128_DVAligned128),
        ASCENDC_TPL_UINT_SEL(QuantMode, ASCENDC_TPL_UI_LIST, QFA_HIF8_FP32), ASCENDC_TPL_BOOL_SEL(HasAttenMask, 0, 1),
        ASCENDC_TPL_UINT_SEL(KvLayoutType, ASCENDC_TPL_UI_LIST, KvLayoutType_NO_PA), ASCENDC_TPL_BOOL_SEL(IsFd, 1),
        ASCENDC_TPL_BOOL_SEL(HasVTail, 0), ASCENDC_TPL_BOOL_SEL(HasSink, 0, 1), ASCENDC_TPL_BOOL_SEL(HasDrop, 0, 1),
        ASCENDC_TPL_TILING_STRUCT_SEL(optiling::QuantFlashAttnTilingData)));

#endif // TEMPLATE_TILING_KEY_QUANT_FLASH_ATTN_H_
